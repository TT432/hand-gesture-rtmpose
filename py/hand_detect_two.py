"""双手链路：RTMDet-nano-hand 检测器（TRT fp16 优先 / onnxruntime CPU 回退）→ 整帧 + 左右半幅兜底 →
21 点闸门 → 逐手 RTMPose fp16 TRT → 手性。

检测器：py/engines/rtmdet_hand_fp16.engine（py/rtmdet_trt_build.py 建的 strongly-typed fp16 静态
1x3x320x320 引擎，图截在 NMS 之前）→ numpy 复刻 ONNX NonMaxSuppression(score 0.05 / iou 0.6 /
max 200) + 末段 top-100。engine 缺失时回落 py/models/rtmdet_hand.onnx 的 onnxruntime CPU 全图。

窗口顺序（det_ms 只测检测，同步在 forward 内完成，不含 pose）：
  ①full 整帧 ②left_half ③right_half（半幅宽 = 画面宽/2、全高，only when w > h）。
  凑满 2 只通过 21 点闸门的手立即停止，不再跑后续窗口（半幅只做兜底）。
  pose 按需花：单窗口最多 POSE_TRIES_PER_WINDOW(=2，只取分数 top-2)、整帧上界 6 次，凑满就停；
  没有全帧共享的 pose 预算、没有 rank 截断，所以前一个窗口的失败吃不掉后一个窗口的机会。
  三分窗（left/mid/right）本轮回退掉：离线 5 个用例双手召回与半幅方案持平而耗时 2~4 倍，
  证据见 .dev/hand_two_offline_regress.json。

预处理取自 zip 内 pipeline.json（Resize keep_ratio 320 / Pad 114 / Normalize to_rgb=false 即 BGR，
mean [103.53,116.28,123.675] std [57.375,57.12,58.395]）；补边居中。关键点侧复用
detect_image.letterbox / _decode_kps，闸门复用 detect_image.gate_metrics / gate_verdict
（fail-closed），手性复用 handedness.hn_compute_handedness。DET_SCORE_THR 仍为 0.07。
逐窗口逐候选诊断（score / 是否过闸 / 丢弃原因 / 裁切标记）进 .dev/hand_detect_two_report.json。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                      # noqa: E402
from PIL import Image, ImageFilter                      # noqa: E402

import detect_image as di                               # noqa: E402
import handedness as hn                                 # noqa: E402
from trt_backend import TRTSession, trt_register_dll    # noqa: E402

DET_ONNX = os.path.join(HERE, "models", "rtmdet_hand.onnx")
DET_ENGINE = os.path.join(HERE, "engines", "rtmdet_hand_fp16.engine")
PRE_NMS_ONNX = os.path.join(HERE, "engines", "rtmdet_hand_pre_nms.onnx")
POSE_ENGINE = os.path.join(HERE, "engines", "end2end_fp16.engine")
IMG = os.path.join(HERE, "fixtures", "hand.png")      # 仓库内夹具（旧路径 tests/fixtures 已不存在）
DEV = os.path.join(ROOT, ".dev")
SYNTH = os.path.join(DEV, "fixtures", "J_blur_880x660_s85_120_rot.png")      # 既有双手合成图
SYNTH_PORTRAIT = os.path.join(DEV, "fixtures", "two_hands.png")              # 482x618 竖幅双手图
VARIANT = os.path.join(DEV, "fixtures", "two_hands_variant_960x700.png")     # 本脚本生成
EDGE_FIXTURE = os.path.join(DEV, "fixtures", "hand_edge_right_1280x720.png")
REPORT = os.path.join(DEV, "hand_detect_two_report.json")

DET_SCORE_THR = float(os.environ.get("GESTURE_DET_SCORE_THR", "0.07"))
DET_SIZE, DET_PAD = 320, 114
DET_MEAN = np.array([103.53, 116.28, 123.675], dtype="float32")   # pipeline.json，BGR 序
DET_STD = np.array([57.375, 57.12, 58.395], dtype="float32")
POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype="float32")  # 与 detect_image.run_onnx 一致
POSE_STD = np.array([58.395, 57.12, 57.375], dtype="float32")
PAD_MODE, POSE_PAD = "centered", 1.25
# 原图烘死的 ONNX NMS 参数（py/rtmdet_trt_build.py 从 NMS 节点 initializer 读出并记录）
DET_NMS_SCORE, DET_NMS_IOU, DET_NMS_MAX, DET_KEEP = 0.05, 0.60, 200, 100
IOU_THR, MAX_HANDS = 0.40, 2
# 单窗口 pose 次数上界：只按分数取最前面的 2 个候选（= 用户提的 top-2），凑满 2 只手立刻停。
# 不是全帧共享预算、也不是 rank 截断——每个窗口各自有 2 次机会，前面的窗口失败不吃后面的。
POSE_TRIES_PER_WINDOW = 2
# 兼容常量：数值来自 detect_image（闸门常量只许有一份）。真正生效的地板按来源分档，
# 由 detect_image.gate_floor(geom, "spawn") 动态给出（config.json 的 kps_mean_min_spawn）。
GATE_KPS_MEAN = di.GATE_KPS_MEAN_MIN
WIN_CLIP_PX = 3.0                               # bbox 距窗口/画面边 ≤3 px 视为被裁切
EDGE_REPEATS, EDGE_MARGIN = 5, 3                # 贴边回归：贴右边界留 3 px，抖动重跑 5 次
FRAME_FUSION_MS, CAMERA_FPS = 1.0, 30.0         # 坐标映射/汇总开销估值；摄像头 30 fps → 33.3 ms
VARIANT_SPEC = (("left", 0.85, 20.0, 24, 140), ("right", 1.20, -20.0, 410, 20))
VARIANT_SIZE = (960, 700)
# 真值来自 .dev/hand_det_iso_report.json 的 J_blur_880x660_s85_120_rot.perTruth（贴图几何反算）
SYNTH_TRUTH = [{"side": "left", "recipe": "0.85x +12deg", "bbox": [11.5, 19.1, 227.9, 379.6]},
               {"side": "right", "recipe": "1.20x -15deg", "bbox": [280.2, 26.6, 607.3, 540.5]}]


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_area(a, b):
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def overlap_of(a, b):
    """交面积 / 较小框面积（>0.5 视为同一只手）。"""
    return inter_area(a, b) / max(1e-9, min(box_area(a), box_area(b)))


def nms(cands, iou_thr=IOU_THR):
    """候选级贪心 NMS：cands = [{"bbox", "score", ...}]，调用方先按分数降序。"""
    keep = []
    for c in cands:
        if all(inter_area(c["bbox"], k["bbox"])
               / max(1e-9, box_area(c["bbox"]) + box_area(k["bbox"]) - inter_area(c["bbox"], k["bbox"]))
               <= iou_thr for k in keep):
            keep.append(c)
    return keep


def det_nms(boxes, scores):
    """复刻原图内 ONNX NonMaxSuppression(score 0.05 / iou 0.6 / max 200) + 末段 top-100 排序。

    先按分数把候选裁到 ≥0.05 再贪心抑制：截断图的 boxes 是全部 2100 个候选（TRT 把动态 K 的 topk
    优化掉了），逐条 python 循环会吃掉十几毫秒，这里用向量化 IoU 抑制。
    """
    out = np.zeros((0, 5), dtype="float32")
    scores = np.asarray(scores, dtype="float32").reshape(-1)
    idx = np.where(scores >= DET_NMS_SCORE)[0]
    if idx.size == 0:
        return out
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    b, s = np.asarray(boxes, dtype="float32")[idx], scores[idx]
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    drop = np.zeros(b.shape[0], dtype=bool)
    keep = []
    for i in range(b.shape[0]):
        if drop[i]:
            continue
        keep.append(i)
        if len(keep) >= DET_NMS_MAX or i + 1 >= b.shape[0]:
            break
        iw = np.maximum(0.0, np.minimum(x2[i], x2[i + 1:]) - np.maximum(x1[i], x1[i + 1:]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[i + 1:]) - np.maximum(y1[i], y1[i + 1:]))
        inter = iw * ih
        iou = inter / np.maximum(1e-9, areas[i] + areas[i + 1:] - inter)
        drop[i + 1:] |= iou > DET_NMS_IOU
    sel = np.asarray(keep, dtype=int)
    sel = sel[np.argsort(-s[sel], kind="stable")][:DET_KEEP]
    return np.hstack([b[sel], s[sel][:, None]]).astype("float32")


class Detector:
    """RTMDet-nano-hand 320x320 静态图；detect() 返回窗口局部坐标候选 + 窗口级诊断。

    backend="trt"：py/engines/rtmdet_hand_fp16.engine（一次反序列化、buffer 一次分配，前向内部同步）。
    backend="ort"：py/models/rtmdet_hand.onnx 全图（onnxruntime CPU，含 ONNX NMS）——回落与对照基线。
    """

    def __init__(self, backend=None):
        self.backend, self.error = None, None
        if backend in (None, "trt"):
            try:
                self._init_trt()
                self.backend = "trt"
            except Exception as exc:                      # noqa: BLE001 - 回落必须留原文
                self.error = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                if backend == "trt":
                    raise
        if self.backend is None:
            self._init_ort()
            self.backend = "ort"

    def _init_trt(self):
        if not os.path.isfile(DET_ENGINE):
            raise RuntimeError("engine 不存在：%s（先跑 py/rtmdet_trt_build.py）" % DET_ENGINE)
        self.sess = TRTSession(DET_ENGINE)
        self.engine_bytes = self.sess.engine_bytes
        self.input_shape = list(self.sess.input_shape)
        if self.input_shape != [1, 3, DET_SIZE, DET_SIZE]:
            raise RuntimeError("engine 输入 %s ≠ [1,3,%d,%d]"
                               % (self.input_shape, DET_SIZE, DET_SIZE))
        self.out_names = list(self.sess.output_names)
        self.idx = {n: i for i, n in enumerate(self.out_names)}
        if "boxes" not in self.idx or "scores" not in self.idx:
            raise RuntimeError("engine 输出缺 boxes/scores：%s" % self.out_names)

    def _init_ort(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(DET_ONNX, opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.input_shape = list(self.inp.shape)
        self.engine_bytes = None

    def tensor(self, img_rgb):
        h, w = img_rgb.shape[:2]
        scale = min(DET_SIZE / w, DET_SIZE / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.BILINEAR))
        px, py = ((DET_SIZE - nw) // 2, (DET_SIZE - nh) // 2) if PAD_MODE == "centered" else (0, 0)
        canvas = np.full((DET_SIZE, DET_SIZE, 3), DET_PAD, dtype=np.uint8)
        canvas[py:py + nh, px:px + nw] = resized
        bgr = canvas[:, :, ::-1].astype("float32")     # Normalize to_rgb=false → 保持 BGR
        feed = (bgr - DET_MEAN) / DET_STD
        return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...]), px, py, scale

    def raw_dets(self, tensor):
        """单次前向（TRT 走截断引擎 + numpy 后处理；ORT 用原图全图）。返回 [m,5]。"""
        if self.backend == "trt":
            outs = self.sess.forward(tensor)
            boxes = np.asarray(outs[self.idx["boxes"]], dtype="float32").reshape(-1, 4)
            scores = np.asarray(outs[self.idx["scores"]], dtype="float32").reshape(-1)
            return det_nms(boxes, scores)
        outs = dict(zip(self.out_names, self.sess.run(None, {self.inp.name: tensor})))
        return np.asarray(outs["dets"], dtype="float32")[0]

    def detect(self, img_rgb, tag="full"):
        tensor, px, py, scale = self.tensor(img_rgb)
        t0 = time.perf_counter()
        dets = self.raw_dets(tensor)
        det_ms = (time.perf_counter() - t0) * 1000.0   # forward 内部已同步，停表即纯检测耗时
        cands = []
        for d in dets:
            score = float(d[4])
            if score < DET_NMS_SCORE:                  # 原图 NMS 内置下限，低于它不可能被留下
                continue
            cands.append({"bbox": [(float(d[0]) - px) / scale, (float(d[1]) - py) / scale,
                                   (float(d[2]) - px) / scale, (float(d[3]) - py) / scale],
                          "score": score, "window": tag, "clipped": [],
                          "aboveThr": score >= DET_SCORE_THR, "dropReason": None})
        cands.sort(key=lambda c: -c["score"])
        meta = {"window": tag, "det_ms": round(det_ms, 3), "rows": int(dets.shape[0]),
                "aboveThr": sum(1 for c in cands if c["aboveThr"]), "cands": cands,
                "scoreMax": round(float(dets[:, 4].max()) if dets.shape[0] else 0.0, 4),
                "scale": round(scale, 6), "pad": [px, py]}
        return cands, meta


class Pose:
    """现有 RTMPose-Hand fp16 TRT 引擎：crop → detect_image.letterbox → SimCC 解码回 crop 坐标。

    归一化+CHW 重排走 detect_image.pose_nchw（单次乘加写进复用缓冲）。旧实现是
    `(canvas.astype(float32) - MEAN) / STD` → transpose → ascontiguousarray，实测 0.58ms/次，
    pose_nchw 0.09ms/次，数值上只差浮点结合律（tensorMaxDev 2.4e-07、21 点偏差 0.00px）。
    """

    def __init__(self):
        self.sess = TRTSession(POSE_ENGINE, out_names=["simcc_x", "simcc_y"])
        self.out_names = list(self.sess.output_names)
        self.input_shape = list(self.sess.input_shape)
        self.engine_bytes = self.sess.engine_bytes
        self._in_buf = None

    def infer(self, crop_rgb):
        canvas, tf = di.letterbox(crop_rgb)
        if self._in_buf is None:           # (1,3,256,256) 输入缓冲复用：每次 pose 不新分配 786KB
            self._in_buf = np.empty((1, 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32)
        tensor = di.pose_nchw(canvas, out=self._in_buf)   # 单次乘加写进缓冲，无 astype/sub/div 中间数组
        return di._decode_kps(self.sess.forward(tensor), tf)   # (21,3)，crop 像素坐标


def crop_square(img, box, pad=POSE_PAD):
    """bbox → 正方形 crop（mmpose top-down 默认 padding 1.25），越界部分用中性灰补边。

    贴边手（bbox 触 x=0/x=W 或上下边）的正方形框必然越界。旧做法按图边界裁掉 → 手偏在 crop 一角，
    RTMPose 的 21 点分数塌（实测贴边用例 0.17）。这里补成满边长正方形、手保持居中；
    补的是 letterbox 同色灰而不是镜像，避免「镜像出一只假手」把关键点带到画面外。
    返回的 rect 仍是「crop 左上角在原图坐标系里的位置」（补边区坐标为负），关键点映射口径不变。
    """
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    side = max(8, int(round(max(box[2] - box[0], box[3] - box[1]) * pad)))
    x0, y0 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
    x1, y1 = x0 + side, y0 + side
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w, x1), min(h, y1)
    if (ix0, iy0, ix1, iy1) == (x0, y0, x1, y1):
        return img[y0:y1, x0:x1], [x0, y0, x1, y1]
    canvas = np.full((side, side, img.shape[2]), DET_PAD, dtype=img.dtype)
    canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = img[iy0:iy1, ix0:ix1]
    return canvas, [x0, y0, x1, y1]


def hand_record(pose, img, cand, thr, geom):
    """单个候选框 → 21 点 + 闸门 + 手性（kps 已映射回原图坐标）。"""
    t0 = time.perf_counter()
    crop, rect = crop_square(img, cand["bbox"])
    kps = pose.infer(crop)
    kps[:, 0] += rect[0]
    kps[:, 1] += rect[1]
    pose_ms = (time.perf_counter() - t0) * 1000.0
    pts = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 4)] for p in kps]
    gm = di.gate_metrics(pts, img.shape[1], img.shape[0])
    verdict = di.gate_verdict(gm, thr[0], thr[1], geom)
    hd = hn.hn_compute_handedness(pts)
    return {"bbox": [round(float(v), 2) for v in cand["bbox"]],
            "det_score": round(float(cand["score"]), 4), "detPass": cand["window"],
            "window": cand["window"], "clipped": list(cand.get("clipped") or []),
            "cropRect": rect, "kps21": pts,
            "kpsStrong": int(sum(1 for p in pts if p[2] >= di.GATE_STRONG)),
            "kpsWeakIdx": [i for i, p in enumerate(pts) if p[2] < di.GATE_STRONG],
            "kpsScoreMean": gm["kpsScoreMean"], "kpsMin": gm["kpsScoreMin"],
            "chainOverPalm": gm["chainOverPalm"], "tipSpreadOverPalm": gm["tipSpreadOverPalm"],
            "areaOverFrame": gm["areaOverFrame"], "gate": verdict["bad"], "weak": verdict["weak"],
            "hard": verdict["hard"], "soft": verdict["soft"],
            "accepted": not verdict["drop"],
            "handedness": {k: hd.get(k) for k in ("label", "confidence", "cross", "sinTheta",
                                                  "primary", "secondary", "agreeSecondary",
                                                  "thumbLenOverPalm", "reason")},
            "pose_ms": round(pose_ms, 3)}


def accept(recs):
    """已过闸门的候选 → 按（未被窗口裁切, 姿态质量）降序 → bbox 去重 → 最多 MAX_HANDS。"""
    keep, out = [], []
    for r in sorted(recs, key=lambda x: (bool(x["clipped"]), -x["kpsScoreMean"])):
        if any(overlap_of(r["bbox"], k) > 0.5 for k in keep):
            r["dropReason"] = "dupOfBetter"
            continue
        keep.append(r["bbox"])
        out.append(r)
        if len(out) >= MAX_HANDS:
            break
    return out


def windows_of(img):
    """窗口表：整帧优先，凑不满 2 只手再补左右半幅兜底（= 上一版方案，本轮回归实测更优）。

    为什么退回「整帧 + 左右半幅」而不是 left/mid/right 三分窗：离线 5 个用例里三分窗的双手召回与
    本方案完全相同（2/2/2/1/2），但每帧多跑 1~2 次检测、pose 也更多，整帧耗时 42/70/41 ms vs
    本方案 18/19/17 ms（.dev/hand_two_offline_regress.json）。三分窗的收益（手在检测输入里放大
    2.3 倍）只有在「手远小于画面」时才兑现，而真机手框高 572/597 px / 720，整帧 320 输入下手仍有
    140 px，够检；真正丢手的是 pose 预算/截断与同手去重（已修）。
    竖幅/方图（w ≤ h）半幅放大不了有效像素，只跑整帧。
    """
    h, w = img.shape[:2]
    plan = [("full", 0, 0, w, h)]
    if w > h:
        half = w // 2
        plan.append(("left_half", 0, 0, half, h))
        plan.append(("right_half", half, 0, w, h))
    return plan


def window_overlap(img):
    """窗口表几何（半幅：左右各占一半宽、全高，两半不重叠；整帧覆盖 100%），写进报告供核对。"""
    h, w = img.shape[:2]
    wins = windows_of(img)
    halves = [x for n, x, _, _, _ in wins if n != "full"]
    out = {"windows": len(wins), "windowWidth": (w // 2) if halves else w,
           "starts": [x for n, x, _, _, _ in wins],
           "names": [n for n, _, _, _, _ in wins],
           "overlapPx": int(max(0, (w // 2) - halves[1])) if len(halves) > 1 else 0}
    out["note"] = ("整帧 → 左半幅 → 右半幅：两半不重叠、合起来覆盖整帧；竖幅/方图只跑整帧"
                   if halves else "竖幅/方图只跑整帧")
    return out


def clip_flags(bbox, rect, img_w, img_h, px=WIN_CLIP_PX):
    """候选框的裁切标记：被窗口内边界切断（win*）与被画面边界切断（img*）分开记。"""
    x0, y0, x1, y1 = rect
    flags = []
    if bbox[0] - x0 <= px and x0 > 0:
        flags.append("winL")
    if x1 - bbox[2] <= px and x1 < img_w:
        flags.append("winR")
    if bbox[1] - y0 <= px and y0 > 0:
        flags.append("winT")
    if y1 - bbox[3] <= px and y1 < img_h:
        flags.append("winB")
    if bbox[0] <= px:
        flags.append("imgL")
    if bbox[2] >= img_w - px:
        flags.append("imgR")
    if bbox[1] <= px:
        flags.append("imgT")
    if bbox[3] >= img_h - px:
        flags.append("imgB")
    return flags


def _reason(rec):
    """单条记录被丢弃的具体原因（闸门原文，accepted 时返回 None）。

    去留只由闸门决定（detect_image.gate_verdict 的分档硬地板 + 弱证据），这里不再叠加第二套
    kpsScoreMean 常数判定——rec["gate"] 就是 verdict["bad"]，复制一份阈值只会在 config 改地板后
    与闸门打架（T7）。
    """
    if rec["accepted"]:
        return None
    parts = list(rec["gate"] or [])
    return "; ".join(parts) if parts else "dropped"


def degenerate_box(bbox, img_w, img_h, geom):
    """检测框级预筛（fail-closed，不需要 pose 就能判死的）：整帧高/宽包死、或面积超闸门上限。

    依据 .dev 报告：这类框（几乎等于整个窗口）pose 出来 21 点会塌成一点（chainOverPalm 0.0000），
    却按分数排在前面吃掉 pose 预算，让真正的手排不到。这里是「少做一次无意义 pose」，
    不改 21 点闸门语义（闸门仍会对每只真的 pose 过的候选逐条判定）。
    """
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return "degenerate: 空框"
    if (bbox[3] - bbox[1]) >= 0.95 * img_h:
        return "degenerate: 框高 ≥95% 画面高"
    if (bbox[2] - bbox[0]) >= 0.95 * img_w:
        return "degenerate: 框宽 ≥95% 画面宽"
    area_ratio = box_area(bbox) / float(max(1, img_w * img_h))
    if area_ratio > float(geom["max_area_ratio"]):
        return "degenerate: areaOverFrame %.4f > %.2f" % (area_ratio, float(geom["max_area_ratio"]))
    return None


def verify_window(pose, img, cands, thr, geom, done, need):
    """单窗口按需 pose + 闸门：只按分数取最前面的候选，凑够就停。

    done = 已经「过闸门并被接受」的手框：只有它们才挡住同手重验。被闸门拒绝的框不挡（真机 mid 窗口
    实测：先 pose 到的整幅伪框与真手重叠 0.735，旧实现据此把真手判成 alreadyAccepted 丢掉）。
    need = 整帧还缺几只通过闸门的手；本窗口最多 pose POSE_TRIES_PER_WINDOW 次，且凑满 need 就停。
    没有全帧共享预算、没有 rank 截断——一个窗口失败吃不掉后一个窗口的机会。
    """
    recs = []
    cands = nms(cands)                       # nms 保序：调用方已按分数降序
    h, w = img.shape[:2]
    poses, got = 0, 0
    for cand in cands:
        if not cand["aboveThr"]:
            cand["dropReason"] = "score %.4f < DET_SCORE_THR %.2f" % (cand["score"], DET_SCORE_THR)
            continue
        bad = degenerate_box(cand["bbox"], w, h, geom)
        if bad:
            cand["dropReason"] = bad
            continue
        if need - got <= 0:
            cand["dropReason"] = "已凑满 %d 只手，本帧不再需要" % MAX_HANDS
            continue
        if poses >= POSE_TRIES_PER_WINDOW:
            cand["dropReason"] = "本窗口 pose 用尽(%d 次)" % POSE_TRIES_PER_WINDOW
            continue
        if any(overlap_of(cand["bbox"], b) > 0.5 for b in done):
            cand["dropReason"] = "alreadyAccepted(同手已过闸门)"
            continue
        rec = hand_record(pose, img, cand, thr, geom)
        poses += 1
        rec["dropReason"] = _reason(rec)
        cand["dropReason"] = rec["dropReason"]
        cand["verified"] = {k: rec[k] for k in ("kpsScoreMean", "kpsMin", "kpsStrong", "kpsWeakIdx",
                                                "accepted", "weak", "gate", "hard", "soft",
                                                "pose_ms", "handedness")}
        recs.append(rec)
        if rec["accepted"]:
            done.append(cand["bbox"])
            got += 1
    return recs, poses, cands


def run(det, pose, img, tag, thr, geom, truths=None, windows=True, plan=None):
    """一帧：按窗口顺序（整帧 → 左右半幅兜底）检测 → 逐候选闸门 → 凑满 2 只手立即跳出。"""
    t_all = time.perf_counter()
    h, w = img.shape[:2]
    wins = plan if plan is not None else (windows_of(img) if windows else [("full", 0, 0, w, h)])
    verified, diag_windows = [], []
    det_ms, pose_ms, poses_used = 0.0, 0.0, 0
    stop_reason = "windows_exhausted"
    for name, x0, y0, x1, y1 in wins:
        local, meta = det.detect(img[y0:y1, x0:x1], name)
        det_ms += meta["det_ms"]
        cands = []
        for i, c in enumerate(local):
            cand = dict(c, bbox=[c["bbox"][0] + x0, c["bbox"][1] + y0,
                                 c["bbox"][2] + x0, c["bbox"][3] + y0], rank=i, window=name)
            cand["clipped"] = clip_flags(cand["bbox"], (x0, y0, x1, y1), w, h)
            cands.append(cand)
        done = verified_bboxes(verified)
        need = max(1, MAX_HANDS - len(done))
        recs, poses, cands = verify_window(pose, img, cands, thr, geom, done, need)
        poses_used += poses
        pose_ms += sum(r["pose_ms"] for r in recs)
        verified.extend(recs)
        diag_windows.append({"window": name, "rect": [x0, y0, x1, y1],
                             "det_ms": meta["det_ms"], "rows": meta["rows"],
                             "scoreMax": meta["scoreMax"], "scale": meta["scale"],
                             "poses": poses, "need": need,
                             "cands": [{k: c[k] for k in ("bbox", "score", "aboveThr", "clipped",
                                                          "rank", "dropReason", "verified")
                                        if k in c} for c in cands]})
        hands = accept([v for v in verified if v["accepted"]])
        if len(hands) >= MAX_HANDS:
            stop_reason = "hands2@%s" % name
            break
    hands = accept([v for v in verified if v["accepted"]])
    used = {}
    for r in hands:
        used[r["window"]] = used.get(r["window"], 0) + 1
    ran = [d["window"] for d in diag_windows]
    if not windows:
        hit_mode = "full_only"
    else:
        hit_mode = "full_only" if ran == ["full"] else "half_fallback"
    rec = {"image": tag, "imageSize": [int(w), int(h)], "handCount": len(hands),
           "handsFull": hands,
           "hands": [{k: hh[k] for k in ("bbox", "det_score", "kpsStrong", "kpsWeakIdx",
                                         "kpsScoreMean", "kpsMin", "pose_ms", "handedness",
                                         "gate", "weak", "window", "clipped")} for hh in hands],
           "kpsInsideImage": [all(-1 <= p[0] <= w + 1 and -1 <= p[1] <= h + 1 for p in hh["kps21"])
                              for hh in hands],
           "rejected": [{k: v[k] for k in ("bbox", "det_score", "kpsScoreMean", "kpsMin", "gate",
                                           "accepted", "window", "clipped", "dropReason")}
                        for v in verified if not v["accepted"]],
           "windowsPasses": ran, "windows_used": used, "hitMode": hit_mode,
           "stopReason": stop_reason,
           "nCandGeThr": sum(1 for d in diag_windows for c in d["cands"] if c["aboveThr"]),
           "nVerified": len(verified),
           "det_ms": round(det_ms, 3), "pose_ms": round(pose_ms, 3),
           "posesUsed": poses_used,
           "total_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
           "diagnostics": {"windows": diag_windows,
                           "windowOverlap": window_overlap(img),
                           # 与 py/hand_track_two.py 的 diagnostics 契约统一：detect 模式没有 track，
                           # 但这两个键必须存在且为空列表（调用方 camera_two_hand_check 会一起读）。
                           "tracks": [], "pruned": []},
           "passes": [{k: d[k] for k in ("window", "rect", "det_ms", "rows", "scoreMax", "scale",
                                         "poses")} for d in diag_windows]}
    if len(hands) == 2:
        rec["bboxOverlapArea"] = round(inter_area(hands[0]["bbox"], hands[1]["bbox"]), 2)
    if truths:
        rec["drift"] = drift(hands, truths)
    return rec


def verified_bboxes(verified):
    """已过闸门并被接受的手框（只有它们才允许挡住同手的后续重验）。"""
    return [v["bbox"] for v in verified if v["accepted"]]


def hc(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def drift(hands, truths):
    """检测框对真值的中心漂移 + 四边差（按中心最近配对，避免靠分数序错配左右手）。"""
    pairs = []
    for hh in hands:
        i = min(range(len(truths)), key=lambda k: sum((a - b) ** 2 for a, b in
                                                      zip(hc(hh["bbox"]), hc(truths[k]["bbox"]))))
        t = truths[i]
        pairs.append({"detBbox": hh["bbox"], "truthSide": t.get("side"),
                      "truthRecipe": t.get("recipe"), "truthBbox": t["bbox"],
                      "centerDistPx": round(sum((a - b) ** 2 for a, b in
                                                zip(hc(hh["bbox"]), hc(t["bbox"]))) ** 0.5, 2),
                      "edgePx": [round(abs(a - b), 2) for a, b in zip(hh["bbox"], t["bbox"])]})
    out = {"pairs": pairs}
    if pairs:
        out["maxCenterDistPx"] = round(max(p["centerDistPx"] for p in pairs), 2)
        out["maxEdgePx"] = round(max(max(p["edgePx"]) for p in pairs), 2)
    return out


def blur_bg(base, size):
    """原图放大铺满 + 高斯模糊作自然底。"""
    cw, ch = size
    h, w = base.shape[:2]
    s = max(cw / w, ch / h)
    bg = np.asarray(Image.fromarray(base).resize((max(cw, int(w * s)), max(ch, int(h * s))),
                                                Image.Resampling.BILINEAR))
    return np.ascontiguousarray(
        np.asarray(Image.fromarray(bg).filter(ImageFilter.GaussianBlur(14)))[:ch, :cw].copy())


def rot_tile(tile, box, angle):
    """绕 tile 中心旋转 ±angle（PIL expand），返回新 tile 与变换后的真值框（tile 内坐标）。

    方向约定（T9）：PIL 的 rotate(+angle) 在 y 轴向上的视觉坐标里是逆时针，落到 y 向下的图像坐标就是
    M(θ)=[[cosθ, sinθ], [-sinθ, cosθ]]；而 `pts @ rot.T` 施加的是 [[cosθ, -sinθ], [sinθ, cosθ]]。
    因此点变换必须取 a = -angle，否则真值框朝反方向转，build_variant 回算的标签与贴图不一致。
    """
    h, w = tile.shape[:2]
    pil = Image.fromarray(tile).rotate(angle, expand=True, resample=Image.Resampling.BICUBIC,
                                       fillcolor=(DET_PAD, DET_PAD, DET_PAD))
    nw, nh = pil.size
    a = np.deg2rad(-angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    pts = (pts - np.array([w / 2.0, h / 2.0])) @ rot.T + np.array([nw / 2.0, nh / 2.0])
    return np.asarray(pil), [float(pts[:, 0].min()), float(pts[:, 1].min()),
                             float(pts[:, 0].max()), float(pts[:, 1].max())]


def paste(canvas, tile, x, y, feather=10):
    """羽化贴图（边缘 10 px 线性混合），返回实际落位矩形。"""
    h, w = min(tile.shape[0], canvas.shape[0] - y), min(tile.shape[1], canvas.shape[1] - x)
    t = tile[:h, :w]
    m = np.ones((h, w), dtype=np.float32)
    f = max(0, min(feather, h // 4, w // 4))
    if f:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        m[:f] *= ramp[:, None]
        m[-f:] *= ramp[::-1][:, None]
        m[:, :f] *= ramp[None, :]
        m[:, -f:] *= ramp[::-1][None, :]
    m = np.clip(m, 0.0, 1.0)[..., None]
    canvas[y:y + h, x:x + w] = (t * m + canvas[y:y + h, x:x + w] * (1 - m)).astype(np.uint8)
    return [x, y, x + w, y + h]


def _crop_tile(base, box, margin=0.06):
    """手框（外扩 margin）裁片 → (crop, 裁片内手框)。"""
    h, w = base.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0 = max(0, int(round(box[0] - bw * margin)))
    y0 = max(0, int(round(box[1] - bh * margin)))
    x1 = min(w, int(round(box[2] + bw * margin)))
    y1 = min(h, int(round(box[3] + bh * margin)))
    return base[y0:y1, x0:x1], [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]


def _neutral_bg(size, val=DET_PAD, noise=6.0, seed=3):
    """中性灰底（letterbox pad 同色）+ 轻度噪声：贴边用例的底不掺任何手/手臂纹理。

    取原图任一区域放大模糊都会把手臂一起带进底里（实测左窗口出现 0.92 分的整窗口假框，
    白占 pose 预算），所以贴边回归用纯中性底，只留贴上去的那只手。
    """
    cw, ch = size
    rng = np.random.default_rng(seed)
    base = np.full((ch, cw, 3), float(val), dtype="float32")
    return np.clip(base + rng.normal(0.0, noise, base.shape), 0, 255).astype("uint8")


def _bg_patch(base, box, size, pad=8, blur=10):
    """手框以外最大矩形 → 拉伸铺满 → 模糊：合成图的底不含「另一只糊掉的手」。

    直接用整图放大模糊会把原图那只手一起糊进背景，检测器会把它当候选，白占 pose 预算
    （.dev 报告里旧做法的边缘用例首个候选是背景糊手 0.71 分）。这里改从手框外取底。
    """
    h, w = base.shape[:2]
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(w, int(box[2]) + pad), min(h, int(box[3]) + pad)
    regions = [base[:, :x0], base[:, x1:], base[:y0, :], base[y1:, :]]
    regions = [r for r in regions if r.shape[0] >= 48 and r.shape[1] >= 48]
    if not regions:
        return blur_bg(base, size)
    src = max(regions, key=lambda r: r.shape[0] * r.shape[1])
    cw, ch = size
    scaled = np.asarray(Image.fromarray(src).resize((cw, ch), Image.Resampling.BILINEAR))
    blurred = np.asarray(Image.fromarray(scaled).filter(ImageFilter.GaussianBlur(blur)))
    return np.array(blurred, copy=True)                # 可写：贴图要原地改这块底


def build_variant(base, ref_box, path=VARIANT, margin=0.05):
    """变体合成图：同一张手裁片按不同缩放 + ±20° 旋转贴到无手模糊底，落盘并回算真值框。"""
    crop, local = _crop_tile(base, ref_box, margin)
    cw, chh = VARIANT_SIZE
    canvas = _bg_patch(base, ref_box, (cw, chh))
    truths, pastes = [], []
    for side, scale, ang, px_, py_ in VARIANT_SPEC:
        tnw = max(1, int(round(crop.shape[1] * scale)))
        tnh = max(1, int(round(crop.shape[0] * scale)))
        tile = np.asarray(Image.fromarray(crop).resize((tnw, tnh), Image.Resampling.BILINEAR))
        lbox = [local[0] * scale, local[1] * scale, local[2] * scale, local[3] * scale]
        rt, rbox = rot_tile(tile, lbox, ang)
        pb = paste(canvas, rt, px_, py_)
        truths.append({"side": side, "recipe": "%.2fx %+ddeg" % (scale, ang),
                       "bbox": [round(pb[0] + rbox[0], 2), round(pb[1] + rbox[1], 2),
                                round(pb[0] + rbox[2], 2), round(pb[1] + rbox[3], 2)]})
        pastes.append({"side": side, "scale": scale, "angle": ang, "pasteRect": pb,
                       "tileSize": [int(rt.shape[1]), int(rt.shape[0])]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(canvas).save(path)
    return canvas, truths, pastes


def build_edge_fixture(base, hand_box, path=EDGE_FIXTURE, size=(1280, 720), margin=EDGE_MARGIN,
                       hand_height_frac=0.75):
    """贴边合成图：手贴到 1280x720 画布最右侧、右手框边距只剩 margin px（手本身不外溢）。

    贴图落位按「手框右边 = 画布宽 - margin」反算，裁片右侧那圈留白因此被画布裁掉，
    模拟真机上「手举到画面右边缘」的情形。手按 hand_height_frac × 画布高缩放：
    用户真机两手框高 572/597 px / 720 = 79%/83%，按原尺寸直接贴会贴出一只比真机小一半的手，
    再现不了真机那种「框分 0.10~0.34 但 21 点全强点」的分布。
    """
    crop, local = _crop_tile(base, hand_box, 0.06)
    cw, chh = size
    hand_h = max(1.0, float(hand_box[3] - hand_box[1]))
    s = (float(chh) * float(hand_height_frac)) / hand_h
    tw, th = max(1, int(round(crop.shape[1] * s))), max(1, int(round(crop.shape[0] * s)))
    tile = np.asarray(Image.fromarray(crop).resize((tw, th), Image.Resampling.BILINEAR))
    local = [v * s for v in local]
    canvas = _neutral_bg((cw, chh))
    px = int(cw - margin - local[2])
    py = max(0, int((chh - th) // 2))
    rect = paste(canvas, tile, px, py)
    truth = [rect[0] + local[0], rect[1] + local[1], rect[0] + local[2], rect[1] + local[3]]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(canvas).save(path)
    return canvas, [round(float(v), 2) for v in truth], rect


def shift_image(img, dx, dy, noise=1.2, seed=7):
    """整图平移 (dx,dy) + 轻度传感器噪声（边缘复制补边，不引入黑边/环绕）。"""
    h, w = img.shape[:2]
    pad = np.pad(img, ((8, 8), (8, 8), (0, 0)), mode="edge")
    out = pad[8 - dy:8 - dy + h, 8 - dx:8 - dx + w].copy()
    if noise:
        rng = np.random.default_rng(seed)
        out = np.clip(out.astype("float32") + rng.normal(0.0, noise, out.shape), 0, 255).astype("uint8")
    return out


def load(path):
    with Image.open(path) as pil:
        return np.asarray(pil.convert("RGB"))


def parity_boxes(a, b, min_score=None, score_tol=0.01, top_score=0.15):
    """两组 dets（[m,5]）逐点比对：按 score 就近配对，再报框坐标/score 最大偏差。

    - 全量对照：低分候选（0.07~0.15）在 fp16 下分数几乎连续，容易出现「分数相近但根本不是同一框」的
      配对，所以同时给 top 口径。
    - top 口径：只看 score ≥ top_score 的强框（真正会进闸门的那些），偏差才有解释力。
    """
    if min_score is not None:
        a, b = a[a[:, 4] >= min_score], b[b[:, 4] >= min_score]
    aa = a[np.argsort(-a[:, 4], kind="stable")] if len(a) else a
    bb = b[np.argsort(-b[:, 4], kind="stable")] if len(b) else b
    used, dbox, dscore, pairs, top = set(), [], [], 0, []
    for row in aa:
        best = None
        for j, cand in enumerate(bb):
            if j in used:
                continue
            d = abs(float(row[4]) - float(cand[4]))
            if best is None or d < best[0]:
                best = (d, j)
        if best is None or best[0] > score_tol:
            continue
        used.add(best[1])
        pairs += 1
        dev = float(np.abs(row[:4] - bb[best[1]][:4]).max())
        dbox.append(dev)
        dscore.append(best[0])
        if row[4] >= top_score:
            top.append(dev)
    out = {"rowsA": int(len(aa)), "rowsB": int(len(bb)), "rowsMatch": len(aa) == len(bb),
           "pairs": int(pairs), "unmatchedA": int(len(aa) - pairs),
           "unmatchedB": int(len(bb) - pairs),
           "maxBoxPx": round(max(dbox), 4) if dbox else 0.0,
           "maxScore": round(max(dscore), 6) if dscore else 0.0,
           "topPairs": len(top),
           "maxBoxPxTop": round(max(top), 4) if top else 0.0}
    return out


class OrtPreNms:
    """py/engines/rtmdet_hand_pre_nms.onnx（fp32 截断图）上的 onnxruntime 会话。

    用途：验证 det_nms 复刻是否与原图 ONNX NMS 一致（同一份 fp32 张量 → numpy 后处理 vs 原图 dets）。
    """

    def __init__(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(PRE_NMS_ONNX, opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.idx = {n: i for i, n in enumerate(self.out_names)}

    def dets(self, tensor):
        outs = self.sess.run(None, {self.inp.name: tensor})
        boxes = np.asarray(outs[self.idx["boxes"]], dtype="float32").reshape(-1, 4)
        scores = np.asarray(outs[self.idx["scores"]], dtype="float32").reshape(-1)
        return det_nms(boxes, scores)


def parity_report(det, imgs):
    """TRT fp16(截断引擎 + numpy NMS) vs onnxruntime 原图 dets 的逐点偏差 + 复刻自检。"""
    res = {"method": ("同一张 320x320 预处理张量分别喂 TRT 截断引擎与 ORT 原图；框坐标按分数降序配对，"
                      "偏差单位＝320 输入像素（同时折算到原图像素）"),
           "trtBackend": det.backend, "cases": []}
    if det.backend != "trt":
        res["error"] = "TRT 引擎不可用，跳过对照：" + str(det.error)
        return res
    ort = Detector(backend="ort")
    pre = OrtPreNms()
    for tag, img in imgs:
        tensor, px, py, scale = det.tensor(img)
        d_ort = ort.raw_dets(tensor)
        d_pre = pre.dets(tensor)
        d_trt = det.raw_dets(tensor)
        case = {"image": tag, "scale": round(scale, 6), "pad": [int(px), int(py)],
                "rowsRaw": {"ort": int(len(d_ort)), "numpyNms": int(len(d_pre)),
                            "trt": int(len(d_trt))},
                "numpyNmsVsOrt": parity_boxes(d_pre, d_ort, DET_SCORE_THR),
                "trtFp16VsOrt": parity_boxes(d_trt, d_ort, DET_SCORE_THR)}
        for key in ("numpyNmsVsOrt", "trtFp16VsOrt"):
            case[key]["maxBoxPxOnImage"] = round(case[key]["maxBoxPx"] / scale, 3)
            case[key]["maxBoxPxTopOnImage"] = round(case[key].get("maxBoxPxTop", 0.0) / scale, 3)
        res["cases"].append(case)
    res["maxBoxPxOnImage"] = max((c["trtFp16VsOrt"]["maxBoxPxOnImage"] for c in res["cases"]),
                                 default=None)
    res["maxBoxPxTopOnImage"] = max((c["trtFp16VsOrt"]["maxBoxPxTopOnImage"] for c in res["cases"]),
                                    default=None)
    res["maxScoreDev"] = max((c["trtFp16VsOrt"]["maxScore"] for c in res["cases"]), default=None)
    res["numpyNmsExact"] = all(c["numpyNmsVsOrt"]["maxBoxPx"] <= 0.01
                               and c["numpyNmsVsOrt"]["maxScore"] <= 1e-5
                               and c["numpyNmsVsOrt"]["rowsMatch"] for c in res["cases"])
    return res


def stats(recs):
    """口径：det_ms 只算检测（forward 同步后停表）、pose_ms 只算 pose、total_ms 为整帧。"""
    dets = [r["det_ms"] for r in recs]
    poses = [r["pose_ms"] for r in recs]
    tots = [r["total_ms"] for r in recs]
    modes, used, ran = {}, {}, {}
    for r in recs:
        modes[r["hitMode"]] = modes.get(r["hitMode"], 0) + 1
        for k, v in r["windows_used"].items():
            used[k] = used.get(k, 0) + v
        for w in r["windowsPasses"]:
            ran[w] = ran.get(w, 0) + 1
    n = max(1, len(recs))
    return {"frames": len(recs),
            "detMsMedian": round(statistics.median(dets), 3) if dets else None,
            "poseMsMedian": round(statistics.median(poses), 3) if poses else None,
            "totalMsMedian": round(statistics.median(tots), 3) if tots else None,
            "hitModeCounts": modes, "fullOnlyRatio": round(modes.get("full_only", 0) / n, 4),
            "halfFallbackRatio": round(modes.get("half_fallback", 0) / n, 4),
            "windowsUsedHands": used, "windowsRun": ran}


def compact(rec):
    """单图紧凑视图（stdout 单行有 6000 字符上限，21 点全量只落 .dev 报告）。"""
    if not rec:
        return None
    out = {"image": rec["image"], "size": rec["imageSize"], "handCount": rec["handCount"],
           "nCandGeThr": rec["nCandGeThr"], "nVerified": rec["nVerified"],
           "windows_run": rec["windowsPasses"], "windows_used": rec["windows_used"],
           "hitMode": rec["hitMode"], "stopReason": rec["stopReason"],
           "det_ms": rec["det_ms"], "pose_ms": rec["pose_ms"], "total_ms": rec["total_ms"],
           "kpsInsideImage": rec["kpsInsideImage"],
           "hands": [{"bbox": h["bbox"], "det_score": h["det_score"], "kpsStrong": h["kpsStrong"],
                      "kpsScoreMean": h["kpsScoreMean"], "window": h["window"],
                      "clipped": h["clipped"], "pose_ms": h["pose_ms"],
                      "gate": h["gate"], "weak": h["weak"],
                      "handedness": {k: h["handedness"][k] for k in
                                     ("label", "confidence", "cross", "sinTheta")}}
                     for h in rec["hands"]],
           "windows": [{"w": d["window"], "det_ms": d["det_ms"], "rows": d["rows"],
                        "scoreMax": d["scoreMax"], "poses": d["poses"],
                        "cands": [[round(c["score"], 4), c.get("rank"),
                                   "".join(c["clipped"]),
                                   (c.get("verified") or {}).get("accepted"),
                                   (c.get("dropReason") or "")[:48]] for c in d["cands"][:3]]}
                       for d in rec["diagnostics"]["windows"]]}
    if "bboxOverlapArea" in rec:
        out["bboxOverlapArea"] = rec["bboxOverlapArea"]
    if rec.get("drift"):
        out["drift"] = [{"side": p["truthSide"], "centerDistPx": p["centerDistPx"],
                         "edgeMaxPx": round(max(p["edgePx"]), 2)} for p in rec["drift"]["pairs"]]
    return out


def handedness_evidence(single, two, variant):
    """手性证据：逐手叉积符号 + 单手镜像对照（证明判据对手性敏感）。"""
    ev = {"perHand": [], "mirrorControl": None}
    for rec in (two, variant):
        if not rec:
            continue
        for hh in rec["hands"]:
            ev["perHand"].append({"image": os.path.basename(rec["image"]), "bbox": hh["bbox"],
                                  "label": hh["handedness"]["label"],
                                  "confidence": hh["handedness"]["confidence"],
                                  "cross": hh["handedness"]["cross"],
                                  "sinTheta": hh["handedness"]["sinTheta"]})
    if single["handsFull"]:
        pts = single["handsFull"][0]["kps21"]
        a = hn.hn_compute_handedness(pts)
        b = hn.hn_compute_handedness(hn.hn_mirror(pts, single["imageSize"][0]))
        ev["mirrorControl"] = {"orig": {"label": a["label"], "cross": a["cross"]},
                               "mirrored": {"label": b["label"], "cross": b["cross"]},
                               "flipped": a["label"] != b["label"]}
    labels = [h["label"] for h in ev["perHand"]]
    ev["sameSide"] = (len(set(labels)) == 1) if len(labels) >= 2 else None
    return ev


def realtime(rec):
    """实时可行性：末位帧实测 det_ms/pose_ms 对 30 fps 预算的直接对照（不再用估算倍数）。"""
    budget = 1000.0 / CAMERA_FPS
    return {"basis": os.path.basename(rec["image"]), "cam30BudgetMs": round(budget, 1),
            "detMs": rec["det_ms"], "poseMs": rec["pose_ms"], "totalMs": rec["total_ms"],
            "fits30fps": rec["total_ms"] <= budget,
            "fusionMsAssumed": FRAME_FUSION_MS,
            "verdict": ("实测整帧 %.2f ms ≤ %.1f ms 预算 → 30 fps 够用"
                        % (rec["total_ms"], budget)) if rec["total_ms"] <= budget else
                       ("实测整帧 %.2f ms > %.1f ms 预算 → 掉出 30 fps，需要收紧 pose 预算或窗口数"
                        % (rec["total_ms"], budget))}


def _rel(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def _kps_bbox(rec, idx=0):
    if not rec["handsFull"]:
        return None
    pts = rec["handsFull"][idx]["kps21"]
    return [min(p[0] for p in pts), min(p[1] for p in pts),
            max(p[0] for p in pts), max(p[1] for p in pts)]


def edge_runs(det, pose, img, truth, thr, geom):
    """贴边回归：同一张贴边图按 ±4 px 平移 + 噪声重跑 EDGE_REPEATS 次。

    逐次记录手框与「是否被画面裁切」（平移后右手框超出画布 = 真机上被画面切掉，任何窗口都救不回来），
    稳定性命中率只在「手完整落在画面内」的那些次数上算，被画面切掉的单列。
    """
    jitters = [(0, 0), (3, 0), (-3, 2), (4, -2), (-4, -3)]
    runs, recs = [], []
    for i, (dx, dy) in enumerate(jitters[:EDGE_REPEATS]):
        frame = shift_image(img, dx, dy, seed=100 + i)
        tag = "edge#%d(%+d,%+d)" % (i, dx, dy)
        rec = run(det, pose, frame, tag, thr, geom)
        recs.append(rec)
        w = rec["imageSize"][0]
        truth_j = [truth[0] + dx, truth[1] + dy, truth[2] + dx, truth[3] + dy]
        hit = [h for h in rec["hands"] if h["bbox"][2] >= w - 24]
        runs.append({"i": i, "shift": [dx, dy], "handCount": rec["handCount"],
                     "edgeHit": len(hit), "bboxes": [h["bbox"] for h in rec["hands"]],
                     "truth": truth_j, "truthInsideFrame": truth_j[2] <= w - 0.5,
                     "windows_run": rec["windowsPasses"], "windows_used": rec["windows_used"],
                     "hitMode": rec["hitMode"], "det_ms": rec["det_ms"],
                     "total_ms": rec["total_ms"],
                     "hands": [[h["det_score"], h["kpsStrong"], h["kpsScoreMean"], h["window"],
                                h["clipped"]] for h in rec["hands"]],
                     "rejected": [[r["det_score"], r["kpsScoreMean"], r["window"], r["clipped"],
                                   (r["dropReason"] or "")[:60]] for r in rec["rejected"]],
                     "diagnostics": rec["diagnostics"],
                     "candReasons": [[c.get("rank"), round(c["score"], 4), "".join(c["clipped"]),
                                      (c.get("verified") or {}).get("accepted"),
                                      (c.get("dropReason") or "")[:80]]
                                     for d in rec["diagnostics"]["windows"] for c in d["cands"][:4]]})
    return runs, recs


def camera_smoke(recs):
    """不开摄像头也能验的一段：真机每帧走的 camera_two_hand_check 聚合函数吃得下新 rec。

    只 import 模块（该模块 import 无摄像头/无窗口/无会话副作用），把 fixture 的 rec 走一遍
    cthc_frame_record → cthc_windows_used / cthc_count / cthc_drop_reasons / cthc_key。
    """
    import camera_two_hand_check as cthc
    frames = [cthc.cthc_frame_record(r, i + 1) for i, r in enumerate(recs)]
    return {"frames": len(frames),
            "windowsUsed": cthc.cthc_windows_used(frames),
            "hitModeCounts": cthc.cthc_count(f["hit_mode"] for f in frames),
            "dropReasons": cthc.cthc_drop_reasons(frames),
            "bestKey": list(cthc.cthc_key(frames[0])) if frames else None,
            "medians": {"det": round(statistics.median(f["det_ms"] for f in frames), 3),
                        "pose": round(statistics.median(f["pose_ms"] for f in frames), 3),
                        "total": round(statistics.median(f["total_ms"] for f in frames), 3)}}


def main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "checks": {},
           "threshold": {"det_score": DET_SCORE_THR}}
    try:
        base = load(IMG)
        t0 = time.perf_counter()
        det, pose = Detector(), Pose()
        res["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        thr, geom = di.gate_thresholds(), di.gate_config()   # py/config.json：detect_min_score / kps_min_score
        res["threshold"].update({"gate_kps_min": thr[1], "gate_detect_min": thr[0], "geom": geom,
                                 "kps_mean_min": di.gate_floor(geom, "spawn")[1],
                                 "iouThrPy": IOU_THR, "maxHands": MAX_HANDS,
                                 "poseTriesPerWindow": POSE_TRIES_PER_WINDOW,
                                 "poseTriesFrameUpperBound": POSE_TRIES_PER_WINDOW * 3,
                                 "stopOnHands": MAX_HANDS})
        res["detector"] = {"backend": det.backend,
                           "engine": _rel(DET_ENGINE) if det.backend == "trt" else None,
                           "engineBytes": getattr(det, "engine_bytes", None),
                           "ortFallbackError": det.error, "inputShape": det.input_shape,
                           "outputs": det.out_names,
                           "postprocess": {"nmsScore": DET_NMS_SCORE, "nmsIou": DET_NMS_IOU,
                                           "nmsMaxBoxes": DET_NMS_MAX, "keep": DET_KEEP,
                                           "detScoreThr": DET_SCORE_THR,
                                           "source": "原图 ONNX NonMaxSuppression initializer"}}
        res["pose"] = {"engine": _rel(POSE_ENGINE), "bytes": pose.engine_bytes,
                       "inputShape": pose.input_shape, "outNames": pose.out_names}
        run(det, pose, base, "warmup", thr, geom, windows=False)   # 会话首次前向不计时

        single = run(det, pose, base, "py/fixtures/hand.png", thr, geom)
        print(json.dumps(compact(single), ensure_ascii=True), flush=True)
        canvas = load(SYNTH)
        two = run(det, pose, canvas, _rel(SYNTH), thr, geom, truths=SYNTH_TRUTH)
        print(json.dumps(compact(two), ensure_ascii=True), flush=True)
        portrait = run(det, pose, load(SYNTH_PORTRAIT), _rel(SYNTH_PORTRAIT), thr, geom)
        print(json.dumps({"image": portrait["image"], "size": portrait["imageSize"],
                          "handCount": portrait["handCount"],
                          "rejected": [[r["det_score"], r["kpsScoreMean"], r["gate"]]
                                       for r in portrait["rejected"]],
                          "windows_run": portrait["windowsPasses"]},
                         ensure_ascii=True), flush=True)

        ref = _kps_bbox(single)
        res["singleHandKpsBbox"] = [round(v, 2) for v in ref] if ref else None
        variant = None
        if ref:
            vc, vtruth, vpaste = build_variant(base, ref)
            res["variantSpec"] = {"fixture": _rel(VARIANT), "size": list(VARIANT_SIZE),
                                  "pastes": vpaste, "truth": vtruth}
            variant = run(det, pose, vc, _rel(VARIANT), thr, geom, truths=vtruth)
            print(json.dumps({"image": variant["image"], "handCount": variant["handCount"],
                              "windows_used": variant["windows_used"],
                              "hitMode": variant["hitMode"],
                              "det_ms": variant["det_ms"], "total_ms": variant["total_ms"],
                              "hands": [[h["det_score"], h["kpsStrong"], h["window"],
                                         h["handedness"]["label"]] for h in variant["hands"]],
                              "candReasons": [[d["window"],
                                               [[round(c["score"], 4), "".join(c["clipped"]),
                                                 (c.get("verified") or {}).get("accepted"),
                                                 (c.get("dropReason") or "")[:40]]
                                                for c in d["cands"][:4]]]
                                              for d in variant["diagnostics"]["windows"]]},
                             ensure_ascii=True), flush=True)

        edge_img, edge_truth, edge_rect = build_edge_fixture(base, ref) if ref else (None, None, None)
        if edge_img is not None:
            runs, edge_recs = edge_runs(det, pose, edge_img, edge_truth, thr, geom)
            inside = [r for r in runs if r["truthInsideFrame"]]
            cut = [r for r in runs if not r["truthInsideFrame"]]
            res["edge"] = {"fixture": _rel(EDGE_FIXTURE), "size": list(edge_img.shape[1::-1]),
                           "truthBbox": edge_truth, "pasteRect": edge_rect,
                           "marginPx": EDGE_MARGIN, "repeats": EDGE_REPEATS, "runs": runs,
                           "stableHits": sum(1 for r in inside if r["edgeHit"] >= 1),
                           "stableRuns": len(inside),
                           "frameCutHits": sum(1 for r in cut if r["edgeHit"] >= 1),
                           "frameCutRuns": len(cut),
                           "windowPlan": window_overlap(edge_img)}
            print(json.dumps({"edge": {k: res["edge"][k] for k in
                                       ("truthBbox", "stableHits", "stableRuns", "frameCutHits",
                                        "frameCutRuns", "marginPx")},
                              "runs": [[r["shift"], r["handCount"], r["edgeHit"],
                                        r["truthInsideFrame"], r["bboxes"]] for r in runs]},
                             ensure_ascii=True), flush=True)
        else:
            edge_recs = []

        res["parity"] = parity_report(det, [(t, i) for t, i in
                                            (("py/fixtures/hand.png", base),
                                             ("J_blur_880x660(双手)", canvas),
                                             ("edge_right_1280x720", edge_img)) if i is not None])
        det_ort = Detector(backend="ort")
        ort_imgs = [("single", base), ("two", canvas)] + ([("edge", edge_img)] if edge_img is not None else [])
        res["ortCompare"] = {}
        for tag, img in ort_imgs:
            r = run(det_ort, pose, img, "ort:" + tag, thr, geom)
            res["ortCompare"][tag] = {"handCount": r["handCount"],
                                      "bboxes": [h["bbox"] for h in r["hands"]],
                                      "windows_run": r["windowsPasses"],
                                      "rejected": [[x["det_score"], x["kpsScoreMean"], x["window"],
                                                    (x["dropReason"] or "")[:60]]
                                                   for x in r["rejected"]],
                                      "det_ms": r["det_ms"], "total_ms": r["total_ms"]}

        recs = [r for r in (single, two, portrait, variant) if r] + list(edge_recs)
        res["stats"] = stats(recs)
        res["windowPlan"] = window_overlap(base)
        res["run_fixture_single"] = single
        res["run_synth_two"] = two
        res["run_synth_portrait"] = portrait
        res["run_synth_variant"] = variant
        res["run_edge_runs"] = [r for r in (res.get("edge") or {}).get("runs", [])]
        res["handedness_evidence"] = handedness_evidence(single, two, variant)
        res["realtime"] = realtime(two)

        res["cameraSmoke"] = camera_smoke([single, two] + list(edge_recs))
        ort_cmp = res["ortCompare"]
        trt_same = all(ort_cmp[k]["handCount"] == n for k, n in
                       (("single", single["handCount"]), ("two", two["handCount"])))
        par = res["parity"]
        res["checks"] = {
            "singleFixture_oneHand": single["handCount"] == 1,
            "singleFixture_21strong": bool(single["hands"] and single["hands"][0]["kpsStrong"] == 21),
            "twoHandsJ_two": two["handCount"] == 2,
            "variantSynth_two": bool(variant and variant["handCount"] == 2),
            "portraitTwoHands_documented": {"handCount": portrait["handCount"],
                                            "note": "482x618 竖幅既有合成图：闸门全部拒绝，"
                                                    "逐候选原因见报告（不作为通过项）"},
            "edgeStable": bool(res.get("edge")) and res["edge"]["stableHits"] == res["edge"]["stableRuns"],
            "edgeFrameCut": ({"hits": res["edge"]["frameCutHits"], "runs": res["edge"]["frameCutRuns"]}
                             if res.get("edge") else None),
            "kpsInsideImage": all(all(r["kpsInsideImage"]) for r in recs),
            "numpyNmsMatchesOrt": par.get("numpyNmsExact"),
            "trtFp16BoxDevOnImagePx": par.get("maxBoxPxOnImage"),
            "trtFp16BoxDevTopOnImagePx": par.get("maxBoxPxTopOnImage"),
            "trtFp16ScoreDev": par.get("maxScoreDev"),
            "trtHandCountsMatchOrt": bool(trt_same),
            "ortEdgeHandCount": ort_cmp["edge"]["handCount"] if "edge" in ort_cmp else None,
            "cameraAggregation": bool((res.get("cameraSmoke") or {}).get("frames")),
        }
        res["ok"] = bool(res["checks"]["singleFixture_oneHand"]
                         and res["checks"]["singleFixture_21strong"]
                         and res["checks"]["twoHandsJ_two"]
                         and res["checks"]["variantSynth_two"]
                         and res["checks"]["edgeStable"]
                         and res["checks"]["kpsInsideImage"]
                         and res["checks"]["trtHandCountsMatchOrt"]
                         and res["checks"]["cameraAggregation"])
        res["notes"] = [
            "检测器：%s（%s）；取框阈值 %.2f 与 21 点闸门（gate_verdict + kpsScoreMean≥%.2f）语义未改"
            % (det.backend, _rel(DET_ENGINE) if det.backend == "trt" else _rel(DET_ONNX),
               DET_SCORE_THR, di.gate_floor(geom, "spawn")[1]),
            "窗口：①full 整帧 ②left_half ③right_half（半幅兜底，仅 w>h）；凑满 %d 只通过闸门的手"
            "立即跳出，不再跑后续窗口" % MAX_HANDS,
            "pose：%s 单次前向、无 flip TTA；crop padding %.2f；按需 pose——单窗口只取分数 top-%d、"
            "整帧上界 %d 次（3 窗口 × %d），无 rank 截断、无全帧共享预算"
            % (pose.out_names, POSE_PAD, POSE_TRIES_PER_WINDOW, POSE_TRIES_PER_WINDOW * 3,
               POSE_TRIES_PER_WINDOW),
            "det_ms 只含检测（forward 内部 cudaDeviceSynchronize 后停表 + numpy NMS），pose_ms 只含 pose"]
    except Exception as exc:                            # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    try:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    out = {"ok": res["ok"], "checks": res.get("checks"), "errors": res["errors"],           "detector": (res.get("detector") or {}).get("backend"),
           "engineBytes": (res.get("detector") or {}).get("engineBytes"),
           "load_ms": res.get("load_ms"),
           "stats": res.get("stats"), "realtime": res.get("realtime"),
           "windowPlan": res.get("windowPlan"),
           "portraitHandCount": (res.get("run_synth_portrait") or {}).get("handCount"),
           "edge": {k: (res.get("edge") or {}).get(k) for k in
                    ("truthBbox", "stableHits", "stableRuns", "frameCutHits", "frameCutRuns",
                     "marginPx")},
           "edgeRuns": [[r["shift"], r["handCount"], r["edgeHit"], r["bboxes"]] for r in
                        (res.get("edge") or {}).get("runs", [])],
           "parity": {"numpyNmsExact": (res.get("parity") or {}).get("numpyNmsExact"),
                      "maxBoxPxOnImage": (res.get("parity") or {}).get("maxBoxPxOnImage"),
                      "maxBoxPxTopOnImage": (res.get("parity") or {}).get("maxBoxPxTopOnImage"),
                      "maxScoreDev": (res.get("parity") or {}).get("maxScoreDev"),
                      "cases": [{"image": c["image"], "rowsRaw": c["rowsRaw"],
                                 "numpyNms": {k: c["numpyNmsVsOrt"][k] for k in
                                              ("rowsA", "rowsB", "maxBoxPx", "maxScore")},
                                 "trtVsOrt": {k: c["trtFp16VsOrt"][k] for k in
                                              ("rowsA", "rowsB", "pairs", "maxBoxPx", "maxScore",
                                               "topPairs", "maxBoxPxTop", "maxBoxPxOnImage",
                                               "maxBoxPxTopOnImage")}}
                                for c in (res.get("parity") or {}).get("cases", [])]},
           "ortCompare": {k: {kk: v[kk] for kk in ("handCount", "windows_run", "det_ms", "total_ms")}
                          for k, v in (res.get("ortCompare") or {}).items()},
           "notes": res.get("notes", []), "report": _rel(REPORT)}
    out["single"] = compact(res.get("run_fixture_single"))
    out["two"] = compact(res.get("run_synth_two"))
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

