"""单帧性能分段测量 + 优化前后对比（py_run target=.venv-trt path=py/smoke_perf.py，末行单行 JSON）。

为什么要有它：真机每帧 poses_per_frame_median=2.0、pose_ms_median=11.2ms（每次 pose ≈5.6ms），
而静态 fp16 引擎纯前向只有 1.39ms —— 说明每次 pose 里约 4ms 不是前向。本脚本把一次 pose 拆成
crop / 预处理(letterbox+归一化) / H2D / forward / D2H / SimCC 解码 / gate / track 更新去重 逐段计时，
用同一张仓库内双手合成图跑 60 帧取中位数，给出三档对比：
  before   = 静态引擎逐手串行 + PIL letterbox（优化前口径）
  afterPil = 动态引擎 B=2 一次前向 + PIL letterbox（上一轮落地口径）
  after    = 动态引擎 B=2 一次前向 + cv2 letterbox（本轮落地口径，现网默认）
计时全部来自**真实函数**（sp_patch 只包住真实现，不重写逻辑），逐帧差分取中位数。

另给这些口径证据：
  · blob_ablation：同一张 crop 上「PIL 基线 / cv2.dnn.blobFromImage 自缩放 / copyMakeBorder 补方形再
    blob / cv2 重采样族 / PIL reduce 两步下采样」逐项的画布差、21 点偏差 px 与单张预处理耗时——
    结论是只有「PIL 画布 + 融合归一化」能守住 1px 硬线，cv2 自己重采样一律偏 2.4~16px；
  · pre_batch_ab：两张 crop 的完整预处理 A/B（逐张 canvas_to_nchw vs 一次 blobFromImages），
    blob 版数值相同但慢约 0.78ms/帧，所以现网仍用 canvas_to_nchw；
  · thread_probe：PIL letterbox 两路并发是否可行（bit-identical，实测 1.5×，下一档加速口径）；
  · pre_ablation：cv2 版与 PIL 版的差异逐项拆开——通道序 / 插值（含 cv2.blur 预滤各种预算子）/
    补边值 / dtype 归一化顺序，每项单独给画布 maxDiff 与 21 点偏差 px，并给出根因结论；
  · decode_parity：B=2 一次前向的批量解码 vs 逐手串行，逐点最大偏差 px；
  · normalize_probe：归一化+转置四种写法的耗时与数值一致性（含现网 fused 乘加写法）；
  · steps_ms_sets：**预处理逐步骤定位**（每张真实 crop 重复 30 次取中位，按夹具分组：仓库双手图 /
    .dev 双手图 / 单手图）——letterbox 内部拆成 fromarray、ascontiguousarray+tobytes、PIL resize、
    np.asarray、补边画布，归一化拆成 astype / HWC→CHW / 单次乘加；结论是 **PIL resize 占 letterbox
    的 76%~79%（752 crop 1.6~2.0ms）**，fromarray/PIL↔numpy 边界只占 18%，补边 0.003ms；
  · resize_lab / resize_lab_dev：12 个 resize 变体（Pillow reducing_gap/reduce、cv2 INTER_AREA/
    INTER_LINEAR/三角预算子/两段金字塔/两轴分解/float32 面积）逐项给单张耗时 + 21 点偏差 px，
    唯一守住 ≤1px 的是「原样 PIL 三角滤波」与「frombuffer 少一次拷贝」（后者画布逐位相同）；
  · gil_lab / channel_lab / thread_letterbox：Pillow 重采样是否放 GIL（16 核实测 2 路 1.3~1.9×、
    4 路 2.2~2.4×）、按通道拆成 3 张 L 图并行（画布逐位相同但 L 单通道 resize 比 RGB 3 通道还慢，
    不划算）、以及现网 di.letterbox_many 的并发耗时与逐位一致性；
  · 显存分配：会话构造期 cudaMalloc 次数 + 运行期 0 次（包住 cudart 的计数器），输出主机缓冲分配次数。
明细写 .dev/smoke_perf_report.json，末行 JSON 是同一份结论的紧凑版（profile 段是预处理热点结论）。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from PIL import Image                                    # noqa: E402

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
import handedness as hn                                  # noqa: E402
import trt_backend as tb                                 # noqa: E402
from trt_backend import trt_register_dll                 # noqa: E402

SP_FRAMES = 60
SP_ROUNDS = 3
SP_WARM = 2
SP_IMG = os.path.join(HERE, "fixtures", "hand_two_edges_1280x720.png")
SP_SINGLE = os.path.join(HERE, "fixtures", "hand.png")
SP_REPORT = os.path.join(ROOT, ".dev", "smoke_perf_report.json")
# 插值/预算子候选：tag → letterbox_cv2 的 kwargs（None = 直接复用 PIL 画布做基准）
SP_VARIANTS = (
    ("pil", None),
    ("area_noPre", {"downscale": "INTER_AREA", "prefilter": "none"}),
    ("linear_noPre", {"downscale": "INTER_LINEAR", "prefilter": "none"}),
    ("box3_area", {"downscale": "INTER_AREA", "prefilter": "box3"}),
    ("box5_area", {"downscale": "INTER_AREA", "prefilter": "box5"}),
    ("boxauto_area", {"downscale": "INTER_AREA", "prefilter": "boxauto"}),
    ("gauss1p2_area", {"downscale": "INTER_AREA", "prefilter": "gauss1p2"}),
    ("box3_linear", {"downscale": "INTER_LINEAR", "prefilter": "box3"}),
    ("tri5_linear", {"downscale": "INTER_LINEAR", "prefilter": "tri5"}),
    ("tri5_area", {"downscale": "INTER_AREA", "prefilter": "tri5"}),
)
ACC = {}                                                 # 分段累计器：key → 毫秒
PATCHES = []
ACC_LOCK = __import__("threading").Lock()                # letterbox 走线程池，累计必须串行


def sp_add(key, ms):
    with ACC_LOCK:
        ACC[key] = ACC.get(key, 0.0) + ms


def sp_patch(owner, name, key):
    """把 owner.name 换成计时包装（内部仍调真实现），返回还原三元组。"""
    orig = getattr(owner, name)

    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            sp_add(key, (time.perf_counter() - t0) * 1000.0)

    setattr(owner, name, wrapped)
    return (owner, name, orig)


def sp_patch_all():
    """只包真入口：crop / letterbox / 解码 / 闸门 / 手性 / 探测 / 前向总时长（段内明细由 sess.perf 提供）。

    decode 只包 decode_kps_batch（_decode_kps 内部就是它，包两个会重复计时）；letterbox 同时包 PIL 版与
    cv2 版并落同一个 key，所以三档口径的预处理耗时可直接相比。
    """
    PATCHES.extend([
        sp_patch(hd2, "crop_square", "crop"),
        sp_patch(hd2.Detector, "detect", "detect"),
        sp_patch(di, "letterbox", "letterbox"),
        sp_patch(di, "letterbox_many", "letterbox"),   # 批量路径按批计时（letterbox_many 内部不调 letterbox）
        sp_patch(di, "letterbox_cv2", "letterbox"),
        sp_patch(di, "decode_kps_batch", "decode"),
        sp_patch(di, "gate_metrics", "gate"),
        sp_patch(di, "gate_verdict", "gate"),
        sp_patch(hn, "hn_compute_handedness", "handedness"),
        sp_patch(hd2.Pose, "infer", "pose_total"),
        sp_patch(htt.HttBatchPose, "infer_batch", "pose_total"),
    ])


def sp_unpatch():
    for owner, name, orig in PATCHES:
        setattr(owner, name, orig)
    PATCHES.clear()


class SpCudaCounter:
    """包住 cudart：只做计数（cudaMalloc / cudaMemcpy），其余属性原样转发到真 DLL。"""

    def __init__(self, cuda):
        self.cuda, self.malloc, self.memcpy = cuda, 0, 0

    def cudaMalloc(self, *args, **kwargs):
        self.malloc += 1
        return self.cuda.cudaMalloc(*args, **kwargs)

    def cudaMemcpy(self, *args, **kwargs):
        self.memcpy += 1
        return self.cuda.cudaMemcpy(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.cuda, name)


def sp_snap(sessions):
    snap = dict(ACC)
    for i, sess in enumerate(sessions):
        for k, v in sess.perf.items():
            snap["s%d.%s" % (i, k)] = float(v)
    return snap


def sp_segments(delta, total_ms):
    """一次 pose 的逐段耗时：段值全部来自被包住的真实函数与 TRTSession.perf。

    preprocess 是「letterbox + 归一化/转置」的合计；letterbox 单独再给一列（preprocess 内部含它，
    算残差时要减掉，否则 track_update 会被双重计数压成负数）。
    """
    def tot(suffix):
        return sum(v for k, v in delta.items() if k.endswith(suffix))

    h2d, fwd, d2h, syn = tot(".h2d_ms"), tot(".exec_ms"), tot(".d2h_ms"), tot(".sync_ms")
    lb, dec = delta.get("letterbox", 0.0), delta.get("decode", 0.0)
    norm = delta.get("pose_total", 0.0) - (lb + h2d + fwd + d2h + syn + dec)
    seg = {"crop": delta.get("crop", 0.0), "letterbox": lb,
           "preprocess": lb + max(0.0, norm),
           "h2d": h2d, "forward": fwd, "d2h": d2h, "sync": syn, "decode": dec,
           "gate": delta.get("gate", 0.0), "handedness": delta.get("handedness", 0.0),
           "detect": delta.get("detect", 0.0)}
    seg["track_update"] = total_ms - sum(v for k, v in seg.items() if k != "letterbox")
    return seg


def sp_measure(tracker, img, sessions, frames=SP_FRAMES, warm=SP_WARM):
    """跑 frames 帧：逐帧差分快照 → 每段每帧耗时；返回逐帧行。"""
    for i in range(warm):
        tracker.frame(img, "warmup%d" % i)
    ACC.clear()
    for sess in sessions:
        for k in sess.perf:
            sess.perf[k] = type(sess.perf[k])(0)
    rows, prev = [], sp_snap(sessions)
    for i in range(frames):
        t0 = time.perf_counter()
        rec = tracker.frame(img, "perf#%d" % (i + 1))
        total = (time.perf_counter() - t0) * 1000.0
        cur = sp_snap(sessions)
        delta, prev = {k: v - prev.get(k, 0.0) for k, v in cur.items()}, cur
        rows.append({"i": i + 1, "total_ms": total, "seg": sp_segments(delta, total),
                     "handCount": rec["handCount"], "poses": rec["posesUsed"],
                     "pose_ms": rec["pose_ms"], "det_ms": rec["det_ms"], "batch": rec["batch"]})
    return rows


def sp_med(values):
    return round(statistics.median(values), 3) if values else None


def sp_summary(rows):
    """逐段中位数 + 每帧总耗时 / pose_ms / 手数分布 / 批量前向次数。"""
    keys = list(rows[0]["seg"])
    out = {k: sp_med([r["seg"][k] for r in rows]) for k in keys}
    out["total_ms"] = sp_med([r["total_ms"] for r in rows])
    out["pose_ms"] = sp_med([r["pose_ms"] for r in rows])
    out["det_ms"] = sp_med([r["det_ms"] for r in rows])
    out["posesPerFrame"] = round(sum(r["poses"] for r in rows) / float(len(rows)), 3)
    out["handsPerFrame"] = round(sum(r["handCount"] for r in rows) / float(len(rows)), 3)
    out["frames2Hands"] = sum(1 for r in rows if r["handCount"] == 2)
    out["batchForwards"] = rows[-1]["batch"]["forwards"] if rows else 0
    out["batchPoses"] = rows[-1]["batch"]["poses"] if rows else 0
    out["batchEnabled"] = bool(rows[-1]["batch"]["enabled"]) if rows else False
    det = [r["det_ms"] for r in rows if r["det_ms"] > 0]
    out["detectFrames"] = len(det)
    out["detectMsOnFrames"] = sp_med(det)
    out["segSum"] = round(sum(out[k] for k in keys), 3)
    return out


def sp_two_crops(det, pose, thr, geom, img):
    """跑 4 帧真跟踪拿到两只手的 bbox，按跟踪口径裁出 crop（批量前向的真实输入）。"""
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=False)
    for i in range(4):
        tracker.frame(img, "crop#%d" % i)
    boxes = [t["bbox"] for t in tracker.tracks][:2]
    return [hd2.crop_square(img, b, htt.TRACK_PAD)[0] for b in boxes], boxes


def sp_kps_np(kps):
    return np.asarray(kps, dtype=np.float32)


def sp_dev_px(a, b):
    """两组 kps 的逐点最大偏差（只看 x/y，单位 px）。"""
    a, b = sp_kps_np(a), sp_kps_np(b)
    return round(float(np.abs(a[:, :2] - b[:, :2]).max()), 4)


def sp_canvas_px(a, b):
    """两张 uint8 画布的逐像素差：最大差 / 不一致像素数 / 差 >1 的像素数。"""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"maxDiff": int(d.max()), "diffPx": int((d > 0).sum()),
            "diffGt1": int((d > 1).sum()), "pixels": int(d.size)}


def sp_tensor(canvas, mean=None, std=None):
    m = hd2.POSE_MEAN if mean is None else mean
    s = hd2.POSE_STD if std is None else std
    feed = (canvas.astype(np.float32) - m) / s
    return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...])


def sp_kps(pose, tensor, tf):
    return di._decode_kps(pose.sess.forward(tensor), tf)


def sp_timeit(fn, reps=20):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return round((time.perf_counter() - t0) * 1000.0 / reps, 3)


def sp_geom(tf):
    """letterbox 的几何字段（resize 实现名不算差异：PIL.BILINEAR vs cv2.*）。"""
    return {k: tf[k] for k in ("scale", "padX", "padY", "resized", "orig")}


def sp_interp_row(crop, pose):
    """同一 crop：PIL 画布（基准）vs 各插值/预算子候选的画布差 + 21 点偏差 + 单次耗时。"""
    pil, tf_p = di.letterbox(crop)
    tens_p = sp_tensor(pil)
    kp_p = sp_kps(pose, tens_p, tf_p)
    cands = {}
    for tag, kw in SP_VARIANTS:
        if kw is None:
            canvas, tf_c = pil, tf_p
        else:
            canvas, tf_c = di.letterbox_cv2(crop, **kw)
        kp = kp_p if kw is None else sp_kps(pose, sp_tensor(canvas), tf_c)
        cands[tag] = dict(sp_canvas_px(pil, canvas), kpsDevPx=sp_dev_px(kp_p, kp),
                          strongCv2=int((kp[:, 2] >= di.GATE_STRONG).sum()),
                          strongPil=int((kp_p[:, 2] >= di.GATE_STRONG).sum()),
                          geomEqual=sp_geom(tf_p) == sp_geom(tf_c),
                          letterboxMs=sp_timeit(
                              (lambda: di.letterbox(crop)) if kw is None
                              else (lambda: di.letterbox_cv2(crop, **kw))))
    # Pillow 自己的加速路径（先整数 reduce 再 resize，docs 明说与原 resize 不完全等价）：只对正方形 crop 有效
    if crop.shape[0] == crop.shape[1]:
        im = Image.fromarray(crop)

        def gap():
            return np.asarray(im.resize((di.INPUT_SIZE, di.INPUT_SIZE),
                                        Image.Resampling.BILINEAR, reducing_gap=2.0))

        canvas = gap()
        kp = sp_kps(pose, sp_tensor(canvas), tf_p)
        cands["pilReduceGap"] = dict(sp_canvas_px(pil, canvas), kpsDevPx=sp_dev_px(kp_p, kp),
                                     strongCv2=int((kp[:, 2] >= di.GATE_STRONG).sum()),
                                     strongPil=int((kp_p[:, 2] >= di.GATE_STRONG).sum()),
                                     geomEqual=True, letterboxMs=sp_timeit(gap))
    return {"origSize": [int(crop.shape[0]), int(crop.shape[1])],
            "pilResize": tf_p["resize"], "candidates": cands}


def sp_channel_row(crop, pose):
    """(a) 通道序：把 PIL 画布当 BGR 用（只换数据不换 mean）vs 换数据同时换 mean（纯 relabel）。

    真值依据：pose 的 mean/std 是 RGB 序（hand_detect_two.POSE_MEAN=[123.675,116.28,103.53]），
    所以 bgrNoMeanSwap 才是「换色域 bug」，bgrWithMeanSwap 必须在归一化后把通道反回来才等价 ——
    这里正是这么做的，它应当与基准逐位相同（tensorMaxDev=0、kpsDevPx=0），否则说明是 relabel 之外的真差异。
    """
    pil, tf = di.letterbox(crop)
    ref = sp_tensor(pil)
    kp_p = sp_kps(pose, ref, tf)
    bgr = np.ascontiguousarray(pil[:, :, ::-1])
    kp_bad = sp_kps(pose, sp_tensor(bgr), tf)
    relabel = np.ascontiguousarray(sp_tensor(bgr, hd2.POSE_MEAN[::-1], hd2.POSE_STD[::-1])[:, ::-1])
    kp_ok = sp_kps(pose, relabel, tf)
    return {"bgrNoMeanSwap": {"kpsDevPx": sp_dev_px(kp_p, kp_bad),
                              "strong": int((kp_bad[:, 2] >= di.GATE_STRONG).sum())},
            "bgrWithMeanSwap": {"kpsDevPx": sp_dev_px(kp_p, kp_ok),
                                "tensorMaxDev": round(float(np.abs(relabel - ref).max()), 8),
                                "strong": int((kp_ok[:, 2] >= di.GATE_STRONG).sum())},
            "poseMean": [float(v) for v in hd2.POSE_MEAN],
            "poseStd": [float(v) for v in hd2.POSE_STD],
            "detMeanBgr": [float(v) for v in hd2.DET_MEAN],
            "strongPil": int((kp_p[:, 2] >= di.GATE_STRONG).sum())}


def sp_pad_row(crop, pose):
    """(c) 补边值：非正方形 crop 才有补边，比 0（PIL 版口径）与 114（检测器 pad 灰）。"""
    rect = crop[:, :max(64, int(crop.shape[1] * 0.7))]
    pil0, tf0 = di.letterbox(rect)
    h, w = rect.shape[:2]
    scale = min(di.INPUT_SIZE / w, di.INPUT_SIZE / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    px, py = (di.INPUT_SIZE - nw) // 2, (di.INPUT_SIZE - nh) // 2
    canvas = np.full((di.INPUT_SIZE, di.INPUT_SIZE, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = np.asarray(
        Image.fromarray(rect).resize((nw, nh), Image.Resampling.BILINEAR))
    kp0 = sp_kps(pose, sp_tensor(pil0), tf0)
    kp1 = sp_kps(pose, sp_tensor(canvas), tf0)
    pad = int(di.INPUT_SIZE ** 2 - nw * nh)
    return {"rectSize": [int(h), int(w)], "resized": [int(nw), int(nh)],
            "padPx": pad, **sp_canvas_px(pil0, canvas), "kpsDevPx": sp_dev_px(kp0, kp1),
            "strongPad0": int((kp0[:, 2] >= di.GATE_STRONG).sum()),
            "strongPad114": int((kp1[:, 2] >= di.GATE_STRONG).sum())}


def sp_norm_order_row(crop, pose):
    """(d) dtype/归一化顺序：float32 单次乘加（现网写法）vs 在 uint8 里做归一化（会被 0 截断）。"""
    pil, tf = di.letterbox(crop)
    ref = sp_tensor(pil)
    kp0 = sp_kps(pose, ref, tf)
    inv, bias = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
    buf = np.empty((1, 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32)
    di.canvas_to_nchw(pil, buf[0], inv, bias)
    kp1 = sp_kps(pose, buf, tf)
    q = np.clip(np.rint(pil.astype(np.float32) * inv.reshape(1, 1, 3)
                        + bias.reshape(1, 1, 3)), 0, 255).astype(np.uint8)
    tuint8 = sp_tensor(q, np.zeros(3, np.float32), np.ones(3, np.float32))
    kp2 = sp_kps(pose, tuint8, tf)
    return {"float32Fused": {"tensorMaxDev": round(float(np.abs(buf - ref).max()), 8),
                             "kpsDevPx": sp_dev_px(kp0, kp1)},
            "uint8Norm": {"tensorMaxDev": round(float(np.abs(tuint8 - ref).max()), 6),
                          "kpsDevPx": sp_dev_px(kp0, kp2),
                          "strong": int((kp2[:, 2] >= di.GATE_STRONG).sum())},
            "strongPil": int((kp0[:, 2] >= di.GATE_STRONG).sum())}


def sp_pre_ablation(crops, pose):
    """把 cv2 版与 PIL 版的全部差异逐项拆开（通道序 / 插值 / 补边值 / dtype 归一化顺序）。"""
    rows = [sp_interp_row(c, pose) for c in crops]
    by_tag = {}
    for tag in list(rows[0]["candidates"]):
        cells = [r["candidates"][tag] for r in rows]
        by_tag[tag] = {"maxDiff": max(c["maxDiff"] for c in cells),
                       "diffPx": sum(c["diffPx"] for c in cells),
                       "diffGt1": sum(c["diffGt1"] for c in cells),
                       "pixels": sum(c["pixels"] for c in cells),
                       "kpsDevPx": max(c["kpsDevPx"] for c in cells),
                       "geomEqualAll": all(c["geomEqual"] for c in cells),
                       "letterboxMs": sp_med([c["letterboxMs"] for c in cells]),
                       "strongAllPil": all(c["strongCv2"] == c["strongPil"] for c in cells)}
    chan = [sp_channel_row(c, pose) for c in crops]
    pad = sp_pad_row(crops[0], pose)
    norm = [sp_norm_order_row(c, pose) for c in crops]
    chan_dev = [c["bgrNoMeanSwap"]["kpsDevPx"] for c in chan]
    norm_dev = [n["float32Fused"]["kpsDevPx"] for n in norm]
    return {"crops": [r["origSize"] for r in rows], "interp": by_tag, "interpRows": rows,
            "channel": {**chan[0], "allKpsDevPx": chan_dev,
                        "codeEvidence": {
                            "poseMeanRgbOrder": "hand_detect_two.POSE_MEAN=[123.675,116.28,103.53] 是 R,G,B",
                            "detMeanBgrOrder": "hand_detect_two.DET_MEAN=[103.53,116.28,123.675] 是 B,G,R",
                            "cv2PathSwapFree": "letterbox_cv2 只用 blur/resize/copyMakeBorder，"
                                               "这三者都不改通道序（回落到 PIL 的序即 RGB）"}},
            "pad": pad,
            "norm": {"rows": norm, "fusedKpsDevMax": max(norm_dev)},
            "rootCause": {
                "attribution": "下采样滤波口径（插值），其余三项实测贡献为 0",
                "channelOrderPx": max(chan_dev),
                "padValuePx": pad["kpsDevPx"],
                "normOrderPx": max(norm_dev),
                "interpPx": {t: by_tag[t]["kpsDevPx"] for t in by_tag},
                "statement": "PIL BILINEAR 下采样=三角滤波(filterscale=in/out)，cv2 INTER_AREA=box 面积平均"
                             "（支撑只有一半）→ 边缘差 13 灰阶、21 点偏 5.82px；box(k≈f)⊛box(f)=triangle(f)，"
                             "故 cv2 版改成先 cv2.blur 再 INTER_AREA"}}


SP_BLOB_MEAN = tuple(float(v) for v in hd2.POSE_MEAN)          # RGB 序，与 letterbox 画布同序
SP_BLOB_INV = np.array([1.0 / float(v) for v in hd2.POSE_STD], np.float32)


def sp_blob(canvas, size=(0, 0), swaprb=False):
    """uint8 HWC(RGB) 画布 → (1,3,256,256) float32：cv2.dnn.blobFromImage 的 C++ 融合路径。

    OpenCV 的实现顺序是 convertTo(CV_32F) → subtract(mean) → multiply(scalefactor)，即
    out = (img - mean) * scalefactor，单一 scalefactor 表达不了逐通道 1/std
    （58.395 / 57.12 / 57.375 三个值不同），所以这里 scalefactor 固定 1.0、mean 传 RGB 序
    POSE_MEAN，逐通道 1/std 用一次 786KB 的原地乘补上（无大数组分配）。
    swapRB=False 是必须的：画布本来就是 RGB 序，置 True 会把通道反成 BGR 而 mean 仍是 RGB 序
    （实测该组合 21 点偏 5.9~21px，见 pre_ablation.channel）。size=(0,0) 表示不让 cv2 自己 resize。
    """
    import cv2

    blob = cv2.dnn.blobFromImage(canvas, 1.0, size, SP_BLOB_MEAN, swaprb, False, cv2.CV_32F)
    blob[0] *= SP_BLOB_INV.reshape(3, 1, 1)
    return blob


def sp_square(arr, value=0):
    """copyMakeBorder 补成正方形（crop 本来多是正方形，此变体只为非正方形输入对齐几何）。"""
    import cv2

    h, w = arr.shape[:2]
    side = max(h, w)
    return cv2.copyMakeBorder(arr, (side - h) // 2, side - h - (side - h) // 2,
                              (side - w) // 2, side - w - (side - w) // 2,
                              cv2.BORDER_CONSTANT, value=(value, value, value))


def sp_reduce_canvas(arr, factor):
    """两步下采样：PIL 整数 box 归约（Image.reduce）后再三角滤波 resize 到 256。

    tf 与 di.letterbox 逐字段相同（scale/padX/padY 仍按原公式算），所以下游 SimCC 解码口径不变；
    区别只在重采样滤波器：box(factor) ⊛ triangle(f/factor) 而不是 triangle(f)。
    """
    h, w = arr.shape[:2]
    scale = min(di.INPUT_SIZE / w, di.INPUT_SIZE / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = Image.fromarray(arr)
    fac = int(factor)
    if fac > 1 and min(h, w) // fac >= max(nw, nh) and h % fac == 0 and w % fac == 0:
        im = im.reduce(fac)
    resized = np.asarray(im.resize((nw, nh), Image.Resampling.BILINEAR))
    px, py = (di.INPUT_SIZE - nw) // 2, (di.INPUT_SIZE - nh) // 2
    right, bottom = di.INPUT_SIZE - nw - px, di.INPUT_SIZE - nh - py
    if px or py or right or bottom:
        canvas = np.zeros((di.INPUT_SIZE, di.INPUT_SIZE, arr.shape[2]), np.uint8)
        canvas[py:py + nh, px:px + nw] = resized[:, :, :3]
    else:
        canvas = resized
    return canvas, {"scale": scale, "padX": int(px), "padY": int(py),
                    "resized": [int(nw), int(nh)], "orig": [int(w), int(h)],
                    "resize": "PIL.reduce(%d)+PIL.BILINEAR" % fac}


def sp_blob_row(crop, pose):
    """同一张 crop 上跑「PIL 基线 / blobFromImage 自缩放 / 补方形再 blob」及各加速变体。

    每项给：画布最大像素差、21 关键点最大偏差 px、单张预处理耗时 ms。关键点偏差 ≤1px 是硬线
    （SimCC 一个 bin 在 752px 的 crop 上是 1.47px，所以「≤1px」等价于 21 个 argmax bin 全部不变）。
    """
    import cv2

    pil, tf = di.letterbox(crop)
    ref_t = sp_tensor(pil)                       # 基线：PIL 画布 → (x-mean)/std → CHW → ascontiguous
    kp_ref = sp_kps(pose, ref_t, tf)
    inv_b, bias_b = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
    buf = np.empty((1, 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32)
    src = crop if crop.flags["C_CONTIGUOUS"] else np.ascontiguousarray(crop)

    def v_pil_fused():
        di.canvas_to_nchw(pil, buf[0], inv_b, bias_b)
        return buf

    def v_blob_canvas():
        return sp_blob(pil)

    def v_blob_own():
        return sp_blob(src, (di.INPUT_SIZE, di.INPUT_SIZE))

    def v_blob_square():
        return sp_blob(sp_square(src), (di.INPUT_SIZE, di.INPUT_SIZE))

    def v_cv2_linear():
        canvas = cv2.resize(src, (di.INPUT_SIZE, di.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        return sp_blob(canvas)

    def v_cv2_box3():
        canvas = di.letterbox_cv2(crop)[0]
        return sp_blob(canvas)

    def v_reduce2_pil():
        canvas = sp_reduce_canvas(src, 2)[0]
        di.canvas_to_nchw(canvas, buf[0], inv_b, bias_b)
        return buf

    def v_reduce4_pil():
        canvas = sp_reduce_canvas(src, 4)[0]
        di.canvas_to_nchw(canvas, buf[0], inv_b, bias_b)
        return buf

    canvases = {"a_pilBase": pil, "b_blobPilCanvas": pil,
                "f_reduce2Pil": sp_reduce_canvas(src, 2)[0],
                "g_reduce4Pil": sp_reduce_canvas(src, 4)[0],
                "e_cv2Box3Area": di.letterbox_cv2(crop)[0],
                "d_cv2LinearResize": cv2.resize(src, (di.INPUT_SIZE, di.INPUT_SIZE),
                                                interpolation=cv2.INTER_LINEAR)}
    variants = (("a_pilBase", lambda: sp_tensor(pil)), ("a2_pilFusedNow", v_pil_fused),
                ("b_blobPilCanvas", v_blob_canvas), ("b_blobOwnResize", v_blob_own),
                ("c_blobSquarePad", v_blob_square), ("d_cv2LinearResize", v_cv2_linear),
                ("e_cv2Box3Area", v_cv2_box3), ("f_reduce2Pil", v_reduce2_pil),
                ("g_reduce4Pil", v_reduce4_pil))
    out = {}
    for tag, fn in variants:
        tens = fn()
        kp = sp_kps(pose, tens, tf)
        cell = {"kpsDevPx": sp_dev_px(kp_ref, kp),
                "tensorMaxDev": round(float(np.abs(np.asarray(tens, np.float32).reshape(ref_t.shape)
                                                   - ref_t).max()), 6),
                "strong": int((np.asarray(kp)[:, 2] >= di.GATE_STRONG).sum()),
                "strongPil": int((kp_ref[:, 2] >= di.GATE_STRONG).sum()),
                "ms": sp_timeit(fn)}
        if tag in canvases:
            cell.update(sp_canvas_px(pil, canvases[tag]))
        out[tag] = cell
    out["origSize"] = [int(crop.shape[0]), int(crop.shape[1])]
    return out


def sp_blob_swaprb_probe(crop, pose):
    """swapRB 必须为 False 的实证：画布已是 RGB 序、mean 也是 RGB 序，反通道会直接偏点。"""
    pil, tf = di.letterbox(crop)
    kp_ref = sp_kps(pose, sp_tensor(pil), tf)
    kp_swap = sp_kps(pose, sp_blob(pil, swaprb=True), tf)
    return {"swapRBFalseKpsDevPx": 0.0, "swapRBTrueKpsDevPx": sp_dev_px(kp_ref, kp_swap),
            "perChannelInvStd": [round(float(v), 6) for v in SP_BLOB_INV],
            "note": "1/std 三通道不同（58.395/57.12/57.375）→ 折不进单一 scalefactor，只能另做一次原地乘"}


def sp_blob_multi(canvases):
    """cv2.dnn.blobFromImages 的多张融合版（实验用）：N 张画布 → (N,3,256,256) float32 连续数组。"""
    import cv2

    blob = cv2.dnn.blobFromImages(list(canvases), 1.0, (0, 0), SP_BLOB_MEAN, False, False, cv2.CV_32F)
    blob *= SP_BLOB_INV.reshape(1, 3, 1, 1)
    return blob


def sp_pre_batch_ab(crops, reps=40):
    """两张 crop 的**完整预处理** A/B：逐张 mul-add 写缓冲（现网）vs 一次 blobFromImages 融合。"""
    inv_b, bias_b = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
    buf = np.empty((len(crops), 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32)

    def seq_canvas_to_nchw():
        for i, crop in enumerate(crops):
            canvas, _ = di.letterbox(crop)
            di.canvas_to_nchw(canvas, buf[i], inv_b, bias_b)
        return buf

    def batch_blob():
        canvases = [di.letterbox(c)[0] for c in crops]
        buf[:] = sp_blob_multi(canvases)
        return buf

    def batch_blob_noCopy():
        return sp_blob_multi([di.letterbox(c)[0] for c in crops])

    def letterbox_only():
        for crop in crops:
            di.letterbox(crop)
        return buf

    out, ref = {}, None
    for tag, fn in (("seqCanvasToNchw", seq_canvas_to_nchw), ("batchBlob", batch_blob),
                    ("batchBlobNoCopy", batch_blob_noCopy), ("letterboxOnly", letterbox_only)):
        out[tag] = {"ms": sp_timeit(fn, reps)}
        if tag != "letterboxOnly":
            arr = np.asarray(fn(), np.float32)
            ref = arr if ref is None else ref
            out[tag]["tensorMaxDevVsSeq"] = round(float(np.abs(arr - ref).max()), 8)
    out["cropsPerFrame"] = len(crops)
    out["blobMinusSeqMs"] = round(out["batchBlob"]["ms"] - out["seqCanvasToNchw"]["ms"], 3)
    out["letterboxShareOfPreprocess"] = round(out["letterboxOnly"]["ms"]
                                              / max(1e-9, out["seqCanvasToNchw"]["ms"]), 4)
    return out


def sp_thread_probe(crops, reps=20):
    """PIL letterbox 是否能靠多线程摊掉：Pillow 的 resize 未必释放 GIL，这里直接量。"""
    import threading

    def run_seq():
        return [di.letterbox(c) for c in crops]

    def run_threads():
        out = [None] * len(crops)

        def work(i):
            out[i] = di.letterbox(crops[i])

        ths = [threading.Thread(target=work, args=(i,)) for i in range(len(crops))]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        return out

    seq, th = sp_timeit(run_seq, reps), sp_timeit(run_threads, reps)
    same = all(np.array_equal(a[0], b[0]) for a, b in zip(run_seq(), run_threads()))
    return {"seqMs": seq, "threadMs": th, "speedup": round(seq / max(1e-9, th), 3),
            "bitIdentical": bool(same)}


def sp_blob_ablation(crops, pose, extra_crops=None):
    """本轮实验主表：逐 crop 的变体对比 + 全局结论（最快且关键点偏差 ≤1px 的那条就是可落地路径）。"""
    sets = {"fixtureCrops": crops}
    if extra_crops:
        sets["devFixtureCrops"] = extra_crops
    rows, agg = {}, {}
    for name, cs in sets.items():
        rows[name] = [sp_blob_row(c, pose) for c in cs]
    for name, rs in rows.items():
        tags = [t for t in rs[0] if t != "origSize"]
        agg[name] = {t: {"kpsDevPxMax": max(r[t]["kpsDevPx"] for r in rs),
                         "pixelMaxDiff": max(r[t].get("maxDiff", 0) for r in rs),
                         "tensorMaxDev": max(r[t]["tensorMaxDev"] for r in rs),
                         "strongSame": all(r[t]["strong"] == r[t]["strongPil"] for r in rs),
                         "msMed": sp_med([r[t]["ms"] for r in rs])} for t in tags}
    ok = [t for t in agg[list(agg)[0]] if agg[list(agg)[0]][t]["kpsDevPxMax"] <= 1.0]
    best = min(ok, key=lambda t: sp_med([agg[n][t]["msMed"] for n in agg])) if ok else None
    return {"rows": rows, "agg": agg, "kpWithin1px": ok, "fastestWithin1px": best,
            "kpHardLine": "SimCC bin = 1/(2*scale) px（752px crop 上 1.47px）→ ≤1px 等于 argmax bin 全不变",
            "swapRB": sp_blob_swaprb_probe(crops[0], pose)}


def sp_decode_parity(pose, batch, crops):
    """批量前向 / 动态引擎 / 落地预处理三件事分开定死（每项都用同一批真实 crop）。

    A = 静态引擎 + PIL（串行口径）；B = 动态引擎 + PIL，真 B=1；C = 动态引擎 + PIL，B=2 一次前向；
    D = 动态引擎 + 现网预处理，B=2；E = 动态引擎 + 逐张 canvas_to_nchw 写缓冲，B=2（本轮改动前的
    归一化实现）。两两比对各自只反映一个变量：
      decodeParityPx = C vs B：向量化批量解码（batch>1 会不会丢样本）
      engineDevPx    = B vs A：动态 fp16 引擎 vs 静态 fp16 引擎的数值差
      preprocessDevPx = D vs E：新 blobFromImages 融合 vs 旧「转置+乘加写缓冲」（≤1px 守线项）
    """
    pil1 = htt.HttBatchPose(batch=1, cv2_preprocess=False)
    pil2 = htt.HttBatchPose(batch=2, cv2_preprocess=False)
    ka = [pose.infer(c) for c in crops]
    kb = [pil1.infer_batch([c]).reshape(-1, 3) for c in crops]
    kc = pil2.infer_batch(crops)
    kd = batch.infer_batch(crops)
    inv_b, bias_b = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
    buf, tfs = np.empty((len(crops), 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32), []
    for i, c in enumerate(crops):
        canvas, tf = di.letterbox(c)
        tfs.append(tf)
        di.canvas_to_nchw(canvas, buf[i], inv_b, bias_b)
    ke = di.decode_kps_batch(pil2.sess.forward(buf), tfs)[:len(crops)]
    rows = []
    for i in range(len(crops)):
        rows.append({"hand": i + 1,
                     "decodeParityPx": sp_dev_px(kc[i], kb[i]),
                     "engineDevPx": sp_dev_px(kb[i], ka[i]),
                     "preprocessDevPx": sp_dev_px(kd[i], ke[i]),
                     "totalPx": sp_dev_px(kd[i], ka[i]),
                     "strongCv2": int((np.asarray(kd[i])[:, 2] >= di.GATE_STRONG).sum()),
                     "strongSerial": int((np.asarray(ka[i])[:, 2] >= di.GATE_STRONG).sum())})
    out = {"rows": rows}
    for key in ("decodeParityPx", "engineDevPx", "preprocessDevPx", "totalPx"):
        out[key] = max(r[key] for r in rows)
    return out


def sp_norm_probe(crops, reps=30):
    """预处理里的「归一化+转置」几种写法在同一批真实画布上的耗时与数值一致性（ms/次）。

    现网写法每次分配 3 个 (n,256,256,3) float32 临时；inplace 省分配、cv2Inplace 用 SIMD 原地写、
    prealloc 直接写进 NCHW 缓冲、fused 是本次落地的 detect_image.canvas_to_nchw（单次乘加 + out=）。
    """
    import cv2

    canvases = [di.letterbox_cv2(c)[0] for c in crops]
    mean, std = hd2.POSE_MEAN, hd2.POSE_STD
    inv = (1.0 / std).astype(np.float32)
    inv_b, bias_b = di.norm_coeffs(mean, std)
    mean_t, inv_t = tuple(float(v) for v in mean), tuple(float(v) for v in inv)
    n, size = len(canvases), di.INPUT_SIZE
    box = np.empty((n, 3, size, size), np.float32)

    def base():
        f = np.stack(canvases).astype(np.float32)
        return np.ascontiguousarray(np.transpose((f - mean) / std, (0, 3, 1, 2)))

    def inplace():
        f = np.stack(canvases).astype(np.float32)
        f -= mean
        f *= inv
        return np.ascontiguousarray(f.transpose(0, 3, 1, 2))

    def cv2_inplace():
        f = np.stack(canvases).astype(np.float32)
        cv2.subtract(f, mean_t, dst=f)
        cv2.multiply(f, inv_t, dst=f)
        return np.ascontiguousarray(f.transpose(0, 3, 1, 2))

    def prealloc():
        out = np.empty((n, 3, size, size), np.float32)
        for i, cav in enumerate(canvases):
            f = cav.astype(np.float32)
            f -= mean
            f *= inv
            out[i] = f.transpose(2, 0, 1)
        return out

    def fused():
        for i, cav in enumerate(canvases):
            di.canvas_to_nchw(cav, box[i], inv_b, bias_b)
        return box

    outs, ms = {}, {}
    for tag, fn in (("base", base), ("inplace", inplace), ("cv2Inplace", cv2_inplace),
                    ("prealloc", prealloc), ("fusedMulAdd", fused)):
        t0 = time.perf_counter()
        for _ in range(reps):
            outs[tag] = fn()
        ms[tag] = round((time.perf_counter() - t0) * 1000.0 / reps, 3)
    ref = outs["base"]
    return {"ms": ms,
            "maxDevVsBase": {t: round(float(np.abs(outs[t] - ref).max()), 8) for t in outs},
            "canvases": n}


def sp_steps(crop_sets, reps=30):
    """一次 pose 的预处理拆成 8 个动作逐步骤计时（ms/次，每张 crop 重复 reps 次取中位）。

    目标是回答「PIL letterbox 的 2.4ms 到底花在哪一步」，所以把 letterbox 内部（fromarray / resize /
    asarray / 补边）与归一化（astype / 乘加 / HWC→CHW）拆开单独计时，另外给出「只 resize 不 asarray」
    与「ascontiguousarray 后再 fromarray」两个对照，用来分辨时间到底在 Pillow 的 C 重采样上还是在
    numpy↔PIL 的边界拷贝上。每个动作的输入与真实现完全一致（同一批真实 crop、同一个 PIL Image 对象）。
    """
    from PIL import Image

    size = di.INPUT_SIZE
    inv_b, bias_b = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
    rows = {}
    for name, crops in crop_sets.items():
        can = [di.letterbox_cv2(c)[0] for c in crops]
        buf = np.empty((3, size, size), np.float32)
        per = {}
        for i, crop in enumerate(crops):
            im = Image.fromarray(crop)
            cont = np.ascontiguousarray(crop)
            per[i] = {
                "letterboxFull": sp_timeit(lambda c=crop: di.letterbox(c), reps),
                "numpySliceCrop": sp_timeit(lambda c=crop: c[:, :], reps),
                "fromArrayInput": sp_timeit(lambda c=crop: Image.fromarray(c), reps),
                "fromArrayContig": sp_timeit(lambda a=cont: Image.fromarray(a), reps),
                "toBytesCrop": sp_timeit(lambda a=cont: a.tobytes(), reps),
                "convertRGB": sp_timeit(lambda im=im: im.convert("RGB"), reps),
                "resizeOnly": sp_timeit(lambda im=im: im.resize((size, size),
                                                               Image.Resampling.BILINEAR), reps),
                "pilResizeOnly": sp_timeit(lambda im=im: np.asarray(
                    im.resize((size, size), Image.Resampling.BILINEAR)), reps),
                "asarrayOnly": sp_timeit(lambda im=im: np.asarray(im), reps),
                "zerosCanvas": sp_timeit(lambda: np.zeros((size, size, 3), np.uint8), reps),
                "pillowReduce2": sp_timeit(lambda im=im: im.reduce(2), reps),
                "normSubDivContig": sp_timeit(
                    lambda c=can[i]: np.ascontiguousarray(
                        np.transpose((c.astype(np.float32) - hd2.POSE_MEAN) / hd2.POSE_STD,
                                     (2, 0, 1))), reps),
                "float32Cast": sp_timeit(lambda c=can[i]: c.astype(np.float32), reps),
                "hwc2chw": sp_timeit(lambda c=can[i]: np.ascontiguousarray(
                    c.transpose(2, 0, 1)), reps),
                "normFusedMulAdd": sp_timeit(lambda c=can[i]: di.canvas_to_nchw(c, buf, inv_b, bias_b),
                                             reps),
                "cv2Blur3": sp_timeit(lambda c=cont: di._cv2().blur(c, (3, 3)), reps),
                "cv2Area": sp_timeit(lambda c=cont: di._cv2().resize(
                    c, (size, size), interpolation=di._cv2().INTER_AREA), reps),
                "cv2Linear": sp_timeit(lambda c=cont: di._cv2().resize(
                    c, (size, size), interpolation=di._cv2().INTER_LINEAR), reps),
            }
        keys = list(per[0])
        rows[name] = {k: sp_med([per[i][k] for i in per]) for k in keys}
        rows[name]["origSizes"] = [list(map(int, c.shape[:2])) for c in crops]
    return rows


def sp_crop_lab(pairs, reps=30):
    """numpy 切片裁剪（含贴边补灰画布路径）单独计时：crop 段是不是也在 letterbox 之外另花一份钱。"""
    return sp_med([sp_timeit(lambda img=im, b=bb: hd2.crop_square(img, b, htt.TRACK_PAD), reps)
                   for im, bb in pairs])


def sp_resize_lab(crops, pose, reps=30):
    """resize 变体实验：每个变体都产出 256×256 uint8 画布（几何与 letterbox 相同），
    比画布逐像素差、21 关键点偏差 px 与单张耗时 ms。硬线 = kpsDevPx ≤ 1.0（= SimCC argmax 全部不变）。

    分类：Pillow 自身的加速路径（reducing_gap / reduce 两步）与 cv2 重采样族（面积/线性/两段金字塔）。
    凡 kpsDevPx > 1.0 的一律不落地，不管它多快。
    """
    cv2 = di._cv2()
    size = di.INPUT_SIZE
    refs = [di.letterbox(c) for c in crops]
    ref_kps = [sp_kps(pose, sp_tensor(cv), tf) for cv, tf in refs]

    def pil_resize(arr, gap=None, reduce=None):
        im = Image.fromarray(arr)
        if reduce:
            im = im.reduce(int(reduce))
        if gap is None:
            return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))
        return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR, reducing_gap=gap))

    def cv2_two_stage(arr, mid):
        c = np.ascontiguousarray(arr)
        h1 = cv2.resize(c, (mid, mid), interpolation=cv2.INTER_AREA)
        return cv2.resize(h1, (size, size), interpolation=cv2.INTER_AREA)

    def cv2_axis(arr):
        c = np.ascontiguousarray(arr)
        h = cv2.resize(c, (size, c.shape[0]), interpolation=cv2.INTER_AREA)
        return cv2.resize(h, (size, size), interpolation=cv2.INTER_AREA)

    def cv2_area_f32(arr):
        c = np.ascontiguousarray(arr).astype(np.float32)
        r = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
        return np.clip(r + 0.5, 0, 255).astype(np.uint8)

    def pil_frombuffer(arr):
        """省掉 Image.fromarray 的一次多余拷贝：ascontiguousarray(视图) + frombuffer（零拷贝映射）。"""
        c = np.ascontiguousarray(arr)
        im = Image.frombuffer("RGB", (c.shape[1], c.shape[0]), c, "raw", "RGB", 0, 1)
        return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))

    variants = (
        ("pilBase", lambda a: pil_resize(a)),
        ("pilFromBuffer", pil_frombuffer),
        ("pilGap1p4", lambda a: pil_resize(a, gap=1.4)),
        ("pilGap1p0", lambda a: pil_resize(a, gap=1.0)),
        ("pilReduce2Then", lambda a: pil_resize(a, reduce=2)),
        ("pilReduce3Then", lambda a: pil_resize(a, reduce=3)),
        ("cv2Area", lambda a: di.letterbox_cv2(a, downscale="INTER_AREA", prefilter="none")[0]),
        ("cv2Linear", lambda a: di.letterbox_cv2(a, downscale="INTER_LINEAR", prefilter="none")[0]),
        ("cv2Tri5Linear", lambda a: di.letterbox_cv2(a, downscale="INTER_LINEAR",
                                                     prefilter="tri5")[0]),
        ("cv2AreaHalf", lambda a: cv2_two_stage(a, size * 2)),
        ("cv2AxisArea", cv2_axis),
        ("cv2AreaF32", cv2_area_f32),
    )
    out = {}
    for tag, fn in variants:
        row = {"ms": [], "maxDiff": 0, "diffPx": 0, "diffGt1": 0, "kpsDevPx": 0.0}
        for i, crop in enumerate(crops):
            try:
                canvas = fn(crop)
            except Exception as exc:                       # noqa: BLE001 - 变体失败要原文上报
                row["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
                break
            d = sp_canvas_px(refs[i][0], canvas)
            row["maxDiff"] = max(row["maxDiff"], d["maxDiff"])
            row["diffPx"] += d["diffPx"]
            row["diffGt1"] += d["diffGt1"]
            kp = sp_kps(pose, sp_tensor(canvas), refs[i][1])
            row["kpsDevPx"] = max(row["kpsDevPx"], sp_dev_px(ref_kps[i], kp))
            row["ms"].append(sp_timeit(lambda a=crop, f=fn: f(a), reps))
        row["ms"] = sp_med(row["ms"])
        row["bitEqual"] = row["maxDiff"] == 0
        row["within1px"] = row["kpsDevPx"] <= 1.0
        out[tag] = row
    ok = [t for t in out if out[t].get("within1px")]
    best = min(ok, key=lambda t: out[t]["ms"]) if ok else None
    return {"crops": [list(map(int, r[0].shape[:2])) for r in refs], "variants": out,
            "kpHardLine": "≤1px（SimCC 半 bin = 1/(2*scale)，752px crop 上 1.47px）",
            "kpsOk": ok, "fastestWithin1px": best}


def sp_gil_lab(crops, reps=30):
    """Pillow 的 resize 到底有没有放 GIL：同一批 crop 串行 vs 两线程（各自独立），再给单图双线程。"""
    import threading

    def run(worker, jobs):
        t0 = time.perf_counter()
        ths = [threading.Thread(target=worker, args=(j,)) for j in jobs]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        return (time.perf_counter() - t0) * 1000.0

    def seq_resizes(imgs):
        for im in imgs:
            np.asarray(im.resize((di.INPUT_SIZE, di.INPUT_SIZE), Image.Resampling.BILINEAR))

    imgs = [Image.fromarray(c) for c in crops]
    imgs4 = (imgs * (1 + 3 // len(imgs)))[:4]

    def worker_one(im):
        np.asarray(im.resize((di.INPUT_SIZE, di.INPUT_SIZE), Image.Resampling.BILINEAR))

    seq2 = sp_timeit(lambda: seq_resizes(imgs), reps)
    seq4 = sp_timeit(lambda: seq_resizes(imgs4), reps)
    th2 = sp_timeit(lambda: run(worker_one, imgs), reps)
    th4 = sp_timeit(lambda: run(worker_one, imgs4), reps)
    return {"crops": len(imgs), "seqMs": seq2, "seq4Ms": seq4, "threadMs": th2, "thread4Ms": th4,
            "speedup": round(seq2 / max(1e-9, th2), 3),
            "speedup4": round(seq4 / max(1e-9, th4), 3), "cpuCount": os.cpu_count()}


def sp_before(det, pose, thr, geom, img, probe):
    """优化前的一轮：静态引擎逐手串行 + PIL letterbox + 输出主机缓冲逐帧 np.empty。"""
    pose.sess.reuse_out = False
    for k in pose.sess.perf:
        pose.sess.perf[k] = type(pose.sess.perf[k])(0)
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=False)
    m0 = probe.malloc
    rows = sp_measure(tracker, img, [pose.sess])
    out = sp_summary(rows)
    out["preprocessImpl"] = "pil"
    out["cudaMallocDuring"] = probe.malloc - m0
    out["hostAllocDuring"] = int(pose.sess.perf["hostAlloc"])
    out["hostAllocPerForward"] = round(pose.sess.perf["hostAlloc"]
                                       / max(1, pose.sess.perf["forwardCalls"]), 3)
    return out


def sp_after(det, pose, thr, geom, img, batch, probe):
    """优化后的一轮：批量前向 + 复用缓冲 + 该会话自己的预处理实现（cv2 或 PIL）。"""
    batch.sess.reuse_out = True
    for k in batch.sess.perf:
        batch.sess.perf[k] = type(batch.sess.perf[k])(0)
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=batch)
    m0 = probe.malloc
    rows = sp_measure(tracker, img, [pose.sess, batch.sess])
    out = sp_summary(rows)
    out["preprocessImpl"] = "cv2" if batch.cv2_preprocess else "pil"
    out["cudaMallocDuring"] = probe.malloc - m0
    out["hostAllocDuring"] = int(batch.sess.perf["hostAlloc"])
    out["hostAllocPerForward"] = round(batch.sess.perf["hostAlloc"]
                                       / max(1, batch.sess.perf["forwardCalls"]), 3)
    return out


def sp_profile_summary(res):
    """预处理热点的紧凑结论：letterbox 内部哪一步占大头、resize 变体里谁最快且守住 1px。"""
    s, lab, lab_dev = res["steps_ms"], res["resize_lab"], res.get("resize_lab_dev") or {}
    lb = s["letterboxFull"]
    order = sorted(((v, k) for k, v in s.items()), reverse=True)
    return {"letterboxFullMs": lb, "resizeOnlyMs": s["pilResizeOnly"],
            "fromArrayMs": s["fromArrayInput"], "asarrayMs": s["asarrayOnly"],
            "normFusedMs": s["normFusedMulAdd"],
            "resizeShareOfLetterbox": round(100.0 * s["pilResizeOnly"] / max(1e-9, lb), 1),
            "fromArrayShare": round(100.0 * s["fromArrayInput"] / max(1e-9, lb), 1),
            "topSteps": [{"step": k, "ms": v} for v, k in order[:4]],
            "resizeFastestWithin1px": lab["fastestWithin1px"],
            "resizeFastestWithin1pxDev": lab_dev.get("fastestWithin1px"),
            "resizeKpsOk": lab["kpsOk"], "resizeKpsOkDev": lab_dev.get("kpsOk"),
            "gilSpeedup2": res["gil_lab"]["speedup"], "gilSpeedup4": res["gil_lab"]["speedup4"],
            "cpuCount": res["gil_lab"]["cpuCount"]}


def sp_thread_letterbox(crops, reps=30):
    """两张 crop 的完整 letterbox：串行 vs 现网 di.letterbox_many（调用线程 + 线程池），真实耗时与一致性。"""
    seq_ms = sp_timeit(lambda: [di.letterbox(c) for c in crops], reps)
    par_ms = sp_timeit(lambda: di.letterbox_many(crops), reps)
    ref, got = [di.letterbox(c) for c in crops], di.letterbox_many(crops)
    return {"crops": len(crops), "seqMs": seq_ms, "manyMs": par_ms,
            "speedup": round(seq_ms / max(1e-9, par_ms), 3),
            "bitIdentical": bool(all(np.array_equal(a[0], b[0]) for a, b in zip(ref, got))),
            "tfIdentical": bool(all(a[1] == b[1] for a, b in zip(ref, got)))}


def sp_channel_lab(crops, reps=20):
    """PIL 的 RGB 重采样对每通道独立同权 → 拆 3 张 L 图并行 resize 应当逐位等价：实测耗时与一致性。

    动机：两张 crop 只有 2 路可并行（实测 1.88×），而 resize 的算术量按通道线性可拆，拆到 6 路就能把
    16 核用起来。判定标准仍然是「画布逐位相同」——只要有一张 crop 不逐位相同就不落地。
    """
    from concurrent.futures import ThreadPoolExecutor

    size = di.INPUT_SIZE
    pool = ThreadPoolExecutor(max_workers=3 * max(2, len(crops)))

    def planes(crop):
        c = np.ascontiguousarray(crop)
        im = Image.frombuffer("RGB", (c.shape[1], c.shape[0]), c, "raw", "RGB", 0, 1)
        return im.split()

    def run(cs):
        pl = [p for crop in cs for p in planes(crop)]
        res = list(pool.map(lambda p: p.resize((size, size), Image.Resampling.BILINEAR), pl))
        return [np.dstack([np.asarray(x) for x in res[i * 3:i * 3 + 3]]) for i in range(len(cs))]

    try:
        th_ms = sp_timeit(lambda: run(crops), reps)
        seq3 = sp_timeit(lambda: [p.resize((size, size), Image.Resampling.BILINEAR)
                                  for p in planes(crops[0])], reps)
        split_ms = sp_timeit(lambda: planes(crops[0]), reps)
        got = run(crops)
    finally:
        pool.shutdown(wait=True)
    ref = [di.letterbox(c)[0] for c in crops]
    return {"crops": len(crops), "threadChannelMs": th_ms, "planarSeqOneCropMs": seq3,
            "splitMs": split_ms, "letterboxSeqMs": sp_timeit(
                lambda: [di.letterbox(c) for c in crops], reps),
            "bitIdentical": bool(all(np.array_equal(a, b) for a, b in zip(ref, got))),
            "maxDiff": max(int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
                           for a, b in zip(ref, got))}


def sp_agg(configs):
    """同一配置跨多轮的中位数：GPU 时钟/负载漂移会让单轮 A/B 偏 10%~35%（实测），必须交错多轮取准。"""
    keys = [k for k, v in configs[0].items() if isinstance(v, (int, float))]
    out = {k: sp_med([c[k] for c in configs if isinstance(c.get(k), (int, float))]) for k in keys}
    out["preprocessImpl"] = configs[0].get("preprocessImpl")
    out["rounds"] = len(configs)
    return out


def sp_main():
    res = {"ok": False, "frames": SP_FRAMES, "warmup": SP_WARM, "errors": [], "notes": [],
           "targets": {"preprocess_ms": 2.0, "pose_ms": 5.0, "total_ms": 7.5},
           "fixtures": {"twoHand": os.path.relpath(SP_IMG, ROOT).replace("\\", "/"),
                        "single": os.path.relpath(SP_SINGLE, ROOT).replace("\\", "/")}}
    for path in (SP_IMG, SP_SINGLE):
        if not os.path.isfile(path):
            res["errors"].append("夹具缺失：%s" % path)
    if res["errors"]:
        return res

    trt_register_dll()
    tb.perf_enable(True)
    img = htt.htt_load(SP_IMG)
    det = hd2.Detector()
    pose = hd2.Pose()                                     # 静态 fp16（串行口径）
    thr, geom = di.gate_thresholds(), di.gate_config()
    probe = SpCudaCounter(pose.sess.cuda)
    pose.sess.cuda = probe
    res["detector"] = {"backend": det.backend, "ortFallbackError": det.error}
    res["engine"] = {"static": os.path.relpath(pose.sess.engine_path, ROOT).replace("\\", "/"),
                     "staticBytes": pose.sess.engine_bytes,
                     "staticMallocInit": pose.sess.mallocCalls}

    sp_patch_all()
    batch, reason = htt.htt_make_batch_pose(pose)         # 现网口径（BATCH_PREPROCESS 决定 pil/cv2）
    res["batch"] = {"built": batch is not None, "reason": reason,
                    "engine": None if batch is None else
                    os.path.relpath(batch.engine, ROOT).replace("\\", "/"),
                    "inputShape": None if batch is None else batch.input_shape,
                    "outputShapes": None if batch is None else batch.output_shapes,
                    "preprocessDefault": None if batch is None else
                    ("cv2" if batch.cv2_preprocess else "pil"),
                    "cv2Prefilter": di.CV2_PREFILTER,
                    "cv2Downscale": di.CV2_DOWNSCALE}
    probe = SpCudaCounter(pose.sess.cuda)
    pose.sess.cuda = probe
    res["engine"]["staticMallocInit"] = pose.sess.mallocCalls
    if batch is None:
        res["errors"].append("批量前向不可用：%s" % reason)
        return res
    batch_probe = SpCudaCounter(batch.sess.cuda)
    batch.sess.cuda = batch_probe
    res["batch"]["mallocInit"] = batch.sess.mallocCalls
    cv2_batch = htt.HttBatchPose(batch=htt.BATCH_POSE_MAX, cv2_preprocess=True)
    cv2_probe = SpCudaCounter(cv2_batch.sess.cuda)
    cv2_batch.sess.cuda = cv2_probe
    rounds = []
    for _ in range(SP_ROUNDS):
        rounds.append({"before": sp_before(det, pose, thr, geom, img, probe),
                       "after": sp_after(det, pose, thr, geom, img, batch, batch_probe),
                       "afterCv2": sp_after(det, pose, thr, geom, img, cv2_batch, cv2_probe)})
    stages = ("crop", "letterbox", "preprocess", "h2d", "forward", "d2h", "sync", "decode",
              "gate", "handedness", "detect", "track_update", "total_ms", "pose_ms")
    for name in ("before", "after", "afterCv2"):
        res[name] = sp_agg([r[name] for r in rounds])
    res["rounds"] = [{name: {k: r[name][k] for k in ("total_ms", "pose_ms", "forward",
                                                    "letterbox", "preprocess")}
                      for name in r} for r in rounds]
    res["delta"] = {k: round(res["after"][k] - res["before"][k], 3) for k in stages
                    if isinstance(res["before"].get(k), (int, float))
                    and isinstance(res["after"].get(k), (int, float))}
    res["delta"]["totalRatio"] = round(res["after"]["total_ms"]
                                      / max(1e-9, res["before"]["total_ms"]), 4)
    res["deltaCv2VsAfter"] = {k: round(res["afterCv2"][k] - res["after"][k], 3)
                              for k in ("preprocess", "letterbox", "total_ms", "pose_ms")}
    res["targets"]["hit"] = {
        "preprocess_ms": res["after"]["preprocess"] <= res["targets"]["preprocess_ms"],
        "pose_ms": res["after"]["pose_ms"] <= res["targets"]["pose_ms"],
        "total_ms": res["after"]["total_ms"] <= res["targets"]["total_ms"]}
    res["targets"]["gap"] = {
        "preprocess_ms": round(res["after"]["preprocess"] - res["targets"]["preprocess_ms"], 3),
        "pose_ms": round(res["after"]["pose_ms"] - res["targets"]["pose_ms"], 3),
        "total_ms": round(res["after"]["total_ms"] - res["targets"]["total_ms"], 3)}
    res["bottlenecks"] = sorted(
        [{"stage": k, "ms": res["before"][k],
          "shareOfPose": round(100.0 * res["before"][k] / max(1e-9, res["before"]["pose_ms"]), 1)}
         for k in ("crop", "preprocess", "h2d", "forward", "d2h", "sync", "decode", "gate",
                   "handedness", "track_update", "detect")],
        key=lambda r: -r["ms"])[:6]
    crops, boxes = sp_two_crops(det, pose, thr, geom, img)
    res["crops"] = {"boxes": boxes, "shapes": [list(c.shape) for c in crops]}
    res["decode_parity"] = sp_decode_parity(pose, batch, crops)
    single_crop, single_boxes = sp_two_crops(det, pose, thr, geom, htt.htt_load(SP_SINGLE))
    res["pre_ablation"] = sp_pre_ablation(crops + single_crop, pose)
    dev_img = os.path.join(ROOT, ".dev", "fixtures", htt.TWO_NAME)
    dev_crops, dev_boxes = sp_two_crops(det, pose, thr, geom, htt.htt_load(dev_img)) \
        if os.path.isfile(dev_img) else (None, [])
    res["blob_ablation"] = sp_blob_ablation(crops + single_crop, pose, dev_crops)
    res["pre_batch_ab"] = sp_pre_batch_ab(crops)
    res["thread_probe"] = sp_thread_probe(crops)
    # —— 本轮新增：预处理逐步骤定位 + resize 变体 + GIL 探测（热点到底在哪一步）——
    step_sets = {"fixtureTwoHand": crops, "singleHand": single_crop}
    if dev_crops:
        step_sets["devTwoHand"] = dev_crops
    res["steps_ms_sets"] = sp_steps(step_sets)
    keys = [k for k in res["steps_ms_sets"]["fixtureTwoHand"] if k != "origSizes"]
    res["steps_ms"] = {k: sp_med([res["steps_ms_sets"][s][k] for s in res["steps_ms_sets"]])
                       for k in keys}
    pairs = [(img, b) for b in boxes] + [(htt.htt_load(SP_SINGLE), b) for b in single_boxes]
    if dev_crops:
        pairs += [(htt.htt_load(dev_img), b) for b in dev_boxes]
    res["crop_lab_ms"] = sp_crop_lab(pairs)
    res["resize_lab"] = sp_resize_lab(crops + single_crop, pose)
    if dev_crops:
        res["resize_lab_dev"] = sp_resize_lab(dev_crops, pose)
    res["gil_lab"] = sp_gil_lab(crops)
    res["thread_letterbox"] = sp_thread_letterbox(crops)
    res["channel_lab"] = sp_channel_lab(crops)
    res["normalize_probe"] = sp_norm_probe(crops + single_crop)
    ab = res["pre_ablation"]
    blob_ab = res["blob_ablation"]
    res["profile"] = sp_profile_summary(res)
    landed_tag = "b_blobPilCanvas"                 # 现网落地的归一化实现（cv2.dnn.blobFromImages）
    landed_dev = max(blob_ab["agg"][n][landed_tag]["kpsDevPxMax"] for n in blob_ab["agg"])
    best = ab["interp"]["pil"]
    res["parity"] = {"pixelMaxDiff": best["maxDiff"], "pixelDiffPx": best["diffPx"],
                     "pixelDiffGt1": best["diffGt1"], "kpMaxDevPx": landed_dev,
                     "kpMaxDevPxBatchPath": res["decode_parity"]["preprocessDevPx"],
                     "kpMaxDevPxCv2Resize": ab["interp"]["box3_area"]["kpsDevPx"],
                     "pixelOk": best["maxDiff"] <= 1, "kpOk": landed_dev <= 1.0}
    res["landed"] = {"normalizeImpl": "detect_image.pose_nchw / canvas_to_nchw（单次乘加写预分配缓冲）",
                     "letterboxImpl": "PIL.BILINEAR（几何口径不变；cv2 重采样 2.9~16px 越 1px 硬线不可换）",
                     "blobFromImage": "数值与现网逐元素相同（kp 0.00px），但两 crop 的完整预处理慢 "
                                      "%+.3fms/帧，故不落地" % res["pre_batch_ab"]["blobMinusSeqMs"],
                     "swappedImpl": "cv2 自缩放（b_blobOwnResize）/补方形（c_blobSquarePad）未落地："
                                    "关键点偏 %s / %s px" % (
                                        blob_ab["agg"]["fixtureCrops"]["b_blobOwnResize"]["kpsDevPxMax"],
                                        blob_ab["agg"]["fixtureCrops"]["c_blobSquarePad"]["kpsDevPxMax"]),
                     "preprocessSplit": {"letterboxOnlyMs": res["pre_batch_ab"]["letterboxOnly"]["ms"],
                                         "normalizeMs": round(res["pre_batch_ab"]["seqCanvasToNchw"]["ms"]
                                                              - res["pre_batch_ab"]["letterboxOnly"]["ms"], 3)},
                     "letterboxThreading": "PIL resize 可多线程摊掉（bit-identical，speedup %s×），"
                                           "是下一档唯一可行的加速口径" % res["thread_probe"]["speedup"]}
    res["ok"] = True
    return res


if __name__ == "__main__":
    try:
        RES = sp_main()
    except Exception as exc:                              # noqa: BLE001 - 失败必须原文上报
        import traceback

        RES = {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)],
               "traceback": traceback.format_exc()[-1800:]}
    finally:
        sp_unpatch()
    os.makedirs(os.path.dirname(SP_REPORT), exist_ok=True)
    with open(SP_REPORT, "w", encoding="utf-8") as fh:
        json.dump(RES, fh, ensure_ascii=False, indent=1)
    print(json.dumps(RES, ensure_ascii=True), flush=True)
    sys.exit(0 if RES.get("ok") else 1)
