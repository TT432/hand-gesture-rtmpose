"""检测器机理取证：raw dets 全量分布 + 图内 NMS 常量改写对照 + 多窗口扫描 + 拟真合成图。

分四段：
A raw 分布：每张图的 dets 全部行（score 降序），按 score>=0.2 / >=0.1 计数，并给每只真值手的最佳 IoU。
B 改写对照：在 .dev/ 落两份**诊断副本**（score_threshold→0 / iou_threshold→0.95），同样跑一遍：
  若零阈值下镜像手位置仍无框 → 漏检来自模型本身；若冒出低分框 → 漏检来自图内硬编码阈值。
C 多窗口扫描：同一图按 1.0/0.55/0.35 三种窗口尺寸滑窗检测再合并，验证「平铺检测」是否可救回两只手。
D 拟真合成：两只手不同尺度 + ±15° 旋转 + 原图放大模糊作底，看能否出 2 只。

不改 py/models/*（诊断副本只写 .dev/），不改任何业务脚本。末行打印紧凑 JSON，全量落
.dev/hand_det_raw_report.json。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402
from PIL import Image, ImageFilter                    # noqa: E402

import detect_image as di                             # noqa: E402

DET = os.path.join(ROOT, "py", "models", "rtmdet_hand.onnx")
POSE = os.path.join(ROOT, "py", "models", "end2end.onnx")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
DEV = os.path.join(ROOT, ".dev")
REPORT = os.path.join(DEV, "hand_det_raw_report.json")
SIZE, PADV, GAP = 320, 114, 24
MEAN = np.array([103.53, 116.28, 123.675], dtype="float32")
STD = np.array([57.375, 57.12, 58.395], dtype="float32")


def tensor_of(img):
    h, w = img.shape[:2]
    s = min(SIZE / w, SIZE / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), PADV, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = resized
    arr = (canvas[:, :, ::-1].astype("float32") - MEAN) / STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...]), px, py, nw / w, nh / h


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


class Det:
    """一次会话；rows() 把 320 画布坐标映射回入图像素坐标，返回全量行（含低分）。"""

    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.names = [o.name for o in self.sess.get_outputs()]

    def rows(self, img):
        tensor, px, py, sx, sy = tensor_of(img)
        outs = dict(zip(self.names, self.sess.run(None, {self.inp.name: tensor})))
        d = np.asarray(outs["dets"], dtype="float32")[0]
        rows = [[float((r[0] - px) / sx), float((r[1] - py) / sy),
                 float((r[2] - px) / sx), float((r[3] - py) / sy), float(r[4])]
                for r in d if float(r[4]) > 0.0]
        rows.sort(key=lambda b: -b[4])
        return {"nRows": int(d.shape[0]), "nScoreGt0": len(rows), "rows": rows}


def case_of(det, tag, img, truths, tnames, topk=6):
    """一张图：全量行统计 + 每只真值手的最佳 IoU/分数。"""
    r = det.rows(img)
    rows = r["rows"]
    best = []
    for t in truths:
        if not rows:
            best.append({"truth": [round(v, 1) for v in t], "bestIou": 0.0, "score": 0.0})
            continue
        b = max(rows, key=lambda x: iou(x, t))
        best.append({"truth": [round(v, 1) for v in t], "bestIou": round(iou(b, t), 3),
                     "score": round(b[4], 4)})
    rec = {"case": tag, "size": [int(img.shape[1]), int(img.shape[0])],
           "detsShapeRows": r["nRows"], "nRowsScoreGt0": r["nScoreGt0"],
           "n_ge_0_20": sum(1 for b in rows if b[4] >= 0.20),
           "n_ge_0_10": sum(1 for b in rows if b[4] >= 0.10),
           "scoreMax": round(rows[0][4], 4) if rows else 0.0,
           "scoreMin": round(rows[-1][4], 4) if rows else 0.0,
           "topRows": [{"bbox": [round(v, 1) for v in b[:4]], "score": round(b[4], 4),
                        "iouVsTruth": [round(iou(b, t), 3) for t in truths]} for b in rows[:topk]],
           "allRows": [{"bbox": [round(v, 1) for v in b[:4]], "score": round(b[4], 4)}
                       for b in rows],
           "perTruth": [dict(b, name=n) for b, n in zip(best, tnames)],
           "handsHit": sum(1 for x in best if x["bestIou"] >= 0.4 and x["score"] >= 0.10)}
    return rec, img


def fit(img, scale, mirror=False):
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    t = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
    return (np.ascontiguousarray(t[:, ::-1]) if mirror else t), scale, nw, nh


def map_box(box, scale, mirror, w, nw):
    b = [v * scale for v in box]
    if mirror:
        b = [nw - b[2], b[1], nw - b[0], b[3]]
    return b


def blur_bg(base, size):
    """原图放大铺满 + 高斯模糊作自然底。"""
    cw, ch = size
    h, w = base.shape[:2]
    s = max(cw / w, ch / h)
    bg = np.asarray(Image.fromarray(base).resize((max(cw, int(w * s)), max(ch, int(h * s))),
                                                Image.Resampling.BILINEAR))
    bg = np.asarray(Image.fromarray(bg).filter(ImageFilter.GaussianBlur(14)))[:ch, :cw].copy()
    return np.ascontiguousarray(bg)


def paste(canvas, tile, x, y, feather=10):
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


def rot_tile(tile, box, angle):
    """绕 tile 中心旋转 ±angle（PIL expand），返回新 tile 与变换后的真值框（tile 内坐标）。"""
    h, w = tile.shape[:2]
    pil = Image.fromarray(tile).rotate(angle, expand=True, resample=Image.Resampling.BICUBIC,
                                       fillcolor=(PADV, PADV, PADV))
    nw, nh = pil.size
    a = np.deg2rad(angle)
    c, cn = np.array([w / 2.0, h / 2.0]), np.array([nw / 2.0, nh / 2.0])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    pts = (pts - c) @ rot.T + cn
    nb = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
    return np.asarray(pil), nb


def scan(det, img, fracs=(1.0, 0.55, 0.35), stride=0.5):
    """多尺度滑窗：逐窗检测、映射回原图、python 侧 NMS(0.4) 合并。"""
    H, W = img.shape[:2]
    wins, raw = [], []
    for f in fracs:
        ww, wh = int(round(W * f)), int(round(H * f))
        if min(ww, wh) < 64:
            continue
        stepx, stepy = max(1, int(ww * (1 - stride))), max(1, int(wh * (1 - stride)))
        xs = sorted(set([0] + list(range(stepx, max(1, W - ww), stepx)) + [max(0, W - ww)]))
        ys = sorted(set([0] + list(range(stepy, max(1, H - wh), stepy)) + [max(0, H - wh)]))
        for x in xs:
            for y in ys:
                r = det.rows(img[y:y + wh, x:x + ww])
                wins.append([x, y, ww, wh])
                for b in r["rows"]:
                    if b[4] >= 0.10:
                        raw.append([b[0] + x, b[1] + y, b[2] + x, b[3] + y, b[4], [x, y, ww, wh]])
    raw.sort(key=lambda b: -b[4])
    keep = []
    for b in raw:
        if all(iou(b, k) <= 0.4 for k in keep):
            keep.append(b)
    return wins, raw, keep


def patch(src, dst, score_thr=None, iou_thr=None, max_out=None):
    """把 NMS 节点第 4/5/6 个输入的 initializer 换成指定值，落成诊断副本，返回旧值。"""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(src)
    g = m.graph
    nms = [n for n in g.node if n.op_type == "NonMaxSuppression"][0]
    want = {}
    if max_out is not None:
        want[nms.input[2]] = np.array([max_out], dtype=np.int64)
    if iou_thr is not None:
        want[nms.input[3]] = np.array([iou_thr], dtype=np.float32)
    if score_thr is not None:
        want[nms.input[4]] = np.array([score_thr], dtype=np.float32)
    old = {}
    for i, init in enumerate(g.initializer):
        if init.name in want:
            old[init.name] = float(numpy_helper.to_array(init).reshape(-1)[0])
            g.initializer[i].CopyFrom(numpy_helper.from_array(want[init.name], init.name))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    onnx.save(m, dst)
    return {"path": os.path.relpath(dst, ROOT).replace("\\", "/"), "patched": old,
            "inputs": dict(zip(["max_output_boxes_per_class", "iou_threshold", "score_threshold"],
                               [nms.input[2], nms.input[3], nms.input[4]]))}


def main():
    res = {"ok": False, "errors": [], "cases": {}, "patched": {}, "scan": {}, "realistic": {},
           "notes": []}
    try:
        with Image.open(IMG) as pil:
            base = np.asarray(pil.convert("RGB"))
        h, w = base.shape[:2]
        kps, _ = di.run_onnx(base, POSE, flip=False)
        xs, ys = [k[0] for k in kps], [k[1] for k in kps]
        ref = [min(xs), min(ys), max(xs), max(ys)]
        res["image"] = {"path": "tests/fixtures/hand.png", "size": [int(w), int(h)],
                        "refBboxFromRTMPoseKps": [round(v, 2) for v in ref]}

        det = Det(DET)
        variants = {"a_original": (base, [ref], ["orig"])}
        mir, s1, nw1, nh1 = fit(base, 1.0, True)
        variants["b_mirror_1.0"] = (mir, [map_box(ref, s1, True, w, nw1)], ["mirror"])
        for s in (0.80, 1.10):
            for m in (False, True):
                t, _, nw, _ = fit(base, s, m)
                variants["c_s%.2f_%s" % (s, "mirror" if m else "plain")] = (
                    t, [map_box(ref, s, m, w, nw)], ["%s%.2fx" % ("mirror" if m else "plain", s)])

        # (d) 两份副本贴到「原图放大模糊」作的非纯色底上
        cw, ch = 1133, 800
        canvas = blur_bg(base, (cw, ch))
        tl, _, nwL, nhL = fit(base, 0.80, False)
        tr, _, nwR, nhR = fit(base, 1.10, False)
        boxL = paste(canvas, tl, 40, 0)
        boxR = paste(canvas, tr, nwL + GAP + 40, 0)
        tL = [boxL[0] + ref[0] * 0.80, boxL[1] + ref[1] * 0.80,
              boxL[0] + ref[2] * 0.80, boxL[1] + ref[3] * 0.80]
        tR = [boxR[0] + ref[0] * 1.10, boxR[1] + ref[1] * 1.10,
              boxR[0] + ref[2] * 1.10, boxR[1] + ref[3] * 1.10]
        variants["d_pasted_on_blur"] = (canvas, [tL, tR], ["0.80x-plain", "1.10x-plain"])

        # 镜像手贴到自然底：排除「镜像漏检是否只是纯色边距导致」
        canvas2 = blur_bg(base, (cw, ch))
        trm, _, nwM, _ = fit(base, 1.10, True)
        boxM = paste(canvas2, trm, nwL + GAP + 40, 0)
        mb = map_box(ref, 1.10, True, w, nwM)
        tM = [boxM[0] + mb[0], boxM[1] + mb[1], boxM[0] + mb[2], boxM[1] + mb[3]]
        variants["d2_pasted_mirror_on_blur"] = (canvas2, [tL, tM], ["0.80x-plain", "1.10x-mirror"])

        for tag, (img, truths, names) in variants.items():
            rec, _ = case_of(det, tag, img, truths, names)
            res["cases"][tag] = rec

        # B 改写对照
        st0 = patch(DET, os.path.join(DEV, "hand_det_diag_score0.onnx"), score_thr=0.0)
        st0i = patch(DET, os.path.join(DEV, "hand_det_diag_score0_iou95.onnx"), score_thr=0.0,
                     iou_thr=0.95, max_out=1000)
        res["patched"] = {"score0": st0, "score0_iou95": st0i}
        for key, path in (("score0", st0["path"]), ("score0_iou95", st0i["path"])):
            d2 = Det(os.path.join(ROOT, path))
            res["patched"][key]["cases"] = {}
            for tag in ("a_original", "b_mirror_1.0", "c_s0.80_plain", "c_s0.80_mirror",
                        "d_pasted_on_blur", "d2_pasted_mirror_on_blur"):
                img, truths, names = variants[tag]
                rec, _ = case_of(d2, tag, img, truths, names)
                res["patched"][key]["cases"][tag] = rec

        # C 多窗口扫描（对合成双手图与拟真图）
        for tag in ("d_pasted_on_blur", "d2_pasted_mirror_on_blur"):
            img, truths, names = variants[tag]
            wins, raw, keep = scan(det, img)
            res["scan"][tag] = {"nWindows": len(wins), "nBoxesGe0_10": len(raw), "nAfterNms": len(keep),
                                "perTruth": [{"name": n, "truth": [round(v, 1) for v in t],
                                              "bestIou": round(max((iou(b, t) for b in keep),
                                                                   default=0.0), 3),
                                              "score": round(max((b[4] for b in keep
                                                                  if iou(b, t) >= 0.4), default=0.0), 4)}
                                             for t, n in zip(truths, names)],
                                "topRows": [{"bbox": [round(v, 1) for v in b[:4]],
                                             "score": round(b[4], 4),
                                             "win": b[5]} for b in keep[:6]]}

        # D 拟真合成：不同尺度 + ±15° 旋转 + 模糊自然底
        margin = 0.05
        bw, bh = ref[2] - ref[0], ref[3] - ref[1]
        x0 = max(0, int(round(ref[0] - bw * margin)))
        y0 = max(0, int(round(ref[1] - bh * margin)))
        x1 = min(w, int(round(ref[2] + bw * margin)))
        y1 = min(h, int(round(ref[3] + bh * margin)))
        crop = base[y0:y1, x0:x1]
        crect = [x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]]
        rw, rh = 880, 660
        rc = blur_bg(base, (rw, rh))
        specs = [("left", 0.85, 12.0, 60, 150), ("right", 1.20, -15.0, 460, 120)]
        rtruths, rnames, rpaste = [], [], []
        for name, scale, ang, px_, py_ in specs:
            tnw = max(1, int(round(crop.shape[1] * scale)))
            tnh = max(1, int(round(crop.shape[0] * scale)))
            tile = np.asarray(Image.fromarray(crop).resize((tnw, tnh), Image.Resampling.BILINEAR))
            lbox = [(ref[0] - crect[0]) * scale, (ref[1] - crect[1]) * scale,
                    (ref[2] - crect[0]) * scale, (ref[3] - crect[1]) * scale]
            rt, rbox = rot_tile(tile, lbox, ang)
            pb = paste(rc, rt, px_, py_)
            rtruths.append([pb[0] + rbox[0], pb[1] + rbox[1], pb[0] + rbox[2], pb[1] + rbox[3]])
            rnames.append("%s %.2fx %+ddeg" % (name, scale, int(ang)))
            rpaste.append({"name": name, "scale": scale, "angle": ang, "pasteRect": pb,
                           "tileSize": [int(rt.shape[1]), int(rt.shape[0])]})
        rec, _ = case_of(det, "D_realistic_rot_paste", rc, rtruths, rnames)
        wins, raw, keep = scan(det, rc)
        rec["scan"] = {"nWindows": len(wins), "nBoxesGe0_10": len(raw), "nAfterNms": len(keep),
                       "perTruth": [{"name": n, "truth": [round(v, 1) for v in t],
                                     "bestIou": round(max((iou(b, t) for b in keep), default=0.0), 3),
                                     "score": round(max((b[4] for b in keep if iou(b, t) >= 0.4),
                                                        default=0.0), 4)}
                                    for t, n in zip(rtruths, rnames)],
                       "topRows": [{"bbox": [round(v, 1) for v in b[:4]], "score": round(b[4], 4),
                                    "win": b[5]} for b in keep[:6]]}
        rec["pastes"] = rpaste
        res["realistic"] = rec
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]

    try:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)

    brief = {"ok": res["ok"], "errors": res["errors"],
             "patched": {k: {kk: rec[kk] for kk in ("path", "patched")}
                         for k, rec in res.get("patched", {}).items()},
             "cases": {k: {kk: rec[kk] for kk in ("size", "detsShapeRows", "nRowsScoreGt0",
                                                  "n_ge_0_20", "n_ge_0_10", "scoreMax",
                                                  "perTruth", "handsHit")}
                       for k, rec in res.get("cases", {}).items()},
             "patchedCases": {k: {t: {kk: r[kk] for kk in ("nRowsScoreGt0", "n_ge_0_20", "scoreMax",
                                                           "perTruth", "handsHit")}
                                  for t, r in v["cases"].items()}
                              for k, v in res.get("patched", {}).items() if "cases" in v},
             "scan": {k: {kk: v[kk] for kk in ("nWindows", "nBoxesGe0_10", "nAfterNms", "perTruth")}
                      for k, v in res.get("scan", {}).items()},
             "realistic": ({kk: res["realistic"][kk] for kk in
                            ("size", "nRowsScoreGt0", "n_ge_0_10", "scoreMax", "perTruth",
                             "handsHit", "scan")} if res.get("realistic") else None)}
    print(json.dumps(brief, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
