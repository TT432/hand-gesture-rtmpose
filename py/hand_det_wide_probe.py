"""隔离实验：把「两只手同处一帧」与「单只手但被缩小」两个变量分开。

同一张 hand.png，分别测：
  A 原图 1:1（对照）
  B 左手贴片 0.8x 单独成图        —— 只缩小、不共处一帧
  C 右手贴片 1.1x 镜像单独成图    —— 只缩小+镜像
  D 两者拼成的 1133×800 双手图     —— 缩小且共处一帧
  E 双手图左/右半幅窗口（w//2 宽） —— 共处一帧但放大有效像素
每组报最高分与「离真值框最近的前 5 框 IoU/分数」，据此判断失败来自缩放还是共处一帧。
末行打印一行 JSON。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402

import detect_image as di                             # noqa: E402

DET = os.path.join(ROOT, "py", "models", "rtmdet_hand.onnx")
POSE_ONNX = os.path.join(ROOT, "py", "models", "end2end.onnx")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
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
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...]), (px, py, nw / w, nh / h)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def main():
    import onnxruntime as ort

    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    kps, _ = di.run_onnx(img, POSE_ONNX, flip=False)
    xs, ys = [k[0] for k in kps], [k[1] for k in kps]
    ref = [min(xs), min(ys), max(xs), max(ys)]
    h, w = img.shape[:2]

    def tile(scale, mirror):
        nw, nh = int(round(w * scale)), int(round(h * scale))
        t = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
        t = np.ascontiguousarray(t[:, ::-1]) if mirror else t
        x1, y1, x2, y2 = [v * scale for v in ref]
        if mirror:
            x1, x2 = nw - x2, nw - x1
        return t, [x1, y1, x2, y2], (nw, nh)

    tl, el, _ = tile(0.80, False)
    tr, er, _ = tile(1.10, True)
    cw, ch = tl.shape[1] + GAP + tr.shape[1], max(tl.shape[0], tr.shape[0])
    canvas = np.full((ch, cw, 3), PADV, dtype=np.uint8)
    canvas[0:tl.shape[0], 0:tl.shape[1]] = tl
    canvas[0:tr.shape[0], tl.shape[1] + GAP:cw] = tr
    exps = [list(el), [v + (tl.shape[1] + GAP if i % 2 == 0 else 0) for i, v in enumerate(er)]]

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(DET, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]

    def det(im, ox=0):
        tensor, (px, py, sx, sy) = tensor_of(im)
        d = np.asarray(dict(zip(names, sess.run(None, {inp.name: tensor})))["dets"],
                       dtype="float32")[0]
        boxes = sorted(([(r[0] - px) / sx + ox, (r[1] - py) / sy, (r[2] - px) / sx + ox,
                         (r[3] - py) / sy, float(r[4])] for r in d), key=lambda b: -b[4])
        return boxes, round(float(d[:, 4].max()), 3)

    out = {"cases": {}}

    def rec(tag, boxes, smax, targets):
        hits = [max(({"iou": iou(b, t), "score": round(b[4], 3)} for b in boxes[:5]),
                    key=lambda c: c["iou"]) for t in targets]
        out["cases"][tag] = {"scoreMax": smax, "nBoxes": len(boxes),
                             "hitIou": [round(x["iou"], 2) for x in hits],
                             "hitScore": [x["score"] for x in hits],
                             "targets": [[round(float(v), 1) for v in t] for t in targets]}

    rec("A_original", *det(img), [ref])
    for s in (0.80, 1.10):
        for mir in (False, True):
            t, box, _ = tile(s, mir)
            rec("shot_s%.2f_%s" % (s, "mirror" if mir else "plain"), *det(t), [box])
    rec("D_collage_full", *det(canvas), exps)
    half = cw // 2
    merged = []
    for x0 in (0, cw - half):
        merged.extend(det(canvas[:, x0:x0 + half], ox=x0)[0])
    merged.sort(key=lambda b: -b[4])
    rec("E_collage_halfwin_%d" % half, merged, round(merged[0][4], 3), exps)
    print(json.dumps(out, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
