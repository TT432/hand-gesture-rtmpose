"""检测器标定表：8 组「通道序 × 归一化」在同一批真实输入上打分，用 IoU 对真值框裁决。

真值：单手图 = RTMPose 21 点外接框；双手画布 = 该框按贴图缩放/镜像变换后的位置。
每组只改预处理，其余（320 静态、居中补边、取 top-N）不变，逐组打印最高分与命中框 IoU。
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
M = np.array([103.53, 116.28, 123.675], dtype="float32")   # pipeline.json 原序
S = np.array([57.375, 57.12, 58.395], dtype="float32")
VARIANTS = {
    "bgr_(x-m)/s": ("bgr", M, S),
    "rgb_(x-m)/s": ("rgb", M, S),
    "bgr_(x-mR)/sR": ("bgr", M[::-1], S[::-1]),
    "rgb_(x-mR)/sR": ("rgb", M[::-1], S[::-1]),
    "bgr_x/s": ("bgr", None, S),
    "bgr_x/255": ("bgr", None, None),
    "bgr_raw": ("bgr", "raw", "raw"),
    "rgb_raw": ("rgb", "raw", "raw"),
}


def preprocess(img, order, mean, std):
    h, w = img.shape[:2]
    s = min(SIZE / w, SIZE / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), PADV, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = resized
    arr = canvas[:, :, ::-1].astype("float32") if order == "bgr" else canvas.astype("float32")
    if isinstance(mean, str):
        pass
    elif mean is None:
        arr = arr / std if std is not None else arr / 255.0
    else:
        arr = (arr - mean) / std
    tf = (px, py, nw / w, nh / h)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...]), tf


def back(box, tf):
    px, py, sx, sy = tf
    return [(box[0] - px) / sx, (box[1] - py) / sy, (box[2] - px) / sx, (box[3] - py) / sy, box[4]]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def two_hand_scene(img, ref):
    """左 0.8x 原向、右 1.1x 水平镜像，返回画布与两手真值框（贴图坐标）。"""
    h, w = img.shape[:2]
    out, pastes = [], []
    for scale, mirror in ((0.80, False), (1.10, True)):
        nw, nh = int(round(w * scale)), int(round(h * scale))
        tile = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
        if mirror:
            tile = np.ascontiguousarray(tile[:, ::-1])
        out.append(tile)
        pastes.append((scale, mirror, nw, nh))
    cw = out[0].shape[1] + GAP + out[1].shape[1]
    ch = max(out[0].shape[0], out[1].shape[0])
    canvas = np.full((ch, cw, 3), PADV, dtype=np.uint8)
    exps, x = [], 0
    for tile, (scale, mirror, nw, nh) in zip(out, pastes):
        canvas[0:nh, x:x + nw] = tile
        x1, y1, x2, y2 = [v * scale for v in ref]
        if mirror:
            exps.append([x + nw - x2, y1, x + nw - x1, y2])
        else:
            exps.append([x + x1, y1, x + x2, y2])
        x += nw + GAP
    return canvas, exps


def main():
    import onnxruntime as ort

    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    kps, _ = di.run_onnx(img, POSE_ONNX, flip=False)
    xs, ys = [k[0] for k in kps], [k[1] for k in kps]
    ref = [min(xs), min(ys), max(xs), max(ys)]
    canvas, exps = two_hand_scene(img, ref)
    uniq = len(np.unique(img.reshape(-1, 3), axis=0))
    out = {"image": "tests/fixtures/hand.png", "imageSize": [int(img.shape[1]), int(img.shape[0])],
           "refBbox": [round(float(v), 1) for v in ref],
           "canvasSize": [int(canvas.shape[1]), int(canvas.shape[0])],
           "expectedCanvasBoxes": [[round(float(v), 1) for v in b] for b in exps],
           "uniqueColorsInFixture": int(uniq), "rows": []}

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(DET, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]
    for tag, (order, mean, std) in VARIANTS.items():
        row = {"variant": tag}
        for name, im, targets in (("single", img, [ref]), ("canvas", canvas, exps)):
            tensor, tf = preprocess(im, order, mean, std)
            d = np.asarray(dict(zip(names, sess.run(None, {inp.name: tensor})))["dets"],
                           dtype="float32")[0]
            boxes = sorted((back(r, tf) for r in d), key=lambda b: -b[4])[:10]
            best = [max(({"iou": iou(b, t), "score": round(float(b[4]), 3)} for b in boxes),
                        key=lambda c: c["iou"]) for t in targets]
            row[name] = {"scoreMax": round(float(d[:, 4].max()), 3),
                         "hitIou": [round(c["iou"], 2) for c in best],
                         "hitScore": [c["score"] for c in best]}
        out["rows"].append(row)
    print(json.dumps(out, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
