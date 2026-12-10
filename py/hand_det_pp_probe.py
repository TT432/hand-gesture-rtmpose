"""检测器口径标定：用现有 RTMPose 的 21 点为真值，挑出「通道序 / 归一化 / 补边方式 / 是否保比」
里哪一种给出与真值框吻合且分数合理的检测框。不猜参数，逐变体打印分数与 IoU。

真值来源：detect_image.run_onnx(flip=False) 在 tests/fixtures/hand.png 上出的 21 点 → 外接框。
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
SIZE, PADV = 320, 114
MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype="float32")
STD_BGR = np.array([57.375, 57.12, 58.395], dtype="float32")
VARIANTS = {
    "bgr_meanBgr": ("bgr", MEAN_BGR, STD_BGR, True),
    "bgr_meanRgb": ("bgr", MEAN_BGR[::-1].copy(), STD_BGR[::-1].copy(), True),
    "rgb_meanBgr": ("rgb", MEAN_BGR, STD_BGR, True),
    "raw255_bgr": ("bgr", None, None, True),
    "bgr_meanBgr_squash": ("bgr", MEAN_BGR, STD_BGR, False),
}


def tensor_of(img, order, mean, std, keep_ratio, pad_mode):
    h, w = img.shape[:2]
    if keep_ratio:
        s = min(SIZE / w, SIZE / h)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    else:
        s, nw, nh = None, SIZE, SIZE
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
    canvas = np.full((SIZE, SIZE, 3), PADV, dtype=np.uint8)
    px, py = ((SIZE - nw) // 2, (SIZE - nh) // 2) if pad_mode == "center" else (0, 0)
    canvas[py:py + nh, px:px + nw] = resized
    arr = canvas[:, :, ::-1].astype("float32") if order == "bgr" else canvas.astype("float32")
    if mean is not None:
        arr = (arr - mean) / std
    sx = (nw / w) if keep_ratio else (SIZE / w)
    sy = (nh / h) if keep_ratio else (SIZE / h)
    return (np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...]),
            {"px": px, "py": py, "sx": sx, "sy": sy, "keepRatio": keep_ratio, "resized": [nw, nh]})


def back(box, tf):
    """320 画布坐标 → 原图坐标（补边偏移先减、再除缩放）。"""
    return [(box[0] - tf["px"]) / tf["sx"], (box[1] - tf["py"]) / tf["sy"],
            (box[2] - tf["px"]) / tf["sx"], (box[3] - tf["py"]) / tf["sy"], box[4]]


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
    h, w = img.shape[:2]
    kps, _ = di.run_onnx(img, POSE_ONNX, flip=False)          # 真值：现有 RTMPose 21 点
    xs, ys = [k[0] for k in kps], [k[1] for k in kps]
    ref = [min(xs), min(ys), max(xs), max(ys)]
    out = {"image": "tests/fixtures/hand.png", "imageSize": [int(w), int(h)],
           "refBboxFromRTMPoseKps": [round(v, 2) for v in ref], "palmScalePx": None,
           "variants": {}, "padModes": {}}
    out["palmScalePx"] = round(float(np.hypot(kps[0][0] - kps[9][0], kps[0][1] - kps[9][1])), 2)

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(DET, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]
    for tag, (order, mean, std, keep) in VARIANTS.items():
        for pad_mode in ("br", "center"):
            tensor, tf = tensor_of(img, order, mean, std, keep, pad_mode)
            outs = dict(zip(names, sess.run(None, {inp.name: tensor})))
            d = np.asarray(outs["dets"], dtype="float32")[0]
            mapped = sorted((back(r, tf) for r in d), key=lambda b: -b[4])[:5]
            best = max(mapped, key=lambda b: iou(b, ref))
            rec = {"scoreMax": round(float(d[:, 4].max()), 4),
                   "top5": [{"bbox": [round(float(v), 1) for v in b[:4]], "score": round(float(b[4]), 4),
                             "iouVsRef": round(iou(b, ref), 3)} for b in mapped],
                   "bestIou": round(iou(best, ref), 3),
                   "bestBoxScore": round(float(best[4]), 4)}
            (out["padModes"] if pad_mode == "center" else out["variants"])[tag] = rec
    print(json.dumps(out, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
