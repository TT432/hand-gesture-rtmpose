"""手性判定（纯几何，21 点）：v1 = 腕→中指MCP，v2 = 腕→拇指CMC，二维叉积定侧，
再用 |v2| 尺度与食指/小指 MCP 的横向位置二次确认。

坐标系：图像像素坐标（x 右、y 下）。约定（推导而非真机确认）：
手掌朝向相机、手指朝上时，右手拇指落在中指轴右侧 → 叉积 > 0 记 right。
自测：把关键点水平镜像后必须给出相反标签，否则说明规则对手性不敏感。
输出一行 JSON（probe 模式读末行）。
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
IMG_DEFAULT = os.path.join(ROOT, "py", "fixtures", "hand.png")   # 仓库内夹具（旧路径 tests/fixtures 已不存在）

WRIST, THUMB_CMC = 0, 1
MCP_INDEX, MCP_MIDDLE, MCP_PINKY = 5, 9, 17
# 真正参与判据的 5 点：叉积用 0/1/9，二次确认用 5/17。这 5 点任一分数过低时叉积方向没有意义
# （低分点等价于随机像素坐标），必须先验门槛把它们拦掉，否则会给出高 confidence 的假手性。
CAST_POINTS = (WRIST, THUMB_CMC, MCP_INDEX, MCP_MIDDLE, MCP_PINKY)
MIN_SCORE = 0.3              # 这 5 点的最低峰值分数（= py/config.json 的 kps_min_score，无 finger_kps_min 键）
LEN_RATIO = (0.25, 1.30)     # |v2|/|v1| 合理区间：拇指根到腕 / 腕到中指根
SIN_GATE = 0.15              # 低于此夹角视为无信息


def hn_xy(kps, i):
    return (float(kps[i][0]), float(kps[i][1]))


def hn_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def hn_norm(v):
    return math.hypot(v[0], v[1])


def hn_cross(a, b):
    """二维叉积 z 分量：>0 表示 b 在 a 的顺时针侧（y 向下坐标系）。"""
    return a[0] * b[1] - a[1] * b[0]


def hn_lateral(vec, axis_unit):
    """vec 在 axis 法向上的分量（法向 = axis 顺时针旋转 90°）。"""
    perp = (-axis_unit[1], axis_unit[0])
    return vec[0] * perp[0] + vec[1] * perp[1]


def hn_compute_handedness(kps, kps_min=MIN_SCORE):
    """返回 left|right|unknown + 0..1 置信度 + 全部中间量。

    kps_min：参与判据的 5 点（CAST_POINTS）最低分数门槛，缺省 = MIN_SCORE(0.30)，
    传 None 关闭门槛（自检里做「与原行为一致」的对照）；任一关键点低于门槛即 unknown/conf=0。
    """
    out = {"label": "unknown", "confidence": 0.0, "cross": None, "sinTheta": None,
           "thumbLenOverPalm": None, "lateral": {}, "agreeSecondary": None,
           "reason": None}
    if kps is None or len(kps) < 21:
        out["reason"] = "keypoints<21"
        return out
    strong = sum(1 for k in kps if float(k[2]) >= MIN_SCORE)
    out["strongPoints"] = strong
    cast_scores = {i: round(float(kps[i][2]), 4) for i in CAST_POINTS}
    out["castScores"] = cast_scores
    out["kpsMin"] = kps_min
    if kps_min is not None:
        low = sorted((i for i in CAST_POINTS if cast_scores[i] < float(kps_min)),
                     key=lambda i: cast_scores[i])
        if low:                      # 低分关键点算出的叉积不可信：直接判 unknown，并注明是哪些点
            out["label"] = "unknown"
            out["confidence"] = 0.0
            out["reason"] = "cast keypoint low score: %s < kps_min %.2f" % (
                ", ".join("#%d=%.3f" % (i, cast_scores[i]) for i in low), float(kps_min))
            out["lowCastPoints"] = low
            return out

    w = hn_xy(kps, WRIST)
    v1 = hn_sub(hn_xy(kps, MCP_MIDDLE), w)      # 腕 → 中指 MCP
    v2 = hn_sub(hn_xy(kps, THUMB_CMC), w)       # 腕 → 拇指 CMC
    n1, n2 = hn_norm(v1), hn_norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        out["reason"] = "degenerate vector"
        return out

    cross = hn_cross(v1, v2)
    sin_theta = cross / (n1 * n2)
    ratio = n2 / n1
    axis_unit = (v1[0] / n1, v1[1] / n1)
    lat_thumb = hn_lateral(v2, axis_unit)
    lat_index = hn_lateral(hn_sub(hn_xy(kps, MCP_INDEX), w), axis_unit)
    lat_pinky = hn_lateral(hn_sub(hn_xy(kps, MCP_PINKY), w), axis_unit)

    # 一次判据：叉积符号（>0 → right）
    primary = "right" if cross > 0 else ("left" if cross < 0 else "unknown")
    # 二次确认：拇指应与食指同侧、与小指异侧（横向差）
    index_minus_pinky = lat_index - lat_pinky
    secondary = "right" if index_minus_pinky > 0 else (
        "left" if index_minus_pinky < 0 else "unknown")
    agree = (secondary == primary)
    in_ratio = LEN_RATIO[0] <= ratio <= LEN_RATIO[1]

    c_angle = min(1.0, abs(sin_theta) / 0.60)
    conf = 0.60 * c_angle + 0.40 * (1.0 if agree else 0.0)
    if not agree:
        conf *= 0.70          # 两路判据冲突：降权但保留一次判据结论
    if not in_ratio:
        conf *= 0.80          # |v2| 尺度异常（遮挡/误检）
    if abs(sin_theta) < SIN_GATE:
        out["label"] = "unknown"
        out["reason"] = "angle too small"
    else:
        out["label"] = primary
    out["confidence"] = round(max(0.0, min(1.0, conf)), 3)
    out.update({"cross": round(cross, 2), "sinTheta": round(sin_theta, 4),
                "thumbLenOverPalm": round(ratio, 4), "inLenRatio": in_ratio,
                "primary": primary, "secondary": secondary, "agreeSecondary": agree,
                "lateral": {"thumb": round(lat_thumb, 2),
                            "index": round(lat_index, 2),
                            "pinky": round(lat_pinky, 2),
                            "indexMinusPinky": round(index_minus_pinky, 2)},
                "thumbToIndexDistPx": round(hn_norm(hn_sub(hn_xy(kps, 4), hn_xy(kps, MCP_INDEX))), 2)})
    return out


def hn_mirror(kps, width):
    """水平镜像：x' = (width - 1) - x，分数原样保留。"""
    return [[float((width - 1) - float(k[0])), float(k[1]), float(k[2])] for k in kps]


def main():
    import numpy as np
    import detect_image as di
    from PIL import Image

    res = {"ok": False, "image": os.path.relpath(IMG_DEFAULT, ROOT).replace("\\", "/"),
           "selfTest": "mirror", "image_result": None, "mirrored_result": None,
           "flipped": None, "error": None}
    try:
        if not os.path.isfile(IMG_DEFAULT):
            raise RuntimeError("夹具缺失：%s（单手图应在仓库 py/fixtures/hand.png，请确认 clone 完整）"
                               % os.path.relpath(IMG_DEFAULT, ROOT).replace("\\", "/"))
        with Image.open(IMG_DEFAULT) as pil:
            img = np.asarray(pil.convert("RGB"))
        width = int(img.shape[1])
        res["imageSize"] = [width, int(img.shape[0])]

        meta = di.ensure_model()
        kps, run_meta = di.run_onnx(img, meta["onnx"])
        res["model"] = os.path.basename(meta["onnx"])
        res["providers"] = run_meta.get("providers")

        a = hn_compute_handedness(kps)
        mirrored = hn_mirror(kps, width)
        b = hn_compute_handedness(mirrored)
        res["image_result"] = a
        res["mirrored_result"] = b
        res["flipped"] = (a["label"] != "unknown" and b["label"] != "unknown"
                          and a["label"] != b["label"])
        res["crossSignFlip"] = (a["cross"] is not None and b["cross"] is not None
                                and (a["cross"] > 0) != (b["cross"] > 0))
        res["ok"] = a["label"] != "unknown"
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["error"] = type(exc).__name__ + ": " + str(exc)[:400]
        res["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
