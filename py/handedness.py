"""手性判定（纯几何，21 点）：v1 = 腕→中指MCP，v2 = 腕→拇指CMC，二维叉积定侧，
再用 |v2| 尺度与食指/小指 MCP 的横向位置二次确认。

坐标系：图像像素坐标（x 右、y 下）。约定（推导而非真机确认）：
手掌朝向相机、手指朝上时，右手拇指落在中指轴右侧 → 叉积 > 0 记 right。
自测：把关键点水平镜像后必须给出相反标签，否则说明规则对手性不敏感。
输出一行 JSON（probe 模式读末行）。

分数门槛（v1.1，真机反馈驱动）：判据 5 点不再要求「最小值 ≥ 0.30」，改成统计口径
—— 5 点**均值** ≥ 0.20 且至少 4 点 ≥ 0.12。原因：慢速移动时个别指根分数会掉到 0.30 以下，
旧口径把正常手判成 unknown（手性方向没变、只是单点分数抖了），不许当常态。
三档阈值由 py/config.json 的 handedness_cast_mean_min / handedness_cast_point_min /
handedness_cast_point_count_min 覆盖（缺省 0.20 / 0.12 / 4）。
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
# 真正参与判据的 5 点：叉积用 0/1/9，二次确认用 5/17。低分点等价于随机像素坐标，所以分数必须先过门槛，
# 否则会给出高 confidence 的假手性；但门槛按「整体可信度」而非「任一点最差」来定（见文件头 v1.1）。
CAST_POINTS = (WRIST, THUMB_CMC, MCP_INDEX, MCP_MIDDLE, MCP_PINKY)
MIN_SCORE = 0.3              # 强点口径（strongPoints 统计）= py/config.json 的 kps_min_score
CAST_MEAN_MIN = 0.20         # 判据 5 点分数均值下限
CAST_POINT_MIN = 0.12        # 判据单点分数线
CAST_POINT_COUNT_MIN = 4     # 5 点里至少几点达到 CAST_POINT_MIN
CAST_CONFIG_KEYS = {"mean_min": "handedness_cast_mean_min",
                    "point_min": "handedness_cast_point_min",
                    "count_min": "handedness_cast_point_count_min"}
CONFIG_PATH = os.path.join(ROOT, "py", "config.json")
LEN_RATIO = (0.25, 1.30)     # |v2|/|v1| 合理区间：拇指根到腕 / 腕到中指根
SIN_GATE = 0.15              # 低于此夹角视为无信息
_CAST_CACHE = {}


def hn_cast_params(config_path=None, overrides=None):
    """判据分数门槛：缺省常量 ← py/config.json ← 本次 overrides（后者优先）。

    overrides 的键与 config 同名（handedness_cast_*），None/非数值/NaN 一律忽略。
    """
    path = os.path.abspath(config_path or CONFIG_PATH)
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = None
    key = (path, mtime, tuple(sorted((overrides or {}).items())))
    if key in _CAST_CACHE:
        return dict(_CAST_CACHE[key])
    out = {"mean_min": CAST_MEAN_MIN, "point_min": CAST_POINT_MIN,
           "count_min": CAST_POINT_COUNT_MIN}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            for name, cfg_key in CAST_CONFIG_KEYS.items():
                if cfg_key in raw:
                    out[name] = float(raw[cfg_key])
    except (OSError, ValueError, TypeError):
        pass
    for name, cfg_key in CAST_CONFIG_KEYS.items():
        if isinstance(overrides, dict) and overrides.get(cfg_key) is not None:
            try:
                val = float(overrides[cfg_key])
            except (TypeError, ValueError):
                continue
            if val == val:
                out[name] = val
    out["count_min"] = int(out["count_min"])
    _CAST_CACHE[key] = dict(out)
    return out


def hn_cast_gate(cast_scores, params=None):
    """判据 5 点分数是否可信：返回 (ok, reason, low_points, mean)。

    ok = 均值 ≥ mean_min 且「低于 point_min 的点数 ≤ 5 - count_min」两条都成立。
    reason 同时点出没过的是哪条判据、哪些点分低（不达标才非 None）。
    """
    p = params or hn_cast_params()
    vals = [float(cast_scores[i]) for i in CAST_POINTS]
    mean = sum(vals) / float(len(vals))
    low = sorted((i for i in CAST_POINTS if float(cast_scores[i]) < p["point_min"]),
                 key=lambda i: float(cast_scores[i]))
    allowed = len(CAST_POINTS) - int(p["count_min"])
    ok = mean >= p["mean_min"] and len(low) <= allowed
    if ok:
        return True, None, low, round(mean, 4)
    parts = []
    if mean < p["mean_min"]:
        parts.append("cast mean %.3f < %.2f" % (mean, p["mean_min"]))
    if len(low) > allowed:
        parts.append("cast low points %d > %d (%s < %.2f)"
                     % (len(low), allowed,
                        ", ".join("#%d=%.3f" % (i, float(cast_scores[i])) for i in low),
                        p["point_min"]))
    return False, "cast scores weak: " + "; ".join(parts), low, round(mean, 4)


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


def hn_geometry(kps):
    """纯几何判据（完全不看分数）：label/confidence/cross/sinTheta/... 与原实现逐字段一致。

    单独拆出来是给验收用的对照组：夹具单帧上「有门槛」与「无门槛」必须给出同一个标签。
    """
    out = {"label": "unknown", "confidence": 0.0, "cross": None, "sinTheta": None,
           "thumbLenOverPalm": None, "lateral": {}, "agreeSecondary": None, "reason": None}
    if kps is None or len(kps) < 21:
        out["reason"] = "keypoints<21"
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
        conf = 0.0            # unknown 必须零置信，与 cast_gate 失败时（confidence 0.0）一致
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


def hn_compute_handedness(kps, mean_min=None, point_min=None, count_min=None, config_path=None):
    """返回 left|right|unknown + 0..1 置信度 + 全部中间量（含分数判据的中间量）。

    分数门槛（三档，None = 走 py/config.json，再缺省走常量）：
      mean_min  判据 5 点分数均值下限（缺省 0.20）
      point_min 单点分数线（缺省 0.12）
      count_min 至少几点 ≥ point_min（缺省 4 → 5 点里最多 1 点可分低）
    不达标 → unknown / conf 0.0 / reason 说明是哪条判据没过、哪些点分低。
    """
    over = {}
    if mean_min is not None:
        over[CAST_CONFIG_KEYS["mean_min"]] = mean_min
    if point_min is not None:
        over[CAST_CONFIG_KEYS["point_min"]] = point_min
    if count_min is not None:
        over[CAST_CONFIG_KEYS["count_min"]] = count_min
    params = hn_cast_params(config_path, over)
    out = hn_geometry(kps)
    if kps is None or len(kps) < 21:
        out["castScores"] = None
        return out
    kps = list(kps)
    cast_scores = {i: round(float(kps[i][2]), 4) for i in CAST_POINTS}
    ok, why, low, mean = hn_cast_gate(cast_scores, params)
    out.update({"strongPoints": int(sum(1 for k in kps if float(k[2]) >= MIN_SCORE)),
                "castScores": cast_scores, "castMean": mean,
                "castMeanMin": params["mean_min"], "castPointMin": params["point_min"],
                "castCountMin": params["count_min"], "castPass": ok,
                "lowCastPoints": low})
    if not ok:                       # 分数不可信：方向结论一律作废，并注明是哪些点/哪条判据
        out.update({"label": "unknown", "confidence": 0.0, "reason": why})
        return out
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
        res["castParams"] = hn_cast_params()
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
