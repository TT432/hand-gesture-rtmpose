"""假阴性取证：关掉全部闸门跑原始检测，再逐条比对 py/track.py 的闸门规则。

输出：每图一行紧凑 JSON（stdout 末行是汇总）；完整明细写 _shots/fn-audit.json；
两张 0 检出图（33 / sunglasses）的原始关键点叠加图写 _shots/fn-<name>.png（最长边 960）。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image, ImageDraw

import detect_image as di
import track as trk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "_shots")
OUT_JSON = os.path.join(SHOTS, "fn-audit.json")
MAX_SIDE = 960
FN_NAMES = ("33", "sunglasses")
SAMPLES = (
    ("33", ".research/ref_images/33.jpg"),
    ("sunglasses", ".research/ref_images/sunglasses.jpg"),
    ("1402", ".research/ref_images/1402.jpg"),
    ("784", ".research/ref_images/784.jpg"),
    ("9", ".research/ref_images/9.jpg"),
    ("local-hand", "tests/fixtures/hand.png"),
    ("empty-frame", "_shots/camera-probe.png"),
)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17))


def fn_path(rel):
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def fn_model():
    base = os.path.join(ROOT, "py", "models")
    names = sorted(f for f in os.listdir(base) if f.lower().endswith(".onnx"))
    return os.path.join(base, "end2end.onnx" if "end2end.onnx" in names else names[0])


def fn_rule_table(gm, min_score, kps_min, geom=None):
    """逐条闸门：规则名 / 实测值 / 阈值 / 是否通过（顺序与 track.detect 判定一致）。"""
    g = geom or di.gate_config()
    lo, hi = di.GATE_CHAIN_RANGE
    am, ax = float(g["min_area_ratio"]), float(g["max_area_ratio"])
    tip_min = float(g["min_tip_spread"])
    rows = [
        {"gate": "GATE_STRONG count(score>=%.2f)" % di.GATE_STRONG,
         "value": gm["strongCount"], "rule": ">= %d" % trk.TRK_STRONG_MIN,
         "pass": gm["strongCount"] >= trk.TRK_STRONG_MIN},
        {"gate": "detect_min_score/bboxScore",
         "value": gm["bboxScore"], "rule": ">= %.3f" % min_score,
         "pass": gm["bboxScore"] >= min_score},
        {"gate": "kps_min_score/kpsScoreMin",
         "value": gm["kpsScoreMin"], "rule": ">= %.3f" % kps_min,
         "pass": gm["kpsScoreMin"] >= kps_min},
        {"gate": "chainOverPalm",
         "value": gm["chainOverPalm"], "rule": "in [%.2f,%.2f]" % (lo, hi),
         "pass": lo <= gm["chainOverPalm"] <= hi},
        {"gate": "tipSpreadOverPalm",
         "value": gm["tipSpreadOverPalm"], "rule": ">= %.2f" % tip_min,
         "pass": gm["tipSpreadOverPalm"] >= tip_min},
        {"gate": "areaOverFrame",
         "value": gm["areaOverFrame"], "rule": "in [%.3f,%.2f]" % (am, ax),
         "pass": am <= gm["areaOverFrame"] <= ax},
    ]
    return rows


def fn_overlay(name, rgb, kps, note):
    """原图 + 原始 21 点骨架，缩到最长边 960 落盘；无关键点就存原图。"""
    canvas = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    side = max(canvas.size)
    line_w = max(2, int(round(side / 320)))
    dot_r = max(3, int(round(side / 180)))
    if kps is not None:
        for a, b in EDGES:
            draw.line([kps[a][0], kps[a][1], kps[b][0], kps[b][1]], fill=(0, 230, 60), width=line_w)
        for i, p in enumerate(kps):
            x, y = float(p[0]), float(p[1])
            fill = (255, 40, 40) if i == di.WRIST else (255, 235, 0)
            draw.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=fill)
    draw.text((6, 6), note[:72], fill=(255, 255, 255))
    scale = MAX_SIDE / float(side)
    if scale < 1.0:
        canvas = canvas.resize((max(1, int(round(canvas.width * scale))),
                                max(1, int(round(canvas.height * scale)))),
                               Image.Resampling.BILINEAR)
    os.makedirs(SHOTS, exist_ok=True)
    path = os.path.join(SHOTS, "fn-%s.png" % name)
    canvas.save(path)
    return path, list(canvas.size)


CROP_PROBE = {"33": (46, 136, 150, 336)}   # 手工粗框：唇边抬手区域（33.jpg 原图像素）


def fn_crop_probe(name, rgb, model, min_score, kps_min):
    """手工粗框裁剪后单独推理：验证「模型在 256 输入下丢失小手」而非「闸门杀掉真手」。"""
    x0, y0, x1, y1 = CROP_PROBE[name]
    sub = rgb[y0:y1, x0:x1]
    kps, _ = di.run_onnx(sub, model, flip=True)
    arr = np.asarray(kps, dtype=np.float32)
    gm = di.gate_metrics(arr, sub.shape[1], sub.shape[0])
    full = np.array(arr, copy=True)
    full[:, 0] += x0
    full[:, 1] += y0
    return {"crop": [x0, y0, x1, y1], "cropSize": [int(sub.shape[1]), int(sub.shape[0])],
            "bboxScore": gm["bboxScore"], "kpsScoreMin": gm["kpsScoreMin"],
            "chainOverPalm": gm["chainOverPalm"],
            "tipSpreadOverPalm": gm["tipSpreadOverPalm"],
            "areaOverFrame": gm["areaOverFrame"], "strongCount": gm["strongCount"],
            "badAtCurrent": di.gate_reasons(gm, min_score, kps_min),
            "verdict": di.gate_verdict(gm, min_score, kps_min),
            "kpsFullFrame": [[round(float(v), 2) for v in p] for p in full]}, full


def fn_sample(name, rel, model, min_score, kps_min):
    with Image.open(fn_path(rel)) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    h, w = rgb.shape[:2]
    row = {"name": name, "path": rel, "size": [int(w), int(h)], "kpsCount": None,
           "handsRaw": 0, "runs": {}, "overlay": None}
    for key, flip in (("flip", True), ("plain", False)):
        kps, meta = di.run_onnx(rgb, model, flip=flip)
        arr = np.asarray(kps, dtype=np.float32)
        gm = di.gate_metrics(arr, w, h)
        row["handsRaw"] = 1 if len(arr) >= 21 else 0
        row["kpsCount"] = int(len(arr))
        row["runs"][key] = {
            "flipTTA": meta.get("flipTTA"), "bboxRaw": gm["bbox"],
            "bboxTrack": [round(float(v), 2) for v in trk.trk_bbox(arr)],
            "bboxScore": gm["bboxScore"], "kpsScoreMean": gm["kpsScoreMean"],
            "kpsScoreMin": gm["kpsScoreMin"], "strongCount": gm["strongCount"],
            "palmSpanPx": gm["palmSpanPx"], "chainPx": gm["chainPx"],
            "chainOverPalm": gm["chainOverPalm"], "tipSpreadPx": gm["tipSpreadPx"],
            "tipSpreadOverPalm": gm["tipSpreadOverPalm"], "areaOverFrame": gm["areaOverFrame"],
            "rules": fn_rule_table(gm, min_score, kps_min),
            "badAtCurrent": di.gate_reasons(gm, min_score, kps_min),
            "verdict": di.gate_verdict(gm, min_score, kps_min),
            "kps": arr,
        }
    r = row["runs"]["flip"]
    row["rejectedBy"] = [x["gate"] for x in r["rules"] if not x["pass"]]
    if name in FN_NAMES:
        note = "raw kps flipTTA | rejected: %s" % (",".join(row["rejectedBy"]) or "none")
        path, size = fn_overlay(name, rgb, r["kps"], note)
        row["overlay"] = os.path.relpath(path, ROOT).replace("\\", "/")
        row["overlaySize"] = size
    if name in CROP_PROBE:
        probe, full = fn_crop_probe(name, rgb, model, min_score, kps_min)
        row["cropProbe"] = probe
        note = "crop probe %s | score %.3f" % (probe["crop"], probe["bboxScore"])
        path, size = fn_overlay(name + "-crop", rgb, full, note)
        row["cropOverlay"] = os.path.relpath(path, ROOT).replace("\\", "/")
    for key in ("flip", "plain"):
        row["runs"][key]["kps"] = [[round(float(v), 2) for v in p]
                                   for p in row["runs"][key]["kps"]]
    return row


def main():
    summary = {"ok": False, "model": None, "thresholds": None, "samples": [], "error": None,
               "trackGates": {"TRK_STRONG_MIN": trk.TRK_STRONG_MIN,
                              "TRK_MIN_KPS_SCORE": trk.TRK_MIN_KPS_SCORE,
                              "GATE_STRONG": di.GATE_STRONG,
                              "GATE_CHAIN_RANGE": list(di.GATE_CHAIN_RANGE),
                              "geom": di.gate_config()}}
    try:
        model = fn_model()
        summary["model"] = os.path.basename(model)
        min_score, kps_min = di.gate_thresholds()
        summary["thresholds"] = {"detect_min_score": min_score, "kps_min_score": kps_min}
        for name, rel in SAMPLES:
            row = fn_sample(name, rel, model, min_score, kps_min)
            summary["samples"].append(row)
            r = row["runs"]["flip"]
            print(json.dumps({"name": name, "size": row["size"], "handsRaw": row["handsRaw"],
                              "strong": r["strongCount"], "bboxScore": r["bboxScore"],
                              "kpsMean": r["kpsScoreMean"], "kpsMin": r["kpsScoreMin"],
                              "chain": r["chainOverPalm"], "tip": r["tipSpreadOverPalm"],
                              "area": r["areaOverFrame"], "palmPx": r["palmSpanPx"],
                              "rejectedBy": row["rejectedBy"], "overlay": row["overlay"],
                              "verdict": {k: r["verdict"][k] for k in ("weak", "drop")},
                              "cropProbe": {k: v for k, v in (row.get("cropProbe") or {}).items()
                                            if k not in ("kpsFullFrame", "verdict")},
                              "cropVerdict": {k: (row.get("cropProbe") or {}).get("verdict", {})
                                              .get(k) for k in ("weak", "drop")}},
                             ensure_ascii=True), flush=True)
        os.makedirs(SHOTS, exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        summary["ok"] = True
        summary["out"] = os.path.relpath(OUT_JSON, ROOT).replace("\\", "/")
    except Exception as exc:  # noqa: BLE001
        import traceback
        summary["error"] = type(exc).__name__ + ": " + str(exc)[:300]
        summary["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps({"ok": summary["ok"], "error": summary["error"],
                      "out": summary.get("out"), "model": summary["model"],
                      "thresholds": summary["thresholds"],
                      "rejected": {r["name"]: r["rejectedBy"] for r in summary["samples"]}},
                     ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
