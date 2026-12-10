"""验收：5 张官方图 + 空场景摄像头帧，按与线上完全相同的闸门判定回调 hands/弱手/原因。

图像：跑 di.run_onnx + di.gate_verdict，打印 hands/bboxScore/kpsScoreMean/kpsScoreMin，
      叠加图写 _shots/ref-<name>.png（最长边 960）。
空场景：开摄像头连读 probe_frames 帧（1280×720），逐帧算原始指标与判定，
      汇总写 _shots/fn-gate-scan.json，stdout 只打印范围统计，作为 weak_min_score 的分界依据。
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
SCAN_JSON = os.path.join(SHOTS, "fn-gate-scan.json")
MAX_SIDE = 960
REFS = (("1402", ".research/ref_images/1402.jpg"), ("784", ".research/ref_images/784.jpg"),
        ("9", ".research/ref_images/9.jpg"), ("33", ".research/ref_images/33.jpg"),
        ("sunglasses", ".research/ref_images/sunglasses.jpg"),
        ("local-hand", "tests/fixtures/hand.png"))
EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17))


def ac_path(rel):
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def ac_overlay(name, rgb, kps, verdict, hands):
    """原图 + 21 点骨架（保留=绿 / 弱手=橙 / 被闸门丢弃=灰，仍画出原始点位置）。"""
    canvas = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    side = max(canvas.size)
    line_w = max(2, int(round(side / 320)))
    dot_r = max(3, int(round(side / 180)))
    edge = (110, 110, 110) if not hands else ((255, 150, 0) if verdict["weak"] else (0, 230, 60))
    for a, b in EDGES:
        draw.line([kps[a][0], kps[a][1], kps[b][0], kps[b][1]], fill=edge, width=line_w)
    for i, p in enumerate(kps):
        x, y = float(p[0]), float(p[1])
        fill = (255, 40, 40) if i == di.WRIST else (255, 235, 0)
        draw.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=fill)
    draw.text((6, 6), "hands=%d weak=%d" % (hands, int(bool(hands) and verdict["weak"])),
              fill=(255, 255, 255))
    scale = MAX_SIDE / float(side)
    if scale < 1.0:
        canvas = canvas.resize((max(1, int(round(canvas.width * scale))),
                                max(1, int(round(canvas.height * scale)))),
                               Image.Resampling.BILINEAR)
    os.makedirs(SHOTS, exist_ok=True)
    path = os.path.join(SHOTS, "ref-%s.png" % name)
    canvas.save(path)
    return path, list(canvas.size)


def ac_image(name, rel, model, thr, geom):
    with Image.open(ac_path(rel)) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    h, w = rgb.shape[:2]
    kps, meta = di.run_onnx(rgb, model, flip=di.flip_tta_enabled())
    arr = np.asarray(kps, dtype=np.float32)
    gm = di.gate_metrics(arr, w, h)
    verdict = di.gate_verdict(gm, *thr, geom=geom)
    strong = int((arr[:, 2] >= di.GATE_STRONG).sum())
    hands = 1 if (strong >= trk.TRK_STRONG_MIN and not verdict["drop"]) else 0
    path, size = ac_overlay(name, rgb, arr, verdict, hands)
    return {"name": name, "size": [int(w), int(h)], "hands": hands, "weak": verdict["weak"],
            "strongCount": strong, "bboxScore": gm["bboxScore"],
            "kpsScoreMean": gm["kpsScoreMean"], "kpsScoreMin": gm["kpsScoreMin"],
            "chainOverPalm": gm["chainOverPalm"], "tipSpreadOverPalm": gm["tipSpreadOverPalm"],
            "areaOverFrame": gm["areaOverFrame"], "gate": verdict["bad"],
            "overlay": os.path.relpath(path, ROOT).replace("\\", "/"), "overlaySize": size}


def ac_scan(model, thr, geom, frames):
    """开摄像头连读 frames 帧，逐帧原始指标 + 判定；空场景误报的分界依据。"""
    import cv2

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    if not cap.isOpened():
        return {"ok": False, "error": "camera open failed index=0"}
    rows = []
    try:
        for i in range(frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                rows.append({"i": i, "readOk": False})
                continue
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            kps, _ = di.run_onnx(rgb, model, flip=di.flip_tta_enabled())
            arr = np.asarray(kps, dtype=np.float32)
            gm = di.gate_metrics(arr, int(frame.shape[1]), int(frame.shape[0]))
            verdict = di.gate_verdict(gm, *thr, geom=geom)
            strong = int((arr[:, 2] >= di.GATE_STRONG).sum())
            rows.append({"i": i, "readOk": True, "strong": strong,
                         "bboxScore": gm["bboxScore"], "kpsScoreMin": gm["kpsScoreMin"],
                         "chainOverPalm": gm["chainOverPalm"],
                         "tipSpreadOverPalm": gm["tipSpreadOverPalm"],
                         "areaOverFrame": gm["areaOverFrame"],
                         "soft": verdict["soft"], "hard": verdict["hard"],
                         "weak": verdict["weak"], "drop": verdict["drop"]})
    finally:
        cap.release()
    seen = [r for r in rows if r.get("readOk")]
    geo_ok = [r for r in seen if not r["hard"]]
    return {"ok": True, "frames": len(seen), "readFail": len(rows) - len(seen),
            "weakCount": sum(1 for r in seen if r["weak"]),
            "softCount": sum(1 for r in seen if r["soft"]),
            "hardCount": sum(1 for r in seen if r["hard"]),
            "maxBboxScore": max((r["bboxScore"] for r in seen), default=None),
            "maxBboxScoreGeoOk": max((r["bboxScore"] for r in geo_ok), default=None),
            "geoOkFrames": len(geo_ok), "rows": rows}


def ac_weak_path():
    """弱手端到端：把 33 的手部区域当一帧喂给 DemoApp.step，验证 weak=True 时五指 certain=False。"""
    import app as appmod

    with Image.open(ac_path(".research/ref_images/33.jpg")) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    x0, y0, x1, y1 = 46, 136, 150, 336
    frame = np.ascontiguousarray(rgb[y0:y1, x0:x1][:, :, ::-1])
    demo = appmod.DemoApp(appmod.app_load_config())
    res = demo.step(frame, 0.0, 0.0)
    certain = ({n: bool(res["states"][n]["certain"]) for n in res["states"]}
               if res["states"] else None)
    return {"frame": [x1 - x0, y1 - y0], "hands": res["hands"], "weak": res["weak"],
            "certain": certain, "folded": res["folded"],
            "dropped": res["dropped"], "gate": demo.tracker.gate_reasons}


def main():
    out = {"ok": False, "model": None, "thresholds": None, "geom": None, "images": [],
           "scan": None, "error": None}
    try:
        base = os.path.join(ROOT, "py", "models")
        names = sorted(f for f in os.listdir(base) if f.lower().endswith(".onnx"))
        model = os.path.join(base, "end2end.onnx" if "end2end.onnx" in names else names[0])
        out["model"] = os.path.basename(model)
        thr = di.gate_thresholds()
        geom = di.gate_config()
        out["thresholds"] = {"detect_min_score": thr[0], "kps_min_score": thr[1]}
        out["geom"] = geom
        for name, rel in REFS:
            row = ac_image(name, rel, model, thr, geom)
            out["images"].append(row)
            print(json.dumps({k: row[k] for k in ("name", "size", "hands", "weak", "strongCount",
                                                  "bboxScore", "kpsScoreMean", "kpsScoreMin",
                                                  "gate", "overlay")}, ensure_ascii=True),
                  flush=True)
        out["weakPath"] = ac_weak_path()
        print(json.dumps(out["weakPath"], ensure_ascii=True), flush=True)
        out["scan"] = ac_scan(model, thr, geom, 45)
        if out["scan"].get("ok"):
            with open(SCAN_JSON, "w", encoding="utf-8") as fh:
                json.dump(out["scan"], fh, ensure_ascii=False)
            print(json.dumps({k: v for k, v in out["scan"].items() if k != "rows"},
                             ensure_ascii=True), flush=True)
        elif out["scan"].get("error"):
            print(json.dumps({"scan": out["scan"]["error"]}, ensure_ascii=True), flush=True)
        out["ok"] = all(True for _ in out["images"])
    except Exception as exc:  # noqa: BLE001
        import traceback
        out["error"] = type(exc).__name__ + ": " + str(exc)[:300]
        out["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps({"ok": out["ok"], "error": out["error"],
                      "hands": {r["name"]: r["hands"] for r in out["images"]},
                      "weakPath": out.get("weakPath"),
                      "scanWeak": (out["scan"] or {}).get("weakCount"),
                      "scanMaxScore": (out["scan"] or {}).get("maxBboxScore"),
                      "scanMaxScoreGeoOk": (out["scan"] or {}).get("maxBboxScoreGeoOk")},
                     ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
