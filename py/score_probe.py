"""诊断脚本：对正/负样本各跑一次 HandTracker.detect，打印检测框置信度与 21 点分数分布。

正样本 = tests/fixtures/hand.png（真手），负样本 = _shots/camera-probe.png（宿舍空场景 + 背影）。
每个样本独立建会话（不继承上一次的 ROI），逐样本一行 JSON，末行是汇总 JSON。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_image as di  # noqa: E402
import track  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = (("pos", "tests/fixtures/hand.png"), ("neg", "_shots/camera-probe.png"))
MODEL_DIR = "py/models"
# 闸门阈值取 py/config.json 的 detect_min_score / kps_min_score（本脚本按同一口径判定）
THRESHOLDS = di.gate_thresholds()


def sp_load_bgr(rel):
    from PIL import Image

    path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        raise FileNotFoundError("样本不存在: " + path)
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def sp_probe_one(tag, rel):
    tracker = track.HandTracker(MODEL_DIR, gate_enabled=False)   # 关闸取原始分数，闸门判定另算
    frame = sp_load_bgr(rel)
    h, w = frame.shape[:2]
    hands = tracker.detect(frame)
    row = {"sample": tag, "img": rel, "size": [int(w), int(h)],
           "models": os.path.basename(tracker.model_path), "path": tracker.last_path,
           "hands": len(hands), "droppedRaw": int(tracker.dropped)}
    if not hands:
        row.update({"bboxScore": None, "kpsScoreMean": None, "kpsScoreMin": None,
                    "bbox": None, "palmSpanPx": None, "kps": [], "gate": ["no-candidate"]})
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row
    hand = hands[0]
    kps = np.asarray(hand["kps"], dtype=np.float32)
    scores = kps[:, 2]
    bbox = [round(float(v), 2) for v in np.asarray(hand["bbox"], dtype=np.float32)]
    gm = di.gate_metrics(kps, w, h)
    row.update({k: gm[k] for k in ("bboxScore", "kpsScoreMean", "kpsScoreMin", "palmSpanPx",
                                   "chainPx", "tipSpreadPx", "chainOverPalm",
                                   "tipSpreadOverPalm", "areaOverFrame", "strongCount")})
    row.update({
        "bbox": bbox,
        "gate": di.gate_reasons(gm, *THRESHOLDS),
        "scoresSorted": [round(float(s), 4) for s in np.sort(scores)[::-1]],
        "kps": [[round(float(x), 2), round(float(y), 2), round(float(s), 4)]
                for x, y, s, in zip(kps[:, 0], kps[:, 1], kps[:, 2])],
    })
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def sp_models_info():
    info = {"model": None, "outputs": [], "providers": [], "inputType": None}
    tracker = track.HandTracker(MODEL_DIR)
    info["model"] = os.path.basename(tracker.model_path)
    info["providers"] = tracker.providers
    info["inputType"] = str(tracker.session.get_inputs()[0].type)
    info["inputShape"] = [str(d) for d in tracker.session.get_inputs()[0].shape]
    info["outputs"] = [[str(o.name), [str(d) for d in o.shape]]
                       for o in tracker.session.get_outputs()]
    return info


def main():
    out = {"models": None, "thresholds": {"detect": THRESHOLDS[0], "kps": THRESHOLDS[1]},
           "samples": [], "scores": {}}
    keys = ("bboxScore", "kpsScoreMean", "kpsScoreMin", "bbox", "palmSpanPx",
            "chainOverPalm", "tipSpreadOverPalm", "areaOverFrame", "strongCount")
    try:
        out["models"] = sp_models_info()
        for tag, rel in SAMPLES:
            row = sp_probe_one(tag, rel)
            out["samples"].append({k: row.get(k) for k in
                                   ("sample", "img", "hands", "gate", "droppedRaw") + keys})
            out["scores"][tag] = {k: row.get(k) for k in keys}
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001 - 诊断脚本不静默失败
        import traceback

        out["ok"] = False
        out["error"] = type(exc).__name__ + ": " + str(exc)[:400]
        out["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
