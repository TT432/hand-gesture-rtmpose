"""单手 30 帧抖动序列的强点归因：逐帧记 kpsStrong / 弱点序号 / track bbox 与画面边距。

回答「为什么 frames_with_1hand=30/30 但 21 点全强点只有 N/30」——是 track 丢了手，还是 fixture 那只手
贴着画面底边、±3px 抖动把腕点挤出画面。输出单行 JSON，明细写 .dev/single_seq_strong.json。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                            # noqa: E402
from trt_backend import trt_register_dll                 # noqa: E402

OUT = os.path.join(ROOT, ".dev", "single_seq_strong.json")


def main():
    trt_register_dll()
    det, pose = hd2.Detector(), hd2.Pose()
    thr, geom = di.gate_thresholds(), di.gate_config()
    img = htt.htt_load(htt.SINGLE)
    h, w = img.shape[:2]
    tracker = htt.HttTracker(det, pose, thr, geom)
    tracker.frame(img, "warmup")
    rows = []
    for i in range(htt.SEQ_FRAMES):
        dx, dy = htt.JITTER[i % len(htt.JITTER)]
        rec = tracker.frame(htt.htt_seq_frame(img, i), "seq#%d" % (i + 1))
        hands = rec["handsFull"]
        tr = rec["diagnostics"]["tracks"]
        rows.append({
            "i": i + 1, "jitter": [dx, dy], "handCount": rec["handCount"],
            "kpsStrong": [hh["kpsStrong"] for hh in hands],
            "kpsWeakIdx": [k for hh in hands for k, p in enumerate(hh["kps21"])
                           if p[2] < di.GATE_STRONG],
            "kpsMin": [hh["kpsMin"] for hh in hands],
            "kpsMean": [hh["kpsScoreMean"] for hh in hands],
            "trackBbox": [[t["id"], t["bbox"], t["misses"], (t.get("dropReason") or "")[:40]] for t in tr],
            "edgePx": [[round(t["bbox"][1]), round(h - t["bbox"][3]),
                        round(t["bbox"][0]), round(w - t["bbox"][2])] for t in tr],
            "detect": rec["detectRan"], "poses": rec["posesUsed"],
            "trackFrames": 0 if rec["detectRan"] else 1,
            "totalMs": rec["total_ms"]})
    strong = [r for r in rows if r["kpsStrong"] and all(s == 21 for s in r["kpsStrong"])]
    weak = [r for r in rows if not (r["kpsStrong"] and all(s == 21 for s in r["kpsStrong"]))]
    import camera_two_hand_check as cthc             # 不打摄像头，只验 notes 字符串与阈值口径一致
    notes = {m: cthc.cthc_notes(m, "trt") for m in cthc.CTHC_MODES}
    res = {"imageSize": [w, h], "frames": len(rows), "notes": notes,
           "strong21Frames": len(strong), "weakFrames": len(weak),
           "oneHandFrames": sum(1 for r in rows if r["handCount"] == 1),
           "twoHandFrames": sum(1 for r in rows if r["handCount"] >= 2),
           "trackFrames": sum(r["trackFrames"] for r in rows),
           "weakDetail": [{"i": r["i"], "jitter": r["jitter"], "kpsStrong": r["kpsStrong"],
                           "weakIdx": r["kpsWeakIdx"], "kpsMin": r["kpsMin"],
                           "edgePx": r["edgePx"]} for r in weak],
           "rows": rows}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"ok": True, "imageSize": [w, h], "strong21Frames": len(strong),
                      "weakFrames": len(weak), "oneHandFrames": res["oneHandFrames"],
                      "trackFrames": res["trackFrames"], "notes": notes,
                      "weakDetail": res["weakDetail"]}, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
