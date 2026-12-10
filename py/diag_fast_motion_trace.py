"""快速移动单手序列的逐帧追踪（只读诊断）：打印手数/速度/裁剪来源/补检原因/建 track 记录。

不改产品逻辑，只在 .dev 落一份逐帧明细供归因。末行单行 JSON。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                             # noqa: E402
import hand_track_two as htt                              # noqa: E402
from trt_backend import trt_register_dll                  # noqa: E402

OUT = os.path.join(ROOT, ".dev", "fast_motion_trace.json")


def trace(tracker, img, tag, out):
    rec = tracker.frame(img, tag)
    tracks = [{"id": t["id"], "miss": t["misses"], "src": t.get("cropSrc"),
               "pad": t.get("cropPad"), "vel": t.get("vel"), "ok": t["accepted"],
               "stage": t["stage"], "kps": t.get("kpsStrong"),
               "reason": (t.get("dropReason") or "")[:60]}
              for t in rec["diagnostics"]["tracks"]]
    row = {"i": rec["index"], "n": rec["handCount"],
           "ids": [h["trackId"] for h in rec["handsFull"]],
           "tracks": tracks, "detect": rec["detectRan"], "why": rec["detectWhy"],
           "held": rec.get("detectHeld"),
           "spawn": [c.get("stage") for w in rec["diagnostics"]["windows"] for c in w["cands"]
                     if c.get("stage") in ("accepted", "verified", "dedupe_post")],
           "dup": [[d["id"], d["why"][:50]] for d in rec["diagnostics"]["dupTracks"]],
           "pruned": [[p["id"], p["misses"], (p.get("reason") or "")[:50]]
                      for p in rec["diagnostics"]["pruned"]],
           "gate": [[g["score"], g["kpsScoreMean"], g["kpsMin"]] for g in
                    rec["diagnostics"]["poseGateCands"]],
           "cands": [[[round(float(c["score"]), 4), [round(float(v), 1) for v in c["bbox"]],
                       c.get("stage"), (c.get("verified") or {}).get("kpsStrong"),
                       (c.get("verified") or {}).get("kpsScoreMean"),
                       (c.get("verified") or {}).get("kpsBbox"),
                       (c.get("dropReason") or "")[:60]]
                      for c in w["cands"][:6]] for w in rec["diagnostics"]["windows"]],
           "boxes": [[t["id"], [round(float(v), 1) for v in t["bbox"]]]
                     for t in rec["diagnostics"]["tracks"] if t.get("stage") == "track_pose"]}
    out.append(row)
    return rec


def main():
    trt_register_dll()
    res = {"ok": False, "errors": []}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        single = htt.htt_load(htt.SINGLE)
        box = (det.detect(single, "full")[0] or [{}])[0].get("bbox") or [131.3, 190.8, 338.8, 713.9]
        f1, spec1 = htt.htt_move_single_frames(single, box)
        tracker = htt.HttTracker(det, pose, thr, geom)
        rows = []
        trace(tracker, f1[0], "warmup", rows)
        rows = []
        for i, img in enumerate(f1):
            trace(tracker, img, "f#%d" % (i + 1), rows)
        res["spec"] = spec1
        res["frames"] = rows
        res["interesting"] = [r for r in rows if r["n"] != 1 or r["spawn"] or r["dup"] or r["pruned"]]
        res["handCounts"] = [r["n"] for r in rows]
        res["ok"] = True
    except Exception as exc:                              # noqa: BLE001
        import traceback
        res["errors"].append("%s: %s" % (type(exc).__name__, str(exc)[:300]))
        res["traceback"] = traceback.format_exc()[-1200:]
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        res["out"] = os.path.relpath(OUT, ROOT).replace("\\", "/")
    except OSError as exc:
        res["errors"].append("write: %s" % exc)
    print(json.dumps({"ok": res["ok"], "errors": res["errors"], "out": res.get("out"),
                      "handCounts": res.get("handCounts"),
                      "interesting": res.get("interesting")}, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
