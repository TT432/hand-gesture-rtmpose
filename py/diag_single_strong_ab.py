"""单手 fixture 的 21 点强点数 A/B：预测开启 vs 预测强制关闭（把 htt_predict_box 打成返回 None）。

用于分辨「静止手 19 强点」是运动预测引入的还是 bbox 平滑本来就有的抖动。只读 fixture、不写盘。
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


def run(det, pose, thr, geom, img, patch_off):
    orig = htt.htt_predict_box
    if patch_off:
        htt.htt_predict_box = lambda *a, **k: None
    try:
        tracker = htt.HttTracker(det, pose, thr, geom)
        tracker.frame(img, "warmup")
        rows = []
        for i in (2, 3, 4):
            rec = tracker.frame(img, "single#%d" % i)
            t = rec["diagnostics"]["tracks"][0]
            rows.append({"i": i, "kpsStrong": rec["handsFull"][0]["kpsStrong"],
                         "cropSrc": t.get("cropSrc"), "vel": t.get("vel"),
                         "pad": t.get("cropPad"),
                         "kpsMean": round(rec["handsFull"][0]["kpsScoreMean"], 4)})
        return rows
    finally:
        htt.htt_predict_box = orig


def main():
    trt_register_dll()
    res = {"ok": False, "errors": []}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        img = htt.htt_load(htt.SINGLE)
        res["withPrediction"] = run(det, pose, thr, geom, img, False)
        res["withoutPrediction"] = run(det, pose, thr, geom, img, True)
        res["ok"] = True
    except Exception as exc:                              # noqa: BLE001
        import traceback
        res["errors"].append("%s: %s" % (type(exc).__name__, str(exc)[:300]))
        res["traceback"] = traceback.format_exc()[-800:]
    print(json.dumps(res, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
