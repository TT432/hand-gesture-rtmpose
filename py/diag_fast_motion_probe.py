"""快速移动离线用例的素材探针：报 fixture 尺寸、手框与检测候选，用来定合成画布与平移行程。

只读 fixture、不写盘；末行单行 JSON。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
from trt_backend import trt_register_dll                  # noqa: E402


def main():
    trt_register_dll()
    res = {"ok": False, "errors": []}
    try:
        det = hd2.Detector()
        res["detBackend"] = det.backend
        for name, path in (("single", htt.SINGLE), ("two", htt.TWO), ("edges", htt.EDGES)):
            img = htt.htt_load(path)
            cands, meta = det.detect(img, "full")
            res[name] = {"path": os.path.relpath(path, htt.ROOT).replace("\\", "/"),
                         "size": [int(img.shape[1]), int(img.shape[0])],
                         "scoreMax": meta["scoreMax"], "rows": meta["rows"],
                         "cands": [[round(float(c["score"]), 4),
                                    [round(float(v), 1) for v in c["bbox"]]] for c in cands[:6]]}
        res["singleTruth"] = [{"bbox": list(t["bbox"])} for t in hd2.SYNTH_TRUTH]
        with open(htt.EDGES_TRUTH, "r", encoding="utf-8") as fh:
            res["edgesTruth"] = json.load(fh)["truths"]
        res["ok"] = True
    except Exception as exc:                             # noqa: BLE001
        import traceback
        res["errors"].append("%s: %s" % (type(exc).__name__, str(exc)[:300]))
        res["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(res, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
