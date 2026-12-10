"""紧凑视图：读 .dev/hand_two_map_probe.json，只打关键数字（stdout 有 6000 字符上限）。"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, ".dev", "hand_two_map_probe.json")


def main():
    with open(SRC, encoding="utf-8") as fh:
        res = json.load(fh)
    out = {"ok": res["ok"], "unmapMaxDevPx": res["unmapMaxDevPx"],
           "unmap": [[r["window"], r["rect"], r["scale"], r["pad"], r["maxDevPx"]]
                     for r in res["unmap"]],
           "truth": [{"image": c["image"], "truth": c["truth"],
                      "full": c["full"] and [c["full"]["bbox"], c["full"]["score"],
                                             c["full"]["edgeDevPx"]],
                      "pairs": c["pairs"], "maxDevPx": c.get("maxDevPx")}
                     for c in res["truthCases"]]}
    rf = res.get("realFrame") or {}
    kp = rf.get("kps") or {}
    out["realFrameKps"] = {k: kp.get(k) for k in
                           ("window", "bboxFull", "bboxWin", "bboxMaxDevPx", "scoreFull",
                            "scoreWin", "kpsMeanFull", "kpsMeanWin", "acceptedFull",
                            "acceptedWin", "kpsDevMedianPx", "kpsDevMaxPx", "skipped")}
    out["realFrameWindows"] = [
        {"window": c["window"], "nAboveThr": c["nCandAboveThr"],
         "poses": [[p["rank"], p["score"], p["bbox"], p["kpsMean"], p["kpsMin"], p["accepted"],
                    (p["gate"] or [""])[0][:34]] for p in c["poses"]]}
        for c in (rf.get("cases") or [])]
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
