"""窗口路径对照实验（只读图像，不开摄像头、不改任何阈值）。

A 几何：每个窗口 crop 经 tensor() 后的缩放是否保宽高比、补边是否居中（nw/nh 与 px/py）。
B 反算：往 raw_dets 注入「已知整帧框 → 该窗口输入空间」的框，看 detect() 反算回整帧的偏差 px。
   —— 这一步与模型无关，专门证明「映射回原图时 scale/pad 是否用同一套参数」。
C 真值锚定：贴边/双手合成图有真值框，在整帧与窗口两条路径各取「离真值最近」的框比对四边偏差。
D 真机帧：整帧 crop 与窗口 crop 各 pose 一次同一只手，比对 21 点映射回整帧后的偏差 px。
末行单行 JSON；明细写 .dev/hand_two_map_probe.json。
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                      # noqa: E402

import detect_image as di                               # noqa: E402
import hand_detect_two as hd2                           # noqa: E402
from trt_backend import trt_register_dll                # noqa: E402

REAL = os.path.join(ROOT, "_shots", "two_hand_camera.png")
EDGE = os.path.join(ROOT, ".dev", "fixtures", "hand_edge_right_1280x720.png")
TWO_EDGES = os.path.join(ROOT, ".dev", "fixtures", "hand_two_edges_1280x720.png")
OUT = os.path.join(ROOT, ".dev", "hand_two_map_probe.json")


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])   # noqa: E731
    inter = iw * ih
    return inter / max(1e-9, ar(a) + ar(b) - inter)


def geometry(det, w, h):
    t, px, py, scale = det.tensor(np.zeros((h, w, 3), dtype=np.uint8))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return {"crop": [w, h], "inputWH": [nw, nh], "scale": round(scale, 6),
            "padWH": [int(px), int(py)],
            "aspectRelErr": round(abs(nw / float(nh) - w / float(h)) / (w / float(h)), 6),
            "centerPadErrPx": [round(abs(px - (320 - nw) / 2.0), 3),
                               round(abs(py - (320 - nh) / 2.0), 3)],
            "tensorShape": list(t.shape)}


def unmap_roundtrip(det, w, h, plans):
    """B：注入已知框 → detect() 反算。非零偏差＝tensor() 与 detect() 的 scale/pad 不一致。"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    rows = []
    for name, x0, y0, x1, y1 in plans:
        crop = img[y0:y1, x0:x1]
        _, px, py, s = det.tensor(crop)
        known = [x0 + min(40.0, (x1 - x0) / 8.0), y0 + min(30.0, (y1 - y0) / 8.0),
                 x0 + min(120.0, (x1 - x0) / 4.0), y0 + min(180.0, (y1 - y0) / 3.0)]
        loc = [(known[0] - x0) * s + px, (known[1] - y0) * s + py,
               (known[2] - x0) * s + px, (known[3] - y0) * s + py]
        fake = np.array([loc + [0.9]], dtype="float32")
        orig = det.raw_dets
        det.raw_dets = lambda _t, _f=fake: _f                 # noqa: E731 - 注入已知响应
        try:
            cands, meta = det.detect(crop, name)
        finally:
            det.raw_dets = orig
        b = cands[0]["bbox"]
        got = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        rows.append({"window": name, "rect": [x0, y0, x1, y1], "knownBbox": known,
                     "unmappedBbox": [round(v, 4) for v in got],
                     "maxDevPx": round(max(abs(a - c) for a, c in zip(got, known)), 6),
                     "scale": round(meta["scale"], 6), "pad": meta["pad"],
                     **geometry(det, x1 - x0, y1 - y0)})
    return rows


def best_near(cands, truth):
    """离真值最近的框（按中心距），返回 (cand, centerDistPx)。"""
    if not cands:
        return None, None

    def cd(b):
        return abs((b[0] + b[2]) / 2.0 - (truth[0] + truth[2]) / 2.0) + \
            abs((b[1] + b[3]) / 2.0 - (truth[1] + truth[3]) / 2.0)
    c = min(cands, key=lambda x: cd(x["bbox"]))
    return c, round(cd(c["bbox"]), 2)


def truth_compare(det, img, truth, tag):
    """C：整帧路径 vs 窗口路径，各取离真值最近的框，比对四边与中心偏差。"""
    h, w = img.shape[:2]
    full, _ = det.detect(img, "full")
    out = {"image": tag, "size": [w, h], "truth": [round(v, 2) for v in truth],
           "fullGeo": geometry(det, w, h), "full": None, "windows": [], "pairs": []}
    cf, df = best_near(full, truth)
    if cf:
        out["full"] = {"bbox": [round(v, 2) for v in cf["bbox"]], "score": round(cf["score"], 4),
                       "centerDistPx": df, "edgeDevPx": [round(abs(a - b), 2) for a, b in
                                                         zip(cf["bbox"], truth)]}
    for name, x0, y0, x1, y1 in hd2.windows_of(img):
        if name == "full":
            continue
        local, meta = det.detect(img[y0:y1, x0:x1], name)
        cands = [dict(c, bbox=[c["bbox"][0] + x0, c["bbox"][1] + y0,
                               c["bbox"][2] + x0, c["bbox"][3] + y0]) for c in local]
        cw, dc = best_near(cands, truth)
        row = {"window": name, "rect": [x0, y0, x1, y1],
               "geo": {"scale": round(meta["scale"], 6), "pad": meta["pad"]},
               "nCand": len(cands), "top3": [[round(c["score"], 4),
                                              [round(v, 1) for v in c["bbox"]]]
                                             for c in cands[:3]]}
        if cw:
            row.update({"bbox": [round(v, 2) for v in cw["bbox"]],
                        "score": round(cw["score"], 4), "centerDistPx": dc,
                        "edgeDevPx": [round(abs(a - b), 2) for a, b in zip(cw["bbox"], truth)]})
            # 只有「整只手的真值框都落在该窗口内」时，两条路径才在比同一块内容，偏差才有解释力
            contains = (truth[0] >= x0 and truth[2] <= x1 and truth[1] >= y0 and truth[3] <= y1)
            row["windowContainsTruth"] = bool(contains)
            if cf and contains:
                row["vsFullEdgeDevPx"] = [round(abs(a - b), 2) for a, b in
                                          zip(cf["bbox"], cw["bbox"])]
                row["vsFullMaxPx"] = max(row["vsFullEdgeDevPx"])
                out["pairs"].append({"window": name, "maxDevPx": row["vsFullMaxPx"],
                                     "edgeDevPx": row["vsFullEdgeDevPx"],
                                     "scoreFull": round(cf["score"], 4),
                                     "scoreWin": round(cw["score"], 4)})
        out["windows"].append(row)
    if out["pairs"]:
        out["maxDevPx"] = max(p["maxDevPx"] for p in out["pairs"])
    return out


def kps_compare(det, pose, img, tag, thr, geom):
    """D：同一只手（整帧最高分候选且未被画面裁切）分别在整帧 crop 与窗口 crop 上 pose，比 21 点。"""
    h, w = img.shape[:2]
    full, _ = det.detect(img, "full")
    pick = None
    for c in full:
        b = c["bbox"]
        if c["score"] < 0.10:
            continue
        inside = b[0] > 2 and b[2] < w - 2 and b[1] > 2 and b[3] < h - 2
        win = None
        if inside:
            for name, x0, y0, x1, y1 in hd2.windows_of(img):
                if name != "full" and b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1:
                    win = (name, x0, y0, x1, y1)
                    break
        if win:
            pick = (c, win)
            break
    if not pick:
        return {"image": tag, "skipped": "整帧候选里没有「完整落在某个窗口内」的手"}
    c, (name, x0, y0, x1, y1) = pick
    r_full = hd2.hand_record(pose, img, {"bbox": c["bbox"], "score": c["score"],
                                         "window": "full", "clipped": []}, thr, geom)
    local, _ = det.detect(img[y0:y1, x0:x1], name)
    cand_w, best = None, 0.0
    for lc in local:
        b = [lc["bbox"][0] + x0, lc["bbox"][1] + y0, lc["bbox"][2] + x0, lc["bbox"][3] + y0]
        if not (b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1):
            continue
        # 必须是同一只手：窗口里取与整帧框 IoU 最大的那个候选，而不是分数最高的（分数最高的常是伪框）
        v = _iou(b, c["bbox"])
        if v > best:
            cand_w, best = {"bbox": b, "score": lc["score"], "window": name, "clipped": []}, v
    if cand_w is None or best < 0.3:
        return {"image": tag, "skipped": "窗口里没有与整帧框同一只手(IoU≥0.3)的候选",
                "bestIou": round(best, 3)}
    r_win = hd2.hand_record(pose, img, cand_w, thr, geom)
    dev = [round(float(np.hypot(a[0] - b[0], a[1] - b[1])), 2)
           for a, b in zip(r_full["kps21"], r_win["kps21"])]
    return {"image": tag, "window": name,
            "bboxFull": [round(v, 2) for v in c["bbox"]],
            "bboxWin": [round(v, 2) for v in cand_w["bbox"]],
            "bboxIou": round(best, 3),
            "bboxMaxDevPx": round(max(abs(a - b) for a, b in zip(c["bbox"], cand_w["bbox"])), 2),
            "scoreFull": round(c["score"], 4), "scoreWin": round(cand_w["score"], 4),
            "kpsMeanFull": r_full["kpsScoreMean"], "kpsMeanWin": r_win["kpsScoreMean"],
            "acceptedFull": r_full["accepted"], "acceptedWin": r_win["accepted"],
            "kpsDevMedianPx": round(statistics.median(dev), 2), "kpsDevMaxPx": max(dev)}


def left_mid_right_plan(img):
    """对照：本轮回退掉的 left/mid/right 三分窗（宽 = 画面高）+ full 兜底。"""
    h, w = img.shape[:2]
    if w <= h:
        return [("full", 0, 0, w, h)]
    win = h
    plan = [(n, x, 0, x + win, h) for n, x in
            zip(("left", "mid", "right"), (0, (w - win) // 2, w - win))]
    plan.append(("full", 0, 0, w, h))
    return plan


def main():
    trt_register_dll()
    det = hd2.Detector()
    pose = hd2.Pose()
    thr, geom = di.gate_thresholds(), di.gate_config()
    res = {"ok": False, "detector": det.backend,
           "thresholds": {"gate_detect_min": thr[0], "gate_kps_min": thr[1],
                          "gate_kps_mean_min": hd2.GATE_KPS_MEAN, "geom": geom},
           "unmap": [], "truthCases": [], "realFrame": None, "errors": []}
    w0, h0 = 1280, 720
    blank = np.zeros((h0, w0, 3), dtype=np.uint8)
    res["unmap"] = (unmap_roundtrip(det, w0, h0, hd2.windows_of(blank))
                    + unmap_roundtrip(det, w0, h0, left_mid_right_plan(blank)))
    res["unmapMaxDevPx"] = max(r["maxDevPx"] for r in res["unmap"])
    truths = []
    if os.path.isfile(EDGE):
        eimg = hd2.load(EDGE)
        etruth = None
        rp = os.path.join(ROOT, ".dev", "hand_detect_two_report.json")
        if os.path.isfile(rp):
            with open(rp, encoding="utf-8") as fh:
                etruth = ((json.load(fh).get("edge") or {}).get("truthBbox"))
        truths.append(("hand_edge_right_1280x720", eimg, etruth))
    if os.path.isfile(TWO_EDGES):
        timg = hd2.load(TWO_EDGES)
        with open(os.path.join(ROOT, ".dev", "hand_two_edges_truth.json"), encoding="utf-8") as fh:
            ttruth = json.load(fh)
        for item in ttruth.get("truths", []):
            truths.append(("hand_two_edges_1280x720#" + item["side"], timg, item["bbox"]))
    for tag, img, truth in truths:
        if truth is None:
            continue
        res["truthCases"].append(truth_compare(det, img, truth, tag))
    if os.path.isfile(REAL):
        rimg = hd2.load(REAL)
        res["realFrame"] = {"kps": kps_compare(det, pose, rimg, "_shots/two_hand_camera.png",
                                               thr, geom)}
        res["realFrame"]["cases"] = []
        for name, x0, y0, x1, y1 in hd2.windows_of(rimg):
            local, meta = det.detect(rimg[y0:y1, x0:x1], name)
            cands = [dict(c, bbox=[c["bbox"][0] + x0, c["bbox"][1] + y0,
                                   c["bbox"][2] + x0, c["bbox"][3] + y0], rank=i)
                     for i, c in enumerate(local)]
            rows = []
            for cand in cands[:6]:
                rec = hd2.hand_record(pose, rimg, cand, thr, geom)
                rows.append({"rank": cand["rank"], "score": round(cand["score"], 4),
                             "bbox": [round(v, 1) for v in cand["bbox"]],
                             "kpsMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
                             "chainOverPalm": rec["chainOverPalm"],
                             "tipSpreadOverPalm": rec["tipSpreadOverPalm"],
                             "areaOverFrame": rec["areaOverFrame"],
                             "accepted": rec["accepted"], "gate": (rec["gate"] or [])[:2],
                             "weak": rec["weak"], "hard": (rec["hard"] or [])[:2]})
            res["realFrame"]["cases"].append({"window": name, "rect": [x0, y0, x1, y1],
                                              "nCandAboveThr": sum(1 for c in cands
                                                                   if c["aboveThr"]),
                                              "poses": rows})
    total = [r for r in res["unmap"]]
    res["ok"] = bool(total) and res["unmapMaxDevPx"] <= 0.01
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    out = {"ok": res["ok"], "detector": det.backend, "unmapMaxDevPx": res["unmapMaxDevPx"],
           "unmap": [[r["window"], r["rect"], r["scale"], r["pad"], r["aspectRelErr"],
                      r["centerPadErrPx"], r["maxDevPx"]] for r in res["unmap"]],
           "truth": [{"image": c["image"], "truth": c["truth"],
                      "full": c["full"] and [c["full"]["bbox"], c["full"]["score"],
                                             c["full"]["edgeDevPx"]],
                      "pairs": [[p["window"], p["maxDevPx"], p["edgeDevPx"]] for p in c["pairs"]],
                      "maxDevPx": c.get("maxDevPx")} for c in res["truthCases"]],
           "realFrameKps": {k: (res.get("realFrame") or {}).get("kps", {}).get(k) for k in
                            ("window", "bboxFull", "bboxWin", "bboxMaxDevPx", "scoreFull",
                             "scoreWin", "kpsMeanFull", "kpsMeanWin", "acceptedFull",
                             "acceptedWin", "kpsDevMedianPx", "kpsDevMaxPx", "skipped")},
           "realFrameWindows": [
               [c["window"], c["nCandAboveThr"],
                [[p["rank"], p["score"], p["kpsMean"], p["accepted"]] for p in c["poses"]]]
               for c in ((res.get("realFrame") or {}).get("cases") or [])],
           "errors": res["errors"], "report": hd2._rel(OUT)}
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
