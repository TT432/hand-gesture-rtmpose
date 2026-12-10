"""离线回归（不开摄像头）：4 个必过用例 + 1 个真机帧对照，逐帧打印「实际跑了几个窗口 / 每窗口几次 pose」。

必过用例：①单手 fixture 必须 1 只且无假框 ②双手合成图必须 2 只 ③贴右边界必须 1 只且 bbox 右缘正确
④两手分居左右且都贴近边缘（本脚本生成，真值落 .dev/hand_two_edges_truth.json）必须 2 只。
对照方案：shipped = 整帧 + 左右半幅兜底（= 上一版逻辑，本轮启用）；leftMidRight = 三分窗（本轮回退掉的
方案，留作对照）；fullOnly = 只跑整帧。三套只换窗口表，检测器/pose/闸门/按需 pose 策略完全一致。
pose 次数上界扫 tries=2（默认）与 3，报同一批用例的差异。
末行单行 JSON；明细写 .dev/hand_two_offline_regress.json。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                      # noqa: E402
from PIL import Image                                   # noqa: E402

import detect_image as di                               # noqa: E402
import hand_detect_two as hd2                           # noqa: E402
from trt_backend import trt_register_dll                # noqa: E402

SYNTH = os.path.join(ROOT, ".dev", "fixtures", "J_blur_880x660_s85_120_rot.png")
EDGE = os.path.join(ROOT, ".dev", "fixtures", "hand_edge_right_1280x720.png")
TWO_EDGES = os.path.join(ROOT, ".dev", "fixtures", "hand_two_edges_1280x720.png")
TWO_EDGES_TRUTH = os.path.join(ROOT, ".dev", "hand_two_edges_truth.json")
REAL = os.path.join(ROOT, "_shots", "two_hand_camera.png")
EDGE_REG_REPORT = os.path.join(ROOT, ".dev", "hand_detect_two_report.json")
OUT = os.path.join(ROOT, ".dev", "hand_two_offline_regress.json")
EDGE_TOL_PX = 40.0          # 贴边用例：bbox 右缘与真值右缘的最大允许偏差
TRIES_SWEEP = (2, 3)
SYNTH_TRUTH = hd2.SYNTH_TRUTH


def left_mid_right_plan(img):
    """对照方案：left/mid/right 三个正方形窗口（宽 = 画面高）+ full 兜底（本轮回退掉的方案）。"""
    h, w = img.shape[:2]
    if w <= h:
        return [("full", 0, 0, w, h)]
    win = h
    plan = [(n, x, 0, x + win, h) for n, x in
            zip(("left", "mid", "right"), (0, (w - win) // 2, w - win))]
    plan.append(("full", 0, 0, w, h))
    return plan


def full_plan(img):
    h, w = img.shape[:2]
    return [("full", 0, 0, w, h)]


def build_two_edges(base, ref_box, path=TWO_EDGES, size=(1280, 720), margin=6,
                    hand_height_frac=0.75):
    """左右两只手都贴画面边缘（各留 margin px）：同一张手裁片贴两次，真值由落位反算。"""
    crop, local = hd2._crop_tile(base, ref_box, 0.06)
    cw, chh = size
    s = (float(chh) * hand_height_frac) / max(1.0, float(ref_box[3] - ref_box[1]))
    tw, th = max(1, int(round(crop.shape[1] * s))), max(1, int(round(crop.shape[0] * s)))
    tile = np.asarray(Image.fromarray(crop).resize((tw, th), Image.Resampling.BILINEAR))
    ls = [v * s for v in local]
    canvas = hd2._neutral_bg((cw, chh))
    py = max(0, int((chh - th) // 2))
    truths = []
    for side, px in (("left", max(0, int(round(margin - ls[0])))),
                     ("right", min(cw - tw, int(round(cw - margin - ls[2]))))):
        rect = hd2.paste(canvas, tile, px, py)
        box = [rect[0] + ls[0], rect[1] + ls[1], rect[2] - (tw - ls[2]), rect[3] - (th - ls[3])]
        truths.append({"side": side, "bbox": [round(float(v), 2) for v in box],
                       "pasteRect": [int(v) for v in rect],
                       "edgeGapPx": round(float(box[0]) if side == "left" else cw - float(box[2]), 2)})
    Image.fromarray(canvas).save(path)
    with open(TWO_EDGES_TRUTH, "w", encoding="utf-8") as fh:
        json.dump({"fixture": hd2._rel(path), "size": [cw, chh], "marginPx": margin,
                   "truths": truths}, fh, ensure_ascii=False, indent=1)
    return canvas, truths


def frame_view(rec):
    """一帧的窗口/pose 事实：跑了哪些窗口、每个窗口几次 pose、停在哪。"""
    return {"windows_run": rec["windowsPasses"],
            "posesPerWindow": {d["window"]: d["poses"] for d in rec["diagnostics"]["windows"]},
            "posesTotal": sum(d["poses"] for d in rec["diagnostics"]["windows"]),
            "stopReason": rec["stopReason"], "windowsUsed": rec["windows_used"],
            "hands": [{"bbox": h["bbox"], "score": h["det_score"], "win": h["window"],
                       "kpsMean": h["kpsScoreMean"], "clipped": h["clipped"],
                       "handedness": h["handedness"]["label"] if h.get("handedness") else None}
                      for h in rec["hands"]],
            "handCount": rec["handCount"],
            "det_ms": rec["det_ms"], "pose_ms": rec["pose_ms"], "total_ms": rec["total_ms"]}


def drift_to_truth(hands, truths):
    """每只手到最近真值框的四边偏差（按中心距配对，唯一配对）。"""
    pairs, used = [], set()
    for h in hands:
        cands = [(k, abs((h["bbox"][0] + h["bbox"][2]) / 2 - (t["bbox"][0] + t["bbox"][2]) / 2)
                  + abs((h["bbox"][1] + h["bbox"][3]) / 2 - (t["bbox"][1] + t["bbox"][3]) / 2))
                 for k, t in enumerate(truths) if k not in used]
        if not cands:
            continue
        k, d = min(cands, key=lambda x: x[1])
        used.add(k)
        t = truths[k]
        pairs.append({"side": t["side"], "centerDistPx": round(d, 2),
                      "edgePx": [round(abs(a - b), 2) for a, b in zip(h["bbox"], t["bbox"])],
                      "bbox": h["bbox"], "truth": t["bbox"]})
    return pairs


def run_case(det, pose, thr, geom, name, img, truths, expect, plans):
    out = {"case": name, "size": [int(img.shape[1]), int(img.shape[0])], "expect": expect,
           "truths": truths or None, "plans": {}}
    for pname, plan in plans.items():
        rec = hd2.run(det, pose, img, "%s/%s" % (name, pname), thr, geom, plan=plan)
        fv = frame_view(rec)
        if truths:
            fv["drift"] = drift_to_truth(rec["hands"], truths)
        out["plans"][pname] = fv
    return out


def main():
    trt_register_dll()
    det, pose = hd2.Detector(), hd2.Pose()
    thr, geom = di.gate_thresholds(), di.gate_config()
    res = {"ok": False, "detector": det.backend, "defaultTries": hd2.POSE_TRIES_PER_WINDOW,
           "maxHands": hd2.MAX_HANDS, "sweeps": {}, "checks": {}, "errors": []}
    base = hd2.load(hd2.IMG)
    canvas = hd2.load(SYNTH)
    variant_path = hd2.VARIANT
    vimg = hd2.load(variant_path) if os.path.isfile(variant_path) else None
    ref = hd2._kps_bbox(hd2.run(det, pose, base, "ref", thr, geom, windows=False))
    if os.path.isfile(EDGE):
        eimg = hd2.load(EDGE)
        etruth = None
        if os.path.isfile(EDGE_REG_REPORT):
            with open(EDGE_REG_REPORT, encoding="utf-8") as fh:
                etruth = ((json.load(fh).get("edge") or {}).get("truthBbox"))
        if etruth is None:
            eimg, etruth, _ = hd2.build_edge_fixture(base, ref)
    else:
        eimg, etruth, _ = hd2.build_edge_fixture(base, ref)
    timg, ttruth = build_two_edges(base, ref)
    rimg = hd2.load(REAL) if os.path.isfile(REAL) else None
    res["fixtures"] = {"edgeTruth": etruth, "edgeSize": list(eimg.shape[1::-1]),
                       "twoEdgesTruth": ttruth, "twoEdgesSize": list(timg.shape[1::-1]),
                       "realFrame": hd2._rel(REAL) if rimg is not None else None}

    for tries in TRIES_SWEEP:
        hd2.POSE_TRIES_PER_WINDOW = tries
        plans_of = lambda im: {"shipped": hd2.windows_of(im),                # noqa: E731
                               "leftMidRight": left_mid_right_plan(im),
                               "fullOnly": full_plan(im)}
        hd2.run(det, pose, base, "warmup%d" % tries, thr, geom, plan=full_plan(base))
        cases = []
        cases.append(run_case(det, pose, thr, geom, "single_hand_fixture", base, None, 1,
                              plans_of(base)))
        cases.append(run_case(det, pose, thr, geom, "two_hands_synth", canvas, SYNTH_TRUTH, 2,
                              plans_of(canvas)))
        if vimg is not None:
            cases.append(run_case(det, pose, thr, geom, "two_hands_variant", vimg, None, 2,
                                  plans_of(vimg)))
        cases.append(run_case(det, pose, thr, geom, "edge_right", eimg,
                              [{"side": "right", "bbox": etruth}], 1, plans_of(eimg)))
        cases.append(run_case(det, pose, thr, geom, "two_edges_left_right", timg, ttruth, 2,
                              plans_of(timg)))
        if rimg is not None:
            cases.append(run_case(det, pose, thr, geom, "real_frame_annotated", rimg, None, None,
                                  plans_of(rimg)))
        res["sweeps"][str(tries)] = cases

    hd2.POSE_TRIES_PER_WINDOW = res["defaultTries"]
    cur = res["sweeps"][str(res["defaultTries"])]
    by = {c["case"]: c for c in cur}

    def nw(case, plan="shipped"):
        return case["plans"][plan]["handCount"]

    edge_pairs = by["edge_right"]["plans"]["shipped"].get("drift") or []
    edge_ok = (nw(by["edge_right"]) == 1 and bool(edge_pairs)
               and max(edge_pairs[0]["edgePx"]) <= EDGE_TOL_PX
               and edge_pairs[0]["bbox"][2] >= eimg.shape[1] - EDGE_TOL_PX)
    res["checks"] = {
        "single_1hand": nw(by["single_hand_fixture"]) == 1,
        "twoHands_two": nw(by["two_hands_synth"]) == 2,
        "edgeRight_1hand": nw(by["edge_right"]) == 1,
        "edgeRight_bboxRightEdgeOk": bool(edge_ok),
        "edgeRight_bboxRight": edge_pairs[0]["bbox"][2] if edge_pairs else None,
        "edgeRight_truthRight": etruth[2] if etruth else None,
        "twoEdges_two": nw(by["two_edges_left_right"]) == 2,
        "stopEarly_on2Hands": all(c["plans"]["shipped"]["stopReason"].startswith("hands2")
                                  for c in cur
                                  if c["case"] != "single_hand_fixture" and nw(c) == 2),
        "recallShipped": {c["case"]: nw(c) for c in cur},
        "recallLeftMidRight": {c["case"]: nw(c, "leftMidRight") for c in cur},
        "recallFullOnly": {c["case"]: nw(c, "fullOnly") for c in cur},
        "shippedAtLeastLeftMidRight": all(nw(c) >= nw(c, "leftMidRight") for c in cur),
        "shippedTotalMs": {c["case"]: c["plans"]["shipped"]["total_ms"] for c in cur},
        "leftMidRightTotalMs": {c["case"]: c["plans"]["leftMidRight"]["total_ms"] for c in cur},
        "realFrameShipped": (nw(by["real_frame_annotated"])
                             if "real_frame_annotated" in by else None),
        "realFrameLeftMidRight": (nw(by["real_frame_annotated"], "leftMidRight")
                                  if "real_frame_annotated" in by else None),
    }
    res["ok"] = bool(res["checks"]["single_1hand"] and res["checks"]["twoHands_two"]
                     and res["checks"]["edgeRight_1hand"]
                     and res["checks"]["edgeRight_bboxRightEdgeOk"]
                     and res["checks"]["twoEdges_two"] and res["checks"]["stopEarly_on2Hands"])
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    out = {"ok": res["ok"], "detector": det.backend, "defaultTries": res["defaultTries"],
           "sweep": list(TRIES_SWEEP), "fixtures": res["fixtures"], "checks": res["checks"],
           "errors": res["errors"],
           "cases": {str(t): [{"case": c["case"], "size": c["size"],
                               "shipped": {k: c["plans"]["shipped"][k] for k in
                                           ("handCount", "windows_run", "posesPerWindow",
                                            "posesTotal", "stopReason", "det_ms", "pose_ms",
                                            "total_ms")},
                               "shippedHands": [[h["win"], h["score"], h["kpsMean"], h["clipped"]]
                                                for h in c["plans"]["shipped"]["hands"]],
                               "shippedDriftMaxPx": (max(max(d["edgePx"]) for d in
                                                         c["plans"]["shipped"]["drift"])
                                                     if c["plans"]["shipped"].get("drift") else None),
                               "leftMidRight": [c["plans"]["leftMidRight"]["handCount"],
                                                c["plans"]["leftMidRight"]["windows_run"],
                                                c["plans"]["leftMidRight"]["posesTotal"],
                                                c["plans"]["leftMidRight"]["total_ms"]],
                               "fullOnly": [c["plans"]["fullOnly"]["handCount"],
                                            c["plans"]["fullOnly"]["posesTotal"],
                                            c["plans"]["fullOnly"]["total_ms"]]}
                              for c in groups] for t, groups in res["sweeps"].items()},
           "report": hd2._rel(OUT)}
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
