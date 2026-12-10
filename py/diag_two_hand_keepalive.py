"""诊断：单手序列里为什么出现第二只手（假手）——同一只手的两个框在 bbox / 21 点空间里的几何关系。

背景：检测触发改成多档+冷却后，单手 50 帧里检测器会跑 10 次（旧版 2 次）。改前 `.dev` 实测单手 30 帧里
有 2 帧 handCount=2，且假手只活 1 帧（下一帧才被 track 级去重摘掉）。改前那次抓到的证据（保留在
.dev/two_hand_keepalive_diag_prefix.json）：单手 fixture 第 10/20 帧两只「手」bbox IoU 0.297/0.291、
包含度 0.348~0.672（bbox 判据挡不住），但 21 点包围盒 IoU 0.910/0.924、小框被大框包含 1.000、同类关键
点平均距离 7.3~7.5 px（手长约 430 px）→ 同一只手。据此把「接受后同手去重」的判据扩到 21 点包围盒。
本脚本把这两只手/两帧的几何关系原样打出来，便于复现与回归；只读 fixture、只写 .dev，不开摄像头。

用法：py_run target=.venv-trt path=py/diag_two_hand_keepalive.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                          # noqa: E402

import detect_image as di                                   # noqa: E402
import hand_detect_two as hd2                               # noqa: E402
import hand_track_two as htt                                # noqa: E402
from trt_backend import trt_register_dll                    # noqa: E402

DIAG = os.path.join(ROOT, ".dev", "two_hand_keepalive_diag.json")
DIAG_PREFIX = os.path.join(ROOT, ".dev", "two_hand_keepalive_diag_prefix.json")
CASES = (("single30", htt.SINGLE, 30), ("two30", htt.TWO, 30))


def dngk_pair(a, b):
    """两手之间的几何关系：bbox 与 21 点包围盒的 IoU、双向包含度、同类关键点相对距离。"""
    w, h = 1, 1
    ka = np.asarray(a["kps21"], dtype="float64")[:, :2]
    kb = np.asarray(b["kps21"], dtype="float64")[:, :2]
    ba, bb = a["bbox"], b["bbox"]
    inter_aa = hd2.inter_area(ba, bb)
    iou_bb = inter_aa / max(1e-9, hd2.box_area(ba) + hd2.box_area(bb) - inter_aa)
    contain_ab = inter_aa / max(1e-9, hd2.box_area(ba))
    contain_ba = inter_aa / max(1e-9, hd2.box_area(bb))
    # 21 点包围盒（不夹边界，用原始关键点范围）
    def _kb(pts):
        return [float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max())]
    kba, kbb = _kb(ka), _kb(kb)
    inter_kk = hd2.inter_area(kba, kbb)
    iou_kk = inter_kk / max(1e-9, hd2.box_area(kba) + hd2.box_area(kbb) - inter_kk)
    dist = float(np.linalg.norm(ka - kb, axis=1).mean())
    scale = max(1.0, float(np.hypot(kba[2] - kba[0], kba[3] - kba[1])))
    return {"bboxIoU": round(iou_bb, 3), "bboxContainA": round(contain_ab, 3),
            "bboxContainB": round(contain_ba, 3),
            "kpsBbox": [round(v, 1) for v in kba], "kpsBboxOther": [round(v, 1) for v in kbb],
            "kpsIoU": round(iou_kk, 3),
            "kpsContainAO": round(inter_kk / max(1e-9, hd2.box_area(kba)), 3),
            "kpsContainBO": round(inter_kk / max(1e-9, hd2.box_area(kbb)), 3),
            "kpsMeanDist": round(dist, 2), "kpsMeanDistRelScale": round(dist / scale, 3),
            "kpsStrong": [a["kpsStrong"], b["kpsStrong"]],
            "conflictBbox": htt.htt_conflict(ba, bb) or htt.htt_conflict(bb, ba),
            "conflictKps": htt.htt_conflict(kba, kbb) or htt.htt_conflict(kbb, kba)}


def dngk_run(det, pose, thr, geom, name, path, frames):
    tracker = htt.HttTracker(det, pose, thr, geom)
    base = htt.htt_load(path)
    tracker.frame(base, name + "Warmup")
    out = []
    for i in range(frames):
        rec = tracker.frame(htt.htt_seq_frame(base, i), "%s#%d" % (name, i + 1))
        if rec["handCount"] < 2:
            continue
        hands = rec["handsFull"]
        out.append({"i": i + 1, "handCount": rec["handCount"],
                    "detectRan": rec["detectRan"], "detectWhy": rec["detectWhy"],
                    "trackCount": rec["trackCount"],
                    "ids": [h["trackId"] for h in hands],
                    "pair": dngk_pair(hands[0], hands[1]),
                    "cands": [[round(float(c["score"]), 4), c.get("stage"),
                               (c.get("dropReason") or "")[:60]]
                              for win in rec["diagnostics"]["windows"] for c in win["cands"]]})
    return {"frames": frames, "framesWith2hands": len(out), "detail": out}


def main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "cases": {}}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        res["runtime"] = {"detBackend": det.backend, "detError": det.error, "gate": list(thr),
                          "dedupe": {"iou": htt.IOU_DEDUPE, "contain": htt.CONTAIN_DEDUPE}}
        for name, path, frames in CASES:
            res["cases"][name] = dngk_run(det, pose, thr, geom, name, path, frames)
        res["ok"] = True
    except Exception as exc:                                # noqa: BLE001 - 原文上抛
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1200:]
    # 改前那份取证（假手真被放行的那一版）留档为 _prefix：重跑本脚本不会覆盖它
    if os.path.isfile(DIAG) and not os.path.isfile(DIAG_PREFIX):
        try:
            shutil.copyfile(DIAG, DIAG_PREFIX)
            res["prefixEvidence"] = os.path.relpath(DIAG_PREFIX, ROOT).replace("\\", "/")
        except OSError as exc:
            res["errors"].append("prefix copy: %s" % exc)
    with open(DIAG, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"ok": res["ok"], "errors": res["errors"],
                      "prefixEvidence": res.get("prefixEvidence"),
                      "cases": {k: {"frames": v["frames"], "framesWith2hands": v["framesWith2hands"],
                                    "detail": v["detail"]}
                                for k, v in res["cases"].items()},
                      "diag": os.path.relpath(DIAG, ROOT).replace("\\", "/")},
                     ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
