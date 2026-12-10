"""双手栈最小离线冒烟：真检测器 + 真 pose 引擎跑 3 帧双手合成图，再跑 3 帧单手图。

判据（末行单行 JSON）：
  twoHand  —— py/fixtures/hand_two_edges_1280x720.png 跑 3 帧，至少 2 帧凑齐 2 只手，
              且两只手 len(kps21)==21、kpsStrong==21（21 点齐）。
  singleHand —— py/fixtures/hand.png 跑 3 帧，每帧恰好 1 只手。
  两张夹具都在仓库内（不让外部 clone 静默跳过）：任一缺失 → errors 上报、ok=False、退出码 1。
本脚本不打开摄像头、不建窗口；会话首次前向单独 warmup，不计入用例。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
from trt_backend import trt_register_dll                 # noqa: E402

STH_FRAMES = 3
STH_FIXTURES = os.path.join(HERE, "fixtures")
STH_TWO = os.path.join(STH_FIXTURES, "hand_two_edges_1280x720.png")
STH_SINGLE = os.path.join(STH_FIXTURES, "hand.png")


def sth_rel(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def sth_missing():
    """夹具缺失清单：夹具是仓库资产，缺一个就算失败，不许跳过。"""
    out = []
    for path, label in ((STH_TWO, "双手合成图"), (STH_SINGLE, "单手图")):
        if not os.path.isfile(path):
            out.append("夹具缺失：%s（%s）——请从仓库取出 py/fixtures/ 下该文件，"
                       "本脚本不接受缺失后跳过" % (label, sth_rel(path)))
    return out


def sth_run(det, pose, thr, geom, image, tag):
    """同一张图跑 STH_FRAMES 帧（每帧重新喂同一张，不为 IMAGE 序列造抖动）。"""
    tracker = htt.HttTracker(det, pose, thr, geom)
    tracker.frame(image, tag + "Warmup")
    frames = []
    for i in range(STH_FRAMES):
        rec = tracker.frame(image, "%s#%d" % (tag, i + 1))
        frames.append({"i": i + 1, "handCount": rec["handCount"],
                       "kps21Len": [len(h["kps21"]) for h in rec["handsFull"]],
                       "kpsStrong": [h["kpsStrong"] for h in rec["handsFull"]],
                       "detectRan": rec["detectRan"], "poses": rec["posesUsed"],
                       "total_ms": rec["total_ms"]})
    return frames, tracker


def sth_import_check():
    """在 VideoCapture / imshow 被打成抛异常的前提下 import camera_two_hand_check：
    导入期真去开摄像头或建窗口就会炸，从而证伪「import 无副作用」。"""
    import cv2

    def _boom(*_a, **_k):
        raise RuntimeError("import 期尝试开摄像头/建窗口")

    saved = {name: getattr(cv2, name) for name in ("VideoCapture", "imshow", "namedWindow")}
    for name in saved:
        setattr(cv2, name, _boom)
    try:
        import camera_two_hand_check as cthc
    finally:
        for name, fn in saved.items():
            setattr(cv2, name, fn)
    return {"ok": True, "mode": cthc.cthc_mode(), "window": cthc.CTHC_WINDOW,
            "notesLines": len(cthc.cthc_notes("track", "trt")),
            "guard": "import 期间 VideoCapture/imshow/namedWindow 均被替换为抛异常实现"}


res = {"ok": False, "twoHand": None, "singleHand": None, "cthcImport": None, "errors": [],
       "fixtures": {"twoHand": sth_rel(STH_TWO), "singleHand": sth_rel(STH_SINGLE),
                    "dir": sth_rel(STH_FIXTURES)},
       "notes": []}
missing = sth_missing()
res["errors"].extend(missing)

trt_register_dll()
det, pose = hd2.Detector(), hd2.Pose()
thr, geom = di.gate_thresholds(), di.gate_config()
res["detector"] = {"backend": det.backend, "ortFallbackError": det.error}

if os.path.isfile(STH_TWO):
    two_frames, _ = sth_run(det, pose, thr, geom, htt.htt_load(STH_TWO), "smokeTwo")
    two_ok = [f for f in two_frames if f["handCount"] == 2]
    res["twoHand"] = {"image": sth_rel(STH_TWO), "frames": two_frames,
                      "framesWith2": len(two_ok),
                      "kps21Complete": all(all(n == 21 for n in f["kps21Len"]) and
                                           all(n == 21 for n in f["kpsStrong"]) for f in two_ok),
                      "pass": len(two_ok) >= 2 and all(
                          all(n == 21 for n in f["kps21Len"]) and
                          all(n == 21 for n in f["kpsStrong"]) for f in two_ok)}

if os.path.isfile(STH_SINGLE):
    one_frames, _ = sth_run(det, pose, thr, geom, htt.htt_load(STH_SINGLE), "smokeSingle")
    res["singleHand"] = {"image": sth_rel(STH_SINGLE), "frames": one_frames,
                         "handCounts": [f["handCount"] for f in one_frames],
                         "pass": all(f["handCount"] == 1 for f in one_frames)}

res["ok"] = ((not missing)
             and bool((res["twoHand"] or {}).get("pass"))
             and bool((res["singleHand"] or {}).get("pass")))
try:
    res["cthcImport"] = sth_import_check()
except Exception as exc:                                 # noqa: BLE001 - 导入副作用必须原文上报
    res["cthcImport"] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
res["ok"] = res["ok"] and res["cthcImport"]["ok"]
print(json.dumps(res, ensure_ascii=True), flush=True)
sys.exit(0 if res["ok"] else 1)
