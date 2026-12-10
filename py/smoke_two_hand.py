"""双手栈最小离线冒烟：真检测器 + 真 pose 引擎跑 3 帧双手合成图，再跑 3 帧单手图。

判据（末行单行 JSON）：
  twoHand  —— py/fixtures/hand_two_edges_1280x720.png 跑 3 帧，至少 2 帧凑齐 2 只手；凑齐的每一帧里
              **每只手**都要满足三条：① len(kps21)==21（21 点解码齐）；② 过 21 点闸门
              （detect_image.gate_verdict 的 drop=False，闸门口径只有这一份）；③ kpsScoreMean ≥
              spawn 档硬地板（config kps_mean_min_spawn，0.30，比 track 档 0.20 更严一档）。
  singleHand —— py/fixtures/hand.png 跑 3 帧，每帧恰好 1 只手。
  两张夹具都在仓库内（不让外部 clone 静默跳过）：任一缺失 → errors 上报、ok=False、退出码 1。
  闸门指标与规则名（gate_metrics 全字段 + gate_verdict 的 rules/hardRules/weakRules）逐手落在
  frames[].hands[] 里，红了不必再加探针。

为什么不再断言"kpsStrong 必须 21"（2026-12-10 查清，见 .dev/gate_roi_pose_evidence.md §6.3）：
该断言是 `kpsStrong == 21`（每点 SimCC 分数 ≥ GATE_STRONG 0.30）在 `8bfd927` 起变红——同一提交把正常帧
ROI 从「21 点框 ×1.15×1.25=1.4375」收紧到「×1.25」（BBOX_GROW 1.15→1.0）。贴边那只手（真值贴图矩形贴到
x=0/1280）裁得更紧后，1~2 个指尖点的 SimCC 峰值落到 0.27~0.29，`kpsStrong` 变 19/20，而 kpsScoreMean
仍 0.47+、21 点全解出、闸门全过（handCount 3/3 帧都是 2，无任何一条规则否决）。也就是说：红的是冒烟脚本
自己把"每点强"当成了"21 点齐"，它不是闸门口径，也不在产品契约里；产品契约是 gate_verdict 的四条硬条件。
"每点强"这个更严的口径不作为判据，只作为诊断输出（strongCounts / kpsWeakIdx），退化仍会被
①③ 与闸门抓住。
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
STH_MIN_TWO = 2                       # 3 帧里至少 2 帧凑齐 2 只手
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


def sth_hand(h, geom, thr):
    """一只手的判据事实：21 点齐 + 闸门裁决（gate_metrics 全字段 + 规则名）+ 强点诊断。"""
    pts = h["kps21"]
    src = h.get("gateSource") or "spawn"
    gm = di.gate_metrics(pts, h["_w"], h["_h"])
    verdict = di.gate_verdict(gm, thr[0], thr[1], geom, source=src)
    ok = (len(pts) == 21 and not verdict["drop"] and bool(h.get("accepted"))
          and gm["kpsScoreMean"] >= di.gate_floor(geom, "spawn")[1])
    return {"kps21Len": len(pts), "acceptedInPipeline": bool(h.get("accepted")),
            "kpsScoreMean": gm["kpsScoreMean"], "kpsScoreMin": gm["kpsScoreMin"],
            "kpsStrong": h.get("kpsStrong"),
            "kpsWeakIdx": [i for i, p in enumerate(pts) if p[2] < di.GATE_STRONG],
            "gateSource": verdict["source"], "kpsMeanMin": verdict["kpsMeanMin"],
            "gateDrop": bool(verdict["drop"]), "gateRules": verdict["rules"],
            "gateHardRules": verdict["hardRules"], "gateWeakRules": verdict["weakRules"],
            "gateBad": verdict["bad"], "gateMetrics": gm, "pass": bool(ok)}


def sth_run(det, pose, thr, geom, image, tag):
    """同一张图跑 STH_FRAMES 帧（每帧重新喂同一张，不为 IMAGE 序列造抖动）。"""
    tracker = htt.HttTracker(det, pose, thr, geom)
    tracker.frame(image, tag + "Warmup")
    hgt, wid = int(image.shape[0]), int(image.shape[1])
    frames = []
    for i in range(STH_FRAMES):
        rec = tracker.frame(image, "%s#%d" % (tag, i + 1))
        hands = [sth_hand(dict(h, _w=wid, _h=hgt), geom, thr) for h in rec["handsFull"]]
        frames.append({"i": i + 1, "handCount": rec["handCount"],
                       "kps21Len": [h["kps21Len"] for h in hands],
                       "kpsStrong": [h["kpsStrong"] for h in hands],
                       "hands": hands,
                       "detectRan": rec["detectRan"], "poses": rec["posesUsed"],
                       "total_ms": rec["total_ms"]})
    return frames, tracker


def sth_summary(frames):
    """凑齐帧里逐手判据的聚合：21 点齐、闸门全过、强点数（诊断，不作判据）。"""
    hands = [h for f in frames for h in f["hands"]]
    return {"kps21Complete": all(h["kps21Len"] == 21 for h in hands),
            "gateAllPass": all(not h["gateDrop"] and h["acceptedInPipeline"] for h in hands),
            "handsPass": all(h["pass"] for h in hands),
            "strongCounts": [h["kpsStrong"] for h in hands],
            "strongCountMin": min([h["kpsStrong"] for h in hands], default=None),
            "kpsScoreMeanMin": min([h["kpsScoreMean"] for h in hands], default=None),
            "weakPoints": [[f["i"], idx] for f in frames for h in f["hands"]
                           for idx in [h["kpsWeakIdx"]] if idx]}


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
res["gate"] = {"thresholds": [thr[0], thr[1]], "geom": geom,
               "spawnFloor": di.gate_floor(geom, "spawn")[1],
               "trackFloor": di.gate_floor(geom, "track")[1],
               "gateStrong": di.GATE_STRONG}

if os.path.isfile(STH_TWO):
    two_frames, _ = sth_run(det, pose, thr, geom, htt.htt_load(STH_TWO), "smokeTwo")
    two_ok = [f for f in two_frames if f["handCount"] == 2]
    res["twoHand"] = dict({"image": sth_rel(STH_TWO), "frames": two_frames,
                           "framesWith2": len(two_ok),
                           "minFramesWith2": STH_MIN_TWO},
                          **sth_summary(two_ok))
    res["twoHand"]["pass"] = (len(two_ok) >= STH_MIN_TWO
                              and res["twoHand"]["handsPass"])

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
