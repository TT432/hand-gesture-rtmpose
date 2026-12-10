"""5 条高危 Bug 的复现 + 修复自检（py_run target=.venv-trt path=py/smoke_bugfix.py，末行单行 JSON）。

不需要 GPU、不需要摄像头、不写 py/models 与 py/engines：只跑纯逻辑函数与伪 builder/config。

每条用例都同时跑两路，所以「修前/修后」在**同一份输出**里自带对照，不靠记忆里的数字：
  legacy = 修复前逻辑的**逐字复现**（旧公式/旧候选表/旧 reset 体，代码里原样引用并注明来源），
  live   = 仓库当前实现被真实调用（htt_kf_* / htt_conflict / cthc_engine / trt_build._flag_*）。
修前两路数字一致（都是坏的），修后 live 变好而 legacy 保持不变。

  bug1 KF 第 3 维：手框 100×200 → 200×400 连续 5 帧观测后 state[2] 该是宽高比（≈0.5）而非像素面积
       （≈8e4）。旧口径 state[2] 冻在 ~3e4、htt_kf_bbox 用 bw = a/h 反算 → 还原框被压成竖条。
  bug2 低置信冻结：60px/帧 高速 10 帧 → 急停握拳 10 帧。旧口径只跳过 observe、不回滚本帧外推 → ROI 按
       残余速度继续滑出（累计 9 步）。fix 口径 htt_kf_snapshot/restore 回滚 → 漂移 0。
  bug3 htt_conflict 双向包含：小紧手框 100×100 与「手+手臂」300×300 大框（IoU=0.111）必须判同手；
       旧口径只在「小 → 大」这一种参数顺序上命中，反向 None（frame()/dedupe_claims/taken_conflict 的
       bbox 一路就是只调一次的那个方向）。
  bug4 reset 复用热身会话：cthc_engine().reset() 不许重建 HttTracker（= 重新反序列化动态引擎 + 再分配
       一份显存），batch_pose 必须还是同一个对象，track 表与计数器仍要归零。
  bug5 trt_build 的 FP16 flag：候选表不许含 "FP32"；探测到的精度位必须 set_flag 到**真正建网用的
       config** 并 get_flag 读回校验；只有 FP32 的版本必须抛明晰错误。
"""
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                          # noqa: E402

import camera_two_hand_check as cthc                        # noqa: E402
import hand_detect_two as hd2                               # noqa: E402
import hand_track_two as htt                                # noqa: E402
import trt_build as tb                                      # noqa: E402

SBF_REPORT = os.path.join(ROOT, ".dev", "smoke_bugfix_report.json")
SBF_IMG_W, SBF_IMG_H = 1280, 720
SBF_B2_STEP, SBF_B2_MOVE, SBF_B2_FREEZE = 60.0, 10, 10
SBF_B2_DRIFT_MAX = 10.0          # 冻结期 ROI 累计漂移上限（px）
# 修复前 `_try_flag` 的候选表（含 "FP32"，即本轮 bug 5 的那一条）；仅用于对照复现
SBF_LEGACY_FLAGS = ("FP16", "HALF", "FP16_ALLOWED", "ALLOW_FP16", "PREFER_FP16", "FP16_FAST",
                    "ALLOW_PRECISION_REDUCTION", "FP32")


def sbf_center(bbox):
    return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)


def sbf_dist(a, b):
    return round(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5, 2)


def sbf_size(bbox):
    return [round(float(bbox[2]) - float(bbox[0]), 2), round(float(bbox[3]) - float(bbox[1]), 2)]


def sbf_src(fn):
    """函数源码（去掉注释行）：确认修复真的接进主路径，而不只是新加了一个没人调用的函数。"""
    try:
        lines = inspect.getsource(fn).splitlines()
    except (OSError, TypeError):
        return ""
    return "\n".join(ln for ln in lines if not ln.strip().startswith("#"))


def sbf_code(fn):
    """再剥掉 docstring：只按**真实代码行**做断言，避免文档里出现的字样让检查假通过。"""
    parts = sbf_src(fn).split('"""')
    return "".join(parts[0::2]) if len(parts) > 1 else parts[0]


# —— bug1：KF 第 3 维是宽高比还是像素面积 ——
def sbf_legacy_kf():
    """修复前 htt_kf_measure / htt_kf_bbox 的逐字复现（第 3 维存 bw*bh、还原用 bw = a / h）。"""

    def measure(bbox):
        bw = max(1e-3, float(bbox[2]) - float(bbox[0]))
        bh = max(1e-3, float(bbox[3]) - float(bbox[1]))
        return np.array([(float(bbox[0]) + float(bbox[2])) / 2.0,
                         (float(bbox[1]) + float(bbox[3])) / 2.0, bw * bh, bh], np.float64)

    def box(mean, img_w=None, img_h=None):
        bh = max(1e-3, float(mean[3]))
        bw = max(1e-3, float(mean[2]) / bh)
        cx, cy = float(mean[0]), float(mean[1])
        out = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
        if img_w is not None and img_h is not None:
            out = [min(max(0.0, out[0]), float(img_w - 1)), min(max(0.0, out[1]), float(img_h - 1)),
                   min(max(0.0, out[2]), float(img_w - 1)), min(max(0.0, out[3]), float(img_h - 1))]
        x0, y0 = min(out[0], out[2] - 1.0), min(out[1], out[3] - 1.0)
        return [round(max(0.0, x0), 2), round(max(0.0, y0), 2),
                round(max(out[2], x0 + 1.0), 2), round(max(out[3], y0 + 1.0), 2)]

    return measure, box


def sbf_bug1_kf_aspect(legacy=False):
    """5 帧观测 100×200 → 200×400（同中心线性长大）：看 state[2] 与 htt_kf_bbox 还原出的框。

    legacy=True 时只把 measure/bbox 两个公式换回修复前版本，initiate/advance/observe 走的仍是仓库里的
    真实 KF 主链（所以对比的是「状态定义」这一条，不是数学实现差异）。
    """
    sizes = [(100, 200), (125, 250), (150, 300), (175, 350), (200, 400)]
    cx, cy = SBF_IMG_W / 2.0, SBF_IMG_H / 2.0
    boxes = [[cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0] for w, h in sizes]
    orig = (htt.htt_kf_measure, htt.htt_kf_bbox)
    if legacy:
        htt.htt_kf_measure, htt.htt_kf_bbox = sbf_legacy_kf()
    try:
        tr = {"bbox": boxes[0]}
        tr["kfMean"], tr["kfCov"] = htt.htt_kf_initiate(htt.htt_kf_measure(boxes[0]))
        for box in boxes[1:]:
            htt.htt_kf_advance(tr, SBF_IMG_W, SBF_IMG_H)      # 每帧先外推
            htt.htt_kf_observe(tr, box)                       # 再按观测校正
            tr["bbox"] = box
        mean = tr["kfMean"]
        box_obs = htt.htt_kf_bbox(mean, SBF_IMG_W, SBF_IMG_H)  # 5 帧观测后的后验框
        box_prior = list(htt.htt_kf_advance(tr, SBF_IMG_W, SBF_IMG_H))   # 下一帧 crop 用的先验框
    finally:
        htt.htt_kf_measure, htt.htt_kf_bbox = orig
    state2 = float(mean[2])
    size_obs, size_prior = sbf_size(box_obs), sbf_size(box_prior)
    return {"mode": "legacy" if legacy else "live",
            "meanH": round(float(mean[3]), 2), "meanState2": round(state2, 4),
            "state2Kind": "aspect(w/h)" if abs(state2 - 0.5) < 0.2 else "像素面积(bw*bh)",
            "areaIfAspect": round(state2 * float(mean[3]) * float(mean[3]), 1),
            "boxAfterObs": size_obs, "boxPrior": size_prior,
            "aspectAfterObs": round(size_obs[0] / max(1e-6, size_obs[1]), 4),
            "measured": {"w": 200, "h": 400},
            "pass": (abs(state2 - 0.5) <= 0.05
                     and abs(size_obs[0] - 200.0) <= 8.0 and abs(size_obs[1] - 400.0) <= 20.0)}


def sbf_bug1():
    live = sbf_bug1_kf_aspect(False)
    return {"legacy": sbf_bug1_kf_aspect(True), "live": live,
            "measureIsAspect": "bw / bh" in sbf_code(htt.htt_kf_measure),
            "bboxIsAspect": "mean[2]) * bh" in sbf_code(htt.htt_kf_bbox),
            "pass": bool(live["pass"])}


# —— bug2：低置信冻结必须回滚本帧外推 ——
def sbf_bug2_freeze(rollback):
    """高速 SBF_B2_STEP px/帧 10 帧 → 急停握拳 SBF_B2_FREEZE 帧，逐帧记 ROI（kfPrior）中心。

    rollback=False 等价修复前的 frame()：先外推，冻结分支只不 observe、不回滚 → 残余速度继续推。
    rollback=True 走修复后的 htt_kf_snapshot/htt_kf_restore：外推前进快照，冻结分支回滚本帧外推。
    """
    tr = {"bbox": [100.0, 300.0, 200.0, 500.0], "misses": 0, "hits": 1}
    htt.htt_kf_ensure(tr)
    box = list(tr["bbox"])
    for _ in range(SBF_B2_MOVE):                              # 高速段：每帧右移 60px 并观测
        htt.htt_kf_advance(tr, SBF_IMG_W, SBF_IMG_H)
        box = [box[0] + SBF_B2_STEP, box[1], box[2] + SBF_B2_STEP, box[3]]
        htt.htt_kf_observe(tr, box)
        tr["bbox"] = box
    base = sbf_center(tr.get("kfPrior") or box)               # 急停时的真实位置（最后一次先验中心）
    rois, rolled = [], 0
    for _ in range(SBF_B2_FREEZE):
        snap = htt.htt_kf_snapshot(tr) if rollback else None
        htt.htt_kf_advance(tr, SBF_IMG_W, SBF_IMG_H)
        rois.append(sbf_center(tr["kfPrior"]))
        if rollback and htt.htt_kf_restore(tr, snap) is not None:
            rolled += 1
    first = rois[0]
    return {"mode": "rollback" if rollback else "legacy",
            "stepPx": SBF_B2_STEP, "moveFrames": SBF_B2_MOVE, "freezeFrames": SBF_B2_FREEZE,
            "roiFirst": [round(v, 1) for v in first],
            "roiLast": [round(v, 1) for v in rois[-1]],
            "selfMotionPx": max(sbf_dist(r, first) for r in rois),
            "endDriftPx": sbf_dist(rois[-1], first),
            "driftFromStopPx": max(sbf_dist(r, base) for r in rois),
            "rollbacks": rolled}


def sbf_bug2():
    """bug2 汇总：legacy（=修前）与 rollback（=修后）并排；再核对 frame() 主路径确实接上了回滚。"""
    legacy = sbf_bug2_freeze(False)
    fixed = sbf_bug2_freeze(True) if hasattr(htt, "htt_kf_restore") else None
    src = sbf_code(htt.HttTracker.frame)
    wired = "htt_kf_restore(" in src and "htt_kf_snapshot(" in src
    out = {"legacy": legacy, "fixed": fixed, "frameWired": bool(wired),
           "driftLimitPx": SBF_B2_DRIFT_MAX}
    out["pass"] = bool(wired and fixed is not None
                       and fixed["selfMotionPx"] <= SBF_B2_DRIFT_MAX
                       and legacy["selfMotionPx"] > SBF_B2_DRIFT_MAX)
    return out


# —— bug3：htt_conflict 必须双向包含 ——
def sbf_legacy_conflict(small, big):
    """修复前 htt_conflict 的逐字复现：包含判据分母固定为**第一个参数**的面积（只做单向包含）。"""
    inter = hd2.inter_area(small, big)
    sa, ba = hd2.box_area(small), hd2.box_area(big)
    iou = inter / max(1e-9, sa + ba - inter)
    if iou >= htt.IOU_DEDUPE:
        return "IoU %.3f ≥ %.2f" % (iou, htt.IOU_DEDUPE)
    cover = inter / max(1e-9, sa)
    if cover >= htt.CONTAIN_DEDUPE:
        return "小框被大框包含 %.3f ≥ %.2f" % (cover, htt.CONTAIN_DEDUPE)
    return None


def sbf_bug3_conflict():
    """小紧手框 100×100 完全落在 300×300 大框里（IoU=0.111）：两种参数顺序都要判同手。"""
    small = [100.0, 100.0, 200.0, 200.0]
    big = [0.0, 0.0, 300.0, 300.0]
    sa = (small[2] - small[0]) * (small[3] - small[1])
    sb = (big[2] - big[0]) * (big[3] - big[1])
    iou = round(sa / (sa + sb - sa), 4)
    fwd, rev = htt.htt_conflict(small, big), htt.htt_conflict(big, small)
    lfwd, lrev = sbf_legacy_conflict(small, big), sbf_legacy_conflict(big, small)
    taken_fwd, _, _ = htt.htt_taken_conflict(small, small, [(big, big)])
    taken_rev, _, _ = htt.htt_taken_conflict(big, big, [(small, small)])
    l_taken_rev = None
    for b, kb in ((small, small),):
        l_taken_rev = (sbf_legacy_conflict(big, b) or sbf_legacy_conflict(big, kb)
                       or sbf_legacy_conflict(kb, big))
    out = {"iou": iou,
           "smallVsBig": fwd, "bigVsSmall": rev,
           "legacySmallVsBig": lfwd, "legacyBigVsSmall": lrev,
           "takenSmallOrder": taken_fwd, "takenBigOrder": taken_rev,
           "legacyTakenBigOrder": l_taken_rev,
           "containDedupe": htt.CONTAIN_DEDUPE, "iouDedupe": htt.IOU_DEDUPE,
           "conflictIsSymmetric": bool(fwd == lfwd and rev is not None)}
    out["pass"] = bool(fwd and rev and taken_fwd and taken_rev and lrev is None)
    return out


# —— bug4：reset 必须复用已热身的 batch_pose ——
class SbfFakeBatch:
    """假批量子会话：只记 close() 是否被调用（真 HttBatchPose 每次构造 = 反序列化引擎 + device buffer）。"""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def sbf_bug4_reset(legacy=False):
    """cthc_engine().reset() 的分配次数：旧 reset 体 `box["tracker"] = htt.HttTracker(...)` 会再分配一次。"""
    orig_make, orig_tracker = htt.htt_make_batch_pose, htt.HttTracker
    made, calls = [], {"make": 0}

    def fake_make(pose, engine=None, batch=htt.BATCH_POSE_MAX):
        calls["make"] += 1
        return SbfFakeBatch(), None

    class Spy(orig_tracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    out = {"mode": "legacy" if legacy else "live", "allocBefore": None, "allocAfter": None,
           "trackerRebuilt": None, "batchPoseSame": None, "oldBatchClosed": None,
           "countersZeroed": None, "tracksCleared": None, "resetReturn": None,
           "closeWired": False, "allocReducedPct": None}
    htt.htt_make_batch_pose, htt.HttTracker = fake_make, Spy
    try:
        engine = cthc.cthc_engine("track", None, object(), None, None)
        first = made[0]
        first.tracks = [{"id": 99, "bbox": [0.0, 0.0, 10.0, 10.0], "misses": 0}]
        first.counters["frames"] = 7
        old_batch = first.batch_pose
        batch_id = id(old_batch) if old_batch is not None else None
        out["allocBefore"] = calls["make"]
        before_n = len(made)
        if legacy:
            out["resetReturn"] = None
            htt.HttTracker = Spy
            engine["tracker_new"] = htt.HttTracker(None, object(), None, None)   # 旧 reset 体
        else:
            out["resetReturn"] = engine["reset"]()
        out["allocAfter"] = calls["make"]
        out["trackerRebuilt"] = len(made) > before_n
        cur = made[-1]
        out["batchPoseSame"] = bool(cur.batch_pose is not None and id(cur.batch_pose) == batch_id)
        out["oldBatchClosed"] = bool(old_batch is not None and old_batch.closed)
        out["countersZeroed"] = cur.counters["frames"] == 0
        out["tracksCleared"] = cur.tracks == []
        out["closeWired"] = "close" in sbf_code(cthc.cthc_engine) \
            and "getattr(cur, \"reset\", None)" in sbf_code(cthc.cthc_engine)
        if out["allocBefore"]:
            out["allocReducedPct"] = round(
                100.0 * (out["allocAfter"] - out["allocBefore"]) / out["allocBefore"], 1)
        for inst in made:
            inst.close()
    finally:
        htt.htt_make_batch_pose, htt.HttTracker = orig_make, orig_tracker
    out["pass"] = bool(out["allocBefore"] == out["allocAfter"] == 1
                       and out["trackerRebuilt"] is False and out["batchPoseSame"] is True
                       and out["countersZeroed"] is True and out["tracksCleared"] is True
                       and out["closeWired"] is True)
    return out


def sbf_bug4():
    live = sbf_bug4_reset(False)
    try:
        src = sbf_code(htt.HttTracker.reset)
    except (AttributeError, OSError, TypeError):
        src = ""
    flags = {"hasDef": "def reset(self)" in src, "srcChars": len(src),
             "noBatchAssign": "self.batch_pose =" not in src,
             "noMakeBatch": "htt_make_batch_pose(" not in src}
    in_place = flags["hasDef"] and flags["noBatchAssign"] and flags["noMakeBatch"]
    return {"legacy": sbf_bug4_reset(True), "live": live, "inPlaceReset": bool(in_place),
            "resetSrcFlags": flags, "pass": bool(live["pass"] and in_place)}


# —— bug5：FP16 flag 的候选表与「作用到真 config」 ——
class SbfFlagEnum:
    """伪 BuilderFlag：_flag_members 只读 __members__，_flag_bind 只 getattr 成员名。"""


def sbf_flag_enum(members):
    enum = SbfFlagEnum()
    setattr(enum, "__members__", dict(members))              # 直接写 __members__ 会被名字改写，必须 setattr
    for name, val in members.items():
        setattr(enum, name, val)
    return enum


class SbfFakeTrt:
    def __init__(self, members):
        self.BuilderFlag = sbf_flag_enum(members)


class SbfConfig:
    """伪 IBuilderConfig：set_flag 记调用、get_flag 读回（真 TRT 的 config 也有这两个口）。"""

    def __init__(self):
        self.calls, self.flags = [], set()

    def set_flag(self, flag):
        self.calls.append(flag)
        self.flags.add(flag)

    def get_flag(self, flag):
        return flag in self.flags


def sbf_bug5_legacy(members):
    """修复前 `_try_flag` 的等价复现：候选表含 "FP32"，在**临时 probe_cfg** 上 set_flag 成功即算 fp16 生效。"""
    probe, real = SbfConfig(), SbfConfig()
    picked = None
    for name in SBF_LEGACY_FLAGS:
        if name not in members:
            continue
        probe.set_flag(members[name])
        picked = name
        break
    return {"picked": picked, "probeConfigSetFlag": list(probe.calls),
            "realConfigSetFlag": list(real.calls)}


def sbf_bug5_flag():
    """live 走修复后的 _flag_pick/_flag_bind；legacy 给出修复前的等价数字。"""
    full = {"FP16": 3, "DEBUG": 2, "FP32": 1}                # 有真 FP16 位的版本
    only_fp32 = {"FP32": 1, "DEBUG": 2}                      # 只有 FP32 的版本（旧版会误当 FP16 开关）
    out = {"candidates": None, "fp32InCandidates": None,
           "legacyWithFP16": sbf_bug5_legacy(full), "legacyOnlyFP32": sbf_bug5_legacy(only_fp32),
           "liveWithFP16": None, "liveOnlyFP32": None}
    if hasattr(tb, "_FLAG_CANDIDATES"):
        out["candidates"] = list(tb._FLAG_CANDIDATES)
        out["fp32InCandidates"] = "FP32" in tb._FLAG_CANDIDATES
    if hasattr(tb, "_flag_pick") and hasattr(tb, "_flag_bind"):
        trt, cfg, notes = SbfFakeTrt(full), SbfConfig(), []
        picked = tb._flag_pick(full)
        api = tb._flag_bind(trt, cfg, picked, notes)
        out["liveWithFP16"] = {"picked": picked, "api": api, "realConfigSetFlag": list(cfg.calls),
                               "getFlagOk": bool(cfg.get_flag(full["FP16"])), "notes": notes}
        cfg2 = SbfConfig()
        picked2 = tb._flag_pick(only_fp32)
        try:
            tb._flag_bind(SbfFakeTrt(only_fp32), cfg2, picked2, [])
            out["liveOnlyFP32"] = {"picked": picked2, "raised": False, "message": None,
                                   "realConfigSetFlag": list(cfg2.calls)}
        except RuntimeError as exc:
            out["liveOnlyFP32"] = {"picked": picked2, "raised": True, "message": str(exc)[:220],
                                   "realConfigSetFlag": list(cfg2.calls)}
    live_ok = bool(out["liveWithFP16"]
                   and out["liveWithFP16"]["picked"] == "FP16"
                   and out["liveWithFP16"]["realConfigSetFlag"] == [full["FP16"]]
                   and out["liveWithFP16"]["getFlagOk"]
                   and out["liveOnlyFP32"] and out["liveOnlyFP32"]["raised"])
    out["buildOneNoProbeCfg"] = "probe_cfg" not in sbf_code(tb.build_one)
    out["buildOneBindsRealCfg"] = "_flag_bind(trt, config," in sbf_code(tb.build_one)
    out["pass"] = bool(live_ok and out["fp32InCandidates"] is False
                       and out["buildOneNoProbeCfg"] and out["buildOneBindsRealCfg"])
    return out


def sbf_main():
    res = {"ok": False, "errors": [], "cases": {}}
    try:
        res["cases"]["bug1_kf_aspect"] = sbf_bug1()
        res["cases"]["bug2_freeze"] = sbf_bug2()
        res["cases"]["bug3_conflict"] = sbf_bug3_conflict()
        res["cases"]["bug4_reset"] = sbf_bug4()
        res["cases"]["bug5_flag"] = sbf_bug5_flag()
        for name, case in res["cases"].items():
            brief = {k: v for k, v in case.items() if k not in ("notes",)}
            print(json.dumps({"case": name, "brief": brief}, ensure_ascii=True), flush=True)
        res["checks"] = {name: bool(case.get("pass")) for name, case in res["cases"].items()}
        res["ok"] = all(res["checks"].values())
    except Exception as exc:                                 # noqa: BLE001 - 原文必须上报
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    try:
        os.makedirs(os.path.dirname(SBF_REPORT), exist_ok=True)
        with open(SBF_REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    cases = res.get("cases") or {}
    b1 = cases.get("bug1_kf_aspect") or {}
    b2 = cases.get("bug2_freeze") or {}
    b4 = cases.get("bug4_reset") or {}
    summary = {"ok": res["ok"], "checks": res.get("checks"), "errors": res["errors"],
               "bug1": {"legacy": {k: (b1.get("legacy") or {}).get(k) for k in
                                   ("meanH", "meanState2", "state2Kind", "boxAfterObs", "boxPrior")},
                        "live": {k: (b1.get("live") or {}).get(k) for k in
                                 ("meanH", "meanState2", "state2Kind", "boxAfterObs", "boxPrior")}}
               if b1 else None,
               "bug2": {"legacy": b2.get("legacy"), "fixed": b2.get("fixed"),
                        "frameWired": b2.get("frameWired")} if b2 else None,
               "bug3": {k: cases.get("bug3_conflict", {}).get(k) for k in
                        ("iou", "smallVsBig", "bigVsSmall", "legacyBigVsSmall", "takenBigOrder")},
               "bug4": {"legacy": {k: (b4.get("legacy") or {}).get(k) for k in
                                   ("allocBefore", "allocAfter", "trackerRebuilt",
                                    "batchPoseSame", "oldBatchClosed")},
                        "live": {k: (b4.get("live") or {}).get(k) for k in
                                 ("allocBefore", "allocAfter", "trackerRebuilt",
                                  "batchPoseSame", "countersZeroed")}} if b4 else None,
               "bug5": {k: cases.get("bug5_flag", {}).get(k) for k in
                        ("candidates", "fp32InCandidates", "liveWithFP16", "liveOnlyFP32",
                         "legacyOnlyFP32")},
               "report": os.path.relpath(SBF_REPORT, ROOT).replace("\\", "/")}
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(sbf_main())
