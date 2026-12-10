"""快速移动专项验收（方案 A：恒速卡尔曼跟踪；py_run target=.venv-trt path=py/smoke_fastmotion.py，末行单行 JSON）。

对着 .dev/research-tracking/fast_motion_tracking.md 的结论做离线取证：跟丢的根因是「ROI 只有上一帧位置、没有
速度外推 + 丢 6 帧就摘轨」，所以这里逐条量它：
  a fast60   单手 60 帧、每帧 60px（三角波折返，手不出画面）→ frames_with_1hand ≥ 57
  b fast100  单手 60 帧、每帧 100px（更极端）→ 只如实报数字（无硬性线）
  c twoHand40 双手反向各 40px/帧、60 帧 → frames_with_2hands ≥ 55
  d variableSpeed 前 30 帧 20px/帧 + 后 30 帧 80px/帧 → 只如实报数字
  e occlusion10f 双手静止、第 20~30 帧（1-based）抹掉右手 10 帧后恢复：右手 track 不得被摘除
    （MISS_KILL=30 应保证），恢复后 3 帧内回到两只手
另有 kf_unit：纯函数核验恒速模型（外推线性、观测校正确实把状态往观测拉、协方差对称）——证明「有观测更新」
这一条不是纸面声明。真实引擎（RTMDet-Hand + RTMPose fp16 + 真闸门/手性），合成序列只做平移与抹手，不做运动模糊。

位移表的真实位移单独统计（stepStats / framesAtFullStep）：折返帧的位移会略小于标称值，报告里不假装每帧都精确。
末行单行 JSON，明细写 .dev/smoke_fastmotion_report.json。
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
from trt_backend import trt_register_dll                 # noqa: E402

SFM_REPORT = os.path.join(ROOT, ".dev", "smoke_fastmotion_report.json")
SFM_MIN_ONE_60 = 57                 # a：60 帧里 ≥57 帧恰好 1 只手
SFM_MIN_TWO = 55                    # c：60 帧里 ≥55 帧两只手
SFM_STEP_A, SFM_STEP_B, SFM_STEP_C = 60, 100, 40
SFM_STEPS_VARIABLE = [20] * 30 + [80] * 30
SFM_OCC_FRAMES = 45                 # e：前 19 帧正常 + 10 帧遮挡 + 16 帧恢复
SFM_OCC_AT, SFM_OCC_LEN = 19, 10    # 0-based：第 20~29 帧抹掉右手（= 1-based 第 20~30 帧）
SFM_OCC_RECOVER = 3                 # 恢复后 3 帧内必须回到两只手
SFM_AMP_LEG = 6                     # 三角波每条腿的帧数（与 htt.PAN_LEG 同口径）


def sfm_median(values):
    return round(statistics.median(values), 3) if values else None


def sfm_offsets(steps, amp):
    """按逐帧位移表折返的位置序列：位置在 [0, amp] 内镜像折返，折返帧位移略小于标称值。"""
    amp = max(float(max(steps)), float(amp))
    out, pos, sign = [], 0.0, 1
    for step in steps:
        out.append(int(round(pos)))
        nxt = pos + sign * float(step)
        while nxt > amp or nxt < 0:
            if nxt > amp:
                sign, nxt = -1, max(0.0, amp - (nxt - amp))
            else:
                sign, nxt = 1, -nxt
        pos = nxt
    return out


def sfm_disp_stats(steps):
    """位移列表的统计（绝对值）：中位/最小/最大 + 达到最大位移的帧数。"""
    full = max(steps) if steps else 0
    return {"frames": len(steps), "median": sfm_median(steps),
            "min": min(steps) if steps else None, "max": full,
            "framesAtFullStep": sum(1 for s in steps if s == full)}


def sfm_step_stats(offsets, split=None):
    """位移表的真实逐帧位移统计（绝对值）：用来核对「每帧 X px」这个说法本身。

    split 非空时另给前后两段各自的统计——变速用例必须分开报，否则一段慢速会把整段的 median 拉成 20px。
    """
    steps = [abs(b - a) for a, b in zip(offsets, offsets[1:])]
    out = dict(sfm_disp_stats(steps), offsets=offsets[:12])
    if split:
        out["firstHalf"] = sfm_disp_stats(steps[:int(split) - 1])
        out["secondHalf"] = sfm_disp_stats(steps[int(split) - 1:])
    return out


def sfm_run(det, pose, thr, geom, frames, tags, warm_img=None):
    """整段喂真跟踪器：逐帧手数 + KF 诊断聚合（末帧 counters 是累计值，逐帧差取不到就报终态）。"""
    tracker = htt.HttTracker(det, pose, thr, geom)
    if warm_img is not None:
        tracker.frame(warm_img, "sfmWarm")               # 会话首次前向 / 启动期建轨不计入统计
    recs = [tracker.frame(img, tag) for img, tag in zip(frames, tags)]
    return {"recs": recs, "tracker": tracker,
            "handCounts": [r["handCount"] for r in recs],
            "framesWith1": sum(1 for r in recs if r["handCount"] == 1),
            "framesWith2": sum(1 for r in recs if r["handCount"] == 2),
            "framesWith0": sum(1 for r in recs if r["handCount"] == 0),
            "posesMean": round(sum(r["posesUsed"] for r in recs) / float(max(1, len(recs))), 3),
            "posesMax": max([r["posesUsed"] for r in recs] or [0]),
            "detectFrames": sum(1 for r in recs if r["detectRan"]),
            "rescueAttempts": tracker.counters["rescueAttempts"],
            "rescueOk": tracker.counters["rescueOk"],
            "lostFullDetectFrames": tracker.counters["lostFullDetectFrames"],
            "kfStates": dict(tracker.counters["kfStates"]),
            "lostFrames": dict(sorted(tracker.counters["lostFrames"].items(),
                                      key=lambda kv: int(kv[0]))),
            "predErrPxMedian": sfm_median(tracker.counters["predErrPx"]),
            "predErrPxMax": max(tracker.counters["predErrPx"] or [0.0]),
            "reactivate": tracker.counters["reactivate"],
            "prunedIds": sorted({p["id"] for r in recs for p in r["diagnostics"]["pruned"]}),
            "medianTotalMs": sfm_median([r["total_ms"] for r in recs])}


def sfm_pan_single(det, pose, thr, geom, step):
    """单手整图平移序列：每帧平移 step px（复用 htt.htt_pan_single_frames 的三角波与真值框）。"""
    base = htt.htt_load(htt.SINGLE)
    plan = htt.htt_pan_single_frames(det, base, step=step, frames=htt.PAN_FRAMES_SINGLE)
    run = sfm_run(det, pose, thr, geom, plan["imgs"], plan["tags"], warm_img=plan["imgs"][0])
    inside = htt.htt_pan_inside(plan["truth"], plan["imgs"])
    offsets = [int(tag.split("dx=")[1].split(")")[0]) for tag in plan["tags"]]
    run.update({"images": plan["imgs"], "tags": plan["tags"], "truth": plan["truth"],
                "step": step, "amp": plan["amp"], "baseBox": plan["baseBox"],
                "margins": plan["margins"], "sign": plan["sign"],
                "stepStats": sfm_step_stats(offsets),
                "truthInsideFrames": sum(1 for v in inside if v)})
    return run


def sfm_pan_two(det, pose, thr, geom, truth_path, step=SFM_STEP_C):
    """双手反向平移序列：两只手各裁片在中性灰底上按 ±step 三角波重贴（每帧各移 step px）。"""
    base = htt.htt_load(htt.htt_fixture(htt.EDGES_NAME))
    plan = htt.htt_pan_two_frames(det, base, truth_path, step=step, frames=htt.PAN_FRAMES_TWO)
    run = sfm_run(det, pose, thr, geom, plan["imgs"], plan["tags"], warm_img=plan["imgs"][0])
    inside = htt.htt_pan_inside(plan["truth"], plan["imgs"])
    offsets = [int(tag.split("left+")[1].split(",")[0]) for tag in plan["tags"]]
    run.update({"images": plan["imgs"], "tags": plan["tags"], "truth": plan["truth"],
                "step": step, "amp": plan["amp"], "baseBoxes": plan["truthBboxes"],
                "stepStats": sfm_step_stats(offsets),
                "truthInsideFrames": sum(1 for v in inside if v)})
    return run


def sfm_variable_speed(det, pose, thr, geom):
    """变速序列：前 30 帧 20px/帧、后 30 帧 80px/帧（单手整图平移，折返保持在画面内）。"""
    base = htt.htt_load(htt.SINGLE)
    h, w = base.shape[:2]
    boxes = sorted([c["bbox"] for c in hd2.nms(det.detect(base, "sfmVarProbe")[0])
                    if c["score"] >= hd2.DET_SCORE_THR], key=lambda b: -hd2.box_area(b))
    box = boxes[0] if boxes else [0.30 * w, 0.15 * h, 0.70 * w, 0.85 * h]
    margin_l = box[0] - 2.0
    margin_r = (w - 1.0) - box[2] - 2.0
    sign = 1 if margin_r >= margin_l else -1
    # 折返窗口必须容得下 4 个最大步长，否则 80px/帧的那段会在折返里被压成小位移（实测 amp=80 时
    # 后 30 帧的位移全被压到 ≤20px，那测的就不是变速了）；再被画面余量封顶（手不许出画）。
    amp = int(min(max(SFM_STEPS_VARIABLE) * 4, margin_r if sign > 0 else margin_l))
    offsets = sfm_offsets(SFM_STEPS_VARIABLE, amp)
    frames, tags, truth = [], [], []
    for i, off in enumerate(offsets):
        dx = sign * off
        frames.append(htt.htt_pan_shift(base, dx, 0))
        tags.append("sfmVar#%d(dx=%+d,step=%d)" % (i + 1, dx, SFM_STEPS_VARIABLE[i]))
        truth.append([box[0] + dx, box[1], box[2] + dx, box[3]])
    run = sfm_run(det, pose, thr, geom, frames, tags, warm_img=frames[0])
    inside = htt.htt_pan_inside(truth, frames)
    run.update({"images": frames, "tags": tags, "truth": truth, "amp": amp, "sign": sign,
                "steps": SFM_STEPS_VARIABLE, "baseBox": [round(float(v), 2) for v in box],
                "margins": [round(margin_l, 2), round(margin_r, 2)],
                "stepStats": sfm_step_stats(offsets, split=30),
                "truthInsideFrames": sum(1 for v in inside if v),
                "framesWith1First30": sum(1 for n in run["handCounts"][:30] if n == 1),
                "framesWith1Last30": sum(1 for n in run["handCounts"][30:] if n == 1)})
    return run


def sfm_occlusion(det, pose, thr, geom, truth_path):
    """遮挡 10 帧：第 20~30 帧（1-based）右手消失，恢复后 3 帧内必须回到两只手，且右手 track 不被摘除。"""
    base = htt.htt_load(htt.htt_fixture(htt.EDGES_NAME))
    blank = htt.htt_blank_hand(base, "right", truth_path)
    w = base.shape[1]
    frames = [blank if SFM_OCC_AT <= i < SFM_OCC_AT + SFM_OCC_LEN else base
              for i in range(SFM_OCC_FRAMES)]
    tags = [("sfmOcc#%d(occluded)" if SFM_OCC_AT <= i < SFM_OCC_AT + SFM_OCC_LEN
             else "sfmOcc#%d") % (i + 1) for i in range(SFM_OCC_FRAMES)]
    run = sfm_run(det, pose, thr, geom, frames, tags, warm_img=base)
    recs = run["recs"]
    before = recs[SFM_OCC_AT - 1]["diagnostics"]["alive"]
    right_ids = [t["id"] for t in before if t["cx"] > 0.6 * w]
    alive_during = [[t["id"] for t in recs[i]["diagnostics"]["alive"]]
                    for i in range(SFM_OCC_AT, SFM_OCC_AT + SFM_OCC_LEN)]
    survived = bool(right_ids) and all(all(i in a for i in right_ids) for a in alive_during)
    pruned_right = [p for p in run["prunedIds"] if p in right_ids]
    after = SFM_OCC_AT + SFM_OCC_LEN
    recover = next((i + 1 for i, n in enumerate(run["handCounts"][after:]) if n == 2), None)
    run.update({"occludeAt": SFM_OCC_AT + 1, "occludeLen": SFM_OCC_LEN,
                "rightTrackIds": right_ids, "rightSurvived": survived,
                "prunedRight": pruned_right, "recoverFrames": recover,
                "recoverLimit": SFM_OCC_RECOVER,
                "framesWith2": sum(1 for n in run["handCounts"] if n == 2),
                "missesSeen": max([t["misses"] for r in recs
                                   for t in r["diagnostics"]["alive"]] or [0]),
                "pass": (survived and not pruned_right and recover is not None
                         and recover <= SFM_OCC_RECOVER)})
    return run


def sfm_kf_unit():
    """纯函数核验 KF（不开引擎）：恒速外推的线性性、观测校正的方向与幅度、协方差对称性。"""
    measure = htt.htt_kf_measure([100.0, 200.0, 200.0, 400.0])       # cx=200, cy=400, area=80000
    mean, cov = htt.htt_kf_initiate(measure)
    mean[4] = 10.0                                                    # 手在 +x 方向 10px/帧
    m1, c1 = htt.htt_kf_predict(mean, cov)
    m2, c2 = htt.htt_kf_predict(m1, c1)
    m3, _c3 = htt.htt_kf_predict(m2, c2)
    # 观测偏离先验 40px：更新后必须朝观测走，且不能直接跳到观测（KF 是加权平均，不是硬覆盖）
    obs = measure.copy()
    obs[0] += 40.0
    mu, cu = htt.htt_kf_update(m1, c1, obs)
    gain_toward = round(float((mu[0] - m1[0]) / 40.0), 4)
    zero_vel = htt.htt_kf_initiate(htt.htt_kf_measure([0.0, 0.0, 100.0, 100.0]))
    react = htt.htt_kf_initiate(htt.htt_kf_measure(obs), vel=m1[4:])
    return {"stateDim": int(mean.size), "FIs8x8": list(htt.KF_F.shape),
            "HIs4x8": list(htt.KF_H.shape),
            "predictCx": [round(float(m[0]), 3) for m in (mean, m1, m2, m3)],
            "linearStep": [round(float(b[0] - a[0]), 6) for a, b in ((mean, m1), (m1, m2),
                                                                    (m2, m3))],
            "covSymmetric": bool(np.allclose(c1, c1.T) and np.allclose(cu, cu.T)),
            "covTraceP0": round(float(np.trace(cov)), 3), "covTraceP1": round(float(np.trace(c1)), 3),
            "gainTowardObs": gain_toward,
            "posteriorCx": round(float(mu[0]), 3), "priorCx": round(float(m1[0]), 3),
            "obsCx": round(float(obs[0]), 3),
            "reactivateKeepsVelocity": [round(float(v), 3) for v in react[0][4:]],
            "initZeroVelocity": [round(float(v), 3) for v in zero_vel[0][4:]],
            "stdWeights": {"position": htt.KF_STD_WEIGHT_POSITION,
                           "velocity": htt.KF_STD_WEIGHT_VELOCITY},
            "pass": (mean.size == 8 and list(htt.KF_F.shape) == [8, 8]
                     and list(htt.KF_H.shape) == [4, 8]
                     and all(abs(step - 10.0) < 1e-6 for step in
                             [b[0] - a[0] for a, b in ((mean, m1), (m1, m2), (m2, m3))])
                     and 0.05 < gain_toward < 0.99
                     and bool(np.allclose(c1, c1.T)) and bool(np.allclose(cu, cu.T))
                     and abs(float(react[0][4]) - 10.0) < 1e-9)}


def sfm_main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "checks": {}, "cases": {},
           "design": {"trackPad": htt.TRACK_PAD, "lostPadMax": htt.LOST_PAD_MAX,
                      "lostPadGrowFrames": htt.LOST_PAD_GROW_FRAMES,
                      "bboxGrow": htt.BBOX_GROW, "missKill": htt.MISS_KILL,
                      "lostFullDetectEvery": htt.LOST_FULL_DETECT_EVERY,
                      "rescuePoseReserve": htt.RESCUE_POSE_RESERVE,
                      "relocalizePad": htt.RELOCALIZE_PAD,
                      "kf": {"stdWeightPosition": htt.KF_STD_WEIGHT_POSITION,
                             "stdWeightVelocity": htt.KF_STD_WEIGHT_VELOCITY,
                             "areaStdPosition": htt.KF_AREA_STD_POSITION,
                             "areaStdProject": htt.KF_AREA_STD_PROJECT,
                             "areaStdVelocity": htt.KF_AREA_STD_VELOCITY},
                      "thresholds": {"fast60MinOne": SFM_MIN_ONE_60, "two40MinTwo": SFM_MIN_TWO,
                                     "occlusionRecoverFrames": SFM_OCC_RECOVER,
                                     "occlusionAt": SFM_OCC_AT + 1,
                                     "occlusionLen": SFM_OCC_LEN}}}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        truth_path = os.path.join(ROOT, ".dev", htt.EDGES_TRUTH_NAME)
        res["runtime"] = {"detBackend": det.backend, "detError": det.error,
                          "gate": {"kpsMeanMin": thr[1], "detectMin": thr[0]}}
        res["kfUnit"] = sfm_kf_unit()

        def strip(run):
            """去掉逐帧图像（PIL/numpy 不可序列化且太大），只留数值证据。"""
            return {k: v for k, v in run.items() if k not in ("images", "recs", "tracker")}

        a = sfm_pan_single(det, pose, thr, geom, SFM_STEP_A)
        res["cases"]["fast60"] = strip(a)
        b = sfm_pan_single(det, pose, thr, geom, SFM_STEP_B)
        res["cases"]["fast100"] = strip(b)
        c = sfm_pan_two(det, pose, thr, geom, truth_path)
        res["cases"]["twoHand40"] = strip(c)
        d = sfm_variable_speed(det, pose, thr, geom)
        res["cases"]["variableSpeed"] = strip(d)
        e = sfm_occlusion(det, pose, thr, geom, truth_path)
        res["cases"]["occlusion10f"] = strip(e)

        res["cases"]["fast60"]["pass"] = a["framesWith1"] >= SFM_MIN_ONE_60
        res["cases"]["fast100"]["pass"] = None                    # 无硬性线，只报数字
        res["cases"]["twoHand40"]["pass"] = c["framesWith2"] >= SFM_MIN_TWO
        res["cases"]["variableSpeed"]["pass"] = None              # 无硬性线，只报数字
        res["checks"] = {
            "kf_unit": res["kfUnit"]["pass"],
            "fast60_framesWith1_%d" % SFM_MIN_ONE_60: res["cases"]["fast60"]["pass"],
            "fast60_truthInside": a["truthInsideFrames"] == htt.PAN_FRAMES_SINGLE,
            "twoHand40_framesWith2_%d" % SFM_MIN_TWO: res["cases"]["twoHand40"]["pass"],
            "twoHand40_truthInside": c["truthInsideFrames"] == htt.PAN_FRAMES_TWO,
            "occlusion10f_survive_recover": e["pass"],
            "no_fake_hand_fast60": a["framesWith2"] == 0,
            # 合成序列自检：位移表的中位位移必须等于标称值，否则「每帧 60px」只是标签不是事实
            "harness_step_fast60": a["stepStats"]["median"] == SFM_STEP_A,
            "harness_step_fast100": b["stepStats"]["median"] == SFM_STEP_B,
            "harness_step_twoHand40": c["stepStats"]["median"] == SFM_STEP_C,
            "harness_step_variable": (d["stepStats"]["firstHalf"]["median"] == 20
                                      and d["stepStats"]["secondHalf"]["median"] == 80),
        }
        res["ok"] = all(bool(v) for v in res["checks"].values())
        res["summary"] = {
            "fast60": {"framesWith1": a["framesWith1"], "frames": htt.PAN_FRAMES_SINGLE,
                       "posesMean": a["posesMean"], "rescueOk": a["rescueOk"],
                       "lostFrames": a["lostFrames"]},
            "fast100": {"framesWith1": b["framesWith1"], "frames": htt.PAN_FRAMES_SINGLE,
                        "posesMean": b["posesMean"], "rescueOk": b["rescueOk"],
                        "lostFrames": b["lostFrames"]},
            "twoHand40": {"framesWith2": c["framesWith2"], "frames": htt.PAN_FRAMES_TWO,
                          "posesMean": c["posesMean"], "rescueOk": c["rescueOk"],
                          "lostFrames": c["lostFrames"]},
            "variableSpeed": {"framesWith1": d["framesWith1"], "first30": d["framesWith1First30"],
                              "last30": d["framesWith1Last30"], "lostFrames": d["lostFrames"]},
            "occlusion10f": {"recoverFrames": e["recoverFrames"], "survived": e["rightSurvived"],
                             "missesSeen": e["missesSeen"], "lostFrames": e["lostFrames"]},
        }
    except Exception as exc:                                 # noqa: BLE001 - 原文必须上报
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    try:
        os.makedirs(os.path.dirname(SFM_REPORT), exist_ok=True)
        with open(SFM_REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    out = {"ok": res["ok"], "checks": res.get("checks"), "errors": res["errors"],
           "kfUnit": {k: (res.get("kfUnit") or {}).get(k) for k in
                      ("stateDim", "linearStep", "gainTowardObs", "covSymmetric", "pass")},
           "summary": res.get("summary"), "design": res.get("design"),
           "report": os.path.relpath(SFM_REPORT, ROOT).replace("\\", "/")}
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(sfm_main())
