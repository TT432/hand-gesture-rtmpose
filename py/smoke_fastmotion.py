"""快速移动 + **真实感**三档验收（py_run target=.venv-trt path=py/smoke_fastmotion.py，末行单行 JSON）。

对着 .dev/research-tracking/fast_motion_tracking.md 的结论做离线取证：跟丢的根因是「ROI 只有上一帧位置、没有
速度外推 + 丢 6 帧就摘轨」，所以这里逐条量它。**旧版 60/60 全绿是因为合成图太干净**（只平移、不做运动模糊
也不改曝光），真机上「不动都不显示、一甩直接消失、握拳直接丢失」三个现象一个都测不到；本版把同样的四条
序列放进三档成像条件下跑：

  条件档 clean 干净 / blur 运动模糊 / dark 偏暗（阈值见 SFM_PHOTO、SFM_BLUR_DEFAULT）
  用例    static2_30 静止双手 30 帧 / fast60 单手 60px/帧 60 帧 / fast100 100px/帧 60 帧 /
          two40 双手反向 40px/帧 60 帧
  验收线  clean ≥57/60（30 帧用例按同比例 ≥27/30，与旧口径一致）；blur 与 dark ≥45/60
          （30 帧用例按 45/60 的 75% 折算 ≥23/30）；握拳帧必须过 21 点闸门；
          全序列 poses_per_frame_median ≤ 4、total_ms median ≤ 12

运动模糊用 cv2.filter2D + 对角方向核（9/15/21，缺省 15）再造一次小核 GaussianBlur 去掉滤波振铃；亮度对比度
扰动用 alpha/beta（0.7 / -40 就是偏暗档）。握拳用例不画凭空捏的手指骨架：拿真实手图的 21 点定位五指，按
「折叠后只剩掌 + 指节」把手指区域涂回背景色、再画上指节与横躺的拇指，然后要求**真引擎**在这张图上过闸门并
输出 21 点（合成图存 .dev/fixtures/fist_occluded.png，档位三张存 .dev/fixtures/sfm_cond_*.png）。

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
SFM_FIXTURE_DIR = os.path.join(ROOT, ".dev", "fixtures")
# 三档成像条件：clean 原图；blur 对角运动模糊（核长度 SFM_BLUR_DEFAULT）；dark 对比度 0.7 + 亮度 -40。
SFM_CONDITIONS = ("clean", "blur", "dark")
SFM_BLUR_KERNELS = (9, 15, 21)
SFM_BLUR_DEFAULT = 15
SFM_PHOTO = {"clean": (1.0, 0.0), "blur": (1.0, 0.0), "dark": (0.7, -40.0)}
# 验收线（**不许为了过而调低**）：60 帧用例 clean ≥57；模糊/偏暗 ≥45/60。30 帧用例按同比例折算。
SFM_MIN_CLEAN = {60: 57, 30: 27}
SFM_MIN_DEGRADED = {60: 45, 30: 23}
SFM_POSES_MEDIAN_MAX = 4
SFM_TOTAL_MS_MAX = 12.0
SFM_STATIC_FRAMES = 30
SFM_STEP_A, SFM_STEP_B, SFM_STEP_C = 60, 100, 40
SFM_STEPS_VARIABLE = [20] * 30 + [80] * 30
SFM_OCC_FRAMES = 45                 # 前 19 帧正常 + 10 帧遮挡 + 16 帧恢复
SFM_OCC_AT, SFM_OCC_LEN = 19, 10    # 0-based：第 20~29 帧抹掉右手（= 1-based 第 20~30 帧）
SFM_OCC_RECOVER = 3                 # 恢复后 3 帧内必须回到两只手
SFM_AMP_LEG = 6                     # 三角波每条腿的帧数（与 htt.PAN_LEG 同口径）
# 握拳合成：手指折叠后指节外露长度 / 掌宽（系数越小越像「握紧」）
SFM_FIST_KNUCKLE = 0.30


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


# —— 真实感成像扰动（tier 只有这三档，语义固定，不按用例微调）——
def sfm_motion_blur(img, ksize=SFM_BLUR_DEFAULT):
    """对角方向运动模糊：filter2D + 主对角线核（长度 ksize），再用小核 GaussianBlur 去振铃。

    纯合成的平移序列在真机上对应的是「快速甩手」——成像上是运动模糊而不是清晰平移，旧版离线用例缺的
    就是这一条，所以这里把它补进验收：核长度 9/15/21 覆盖轻中重三档（缺省 15）。
    """
    import cv2

    k = int(ksize)
    kernel = np.zeros((k, k), np.float32)
    for i in range(k):                                   # 主对角线：左上 → 右下（对角方向）
        kernel[i, i] = 1.0 / float(k)
    out = cv2.filter2D(img, -1, kernel)
    return cv2.GaussianBlur(out, (3, 3), 0)


def sfm_photometric(img, alpha=1.0, beta=0.0):
    """亮度 / 对比度扰动：out = clip(alpha*img + beta)。偏暗档 alpha 0.7、beta -40。"""
    return np.clip(img.astype(np.float32) * float(alpha) + float(beta), 0, 255).astype(np.uint8)


def sfm_apply(img, cond):
    """按条件档处理一帧：clean 原图 / blur 强运动模糊 / dark 强偏暗。"""
    if cond == "blur":
        return sfm_motion_blur(img, SFM_BLUR_DEFAULT)
    if cond == "dark":
        alpha, beta = SFM_PHOTO["dark"]
        return sfm_photometric(img, alpha, beta)
    return img


def sfm_run(det, pose, thr, geom, frames, tags, warm_img=None):
    """整段喂真跟踪器：逐帧手数 + KF 诊断聚合（末帧 counters 是累计值，逐帧差取不到就报终态）。"""
    tracker = htt.HttTracker(det, pose, thr, geom)
    if warm_img is not None:
        tracker.frame(warm_img, "sfmWarm")               # 会话首次前向 / 启动期建轨不计入统计
    recs = [tracker.frame(img, tag) for img, tag in zip(frames, tags)]
    poses = [r["posesUsed"] for r in recs]
    return {"recs": recs, "tracker": tracker,
            "handCounts": [r["handCount"] for r in recs],
            "framesWith1": sum(1 for r in recs if r["handCount"] == 1),
            "framesWith2": sum(1 for r in recs if r["handCount"] == 2),
            "framesWith0": sum(1 for r in recs if r["handCount"] == 0),
            "posesMean": round(sum(poses) / float(max(1, len(poses))), 3),
            "posesMedian": sfm_median(poses),
            "posesMax": max(poses or [0]),
            "detectFrames": sum(1 for r in recs if r["detectRan"]),
            "rescueAttempts": tracker.counters["rescueAttempts"],
            "rescueOk": tracker.counters["rescueOk"],
            "lostFullDetectFrames": tracker.counters["lostFullDetectFrames"],
            "dedupePrePose": tracker.counters.get("dedupePrePose", 0),
            "dedupePost": tracker.counters["dedupePost"],
            "kfStates": dict(tracker.counters["kfStates"]),
            "lostFrames": dict(sorted(tracker.counters["lostFrames"].items(),
                                      key=lambda kv: int(kv[0]))),
            "predErrPxMedian": sfm_median(tracker.counters["predErrPx"]),
            "predErrPxMax": max(tracker.counters["predErrPx"] or [0.0]),
            "reactivate": tracker.counters["reactivate"],
            "prunedIds": sorted({p["id"] for r in recs for p in r["diagnostics"]["pruned"]}),
            "medianTotalMs": sfm_median([r["total_ms"] for r in recs])}


# —— 用例帧组（只造几何，不做成像扰动；成像由 sfm_apply 统一加）——
def sfm_plan_static_two(base):
    """静止双手 30 帧：整帧重复（不抖动），量的是「不动时能不能出两只手」。"""
    tags = ["sfmStatic#%d" % (i + 1) for i in range(SFM_STATIC_FRAMES)]
    return {"imgs": [base] * SFM_STATIC_FRAMES, "tags": tags, "truth": None,
            "want": "two", "frames": SFM_STATIC_FRAMES, "step": 0}


def sfm_plan_pan_single(det, base, step):
    """单手整图平移序列：每帧平移 step px（复用 htt.htt_pan_single_frames 的三角波与真值框）。"""
    plan = htt.htt_pan_single_frames(det, base, step=step, frames=htt.PAN_FRAMES_SINGLE)
    plan.update({"want": "one", "frames": htt.PAN_FRAMES_SINGLE, "step": step,
                 "offsets": [int(round(t[0] - plan["baseBox"][0])) for t in plan["truth"]]})
    return plan


def sfm_plan_pan_two(det, base, truth_path, step=SFM_STEP_C):
    """双手反向平移序列：两只手各裁片在中性灰底上按 ±step 三角波重贴（每帧各移 step px）。"""
    plan = htt.htt_pan_two_frames(det, base, truth_path, step=step, frames=htt.PAN_FRAMES_TWO)
    left0 = float(plan["truthBboxes"]["left"][0])
    plan.update({"want": "two", "frames": htt.PAN_FRAMES_TWO, "step": step,
                 "offsets": [int(round(t[0][0] - left0)) for t in plan["truth"]]})
    return plan


def sfm_plan_variable(det, base):
    """变速序列：前 30 帧 20px/帧、后 30 帧 80px/帧（单手整图平移，折返保持在画面内）。"""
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
    return {"imgs": frames, "tags": tags, "truth": truth, "amp": amp, "sign": sign,
            "offsets": offsets, "baseBox": [round(float(v), 2) for v in box],
            "want": "one", "frames": len(frames), "step": None}


def sfm_plan_occlusion(base, blank):
    """遮挡 10 帧：第 20~30 帧（1-based）右手消失，恢复后 3 帧内必须回到两只手。"""
    w = base.shape[1]
    frames = [blank if SFM_OCC_AT <= i < SFM_OCC_AT + SFM_OCC_LEN else base
              for i in range(SFM_OCC_FRAMES)]
    tags = [("sfmOcc#%d(occluded)" if SFM_OCC_AT <= i < SFM_OCC_AT + SFM_OCC_LEN
             else "sfmOcc#%d") % (i + 1) for i in range(SFM_OCC_FRAMES)]
    return {"imgs": frames, "tags": tags, "truth": None, "want": "two",
            "frames": SFM_OCC_FRAMES, "frameW": w}


def sfm_case(det, pose, thr, geom, plan, cond):
    """一条帧组在一档成像条件下跑完整跟踪器，返回逐帧统计（图像不进报告）。"""
    frames = [sfm_apply(im, cond) for im in plan["imgs"]]
    run = sfm_run(det, pose, thr, geom, frames, plan["tags"], warm_img=frames[0])
    # 卡点证据：第二只手缺席原因桶 / 候选拒绝桶 / 逐帧 track 盘存 / 没过闸门的候选（含规则名）
    gate_drops = [{"kpsScoreMean": g.get("kpsScoreMean"), "reason": (g.get("dropReason") or "")[:90]}
                  for r in run["recs"] for w in r["diagnostics"]["windows"]
                  for g in (w.get("poseGate") or [])]
    track_drops = [(t.get("dropReason") or "")[:90] for r in run["recs"]
                   for t in r["diagnostics"]["tracks"] if t.get("dropReason")]
    out = {k: v for k, v in run.items() if k not in ("images", "recs", "tracker", "handCounts")}
    out.update({"cond": cond, "want": plan["want"], "frames": plan["frames"],
                "step": plan["step"], "handCounts": run["handCounts"],
                "secondMissReasons": dict(sorted(run["tracker"].counters["secondMissReasons"].items())),
                "spawnRejected": dict(sorted(run["tracker"].counters["spawnRejected"].items())),
                "trackCountPerFrame": dict(sorted(run["tracker"].counters["trackCount"].items())),
                "poseGateCands": run["tracker"].counters["poseGateCands"],
                "gateDrops": gate_drops[:12], "trackDrops": track_drops[:12]})
    if plan.get("truth"):
        inside = htt.htt_pan_inside(plan["truth"], frames)
        out["truthInsideFrames"] = sum(1 for v in inside if v)
    if plan.get("offsets"):
        out["stepStats"] = sfm_step_stats(plan["offsets"], split=30)
        out["framesWith1First30"] = sum(1 for n in run["handCounts"][:30] if n == 1)
        out["framesWith1Last30"] = sum(1 for n in run["handCounts"][30:] if n == 1)
    got = run["framesWith1"] if plan["want"] == "one" else run["framesWith2"]
    need = (SFM_MIN_CLEAN if cond == "clean" else SFM_MIN_DEGRADED)[plan["frames"]]
    out.update({"got": got, "need": need, "pass": got >= need})
    return out


def sfm_occlusion_case(plan, run):
    """遮挡序列的判定：右手 track 不被摘除、恢复后 SFM_OCC_RECOVER 帧内回到两只手。"""
    recs = run["recs"]
    w = plan["frameW"]
    before = recs[SFM_OCC_AT - 1]["diagnostics"]["alive"]
    right_ids = [t["id"] for t in before if t["cx"] > 0.6 * w]
    alive_during = [[t["id"] for t in recs[i]["diagnostics"]["alive"]]
                    for i in range(SFM_OCC_AT, SFM_OCC_AT + SFM_OCC_LEN)]
    survived = bool(right_ids) and all(all(i in a for i in right_ids) for a in alive_during)
    pruned_right = [p for p in run["prunedIds"] if p in right_ids]
    after = SFM_OCC_AT + SFM_OCC_LEN
    recover = next((i + 1 for i, n in enumerate(run["handCounts"][after:]) if n == 2), None)
    return {"occludeAt": SFM_OCC_AT + 1, "occludeLen": SFM_OCC_LEN,
            "rightTrackIds": right_ids, "rightSurvived": survived,
            "prunedRight": pruned_right, "recoverFrames": recover,
            "recoverLimit": SFM_OCC_RECOVER,
            "framesWith2": run["framesWith2"],
            "missesSeen": max([t["misses"] for r in recs
                               for t in r["diagnostics"]["alive"]] or [0]),
            "pass": (survived and not pruned_right and recover is not None
                     and recover <= SFM_OCC_RECOVER)}


# —— 握拳：把真实手图的五指折叠掉（只留掌 + 指节 + 横躺拇指），要求真引擎仍过闸门并输出 21 点 ——
def sfm_fist_image(base, kps, palm_w):
    """按 21 点把手指区域涂回背景色并画上指节 → 视觉上的握拳（不是凭空捏骨架）。"""
    import cv2

    h, w = base.shape[:2]
    pts = [(float(p[0]), float(p[1])) for p in kps]
    mcp_idx = [di.MCP[f] for f in ("index", "middle", "ring", "pinky")]
    palm_poly = np.array([pts[di.WRIST]] + [pts[i] for i in mcp_idx], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [palm_poly], 255)
    skin = np.median(base[mask > 0].reshape(-1, 3), axis=0)
    bg = np.median(base[:max(8, h // 20)].reshape(-1, 3), axis=0)
    skin_t = tuple(int(v) for v in skin)
    bg_t = tuple(int(v) for v in bg)
    out = np.array(base, copy=True)
    fingers = [(di.MCP[f], di.PIP[f], di.DIP[f], di.TIP[f])
               for f in ("index", "middle", "ring", "pinky")]
    thick = max(8, int(0.55 * palm_w))
    for mcp, pip, dip, tip in fingers:                     # 1) 先把手指整条涂掉
        chain = [pts[mcp], pts[pip], pts[dip], pts[tip]]
        for a, b in zip(chain, chain[1:]):
            cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), bg_t, thick,
                     lineType=cv2.LINE_AA)
    for mcp, pip, _dip, tip in fingers:                    # 2) 指节：MCP 外侧一小段圆头
        u = np.array(pts[pip]) - np.array(pts[mcp])
        u = u / max(1e-6, float(np.hypot(*u)))
        length = float(np.hypot(*(np.array(pts[tip]) - np.array(pts[mcp]))))
        c = np.array(pts[mcp]) + u * (SFM_FIST_KNUCKLE * length)
        cv2.line(out, (int(pts[mcp][0]), int(pts[mcp][1])), (int(c[0]), int(c[1])), skin_t,
                 max(6, int(0.62 * palm_w)), lineType=cv2.LINE_AA)
    thumb = [pts[1], pts[di.THUMB_MCP], pts[di.THUMB_IP], pts[di.THUMB_TIP]]
    for a, b in zip(thumb, thumb[1:]):                     # 3) 拇指折叠：涂掉后横躺到掌心
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), bg_t, thick,
                 lineType=cv2.LINE_AA)
    cross = np.array(pts[di.MCP["index"]]) * 0.45 + np.array(pts[di.MCP["pinky"]]) * 0.55
    cv2.line(out, (int(thumb[1][0]), int(thumb[1][1])), (int(cross[0]), int(cross[1])), skin_t,
             max(6, int(0.42 * palm_w)), lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(out, (3, 3), 0)


def sfm_fist_case(det, pose, thr, geom):
    """握拳用例：真实手图 → 折叠手指 → 三档成像各跑一次闸门，clean 档必须过闸门并输出 21 点。"""
    import cv2
    from PIL import Image

    base = htt.htt_load(htt.SINGLE)
    h, w = base.shape[:2]
    boxes = sorted([c["bbox"] for c in hd2.nms(det.detect(base, "sfmFistProbe")[0])
                    if c["score"] >= hd2.DET_SCORE_THR], key=lambda b: -hd2.box_area(b))
    box = boxes[0] if boxes else [0.30 * w, 0.15 * h, 0.70 * w, 0.85 * h]
    ref = htt.htt_pose_record(pose, base, box, thr, geom, pad=htt.CAND_PAD)
    kps = ref["kps21"]
    palm_w = float(np.hypot(kps[di.MCP["index"]][0] - kps[di.MCP["pinky"]][0],
                            kps[di.MCP["index"]][1] - kps[di.MCP["pinky"]][1]))
    fist = sfm_fist_image(base, kps, palm_w)
    os.makedirs(SFM_FIXTURE_DIR, exist_ok=True)
    for name, img in (("fist_occluded.png", fist), ("sfm_cond_clean.png", base),
                      ("sfm_cond_blur.png", sfm_apply(base, "blur")),
                      ("sfm_cond_dark.png", sfm_apply(base, "dark"))):
        Image.fromarray(img).save(os.path.join(SFM_FIXTURE_DIR, name))
    out = {"refOpen": {"kpsScoreMean": ref["kpsScoreMean"], "kpsStrong": ref["kpsStrong"],
                       "accepted": ref["accepted"], "box": [round(float(v), 1) for v in box]},
           "palmWidthPx": round(palm_w, 1), "tiers": {}}
    for cond in SFM_CONDITIONS:
        img = sfm_apply(fist, cond)
        rec = htt.htt_pose_record(pose, img, box, thr, geom, pad=htt.CAND_PAD)
        tracker = htt.HttTracker(det, pose, thr, geom)
        recs = [tracker.frame(img, "sfmFist_%s#%d" % (cond, i + 1)) for i in range(2)]
        out["tiers"][cond] = {
            "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
            "kpsStrong": rec["kpsStrong"], "points": len(rec["kps21"]),
            "accepted": bool(rec["accepted"]), "gate": rec["gate"],
            "hardRules": rec.get("hardRules"), "weakRules": rec.get("weakRules"),
            "dropReason": (rec["dropReason"] or "")[:160],
            "trackerHandCount": [r["handCount"] for r in recs],
            "trackerPoses": [r["posesUsed"] for r in recs]}
    out["pass"] = bool(out["tiers"]["clean"]["accepted"]
                       and out["tiers"]["clean"]["points"] == 21)
    out["fixture"] = os.path.relpath(os.path.join(SFM_FIXTURE_DIR, "fist_occluded.png"),
                                     ROOT).replace("\\", "/")
    out["blurKernels"] = list(SFM_BLUR_KERNELS)
    out["photo"] = {k: {"alpha": v[0], "beta": v[1]} for k, v in SFM_PHOTO.items()}
    return out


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


def sfm_pad_scale():
    """ROI 尺度口径的自证：正常帧严格 1.25，丢失期单调放大到 2.5（0.15/帧）。"""
    pads = [htt.htt_track_pad(m) for m in range(0, 14)]
    return {"pads": pads, "normalStrict": pads[0] == htt.TRACK_PAD == 1.25,
            "monotonic": all(b >= a for a, b in zip(pads, pads[1:])),
            "lostSlope": htt.LOST_PAD_SLOPE, "lostPadMax": htt.LOST_PAD_MAX,
            "candPad": htt.CAND_PAD, "bboxGrow": htt.BBOX_GROW,
            "pass": pads[0] == 1.25 and all(b > a for a, b in zip(pads[:9], pads[1:9]))
            and pads[-1] == htt.LOST_PAD_MAX and htt.BBOX_GROW == 1.0}


def sfm_main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "checks": {}, "cases": {},
           "design": {"trackPad": htt.TRACK_PAD, "lostPadMax": htt.LOST_PAD_MAX,
                      "lostPadSlope": htt.LOST_PAD_SLOPE,
                      "lostPadGrowFrames": htt.LOST_PAD_GROW_FRAMES,
                      "bboxGrow": htt.BBOX_GROW, "missKill": htt.MISS_KILL,
                      "lostFullDetectEvery": htt.LOST_FULL_DETECT_EVERY,
                      "rescuePoseReserve": htt.RESCUE_POSE_RESERVE,
                      "relocalizePad": htt.RELOCALIZE_PAD,
                      "poseCapFrame": htt.POSE_CAP_FRAME,
                      "candVerifyMax": htt.CAND_VERIFY_MAX,
                      "iouPreDedupe": htt.IOU_PREDEDUPE,
                      "candPad": htt.CAND_PAD,
                      "kf": {"stdWeightPosition": htt.KF_STD_WEIGHT_POSITION,
                             "stdWeightVelocity": htt.KF_STD_WEIGHT_VELOCITY,
                             "areaStdPosition": htt.KF_AREA_STD_POSITION,
                             "areaStdProject": htt.KF_AREA_STD_PROJECT,
                             "areaStdVelocity": htt.KF_AREA_STD_VELOCITY},
                      "thresholds": {"clean": SFM_MIN_CLEAN, "blurDark": SFM_MIN_DEGRADED,
                                     "posesMedianMax": SFM_POSES_MEDIAN_MAX,
                                     "totalMsMax": SFM_TOTAL_MS_MAX,
                                     "occlusionRecoverFrames": SFM_OCC_RECOVER,
                                     "occlusionAt": SFM_OCC_AT + 1,
                                     "occlusionLen": SFM_OCC_LEN,
                                     "blurKernels": list(SFM_BLUR_KERNELS),
                                     "blurDefault": SFM_BLUR_DEFAULT,
                                     "photo": {k: {"alpha": v[0], "beta": v[1]}
                                               for k, v in SFM_PHOTO.items()}}}}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        truth_path = os.path.join(ROOT, ".dev", htt.EDGES_TRUTH_NAME)
        res["runtime"] = {"detBackend": det.backend, "detError": det.error,
                          "gate": {"hardFloor": "kpsScoreMean ≥ %.2f（config weak_min_score）"
                                               % float(geom["weak_min_score"]),
                                   "kpsMeanMin": float(geom["weak_min_score"]),
                                   "detectMinInfoOnly": thr[0],
                                   "weakGeoScore": di.GATE_WEAK_GEO_SCORE,
                                   "weakBboxScore": di.GATE_WEAK_BBOX_SCORE,
                                   "weakChainRange": list(di.GATE_WEAK_CHAIN_RANGE)}}
        res["kfUnit"] = sfm_kf_unit()
        res["padScale"] = sfm_pad_scale()

        base1 = htt.htt_load(htt.SINGLE)
        base2 = htt.htt_load(htt.htt_fixture(htt.EDGES_NAME))
        blank2 = htt.htt_blank_hand(htt.htt_blank_hand(base2, "left"), "right")
        plans = {
            "static2_30": sfm_plan_static_two(base2),
            "fast60": sfm_plan_pan_single(det, base1, SFM_STEP_A),
            "fast100": sfm_plan_pan_single(det, base1, SFM_STEP_B),
            "two40": sfm_plan_pan_two(det, base2, truth_path, SFM_STEP_C),
        }
        for case, plan in plans.items():
            res["cases"][case] = {cond: sfm_case(det, pose, thr, geom, plan, cond)
                                  for cond in SFM_CONDITIONS}
        # 三档之外的两条历史用例只在 clean 档跑（口径与旧版一致，避免报告体积翻三倍）
        var = sfm_case(det, pose, thr, geom, sfm_plan_variable(det, base1), "clean")
        var.update({"steps": SFM_STEPS_VARIABLE, "pass": None})     # 无硬性线，只报数字
        res["cases"]["variableSpeed"] = {"clean": var}
        occ = sfm_plan_occlusion(base2, blank2)
        occ_tracker = htt.HttTracker(det, pose, thr, geom)
        occ_tracker.frame(base2, "sfmOccWarm")
        occ_recs = [occ_tracker.frame(im, tag) for im, tag in zip(occ["imgs"], occ["tags"])]
        occ_judge = sfm_occlusion_case(occ, {"recs": occ_recs,
                                             "handCounts": [r["handCount"] for r in occ_recs],
                                             "framesWith2": sum(1 for r in occ_recs
                                                                if r["handCount"] == 2),
                                             "prunedIds": sorted({p["id"] for r in occ_recs
                                                                  for p in r["diagnostics"]["pruned"]})})
        occ_judge.update({"cond": "clean", "posesMedian": sfm_median([r["posesUsed"]
                                                                    for r in occ_recs]),
                          "medianTotalMs": sfm_median([r["total_ms"] for r in occ_recs])})
        res["cases"]["occlusion10f"] = {"clean": occ_judge}
        res["cases"]["fist"] = sfm_fist_case(det, pose, thr, geom)

        # —— 验收汇总 ——
        checks = {"kf_unit": bool(res["kfUnit"]["pass"]),
                  "pad_scale_single_125": bool(res["padScale"]["pass"]),
                  "occlusion10f_survive_recover": bool(occ_judge["pass"]),
                  "fist_gate_clean": bool(res["cases"]["fist"]["pass"]),
                  "no_fake_hand_clean": all(res["cases"][c]["clean"]["framesWith2"] == 0
                                            for c in ("fast60", "fast100")),
                  "pose_cap_respected": all(res["cases"][c][cond]["posesMax"]
                                            <= htt.POSE_CAP_FRAME + htt.RESCUE_POSE_RESERVE + 2
                                            for c in plans for cond in SFM_CONDITIONS)}
        for case in plans:
            for cond in SFM_CONDITIONS:
                item = res["cases"][case][cond]
                checks["%s_%s_%d" % (cond, case, item["need"])] = bool(item["pass"])
        var_ok = (var["stepStats"]["firstHalf"]["median"] == 20
                  and var["stepStats"]["secondHalf"]["median"] == 80)
        checks["harness_step_variable"] = bool(var_ok)
        for case, step in (("fast60", SFM_STEP_A), ("fast100", SFM_STEP_B), ("two40", SFM_STEP_C)):
            checks["harness_step_%s" % case] = res["cases"][case]["clean"]["stepStats"]["median"] == step
        all_runs = [res["cases"][c][cond] for c in plans for cond in SFM_CONDITIONS]
        poses_med = max([r["posesMedian"] or 0 for r in all_runs] or [0])
        total_med = max([r["medianTotalMs"] or 0 for r in all_runs] or [0.0])
        checks["poses_per_frame_median_le_%d" % SFM_POSES_MEDIAN_MAX] = poses_med <= SFM_POSES_MEDIAN_MAX
        checks["total_ms_le_%g" % SFM_TOTAL_MS_MAX] = total_med <= SFM_TOTAL_MS_MAX
        res["checks"] = checks
        res["budget"] = {"posesMedianWorst": poses_med, "totalMsWorst": total_med,
                         "poseCapFrame": htt.POSE_CAP_FRAME,
                         "dedupePrePose": {c: {cond: res["cases"][c][cond]["dedupePrePose"]
                                               for cond in SFM_CONDITIONS} for c in plans},
                         "dedupePost": {c: {cond: res["cases"][c][cond]["dedupePost"]
                                            for cond in SFM_CONDITIONS} for c in plans}}
        res["ok"] = all(bool(v) for v in res["checks"].values())
        res["summary"] = {case: {cond: {"got": res["cases"][case][cond]["got"],
                                        "want": res["cases"][case][cond]["want"],
                                        "need": res["cases"][case][cond]["need"],
                                        "frames": res["cases"][case][cond]["frames"],
                                        "posesMedian": res["cases"][case][cond]["posesMedian"],
                                        "medianTotalMs": res["cases"][case][cond]["medianTotalMs"],
                                        "framesWith0": res["cases"][case][cond]["framesWith0"]}
                                  for cond in SFM_CONDITIONS}
                          for case in plans}
        res["summary"]["fist"] = {"clean": res["cases"]["fist"]["tiers"]["clean"],
                                  "blur": res["cases"]["fist"]["tiers"]["blur"],
                                  "dark": res["cases"]["fist"]["tiers"]["dark"]}
        res["summary"]["occlusion10f"] = {"recoverFrames": occ_judge["recoverFrames"],
                                          "survived": occ_judge["rightSurvived"],
                                          "missesSeen": occ_judge["missesSeen"]}
        res["summary"]["variableSpeed"] = {"framesWith1": var["framesWith1"],
                                           "first30": var.get("framesWith1First30"),
                                           "last30": var.get("framesWith1Last30")}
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
           "tiers": {case: {cond: {k: res["cases"][case][cond].get(k) for k in
                                   ("frames", "got", "want", "need", "posesMedian",
                                    "medianTotalMs")}
                            for cond in SFM_CONDITIONS}
                     for case in ("static2_30", "fast60", "fast100", "two40")
                     if case in res.get("cases")},
           "fist": (res.get("cases") or {}).get("fist", {}).get("tiers"),
           "budget": res.get("budget"), "padScale": res.get("padScale"),
           "design": res.get("design"),
           "report": os.path.relpath(SFM_REPORT, ROOT).replace("\\", "/")}
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(sfm_main())
