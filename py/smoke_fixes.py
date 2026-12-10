"""修复自检（py_run target=.venv-trt path=py/smoke_fixes.py，末行单行 JSON）：逐条验用户报的真 Bug。

a1 缓存判断：只含 rtmdet_hand.onnx 的临时目录必须判 end2end.onnx「未缓存」（fetch_model.cache_state /
   detect_image.keypoint_cached / ensure_model(download=False) 三个真实入口，不重写逻辑），并做正反对照
   （写成确切文件名 → 命中；0 字节 → 仍算未命中）。
a3 diagnostics 契约：跑一次 hand_detect_two.run()，把 rec 喂给 camera_two_hand_check.cthc_frame_record，
   不再 KeyError，且 diagnostics.tracks / pruned 都是空列表。
a5 录制记录 poses（真机 P0 KeyError: 'poses'）：track/detect 两种真实 rec 都过 cthc_frame_record 不抛异常、
   取出的 poses 与 rec["posesUsed"] 一致、每个窗口条目都带 poses；畸形 rec（窗口缺 poses 键且无 posesUsed）
   走 .get 兜底求和（缺键按 0 计），而修复前的 get() 默认值写法在同一 rec 上抛 KeyError: 'poses'。
a6 多帧合成序列（不开摄像头）：逐帧 track/detect 各跑一次再 cthc_frame_record，模拟 cthc_run 采集循环，
   末了跑 cthc_windows_used / cthc_count / cthc_drop_reasons / cthc_key 等汇总不得崩。
b5 僵尸 track：track 本帧 pose 刚失败、misses 恰好到 MISS_KILL，检测器在同一位置给出候选 → 候选举
   必须不被关联吞掉，本帧能建出新 track。
b6 槽位占用：1 个健康 track + 1 个重复大框候选 + 1 只真第二只手 → 最终接受 2 只，重复框走 dedupe_post。
b7 计数与计时：posesUsed>0 时 pose_ms>0（旧版纯候检验证的帧 pose_ms=0.0）；counters["dedupePost"] 非零。
c1 弱证据读配置：py/config.json 的 min_tip_spread 真正生效（旧版硬编码 GATE_WEAK_TIP_SPREAD 常量）：
   kpsScoreMean=0.40(<0.45 走弱证据) + tipSpreadOverPalm=0.30，阈值 0.35 → DROP、0.20 → PASS；
   再用无覆盖的判定证明默认吃的是 config 的 0.25（0.24 越界 → DROP）。
c2 色域：di.di_rgb_to_bgr 把 RGB(200,100,50) 换成 BGR(50,100,200)（旧版把 PIL 的 RGB 直接喂 rtmlib），
   并与 cv2.cvtColor 交叉核对；源码级确认 run_rtmlib 的调用点已换色域。
c3 dtype：trt_backend._np_dtype 覆盖 float32/float16/int32/int64/uint8/int8/bool（含 DataType.* 写法），
   未知类型抛 TRTUnsupportedDtype（旧版 INT64 静默回落 float32 → 显存只分配一半）。
c4 输出顺序：TRTSession.run(output_names) 按请求顺序返回、未知名字/数量不符抛 ValueError（假 session，无 GPU）。
c5 手性分数门槛（v1.1 统计口径）：5 点全压 0.10 → unknown/conf 0.0 且原因写明均值判据；3 点压 0.08
   （均值仍达标、点数不达标）→ unknown 且原因写明点数判据；参数放行后可恢复；夹具单帧与纯几何逐字段一致。
c6 手性时序票决语义（纯函数）：多数票口径、新建 track 首帧直接采用、连续 7 帧无多数才 unknown。
d1 去重吞手（T1）：低照度伪大框（100% 包含真手、pose 被闸门拒）+ 内部真手小框（pose 过闸门）→ 真手必须
   进 pose 并 spawn，不得落入 dedupe_pre_pose；失败候选只吸收 IoU ≥0.70 且尺寸相近的完全重合框。
d2 跨手误锚（T2）：Track A 丢失（misses=2）、Track B 健康且在 A 的 3.0× 救援窗内 → 救援候选走
   dedupe_reloc 跳过、A 不被锚到 B、当帧 handCount=1；检测之后的补跑去重同帧摘掉重合 track。
d3 KF 正值保护（T3）：h=100、vheight=-15 连续外推 30 次 → height/aspect 保持正值、bbox 不退化。
d4 去重传递性（T4）：C 同时与 A、B 冲突且最可信 → kept 只留 C，任意两项无 htt_conflict。
e1 票决平票（T5）：["left","right"] 与 ["right","left"] → unknown/stable=False（旧口径按循环顺序偏向 left）；
   ["left","left","right"] → left、["right","right","left"] → right；单帧 ["left"]/["right"] 仍立即生效。
e2 手性小夹角置信度（T6）：sinTheta≈0.05 < SIN_GATE 0.15 → label unknown 且 confidence 恰为 0.0
   （旧口径保留 0.45）；同一构造下 |sinTheta| 过门的对照帧仍是 left/right 且置信度 > 0。
e3 闸门口径唯一（T7）：overrides kps_mean_min_spawn=0.25 下，hand_detect_two.hand_record 与
   hand_track_two.htt_pose_record_kps 的 accepted/gate 逐字段一致（旧口径 0.30 常数会让两者打架）；
   detect_image.gate_rules 不再产出 bboxScore 弱规则（死规则已删），_reason 不再拼第二套地板文本。
f1 会话释放（T8）：camera_two_hand_check.cthc_release 关掉 engine/det/pose 三条链、ORT 无 close() 不算
   失败、close 抛异常不外泄；cthc_run 的 finally 里同时 cap.release() 与 cthc_release(...)；批量子会话
   前向异常回落时先 close 旧 batch_pose 再丢引用（旧版只丢引用，显存等 GC）。
f2 TRT run 契约（T8）：feed 键名错 / 输出名错都必须在**前向之前**抛 ValueError（假 session 计数前向次数，
   并与修复前的「先 forward 再校验」同形实现 A/B：旧版两次都白跑一次前向）。
f3 前向末段同步（T8）：_PERF_ON 关闭时 forward() 不再补 cudaDeviceSynchronize（假 cuda 计数：关=0、开=2），
   PERF_ON 打开时分段计时（h2d/exec/d2h/sync）照旧可用。
f4 rot_tile 方向（T9）：纯黑底 + 非对称白矩形 rotate +20° 后，回算真值框与实际非零像素包围盒最大边差
   ≤2px；同时给出修复前（a=+angle）的偏差做 A/B（必须 >5px，证明该用例能证伪）。
f5 诊断计数（T10）：①full 窗口只记全帧检测耗时（5ms），帧级 det_ms 才是总耗时（5+3=8ms），旧口径把
   救援耗时重复记进 full（=8ms）；②送 pose 前命中 taken 预去重（reason=gate）时 dedupeKeepReason 记一笔
   gate（计数器与 full 窗口两侧都验）；③丢失 track 的低置信冻结分支不喂 KF → 不计 reactivate（旧口径
   把它也算成重捕获），高置信恢复正常计数。
f6 文档同步（T11）：README / cthc_notes / 模块 docstring 的 MISS_KILL=30、8 维 KF + 局部救援、去重可信度序
   gate > kps > det > area、track pad 1.25 与 hand_track_two 常量逐项一致；README 已知限制含「每 60 帧约
   1 帧假手」那条（no_fake_hand_clean 保持红色不算回归）。
临时目录落 .dev/smoke_fixes/（不入库），跑完删除；不碰 py/models、py/engines、py/config.json。
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import camera_two_hand_check as cthc                     # noqa: E402
import detect_image as di                                # noqa: E402
import fetch_model as fm                                 # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
import handedness as hn                                  # noqa: E402
import trt_backend as tb                                 # noqa: E402
from trt_backend import trt_register_dll                  # noqa: E402

SFX_DEV = os.path.join(ROOT, ".dev", "smoke_fixes")


class SfxFirstPoseFails:
    """真 pose 的包装：本帧第一次 infer 返回退化关键点（用一次必然失败的 pose 把 track 推到 MISS_KILL），
    之后的调用全部走真引擎。僵尸 track 的定义前提就是「本帧 pose 没过闸门」。"""

    def __init__(self, real):
        self.real, self.calls = real, 0

    def infer(self, crop):
        self.calls += 1
        if self.calls == 1:
            return np.zeros((21, 3), dtype="float32")
        return self.real.infer(crop)


def sfx_rel(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def sfx_case_cache():
    """a1：缓存按键确切文件名判断。"""
    tmp = os.path.join(SFX_DEV, "models")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    det_only = os.path.join(tmp, "rtmdet_hand.onnx")
    with open(det_only, "wb") as fh:                     # 只放检测模型（clone 后先跑 hand_det_fetch 的样子）
        fh.write(b"\0" * 64)
    fm_miss, di_miss = fm.cache_state(tmp), di.keypoint_cached(tmp)
    info = di.ensure_model(models_dir=tmp, download=False)   # 真实入口：不能把 rtmdet_hand.onnx 当关键点模型
    hit_path = os.path.join(tmp, di.KEYPOINT_ONNX_NAME)
    with open(hit_path, "wb") as fh:                     # 正向对照：确切文件名在 → 必须命中
        fh.write(b"\0" * 64)
    fm_hit, di_hit = fm.cache_state(tmp), di.keypoint_cached(tmp)
    with open(hit_path, "wb") as fh:                     # 反向对照：0 字节不算缓存
        pass
    fm_zero, di_zero = fm.cache_state(tmp), di.keypoint_cached(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"dir": sfx_rel(det_only), "otherOnnx": fm_miss["otherOnnx"],
            "fetchModelCached": fm_miss["cached"], "detectImageCached": di_miss["cached"],
            "ensureModelCached": info["cached"], "ensureModelOnnx": info["onnx"],
            "ensureModelSkipped": info.get("skipped"), "hitPositive": fm_hit["cached"] and di_hit["cached"],
            "zeroByteMiss": not (fm_zero["cached"] or di_zero["cached"]),
            "pass": (not fm_miss["cached"] and not di_miss["cached"] and not info["cached"]
                     and info["onnx"] is None and fm_hit["cached"] and di_hit["cached"]
                     and not fm_zero["cached"] and not di_zero["cached"])}


def sfx_case_diag(det, pose, thr, geom, img):
    """a3：detect 模式 diagnostics 契约 + camera 记录函数不再 KeyError（含修复前 rec 的 A/B）。"""
    rec = hd2.run(det, pose, img, "sfxDetect", thr, geom)
    diag = rec["diagnostics"]
    fr = cthc.cthc_frame_record(rec, 1)                  # 旧版这里 KeyError: 'tracks'
    # 修复前 detect 模式的 diagnostics 只有 windows / windowOverlap：旧调用方无条件读这两个键 → KeyError
    legacy_rec = dict(rec, diagnostics={k: diag[k] for k in ("windows", "windowOverlap")})
    strict_before = {}
    for key in ("tracks", "pruned"):
        try:
            legacy_rec["diagnostics"][key]
        except KeyError as exc:
            strict_before[key] = "KeyError: %s" % exc
    legacy_call = "ok"
    try:                                                 # 修复后的记录函数对同形旧 rec 也不炸（防御 .get()）
        cthc.cthc_frame_record(legacy_rec, 1)
    except Exception as exc:                             # noqa: BLE001 - 原文上报
        legacy_call = "%s: %s" % (type(exc).__name__, exc)
    return {"handCount": rec["handCount"], "diagKeys": sorted(diag),
            "tracks": diag.get("tracks"), "pruned": diag.get("pruned"),
            "strictReadBefore": strict_before, "recordLegacyRec": legacy_call,
            "recordedTrackMisses": fr["track_misses"], "recordedPruned": fr["pruned"],
            "recordedTrackCount": fr["track_count"], "recordedPoses": fr["poses"],
            "pass": (diag.get("tracks") == [] and diag.get("pruned") == []
                     and fr["track_misses"] == [] and fr["pruned"] == []
                     and strict_before == {"tracks": "KeyError: 'tracks'",
                                           "pruned": "KeyError: 'pruned'"}
                     and legacy_call == "ok")}


def sfx_track(cid, box, rec):
    return {"id": cid, "bbox": [float(v) for v in box], "hits": 1, "misses": htt.MISS_KILL - 1,
            "kps21": rec["kps21"], "kpsStrong": rec["kpsStrong"],
            "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
            "handedness": rec["handedness"], "source": "detect", "detScore": 0.9,
            "pose_ms": rec["pose_ms"], "bornAt": 0}


def sfx_no_relocalize(fn):
    """在关掉局部重定位的口径下调用 fn()。

    stub 检测器是坐标盲的（把 crop 坐标当原图坐标返回），局部重定位会把候选映射到错误位置——那不是
    b5 要验的「僵尸 track 关联」语义。局部重定位本身由 hand_track_two 的 pan/reloc 用例覆盖。
    """
    saved = htt.RELOCALIZE
    htt.RELOCALIZE = False
    try:
        return fn()
    finally:
        htt.RELOCALIZE = saved


def sfx_case_zombie(pose, thr, geom, img, box):
    """b5：misses 恰好到 MISS_KILL 的僵尸 track 不许吞掉同位置候选（同场景跑修复前/后两遍做 A/B）。"""
    def run(linkable):
        det = htt.htt_stub_det([box], [0.9])
        tracker = htt.HttTracker(det, SfxFirstPoseFails(pose), thr, geom)
        tracker.tracks = [sfx_track(1, box, htt.htt_pose_record(pose, img, box, thr, geom))]
        tracker.next_id = 2
        tracker.last_detect = -(10 ** 6)                 # 保证本帧一定触发检测
        rec = sfx_no_relocalize(lambda: tracker.frame(img, "sfxZombie"))
        cands = [c for win in rec["diagnostics"]["windows"] for c in win["cands"]]
        linked = [c for c in cands if c.get("stage") == "linked"]
        return {"handCount": rec["handCount"], "trackCount": rec["trackCount"],
                "linkedCount": len(linked), "spawnOk": tracker.counters["spawnOk"],
                "pruned": [p["id"] for p in rec["diagnostics"]["pruned"]],
                "candStages": [[round(float(c["score"]), 3), c.get("stage"),
                                (c.get("dropReason") or "")[:60]] for c in cands]}

    saved = htt.htt_track_linkable
    try:
        htt.htt_track_linkable = lambda tr: True          # 修复前：僵尸也参与 IoU 关联
        before = run(True)
    finally:
        htt.htt_track_linkable = saved
    after = run(True)
    return {"iouCandZombie": round(htt.htt_iou(box, box), 3),
            "zombieMissesBefore": htt.MISS_KILL - 1, "before": before, "after": after,
            "pass": (before["handCount"] == 0 and before["linkedCount"] == 1
                     and after["handCount"] == 1 and after["trackCount"] == 1
                     and after["linkedCount"] == 0 and after["spawnOk"] == 1)}


def sfx_grow(box, k):
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    hw, hh = (box[2] - box[0]) * k / 2.0, (box[3] - box[1]) * k / 2.0
    return [round(cx - hw, 2), round(cy - hh, 2), round(cx + hw, 2), round(cy + hh, 2)]


def sfx_dup_candidates(box):
    """「同一只手的手+手臂大框」候选：与 track bbox 的 IoU < IOU_LINK（不会被 IoU 关联吞掉），
    但 21 点会落在同一只手上（21 点包围盒判据冲突）——正是真机上重复占槽位的那类框。"""
    x0, y0, x1, y1 = [float(v) for v in box]
    w, h = x1 - x0, y1 - y0
    return [("grow1.83", sfx_grow(box, 1.83)), ("grow2.10", sfx_grow(box, 2.10)),
            ("grow1.60", sfx_grow(box, 1.60)),
            ("tallDown", [round(x0, 2), round(y0, 2), round(x1, 2), round(y0 + 3.4 * h, 2)]),
            ("tallUp", [round(x0, 2), round(y0 - 2.4 * h, 2), round(x1, 2), round(y1, 2)]),
            ("wide", [round(x0 - 1.2 * w, 2), round(y0, 2), round(x1 + 1.2 * w, 2), round(y1, 2)])]


def sfx_pick_dup(pose, thr, geom, img, track_bbox, track_kps):
    """按固定顺序挑一个「不关联 + pose 能过闸门 + 21 点判据与已有手冲突」的重复框（真实 pose 验证）。"""
    h, w = img.shape[:2]
    cand_geom = dict(geom, min_area_ratio=htt.PREGATE_MIN_AREA)
    tried = []
    for name, box in sfx_dup_candidates(track_bbox):
        iou = round(htt.htt_iou(box, track_bbox), 3)
        pre = htt.htt_pregate(box, w, h, geom)
        rec = None if pre else htt.htt_pose_record(pose, img, box, thr, cand_geom)
        why = None
        if rec is not None:
            why = htt.htt_conflict(htt.htt_kps_bbox(rec["kps21"], w, h), track_kps)
        tried.append({"name": name, "bbox": box, "iouTrack": iou, "pregate": pre,
                      "poseAccepted": None if rec is None else rec["accepted"],
                      "kpsConflict": why})
        if iou < htt.IOU_LINK and rec is not None and rec["accepted"] and why:
            return box, tried
    return None, tried


def sfx_case_slots(pose, thr, geom, img, big_box, small_box):
    """b6：重复大框候选不许占满槽位（真第二只手必须进 pose 并被接受）；同场景跑修复前/后 A/B。"""
    def run():
        tracker = htt.HttTracker(htt.htt_stub_det([big_box], [0.9]), pose, thr, geom)
        tracker.frame(img, "sfxSlotSeed")                # 先建 1 个健康 track（真 pose）
        track = tracker.tracks[0]
        w, h = img.shape[1], img.shape[0]
        dup, tried = sfx_pick_dup(pose, thr, geom, img, track["bbox"],
                                  htt.htt_kps_bbox(track["kps21"], w, h))
        if dup is None:
            return {"dupPick": tried, "handCount": None, "trackCount": None}
        tracker.det = htt.htt_stub_det([dup, small_box], [0.92, 0.88])
        tracker.last_detect = -(10 ** 6)
        rec = tracker.frame(img, "sfxSlotTwo")
        cands = [c for win in rec["diagnostics"]["windows"] for c in win["cands"]]
        return {"dupBbox": dup, "dupPick": tried, "handCount": rec["handCount"],
                "trackCount": rec["trackCount"], "spawnOk": tracker.counters["spawnOk"],
                "spawnRejected": dict(tracker.counters["spawnRejected"]),
                "countersDedupePost": tracker.counters["dedupePost"],
                "candStages": [[round(float(c["score"]), 3), c.get("stage"),
                                (c.get("dropReason") or "")[:70]] for c in cands]}

    after = run()
    saved = htt.htt_occupied_slots
    try:
        htt.htt_occupied_slots = htt.htt_occupied_legacy    # 修复前：已 accepted 的重复框也占槽位
        before = run()
    finally:
        htt.htt_occupied_slots = saved
    return {"dupArea": round(hd2.box_area(after.get("dupBbox") or [0, 0, 0, 0]), 1),
            "smallArea": round(hd2.box_area(small_box), 1),
            "before": before, "after": after,
            "pass": (before["handCount"] == 1 and "full" in (before["spawnRejected"] or {})
                     and after["handCount"] == 2 and after["trackCount"] == 2
                     and after["countersDedupePost"] >= 1
                     and not after["spawnRejected"].get("full"))}


def sfx_case_stats(pose, thr, geom, img, box):
    """b7：纯候检验证的帧（首帧无 track）pose_ms 必须 > 0；旧口径只累加 track pose → 0.0。"""
    tracker = htt.HttTracker(htt.htt_stub_det([box], [0.9]), pose, thr, geom)
    rec = tracker.frame(img, "sfxStatsDetectOnly")
    legacy_ms = round(sum((d.get("pose_ms") or 0.0) for d in rec["diagnostics"]["tracks"]), 3)
    return {"posesUsed": rec["posesUsed"], "posesTrack": rec["posesTrack"],
            "pose_ms": rec["pose_ms"], "legacyPoseMs": legacy_ms, "detectRan": rec["detectRan"],
            "spawnOk": tracker.counters["spawnOk"],
            "pass": (rec["posesUsed"] > 0 and rec["posesTrack"] == 0 and rec["pose_ms"] > 0
                     and legacy_ms == 0 and tracker.counters["spawnOk"] == 1)}


def sfx_case_paths():
    """a4：夹具解析指向仓库内文件；缺夹具抛带路径的 RuntimeError（不是 FileNotFoundError）；
    .dev 写盘前建目录（源码级检查：两个写盘点各自 makedirs 自己的目录）。"""
    import inspect

    repo = sfx_rel(htt.htt_fixture(htt.EDGES_NAME))

    def err_of(fn):
        try:
            fn()
        except RuntimeError as exc:
            return "RuntimeError: " + str(exc)[:150]
        except Exception as exc:                         # noqa: BLE001 - 类型必须如实上报
            return "%s: %s" % (type(exc).__name__, exc)
        return None

    missing = err_of(lambda: htt.htt_fixture("no_such_fixture.png", dev=True))
    truth = err_of(lambda: htt.htt_blank_hand(np.zeros((8, 8, 3), "uint8"), "right",
                                             truth_path=os.path.join(SFX_DEV, "missing_truth.json")))
    src_track = inspect.getsource(htt.main)
    src_cam = inspect.getsource(cthc.cthc_run)
    return {"edges": repo, "missingFixture": missing, "missingTruth": truth,
            "trackReportMakedirs": "os.makedirs(os.path.dirname(REPORT)" in src_track,
            "cameraReportMakedirs": "os.makedirs(os.path.dirname(CTHC_REPORT)" in src_cam,
            "pass": (repo == "py/fixtures/" + htt.EDGES_NAME
                     and (missing or "").startswith("RuntimeError: 夹具缺失")
                     and (truth or "").startswith("RuntimeError: 夹具真值缺失")
                     and "os.makedirs(os.path.dirname(REPORT)" in src_track
                     and "os.makedirs(os.path.dirname(CTHC_REPORT)" in src_cam)}


def sfx_case_gate_cfg():
    """c1：弱证据分支真读 config 的 min_tip_spread；覆盖只走 overrides，不动 py/config.json 文件。"""
    geom = di.gate_config()
    m = {"bbox": [0.0, 0.0, 200.0, 200.0], "bboxScore": 0.50, "kpsScoreMean": 0.40,
         "kpsScoreMin": 0.50, "kpsInsideMargin": True, "kpsOutMarginIdx": [],
         "areaOverFrame": 0.10, "chainOverPalm": 0.80, "tipSpreadOverPalm": 0.30}

    def verdict(tip=None, spread=None):
        mm = dict(m, tipSpreadOverPalm=spread) if spread is not None else dict(m)
        ov = None if tip is None else {"min_tip_spread": tip}
        v = di.gate_verdict(mm, 0.485, 0.30, overrides=ov)
        return {"threshold": tip if tip is not None else geom["min_tip_spread"],
                "spread": mm["tipSpreadOverPalm"], "drop": bool(v["drop"]),
                "weak": bool(v["weak"]), "weakRules": list(v["weakRules"]),
                "detail": v["bad"]}

    strict, loose = verdict(0.35), verdict(0.20)          # 同一组指标，只换阈值
    by_file = verdict(spread=0.30)                        # 无覆盖 → 吃 config（0.25）
    by_file_edge = verdict(spread=0.24)                   # 恰好低于 config 值 → 必须 DROP
    return {"configValue": geom["min_tip_spread"], "metrics": {"kpsScoreMean": 0.40,
            "tipSpreadOverPalm": 0.30}, "strict_0_35": strict, "loose_0_20": loose,
            "default_0_25_spread0_30": by_file, "default_0_25_spread0_24": by_file_edge,
            "pass": (geom["min_tip_spread"] == 0.25
                     and strict["drop"] and strict["weakRules"] == ["tipSpreadOverPalm"]
                     and not loose["drop"] and loose["weakRules"] == []
                     and not by_file["drop"] and by_file_edge["drop"]
                     and by_file_edge["weakRules"] == ["tipSpreadOverPalm"]
                     and "0.35" in " ".join(strict["detail"])
                     and "0.25" in " ".join(by_file_edge["detail"]))}


def sfx_case_rgb_bgr():
    """c2：PIL 读出的 RGB → rtmlib 期望的 BGR（旧版把 RGB 直接当 BGR 送进 run_rtmlib）。"""
    import inspect

    solid = np.dstack([np.full((4, 4), 200, "uint8"), np.full((4, 4), 100, "uint8"),
                       np.full((4, 4), 50, "uint8")])     # RGB 纯色：R=200 G=100 B=50
    bgr = di.di_rgb_to_bgr(solid)
    import cv2

    cv2_bgr = cv2.cvtColor(solid, cv2.COLOR_RGB2BGR)
    gray = di.di_rgb_to_bgr(np.full((3, 3), 7, dtype="uint8"))
    src = inspect.getsource(di.main)
    return {"rgbPixel": [int(v) for v in solid[0, 0]], "bgrPixel": [int(v) for v in bgr[0, 0]],
            "cv2Pixel": [int(v) for v in cv2_bgr[0, 0]],
            "dtype": str(bgr.dtype), "shape": list(bgr.shape), "grayShape": list(gray.shape),
            "callsiteConverts": "run_rtmlib(di_rgb_to_bgr(img))" in src,
            "pass": ([int(v) for v in bgr[0, 0]] == [50, 100, 200]
                     and np.array_equal(bgr, cv2_bgr) and str(bgr.dtype) == "uint8"
                     and list(gray.shape) == [3, 3, 3]
                     and "run_rtmlib(di_rgb_to_bgr(img))" in src)}


def sfx_case_dtype():
    """c3：_np_dtype 覆盖 TRT 全部常见 dtype；未知类型必须抛异常（旧版回落 float32）。"""
    cases = [("float32", 4), ("DataType.FLOAT", 4), ("np.float32", 4),
             ("float16", 2), ("DataType.HALF", 2), ("half", 2),
             ("int8", 1), ("int32", 4), ("DataType.INT32", 4),
             ("int64", 8), ("DataType.INT64", 8), ("uint8", 1), ("DataType.UINT8", 1),
             ("bool", 1), ("DataType.BOOL", 1)]
    rows, bad = [], []
    for name, want in cases:
        got_name = tb._np_dtype(name)
        got = int(np.dtype(got_name).itemsize)
        rows.append({"dtype": name, "np": got_name, "bytes": got, "want": want})
        if got != want:
            bad.append(name)
    unknown = {}
    for name in ("float64", "bfloat16", "DataType.LOL"):
        try:
            tb._np_dtype(name)
            unknown[name] = None
        except tb.TRTUnsupportedDtype as exc:
            unknown[name] = "TRTUnsupportedDtype: " + str(exc)[:70]
        except Exception as exc:                         # noqa: BLE001 - 类型必须如实上报
            unknown[name] = "%s: %s" % (type(exc).__name__, exc)
    return {"rows": rows, "unknown": unknown, "badBytes": bad,
            "pass": (not bad and rows[9]["bytes"] == 8
                     and all(str(v).startswith("TRTUnsupportedDtype") for v in unknown.values()))}


def sfx_case_out_order():
    """c4：run(output_names) 按请求顺序返回；未知名字/数量不符抛 ValueError（假 session，无 GPU 前向）。"""
    held = object.__new__(tb.TRTSession)
    held.engine_path, held._closed = "<fake>", False
    inp = {"name": "input", "dtype": "float32", "count": 2}
    x, y = {"name": "simcc_x"}, {"name": "simcc_y"}
    held.inp, held.outs = inp, [x, y]
    held.input_name = "input"
    held.by_name = {"input": inp, "simcc_x": x, "simcc_y": y}
    held.output_names = ["simcc_x", "simcc_y"]
    held.forward = lambda tensor: [np.full((1, 2), 1.0, "float32"),
                                   np.full((1, 2), 2.0, "float32")]
    feed = {"input": np.zeros((2,), "float32")}

    def call(names):
        try:
            return [round(float(o.ravel()[0]), 3) for o in held.run(names, feed)], None
        except Exception as exc:                         # noqa: BLE001 - 原文上报
            return None, "%s: %s" % (type(exc).__name__, str(exc)[:90])

    order, order_err = call(["simcc_y", "simcc_x"])
    base, base_err = call(None)
    unknown, unknown_err = call(["simcc_x", "nope"])
    short, short_err = call(["simcc_x"])
    as_input, as_input_err = call(["input", "simcc_y"])
    return {"requestedYx": order, "defaultNone": base, "unknownName": [unknown, unknown_err],
            "countMismatch": [short, short_err], "inputAsOutput": [as_input, as_input_err],
            "pass": (order == [2.0, 1.0] and order_err is None
                     and base == [1.0, 2.0] and base_err is None
                     and unknown is None and (unknown_err or "").startswith("ValueError")
                     and short is None and (short_err or "").startswith("ValueError")
                     and as_input is None and (as_input_err or "").startswith("ValueError"))}


def sfx_case_handedness(pose, thr, geom, img, box):
    """c5：手性判据分数门槛（v1.1 统计口径）——均值/点数两条判据各自拦人，夹具单帧不改标签。

    旧口径「5 点最小值 ≥0.30」在慢速移动时把正常手判成 unknown（个别指根分数掉到 0.30 以下），
    改成「5 点均值 ≥0.20 且至少 4 点 ≥0.12」：这里同时验两条判据各自能拦住退化分数、能被参数放行、
    以及夹具单帧上与纯几何结果逐字段一致（门槛不触发时不允许改变任何字段）。
    """
    # 输入是**检测候选框**：生产路径里候选验证恒走 CAND_PAD(1.6)，这里显式传 pad 让本用例只测手性判据，
    # 不受跟踪 crop 口径（TRACK_PAD 1.3→1.25 跟随 mmpose 官方 padding）变化影响。
    rec = htt.htt_pose_record(pose, img, box, thr, dict(geom, min_area_ratio=htt.PREGATE_MIN_AREA),
                              pad=htt.CAND_PAD)
    pts = [list(p) for p in rec["kps21"]]
    geo = hn.hn_geometry(pts)                                # 纯几何：分数门槛完全不参与
    gated = hn.hn_compute_handedness(pts)                    # 现行口径
    low = [list(p) for p in pts]
    for i in hn.CAST_POINTS:                                 # 5 点全压到 0.10 → 均值与点数都不达标
        low[i][2] = 0.10
    low_res = hn.hn_compute_handedness(low)
    few = [list(p) for p in pts]
    for i in hn.CAST_POINTS[:3]:                             # 3 点压到 0.11 → 均值仍达标、点数不达标
        few[i][2] = 0.11
    few_res = hn.hn_compute_handedness(few)
    lowered = hn.hn_compute_handedness(few, mean_min=0.05, point_min=0.01, count_min=1)
    params = hn.hn_cast_params()
    pick = ("label", "confidence", "reason", "castMean", "lowCastPoints", "castPass")

    def cut(d):
        return {k: d.get(k) for k in pick}

    return {"castScores": gated.get("castScores"), "castParams": params,
            "geometry": cut(geo), "gated": cut(gated), "allLow_0_10": cut(low_res),
            "threeLow_0_08": cut(few_res), "threeLow_overridden": cut(lowered),
            "poseAccepted": rec["accepted"], "kpsScoreMean": rec["kpsScoreMean"],
            "configMatch": (params["mean_min"] == 0.20 and params["point_min"] == 0.12
                            and params["count_min"] == 4),
            "pass": (geo["label"] in ("left", "right")
                     and gated["label"] == geo["label"]
                     and gated["confidence"] == geo["confidence"]
                     and gated["castPass"] and gated["lowCastPoints"] == []
                     and low_res["label"] == "unknown" and low_res["confidence"] == 0.0
                     and len(low_res["lowCastPoints"]) == len(hn.CAST_POINTS)
                     and "mean" in (low_res["reason"] or "")
                     and few_res["label"] == "unknown" and len(few_res["lowCastPoints"]) == 3
                     and "low points" in (few_res["reason"] or "")
                     and "mean" not in (few_res["reason"] or "")
                     and few_res["castMean"] >= 0.20
                     and lowered["label"] == geo["label"]
                     and params["mean_min"] == 0.20 and params["point_min"] == 0.12
                     and params["count_min"] == 4)}


def sfx_case_vote():
    """c6：手性时序票决的语义（纯函数，不开模型/不用夹具）。

    口径：left/right 在票窗（7 帧）内占比 ≥0.5 才算稳定，取多数；新建 track 首帧只有一个样本也必须
    直接采用（不等 7 帧）；连续 7 帧都取不出多数才对外 unknown。
    """
    cases = {"steadyLeft": ["left"] * 7,
             "oneUnknownInSeven": ["left"] * 6 + ["unknown"],
             "threeUnknownInSeven": ["left"] * 4 + ["unknown"] * 3,
             "fourUnknownInSeven": ["left"] * 3 + ["unknown"] * 4,
             "sevenUnknown": ["unknown"] * 7,
             "firstFrameRight": ["right"],
             "flipMinority": ["left"] * 5 + ["right"] * 2,
             "flipMajority": ["left"] * 3 + ["right"] * 4,
             "windowTrimsOldest": ["right"] + ["left"] * 7}
    want = {"steadyLeft": "left", "oneUnknownInSeven": "left", "threeUnknownInSeven": "left",
            "fourUnknownInSeven": "unknown", "sevenUnknown": "unknown",
            "firstFrameRight": "right", "flipMinority": "left", "flipMajority": "right",
            "windowTrimsOldest": "left"}
    rows = {k: {"label": htt.htt_vote_labels(v)[0], "want": want[k],
                "detail": htt.htt_vote_labels(v)[1]} for k, v in cases.items()}
    track = {"votes": []}
    pushed = [htt.htt_vote_push(track, lab)[0] for lab in ["left", "left", "unknown", "right"]]
    return {"wrong": [k for k, v in rows.items() if v["label"] != v["want"]], "rows": rows,
            "pushSeq": pushed, "pushWindow": track.get("votes"),
            "pass": all(v["label"] == v["want"] for v in rows.values())
                    and pushed == ["left", "left", "left", "left"]
                    and track["votes"] == ["left", "left", "unknown", "right"]}


def sfx_window_keys(rec):
    """每个 windows 条目的键集合里是否有 poses（诊断契约核对用）。"""
    return [[d.get("window"), "poses" in d] for d in rec["diagnostics"]["windows"]]


def sfx_legacy_poses(rec):
    """修复前的原式，原样复刻：get() 的 default 参数会被立即求值 → 缺 poses 键即 KeyError。"""
    try:
        return int(rec.get("posesUsed", sum(d["poses"] for d in rec["diagnostics"]["windows"]))), None
    except Exception as exc:                             # noqa: BLE001 - 原文上报
        return None, "%s: %s" % (type(exc).__name__, exc)


def sfx_case_record_poses(det, pose, thr, geom, img):
    """a5：cthc_frame_record 的 poses 取值（真机 P0：KeyError: 'poses'）。

    a) track 模式真实 rec（含需重定位的 track → 出现 local#N 窗口）喂给记录函数，不得抛异常；
    b) detect 模式真实 rec 喂同一函数，不得抛异常；
    c) 把 windows 条目的 poses 键删掉（畸形输入）→ 走 .get 兜底而不是崩，且缺键按 0 计；
    d) 两种模式下取出的 poses 与 rec["posesUsed"] 完全一致，且每个窗口都带 poses 键。
    """
    tracker = htt.HttTracker(det, pose, thr, geom)
    tracker.frame(img, "sfxRecSeed")
    if tracker.tracks:                                   # 制造 1 个需要局部重定位的 track
        tracker.tracks[0]["misses"] = 1
    tracker.last_detect = -(10 ** 6)
    rec_track = tracker.frame(img, "sfxRecTrack")
    rec_detect = hd2.run(det, pose, img, "sfxRecDetect", thr, geom)

    rows = {}
    for name, rec in (("track", rec_track), ("detect", rec_detect)):
        try:
            fr = cthc.cthc_frame_record(rec, 7)
            rows[name] = {"call": "ok", "poses": fr["poses"], "posesUsed": rec["posesUsed"],
                          "windowPoses": [d.get("poses") for d in rec["diagnostics"]["windows"]],
                          "windowKeys": sfx_window_keys(rec),
                          "legacyExpr": sfx_legacy_poses(rec)[1]}
        except Exception as exc:                         # noqa: BLE001 - 原文上报
            rows[name] = {"call": "%s: %s" % (type(exc).__name__, exc)}

    # c) 畸形输入：窗口条目一律没有 poses 键（修复前的 local#N 形状），且整帧没有 posesUsed
    bad = {k: v for k, v in rec_track.items() if k != "posesUsed"}
    bad["diagnostics"] = dict(rec_track["diagnostics"])
    bad["diagnostics"]["windows"] = [{k: v for k, v in d.items() if k != "poses"}
                                     for d in rec_track["diagnostics"]["windows"]]
    bad_legacy = sfx_legacy_poses(bad)
    try:
        bad_fr = cthc.cthc_frame_record(bad, 8)
        malformed = {"call": "ok", "poses": bad_fr["poses"], "legacyExpr": bad_legacy[1]}
    except Exception as exc:                             # noqa: BLE001 - 原文上报
        malformed = {"call": "%s: %s" % (type(exc).__name__, exc)}
    # 半缺：一个窗口保留 poses=3，其余缺键 → 兜底求和必须是 3（缺键按 0 计，不跳过整条）
    half = {k: v for k, v in bad.items()}
    half["diagnostics"] = dict(bad["diagnostics"])
    half["diagnostics"]["windows"] = [dict(d, **({"poses": 3} if i == 0 else {}))
                                      for i, d in enumerate(bad["diagnostics"]["windows"])]
    half_fr = cthc.cthc_frame_record(half, 9)
    detect_sum = sum(int(d.get("poses") or 0) for d in rec_detect["diagnostics"]["windows"])
    # track 模式崩溃来源的那个窗口形状：局部重定位窗口（修复前没有 poses 键）。直接取一条真实重定位记录。
    probe = htt.HttTracker(det, pose, thr, geom)
    probe.frame(img, "sfxRecProbe")
    for tr in probe.tracks:
        tr["misses"] = 1
    reloc = probe._relocalize(img, 0)
    reloc_wins = [{"window": d.get("window"), "poses": d.get("poses"), "hasPoses": "poses" in d}
                  for d in reloc["windows"]]
    reloc_sum = sum(int(d.get("poses") or 0) for d in reloc["windows"])
    return {"track": rows["track"], "detect": rows["detect"], "malformed": malformed,
            "halfMissing": {"poses": half_fr["poses"], "want": 3,
                            "windows": len(rec_track["diagnostics"]["windows"])},
            "detectWindowPosesSum": detect_sum, "detectPosesUsed": rec_detect["posesUsed"],
            "relocAttempt": reloc["attempt"], "relocPoses": reloc["poses"],
            "relocWindows": reloc_wins, "relocWindowPosesSum": reloc_sum,
            "relocalizeOn": bool(htt.RELOCALIZE),
            "pass": (rows["track"].get("call") == "ok" and rows["detect"].get("call") == "ok"
                     and rows["track"]["poses"] == rec_track["posesUsed"]
                     and rows["detect"]["poses"] == rec_detect["posesUsed"]
                     and all(has for _n, has in rows["track"]["windowKeys"])
                     and all(has for _n, has in rows["detect"]["windowKeys"])
                     and detect_sum == rec_detect["posesUsed"]
                     and len(reloc_wins) == reloc["attempt"]
                     and all(d["hasPoses"] for d in reloc_wins)
                     and reloc_sum == reloc["poses"]
                     and malformed.get("call") == "ok" and malformed["poses"] == 0
                     and bad_legacy[1] is not None
                     and bad_legacy[1].startswith("KeyError: 'poses'")
                     and half_fr["poses"] == 3)}


def sfx_loop_images():
    """合成序列图片来源：仓库内双手/单手夹具必选，.dev/fixtures 的双手图存在就一并加进来。"""
    pool = [os.path.join(HERE, "fixtures", "hand_two_edges_1280x720.png"),
            os.path.join(HERE, "fixtures", "hand.png"),
            os.path.join(ROOT, ".dev", "fixtures", "two_hands.png"),
            os.path.join(ROOT, ".dev", "fixtures", "two_hands_variant_960x700.png")]
    return [(sfx_rel(p), htt.htt_load(p)) for p in pool if os.path.isfile(p)]


def sfx_case_record_loop(det, pose, thr, geom, images, per_image=2):
    """a6：不打开摄像头的合成序列路径——逐帧跑 track/detect 两种引擎并过 cthc_frame_record。

    等价于 cthc_run 的采集循环（engine["frame"] → cthc_frame_record → 汇总），只是帧从夹具来；每张图
    连喂 per_image 帧模拟跨帧 track 命中。摄像头分辨率固定，所以 tracker 按图像尺寸分组复用（同一 tracker
    喂不同尺寸的图会让上一帧的 track bbox 越出画面，那是夹具拼接造成的、真机不存在）。
    """
    trackers, frames, errs, mismatched, calls = {}, [], [], [], 0
    for i, (name, img) in enumerate(images, 1):
        size = tuple(img.shape[:2])
        for rep in range(per_image):
            n = calls + 1
            tag = "sfxLoop#%d.%d" % (i, rep + 1)
            for mode in ("track", "detect"):
                calls += 1
                try:
                    if mode == "track":
                        tracker = trackers.get(size)
                        if tracker is None:
                            tracker = trackers[size] = htt.HttTracker(det, pose, thr, geom)
                        rec = tracker.frame(img, tag)
                    else:
                        rec = hd2.run(det, pose, img, tag, thr, geom)
                    fr = cthc.cthc_frame_record(rec, n)
                except Exception as exc:                 # noqa: BLE001 - 原文上报
                    errs.append({"i": n, "image": name, "mode": mode,
                                 "err": "%s: %s" % (type(exc).__name__, exc)})
                    continue
                if fr["poses"] != rec["posesUsed"]:
                    mismatched.append({"i": n, "mode": mode, "got": fr["poses"],
                                       "want": rec["posesUsed"]})
                if mode == "track":
                    frames.append(fr)
    summary = {}
    if frames:                                           # 采集循环之后 cthc_run 会跑这些汇总
        best = max(frames, key=cthc.cthc_key)
        summary = {"windowsUsed": cthc.cthc_windows_used(frames),
                   "trackCounts": cthc.cthc_track_counts(frames),
                   "dropReasons": len(cthc.cthc_drop_reasons(frames)),
                   "hitModes": cthc.cthc_count(f["hit_mode"] for f in frames),
                   "firstMiss": cthc.cthc_second_miss_reasons(frames),
                   "bestKey": list(cthc.cthc_key(best)),
                   "posesPerFrame": [f["poses"] for f in frames]}
    want = len(images) * per_image
    return {"images": [n for n, _i in images], "sizes": sorted([list(s) for s in trackers]),
            "trackFrames": len(frames), "wantTrackFrames": want, "calls": calls,
            "errors": errs, "posesMismatch": mismatched, "summary": summary,
            "pass": (len(images) >= 2 and not errs and not mismatched
                     and len(frames) == want and len(trackers) >= 1)}


def sfx_boxes(det, img):
    """从仓库双手夹具上取两只真手框（按面积降序）。"""
    local, _meta = det.detect(img, "full")
    boxes = sorted([list(c["bbox"]) for c in hd2.nms(local) if c["score"] >= hd2.DET_SCORE_THR],
                   key=lambda b: -hd2.box_area(b))
    return boxes


# —— T1/T2 需要的合成 21 点（纯离线，不用引擎/不用摄像头） ——
# 21 点骨架按 unit 方框给出：index0 手腕、1~4 拇指、5~8 食指、9~12 中指、13~16 无名指、17~20 小指。
# 分数统一给 0.92（> GATE_WEAK_GEO_SCORE 0.45 → 弱证据分支不参与否决），所以闸门只剩三条硬条件。
SFX_HAND_UNIT = [(0.50, 0.90),
                 (0.25, 0.75), (0.20, 0.62), (0.18, 0.50), (0.16, 0.40),
                 (0.40, 0.55), (0.38, 0.40), (0.37, 0.28), (0.36, 0.18),
                 (0.50, 0.52), (0.50, 0.35), (0.50, 0.22), (0.50, 0.10),
                 (0.60, 0.55), (0.62, 0.40), (0.63, 0.28), (0.64, 0.18),
                 (0.72, 0.60), (0.76, 0.50), (0.78, 0.40), (0.80, 0.30)]


def sfx_synth_kps(span_x, span_y, off_x, off_y, score=0.92):
    """把骨架铺进 span/off 描述的区域：x = off_x + u·span_x，y = off_y + v·span_y。"""
    return [[round(off_x + u * span_x, 2), round(off_y + v * span_y, 2), score]
            for u, v in SFX_HAND_UNIT]


def sfx_box_kps(box, score=0.92):
    """铺在给定原图 bbox 内的 21 点（手工构造 track 的 kps21 用）。"""
    x0, y0, x1, y1 = [float(v) for v in box]
    return sfx_synth_kps((x1 - x0) * 0.70, (y1 - y0) * 0.80, x0 + (x1 - x0) * 0.15,
                         y0 + (y1 - y0) * 0.10, score)


class SfxSynthPose:
    """假 pose：完全按 crop 边长决定结论（fail(side) 为真 → 全零低分，闸门必拒；否则给合成手）。

    crop 边长 = max(bw,bh)×pad，因此「伪大框 / 真手小框 / 丢失期 ROI」可以在离线用例里被确定性地分开。
    """

    def __init__(self, fail=None, score=0.92):
        self.fail, self.score, self.calls = (fail or (lambda side: False)), score, []

    def infer(self, crop):
        side = int(crop.shape[0])
        self.calls.append(side)
        if self.fail(side):
            kps = np.zeros((21, 3), np.float32)
            kps[:, 2] = 0.02                             # kpsScoreMean 0.02 < 0.30 → 硬条件必拒
            return kps
        return np.array(sfx_synth_kps(side * 0.70, side * 0.80, side * 0.15, side * 0.10,
                                      self.score), np.float32)


class SfxTagStubDet:
    """按 window 标签返回候选的假检测器（局部窗要返回**裁剪坐标**，全帧窗返回原图坐标）。"""

    backend, error = "stub", None

    def __init__(self, fn):
        self.fn = fn

    def detect(self, img, tag="full"):
        cands = [dict(c, window=tag, clipped=[], aboveThr=True, dropReason=None) for c in self.fn(tag)]
        return cands, {"window": tag, "det_ms": 0.0, "rows": len(cands), "aboveThr": len(cands),
                       "cands": list(cands), "scoreMax": cands[0]["score"] if cands else 0.0,
                       "scale": 1.0, "pad": [0, 0]}


def sfx_manual_track(tid, box, hits, misses, votes):
    """手工构造一条 track（kps21 铺满 box，KF 用 box initiate）。"""
    tr = {"id": tid, "bbox": [float(v) for v in box], "hits": hits, "misses": misses,
          "kps21": sfx_box_kps(box), "kpsStrong": 21, "kpsScoreMean": 0.92, "kpsMin": 0.92,
          "handedness": {"label": "left", "confidence": 1.0}, "source": "detect",
          "detScore": 0.80, "pose_ms": 1.0, "bornAt": 0, "votes": list(votes)}
    tr["kfMean"], tr["kfCov"] = htt.htt_kf_initiate(htt.htt_kf_measure(tr["bbox"]))
    tr["kfPrior"] = list(tr["bbox"])
    return tr


def sfx_case_t1_prepose(thr, geom):
    """T1：伪大框（100% 包含真手、pose 被闸门拒）+ 内部真手小框（pose 过闸门）→ 真手必须进 pose 并 spawn。

    旧口径把「跑过 pose 但没过闸门」的候选也记进 verified_all，后续候选按 htt_conflict（含包含度 0.80）
    比对 → 真手小框在送 pose 前被判同手重复框（dedupe_pre_pose），伪大框吞真手。
    """
    img = np.zeros((480, 640, 3), np.uint8)
    big = [100.0, 60.0, 400.0, 360.0]        # 300x300：CAND_PAD 裁剪边长 480 → 下面让这条 crop 必败
    small = [200.0, 160.0, 280.0, 240.0]     # 80x80：裁剪边长 128 → 合成手过闸门
    pose = SfxSynthPose(fail=lambda side: side >= 400)
    tracker = htt.HttTracker(htt.htt_stub_det([big, small], [0.90, 0.60]), pose, thr, geom,
                             batch_pose=False)
    rec = tracker.frame(img, "sfxT1")
    full = next((w for w in rec["diagnostics"]["windows"] if w.get("window") == "full"), None)
    stages = [{"bbox": c["bbox"], "stage": c.get("stage"),
               "reason": (c.get("dropReason") or "")[:100]} for c in (full["cands"] if full else [])]
    spawn_boxes = [h["bbox"] for h in rec["handsFull"]]
    near_dup = {"bbox": [101.0, 61.0, 401.0, 361.0]}       # 与伪大框几乎完全重合（IoU ≥ 0.70、尺寸相近）
    guard = {"nestedConflict": htt.htt_conflict(small, big),   # 旧口径（含包含度 0.80）会判同手
             "nestedCover": round(hd2.inter_area(small, big) / max(1e-9, hd2.box_area(small)), 3),
             "nestedIoU": round(htt.htt_iou(small, big), 3),
             "nestedNotAbsorbed": htt.htt_pre_pose_dup({"bbox": small}, [], [{"bbox": big}]) is None,
             "nearDupAbsorbed": htt.htt_pre_pose_dup(near_dup, [], [{"bbox": big}]) is not None,
             "gatedAbsorbed": htt.htt_pre_pose_dup(near_dup, [{"bbox": big}], []) is not None}
    return {"stages": stages, "spawnBoxes": spawn_boxes, "handCount": rec["handCount"],
            "poseCropSides": list(pose.calls), "dedupePrePose": rec["dedupe"]["prePose"],
            "guard": guard,
            "pass": (rec["handCount"] == 1 and spawn_boxes == [small]
                     and [s["stage"] for s in stages] == ["gate", "accepted"]
                     and rec["dedupe"]["prePose"] == 0
                     and 480 in pose.calls and 128 in pose.calls
                     and guard["nestedConflict"] is not None and guard["nestedCover"] >= 0.80
                     and guard["nestedNotAbsorbed"] and guard["nearDupAbsorbed"]
                     and guard["gatedAbsorbed"])}


def sfx_case_t2_reloc(thr, geom):
    """T2：Track A 丢失（misses=2）、Track B 健康且位于 A 的 3.0× 救援窗内 → A 不得锚到 B。

    1) `_relocalize` 单独跑：候选落在 B 上 → stage=dedupe_reloc、ok=0、A 的 misses/投票窗不变；
    2) 同一帧走完整 frame()：handCount 必须是 1（只有 B），A 仍丢失；
    3) 病态跨手救援（直接把 A 重锚到 B）→ 检测之后的补跑去重必须同帧摘掉重合的那只；
    4) `_dedupe_tracks` 单元：两条 misses==0 的重合 track → 只留可信度高的。
    """
    w, h = 640, 480
    img = np.zeros((h, w, 3), np.uint8)
    b_box = [200.0, 160.0, 280.0, 240.0]
    a_box = [180.0, 150.0, 300.0, 270.0]
    rect = htt.htt_relocalize_window(a_box, w, h, pad=htt.RELOCALIZE_PAD)
    local_b = [b_box[0] - rect[0], b_box[1] - rect[1], b_box[2] - rect[0], b_box[3] - rect[1]]

    def cands(tag):
        box = b_box if tag == "full" else local_b
        return [{"bbox": list(box), "score": 0.80}]

    det = SfxTagStubDet(cands)
    # A 的 ROI 边长 = 120×1.55 = 186（misses=2 的丢失期 pad）→ 必败；B 的 ROI 100、救援候选 128 → 过闸门
    pose = SfxSynthPose(fail=lambda side: side >= 150)

    def build():
        tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=False)
        a = sfx_manual_track(1, a_box, hits=5, misses=2, votes=["left", "left", "right"])
        b = sfx_manual_track(2, b_box, hits=6, misses=0, votes=["left", "left"])
        tracker.tracks = [a, b]
        tracker.next_id = 3
        return tracker, a, b

    tracker, a, b = build()
    reloc = tracker._relocalize(img, 0)
    reloc_rows = [{"window": win["window"],
                   "cands": [[c["bbox"], c["stage"], (c["dropReason"] or "")[:90]]
                             for c in win["cands"]]} for win in reloc["windows"]]
    part1 = {"ok": reloc["ok"], "attempt": reloc["attempt"],
             "dedupeReloc": reloc.get("dedupeReloc"), "aMisses": a["misses"],
             "aVotes": list(a["votes"]), "aBbox": a["bbox"], "rows": reloc_rows}

    tracker2, a2, b2 = build()
    rec = tracker2.frame(img, "sfxT2")
    part2 = {"handCount": rec["handCount"], "trackIds": [x["trackId"] for x in rec["handsFull"]],
             "aMisses": a2["misses"], "aVotes": list(a2["votes"]),
             "rescue": {"attempt": rec["rescueAttempts"], "ok": rec["rescueOk"]},
             "relocDedupe": (rec["diagnostics"]["windows"][0].get("cands") and
                             [c["stage"] for c in rec["diagnostics"]["windows"][0]["cands"]])}

    tracker3, a3, b3 = build()

    def _bad_reloc(_img, _poses):                        # 病态版本：跨手救援「成功」
        a3["misses"] = 0
        a3["bbox"] = list(b3["bbox"])
        a3["kps21"] = [list(p) for p in b3["kps21"]]
        return {"attempt": 1, "ok": 1, "windows": [], "poses": 1, "pose_ms": 0.0, "det_ms": 0.0,
                "dedupeReloc": 0}

    tracker3._relocalize = _bad_reloc
    rec3 = tracker3.frame(img, "sfxT2dup")
    part3 = {"handCount": rec3["handCount"], "alive": [t["id"] for t in tracker3.tracks],
             "dupTracks": len(rec3["diagnostics"]["dupTracks"]), "aMisses": a3["misses"]}

    tracker4, a4, b4 = build()
    a4["misses"], a4["bbox"], a4["kps21"], a4["hits"] = 0, list(b4["bbox"]), b4["kps21"], 5
    diag4 = []
    dup4 = tracker4._dedupe_tracks(diag4)
    part4 = {"dup": [d["id"] for d in dup4], "alive": [t["id"] for t in tracker4.tracks
                                                      if t["misses"] < htt.MISS_KILL]}

    return {"part1_relocalize": part1, "part2_frame": part2, "part3_bad_rescue": part3,
            "part4_dedupe_tracks": part4,
            "pass": (part1["ok"] == 0 and part1["aMisses"] == 2
                     and part1["aVotes"] == ["left", "left", "right"]
                     and part1["dedupeReloc"] >= 1
                     and any(c[1] == "dedupe_reloc" for r in part1["rows"] for c in r["cands"])
                     and part2["handCount"] == 1 and part2["trackIds"] == [2]
                     and part2["aMisses"] >= 1
                     and part2["aVotes"] == ["left", "left", "right"]
                     and part3["handCount"] == 1 and part3["alive"] == [2]
                     and part3["aMisses"] >= htt.MISS_KILL
                     and part4["dup"] == [1] and part4["alive"] == [2])}


def sfx_case_t3_kf():
    """T3：h=100、vheight=-15 连续外推 30 次 → height/aspect 保持正值，bbox 不退化（旧路径推成 -50 → 1x1）。"""
    mean0 = np.array([320.0, 240.0, 1.0, 100.0, 0.0, 0.0, 0.0, 0.0], np.float64)
    mean0[7] = -15.0
    _, cov = htt.htt_kf_initiate(htt.htt_kf_measure([260.0, 190.0, 380.0, 290.0]))
    mean, cov2 = np.array(mean0, np.float64), np.array(cov, np.float64)
    trace = []
    for _ in range(30):
        mean, cov2 = htt.htt_kf_predict(mean, cov2)
        trace.append([round(float(mean[3]), 4), round(float(mean[2]), 4)])
    box = htt.htt_kf_bbox(mean, 640, 480)
    old = np.array(mean0, np.float64)                      # 修复前口径：只有 F 外推，无正值保护
    for _ in range(30):
        old = htt.KF_F.dot(old)
    old_box = htt.htt_kf_bbox(old, 640, 480)
    return {"heightAspectTrace": trace[:4] + trace[-2:], "finalMean": [round(float(mean[i]), 4)
                                                                      for i in range(8)],
            "bbox": box, "boxSide": [round(box[2] - box[0], 3), round(box[3] - box[1], 3)],
            "oldHeight": round(float(old[3]), 3), "oldBbox": old_box,
            "pass": (float(mean[3]) > 0 and float(mean[2]) > 0
                     and float(mean[3]) >= htt.KF_MIN_HEIGHT and float(mean[2]) >= htt.KF_MIN_ASPECT
                     and box[2] > box[0] and box[3] > box[1]
                     and float(old[3]) < 0 and old_box[2] - old_box[0] <= 1.0
                     and old_box[3] - old_box[1] <= 1.0)}


def sfx_case_t4_dedupe():
    """T4：C 同时与 A、B 冲突且最可信 → 传递性冲突下 kept 只留 C，任意两项无 htt_conflict。"""
    def item(box, cred, tag):
        return {"bbox": [float(v) for v in box], "score": cred[2], "_cred": cred, "tag": tag}

    lo = (htt.DEDUPE_CRED_UNGATED, 0.10, 0.10)
    hi = (htt.DEDUPE_CRED_GATE, 0.90, 0.90)
    a, b, c = item([0, 0, 100, 100], lo, "A"), item([120, 0, 220, 100], lo, "B"), \
        item([10, 0, 210, 100], hi, "C")
    kept, dropped = htt.htt_dedupe([a, b, c])
    pairs = [(x["tag"], y["tag"], htt.htt_conflict(x["bbox"], y["bbox"]))
             for i, x in enumerate(kept) for y in kept[i + 1:]]

    def claim(it):
        return {"bbox": it["bbox"], "kpsBox": it["bbox"], "kind": "cand", "_cred": it["_cred"],
                "tag": it["tag"]}

    kept_c, dropped_c = htt.htt_dedupe_claims([claim(a), claim(b), claim(c)])
    pairs_c = [(x["tag"], y["tag"], htt.htt_conflict(x["bbox"], y["bbox"]))
               for i, x in enumerate(kept_c) for y in kept_c[i + 1:]]
    # 输出顺序：kept 按原索引恢复（先保留的在前），不是按可信度重排
    p, q = item([0, 0, 50, 50], lo, "P"), item([300, 300, 400, 400], hi, "Q")
    kept_o, _ = htt.htt_dedupe([p, q])
    return {"kept": [k["tag"] for k in kept], "dropped": [[d[0]["tag"], d[1]["tag"], d[3]]
                                                          for d in dropped],
            "conflictsAmongKept": pairs,
            "claimsKept": [k["tag"] for k in kept_c], "claimsDropped": len(dropped_c),
            "conflictsAmongClaimsKept": pairs_c, "orderRestored": [k["tag"] for k in kept_o],
            "pass": ([k["tag"] for k in kept] == ["C"] and not pairs
                     and [k["tag"] for k in kept_c] == ["C"] and not pairs_c
                     and len(dropped) == 2 and len(dropped_c) == 2
                     and [k["tag"] for k in kept_o] == ["P", "Q"])}



def sfx_case_t5_vote_tie():
    """T5：平票不再偏向 "left"。

    旧口径 = for lab in ("left","right"): 占比 ≥0.5 就取 → 偶数帧 50/50（["left","right"]）直接输出
    left 且 stable=True。这里同时复刻旧口径作对照证明新口径确实改了结论。
    """
    cases = {"tieLeftFirst": ["left", "right"], "tieRightFirst": ["right", "left"],
             "tieFourAlt": ["left", "right", "left", "right"],
             "tieWithUnknown": ["left", "right", "unknown"],
             "majorLeft": ["left", "left", "right"], "majorRight": ["right", "right", "left"],
             "singleLeft": ["left"], "singleRight": ["right"]}
    want = {"tieLeftFirst": "unknown", "tieRightFirst": "unknown", "tieFourAlt": "unknown",
            "tieWithUnknown": "unknown", "majorLeft": "left", "majorRight": "right",
            "singleLeft": "left", "singleRight": "right"}

    def legacy(seq, min_ratio=htt.VOTE_MIN_RATIO):
        """修复前的算法原样复刻：只按 left→right 顺序查占比。"""
        seq = [lab if lab in ("left", "right") else "unknown" for lab in list(seq)[-htt.VOTE_WINDOW:]]
        n = len(seq)
        counts = {k: seq.count(k) for k in ("left", "right", "unknown")}
        for lab in ("left", "right"):
            if n and counts[lab] / float(n) >= float(min_ratio):
                return lab
        return "unknown"

    rows = {}
    for key, seq in cases.items():
        label, detail = htt.htt_vote_labels(seq)
        rows[key] = {"votes": seq, "label": label, "want": want[key],
                     "stable": detail["stable"], "ratio": detail["ratio"],
                     "counts": detail["counts"], "tie": detail.get("tie", False),
                     "legacy": legacy(seq)}
    ties = [k for k, seq in cases.items() if want[k] == "unknown"]
    track = {"votes": []}
    pushed = [htt.htt_vote_push(track, lab)[0] for lab in ("left", "right", "left", "right")]
    return {"rows": rows, "wrong": [k for k, v in rows.items() if v["label"] != v["want"]],
            "tieCases": ties, "pushSeqAlt": pushed, "pushWindow": track.get("votes"),
            "pass": (all(v["label"] == v["want"] for v in rows.values())
                     and all(v["stable"] is False and v["tie"] for k, v in rows.items()
                             if k in ties)
                     and all(v["stable"] is True and v["ratio"] == 1.0 for k, v in rows.items()
                             if k in ("singleLeft", "singleRight"))
                     and all(rows[k]["label"] == "unknown" and rows[k]["legacy"] == "left"
                             for k in ("tieLeftFirst", "tieFourAlt"))
                     and pushed == ["left", "unknown", "left", "unknown"]
                     and track["votes"] == ["left", "right"] * 2)}


def sfx_t6_kps(sin_target=0.05, span=400.0, off=(100.0, 100.0)):
    """镜像骨架（食指在拇指侧 → 一次/二次判据 agree）+ 拇指 CMC 拉到几乎与「腕→中指 MCP」共线。

    sin_theta = sin(∠(v1,v2)) ≈ sin_target；镜像让 primary=right 与 secondary=right 一致，于是旧口径
    confidence = 0.60·(|sin|/0.60) + 0.40·agree = 0.05 + 0.40 ≈ 0.45（= 用户实测的 0.45）。
    """
    x = lambda u: off[0] + (1.0 - u) * span                 # noqa: E731 - 镜像 x
    y = lambda v: off[1] + v * span                         # noqa: E731
    kps = [[round(x(u), 2), round(y(v), 2), 0.92] for u, v in SFX_HAND_UNIT]
    kps[1] = [round(x(0.5) + sin_target * 0.30 * span, 2), round(y(0.90) - 0.30 * span, 2), 0.92]
    return kps


def sfx_case_t6_handedness_angle_conf():
    """T6：小夹角 unknown 的置信度必须归零（旧口径留着 0.45，与 cast_gate 失败的 0.0 不一致）。"""
    kps = sfx_t6_kps()
    geo = hn.hn_geometry(kps)                               # 纯几何（分数门槛不参与）
    gated = hn.hn_compute_handedness(kps)                   # 现行口径
    ctrl = hn.hn_geometry(sfx_synth_kps(400.0, 400.0, 100.0, 100.0))   # 同一骨架未动拇指 CMC → 过门

    def legacy_conf(out):
        """修复前的置信度算法原样复刻（去掉「unknown 归零」这一条）。"""
        sin = abs(float(out.get("sinTheta") or 0.0))
        conf = 0.60 * min(1.0, sin / 0.60) + 0.40 * (1.0 if out.get("agreeSecondary") else 0.0)
        if not out.get("agreeSecondary"):
            conf *= 0.70
        if not out.get("inLenRatio", True):
            conf *= 0.80
        return round(max(0.0, min(1.0, conf)), 3)

    pick = ("label", "confidence", "reason", "sinTheta", "cross", "primary", "secondary",
            "agreeSecondary", "thumbLenOverPalm", "inLenRatio")
    return {"sinGate": hn.SIN_GATE, "kpsThumbCmc": kps[1],
            "geometry": {k: geo.get(k) for k in pick},
            "gated": {k: gated.get(k) for k in pick},
            "control": {k: ctrl.get(k) for k in pick},
            "legacyConfidence": legacy_conf(geo),
            "pass": (abs(geo["sinTheta"]) < hn.SIN_GATE
                     and geo["label"] == "unknown" and geo["confidence"] == 0.0
                     and geo["reason"] == "angle too small"
                     and legacy_conf(geo) >= 0.40
                     and gated["label"] == "unknown" and gated["confidence"] == 0.0
                     and gated.get("castPass") is True
                     and ctrl["label"] in ("left", "right") and ctrl["confidence"] > 0.0)}


class SfxFixedPose:
    """固定返回给定 crop 坐标 21 点的假 pose（只验闸门/手性口径，不碰引擎）。"""

    def __init__(self, kps):
        self.kps = np.asarray(kps, np.float32)

    def infer(self, _crop):
        return self.kps.copy()


def sfx_t7_kps(score=0.27, span=160.0, off=(140.0, 90.0)):
    """T7 用的 21 点：铺在 640×480 画面内，分数可控（缺省 0.27 落在 0.25~0.30 之间）。"""
    return [[round(off[0] + u * span, 2), round(off[1] + v * span, 2), score]
            for u, v in SFX_HAND_UNIT]


def sfx_case_t7_gate_parity(thr, geom):
    """T7：闸门只有一份口径——hand_record 不能再用 0.30 常数另立标准，bboxScore 死规则不许留着。

    构造 kpsScoreMean=0.27 的合成手：overrides kps_mean_min_spawn=0.25 时应被两侧一起放行（旧口径
    hand_record 会因 GATE_KPS_MEAN 0.30 判 accepted=False 而 track 侧放行）；缺省地板 0.30 时应被
    两侧一起拒掉，且 _reason 只复述闸门原文（旧口径会再拼一条自己的 0.30 文本）。
    """
    import inspect

    img = np.zeros((480, 640, 3), np.uint8)
    box = [120.0, 80.0, 320.0, 280.0]
    crop, rect = hd2.crop_square(img, box)                  # 与 hand_record 内部完全同一条路径
    kps_orig = sfx_t7_kps()
    kps_crop = [[round(float(p[0]) - rect[0], 4), round(float(p[1]) - rect[1], 4), p[2]]
                for p in kps_orig]
    cand = {"bbox": box, "score": 0.90, "window": "full", "clipped": []}
    loose = di.gate_config(overrides={"kps_mean_min_spawn": 0.25})

    def both(g):
        rec_d = hd2.hand_record(SfxFixedPose(kps_crop), img, dict(cand), thr, g)
        rec_t = htt.htt_pose_record_kps(img, kps_crop, box, rect, thr, g)
        return rec_d, rec_t

    d_loose, t_loose = both(loose)
    d_strict, t_strict = both(geom)

    m_low = {"bbox": [0.0, 0.0, 200.0, 200.0], "bboxScore": 0.20, "kpsScoreMean": 0.20,
             "kpsScoreMin": 0.20, "kpsInsideMargin": True, "kpsOutMarginIdx": [],
             "areaOverFrame": 0.10, "chainOverPalm": 0.80, "tipSpreadOverPalm": 0.30}
    dead_floor = di.gate_floor(geom, "spawn")[1]
    v_low = di.gate_verdict(m_low, thr[0], thr[1], geom)
    v_mid = di.gate_verdict(dict(m_low, bboxScore=0.40, kpsScoreMean=0.40, kpsScoreMin=0.40),
                            thr[0], thr[1], geom)
    dead_check = {"bboxMin": min(di.GATE_WEAK_BBOX_SCORE, dead_floor),
                  "floor": dead_floor,
                  "lowRules": v_low["rules"], "lowDrop": bool(v_low["drop"]),
                  "midRules": v_mid["rules"], "midDrop": bool(v_mid["drop"]),
                  # 旧 bboxScore 弱规则能命中的每条（bboxScore < bbox_min）都已被硬地板先否决
                  "deadUnderAllFloors": all(min(di.GATE_WEAK_BBOX_SCORE, f) <= f
                                            for f in (geom["kps_mean_min_spawn"],
                                                      geom["kps_mean_min_track"],
                                                      di.GATE_KPS_MEAN_MIN))}
    src_d, src_r = inspect.getsource(hd2.hand_record), inspect.getsource(hd2._reason)
    return {"kpsScoreMean": d_loose["kpsScoreMean"], "cropRect": rect,
            "loose": {"floor": di.gate_floor(loose, "spawn")[1],
                      "detectAccepted": d_loose["accepted"], "trackAccepted": t_loose["accepted"],
                      "detectGate": d_loose["gate"], "trackGate": t_loose["gate"]},
            "strict": {"floor": di.gate_floor(geom, "spawn")[1],
                       "detectAccepted": d_strict["accepted"],
                       "trackAccepted": t_strict["accepted"],
                       "detectGate": d_strict["gate"], "trackGate": t_strict["gate"],
                       "detectReason": hd2._reason(d_strict),
                       "detectReasonKpsHits": hd2._reason(d_strict).count("kpsScoreMean")},
            "bboxScoreDeadRule": dead_check,
            "weakRules": list(di.GATE_WEAK_RULES),
            "hardcodedGateInSource": ("GATE_KPS_MEAN" in src_d or "GATE_KPS_MEAN" in src_r),
            "constantIsAlias": hd2.GATE_KPS_MEAN == di.GATE_KPS_MEAN_MIN,
            "pass": (d_loose["accepted"] == t_loose["accepted"] is True
                     and d_loose["gate"] == t_loose["gate"] == []
                     and d_strict["accepted"] == t_strict["accepted"] is False
                     and d_strict["gate"] == t_strict["gate"]
                     and hd2._reason(d_strict) == "; ".join(d_strict["gate"])
                     and hd2._reason(d_strict).count("kpsScoreMean") == 1
                     and "bboxScore" not in v_low["rules"] and "bboxScore" not in v_mid["rules"]
                     and v_low["rules"] == ["kpsScoreMean"] and v_low["drop"]
                     and not v_mid["drop"] and v_mid["rules"] == []
                     and dead_check["deadUnderAllFloors"] and "bboxScore" not in di.GATE_WEAK_RULES
                     and not ("GATE_KPS_MEAN" in src_d or "GATE_KPS_MEAN" in src_r)
                     and hd2.GATE_KPS_MEAN == di.GATE_KPS_MEAN_MIN)}


class SfxClosable:
    """带 close() 计数的假会话；boom=True 时 close() 抛异常（验「释放失败不吞退出码」）。"""

    def __init__(self, tag, boom=False):
        self.tag, self.boom, self.closed = tag, boom, 0

    def close(self):
        self.closed += 1
        if self.boom:
            raise RuntimeError("close boom: " + self.tag)


class SfxOrtSess:
    """模拟 ORT 的 InferenceSession：没有 close() 方法。"""


class SfxHolder:
    """模拟 Detector / Pose：只暴露 sess 属性。"""

    def __init__(self, sess=None):
        self.sess = sess


class SfxBatchBoom:
    """批量前向必定抛异常的假批量子会话（验回落前先 close）。"""

    def __init__(self):
        self.closed = 0

    def infer_batch(self, crops):                        # noqa: ARG002 - 只要抛
        raise RuntimeError("batch boom")

    def close(self):
        self.closed += 1


class SfxTickDet:
    """假检测器：detect() 返回给定框 + 固定 det_ms（全帧与 local#N 分开计），用于核对耗时归属。"""

    backend, error = "stub", None

    def __init__(self, boxes, scores, full_ms=5.0, local_ms=3.0):
        self.boxes, self.scores = [list(b) for b in boxes], list(scores)
        self.full_ms, self.local_ms, self.calls = full_ms, local_ms, []

    def detect(self, img, tag="full"):                   # noqa: ARG002 - 坐标不重要
        self.calls.append(tag)
        cands = [{"bbox": [float(v) for v in b], "score": float(s), "window": tag,
                  "clipped": [], "aboveThr": True, "dropReason": None}
                 for b, s in zip(self.boxes, self.scores)]
        return cands, {"window": tag,
                       "det_ms": self.local_ms if str(tag).startswith("local") else self.full_ms,
                       "rows": len(cands), "aboveThr": len(cands), "cands": list(cands),
                       "scoreMax": cands[0]["score"] if cands else 0.0,
                       "scale": 1.0, "pad": [0, 0]}


def sfx_seed_track(pose, thr, geom, img, box, misses=0, hits=3):
    """按真 pose 的 21 点手工造一个 track（省掉走检测建 track 的步骤）。"""
    rec = htt.htt_pose_record(pose, img, box, thr, geom)
    return {"id": 1, "bbox": [float(v) for v in box], "hits": hits, "misses": misses,
            "kps21": rec["kps21"], "kpsStrong": rec["kpsStrong"],
            "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
            "handedness": rec["handedness"], "source": "detect", "detScore": 0.9,
            "pose_ms": rec["pose_ms"], "bornAt": 0}


def sfx_case_t8_release(pose, thr, geom, img, boxes):
    """f1（T8.1）：会话显式释放——engine/det/pose 三条链路都关、ORT 无 close 不算失败、close 抛异常不外泄；
    批量前向异常回落时必须先 close 旧的批量子会话再丢引用。"""
    import inspect

    eng, det_sess, pose_sess = SfxClosable("engine"), SfxClosable("det"), SfxClosable("pose")
    both = cthc.cthc_release({"close": eng.close}, SfxHolder(det_sess), SfxHolder(pose_sess))
    ort = cthc.cthc_release({"close": lambda: None}, SfxHolder(SfxOrtSess()),
                            SfxHolder(SfxOrtSess()))
    boom = cthc.cthc_release({"close": SfxClosable("x", boom=True).close},
                             SfxHolder(SfxClosable("d", boom=True)), SfxHolder(SfxOrtSess()))
    src = inspect.getsource(cthc.cthc_run)
    fin = src[src.rindex("finally:"):] if "finally:" in src else ""
    # 批量回落：两个 track 才走批量子会话分支，infer_batch 必炸 → 回落前 close
    batch = SfxBatchBoom()
    tracker = htt.HttTracker(htt.htt_stub_det(boxes[:2], [0.9, 0.8]), pose, thr, geom,
                             batch_pose=batch)
    tracker.tracks = [sfx_seed_track(pose, thr, geom, img, boxes[0]),
                      dict(sfx_seed_track(pose, thr, geom, img, boxes[1]), id=2)]
    tracker.last_detect = 10 ** 6
    rec = tracker.frame(img, "sfxT8Release")
    return {"engineClosed": eng.closed, "detClosed": det_sess.closed,
            "poseClosed": pose_sess.closed, "both": both,
            "ortNoClose": ort, "boomSurvived": boom,
            "finallyCallsRelease": "cthc_release(engine, det, pose)" in fin,
            "finallyReleasesCap": "cap.release()" in fin,
            "batchClosed": batch.closed, "batchDropped": tracker.batch_pose is None,
            "batchReason": (rec["batch"]["reason"] or "")[:80],
            "pass": (both["engine"] and both["det"] and both["pose"] and not both["errors"]
                     and not ort["errors"] and not ort["det"] and not ort["pose"]
                     and len(boom["errors"]) == 2 and not boom["engine"]
                     and "cthc_release(engine, det, pose)" in fin and "cap.release()" in fin
                     and batch.closed == 1 and tracker.batch_pose is None
                     and "batch boom" in (rec["batch"]["reason"] or ""))}


def sfx_case_t8_run_contract():
    """f2（T8.2）：run() 先校验 feed 键名与 output_names，两项都不许触发前向（假 session，无 GPU）。"""

    def make():
        held = object.__new__(tb.TRTSession)
        held.engine_path, held._closed = "<fake>", False
        inp = {"name": "input", "dtype": "float32", "count": 2}
        x, y = {"name": "simcc_x"}, {"name": "simcc_y"}
        held.inp, held.outs = inp, [x, y]
        held.input_name = "input"
        held.by_name = {"input": inp, "simcc_x": x, "simcc_y": y}
        held.output_names = ["simcc_x", "simcc_y"]
        calls = []
        held.forward = lambda tensor: (calls.append(int(tensor.size)), [
            np.full((1, 2), 1.0, "float32"), np.full((1, 2), 2.0, "float32")])[1]
        return held, calls

    def call(names, feed):
        held, calls = make()
        try:
            got = [round(float(o.ravel()[0]), 3) for o in held.run(names, feed)]
            err = None
        except Exception as exc:                         # noqa: BLE001 - 原文上报
            got, err = None, "%s: %s" % (type(exc).__name__, str(exc)[:80])
        return {"out": got, "err": err, "forwardCalls": len(calls)}

    def legacy(names, feed):
        """修复前的 run()：先 forward 再校验（同一假 session 上做 A/B）。"""
        held, calls = make()
        try:
            outs = held.forward(next(iter(feed.values())))
            got = [round(float(outs[i].ravel()[0]), 3) for i in held._resolve_outputs(names)]
            err = None
        except Exception as exc:                         # noqa: BLE001
            got, err = None, "%s: %s" % (type(exc).__name__, str(exc)[:80])
        return {"out": got, "err": err, "forwardCalls": len(calls)}

    ok = {"input": np.zeros((2,), "float32")}
    now = {"good": call(None, ok), "orderYx": call(["simcc_y", "simcc_x"], ok),
           "badInputName": call(None, {"nope": np.zeros((2,), "float32")}),
           "badOutputName": call(["simcc_x", "nope"], ok),
           "outputAsInput": call(None, {"simcc_x": np.zeros((2,), "float32")})}
    before = {"badInputName": legacy(None, {"nope": np.zeros((2,), "float32")}),
              "badOutputName": legacy(["simcc_x", "nope"], ok)}
    return {"now": now, "legacy": before,
            "pass": (now["good"]["out"] == [1.0, 2.0] and now["good"]["forwardCalls"] == 1
                     and now["orderYx"]["out"] == [2.0, 1.0] and now["orderYx"]["forwardCalls"] == 1
                     and now["badInputName"]["out"] is None
                     and now["badInputName"]["err"].startswith("ValueError")
                     and now["badInputName"]["forwardCalls"] == 0
                     and now["badOutputName"]["out"] is None
                     and now["badOutputName"]["err"].startswith("ValueError")
                     and now["badOutputName"]["forwardCalls"] == 0
                     and now["outputAsInput"]["forwardCalls"] == 0
                     and before["badInputName"]["forwardCalls"] == 1
                     and before["badOutputName"]["forwardCalls"] == 1)}


def sfx_case_t8_forward_sync():
    """f3（T8.3）：末段 cudaDeviceSynchronize 只在 PERF_ON（分段计时）时执行（假 cuda，无 GPU）。"""

    class SfxCuda:
        def __init__(self):
            self.copies, self.sync = 0, 0

        def cudaMemcpy(self, dst, src, n, kind):          # noqa: ARG002 - 只计数
            self.copies += 1
            return 0

        def cudaDeviceSynchronize(self):
            self.sync += 1
            return 0

    def run(perf_on):
        held = object.__new__(tb.TRTSession)
        held.engine_path, held._closed = "<fake>", False
        held.cuda = SfxCuda()
        held.reuse_out, held.hostAlloc = False, 0
        held.inp = {"name": "input", "dtype": "float32", "count": 4, "ptr": 1}
        held.outs = [{"name": "o", "dtype": "float32", "count": 2, "shape": (1, 2),
                      "nbytes": 8, "ptr": 2}]
        held._out_raw, held._out_f32 = [], []
        held.perf = {"h2d_ms": 0.0, "h2dBytes": 0, "forwardCalls": 0, "exec_ms": 0.0,
                     "d2h_ms": 0.0, "d2hBytes": 0, "sync_ms": 0.0, "hostAlloc": 0}
        held._launch = lambda stream: "execute_async_v3"
        saved = tb.perf_enable(perf_on)
        try:
            outs = held.forward(np.zeros((4,), "float32"))
        finally:
            tb.perf_enable(saved)
        return {"sync": held.cuda.sync, "copies": held.cuda.copies,
                "outShape": list(outs[0].shape), "perf": dict(held.perf), "perfOn": bool(perf_on)}

    off, on = run(False), run(True)
    return {"perfOff": off, "perfOn": on,
            "pass": (off["sync"] == 0 and off["copies"] == 2 and off["outShape"] == [1, 2]
                     and on["sync"] == 2 and on["copies"] == 2 and on["outShape"] == [1, 2]
                     and on["perf"]["forwardCalls"] == 1 and off["perf"]["forwardCalls"] == 0)}


def sfx_case_t9_rot_tile():
    """f4（T9）：rot_tile 的真值框必须落在实际旋转后的像素上（纯黑底 + 非对称白矩形，最大边差 ≤2px）。"""
    tile = np.zeros((240, 320, 3), "uint8")
    box = [60.0, 40.0, 220.0, 120.0]                     # 宽 160 > 高 80，且中心偏离 tile 中心
    tile[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 255
    out, rbox = hd2.rot_tile(tile, box, 20)
    thrc = (hd2.DET_PAD + 255) // 2                      # 底色 DET_PAD 与白矩形之间的中点
    ys, xs = np.where(out.max(axis=2) > thrc)
    px = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    diff = max(abs(a - b) for a, b in zip(rbox, px))
    # 修复前（a = +angle）的真值框：同一 tile/ box，只把点变换换成顺时针，供 A/B 取证
    a_old = np.deg2rad(20)
    rot = np.array([[np.cos(a_old), -np.sin(a_old)], [np.sin(a_old), np.cos(a_old)]])
    h, w = tile.shape[:2]
    nw, nh = out.shape[1], out.shape[0]
    pts = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    pts = (pts - np.array([w / 2.0, h / 2.0])) @ rot.T + np.array([nw / 2.0, nh / 2.0])
    legacy = [round(float(pts[:, 0].min()), 2), round(float(pts[:, 1].min()), 2),
              round(float(pts[:, 0].max()), 2), round(float(pts[:, 1].max()), 2)]
    legacy_diff = round(max(abs(a - b) for a, b in zip(legacy, px)), 2)
    return {"angle": 20, "tileSize": [w, h], "rotatedSize": [nw, nh], "box": box,
            "truthBox": [round(v, 2) for v in rbox], "pixelBox": [round(v, 2) for v in px],
            "maxEdgeDiffPx": round(diff, 2), "legacyBox": legacy,
            "legacyMaxEdgeDiffPx": legacy_diff,
            "pass": diff <= 2.0 and legacy_diff > 5.0}


def sfx_case_t10_counts(pose, thr, geom, img, box):
    """f5（T10）：三处计数偏差——full 窗口耗时、taken 预去重的 keepReason、reactivate。"""

    def det_ms_case():
        tracker = htt.HttTracker(SfxTickDet([box], [0.9], full_ms=5.0, local_ms=3.0),
                                 SfxFirstPoseFails(pose), thr, geom, batch_pose=False)
        tracker.tracks = [sfx_seed_track(pose, thr, geom, img, box, misses=1)]
        tracker.last_detect = -(10 ** 6)
        rec = tracker.frame(img, "sfxT10DetMs")
        wins = {w["window"]: w for w in rec["diagnostics"]["windows"]}
        local = [w for k, w in wins.items() if k.startswith("local#")]
        local_ms = round(sum(float(w.get("det_ms") or 0.0) for w in local), 3)
        full_ms = float((wins.get("full") or {}).get("det_ms") or 0.0)
        return {"windowKeys": list(wins), "fullDetMs": full_ms, "localDetMs": local_ms,
                "frameDetMs": rec["det_ms"], "legacyFullDetMs": round(local_ms + full_ms, 3),
                "pass": (full_ms == 5.0 and local_ms == 3.0 and rec["det_ms"] == 8.0)}

    def keep_reason_case():
        tracker = htt.HttTracker(htt.htt_stub_det([box], [0.9]), pose, thr, geom, batch_pose=False)
        tracker.tracks = [sfx_seed_track(pose, thr, geom, img, box)]
        tracker.last_detect = -(10 ** 6)
        saved = htt.htt_track_linkable
        try:                                             # 白盒：只验「命中 taken 分支时必须记一笔」
            htt.htt_track_linkable = lambda tr: False
            rec = tracker.frame(img, "sfxT10KeepReason")
        finally:
            htt.htt_track_linkable = saved
        wins = rec["diagnostics"]["windows"]
        cands = [c for w in wins for c in (w.get("cands") or [])]
        hit = [c for c in cands if c.get("stage") == "dedupe_pre_pose"]
        win_gate = [int((w.get("dedupeKeepReason") or {}).get("gate") or 0) for w in wins]
        return {"stages": [c.get("stage") for c in cands],
                "candKeepReason": [c.get("dedupe_keep_reason") for c in hit],
                "counterGate": int(tracker.counters["dedupeKeepReason"].get("gate") or 0),
                "windowGate": win_gate,
                "pass": (len(hit) == 1 and hit[0].get("dedupe_keep_reason") == "gate"
                         and int(tracker.counters["dedupeKeepReason"].get("gate") or 0) == 1
                         and sum(win_gate) == 1)}

    def reactivate_case(kps_score):
        h, w = img.shape[:2]
        side = min(h, w) * 0.30                          # 画面中心的小框：1.4× 裁剪后仍整幅在画内
        cbox = [w / 2 - side / 2, h / 2 - side / 2, w / 2 + side / 2, h / 2 + side / 2]
        tracker = htt.HttTracker(htt.htt_stub_det([cbox], [0.9]), SfxSynthPose(score=kps_score),
                                 thr, geom, batch_pose=False)
        tracker.tracks = [{"id": 1, "bbox": [float(v) for v in cbox], "hits": 3, "misses": 1,
                           "kps21": sfx_box_kps(cbox), "kpsStrong": 21, "kpsScoreMean": 0.9,
                           "kpsMin": 0.9, "handedness": {"label": "left"}, "detScore": 0.9,
                           "source": "detect", "pose_ms": 0.0, "bornAt": 0}]
        tracker.last_detect = 10 ** 6                    # 只走 track pose 分支，不触发检测
        tracker.last_lost_full = 10 ** 6                 # 连「丢失兜底全帧」也不触发
        rec = tracker.frame(img, "sfxT10Reactivate")
        row = (rec["diagnostics"]["tracks"] or [{}])[0]
        return {"counters": int(tracker.counters["reactivate"]), "accepted": row.get("accepted"),
                "geomFrozen": row.get("geomFrozen"), "kfRollback": row.get("kfRollback"),
                "kpsScoreMean": row.get("kpsScoreMean"), "detectRan": rec["detectRan"],
                "dropReason": (row.get("dropReason") or "")[:90]}

    high, low = reactivate_case(0.92), reactivate_case(0.25)
    full_det, keep = det_ms_case(), keep_reason_case()
    return {"fullWindow": full_det, "keepReason": keep,
            "reactivateHighConf": high, "reactivateLowConf": low,
            "pass": (full_det["pass"] and keep["pass"]
                     and high["accepted"] is True and high["counters"] == 1
                     and not high["geomFrozen"] and high["detectRan"] is False
                     and low["accepted"] is True and low["geomFrozen"] is True
                     and low["counters"] == 0 and low["kfRollback"] is True)}


def sfx_case_t11_docs():
    """f6（T11）：README 与 cthc_notes/模块 docstring 的现行实现描述与 hand_track_two 常量一致。"""
    notes = "\n".join(cthc.cthc_notes("track", "trt"))
    doc = cthc.__doc__ or ""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    miss_want = "prune 阈值 %d 帧" % htt.MISS_KILL
    pad_want = "track 更新 %.2f" % htt.TRACK_PAD
    checks = {
        "missKill": htt.MISS_KILL == 30,
        "notesMissKill": miss_want in notes,
        "docMissKill": miss_want in doc and "prune 阈值 6 帧" not in doc,
        "readmeMissKill": "prune 阈值 30 帧" in readme,
        "notesKf": "8 维" in notes and "先验框" in notes,
        "docKf": "8 维" in doc and "局部" in doc,
        "notesRescuePad": ("×%.1f" % htt.RELOCALIZE_PAD) in notes,
        "notesTrackPad": pad_want in notes,
        "notesDedupeOrder": "gate > kps > det > area" in notes,
        "docDedupeOrder": "gate > kps > det > area" in doc,
        "readmeDedupeOrder": "gate > kps > det > area" in readme,
        "readmeNoOldDedupe": "只留面积大的；" not in readme,
        "readmeKnownLimit": ("每 60 帧约 1 帧多出一只「假手」" in readme
                            and "no_fake_hand_clean" in readme
                            and "kps 包含度仅 0.036" in readme
                            and "0.47–0.61" in readme and "0.17–0.21" in readme),
        "readmeMissKillText": "连续 30 帧" in readme,
    }
    return {"missKill": htt.MISS_KILL, "relocalizePad": htt.RELOCALIZE_PAD,
            "trackPad": htt.TRACK_PAD, "checks": checks, "notes": notes,
            "pass": all(checks.values())}


def main():
    trt_register_dll()
    os.makedirs(SFX_DEV, exist_ok=True)
    res = {"ok": False, "cases": {}, "errors": [], "runtime": {}}
    try:
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        res["runtime"] = {"detBackend": det.backend, "detError": det.error,
                          "gate": {"detectMin": thr[0], "kpsMin": thr[1]},
                          "fixtures": {"edges": sfx_rel(htt.htt_fixture(htt.EDGES_NAME))}}
        img = htt.htt_load(htt.htt_fixture(htt.EDGES_NAME))
        boxes = sfx_boxes(det, img)
        res["runtime"]["detBoxes"] = len(boxes)
        res["cases"]["a1_cache"] = sfx_case_cache()
        res["cases"]["a3_diag_contract"] = sfx_case_diag(det, pose, thr, geom, img)
        res["cases"]["a5_record_poses"] = sfx_case_record_poses(det, pose, thr, geom, img)
        images = sfx_loop_images()
        res["runtime"]["loopImages"] = [n for n, _i in images]
        if len(images) >= 2:
            res["cases"]["a6_record_loop"] = sfx_case_record_loop(det, pose, thr, geom, images)
        else:
            res["errors"].append("合成序列图片来源不足（%d 张），a6 无法构造" % len(images))
        res["cases"]["a4_paths"] = sfx_case_paths()
        res["cases"]["c1_gate_cfg"] = sfx_case_gate_cfg()
        res["cases"]["c2_rgb_bgr"] = sfx_case_rgb_bgr()
        res["cases"]["c3_np_dtype"] = sfx_case_dtype()
        res["cases"]["c4_out_order"] = sfx_case_out_order()
        res["cases"]["c6_vote"] = sfx_case_vote()
        res["cases"]["d1_t1_prepose"] = sfx_case_t1_prepose(thr, geom)
        res["cases"]["d2_t2_reloc"] = sfx_case_t2_reloc(thr, geom)
        res["cases"]["d3_t3_kf"] = sfx_case_t3_kf()
        res["cases"]["d4_t4_dedupe"] = sfx_case_t4_dedupe()
        res["cases"]["e1_t5_vote_tie"] = sfx_case_t5_vote_tie()
        res["cases"]["e2_t6_angle_conf"] = sfx_case_t6_handedness_angle_conf()
        res["cases"]["e3_t7_gate_parity"] = sfx_case_t7_gate_parity(thr, geom)
        f1_boxes = list(boxes[:2]) + [[700.0, 150.0, 1020.0, 560.0], [200.0, 150.0, 520.0, 560.0]]
        res["cases"]["f1_t8_release"] = sfx_case_t8_release(pose, thr, geom, img, f1_boxes)
        res["cases"]["f2_t8_run_contract"] = sfx_case_t8_run_contract()
        res["cases"]["f3_t8_forward_sync"] = sfx_case_t8_forward_sync()
        res["cases"]["f4_t9_rot_tile"] = sfx_case_t9_rot_tile()
        res["cases"]["f6_t11_docs"] = sfx_case_t11_docs()
        if len(boxes) >= 1:
            res["cases"]["f5_t10_counts"] = sfx_case_t10_counts(pose, thr, geom, img, boxes[0])
        else:
            res["errors"].append("夹具上没检出任何手框，f5 无法构造")
        if len(boxes) >= 1:
            res["cases"]["c5_handedness"] = sfx_case_handedness(pose, thr, geom, img, boxes[0])
        if len(boxes) >= 2:
            res["cases"]["b5_zombie"] = sfx_case_zombie(pose, thr, geom, img, boxes[0])
            res["cases"]["b6_slots"] = sfx_case_slots(pose, thr, geom, img, boxes[0], boxes[1])
            res["cases"]["b7_stats"] = sfx_case_stats(pose, thr, geom, img, boxes[0])
        else:
            res["errors"].append("夹具上只检出 %d 个手框，b5/b6/b7 无法构造" % len(boxes))
        res["ok"] = all(bool(c["pass"]) for c in res["cases"].values()) and not res["errors"]
    except Exception as exc:                             # noqa: BLE001 - 原文必须上报
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    shutil.rmtree(SFX_DEV, ignore_errors=True)
    print(json.dumps(res, ensure_ascii=True, default=str), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
