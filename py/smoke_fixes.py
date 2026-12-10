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
