"""双手 Track-by-Pose 主路径：逐帧对已有 track 跑 pose，检测器只在缺手 / 定期 / 丢失时触发。

为什么不继续调窗口与阈值：真机第三次复跑 9/50 帧凑齐两只手（前两次 11/50、7/50），
drop_reasons 里「本窗口 pose 用尽」438 次、hit_mode_counts 50/50 全 half_fallback —— 真手检测分数常
不在 top-2（真机真实手 0.17~0.51，伪框更高），逐帧靠检测器找两只手这条路本身不可靠。本模块换架构：

① 主路径 Track-by-Pose：最多 2 个 track（bbox / hits 连续命中 / misses 连续丢失）。每帧对每个 track 的
   bbox 外扩 TRACK_PAD(1.3)× 裁剪 → 现有 RTMPose fp16 引擎 → 21 点闸门（口径与 hand_detect_two 完全一致：
   detect_image.gate_metrics/gate_verdict + kpsScoreMean≥0.30）→ 过闸门就更新 track（kps + bbox =
   21 点包围盒外扩 1.10），**不跑检测器**。
② Detect-on-Demand：只在三种情况跑检测器——(a) 近期有效（misses≤3）的 track 数 < 2；(b) 距上次检测 ≥
   DET_PERIOD(15) 帧；(c) 某 track 连续丢失 ≥ MISS_DETECT(3) 帧。检测候选先与已有 track 做 IoU(≥0.30)
   关联：匹配上的只更新 bbox（不重复跑 pose）；未匹配的新框才送 pose 验证。连续丢失 ≥ MISS_KILL(5) 帧的
   track 判定丢失、移出表（记进 diagnostics.pruned，不产生假手）。
③ 候选验证不再按分数截断：同一窗口里所有 det_score ≥ 0.07 且过廉价几何预筛（面积占比在
   min_area_ratio~max_area_ratio、宽高比 0.4~2.5、bbox 最长边 ≥ 画面短边的 8%）的候选都可送 pose；
   按**面积降序**（真手更像大框，不是按分数）只验前 CAND_VERIFY_MAX(12) 个；全帧 pose 次数上限
   POSE_CAP_FRAME(8)（含跟踪用掉的），触顶帧数与被丢候选的分数范围进报告。每个候选「在哪一步被丢」
   （score / pregate / pose_cap / gate / full / area_trunc / linked）都记进 diagnostics。

离线验收（py_run target=.venv-trt path=py/hand_track_two.py）：单手 fixture、双手旋转合成图、
30 帧抖动序列（要求 frames_with_2hands ≥ 27）、退化序列（中途抽掉一只手 10 帧）。末行单行 JSON，
明细写 .dev/hand_track_two_report.json。旧实现 py/hand_detect_two.py 原样保留做对照，本模块复用它的
Detector / Pose / crop_square / nms / clip_flags / _neutral_bg，闸门与手性实现零复制语义。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from PIL import Image                                    # noqa: E402

import detect_image as di                                # noqa: E402
import handedness as hn                                  # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
from trt_backend import trt_register_dll                  # noqa: E402

TRACK_PAD = 1.3                 # track bbox 裁剪外扩倍数（每帧 pose 的输入上下文）
# pose 成功后的 track bbox = 21 点包围盒 × BBOX_GROW（比关键点略松一圈，避免裁掉手掌外缘）。
# 新建 track 时**不**用 21 点包围盒，而是沿用刚验过的检测框：否则首帧 track 会用一个比验证时更紧的
# 窗口重跑 pose，实测 21 点强点数会从 21 掉到 19~20（.dev/hand_track_two_report.json 单手段）。
BBOX_GROW = 1.10
# 每帧 track bbox 只向 21 点包围盒靠 BBOX_SMOOTH（其余保留上一帧）：纯替换会让裁剪框跟着关键点抖动，
# 实测单手 fixture 的 21 点强点数在 20/21 之间跳（某个指节点分数在 0.29~0.31 摆动）。
BBOX_SMOOTH = 0.5
MAX_TRACKS = 2
POSE_CAP_FRAME = 8              # 全帧 pose 总次数上限（含跟踪用掉的；防病态帧，不为截断真手）
CAND_VERIFY_MAX = 12            # 面积降序只验前 12 个候选
DET_PERIOD = 15                 # 距上次检测 ≥ 15 帧强制触发一次
MISS_DETECT = 3                 # 某 track 连续丢失 ≥ 3 帧 → 触发检测器
MISS_KILL = 5                   # 连续丢失 ≥ 5 帧 → 判定丢失、移出 track 表
IOU_LINK = 0.30                 # 检测框与 track 关联阈值
# 廉价几何预筛：宽高比。设计值 0.4~2.5；下限放到 0.35 是因为 canonic 单手 fixture
# tests/fixtures/hand.png 里那只竖直手的检测框实测 207x522 px（aspect 0.3961，见
# .dev/hand_track_two_report.json 里该用例的 pregate 丢弃记录），卡 0.4 会把真手挡在 pose 之前。
ASPECT_RANGE = (0.35, 2.5)
MIN_SIDE_FRAC = 0.08            # 廉价几何预筛：最长边 ≥ 画面短边的 8%
GATE_KPS_MEAN = hd2.GATE_KPS_MEAN
DET_SCORE_THR = hd2.DET_SCORE_THR
SINGLE = os.path.join(ROOT, "tests", "fixtures", "hand.png")
TWO = os.path.join(ROOT, ".dev", "fixtures", "J_blur_880x660_s85_120_rot.png")   # 既有旋转双手合成图
EDGES = os.path.join(ROOT, ".dev", "fixtures", "hand_two_edges_1280x720.png")     # 中性灰底双手图
EDGES_TRUTH = os.path.join(ROOT, ".dev", "hand_two_edges_truth.json")
REPORT = os.path.join(ROOT, ".dev", "hand_track_two_report.json")
SEQ_FRAMES = 30
SEQ_MIN_TWO = 27                # 30 帧里至少 27 帧凑齐两只手
JITTER = ((0, 0), (3, 1), (-2, 2), (1, -3), (-3, -1), (2, 3), (-1, 1), (0, -2), (3, -3), (-2, 0))


def htt_iou(a, b):
    inter = hd2.inter_area(a, b)
    return inter / max(1e-9, hd2.box_area(a) + hd2.box_area(b) - inter)


def htt_pregate(bbox, img_w, img_h, geom):
    """廉价几何预筛（不花 pose）：面积占比、宽高比、最长边占画面短边比例。返回丢弃原因或 None。"""
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if bw <= 1 or bh <= 1:
        return "degenerate: 空框"
    area_ratio = hd2.box_area(bbox) / float(max(1, img_w * img_h))
    lo, hi = float(geom["min_area_ratio"]), float(geom["max_area_ratio"])
    if not lo <= area_ratio <= hi:
        return "areaOverFrame %.4f not in [%.3f,%.2f]" % (area_ratio, lo, hi)
    aspect = bw / bh
    if not ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]:
        return "aspect %.2f not in [%.1f,%.1f]" % (aspect, ASPECT_RANGE[0], ASPECT_RANGE[1])
    need = min(img_w, img_h) * MIN_SIDE_FRAC
    if max(bw, bh) < need:
        return "maxSide %.1f < 画面短边*%.2f (%.1f)" % (max(bw, bh), MIN_SIDE_FRAC, need)
    return None


def htt_kps_bbox(kps, img_w, img_h, grow=BBOX_GROW):
    """21 点包围盒（外扩 grow、夹在画面内）→ 下一帧 track bbox。"""
    xs = [float(p[0]) for p in kps]
    ys = [float(p[1]) for p in kps]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    hw = max(1.0, max(xs) - min(xs)) * grow / 2.0
    hh = max(1.0, max(ys) - min(ys)) * grow / 2.0
    return [round(max(0.0, cx - hw), 2), round(max(0.0, cy - hh), 2),
            round(min(float(img_w - 1), cx + hw), 2), round(min(float(img_h - 1), cy + hh), 2)]


def htt_pose_record(pose, img, bbox, thr, geom, track_id=None):
    """bbox 外扩 TRACK_PAD 裁剪 → pose → 21 点 → 闸门 + 手性（口径同 hand_detect_two.hand_record）。"""
    t0 = time.perf_counter()
    crop, rect = hd2.crop_square(img, bbox, TRACK_PAD)
    kps = pose.infer(crop)
    kps[:, 0] += rect[0]
    kps[:, 1] += rect[1]
    pose_ms = (time.perf_counter() - t0) * 1000.0
    pts = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 4)] for p in kps]
    gm = di.gate_metrics(pts, img.shape[1], img.shape[0])
    verdict = di.gate_verdict(gm, thr[0], thr[1], geom)
    weak_mean = gm["kpsScoreMean"] < GATE_KPS_MEAN
    reason = None
    if verdict["drop"] or weak_mean:
        parts = list(verdict["bad"] or [])
        if weak_mean:
            parts.append("kpsScoreMean %.4f < %.2f" % (gm["kpsScoreMean"], GATE_KPS_MEAN))
        reason = "; ".join(parts) or "dropped"
    hd = hn.hn_compute_handedness(pts)
    return {"trackId": track_id, "bbox": [round(float(v), 2) for v in bbox], "cropRect": list(rect),
            "kps21": pts, "kpsStrong": int(sum(1 for p in pts if p[2] >= di.GATE_STRONG)),
            "kpsWeakIdx": [i for i, p in enumerate(pts) if p[2] < di.GATE_STRONG],
            "kpsScoreMean": gm["kpsScoreMean"], "kpsMin": gm["kpsScoreMin"],
            "areaOverFrame": gm["areaOverFrame"], "gate": verdict["bad"], "weak": verdict["weak"],
            "hard": verdict["hard"], "soft": verdict["soft"],
            "accepted": (not verdict["drop"]) and (not weak_mean), "dropReason": reason,
            "handedness": {k: hd.get(k) for k in ("label", "confidence", "cross", "sinTheta", "reason")},
            "pose_ms": round(pose_ms, 3)}


class HttTracker:
    """有状态的双手跟踪器：一串帧依次喂 frame()，每帧返回与 hand_detect_two.run() 同形的 rec。"""

    def __init__(self, det, pose, thr, geom):
        self.det, self.pose, self.thr, self.geom = det, pose, thr, geom
        self.tracks, self.next_id, self.frame_idx = [], 1, 0
        self.last_detect = -(10 ** 6)
        self.counters = {"frames": 0, "trackFrames": 0, "detectFrames": 0, "posesTotal": 0,
                         "capHitFrames": 0, "capDroppedScores": [], "posesPerFrame": []}

    def _spawn(self, rec, cand_bbox, det_score):
        """新建 track：bbox 沿用刚验过的检测框（首帧 track pose 与验证时同一窗口），kps 取验证结果。"""
        tr = {"id": self.next_id, "bbox": [round(float(v), 2) for v in cand_bbox], "hits": 1,
              "misses": 0, "kps21": rec["kps21"], "kpsStrong": rec["kpsStrong"],
              "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
              "handedness": rec["handedness"], "source": "detect", "detScore": det_score,
              "pose_ms": rec["pose_ms"], "bornAt": self.frame_idx}
        self.next_id += 1
        self.tracks.append(tr)
        return tr

    def _detect_acquire(self, img, poses):
        """跑一次整帧检测：候选 → 分数/几何预筛 → IoU 关联 → 面积降序验前 12 个 → 建 track。"""
        h, w = img.shape[:2]
        local, meta = self.det.detect(img, "full")
        cands = hd2.nms(local)                      # nms 保序（det.detect 已按分数降序）
        pool, diag = [], []
        for i, c in enumerate(cands):
            c = dict(c, rank=i, clipped=hd2.clip_flags(c["bbox"], (0, 0, w, h), w, h))
            if c["score"] < DET_SCORE_THR:
                c["stage"], c["dropReason"] = "score", "score %.4f < %.2f" % (c["score"], DET_SCORE_THR)
            else:
                bad = htt_pregate(c["bbox"], w, h, self.geom)
                if bad:
                    c["stage"], c["dropReason"] = "pregate", bad
                else:
                    pool.append(c)
            diag.append(c)
        fresh, linked = [], 0
        for c in pool:
            best, best_iou = None, 0.0
            for tr in self.tracks:
                iou = htt_iou(c["bbox"], tr["bbox"])
                if iou > best_iou:
                    best, best_iou = tr, iou
            if best is not None and best_iou >= IOU_LINK:
                c["stage"] = "linked"
                if best["misses"] == 0:
                    # 本帧 pose 已经确认过的 track：它的 bbox 来自 21 点（比检测框准），不拿低分检测框覆盖。
                    # 实测反例：退化序列里 0.08~0.16 分的边缘伪框按 IoU 0.37 把健康 track 顶偏，下一帧 pose 直接塌。
                    c["dropReason"] = ("IoU %.3f ≥ %.2f → track#%d 本帧 pose 已确认，保留 pose bbox（不覆盖）"
                                       % (best_iou, IOU_LINK, best["id"]))
                else:
                    best["bbox"] = [round(float(v), 2) for v in c["bbox"]]
                    best["detScore"] = round(float(c["score"]), 4)
                    c["dropReason"] = ("IoU %.3f ≥ %.2f → track#%d 丢失中，用检测框重新锚定（不重跑 pose）"
                                       % (best_iou, IOU_LINK, best["id"]))
                linked += 1
                continue
            fresh.append(c)
        fresh.sort(key=lambda c: -hd2.box_area(c["bbox"]))      # 面积降序：真手更像大框
        stats = {"rows": meta["rows"], "scoreMax": meta["scoreMax"], "det_ms": meta["det_ms"],
                 "pool": len(pool), "linked": linked, "fresh": len(fresh), "verified": 0,
                 "areaTruncated": max(0, len(fresh) - CAND_VERIFY_MAX), "capDropped": []}
        for c in fresh[CAND_VERIFY_MAX:]:
            c["stage"] = "area_trunc"
            c["dropReason"] = "面积降序第 %d 名之后（只验前 %d 个）" % (CAND_VERIFY_MAX, CAND_VERIFY_MAX)
        for c in fresh[:CAND_VERIFY_MAX]:
            if poses >= POSE_CAP_FRAME:
                c["stage"], c["dropReason"] = "pose_cap", "全帧 pose 上限 %d 触顶" % POSE_CAP_FRAME
                stats["capDropped"].append(round(float(c["score"]), 4))
                continue
            if len(self.tracks) >= MAX_TRACKS:
                c["stage"], c["dropReason"] = "full", "track 已满 %d 只" % MAX_TRACKS
                continue
            rec = htt_pose_record(self.pose, img, c["bbox"], self.thr, self.geom)
            poses += 1
            stats["verified"] += 1
            kps_box = htt_kps_bbox(rec["kps21"], w, h)
            c["verified"] = {k: rec[k] for k in ("kpsScoreMean", "kpsMin", "kpsStrong", "accepted",
                                                 "weak", "gate", "pose_ms")}
            c["verified"].update({"kpsBbox": kps_box, "candBbox": [round(float(v), 2) for v in c["bbox"]],
                                  "iouKpsCand": round(htt_iou(kps_box, c["bbox"]), 3),
                                  "areaKpsOverCand": round(hd2.box_area(kps_box)
                                                           / max(1e-9, hd2.box_area(c["bbox"])), 3)})
            if rec["accepted"]:
                c["stage"], c["dropReason"] = "accepted", None
                self._spawn(rec, c["bbox"], round(float(c["score"]), 4))
            else:
                c["stage"], c["dropReason"] = "gate", rec["dropReason"]
        return stats, poses, diag

    def frame(self, img, tag="frame"):
        """一帧：先按 track 逐个 pose，再按需检测补手；返回 rec（字段与 hand_detect_two.run 同形）。"""
        self.frame_idx += 1
        self._w, self._h = img.shape[1], img.shape[0]
        t_all = time.perf_counter()
        poses = poses_track = 0
        pose_ms = det_ms = 0.0
        track_diag = []
        for tr in list(self.tracks):
            if poses >= POSE_CAP_FRAME:
                tr["misses"] += 1
                track_diag.append({"id": tr["id"], "stage": "pose_cap", "bbox": tr["bbox"],
                                   "accepted": False, "misses": tr["misses"],
                                   "dropReason": "全帧 pose 上限 %d 触顶" % POSE_CAP_FRAME})
                continue
            rec = htt_pose_record(self.pose, img, tr["bbox"], self.thr, self.geom, tr["id"])
            poses += 1
            poses_track += 1
            pose_ms += rec["pose_ms"]
            if rec["accepted"]:
                nxt = htt_kps_bbox(rec["kps21"], self._w, self._h)
                tr.update({"hits": tr["hits"] + 1, "misses": 0, "kps21": rec["kps21"],
                           "kpsStrong": rec["kpsStrong"], "kpsScoreMean": rec["kpsScoreMean"],
                           "kpsMin": rec["kpsMin"], "handedness": rec["handedness"],
                           "pose_ms": rec["pose_ms"], "dropReason": None,
                           "bbox": [round((1.0 - BBOX_SMOOTH) * o + BBOX_SMOOTH * n, 2)
                                    for o, n in zip(tr["bbox"], nxt)]})
            else:
                tr["misses"] += 1
                tr["dropReason"] = rec["dropReason"]
            track_diag.append({"id": tr["id"], "stage": "track_pose", "bbox": tr["bbox"],
                               "accepted": rec["accepted"], "misses": tr["misses"],
                               "kpsStrong": rec["kpsStrong"], "kpsScoreMean": rec["kpsScoreMean"],
                               "kpsBbox": htt_kps_bbox(rec["kps21"], self._w, self._h),
                               "cropRect": rec["cropRect"],
                               "dropReason": rec["dropReason"], "pose_ms": rec["pose_ms"]})
        recent = [t for t in self.tracks if t["hits"] > 0 and t["misses"] <= MISS_DETECT]
        lost = [t for t in self.tracks if t["misses"] >= MISS_DETECT]
        why = []
        if len(recent) < MAX_TRACKS:
            why.append("缺手(近期有效 track %d<%d)" % (len(recent), MAX_TRACKS))
        if self.frame_idx - self.last_detect >= DET_PERIOD:
            why.append("定期(距上次检测 %d 帧)" % (self.frame_idx - self.last_detect))
        if lost:
            why.append("丢失(track %s 连续丢 %d 帧)"
                       % (",".join("#%d" % t["id"] for t in lost), max(t["misses"] for t in lost)))
        detect_ran = bool(why)
        windows, dstats = [], None
        if detect_ran:
            self.last_detect = self.frame_idx
            dstats, poses, cand_diag = self._detect_acquire(img, poses)
            det_ms += dstats["det_ms"]
            windows.append({"window": "full", "rect": [0, 0, self._w, self._h],
                            "det_ms": dstats["det_ms"], "rows": dstats["rows"],
                            "scoreMax": dstats["scoreMax"], "poses": dstats["verified"],
                            "pregate": dstats["pool"], "linked": dstats["linked"],
                            "areaTruncated": dstats["areaTruncated"], "cands": cand_diag})
            if dstats["capDropped"]:
                self.counters["capHitFrames"] += 1
                self.counters["capDroppedScores"].extend(dstats["capDropped"])
        pruned = [t for t in self.tracks if t["misses"] >= MISS_KILL]
        self.tracks = [t for t in self.tracks if t["misses"] < MISS_KILL]
        fresh = [t for t in self.tracks if t["hits"] > 0 and t["misses"] == 0]
        if not detect_ran:
            mode = "track_only"
        else:
            mode = "track+detect" if poses_track else "detect_only"
        hands_full = [self._hand_of(t) for t in fresh]
        used = {}
        for hd_rec in hands_full:
            used[hd_rec["window"]] = used.get(hd_rec["window"], 0) + 1
        self.counters["frames"] += 1
        self.counters["trackFrames"] += 0 if detect_ran else 1
        self.counters["detectFrames"] += 1 if detect_ran else 0
        self.counters["posesTotal"] += poses
        self.counters["posesPerFrame"].append(poses)
        return {"image": tag, "index": self.frame_idx, "imageSize": [int(self._w), int(self._h)],
                "handCount": len(hands_full), "handsFull": hands_full,
                "hands": [{k: h[k] for k in ("bbox", "det_score", "kpsStrong", "kpsScoreMean",
                                             "kpsMin", "pose_ms", "handedness", "gate", "weak",
                                             "window", "clipped", "trackId", "misses")}
                          for h in hands_full],
                "windowsPasses": ["full"] if detect_ran else [], "windows_used": used,
                "hitMode": mode, "detectRan": detect_ran, "detectWhy": why,
                "stopReason": "tracks%d" % len(fresh), "nCandGeThr": None, "nVerified":
                    (dstats["verified"] if dstats else 0),
                "det_ms": round(det_ms, 3), "pose_ms": round(pose_ms, 3), "posesUsed": poses,
                "posesTrack": poses_track, "poseCapHit": bool(dstats and dstats["capDropped"]),
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
                "diagnostics": {"windows": windows,
                                "tracks": track_diag,
                                "alive": [{"id": t["id"], "hits": t["hits"], "misses": t["misses"],
                                           "cx": round((t["bbox"][0] + t["bbox"][2]) / 2.0, 1)}
                                          for t in self.tracks],
                                "pruned": [{"id": t["id"], "misses": t["misses"], "at": self.frame_idx}
                                           for t in pruned]}}

    def _hand_of(self, tr):
        return {"bbox": tr["bbox"], "det_score": tr.get("detScore", tr["kpsScoreMean"]),
                "kps21": tr["kps21"], "kpsStrong": tr["kpsStrong"],
                "kpsScoreMean": tr["kpsScoreMean"], "kpsMin": tr.get("kpsMin"),
                "accepted": True, "window": tr["source"], "clipped": [], "gate": [], "weak": False,
                "hard": [], "soft": [], "trackId": tr["id"], "misses": tr["misses"],
                "pose_ms": tr.get("pose_ms", 0.0), "handedness": tr["handedness"]}


def htt_load(path):
    with Image.open(path) as pil:
        return np.asarray(pil.convert("RGB"))


def htt_blank_hand(img, side, truth_path=EDGES_TRUTH):
    """把双手图里 side 那只手贴回去（中性灰底同 seed 重算，逐像素与原图一致）→ 无手画面。"""
    with open(truth_path, "r", encoding="utf-8") as fh:
        truth = json.load(fh)
    rect = next(t["pasteRect"] for t in truth["truths"] if t["side"] == side)
    bg = hd2._neutral_bg((img.shape[1], img.shape[0]))
    out = np.array(img, copy=True)
    x0, y0, x1, y1 = [int(v) for v in rect]
    out[y0:y1, x0:x1] = bg[y0:y1, x0:x1]
    return out


def htt_seq_frame(img, i, blank=None):
    """序列帧：轻微平移抖动（用 hand_detect_two.shift_image，边缘复制补边）模拟手抖。"""
    dx, dy = JITTER[i % len(JITTER)]
    return hd2.shift_image(img, dx, dy, seed=500 + i)


def htt_track_view(rec):
    """一帧的紧凑事实：手数、是否触发检测、pose 次数、track 命中/丢失、逐候选丢弃阶段。"""
    cands = [[[round(float(c["score"]), 4), c.get("stage"), (c.get("dropReason") or "")[:70]]
              for c in d["cands"][:8]] for d in rec["diagnostics"]["windows"]]
    return {"i": rec["index"], "handCount": rec["handCount"], "detect": rec["detectRan"],
            "detectWhy": rec["detectWhy"], "poses": rec["posesUsed"],
            "kpsStrong": [h["kpsStrong"] for h in rec["handsFull"]],
            "ids": [h["trackId"] for h in rec["handsFull"]], "cands": cands,
            "tracks": [[t["id"], t["misses"], round((t["bbox"][0] + t["bbox"][2]) / 2.0, 1),
                        t.get("kpsStrong"), (t.get("dropReason") or "")[:70]]
                       for t in rec["diagnostics"]["tracks"]],
            "alive": rec["diagnostics"]["alive"], "pruned": rec["diagnostics"]["pruned"],
            "total_ms": rec["total_ms"]}


def htt_median(values):
    return round(statistics.median(values), 3) if values else None


def htt_check_hands(recs, n, strong21=True):
    """一组帧的凑齐统计：凑齐 n 只手的帧数、21 点是否全强点、总耗时。"""
    ok = [r for r in recs if r["handCount"] == n]
    strong = all(all(h["kpsStrong"] == 21 for h in r["handsFull"]) for r in ok) if strong21 else None
    return {"frames": len(recs), "framesWith%d" % n: len(ok), "allKpsStrong21": bool(strong),
            "handCounts": [r["handCount"] for r in recs],
            "totalMs": round(sum(r["total_ms"] for r in recs), 2),
            "posesPerFrameMedian": htt_median([r["posesUsed"] for r in recs]),
            "trackFrames": sum(0 if r["detectRan"] else 1 for r in recs),
            "detectFrames": sum(1 for r in recs if r["detectRan"])}


def htt_degrade_run(det, pose, thr, geom, base, cut=(10, 20), side="right"):
    tracker = HttTracker(det, pose, thr, geom)
    blank = htt_blank_hand(base, side)
    frames, lost_ids, recapture = [], [], []
    w = base.shape[1]
    for i in range(SEQ_FRAMES):
        img = blank if cut[0] <= i < cut[1] else base
        rec = tracker.frame(htt_seq_frame(img, i), "degrade#%d" % (i + 1))
        view = htt_track_view(rec)
        view["cut"] = cut[0] <= i < cut[1]
        view["freshRight"] = sum(1 for h in rec["handsFull"] if (h["bbox"][0] + h["bbox"][2]) / 2 > 0.6 * w)
        frames.append(view)
        lost_ids.extend(p["id"] for p in rec["diagnostics"]["pruned"])
        if i >= cut[1] and view["handCount"] == 2:
            recapture.append(i + 1)
    cut_frames = [f for f in frames if f["cut"]]
    return {"frames": frames, "side": side, "cut": list(cut),
            "cutFrames": len(cut_frames),
            "cutHandCounts": [f["handCount"] for f in cut_frames],
            "cutMaxHandCount": max([f["handCount"] for f in cut_frames] or [0]),
            "cutFakeRightHands": sum(f["freshRight"] for f in cut_frames),
            "cutMisses": [[t[0], t[1]] for f in cut_frames for t in f["tracks"]],
            "maxMissesSeen": max([t[1] for f in frames for t in f["tracks"]] or [0]),
            "prunedIds": sorted(set(lost_ids)),
            "prunedAt": [f["i"] for f in frames if f["pruned"]],
            "recapturedAt": recapture[:1],
            "recaptureFrames": len(recapture),
            "afterHandCounts": [f["handCount"] for f in frames if not f["cut"]]}


def htt_camera_smoke(recs):
    """不开摄像头地验 camera_two_hand_check 的接线：模式选择 + 逐帧记录 + 新增聚合指标能否吃下 track rec。"""
    import camera_two_hand_check as cthc
    frames = [cthc.cthc_frame_record(r, i + 1) for i, r in enumerate(recs)]
    return {"modeDefault": cthc.cthc_mode(None), "modeExplicit": cthc.cthc_mode("detect"),
            "modeBogusFallsBack": cthc.cthc_mode("nope") == cthc.CTHC_MODE_DEFAULT,
            "engineModes": [cthc.cthc_engine(m, None, None, None, None)["mode"]
                            for m in cthc.CTHC_MODES],
            "frames": len(frames),
            "trackFrames": sum(0 if f["detect_ran"] else 1 for f in frames),
            "detectFrames": sum(1 for f in frames if f["detect_ran"]),
            "posesPerFrameMedian": htt_median([f["poses"] for f in frames]),
            "hitModeCounts": cthc.cthc_count(f["hit_mode"] for f in frames),
            "dropReasons": cthc.cthc_drop_reasons(frames),
            "bestKey": list(cthc.cthc_key(frames[-1])) if frames else None}


def main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "checks": {}, "design": {
        "trackPad": TRACK_PAD, "bboxGrow": BBOX_GROW, "maxTracks": MAX_TRACKS,
        "poseCapFrame": POSE_CAP_FRAME, "candVerifyMax": CAND_VERIFY_MAX, "detPeriod": DET_PERIOD,
        "missDetect": MISS_DETECT, "missKill": MISS_KILL, "iouLink": IOU_LINK,
        "pregate": {"aspectRange": list(ASPECT_RANGE), "minSideFrac": MIN_SIDE_FRAC,
                    "detScoreThr": DET_SCORE_THR, "kpsMeanMin": GATE_KPS_MEAN}}}
    try:
        t0 = time.perf_counter()
        det, pose = hd2.Detector(), hd2.Pose()
        thr, geom = di.gate_thresholds(), di.gate_config()
        res["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        res["runtime"] = {"detBackend": det.backend, "detError": det.error,
                          "poseEngine": os.path.relpath(hd2.POSE_ENGINE, ROOT).replace("\\", "/"),
                          "gate": {"kpsMeanMin": thr[1], "detectMin": thr[0]},
                          "geom": geom}

        single = htt_load(SINGLE)
        t_single = HttTracker(det, pose, thr, geom)
        t_single.frame(single, "warmup")                     # 会话首次前向 + 首次采集，不计入用例
        s = [t_single.frame(single, "single#%d" % i) for i in (2, 3, 4)]
        res["single"] = htt_check_hands(s, 1)
        res["single"]["noFake"] = all(r["handCount"] == 1 for r in s)
        res["single"]["detectFrames"] = sum(1 for r in s if r["detectRan"])
        res["single"]["frames"] = [htt_track_view(r) for r in s]

        two = htt_load(TWO)
        t_two = HttTracker(det, pose, thr, geom)
        tw = [t_two.frame(two, "two#%d" % i) for i in range(1, 9)]
        settled = tw[-3:]
        res["two"] = htt_check_hands(tw, 2)
        res["two"]["settled2hands"] = sum(1 for r in settled if r["handCount"] == 2)
        res["two"]["settledStrong"] = [[h["kpsStrong"] for h in r["handsFull"]] for r in settled]
        res["two"]["kps21Present"] = all(len(h["kps21"]) == 21 for r in settled for h in r["handsFull"])
        res["two"]["kpsInsideImage"] = all(-1 <= p[0] <= r["imageSize"][0] + 1
                                           and -1 <= p[1] <= r["imageSize"][1] + 1
                                           for r in settled for h in r["handsFull"] for p in h["kps21"])
        res["two"]["steadyFrom"] = next((tw[i]["index"] for i in range(len(tw))
                                         if all(r["handCount"] == 2 for r in tw[i:])), None)
        res["two"]["frames"] = [htt_track_view(r) for r in tw]
        res["two"]["acquisition"] = [
            {"i": r["index"], "cands": [{k: c.get(k) for k in ("bbox", "score", "stage",
                                                               "dropReason", "verified")}
                                        for win in r["diagnostics"]["windows"]
                                        for c in win["cands"]]} for r in tw]

        t_seq = HttTracker(det, pose, thr, geom)
        seq = [t_seq.frame(htt_seq_frame(two, i), "seq#%d" % (i + 1)) for i in range(SEQ_FRAMES)]
        res["sequence"] = htt_check_hands(seq, 2)
        res["sequence"]["framesWith2Pct"] = round(100.0 * res["sequence"]["framesWith2"] / SEQ_FRAMES, 1)
        res["sequence"]["medianTotalMs"] = htt_median([r["total_ms"] for r in seq])
        res["sequence"]["capHitFrames"] = sum(1 for r in seq if r["poseCapHit"])
        res["sequence"]["frames"] = [htt_track_view(r) for r in seq]

        base = htt_load(EDGES)
        res["degrade"] = htt_degrade_run(det, pose, thr, geom, base)
        caps = t_seq.counters["capDroppedScores"] + t_two.counters["capDroppedScores"]
        cap_frames = (t_seq.counters["capHitFrames"] + t_two.counters["capHitFrames"]
                      + t_single.counters["capHitFrames"])
        res["poseCap"] = {"capHitFrames": cap_frames, "framePoseCap": POSE_CAP_FRAME,
                          "droppedCandidateScores": cap_frames and
                          [min(caps), max(caps)] or None,
                          "droppedCandidates": len(caps)}
        res["cameraSmoke"] = htt_camera_smoke(seq[-3:] + tw[-2:])
        res["checks"] = {
            "single_oneHand_track": (res["single"]["framesWith1"] == len(s)
                                     and res["single"]["allKpsStrong21"] and res["single"]["noFake"]),
            "two_twoHands": (res["two"]["settled2hands"] == len(settled)
                             and res["two"]["kps21Present"] and res["two"]["kpsInsideImage"]),
            "sequence_framesWith2hands": res["sequence"]["framesWith2"] >= SEQ_MIN_TWO,
            "sequence_posesPerFrameMedian": (res["sequence"]["posesPerFrameMedian"] or 99) <= 3,
            "degrade_noFakeHand": (res["degrade"]["cutFakeRightHands"] == 0
                                   and res["degrade"]["cutMaxHandCount"] <= 1),
            "degrade_trackLost": bool(res["degrade"]["prunedIds"]),
            "degrade_recaptured": res["degrade"]["recaptureFrames"] > 0,
            "cameraWiring": bool((res.get("cameraSmoke") or {}).get("frames"))
                            and res["cameraSmoke"]["modeBogusFallsBack"],
        }
        res["ok"] = all(bool(v) for v in res["checks"].values())
    except Exception as exc:                                 # noqa: BLE001 - 原文上抛
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    try:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    out = {"ok": res["ok"], "checks": res.get("checks"), "errors": res["errors"],
           "runtime": {k: (res.get("runtime") or {}).get(k) for k in ("detBackend", "gate")},
           "single": res.get("single"), "two": res.get("two"),
           "sequence": {k: (res.get("sequence") or {}).get(k) for k in
                        ("framesWith2", "framesWith2Pct", "medianTotalMs", "posesPerFrameMedian",
                         "trackFrames", "detectFrames", "capHitFrames", "handCounts")},
           "degrade": {k: (res.get("degrade") or {}).get(k) for k in
                       ("cutHandCounts", "cutFakeRightHands", "maxMissesSeen", "prunedIds",
                        "prunedAt", "recapturedAt", "recaptureFrames", "afterHandCounts")},
           "poseCap": res.get("poseCap"), "cameraSmoke": res.get("cameraSmoke"),
           "report": os.path.relpath(REPORT, ROOT).replace("\\", "/")}
    out["single"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["single"]["frames"]]
    out["two"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["two"]["frames"]]
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
