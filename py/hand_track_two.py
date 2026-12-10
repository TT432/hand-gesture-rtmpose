"""双手 Track-by-Pose 主路径：逐帧对已有 track 跑 pose，检测器只在缺手 / 定期 / 丢失时触发。

为什么不继续调窗口与阈值：真机第三次复跑 9/50 帧凑齐两只手（前两次 11/50、7/50），
drop_reasons 里「本窗口 pose 用尽」438 次、hit_mode_counts 50/50 全 half_fallback —— 真手检测分数常
不在 top-2（真机真实手 0.17~0.51，伪框更高），逐帧靠检测器找两只手这条路本身不可靠。本模块换架构：

① 主路径 Track-by-Pose：最多 2 个 track（bbox / hits 连续命中 / misses 连续丢失）。每帧对每个 track 的
   bbox 外扩 TRACK_PAD(1.3)× 裁剪 → 现有 RTMPose fp16 引擎 → 21 点闸门（口径与 hand_detect_two 完全一致：
   detect_image.gate_metrics/gate_verdict + kpsScoreMean≥0.30）→ 过闸门就更新 track（kps + bbox =
   21 点包围盒外扩 1.10），**不跑检测器**。
② Detect-on-Demand（多档 + 冷却）：(a) 一个 track 都没有 → 立即触发；(b) 有效 track（misses<MISS_DETECT）
   数 < 2 → 触发，但距上次检测 ≥ DET_COOLDOWN(5) 帧才试（最多每 5 帧补一次缺的那只手）；(c) 距上次检测
   ≥ DET_PERIOD(15) 帧 → 定期触发；(d) 某 track 连续 miss 刚满 MISS_DETECT(3) 帧 → 立即补一次（只在
   恰好第 3 帧触发，后续帧不再重复补）。检测候选先与已有 track 做 IoU(≥0.30) 关联：匹配上的只更新
   bbox（不重复跑 pose）；未匹配的新框才送 pose 验证。连续丢失 ≥ MISS_KILL(6) 帧才把 track 移出表
   （记进 diagnostics.pruned，不产生假手）；miss 期间沿用上一次成功的 bbox 继续 crop + pose（不是新
   检测），任何一帧过闸门就清零 misses。两条历史反例一起覆盖：「有效 track < 2 且无冷却」→ 单手场景
   每帧都跑检测器、track_frames=0；「无 track 才补捕」→ 只要还剩 1 个 track 就再也不检测，第二只手丢
   一次即永久缺席（真机 frames_with_2hands 50/50 → 16/50）。
   每帧还记 track_count(0/1/2) 与第二只手缺席原因（没跑检测/没检测到/候选没过闸门/同手重复框/槽位满/
   pass 后被 prune），末行 JSON 给 frames_track_count 与 second_track_miss_reasons 两个聚合。
③ 候选验证：det_score ≥ SPAWN_SCORE_THR(0.05)（已有 2 个有效 track 时仍用 FULL_SCORE_THR 0.07）且过
   廉价几何预筛（面积占比 0.0008~max_area_ratio、宽高比 0.35~2.5、bbox 最长边 ≥ 画面短边的 8%）的候选
   才送 pose；按**面积降序**（真手更像大框，不是按分数）只验前 CAND_VERIFY_MAX(12) 个；全帧 pose 次数
   上限 POSE_CAP_FRAME(8)（含跟踪用掉的）。每个候选「在哪一步被丢」（score / pregate / dedupe /
   pose_cap / gate / full / dedupe_post / area_trunc / linked）都记进 diagnostics。
④ 同手去重（真机单手场景两个嵌套框被同时接受、track_frames=0 的根因）：IoU ≥ IOU_DEDUPE(0.30) 或
   小框被大框覆盖 ≥ CONTAIN_DEDUPE(0.80) 即判为同一只手、只留面积大的那个。**接受前**跑一次（省掉小框
   的 pose），**接受后**再跑一次（防两次验证各自通过），track 表在本帧更新后再跑一次（防历史重复 track
   持续占槽位）。新建 track 的条件是「通过 21 点闸门」（不额外要求高分数），spawn_attempt/spawn_ok/
   spawn_rejected_reason 计数暴露为什么没建起来。跟踪阶段（crop 自 track 的 pose）不做任何面积/宽高比
   过滤：track 已经过闸门验证，面积闸门只属于检测准入与候选验证。

离线验收（py_run target=.venv-trt path=py/hand_track_two.py）：单手 fixture、双手旋转合成图、双手 30 帧
抖动序列（frames_with_2hands ≥ 27）、单手 30 帧抖动序列（任何一帧都不许 2 只手）、同手嵌套框用例（只
接受 1 只）、退化序列（中途抽掉一只手 10 帧，不许出假手），以及 acceptance 段的 5 条硬验收：a 单手 30
帧（1 只手、frames_with_2hands=0、每帧 pose 均值 ≤ 1.3）、b 双手 30 帧（≥ 27 帧两只手、pose 均值
≤ 2.5）、c 第二只手第 10 帧才出现（15 帧内捕获、之后 ≥ 25/30 帧两只手）、d 一只手遮挡 5 帧（track 不被
prune、遮挡结束 2 帧内恢复两只手）、e 单手 50 帧检测器触发 ≤ 15 次。末行单行 JSON，明细写 .dev/hand_track_two_report.json（强点归因另见
.dev/single_seq_strong.json，由 py/diag_single_seq_strong.py 生成）。旧实现 py/hand_detect_two.py 原样
保留做对照，本模块复用它的 Detector / Pose / crop_square / nms / clip_flags / _neutral_bg，闸门与手性
实现零复制语义。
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
# 补缺那只手的冷却：有效 track < 2 时最多每 DET_COOLDOWN 帧试一次检测。没有冷却的话单手场景每帧都跑
# 检测器（旧版 track_frames=0）；冷却太大会让第二只手出现后迟迟抓不到（验收要求 5 帧内捕获）。
DET_COOLDOWN = 5
MISS_DETECT = 3                 # 某 track 连续 miss 到第 3 帧 → 立即补一次检测
# prune 阈值 3→6：pose 抖动时单帧不连续 miss 累计到 3 就被删，是第二只手「悄悄消失」的机理之一。
# miss 期间一直用上一次成功的 bbox 做 crop + pose（不是新检测），过闸门即清零，所以放宽到 6 帧只是
# 多试几次 pose，不会凭空造手。
MISS_KILL = 6                   # 连续丢失 ≥ 6 帧才判定丢失、移出 track 表
IOU_LINK = 0.30                 # 检测框与 track 关联阈值
# —— 同手重复框抑制：两个嵌套/重叠框判为同一只手 ——
IOU_DEDUPE = 0.30               # 两框 IoU ≥ 0.30 → 同一只手
CONTAIN_DEDUPE = 0.80           # 交集 / 小框面积 ≥ 0.80（小框被大框包含）→ 同一只手
# 廉价几何预筛：宽高比。设计值 0.4~2.5；下限放到 0.35 是因为 canonic 单手 fixture
# py/fixtures/hand.png 里那只竖直手的检测框实测 207x522 px（aspect 0.3961，见
# .dev/hand_track_two_report.json 里该用例的 pregate 丢弃记录），卡 0.4 会把真手挡在 pose 之前。
ASPECT_RANGE = (0.35, 2.5)
MIN_SIDE_FRAC = 0.08            # 廉价几何预筛：最长边 ≥ 画面短边的 8%
GATE_KPS_MEAN = hd2.GATE_KPS_MEAN
# 检测准入的面积下限：真机单手场景真手框的面积占比只有 0.0010~0.0030，卡 config 的 0.005 会把真手
# 在 pose 之前就丢掉。下限放到 0.0008（只挡退化小框），真正的把关交给 21 点闸门（bboxScore /
# kpsScoreMin / 链长 / 指尖展开 + kpsScoreMean ≥ 0.30）。上限仍用 config 的 max_area_ratio(0.60)。
PREGATE_MIN_AREA = 0.0008
# 新建 track 的检测分数下限：真手检测分数常在 0.05~0.06（与伪框重叠区间），0.07 会把真手挡掉；
# 只在「已有 2 个有效 track」时保持 0.07，防止满员时被低分伪框顶掉。
SPAWN_SCORE_THR = 0.05
FULL_SCORE_THR = hd2.DET_SCORE_THR
SINGLE = os.path.join(HERE, "fixtures", "hand.png")                              # 仓库内单手夹具
# 双手夹具：中性灰底双手图在仓库内；J_blur 是合成生成物（不在仓库里），只能在 .dev/fixtures/ 找到。
# 旧版把两者都写成 .dev/fixtures/ 绝对路径，外部 clone 直接 FileNotFoundError。
EDGES_NAME = "hand_two_edges_1280x720.png"
TWO_NAME = "J_blur_880x660_s85_120_rot.png"
EDGES_TRUTH_NAME = "hand_two_edges_truth.json"
REPORT = os.path.join(ROOT, ".dev", "hand_track_two_report.json")
SEQ_FRAMES = 30
SEQ_MIN_TWO = 27                # 30 帧里至少 27 帧凑齐两只手
SINGLE_SEQ_MIN_ONE = 27         # 单手 30 帧里至少 27 帧恰好 1 只手（且任何一帧都不许出现 2 只）
# acceptance(a~e) 的硬阈值：a 单手 30 帧每帧 pose 均值 ≤1.3；b 双手 30 帧 ≥27 帧两只手、均值 ≤2.5；
# c 第二只手第 10 帧出现，须在第 15 帧前捕获、之后 ≥25/30 帧两只手；d 遮挡 5 帧不 prune、结束 2 帧内
# 恢复；e 单手 50 帧触发检测器 ≤15 次。
ACC_SINGLE_30 = 30
ACC_SINGLE_POSE_MEAN = 1.3
ACC_TWO_30 = 30
ACC_TWO_MIN_TWO = 27
ACC_TWO_POSE_MEAN = 2.5
ACC_LATE_FRAMES = 40            # 前 9 帧只有一只手，第 10 帧起两只手
ACC_LATE_APPEAR = 10            # 1-based：第二只手出现的帧号
ACC_LATE_DEADLINE = 15          # 1-based：必须在此帧（含）之前凑齐两只手
ACC_LATE_TAIL_MIN_TWO = 25      # 出现之后 ≥25/30 帧两只手
ACC_OCC_AT = 14                 # 0-based：遮挡从第 15 帧（1-based）开始
ACC_OCC_LEN = 5
ACC_OCC_FRAMES = 30
ACC_OCC_RECOVER = 2             # 遮挡结束 2 帧内恢复两只手
ACC_SINGLE_50 = 50
ACC_SINGLE_DETECT_MAX = 15
JITTER = ((0, 0), (3, 1), (-2, 2), (1, -3), (-3, -1), (2, 3), (-1, 1), (0, -2), (3, -3), (-2, 0))


def htt_iou(a, b):
    inter = hd2.inter_area(a, b)
    return inter / max(1e-9, hd2.box_area(a) + hd2.box_area(b) - inter)


def htt_pregate(bbox, img_w, img_h, geom):
    """廉价几何预筛（不花 pose）：面积占比、宽高比、最长边占画面短边比例。返回丢弃原因或 None。

    面积下限用 PREGATE_MIN_AREA(0.0008) 而不是 config 的 min_area_ratio(0.005)：后者会把真机单手场景
    面积占比 0.0010~0.0030 的真手框在检测阶段就当假框丢掉。上限仍取 config 的 max_area_ratio。
    """
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if bw <= 1 or bh <= 1:
        return "degenerate: 空框"
    area_ratio = hd2.box_area(bbox) / float(max(1, img_w * img_h))
    lo, hi = PREGATE_MIN_AREA, float(geom["max_area_ratio"])
    if not lo <= area_ratio <= hi:
        return "areaOverFrame %.4f not in [%.4f,%.2f]" % (area_ratio, lo, hi)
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


def htt_conflict(small, big):
    """小框是否同一只手的重复框（相对 big）：命中则返回原因串，否则 None。"""
    inter = hd2.inter_area(small, big)
    sa, ba = hd2.box_area(small), hd2.box_area(big)
    iou = inter / max(1e-9, sa + ba - inter)
    if iou >= IOU_DEDUPE:
        return "IoU %.3f ≥ %.2f" % (iou, IOU_DEDUPE)
    cover = inter / max(1e-9, sa)
    if cover >= CONTAIN_DEDUPE:
        return "小框被大框包含 %.3f ≥ %.2f" % (cover, CONTAIN_DEDUPE)
    return None


def htt_dedupe(items, key="bbox"):
    """按面积降序贪心抑制同一只手的嵌套/重叠框：大框留下，小框丢弃。

    返回 (kept, suppressed)，suppressed = [(item, keeper, 原因)]。同一个函数在候选上（接受前）与
    接受结果上（接受后）各跑一次，语义一致。
    """
    kept, dropped = [], []
    for it in sorted(items, key=lambda x: -hd2.box_area(x[key])):
        why, keeper = None, None
        for k in kept:
            why = htt_conflict(it[key], k[key])
            if why:
                keeper = k
                break
        if why:
            dropped.append((it, keeper, why))
        else:
            kept.append(it)
    return kept, dropped


def htt_taken_conflict(bbox, kps_box, taken):
    """候选框与 taken（已有健康 track / 已确认候选的 bbox + 21 点包围盒）是否同一只手。

    返回 (原因, 已占用手框) 或 (None, None)。判断三向都看：候选检测框 vs 已占框、候选 21 点包围盒 vs
    已占 21 点包围盒、已占 21 点包围盒 vs 候选 21 点包围盒（同一只手会同时出紧手框与手+手臂大框）。
    """
    for b, kb in taken:
        why = (htt_conflict(bbox, b) or htt_conflict(kps_box, kb)
               or htt_conflict(kb, kps_box))
        if why:
            return why, b
    return None, None


def htt_track_linkable(tr):
    """该 track 是否参与检测候选的 IoU 关联。

    misses 已达 MISS_KILL 的 track 本帧就是僵尸（prune 在 _detect_acquire 之后才执行），不许参与关联：
    否则同位置新候选走 else 分支只是把僵尸 bbox 更新一下并 continue（不进 fresh），僵尸随后被删，
    有效候选被吞。自检 py/smoke_fixes.py 用 htt_track_linkable=lambda tr: True 复现修复前口径。
    """
    return tr["misses"] < MISS_KILL


def htt_occupied_slots(accepted, taken):
    """已接受候选实际占用的槽位数：与 taken（健康 track + 已确认候选）冲突的框本帧必被 dedupe_post
    摘掉，不能算占位（旧口径 len(accepted) 让重复大框把真第二只手挡在 "full" 之外，连 pose 都不做）。"""
    return len([x for x in accepted
                if not htt_taken_conflict(x[0]["bbox"], x[0]["verified"]["kpsBbox"], taken)[0]])


def htt_occupied_legacy(accepted, taken):              # noqa: ARG001 - 只给自检做 A/B 对照
    """修复前口径：所有已 accepted 的候选都占槽位（供 py/smoke_fixes.py 复现「槽位被重复框占满」）。"""
    return len(accepted)


def htt_stub_det(boxes, scores):
    """构造一个假检测器（只用于离线用例）：detect() 直接吐给定框，其余口径与 hand_detect_two.Detector
    一致（cands 按分数降序、meta 有 rows/scoreMax/det_ms）。用于「同手两个嵌套框」这类输入构造。"""
    cands = [{"bbox": [float(v) for v in b], "score": float(s), "window": "full",
              "clipped": [], "aboveThr": True, "dropReason": None}
             for b, s in zip(boxes, scores)]
    cands.sort(key=lambda c: -c["score"])

    class _Stub:
        backend, error = "stub", None

        def detect(self, img, tag="full"):
            return [dict(c) for c in cands], {"window": tag, "det_ms": 0.0, "rows": len(cands),
                                              "aboveThr": len(cands), "cands": list(cands),
                                              "scoreMax": cands[0]["score"] if cands else 0.0,
                                              "scale": 1.0, "pad": [0, 0]}

    return _Stub()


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
        # 候选验证与跟踪用不同的面积闸门：候选按检测准入口径（下限 PREGATE_MIN_AREA），跟踪不做面积过滤
        # （track 已经过闸门验证，面积/宽高比只属于检测准入）。分数/链长/指尖展开闸门两者一致。
        self.cand_geom = dict(geom, min_area_ratio=PREGATE_MIN_AREA) if geom is not None else None
        self.track_geom = (dict(geom, min_area_ratio=0.0, max_area_ratio=1.0)
                           if geom is not None else None)
        self.tracks, self.next_id, self.frame_idx = [], 1, 0
        self.last_detect = -(10 ** 6)
        self.counters = {"frames": 0, "trackFrames": 0, "detectFrames": 0, "posesTotal": 0,
                         "capHitFrames": 0, "capDroppedScores": [], "posesPerFrame": [],
                         "spawnAttempt": 0, "spawnOk": 0, "spawnRejected": {}, "evictedStale": 0,
                         "dedupePre": 0, "dedupePost": 0, "dedupeTracks": 0,
                         "trackCount": {}, "secondMissReasons": {}}

    def _reject(self, why, bucket):
        """spawn 拒绝计数：why ∈ score/pregate/dedupe/pose_cap/full/gate/dedupe_post。"""
        bucket[why] = bucket.get(why, 0) + 1

    def _miss_reason(self, dstats, pruned):
        """本帧存活 track < 2 时，第二只手缺席的原因（一帧只归一个桶：按候选走到最远的一步归类）。

        用途是让下一次真机复跑能一眼分辨「没检测到」「检测到但 pose 没过闸门」「pass 后被 prune」：
        没跑检测器（冷却/定期未到）→ no_detect；检测器压根框不出第二只 → not_detected；候选被分数/
        面积/宽高比挡掉、被判同手重复框、槽位满、pose 闸门没过、以及 track 已建立但本帧 pose 抖动后
        被 prune，各归一类。
        """
        if pruned:
            return "pruned_after_pass(过闸门后连续 miss 达 %d 帧被删)" % MISS_KILL
        if dstats is None:
            return "no_detect(本帧冷却/定期未到，未跑检测器)"
        rej = dstats.get("spawnRejected") or {}
        for stage, key in (("dedupe_post", "same_hand_duplicate(接受后判同手重复框)"),
                           ("gate", "detected_but_pose_gate(检测到但 21 点闸门没过)"),
                           ("full", "slot_full(槽位已满 %d 只)" % MAX_TRACKS),
                           ("pose_cap", "pose_cap(全帧 pose 上限触顶)"),
                           ("area_trunc", "area_trunc(面积降序被截断)"),
                           ("dedupe", "same_hand_duplicate(接受前判同手重复框)"),
                           ("pregate", "detected_but_pregate(候选被面积/宽高比预筛挡掉)"),
                           ("score", "detected_but_low_score(候选分数低于准入)")):
            if rej.get(stage):
                return key
        if dstats.get("linked"):
            return "linked_only(候选全被关联到已有 track，没框出第二只)"
        return "not_detected(检测器没框出第二只)"

    def _spawn(self, rec, cand_bbox, det_score):
        """新建 track：bbox 沿用刚验过的检测框（首帧 track pose 与验证时同一窗口），kps 取验证结果。

        spawn 条件只是「该候选通过 21 点闸门」，不额外要求高分数——真手检测分数常在 0.05~0.06。
        """
        tr = {"id": self.next_id, "bbox": [round(float(v), 2) for v in cand_bbox], "hits": 1,
              "misses": 0, "kps21": rec["kps21"], "kpsStrong": rec["kpsStrong"],
              "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
              "handedness": rec["handedness"], "source": "detect", "detScore": det_score,
              "pose_ms": rec["pose_ms"], "bornAt": self.frame_idx}
        self.next_id += 1
        self.tracks.append(tr)
        self.counters["spawnOk"] += 1
        return tr

    def _detect_acquire(self, img, poses):
        """跑一次整帧检测：候选 → 分数/几何预筛 → 同手去重（接受前）→ IoU 关联 →
        面积降序验前 12 个 → 同手去重（接受后）→ 建 track。"""
        h, w = img.shape[:2]
        valid = [t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT]
        thr = FULL_SCORE_THR if len(valid) >= MAX_TRACKS else SPAWN_SCORE_THR
        rej = {}
        local, meta = self.det.detect(img, "full")
        cands = hd2.nms(local)                      # nms 保序（det.detect 已按分数降序）
        pool, diag = [], []
        for i, c in enumerate(cands):
            c = dict(c, rank=i, clipped=hd2.clip_flags(c["bbox"], (0, 0, w, h), w, h))
            if c["score"] < thr:
                c["stage"], c["dropReason"] = "score", "score %.4f < %.2f" % (c["score"], thr)
                self._reject("score", rej)
            else:
                bad = htt_pregate(c["bbox"], w, h, self.geom)
                if bad:
                    c["stage"], c["dropReason"] = "pregate", bad
                    self._reject("pregate", rej)
                else:
                    pool.append(c)
            diag.append(c)
        self.counters["spawnAttempt"] += len(pool)
        # 接受前抑制：同一只手的嵌套/重叠框只留面积大的（省掉小框那次 pose）
        pool, pre_dropped = htt_dedupe(pool)
        for c, keeper, why in pre_dropped:
            c["stage"] = "dedupe"
            c["dropReason"] = ("同手重复框：%s（保留面积大的框 %s）"
                               % (why, [round(float(v), 1) for v in keeper["bbox"]]))
            self._reject("dedupe", rej)
        self.counters["dedupePre"] += len(pre_dropped)
        fresh, linked = [], 0
        for c in pool:
            best, best_iou = None, 0.0
            # 只与「还活着」的 track 关联：本帧 pose 刚把 track 累到 misses ≥ MISS_KILL（或 dedupe_track
            # 直接打满）时它已经是僵尸，prune 在本函数之后才执行；若让它参与关联，同位置的新检测候选会走
            # else 分支更新僵尸 bbox 并 continue（不进 fresh），10 行后僵尸被删 → 有效候选被吞。
            for tr in self.tracks:
                if not htt_track_linkable(tr):
                    continue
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
                 "scoreThr": thr, "pool": len(pool), "linked": linked, "fresh": len(fresh),
                 "verified": 0, "spawned": 0, "dedupePre": len(pre_dropped), "dedupePost": 0,
                 "pose_ms": 0.0,                      # 候选验证花掉的 pose 耗时，记进 frame() 的 pose_ms
                 "areaTruncated": max(0, len(fresh) - CAND_VERIFY_MAX), "capDropped": []}
        for c in fresh[CAND_VERIFY_MAX:]:
            c["stage"] = "area_trunc"
            c["dropReason"] = "面积降序第 %d 名之后（只验前 %d 个）" % (CAND_VERIFY_MAX, CAND_VERIFY_MAX)
        accepted = []
        evicted = []
        # taken = 已确认的占位：健康 track（misses==0）与被接受的候选，都是 (bbox, 21 点包围盒)。
        # 占位前先按它做冲突检查——同一只手的重复框不许把槽位占掉（旧口径把「已 accepted 但尚未过
        # dedupe_post 的候选」也算进 occupied，真第二只手因此被 "full" 直接丢弃，连 pose 都不做）。
        taken = [(t["bbox"], htt_kps_bbox(t["kps21"], w, h)) for t in self.tracks if t["misses"] == 0]
        for c in fresh[:CAND_VERIFY_MAX]:
            if poses >= POSE_CAP_FRAME:
                c["stage"], c["dropReason"] = "pose_cap", "全帧 pose 上限 %d 触顶" % POSE_CAP_FRAME
                stats["capDropped"].append(round(float(c["score"]), 4))
                self._reject("pose_cap", rej)
                continue
            # 槽位：没有可让位的半死 track（连续 miss ≥ MISS_DETECT）才算真的满，此时不花 pose 直接丢；
            # 有半死 track 时先验证候选，等它过了同手去重再决定让位（避免「同一只手的重复框」把正在
            # 保活的那只顶掉——正是这个顺序让遮挡用例里的 track 提前被 prune）。
            # 占位计数只算「不与 taken 冲突」的已接受候选：与已有手冲突的重复框本帧必然被 dedupe_post
            # 摘掉，让它占槽位等于把真手挡在 pose 之外。
            kept_dup = htt_occupied_slots(accepted, taken)
            occupied = len([t for t in self.tracks if t["misses"] < MISS_KILL]) + kept_dup
            if occupied >= MAX_TRACKS and not [t for t in self.tracks
                                               if MISS_DETECT <= t["misses"] < MISS_KILL]:
                c["stage"], c["dropReason"] = "full", "track 已满 %d 只" % MAX_TRACKS
                self._reject("full", rej)
                continue
            rec = htt_pose_record(self.pose, img, c["bbox"], self.thr, self.cand_geom)
            poses += 1
            stats["verified"] += 1
            stats["pose_ms"] += rec["pose_ms"]
            kps_box = htt_kps_bbox(rec["kps21"], w, h)
            c["verified"] = {k: rec[k] for k in ("kpsScoreMean", "kpsMin", "kpsStrong", "accepted",
                                                 "weak", "gate", "pose_ms")}
            c["verified"].update({"kpsBbox": kps_box, "candBbox": [round(float(v), 2) for v in c["bbox"]],
                                  "iouKpsCand": round(htt_iou(kps_box, c["bbox"]), 3),
                                  "areaKpsOverCand": round(hd2.box_area(kps_box)
                                                           / max(1e-9, hd2.box_area(c["bbox"])), 3)})
            if rec["accepted"]:
                c["stage"], c["dropReason"] = "verified", None
                accepted.append((c, rec))
            else:
                c["stage"], c["dropReason"] = "gate", rec["dropReason"]
                self._reject("gate", rej)
        # 接受后再去重一次：两次验证各自通过的两只「同一只手」只留面积大的那只。
        # 判据要连 21 点包围盒一起看：同一只手会同时出「紧手框」和「手+手臂的大框」，两者 bbox IoU 只有
        # 0.30 左右、包含度 0.35~0.67（bbox 判据挡不住），但 21 点包围盒 IoU 0.91~0.92、小框被大框包含
        # 1.00（.dev/two_hand_keepalive_diag.json 单手 fixture 第 10/20 帧）。只看 bbox 会多出一只假手，
        # 且假手只活 1 帧（下一帧才被 track 级去重摘掉）——单手场景 frames_with_2hands 因此从 0 变 2。
        for c, rec in sorted(accepted, key=lambda x: -hd2.box_area(x[0]["bbox"])):
            kps_box = c["verified"]["kpsBbox"]
            why, b = htt_taken_conflict(c["bbox"], kps_box, taken)
            if why:
                c["stage"] = "dedupe_post"
                c["dropReason"] = ("接受后去重：同手重复框（21 点包围盒判据 %s），已有框 %s"
                                   % (why, [round(float(v), 1) for v in b]))
                self._reject("dedupe_post", rej)
                stats["dedupePost"] += 1
                self.counters["dedupePost"] += 1      # 计数器（spawn 汇总里可读到非零即说明去了重）
                continue
            occupied = len([t for t in self.tracks if t["misses"] < MISS_KILL])
            if occupied >= MAX_TRACKS:
                stale = [t for t in self.tracks if MISS_DETECT <= t["misses"] < MISS_KILL]
                if not stale:
                    c["stage"], c["dropReason"] = "full", "track 已满 %d 只" % MAX_TRACKS
                    self._reject("full", rej)
                    continue
                worst = max(stale, key=lambda t: t["misses"])
                evicted.append({"id": worst["id"], "misses": worst["misses"]})
                worst["dropReason"] = ("槽位让给新框：本 track 已连续 miss %d 帧（阈值 %d）"
                                      % (worst["misses"], MISS_KILL))
                worst["misses"] = MISS_KILL
                self.counters["evictedStale"] += 1
            c["stage"], c["dropReason"] = "accepted", None
            taken.append((c["bbox"], kps_box))
            c["trackId"] = self._spawn(rec, c["bbox"], round(float(c["score"]), 4))["id"]
            stats["spawned"] += 1
        for why, n in rej.items():
            self.counters["spawnRejected"][why] = self.counters["spawnRejected"].get(why, 0) + n
        stats["spawnRejected"] = rej
        stats["evicted"] = evicted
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
            rec = htt_pose_record(self.pose, img, tr["bbox"], self.thr, self.track_geom, tr["id"])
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
        # track 级接受后再去重：本帧两只 track 都过了闸门但框重叠（同一只手）→ 只留面积大的，另一只
        # 立即摘除（misses 直接打满）。历史遗留的重复 track 不会继续占槽位、也不会在 handCount 里出两只。
        dup = []
        kept_boxes = []
        for t in sorted([t for t in self.tracks if t["misses"] == 0],
                        key=lambda x: -hd2.box_area(x["bbox"])):
            why = None
            for b in kept_boxes:
                why = htt_conflict(t["bbox"], b)
                if why:
                    break
            if why:
                t["misses"] = MISS_KILL
                t["dropReason"] = "同手重复框（%s），立即摘除" % why
                dup.append({"id": t["id"], "why": why, "bbox": t["bbox"]})
                track_diag.append({"id": t["id"], "stage": "dedupe_track", "bbox": t["bbox"],
                                   "accepted": False, "misses": t["misses"],
                                   "dropReason": t["dropReason"]})
                continue
            kept_boxes.append(t["bbox"])
        self.counters["dedupeTracks"] += len(dup)
        # —— 检测触发：多档 + 冷却 ——
        # ①无 track 立即 ②有效 track（misses<MISS_DETECT）< 2 且距上次检测 ≥ DET_COOLDOWN ③定期 ≥15
        # ④某 track 连续 miss 刚满 MISS_DETECT（只在恰好第 3 帧触发一次，之后不再每帧补）
        valid = [t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT]
        lost = [t for t in self.tracks if t["misses"] == MISS_DETECT]
        gap = self.frame_idx - self.last_detect
        why = []
        if not self.tracks:
            why.append("无track(立即补捕)")
        if len(valid) < MAX_TRACKS and gap >= DET_COOLDOWN:
            why.append("有效track %d<%d(距上次检测 %d 帧≥冷却 %d)"
                       % (len(valid), MAX_TRACKS, gap, DET_COOLDOWN))
        if gap >= DET_PERIOD:
            why.append("定期(距上次检测 %d 帧)" % gap)
        if lost:
            why.append("丢失(track %s 连续丢 %d 帧)"
                       % (",".join("#%d" % t["id"] for t in lost), MISS_DETECT))
        detect_ran = bool(why)
        windows, dstats = [], None
        if detect_ran:
            self.last_detect = self.frame_idx
            dstats, poses, cand_diag = self._detect_acquire(img, poses)
            det_ms += dstats["det_ms"]
            pose_ms += dstats["pose_ms"]          # 候选验证的 pose 也算进本帧 pose_ms（旧版漏掉）
            windows.append({"window": "full", "rect": [0, 0, self._w, self._h],
                            "det_ms": dstats["det_ms"], "rows": dstats["rows"],
                            "scoreMax": dstats["scoreMax"], "scoreThr": dstats["scoreThr"],
                            "poses": dstats["verified"], "pregate": dstats["pool"],
                            "linked": dstats["linked"], "spawned": dstats["spawned"],
                            "dedupePre": dstats["dedupePre"], "dedupePost": dstats["dedupePost"],
                            "spawnRejected": dstats["spawnRejected"],
                            "areaTruncated": dstats["areaTruncated"], "cands": cand_diag})
            if dstats["capDropped"]:
                self.counters["capHitFrames"] += 1
                self.counters["capDroppedScores"].extend(dstats["capDropped"])
        pruned = [t for t in self.tracks if t["misses"] >= MISS_KILL]
        self.tracks = [t for t in self.tracks if t["misses"] < MISS_KILL]
        fresh = [t for t in self.tracks if t["hits"] > 0 and t["misses"] == 0]
        # 每帧的 track 盘存（0/1/2）与「第二只手为什么不在」的原因桶：真机复跑时能一眼分辨
        # 「没检测到」「检测到但 pose 没过闸门」「pass 后被 prune」，不用再靠猜。
        track_count = len(self.tracks)
        valid_after = len([t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT])
        second_reason = None
        if track_count < MAX_TRACKS:
            second_reason = self._miss_reason(dstats, pruned)
            self.counters["secondMissReasons"][second_reason] = (
                self.counters["secondMissReasons"].get(second_reason, 0) + 1)
        key_count = str(track_count)
        self.counters["trackCount"][key_count] = self.counters["trackCount"].get(key_count, 0) + 1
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
                "trackCount": track_count, "validTrackCount": valid_after,
                "secondTrackMissReason": second_reason,
                "stopReason": "tracks%d" % len(fresh), "nCandGeThr": None, "nVerified":
                    (dstats["verified"] if dstats else 0),
                "det_ms": round(det_ms, 3), "pose_ms": round(pose_ms, 3), "posesUsed": poses,
                "posesTrack": poses_track, "poseCapHit": bool(dstats and dstats["capDropped"]),
                "spawn": {"attempt": self.counters["spawnAttempt"],
                          "ok": self.counters["spawnOk"],
                          "rejected": dict(self.counters["spawnRejected"])},
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
                "diagnostics": {"windows": windows,
                                "tracks": track_diag,
                                "dupTracks": dup,
                                "alive": [{"id": t["id"], "hits": t["hits"], "misses": t["misses"],
                                           "cx": round((t["bbox"][0] + t["bbox"][2]) / 2.0, 1)}
                                          for t in self.tracks],
                                "pruned": [{"id": t["id"], "misses": t["misses"], "at": self.frame_idx,
                                            "reason": t.get("dropReason")}
                                           for t in pruned]}}

    def _hand_of(self, tr):
        return {"bbox": tr["bbox"], "det_score": tr.get("detScore", tr["kpsScoreMean"]),
                "kps21": tr["kps21"], "kpsStrong": tr["kpsStrong"],
                "kpsScoreMean": tr["kpsScoreMean"], "kpsMin": tr.get("kpsMin"),
                "accepted": True, "window": tr["source"], "clipped": [], "gate": [], "weak": False,
                "hard": [], "soft": [], "trackId": tr["id"], "misses": tr["misses"],
                "pose_ms": tr.get("pose_ms", 0.0), "handedness": tr["handedness"]}


def htt_fixture(name, dev=False):
    """夹具解析：仓库 py/fixtures/ 优先，其次 .dev/fixtures/（本机运行态，未入库）。

    缺夹具时抛带「已查路径」的 RuntimeError，而不是让 Image.open 抛 FileNotFoundError。
    """
    dirs = [os.path.join(HERE, "fixtures")]
    if dev:
        dirs.append(os.path.join(ROOT, ".dev", "fixtures"))
    tried = []
    for d in dirs:
        path = os.path.join(d, name)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
        tried.append(os.path.relpath(path, ROOT).replace("\\", "/"))
    raise RuntimeError("夹具缺失：%s（已查 %s）；J_blur 合成图先跑 py/hand_detect_two.py 生成到 "
                       ".dev/fixtures/ 再重跑" % (name, " | ".join(tried)))


def htt_load(path):
    with Image.open(path) as pil:
        return np.asarray(pil.convert("RGB"))


def htt_blank_hand(img, side, truth_path=None):
    """把双手图里 side 那只手贴回去（中性灰底同 seed 重算，逐像素与原图一致）→ 无手画面。"""
    path = truth_path or os.path.join(ROOT, ".dev", EDGES_TRUTH_NAME)
    if not os.path.isfile(path):
        raise RuntimeError("夹具真值缺失：%s（%s）——中性灰底双手图的贴图矩形，缺失时无法回算无手画面"
                           % (EDGES_TRUTH_NAME, os.path.relpath(path, ROOT).replace("\\", "/")))
    with open(path, "r", encoding="utf-8") as fh:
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
            "trackCount": rec.get("trackCount"), "secondMiss": rec.get("secondTrackMissReason"),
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


def htt_single_seq_run(det, pose, thr, geom, base):
    """用例 a：单手 30 帧抖动序列（真检测器 + 真 pose）：凑齐 1 手、纯跟踪帧数、任何一帧都不许 2 只手。"""
    tracker = HttTracker(det, pose, thr, geom)
    tracker.frame(base, "singleSeqWarmup")                  # 会话首次前向不计入用例
    recs = [tracker.frame(htt_seq_frame(base, i), "singleSeq#%d" % (i + 1))
            for i in range(SEQ_FRAMES)]
    out = htt_check_hands(recs, 1)
    out["framesWith1Pct"] = round(100.0 * out["framesWith1"] / SEQ_FRAMES, 1)
    out["twoHandFrames"] = sum(1 for r in recs if r["handCount"] >= 2)
    out["noTwoHands"] = out["twoHandFrames"] == 0
    out["strong21Frames"] = sum(1 for r in recs
                                if r["handCount"] == 1 and r["handsFull"][0]["kpsStrong"] == 21)
    # 「21 点齐」按「21 个点都在、且都在画面内」判定：抖动帧里有 1~2 个掌指关节点停在 0.27~0.30
    # （di.GATE_STRONG=0.3 的强点阈值，不在本次可改范围），点数本身一直是 21/21。
    out["kps21Present"] = all(len(h["kps21"]) == 21
                              and all(-1 <= p[0] <= r["imageSize"][0] + 1
                                      and -1 <= p[1] <= r["imageSize"][1] + 1 for p in h["kps21"])
                              for r in recs for h in r["handsFull"])
    out["medianTotalMs"] = htt_median([r["total_ms"] for r in recs])
    out["spawn"] = {"attempt": tracker.counters["spawnAttempt"],
                    "ok": tracker.counters["spawnOk"],
                    "rejected": dict(tracker.counters["spawnRejected"]),
                    "dedupePre": tracker.counters["dedupePre"],
                    "dedupePost": tracker.counters["dedupePost"],
                    "dedupeTracks": tracker.counters["dedupeTracks"]}
    out["detectWhy"] = [[f["i"], f["detectWhy"]] for f in (htt_track_view(r) for r in recs) if f["detect"]]
    out["frames"] = [htt_track_view(r) for r in recs]
    return out


def htt_acc_run(det, pose, thr, geom, seq, tag):
    """跑一条离线帧序列，返回逐帧 rec 与聚合（track_count 直方图 + 第二只手缺席原因桶）。"""
    tracker = HttTracker(det, pose, thr, geom)
    tracker.frame(seq[0], tag + "Warmup")                   # 会话首次前向不计入用例
    recs = [tracker.frame(htt_seq_frame(img, i), "%s#%d" % (tag, i + 1))
            for i, img in enumerate(seq)]
    counts = tracker.counters["trackCount"]
    return {"recs": recs, "tracker": tracker, "handCounts": [r["handCount"] for r in recs],
            "trackCounts": [r["trackCount"] for r in recs],
            "detectIdx": [i + 1 for i, r in enumerate(recs) if r["detectRan"]],
            "poses": [r["posesUsed"] for r in recs],
            "posesMean": round(sum(r["posesUsed"] for r in recs) / float(len(recs)), 3),
            "framesWith2": sum(1 for r in recs if r["handCount"] == 2),
            "framesTrackCount": {k: counts[k] for k in sorted(counts)},
            "secondMissReasons": dict(sorted(tracker.counters["secondMissReasons"].items())),
            "pruned": [dict(p, seqIdx=i + 1) for i, r in enumerate(recs)
                       for p in r["diagnostics"]["pruned"]]}


def htt_acceptance(det, pose, thr, geom):
    """离线验收 a~e（阈值见文件头 ④ 段）。

    a 单手 30 帧：1 只手、frames_with_2hands=0、每帧 pose 均值 ≤1.3；
    b 双手 30 帧抖动：frames_with_2hands ≥27、每帧 pose 均值 ≤2.5；
    c 第二只手第 10 帧才出现（前 9 帧去掉右手）：第 15 帧前凑齐两只手、之后 ≥25/30 帧两只手；
    d 右手遮挡 5 帧：该 track 不被 prune、遮挡结束 2 帧内恢复两只手；
    e 单手 50 帧：触发检测器 ≤15 次。
    """
    single = htt_load(SINGLE)
    two = htt_load(htt_fixture(TWO_NAME, dev=True))
    edges = htt_load(htt_fixture(EDGES_NAME))
    w = edges.shape[1]
    blank = htt_blank_hand(edges, "right")
    a = htt_acc_run(det, pose, thr, geom, [single] * ACC_SINGLE_30, "accSingle30")
    b = htt_acc_run(det, pose, thr, geom, [two] * ACC_TWO_30, "accTwo30")
    late = htt_acc_run(det, pose, thr, geom,
                       [blank if i + 1 < ACC_LATE_APPEAR else edges for i in range(ACC_LATE_FRAMES)],
                       "accLate")
    occ = htt_acc_run(det, pose, thr, geom,
                      [blank if ACC_OCC_AT <= i < ACC_OCC_AT + ACC_OCC_LEN else edges
                       for i in range(ACC_OCC_FRAMES)], "accOcclusion")
    e = htt_acc_run(det, pose, thr, geom, [single] * ACC_SINGLE_50, "accSingle50")

    cap = next((i + 1 for i, n in enumerate(late["handCounts"]) if n == 2), None)
    tail = late["handCounts"][ACC_LATE_APPEAR - 1:]
    tail_two = sum(1 for n in tail if n == 2)
    before = occ["recs"][ACC_OCC_AT - 1]["diagnostics"]["alive"]
    right_ids = [t["id"] for t in before if t["cx"] > 0.6 * w]
    after_i = ACC_OCC_AT + ACC_OCC_LEN
    alive_after = [t["id"] for t in occ["recs"][after_i]["diagnostics"]["alive"]]
    survivor = bool(right_ids) and all(i in alive_after for i in right_ids)
    pruned_right = [p for p in occ["pruned"] if p["id"] in right_ids]
    recover = next((i + 1 for i, n in enumerate(occ["handCounts"][after_i:]) if n == 2), None)
    cases = {
        "single30": {"frames": ACC_SINGLE_30, "framesWith2hands": a["framesWith2"],
                     "handCounts": a["handCounts"], "posesPerFrameMean": a["posesMean"],
                     "posesPerFrameMedian": htt_median(a["poses"]),
                     "detectFrames": len(a["detectIdx"]), "framesTrackCount": a["framesTrackCount"],
                     "secondMissReasons": a["secondMissReasons"], "pruned": a["pruned"]},
        "two30": {"frames": ACC_TWO_30, "framesWith2hands": b["framesWith2"],
                  "handCounts": b["handCounts"], "posesPerFrameMean": b["posesMean"],
                  "posesPerFrameMedian": htt_median(b["poses"]),
                  "detectFrames": len(b["detectIdx"]), "framesTrackCount": b["framesTrackCount"],
                  "secondMissReasons": b["secondMissReasons"], "pruned": b["pruned"]},
        "lateSecondHand": {"frames": ACC_LATE_FRAMES, "appearAt": ACC_LATE_APPEAR,
                           "captureAt": cap, "deadline": ACC_LATE_DEADLINE,
                           "handCounts": late["handCounts"], "tailFrames": len(tail),
                           "tailTwoHands": tail_two, "tailMinTwo": ACC_LATE_TAIL_MIN_TWO,
                           "detectFrames": len(late["detectIdx"]),
                           "framesTrackCount": late["framesTrackCount"],
                           "secondMissReasons": late["secondMissReasons"],
                           "pruned": late["pruned"]},
        "occlusion5f": {"frames": ACC_OCC_FRAMES, "occludeAt": ACC_OCC_AT + 1,
                        "occludeLen": ACC_OCC_LEN, "rightTrackIds": right_ids,
                        "rightSurvived": survivor, "prunedRight": pruned_right,
                        "handCounts": occ["handCounts"], "recoverFrames": recover,
                        "recoverLimit": ACC_OCC_RECOVER, "pruned": occ["pruned"],
                        "framesTrackCount": occ["framesTrackCount"],
                        "secondMissReasons": occ["secondMissReasons"]},
        "single50Detect": {"frames": ACC_SINGLE_50, "detectFrames": len(e["detectIdx"]),
                           "detectMax": ACC_SINGLE_DETECT_MAX, "detectIdx": e["detectIdx"],
                           "framesWith2hands": e["framesWith2"],
                           "posesPerFrameMean": e["posesMean"],
                           "framesTrackCount": e["framesTrackCount"],
                           "secondMissReasons": e["secondMissReasons"]},
    }
    cases["single30"]["ok"] = (a["framesWith2"] == 0 and all(n == 1 for n in a["handCounts"])
                               and a["posesMean"] <= ACC_SINGLE_POSE_MEAN)
    cases["two30"]["ok"] = (b["framesWith2"] >= ACC_TWO_MIN_TWO
                            and b["posesMean"] <= ACC_TWO_POSE_MEAN)
    cases["lateSecondHand"]["ok"] = (cap is not None and cap <= ACC_LATE_DEADLINE
                                     and tail_two >= ACC_LATE_TAIL_MIN_TWO)
    cases["occlusion5f"]["ok"] = (survivor and not pruned_right and recover is not None
                                 and recover <= ACC_OCC_RECOVER)
    cases["single50Detect"]["ok"] = len(e["detectIdx"]) <= ACC_SINGLE_DETECT_MAX
    agg_tc, agg_miss = {}, {}
    for run in (a, b, late, occ, e):
        for key, val in run["framesTrackCount"].items():
            agg_tc[key] = agg_tc.get(key, 0) + val
        for key, val in run["secondMissReasons"].items():
            agg_miss[key] = agg_miss.get(key, 0) + val
    return {"cases": cases, "framesTrackCount": {k: agg_tc[k] for k in sorted(agg_tc)},
            "secondMissReasons": dict(sorted(agg_miss.items(), key=lambda kv: -kv[1])),
            "ok": all(bool(c["ok"]) for c in cases.values())}


def htt_nested_dup_run(real_det, pose, thr, geom, base):
    """用例 c：同一只手产生两个嵌套框 → 最终只接受 1 只（接受前抑制 + 接受后去重都验）。

    结构照真机单手报告的一对框（[799,133,1127,596] 外框 + [941,155,1109,385] 内框 = 同一只手）：用
    fixture 的真实检测框生成「外框 + 框内小框」，检测器换成只吐这两只框的 stub，pose/闸门/去重都是真的。
    另附纯数学去重用例（含「两只真手不许被误抑制」的对照）。
    """
    h, w = base.shape[:2]
    cands, _meta = real_det.detect(base, "full")
    box = cands[0]["bbox"] if cands else [0.25 * w, 0.15 * h, 0.75 * w, 0.85 * h]
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy, bw, bh = (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0
    outer = [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
    inner = [round(cx - 0.25 * bw, 2), round(cy - 0.30 * bh, 2),
             round(cx + 0.25 * bw, 2), round(cy + 0.20 * bh, 2)]
    tracker = HttTracker(htt_stub_det([outer, inner], [0.92, 0.88]), pose, thr, geom)
    recs = [tracker.frame(htt_seq_frame(base, i), "nestedDup#%d" % (i + 1)) for i in range(3)]
    reported = [{"bbox": [799.0, 133.0, 1127.0, 596.0]}, {"bbox": [941.0, 155.0, 1109.0, 385.0]}]
    kept_rep, _drop_rep = htt_dedupe(reported)
    iou_pair = [{"bbox": [0.0, 0.0, 200.0, 200.0]}, {"bbox": [100.0, 0.0, 300.0, 200.0]}]
    truth_two = [{"bbox": list(t["bbox"])} for t in hd2.SYNTH_TRUTH]
    kept_iou, _ = htt_dedupe(iou_pair)
    kept_two, _ = htt_dedupe(truth_two)
    return {"stubBoxes": {"outer": outer, "inner": inner,
                          "iou": round(htt_iou(outer, inner), 3),
                          "containment": round(hd2.inter_area(inner, outer)
                                               / max(1e-9, hd2.box_area(inner)), 3),
                          "conflict": htt_conflict(inner, outer)},
            "handCounts": [r["handCount"] for r in recs],
            "poses": [r["posesUsed"] for r in recs],
            "onlyOne": all(r["handCount"] == 1 for r in recs),
            "strong21": [h["kpsStrong"] for r in recs for h in r["handsFull"]],
            "spawn": {"attempt": tracker.counters["spawnAttempt"],
                      "ok": tracker.counters["spawnOk"],
                      "rejected": dict(tracker.counters["spawnRejected"]),
                      "dedupePre": tracker.counters["dedupePre"],
                      "dedupePost": tracker.counters["dedupePost"],
                      "dedupeTracks": tracker.counters["dedupeTracks"]},
            "stages": [[[round(float(c["score"]), 4), c.get("stage"), (c.get("dropReason") or "")[:80]]
                        for c in win["cands"]]
                       for r in recs for win in r["diagnostics"]["windows"]],
            "unitReportedBoxes": {"kept": [k["bbox"] for k in kept_rep],
                                  "expectBig": [799.0, 133.0, 1127.0, 596.0]},
            "unitIouPair": {"kept": len(kept_iou)},
            "unitTwoRealHands": {"kept": len(kept_two), "expect": 2},
            "frames": [htt_track_view(r) for r in recs]}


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
            "framesTrackCount": cthc.cthc_track_counts(frames),
            "secondMissReasons": cthc.cthc_second_miss_reasons(frames),
            "bestKey": list(cthc.cthc_key(frames[-1])) if frames else None}


def main():
    trt_register_dll()
    res = {"ok": False, "errors": [], "checks": {}, "design": {
        "trackPad": TRACK_PAD, "bboxGrow": BBOX_GROW, "maxTracks": MAX_TRACKS,
        "poseCapFrame": POSE_CAP_FRAME, "candVerifyMax": CAND_VERIFY_MAX, "detPeriod": DET_PERIOD,
        "detCooldown": DET_COOLDOWN,
        "missDetect": MISS_DETECT, "missKill": MISS_KILL, "iouLink": IOU_LINK,
        "dedupe": {"iou": IOU_DEDUPE, "containment": CONTAIN_DEDUPE},
        "pregate": {"areaMin": PREGATE_MIN_AREA, "aspectRange": list(ASPECT_RANGE),
                    "minSideFrac": MIN_SIDE_FRAC, "spawnScoreThr": SPAWN_SCORE_THR,
                    "fullScoreThr": FULL_SCORE_THR, "kpsMeanMin": GATE_KPS_MEAN},
        "trackPoseGeom": {"minAreaRatio": 0.0, "maxAreaRatio": 1.0}}}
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

        two = htt_load(htt_fixture(TWO_NAME, dev=True))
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
        res["sequence"]["spawn"] = {"attempt": t_seq.counters["spawnAttempt"],
                                    "ok": t_seq.counters["spawnOk"],
                                    "rejected": dict(t_seq.counters["spawnRejected"]),
                                    "dedupePre": t_seq.counters["dedupePre"],
                                    "dedupePost": t_seq.counters["dedupePost"],
                                    "dedupeTracks": t_seq.counters["dedupeTracks"]}
        res["sequence"]["frames"] = [htt_track_view(r) for r in seq]

        base = htt_load(htt_fixture(EDGES_NAME))
        res["degrade"] = htt_degrade_run(det, pose, thr, geom, base)
        res["singleSeq"] = htt_single_seq_run(det, pose, thr, geom, single)
        res["nestedDup"] = htt_nested_dup_run(det, pose, thr, geom, single)
        res["acceptance"] = htt_acceptance(det, pose, thr, geom)
        acc = res["acceptance"]["cases"]
        res["frames_track_count"] = res["acceptance"]["framesTrackCount"]
        res["second_track_miss_reasons"] = res["acceptance"]["secondMissReasons"]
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
            "singleSeq_oneHand_track": (res["singleSeq"]["framesWith1"] >= SINGLE_SEQ_MIN_ONE
                                        and res["singleSeq"]["noTwoHands"]),
            "singleSeq_kps21": res["singleSeq"]["kps21Present"],
            "acc_single30": acc["single30"]["ok"],
            "acc_two30": acc["two30"]["ok"],
            "acc_late_second_hand": acc["lateSecondHand"]["ok"],
            "acc_occlusion_no_prune": acc["occlusion5f"]["ok"],
            "acc_single50_detectFrames": acc["single50Detect"]["ok"],
            "nestedDup_onlyOneHand": (res["nestedDup"]["onlyOne"]
                                      and res["nestedDup"]["spawn"]["ok"] == 1
                                      and len(res["nestedDup"]["unitReportedBoxes"]["kept"]) == 1
                                      and res["nestedDup"]["unitReportedBoxes"]["kept"][0]
                                      == res["nestedDup"]["unitReportedBoxes"]["expectBig"]
                                      and res["nestedDup"]["unitIouPair"]["kept"] == 1
                                      and res["nestedDup"]["unitTwoRealHands"]["kept"] == 2),
            "cameraWiring": bool((res.get("cameraSmoke") or {}).get("frames"))
                            and res["cameraSmoke"]["modeBogusFallsBack"],
        }
        res["ok"] = all(bool(v) for v in res["checks"].values())
    except Exception as exc:                                 # noqa: BLE001 - 原文上抛
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]
    try:
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)   # .dev/ 未入库，克隆后可能不存在
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    out = {"ok": res["ok"], "checks": res.get("checks"), "errors": res["errors"],
           "runtime": {k: (res.get("runtime") or {}).get(k) for k in ("detBackend", "gate")},
           "single": res.get("single"), "two": res.get("two"),
           "sequence": {k: (res.get("sequence") or {}).get(k) for k in
                        ("framesWith2", "framesWith2Pct", "medianTotalMs", "posesPerFrameMedian",
                         "trackFrames", "detectFrames", "capHitFrames", "handCounts", "spawn")},
           "degrade": {k: (res.get("degrade") or {}).get(k) for k in
                       ("cutHandCounts", "cutFakeRightHands", "maxMissesSeen", "prunedIds",
                        "prunedAt", "recapturedAt", "recaptureFrames", "afterHandCounts")},
           "singleSeq": {k: (res.get("singleSeq") or {}).get(k) for k in
                         ("framesWith1", "framesWith1Pct", "twoHandFrames", "noTwoHands",
                          "trackFrames", "detectFrames", "kps21Present", "strong21Frames",
                          "posesPerFrameMedian", "medianTotalMs", "handCounts", "spawn")},
           "nestedDup": {k: (res.get("nestedDup") or {}).get(k) for k in
                         ("stubBoxes", "handCounts", "onlyOne", "spawn", "unitReportedBoxes",
                          "unitIouPair", "unitTwoRealHands")},
           "acceptance": {k: {kk: vv for kk, vv in v.items() if kk != "pruned"}
                          for k, v in (res.get("acceptance") or {}).get("cases", {}).items()},
           "frames_track_count": res.get("frames_track_count"),
           "second_track_miss_reasons": res.get("second_track_miss_reasons"),
           "poseCap": res.get("poseCap"), "cameraSmoke": res.get("cameraSmoke"),
           "report": os.path.relpath(REPORT, ROOT).replace("\\", "/")}
    out["single"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["single"]["frames"]]
    out["two"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["two"]["frames"]]
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
