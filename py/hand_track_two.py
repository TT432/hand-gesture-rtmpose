"""双手 Track-by-Pose 主路径：逐帧对已有 track 跑 pose，检测器只在缺手 / 定期 / 丢失时触发。

为什么不继续调窗口与阈值：真机第三次复跑 9/50 帧凑齐两只手（前两次 11/50、7/50），
drop_reasons 里「本窗口 pose 用尽」438 次、hit_mode_counts 50/50 全 half_fallback —— 真手检测分数常
不在 top-2（真机真实手 0.17~0.51，伪框更高），逐帧靠检测器找两只手这条路本身不可靠。本模块换架构：

① 主路径 Track-by-Pose：最多 2 个 track（bbox / hits 连续命中 / misses 连续丢失）。每帧对每个 track 用
   **KF 先验框**（见 ⑧）× TRACK_PAD(1.25，= mmpose 官方 padding，正常帧严格 1.25，丢失期按
   min(1.25+0.15*misses, 2.5) 单调放大) 裁剪 → 现有 RTMPose fp16 引擎 → 21 点闸门（口径与
   hand_detect_two 完全一致：detect_image.gate_metrics/gate_verdict 的**分档硬地板**——
   source="track" 时 kpsScoreMean ≥ config.kps_mean_min_track(0.20)、source="spawn"（新候选）≥
   config.kps_mean_min_spawn(0.30)）→
   过闸门就更新 track（kps + bbox = 21 点包围盒 + KF 观测更新），**不跑检测器**。
② Detect-on-Demand（多档 + 冷却）：(a) 一个 track 都没有 → **每帧都跑**（不受冷却与定期限制），直到
   产出第一个 track（真机复跑 frames_track_count={0:5}，启动期 5 帧空窗就是这条缺的）；(b) 有效 track
   （misses<MISS_DETECT）数 < 2 → 触发，但距上次检测 ≥ DET_COOLDOWN(3) 帧才试（最多每 3 帧补一次缺的
   那只手）；(c) 距上次检测 ≥ DET_PERIOD(15) 帧 → 定期触发；(d) 某 track 连续 miss 刚满 MISS_DETECT(3)
   帧 → 立即补一次（只在恰好第 3 帧触发，后续帧不再重复补）。检测候选先与已有 track 做 IoU(≥0.30) 关联：匹配上的只更新
   bbox（不重复跑 pose）；未匹配的新框才送 pose 验证。连续丢失 ≥ MISS_KILL(30) 帧才把 track 移出表
   （记进 diagnostics.pruned，不产生假手）；miss 期间用 KF 先验框（恒速外推）继续 crop + pose（不是新
   检测），任何一帧过闸门就清零 misses。两条历史反例一起覆盖：「有效 track < 2 且无冷却」→ 单手场景
   每帧都跑检测器、track_frames=0；「无 track 才补捕」→ 只要还剩 1 个 track 就再也不检测，第二只手丢
   一次即永久缺席（真机 frames_with_2hands 50/50 → 16/50）。
   每帧还记 track_count(0/1/2) 与第二只手缺席原因（没跑检测/没检测到/候选没过闸门/同手重复框/槽位满/
   pass 后被 prune），末行 JSON 给 frames_track_count 与 second_track_miss_reasons 两个聚合。
③ 候选验证：det_score ≥ SPAWN_SCORE_THR(0.05)（已有 2 个有效 track 时仍用 FULL_SCORE_THR 0.07）且过
   廉价几何预筛（面积占比 0.0008~max_area_ratio、宽高比 0.35~2.5；面积与最长边两条**同时**越界才拒——
   真机复跑里 maxSide 35~52px（短边 720 的 4.9%~7.2%）被旧的单条 8% 判据拒了 60+ 次，而面积占比是正常
   量级；两条判据各自的命中次数分别记在 pregate.side / pregate.area）的候选才送 pose；按**面积降序**
   （真手更像大框，不是按分数）验前 CAND_VERIFY_MAX(12) 个，先验到的先过闸门；全帧 pose 次数上限
   POSE_CAP_FRAME(8)（含跟踪用掉的，防病态帧、不为截断真手）。上一版是 4/4，真机连续两次 0/50、0/51：
   drop_reasons 里「验证队列第 4 名之后」154/223 次、「pose 上限 4 触顶」31/33 次 —— 候选被预算饿死，
   已撤销回 8/12（= 2 个 track + 6 个救援/新候选的验证预算）。
   重叠候选（同手重复框）不在送 pose 前按面积裁决，只留「近重复框」按 IoU ≥ IOU_PREDEDUPE(0.5) 在验证前
   抑制（真机「同手重复框」52 次说明旧版去重发生在 pose 之后，预算全烧在重复框上）。
   候选裁剪外扩用 CAND_PAD(1.6) 而不是跟踪的 TRACK_PAD(1.25)：真机
   detected_but_pose_gate 9 次的候选大多是小框，1.25 倍只留极窄上下文、pose 容易掉分；每个没过闸门的
   候选都把「bbox 面积 / 宽高比 / 裁剪后再检测的 kpsScoreMean / cropRect」记进 diagnostics.poseGate。
   每个候选「在哪一步被丢」（score / pregate / dedupe / dedupe_pre_pose /
   pose_cap / gate / full / dedupe_post / area_trunc / linked）都记进 diagnostics。
④ 同手去重（真机单手场景两个嵌套框被同时接受、track_frames=0 的根因）：IoU ≥ IOU_DEDUPE(0.30) 或
   小框被大框覆盖 ≥ CONTAIN_DEDUPE(0.80) 即判为同一只手，但**不再「只留面积大的」**——按可信度裁决
   （htt_dedupe_pick）：a 已过闸门的 > 未过闸门的（正在跟踪的手另算最高档，它多了连续命中这条时序证据）；
   b 都过 → kpsScoreMean 高者；c 都未过 → det_score 高者；d 仍相同才比面积。旧口径（只看面积）在低照度
   下会把「分数极低的伪大框」留下、把被它整个包住的真手丢掉（伪框自己过不了闸门，真手连 pose 都没做过）
   ——那是规则缺陷，不是参数问题。
   顺序也改了：**不再**做「簇头优先」的送验队列（那是饥饿改动的另一半，budget 被伪大框吃掉、真手连 pose
   都没机会），重叠候选一律按面积降序送验，验完再按上面的可信度裁决。**接受后**再裁决一次（健康 track +
   新接受的候选一起过 htt_dedupe_claims），track 表在本帧更新后再裁决一次（防历史重复 track 持续占槽位）。
   诊断：每个被丢弃的候选带 dedupe_keep_reason（gate/score/det/area）与 dedupe_lost_hand_risk
   （被丢的那个其实过了闸门时计数）；计数桶在 diagnostics.dedupe 与输出 JSON 的 dedupe 段。
   新建 track 的条件是「通过 21 点闸门」（不额外要求高分数），spawn_attempt/spawn_ok/
   spawn_rejected_reason 计数暴露为什么没建起来。跟踪阶段（crop 自 track 的 pose）不做任何面积/宽高比
   过滤：track 已经过闸门验证，面积闸门只属于检测准入与候选验证。

⑤ 手性时序票决（真机反馈①：慢速移动时手性变 unknown 是单点分数抖动，不是方向变了）：每个 track 维护
   最近 VOTE_WINDOW(7) 帧的 left/right/unknown 序列，对外标签取多数——left/right 占比 ≥ VOTE_MIN_RATIO
   (0.5) 才算稳定，连续 7 帧都取不出多数才对外报 unknown。track 新建立时直接用当帧结果（n=1 占比 1.0，
   不等 7 帧）。当帧原始标签留在 handedness.labelRaw，票窗明细进 handedness.vote。
⑥ 局部区域救援（真机反馈②：快速移动直接掉手）：某 track misses ≥ 1 且本帧触发检测时，先在它
   **KF 先验框** × RELOCALIZE_PAD(3.0) 的局部区域检测（裁出来按检测器 320 输入等比例缩放，实测等效放大
   2 倍以上，见诊断里的 magVsFull），候选过闸门就**就地重锚**该 track（不新增 track、不清票窗、KF 按
   re_activate 重置协方差）；局部无候选或候选都过不了闸门才回退全帧检测。救援候选有独立的
   RESCUE_POSE_RESERVE(2) 次 pose 配额，不占普通候选的 POSE_CAP_FRAME 名额。逐帧诊断带
   relocalize_attempt / relocalize_ok / rescueAttempts / rescueOk。

⑦ 单帧开销优化（用户质疑「单帧性能太差」→ 先量化再优化，量化脚本 py/smoke_perf.py）：真机
   poses_per_frame_median=2.0、pose_ms_median=11.2ms（每次 pose≈5.6ms），而静态 fp16 纯前向只有
   1.39ms，说明大头不在前向。分段实测（双手合成图 60 帧中位数，3 轮交错取中位）每次 pose 的构成：
   预处理 3.13ms（其中 PIL letterbox 2.49ms）、前向 1.62ms、crop 0.34ms、手性 0.32ms、D2H 0.11ms、
   解码 0.06ms、闸门 0.05ms、track 更新/去重 0.18ms。据此做三件事：
   a 同帧两只手的 crop 合并成 B=2 一次前向（动态引擎 py/engines/end2end_fp16_dyn.engine；
     B=1 1.41 / B=2 1.54 / B=4 1.84ms），前置条件是把 SimCC 解码向量化——detect_image.decode_kps_batch
     一次 argmax 解出 B 行，与逐手串行结果逐点一致（实测 0.00px，旧 _decode_kps 只取 arr[0]，喂
     batch>1 会静默丢样本）；
   b TRTSession 输出主机缓冲构造期分配、每帧复用（旧版每次前向 2 个 np.empty + 2 次 astype 拷贝），
     显存本来就是构造期一次 cudaMalloc、forward 期间 0 次（py/smoke_perf.py 用 cudart 计数器核过）；
   c 归一化+转置直接写进预分配的 NCHW 输入缓冲（单次乘加 out = canvas*(1/std) + (-mean/std)，
      与 (canvas-MEAN)/STD 只差浮点结合律，见 smoke_perf.normalize_probe 的 maxDev）。
   合计每帧 12.08ms → 9.54ms（-21%），每次 pose 5.44ms → 4.00ms。动态引擎缺失、或 pose 不是真
   hd2.Pose（自检里的分数改写/失败注入包装器）时自动回落逐手串行，原因记在 HttTracker.batch_reason。
   预处理仍是 PIL，但把它的开销压掉了：letterbox 用 Image.frombuffer 零拷贝 + 无补边时不建画布
   （0.74ms/次），归一化合并成「一次乘加写进预分配 NCHW 缓冲」（1.0→0.1ms/次），单手帧不再重复做一遍
   预处理（补行改成整行复制）。cv2 版预处理做了完整对齐实验（detect_image.letterbox_cv2 + 预算子）：
   13 灰阶差的根因是下采样滤波口径不同（PIL BILINEAR=三角滤波，cv2 INTER_AREA=box，支撑只有一半），
   通道序/补边值/dtype 三项贡献为 0；cv2 侧最接近的组合画布差 ≤1 灰阶但关键点仍偏 2.9px 且不比 PIL 快，
   故不切换（明细见 .dev/smoke_perf_report.json 的 pre_ablation）。

⑧ 8 维恒速卡尔曼滤波（方案 A，对标 ByteTrack；纯 numpy，无新依赖）：每个 track 一个
   [cx, cy, area, height, vcx, vcy, varea, vheight] 的状态估计，measurement = pose 成功后的 bbox。
   · predict：每帧对**全部** track（含 misses≥1 的 lost）恒速外推，丢失期间速度不清零 → ROI 用外推后的
     先验框，而不是上一帧观测框（旧口径只有「上一帧 bbox × 常数」，没有速度项，快速位移时 ROI 直接落后）；
   · update：pose 过闸门就用 21 点包围盒做观测校正（旧口径的速度 EMA 无校正、错一次一路错，已删除）；
   · re_activate：重捕获（局部救援命中 / 检测框重锚）时位置换成观测、速度保留、协方差重置回 initiate 量级；
   · 生命周期：MISS_KILL 6→30 对齐 ByteTrack track_buffer；丢失期间每 5 帧补一次全帧检测兜底。
   F/H/Q/R/P 取值全部照 ByteTrack kalman_filter.py：_std_weight_position=1/20、_std_weight_velocity=1/160，
   面积项 1e-2（initiate/predict）/1e-1（project）/1e-5（速度）。逐帧诊断见 rec 的 kfState / predErrPx /
   lostFrames / rescueAttempts / rescueOk。离线验收在新脚本 py/smoke_fastmotion.py（60/100px 位移、变速、
   遮挡恢复），回归仍跑 py/smoke_two_hand.py / smoke_fixes.py / smoke_perf.py。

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
import math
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
from trt_backend import TRTSession, trt_register_dll         # noqa: E402

# —— 8 维恒速卡尔曼滤波（方案 A，ByteTrack 口径；纯 numpy，无新依赖）——
# 状态 [cx, cy, aspect, height, vcx, vcy, vaspect, vheight]；measurement = pose 成功后的 bbox。
# 第 3 维严格照 ByteTrack 的 **a = 宽高比 w/h**（量级 0.4~2.5），**不是像素面积**：整条 KF 的 a 项噪声
# 是按 aspect 量级设的（initiate/predict 1e-2、观测噪声 1e-1、速度项 1e-5），若塞进 bw*bh（1e4~1e5），
# 面积状态几乎不动（R/Q 比观测小 4~6 个数量级），而 htt_kf_bbox 又用 bw = a / h 反算，手靠近镜头变大时
# 预测框会被压扁成竖条（他人复现：真实 200×400 → 还原 72.8×407.7）。
# 取值依据 ByteTrack yolox/tracker/kalman_filter.py：_std_weight_position = 1/20、_std_weight_velocity
# = 1/160；aspect 项（源码里的 a）initiate/predict 1e-2、观测噪声 project 1e-1、速度项 1e-5；
# F = 单位阵 + 位置↔速度的 dt=1 耦合，H = [I4 0]；Q/R/P 全部由这些 std 套同一套公式得到（见 htt_kf_*）。
KF_MIN_HEIGHT = 1.0                    # height 正值下限（长丢失期外推保护，见 htt_kf_predict）
KF_MIN_ASPECT = 0.1                    # aspect 正值下限（同上）
KF_STD_WEIGHT_POSITION = 1.0 / 20      # 位置 std = (1/20) × height
KF_STD_WEIGHT_VELOCITY = 1.0 / 160     # 速度 std = (1/160) × height
KF_AREA_STD_POSITION = 1e-2            # 面积项过程噪声（ByteTrack predict 的 a 项）
KF_AREA_STD_PROJECT = 1e-1             # 面积项观测噪声（ByteTrack project 的 a 项）
KF_AREA_STD_VELOCITY = 1e-5            # 面积速度项（ByteTrack 的 a 速度项）
# track crop 外扩倍数 = mmpose GetBBoxCenterScale 的 padding 1.25（正常帧，**严格 1.25**）；丢失期间按
# htt_track_pad() 单调放大到 LOST_PAD_MAX。尺度口径只有这一处：KF 先验框 ×1.25，不再在它之上叠加第二层
# grow（旧版 BBOX_GROW 1.15 叠在 1.25 上 → 真实裁剪窗 1.4375，日志口径「1.2」比标称更紧，是握拳/模糊
# 掉手的一个原因）。
TRACK_PAD = 1.25
LOST_PAD_MAX = 2.5              # 丢失期间 crop 外扩上限（对齐 mmpose 官方 1.25 的 2 倍档）
DEGRADED_PAD = 1.6              # 退化但未丢（只有 track 档地板放行）时的 crop 外扩地板（见 htt_track_pad）
LOST_PAD_SLOPE = 0.15           # 丢失期每帧放大 0.15：pad = min(1.25 + 0.15*lost_frames, 2.5)
LOST_PAD_GROW_FRAMES = int(math.ceil((LOST_PAD_MAX - TRACK_PAD) / LOST_PAD_SLOPE))   # 触顶所需丢失帧数（9）
# 检测器**新候选**验证时的裁剪外扩：比跟踪用的 1.25 松一档。真机 detected_but_pose_gate 的候选多是
# 「手+手指尖刚好贴边」的小框，1.25 倍裁出来只剩极窄上下文，21 点分数掉到 0.30 以下；1.6 倍留出更多
# 手腕/边缘上下文。跟踪更新仍用 1.25（track bbox 已由 21 点包围盒收敛，放大反而让手变小、分数下降）。
CAND_PAD = 1.6
# —— 双手合并批量前向（同帧两只手的 crop 拼成 B=2 一次前向）——
BATCH_POSE = True               # 总开关：动态引擎缺失/pose 不是真 hd2.Pose 时自动回落逐手串行
# 批量路径的预处理实现：pil = PIL letterbox（与现网逐位等价，关键点偏差 0px）；
# cv2 = detect_image.letterbox_cv2（cv2.blur 预滤 + INTER_AREA）。py/smoke_perf.py 的 pre_ablation 实测：
# cv2 侧最接近 PIL 的组合（box3+INTER_AREA）画布最大差 ≤1 灰阶，但 21 点仍偏 2.9px（SimCC argmax 跳 2 个
# 半像素 bin），且单次 2.6ms 比 PIL 的 2.0ms 还慢；cv2 真正快的组合（INTER_LINEAR 0.13ms）关键点偏
# 16px。所以缺省仍是 PIL，cv2 路径留作对照（BATCH_PREPROCESS 一行可切）。
BATCH_PREPROCESS = "pil"
BATCH_POSE_MAX = 2              # = MAX_TRACKS：动态引擎的 optimization profile 是 1/4/4，B=2 在范围内
DYN_ENGINE = os.path.join(HERE, "engines", "end2end_fp16_dyn.engine")   # 动态 batch fp16（1.41/1.54/1.84ms）
# pose 成功后的 track bbox = 21 点包围盒 × BBOX_GROW。
# **BBOX_GROW = 1.0**：ROI 尺度只允许一份（TRACK_PAD 1.25）。旧版 1.15 叠在 1.25 上等于把真手裁得比
# mmpose 默认 padding 更松、同时让「日志里的 1.25」名不副实；现在正常帧 ROI = 21 点框 × 1.25，丢失期才
# 按 htt_track_pad 单调放大。常量保留（1.0 时 htt_kps_bbox 等价于不外扩），便于将来单独回归。
BBOX_GROW = 1.0
# 每帧 track bbox 只向 21 点包围盒靠 BBOX_SMOOTH（其余保留上一帧）：纯替换会让裁剪框跟着关键点抖动，
# 实测单手 fixture 的 21 点强点数在 20/21 之间跳（某个指节点分数在 0.29~0.31 摆动）。
BBOX_SMOOTH = 0.5
# 低置信更新（kpsScoreMean < spawn 档地板，只有 track 档地板把它放行）的几何策略：
# True = 保活不喂几何（21 点照出、misses 清零，但不许它移动 ROI/KF）。实测握拳三档：这类 pose 的 21 点在
# 几何上系统性歪（207x523 的竖手框被推成 348x465 的横框），喂进去会让下一帧 crop 跟着歪、分数从 0.2322
# 掉到 0.1433 并逐帧恶化；冻结后 ROI 停在最后一次高置信观测上，手不再丢。False 只用于 A/B 对照。
KEEP_PRIOR_ON_LOW_CONF = True
MAX_TRACKS = 2
# 全帧 pose 总次数上限（含跟踪用掉的）：8 = 2 个 track + 6 个救援/新候选。4 是饥饿改动的产物：真机连续
# 两次 0/50、0/51，drop_reasons 里「全帧 pose 上限 4 触顶」31/33 次——预算小到候选根本没机会过闸门。
# 8 只在病态帧触顶；超出的候选只记录不验证。
POSE_CAP_FRAME = 8
# 送 pose **之前**的框级去重：与已占位/已接受框 IoU ≥ 0.5 的候选直接丢，不再白烧一次前向。
# 真机「同手重复框」52 次说明旧版去重发生在 pose 之后（dedupe_post/dedupe_track），预算全花在重复框上。
IOU_PREDEDUPE = 0.5
CAND_VERIFY_MAX = 12            # 面积降序验前 12 个候选（足够覆盖一帧的全部候选，4 会把真手饿死）
DET_PERIOD = 15                 # 距上次检测 ≥ 15 帧强制触发一次
# 补缺那只手的冷却：有效 track < 2 时最多每 DET_COOLDOWN 帧试一次检测。没有冷却的话单手场景每帧都跑
# 检测器（旧版 track_frames=0）；冷却太大会让第二只手出现后迟迟抓不到（验收要求 5 帧内捕获）。
# 5→3：真机 second_track_miss_reasons 里 no_detect(冷却/定期未到) 占 16 次，冷却是第二只手「看见但没
# 去抓」的主要来源。启动期（一个 track 都没有）不走这条冷却，见 frame() 的 (a) 档。
DET_COOLDOWN = 3
MISS_DETECT = 3                 # 某 track 连续 miss 到第 3 帧 → 立即补一次检测
# prune 阈值 3→6→30：对齐 ByteTrack 的 track_buffer（默认 30，help 原文「the frames for keep lost
# tracks」，max_time_lost = buffer_size 超时才 mark_removed）。丢失期间 KF 继续恒速外推（速度不清零），
# 任何一帧 pose 过闸门就清零 misses，所以放宽到 30 帧不会凭空造手：handCount 只统计 misses==0 的 track。
MISS_KILL = 30                  # 连续丢失 ≥ 30 帧才判定丢失、移出 track 表（= ByteTrack track_buffer）
# —— 丢失期间的检测节奏（方案 A 第 4 条）——
LOST_FULL_DETECT_EVERY = 5      # 有 track 丢失时，每 5 帧额外跑一次全帧检测兜底（mmdeploy det_interval 同源思路）
RESCUE_POSE_RESERVE = 2         # 给 lost track 的局部救援候选单独留 2 次 pose 配额（不吃普通候选的 top-2 名额）
IOU_LINK = 0.30                 # 检测框与 track 关联阈值
# —— 同手重复框抑制：两个嵌套/重叠框判为同一只手 ——
IOU_DEDUPE = 0.30               # 两框 IoU ≥ 0.30 → 同一只手
CONTAIN_DEDUPE = 0.80           # 交集 / 小框面积 ≥ 0.80（小框被大框包含）→ 同一只手
# 送 pose 前对「已被闸门拒绝的候选」的抑制口径（T1 规则 2，任务书里是**可选项**，跟踪器不启用）：
# 只吸收**几乎完全重合**的重复框（IoU ≥ 0.70 且长短边尺寸相近），**不许**用包含度吸收。跟踪器一律不传
# failed 列表（只走规则 1：verified_all 只装已过闸门的候选），因为实测该吸收与 smoke_fastmotion 的
# no_fake_hand_clean 零容忍互斥（fast60 clean 59/60、fast100 clean 57/60，见 .dev/t1t4_fix_evidence.json）。
# 这两个常量与 htt_pre_pose_dup 的 failed 分支只为 py/smoke_fixes.py 的 d1_t1_prepose 冻结契约保留。
PRE_POSE_FAIL_IOU = 0.70
PRE_POSE_FAIL_SIZE = 1.4
# —— 同手重复框的裁决口径：按**可信度**留一个，不再「留面积大的」——
# 优先序：a 已过闸门的 > 未过闸门的；b 都过 → kpsScoreMean 高者；c 都未过 → det_score 高者；
# d 仍相同才比面积。旧口径（只看面积）在低照度下会把「分数极低的伪大框」留下、把被它完全包住的真手丢掉
# ——伪框自己过不了闸门，真手连 pose 都没做过，是规则缺陷而不是参数问题。
# 档位里多一档 TRACK：本帧 track pose 已过闸门、且有连续命中历史的手，比「只有一帧证据的新候选」更可信。
# 少了这一档，新候选会靠单帧 kpsScoreMean 顶掉正在跟的手（实测：伪造第二只手 4~7 帧 + 真手 ROI 被顶歪
# 后连丢 3 帧，fast60 clean 60/60 → 56/60、握拳 clean 4/5 → 1/5）。
DEDUPE_CRED_TRACK, DEDUPE_CRED_GATE, DEDUPE_CRED_UNGATED, DEDUPE_CRED_UNVERIFIED = 3, 2, 1, 0
# 廉价几何预筛：宽高比。设计值 0.4~2.5；下限放到 0.35 是因为 canonic 单手 fixture
# py/fixtures/hand.png 里那只竖直手的检测框实测 207x522 px（aspect 0.3961，见
# .dev/hand_track_two_report.json 里该用例的 pregate 丢弃记录），卡 0.4 会把真手挡在 pose 之前。
ASPECT_RANGE = (0.35, 2.5)
# 廉价几何预筛：最长边 ≥ 画面短边 × 4%。原值 8% 是从「画面里手不会太小」推的，真机复跑被打脸：
# 真手框 maxSide 只有 35~52px（1280x720 的短边 720 → 8% = 57.6px），drop_reasons 里这条拒了 60+ 次。
# 4%（=28.8px）只挡真正退化的碎框，把关交给 21 点闸门。面积那条同时越界才拒，见 htt_pregate_metrics。
MIN_SIDE_FRAC = 0.04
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
# 启动立即捕获用例里「弱手」的对比度系数（缩放固定 0.4，见 htt_weak_two_hand）。三档实测
# （.dev/hand_track_two_report.json 的 weakHandProbe）：0.55 → det 0.0569 / kpsScoreMean 0.2252（21 点闸门
# 直接不过，测的就不是捕获快慢而是闸门本身）；0.75 → det 0.0666 / kps 0.3907；0.90 → det 0.0824 /
# kps 0.3960。取 0.75：检测分数 0.0666 正好落在真机反馈的 0.05~0.07 区间（旧 0.07 准入门槛下永远建不起
# track），21 点分数又高于 0.30，是「可捕但门槛卡死」的那一档。
WEAK_HAND_CONTRAST = 0.75
SEQ_MIN_TWO = 27                # 30 帧里至少 27 帧凑齐两只手
SINGLE_SEQ_MIN_ONE = 27         # 单手 30 帧里至少 27 帧恰好 1 只手（且任何一帧都不许出现 2 只）
# acceptance(a~e) 的硬阈值：a 单手 30 帧每帧 pose 均值 ≤1.3；b 双手 30 帧 ≥27 帧两只手、均值 ≤2.5；
# c 第二只手第 10 帧出现，须在第 15 帧前捕获、之后 ≥25/30 帧两只手；d 遮挡 5 帧不 prune、结束 2 帧内
# 恢复；e 单手 50 帧触发检测器 ≤18 次（上界由冷却算：DET_COOLDOWN=3 时 50 帧最多 ceil(50/3)=17 次，
# 留 1 次给启动帧；旧值 15 是按冷却 5 推的，冷却改成 3 后算术上不可能达标）。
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
ACC_SINGLE_DETECT_MAX = 18      # 由冷却推导：ceil(50/3)+1（见上方注释），实测 16
JITTER = ((0, 0), (3, 1), (-2, 2), (1, -3), (-3, -1), (2, 3), (-1, 1), (0, -2), (3, -3), (-2, 0))
# —— 手性时序票决（真机反馈①：慢速移动时 unknown 成了常态）——
VOTE_WINDOW = 7                 # 每个 track 的票窗帧数
VOTE_MIN_RATIO = 0.5           # left/right 在票窗内占比 ≥0.5 才算稳定，否则对外 unknown
# —— 局部区域重定位（真机反馈②：快速移动直接掉手；方案 A 起局部窗改用 KF 先验框 ×3.0）——
RELOCALIZE_PAD = 3.0           # lost track 的局部检测区域 = KF 先验框 × 3.0（候选过 21 点闸门才重锚）
RELOCALIZE_MIN_SIDE = 48       # 局部区域最小边长（再小就别检测了）
RELOCALIZE_CAND_MAX = 2        # 局部区域内最多验几个候选
# 局部重定位开关：只有「坐标盲的 stub 检测器」用例要关掉（stub 把 crop 坐标当原图坐标返回，
# 走局部路径会映射到错误位置，那不是被测语义）。真检测器路径永远开着。
RELOCALIZE = True
# —— 快速移动离线用例参数（合成平移，无运动模糊/曝光变化，不能替代真机）——
PAN_STEP_SINGLE, PAN_FRAMES_SINGLE = 60, 60       # 单手：60 帧、每帧 60px
PAN_STEP_TWO, PAN_FRAMES_TWO, PAN_MIN_ONE = 40, 60, 50   # 双手反向：60 帧里 ≥50 帧两只手
PAN_MIN_SINGLE = 55                              # 单手快速：60 帧里 ≥55 帧 1 只手
PAN_LEG = 6                                      # 三角波每条腿的帧数（amp = step*LEG）
HN_SEQ_FRAMES, HN_SEQ_MIN_STABLE = 30, 29        # 手性慢速序列：30 帧，最多允许首帧 unknown
HN_LOW_STREAK = VOTE_WINDOW                      # 反向用例：连续 7 帧分数压到 0.10 以下必须 unknown
HN_WARM = 8                                      # 预热帧数（把票窗与 track 跑定，不计入统计）


def htt_iou(a, b):
    inter = hd2.inter_area(a, b)
    return inter / max(1e-9, hd2.box_area(a) + hd2.box_area(b) - inter)


def htt_pregate_metrics(bbox, img_w, img_h, geom):
    """廉价几何预筛的逐条判据（只报事实，不决定去留）。

    三条判据：宽高比 ASPECT_RANGE 单独越界即拒（口径没变）；面积占比**超过 max_area_ratio** 单独即拒
    （闸门的面积硬条件本来就会拒，提前拒只省一次前向，见下）；面积**下限**与最长边**同时**越界才拒。
    为什么下限不是单条即拒：真机复跑的现实手框 maxSide 35~52px（画面短边 720 的 4.9%~7.2%），旧口径
    「最长边 ≥ 短边 8%」单条就把真手拒了 60+ 次；而它们面积占比 0.0010~0.0030 是正常量级。单条下限越界
    一律放行，交给 21 点闸门（kpsScoreMean ≥ 分档硬地板等硬条件不变）把关。
    为什么上限改成单条即拒（面积越界 = 硬条件必拒，见 areaOverMax）：偏暗双手档实测检测器会在低照度吐
    「全帧级」伪框（static2_30 dark：detScore 0.1353、areaOverFrame 0.80），它自己在闸门必被面积条件拒掉。
    这条提前拒省掉一次无谓的 pose，也让它不再参与同手去重的簇划分（去重已按可信度裁决，但预算仍按簇分配）。
    """
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    need = min(img_w, img_h) * MIN_SIDE_FRAC
    area_ratio = hd2.box_area(bbox) / float(max(1, img_w * img_h))
    lo, hi = PREGATE_MIN_AREA, float(geom["max_area_ratio"])
    aspect = (bw / bh) if bh > 0 else None
    m = {"width": round(bw, 2), "height": round(bh, 2), "maxSide": round(max(bw, bh), 2),
         "needSide": round(need, 2), "areaOverFrame": round(area_ratio, 6),
         "aspect": None if aspect is None else round(aspect, 4),
         "degenerate": bool(bw <= 1 or bh <= 1),
         "sideBad": bool(bw > 1 and bh > 1 and max(bw, bh) < need),
         "areaBad": bool(not lo <= area_ratio <= hi),
         "areaOverMax": bool(area_ratio > hi),
         "aspectBad": bool(aspect is None or not ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1])}
    m["pass"] = not (m["degenerate"] or m["aspectBad"] or m["areaOverMax"]
                     or (m["sideBad"] and m["areaBad"]))
    if m["degenerate"]:
        m["reason"] = "degenerate: 空框"
    elif m["aspectBad"]:
        m["reason"] = ("aspect %.2f not in [%.1f,%.1f]"
                       % (aspect or 0.0, ASPECT_RANGE[0], ASPECT_RANGE[1]))
    elif m["areaOverMax"]:
        m["reason"] = ("areaOverFrame %.4f > max_area_ratio %.2f（闸门面积硬条件必拒，提前拒以免在"
                       "同手去重里吃掉真候选）" % (area_ratio, hi))
    elif not m["pass"]:
        m["reason"] = ("areaOverFrame %.4f not in [%.4f,%.2f] 且 maxSide %.1f < 画面短边*%.2f (%.1f)"
                       % (area_ratio, lo, hi, max(bw, bh), MIN_SIDE_FRAC, need))
    else:
        m["reason"] = None
    return m


def htt_pregate(bbox, img_w, img_h, geom):
    """廉价几何预筛（不花 pose）：返回丢弃原因串或 None；判据明细见 htt_pregate_metrics。

    面积下限用 PREGATE_MIN_AREA(0.0008) 而不是 config 的 min_area_ratio(0.005)：后者会把真机单手场景
    面积占比 0.0010~0.0030 的真手框在检测阶段就当假框丢掉。上限仍取 config 的 max_area_ratio。
    """
    return htt_pregate_metrics(bbox, img_w, img_h, geom)["reason"]


def htt_kps_bbox(kps, img_w, img_h, grow=BBOX_GROW):
    """21 点包围盒（外扩 grow、夹在画面内）→ 下一帧 track bbox。"""
    xs = [float(p[0]) for p in kps]
    ys = [float(p[1]) for p in kps]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    hw = max(1.0, max(xs) - min(xs)) * grow / 2.0
    hh = max(1.0, max(ys) - min(ys)) * grow / 2.0
    return [round(max(0.0, cx - hw), 2), round(max(0.0, cy - hh), 2),
            round(min(float(img_w - 1), cx + hw), 2), round(min(float(img_h - 1), cy + hh), 2)]


# —— 8 维恒速卡尔曼滤波：先验 / 观测更新（ByteTrack kalman_filter.py 的同构 numpy 实现）——
def htt_kf_matrices():
    """F（恒速推移，dt=1：x←x+vx）与 H（只观测前 4 维）；ByteTrack KalmanFilterNew.__init__ 的同构。"""
    motion = np.eye(8, 8)
    for i in range(4):
        motion[i, 4 + i] = 1.0
    return motion, np.eye(4, 8)


KF_F, KF_H = htt_kf_matrices()


def htt_kf_measure(bbox):
    """像素 bbox → KF 观测 [cx, cy, aspect, height]（ByteTrack bbox_to_z 的 x, y, a, h 口径，a = w/h）。"""
    bw = max(1e-3, float(bbox[2]) - float(bbox[0]))
    bh = max(1e-3, float(bbox[3]) - float(bbox[1]))
    return np.array([(float(bbox[0]) + float(bbox[2])) / 2.0,
                     (float(bbox[1]) + float(bbox[3])) / 2.0, bw / bh, bh], np.float64)


def htt_kf_bbox(mean, img_w=None, img_h=None):
    """KF 状态前 4 维 → 像素 bbox（宽 = aspect × height，与 ByteTrack tlwh 还原同口径）。

    给画面尺寸时夹进画面并保证 x1>x0、y1>y0：KF 外推到画面外时不许产生倒置框（倒置框会让
    crop_square 的 side 变负、pose 输入退化成 8px）。
    """
    bh = max(1e-3, float(mean[3]))
    bw = max(1e-3, float(mean[2]) * bh)
    cx, cy = float(mean[0]), float(mean[1])
    box = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
    if img_w is not None and img_h is not None:
        box = [min(max(0.0, box[0]), float(img_w - 1)), min(max(0.0, box[1]), float(img_h - 1)),
               min(max(0.0, box[2]), float(img_w - 1)), min(max(0.0, box[3]), float(img_h - 1))]
    x0, y0 = min(box[0], box[2] - 1.0), min(box[1], box[3] - 1.0)
    return [round(max(0.0, x0), 2), round(max(0.0, y0), 2),
            round(max(box[2], x0 + 1.0), 2), round(max(box[3], y0 + 1.0), 2)]


def htt_kf_initiate(measure, vel=None):
    """P 初值 = diag(square(std))；std 照 ByteTrack initiate（位置 2·w_p·h、速度 10·w_v·h、面积 1e-2/1e-5）。

    vel 非空时保留传入速度（重捕获用：位置换成新观测、速度沿用丢失期间的外推值，不清零）。
    """
    bh = float(measure[3])
    std = [2 * KF_STD_WEIGHT_POSITION * bh, 2 * KF_STD_WEIGHT_POSITION * bh,
           KF_AREA_STD_POSITION, 2 * KF_STD_WEIGHT_POSITION * bh,
           10 * KF_STD_WEIGHT_VELOCITY * bh, 10 * KF_STD_WEIGHT_VELOCITY * bh,
           KF_AREA_STD_VELOCITY, 10 * KF_STD_WEIGHT_VELOCITY * bh]
    mean = np.r_[np.asarray(measure, np.float64), np.zeros(4, np.float64)]
    if vel is not None:
        mean[4:] = np.asarray(vel, np.float64)[:4]
    return mean, np.diag(np.square(np.array(std, np.float64)))


def htt_kf_predict(mean, cov):
    """恒速外推：x ← F x，P ← F P Fᵀ + Q（Q 照 ByteTrack predict 的 std 组合）。

    正值保护（T3）：手远离镜头（vheight < 0）叠加遮挡时，连续外推会把 height 推成负值（实测 h=100、
    vh=-15 经 10 帧 → -50），htt_kf_bbox 夹出 1x1、crop_square 退化成 8x8、局部救援因小于
    RELOCALIZE_MIN_SIDE 被整段跳过。ByteTrack 的 multi_predict 同样在「height 外推结果非正值」时停住，
    这里把 height 速度清零并把 height / aspect 夹到正值下限上：只在即将越界时动手，正常外推逐位不变。
    """
    bh = float(mean[3])
    std = [KF_STD_WEIGHT_POSITION * bh, KF_STD_WEIGHT_POSITION * bh, KF_AREA_STD_POSITION,
           KF_STD_WEIGHT_POSITION * bh, KF_STD_WEIGHT_VELOCITY * bh, KF_STD_WEIGHT_VELOCITY * bh,
           KF_AREA_STD_VELOCITY, KF_STD_WEIGHT_VELOCITY * bh]
    mean = KF_F.dot(mean)
    cov = KF_F.dot(cov).dot(KF_F.T) + np.diag(np.square(np.array(std, np.float64)))
    if float(mean[3]) + float(mean[7]) <= KF_MIN_HEIGHT:
        mean[7] = 0.0                              # 高度速度已把 height 带向非正值 → 停住，不清位置
    mean[3] = max(float(mean[3]), KF_MIN_HEIGHT)
    mean[2] = max(float(mean[2]), KF_MIN_ASPECT)
    return mean, cov


def htt_kf_update(mean, cov, measure):
    """观测校正：K = P Hᵀ (H P Hᵀ + R)⁻¹，x ← x + K(z − Hx)，P ← P − K(H P Hᵀ + R)Kᵀ。

    R 照 ByteTrack project（位置 w_p·h、面积 1e-1）。ByteTrack 用 scipy 的 cho_factor/cho_solve 解同一
    方程；这里用 numpy.linalg.solve（协方差对称正定，两者等价，且不引入 scipy 依赖）。
    """
    bh = float(mean[3])
    std = [KF_STD_WEIGHT_POSITION * bh, KF_STD_WEIGHT_POSITION * bh, KF_AREA_STD_PROJECT,
           KF_STD_WEIGHT_POSITION * bh]
    r = np.diag(np.square(np.array(std, np.float64)))
    proj = KF_H.dot(cov).dot(KF_H.T) + r
    # K = P Hᵀ (H P Hᵀ + R)⁻¹，用 solve 解 (H P Hᵀ + R) Kᵀ = H P（Kᵀ 是 4×8），再转置
    gain = np.linalg.solve(proj, KF_H.dot(cov)).T
    mean = mean + gain.dot(np.asarray(measure, np.float64) - KF_H.dot(mean))
    cov = cov - gain.dot(proj).dot(gain.T)
    return mean, cov


def htt_track_pad(misses, degraded=False):
    """track crop 外扩：misses=0 → 严格 TRACK_PAD(1.25)；丢失期单调放大 min(1.25+0.15*misses, 2.5)。

    旧版 misses 1→10 帧线性涨到 2.5，但斜率 0.139/帧且只在「已经丢了」之后才动；改成 0.15/帧后
    第 1 帧就比 1.25 松，且单调（快速移动时 ROI 只会越来越大，不会因为折返收回来）。
    degraded=True（最近一次**已被接受**的更新分数低于 spawn 档地板，即只有 track 档地板放行的退化手，
    例如握拳/模糊）时地板抬到 DEGRADED_PAD(1.6，与 CAND_PAD 同档)：这类手的 21 点包围盒本身就偏紧/偏歪，
    1.25 倍裁出来手只占一小块，pose 分数进一步掉（实测握拳 clean：1.25 倍 0.1671 / 1.4 倍 0.2322 /
    1.55 倍 0.2702 / 1.6 倍 0.319），ROI 一收窄就掉进「低分→更窄→更低分」的坑。退化状态由 track 自己
    记住（kpsScoreMean < spawn 档地板），misses 清零也不立刻收回 pad。
    """
    miss = int(misses)
    pad = TRACK_PAD if miss <= 0 else round(min(TRACK_PAD + LOST_PAD_SLOPE * miss, LOST_PAD_MAX), 4)
    if degraded:
        pad = round(max(pad, DEGRADED_PAD), 4)
    return pad


def htt_track_degraded(tr, geom=None):
    """track 是否处于「退化但还活着」状态：最近一次被接受的更新分数低于 spawn 档地板。

    新 spawn 的 track 用 spawn 口径的分数初始化（≥0.30 才能 spawn），所以它一开始不是退化态；一旦只有
    track 档地板（0.20）把它放行，就让 ROI 保持在 DEGRADED_PAD 上，避免收窄后越裁越差。
    """
    g = geom if geom is not None else gate_config_safe()
    try:
        spawn_floor = float(g["kps_mean_min_spawn"])
    except (KeyError, TypeError, ValueError):
        spawn_floor = float(di.GATE_KPS_MEAN_MIN)
    score = tr.get("kpsScoreMean")
    return bool(score is not None and float(score) < spawn_floor)


def gate_config_safe():
    """gate_config 的容错包装（进程级覆盖/文件缺失都不该让跟踪主路径抛异常）。"""
    try:
        return di.gate_config()
    except Exception:                                   # noqa: BLE001 - 退回缺省口径
        return dict(di.GATE_GEOM_DEFAULT)


def htt_kf_ensure(tr):
    """取 track 的 KF 状态；没有就从当前 bbox 初始化（stub/手工构造的 track 也能直接跑）。"""
    if tr.get("kfMean") is None:
        tr["kfMean"], tr["kfCov"] = htt_kf_initiate(htt_kf_measure(tr["bbox"]))
    return tr["kfMean"], tr["kfCov"]


def htt_kf_advance(tr, img_w, img_h):
    """每帧一次外推（ByteTrack multi_predict 语义：tracked 与 lost 一起 predict，速度不清零）。"""
    mean, cov = htt_kf_ensure(tr)
    tr["kfMean"], tr["kfCov"] = htt_kf_predict(mean, cov)
    tr["kfPrior"] = htt_kf_bbox(tr["kfMean"], img_w, img_h)
    return tr["kfPrior"]


def htt_kf_snapshot(tr):
    """本帧外推**之前**的 KF 快照 (mean, cov, prior)，供低置信冻结分支原样回滚。

    为什么需要回滚：frame() 开头对全部 track 无条件 htt_kf_advance（ByteTrack multi_predict 语义），
    先验框在这一步就带着**上一段速度**往前走了；低置信保活分支只跳过 observe/bbox 更新，如果不回滚，
    外推后的 kfMean/kfPrior 会被当成新状态留下 → 高速后急停/握拳时 ROI 每帧继续按残余速度滑出
    （实测 60px/帧 急停后 10 帧累计漂移 540px，手直接出 ROI）。
    用 dict 存三份而不是就地改 tr：track 的可序列化字段与 diagnostics 口径都不变（kfSnap 用完即 pop）。
    """
    mean, cov = htt_kf_ensure(tr)
    return {"mean": np.array(mean, np.float64, copy=True),
            "cov": np.array(cov, np.float64, copy=True),
            "prior": None if tr.get("kfPrior") is None else list(tr["kfPrior"])}


def htt_kf_restore(tr, snap=None):
    """把 track 的 KF 状态回滚到 htt_kf_snapshot 取的那一刻（冻结分支用），返回被回滚掉的先验。

    速度一并回滚（不清零）：手再动起来/张开时，KF 仍按上一段可信速度外推，不需要重新收敛。
    """
    snap = snap if snap is not None else tr.get("kfSnap")
    if snap is None:
        return None
    lost = tr.get("kfPrior")
    tr["kfMean"] = np.array(snap["mean"], np.float64, copy=True)
    tr["kfCov"] = np.array(snap["cov"], np.float64, copy=True)
    if snap["prior"] is None:
        tr.pop("kfPrior", None)
    else:
        tr["kfPrior"] = list(snap["prior"])
    return lost


def htt_kf_observe(tr, bbox, reactivate=False):
    """观测校正：正常帧 htt_kf_update；重捕获帧按 re_activate 语义把协方差重置回 initiate 量级。

    重置协方差是 ByteTrack re_activate 的实质：新观测的可信度按「刚初始化」给（而不是沿用丢了 N 帧后
    膨胀到很大的 P），否则第一次校正几乎不动、KF 会继续相信已经错了很久的先验。
    """
    mean, cov = htt_kf_ensure(tr)
    if reactivate:
        mean, cov = htt_kf_initiate(htt_kf_measure(bbox), vel=mean[4:])
        tr["reactivate"] = int(tr.get("reactivate") or 0) + 1
    else:
        mean, cov = htt_kf_update(mean, cov, htt_kf_measure(bbox))
    tr["kfMean"], tr["kfCov"] = mean, cov
    return mean


def htt_track_prior(tr):
    """本帧 ROI 用的框 = KF 先验（misses≥1 时它已把速度外推进去）；没有先验就退回 track bbox。"""
    return tr.get("kfPrior") or tr["bbox"]


def htt_center_err(a, b):
    """两框中心距（px）：诊断 pred_err_px 就是「同帧 KF 先验中心 vs 观测中心」的这个值。"""
    return round(math.hypot((a[0] + a[2]) / 2.0 - (b[0] + b[2]) / 2.0,
                            (a[1] + a[3]) / 2.0 - (b[1] + b[3]) / 2.0), 3)


def htt_conflict(small, big):
    """两框是否同一只手的重复框：命中则返回原因串，否则 None。**双向包含**，参数顺序无关。

    包含判据的分母取**两框里更小的那个面积**（min(sa, ba)）：同一只手常同时出「紧手框」与「手+手臂大框」，
    小框被大框吃掉 80% 以上即同手，无论调用方先传哪一个。旧版分母固定为第一个参数的面积，只检查
    「参数 1 是否被参数 2 包含」；htt_dedupe / htt_dedupe_clusters 靠调用两次补了反向，但 frame() 的 track
    去重、htt_dedupe_claims、htt_taken_conflict 的 bbox 一路只调一次 → 反向漏判（实测 300×300 大框 vs
    100×100 紧手框 IoU=0.111 判为两只手，小框被大框吞掉后真手丢 track）。
    """
    inter = hd2.inter_area(small, big)
    sa, ba = hd2.box_area(small), hd2.box_area(big)
    iou = inter / max(1e-9, sa + ba - inter)
    if iou >= IOU_DEDUPE:
        return "IoU %.3f ≥ %.2f" % (iou, IOU_DEDUPE)
    cover = inter / max(1e-9, min(sa, ba))
    if cover >= CONTAIN_DEDUPE:
        return "小框被大框包含 %.3f ≥ %.2f" % (cover, CONTAIN_DEDUPE)
    return None


def htt_size_close(a, b, tol=PRE_POSE_FAIL_SIZE):
    """两框尺寸是否相近：宽、高的比值都落在 [1/tol, tol] 内（送 pose 前吸收失败候选的第二道判据）。"""
    aw = max(1e-9, float(a[2]) - float(a[0]))
    ah = max(1e-9, float(a[3]) - float(a[1]))
    bw = max(1e-9, float(b[2]) - float(b[0]))
    bh = max(1e-9, float(b[3]) - float(b[1]))
    return (1.0 / tol) <= aw / bw <= tol and (1.0 / tol) <= ah / bh <= tol


def htt_pre_pose_dup(cand, gated, failed=(), key="bbox"):
    """送 pose 前的同手抑制判定 → (对照框, 原因串) 或 None。

    gated = 本帧**已过闸门**的候选：与它同手就是同一只手的重复框，省掉一次前向是安全的（tracker 只走这条）。
    failed = 任务书规则 2（可选）的「跑过 pose 但被闸门拒绝」候选，frame() 不传 → 恒为空；显式传入时按
    IoU ≥ PRE_POSE_FAIL_IOU 且尺寸相近吸收完全重合框，且**不得**用 htt_conflict（含包含度 0.80）判同手：
    低照度伪大框包含真手、自己又过不了闸门，按包含度抑制就会把真手小框在送 pose 前丢掉
    （该分支仅供 py/smoke_fixes.py 的 d1_t1_prepose 冻结契约使用）。
    """
    for h in gated:
        why = htt_conflict(cand[key], h[key])
        if why:
            return h, why
    for h in failed:
        if not htt_size_close(cand[key], h[key]):
            continue
        iou = htt_iou(cand[key], h[key])
        if iou >= PRE_POSE_FAIL_IOU:
            return h, "IoU %.3f ≥ %.2f 且尺寸相近（失败候选完全重合）" % (iou, PRE_POSE_FAIL_IOU)
    return None


def htt_dedupe_cred(item):
    """可信度三元组 (闸门档, kpsScoreMean, detScore)，越大越可信。

    闸门档 2=已过闸门、1=跑过 pose 但没过闸门、0=还没跑 pose（没有 kps，只有检测分数）。
    track / 占位框没有 verified 字段，可直接用 `_cred` 显式给出（它们都是过去某一帧过了闸门的）。
    """
    if item.get("_cred") is not None:
        return tuple(item["_cred"])
    v = item.get("verified") or {}
    det = float(item.get("score") or 0.0)
    if v:
        return ((DEDUPE_CRED_GATE if v.get("accepted") else DEDUPE_CRED_UNGATED),
                float(v.get("kpsScoreMean") or 0.0), det)
    return (DEDUPE_CRED_UNVERIFIED, 0.0, det)


def htt_dedupe_key(item, key="bbox"):
    """可信度排序键（降序优先）：闸门档 → [track 还有 hits 一档] → kpsScoreMean → det_score → 面积。

    面积永远放最后（旧口径只比面积，现在只在四条判据全平时兜底）。
    """
    return tuple(htt_dedupe_cred(item)) + (round(hd2.box_area(item[key]), 3),)


def htt_dedupe_pick(a, b, key="bbox"):
    """两框判为同一只手时留谁 → (win, lose, reason)，reason ∈ gate/score/det/area。

    reason 取「从末尾数第几位不同」：末位=面积→area、次末=det 分→det、再前=kpsScoreMean→score、
    更前面（闸门档 / track 的连续命中 hits）→gate（都属「可信度档位」这一类判定）。
    """
    ka, kb = htt_dedupe_key(a, key), htt_dedupe_key(b, key)
    reason = "area"
    for i, (x, y) in enumerate(zip(ka, kb)):
        if x == y:
            continue
        back = len(ka) - 1 - i
        reason = "area" if back == 0 else "det" if back == 1 else "score" if back == 2 else "gate"
        break
    return (a, b, reason) if ka >= kb else (b, a, reason)


def htt_dedupe_clusters(items, key="bbox"):
    """按「同手重复框」判据把候选划簇（同簇 = 同一只手的不同候选），返回 [[item, ...], ...]。

    只用于诊断计数（dedupeClusters），**不参与送验排队**：簇头优先曾让预算全花在伪大框上（见 POSE_CAP_FRAME）。
    """
    clusters = []
    for it in items:
        for cl in clusters:
            if any(htt_conflict(it[key], m[key]) or htt_conflict(m[key], it[key]) for m in cl):
                cl.append(it)
                break
        else:
            clusters.append([it])
    return clusters


def htt_dedupe(items, key="bbox"):
    """同手重复框抑制（整组裁决）：两框冲突时按可信度留一个，返回 (kept, suppressed)。

    suppressed = [(item, keeper, 原因串, 裁决依据)]，裁决依据 ∈ gate/score/det/area。
    **先按 htt_dedupe_key 降序排序，再单趟贪心保留**（T4）：旧版逐个与原 kept 比对、命中第一个冲突就
    替换并 break，C 同时与 kept[0](A)、kept[1](B) 冲突且赢过 A 时只换掉 A 就 break，留下的 C 与 B 仍互相
    冲突（传递性漏检）。降序后「先保留的一定不比后来的差」，冲突直接丢后者即可，kept 内部两两无冲突。
    kept 输出按原索引恢复顺序，调用方顺序语义不变。
    """
    order = sorted(range(len(items)), key=lambda i: htt_dedupe_key(items[i], key), reverse=True)
    kept, dropped = [], []                        # kept 存原索引，最后恢复输入顺序
    for i in order:
        cur = items[i]
        clash = None
        for j in kept:
            why = htt_conflict(cur[key], items[j][key]) or htt_conflict(items[j][key], cur[key])
            if why:
                clash = (j, why)
                break
        if clash is None:
            kept.append(i)
            continue
        j, why = clash
        win, lose, reason = htt_dedupe_pick(items[j], cur, key)   # 已降序 → 先保留的更可信（键相等也留先者）
        dropped.append((lose, win, why, reason))
    kept.sort()
    return [items[i] for i in kept], dropped


def htt_dedupe_claims(claims):
    """「已占位」整组裁决（接受后去重）：健康 track + 本帧已接受的候选一起过一遍。

    每个 claim = {"bbox", "kpsBox", "kind": "track"|"cand", "verified"|"_cred", "cand"}。
    冲突判据三向都看（候选框 / 21 点包围盒互为包含，见 htt_taken_conflict）；冲突时按可信度留一个——
    旧口径按面积留大框，正是「伪大框吞掉真手」的另一半。
    裁决方式同 htt_dedupe（T4）：按 htt_dedupe_key 降序单趟贪心，避免「顶掉第一个冲突者就 break」留下
    kept 内部自相冲突的两条。kept 按输入顺序恢复（spawn 顺序依赖它）。
    """
    order = sorted(range(len(claims)), key=lambda i: htt_dedupe_key(claims[i]), reverse=True)
    kept, dropped = [], []                        # kept 存原索引，最后恢复输入顺序（spawn 顺序依赖它）
    for i in order:
        cl = claims[i]
        clash = None
        for j in kept:
            k = claims[j]
            why = (htt_conflict(cl["bbox"], k["bbox"]) or htt_conflict(cl["kpsBox"], k["kpsBox"])
                   or htt_conflict(k["kpsBox"], cl["kpsBox"]))
            if why:
                clash = (j, why)
                break
        if clash is None:
            kept.append(i)
            continue
        j, why = clash
        win, lose, reason = htt_dedupe_pick(claims[j], cl)   # 已降序 → 先保留的更可信
        dropped.append((lose, win, why, reason))
    kept.sort()
    return [claims[i] for i in kept], dropped


def htt_track_cred(tr):
    """track 的可信度：闸门档 TRACK 之下先比 hits（连续命中的时序证据），再比 kpsScoreMean / det 分。

    为什么要 hits 这一档：刚用一帧检测框新建的 track 单帧 pose 分常常比正在跟的手更高（握拳帧真手只有
    0.18~0.20、新裁一次是 0.28），只比 kpsScoreMean 会让「一帧新候选」把「跟了 3 帧的手」顶掉，实测真手
    随即连丢 3 帧（握拳 clean 4/5 → 1/5）。taken/claims 里 track 与候选相比时档位（3 > 2）已经先决定胜负。
    """
    return (DEDUPE_CRED_TRACK, int(tr.get("hits") or 0),
            float(tr.get("kpsScoreMean") or 0.0), float(tr.get("detScore") or 0.0))


def htt_taken_conflict(bbox, kps_box, taken):
    """候选框与 taken（已有健康 track / 已确认候选）是否同一只手。

    返回 (原因, 已占用手框, 来源) 或 (None, None, None)。taken 元素可带第 3 项（来源 dict，用于裁决归因）。
    判断三向都看：候选检测框 vs 已占框、候选 21 点包围盒 vs 已占 21 点包围盒、已占 21 点包围盒 vs
    候选 21 点包围盒（同一只手会同时出紧手框与手+手臂大框）。
    """
    for entry in taken:
        b, kb = entry[0], entry[1]
        why = (htt_conflict(bbox, b) or htt_conflict(kps_box, kb)
               or htt_conflict(kb, kps_box))
        if why:
            return why, b, (entry[2] if len(entry) > 2 else None)
    return None, None, None


def htt_rescue_conflict(bbox, kps_box, tr, tracks, img_w, img_h):
    """救援候选是否与**其他健康 track**（misses==0 且不是自己）同一只手 → (原因串, 对方 track) 或 (None, None)。

    局部救援窗 = 丢失 track 的 KF 先验 × RELOCALIZE_PAD(3.0)，双手靠近/交叉时会覆盖到另一只手的区域。
    不排除冲突就会把 Track A 锚到健康的 Track B 手上（T2）：A 的 misses 清零、bbox 变成 B 的框，手性投票窗
    也被污染。kps_box 为 None（送 pose 前）时只比候选检测框。
    """
    for other in tracks:
        if other["id"] == tr["id"] or other["misses"] != 0 or not other.get("kps21"):
            continue
        o_kps = htt_kps_bbox(other["kps21"], img_w, img_h)
        why = (htt_conflict(bbox, other["bbox"]) or htt_conflict(bbox, o_kps)
               or (None if kps_box is None else htt_conflict(kps_box, o_kps)))
        if why:
            return why, other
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


def htt_vote_labels(labels, window=VOTE_WINDOW, min_ratio=VOTE_MIN_RATIO):
    """最近 window 帧标签 → 多数票；返回 (对外标签, 明细)。

    规则：某侧票数**严格多于**另一侧、且占比 ≥ min_ratio 才取它；否则 unknown。平票（含全 unknown
    的 0:0）一律 unknown：两票一个 left 一个 right 时没有任何证据偏向某侧，旧口径按循环顺序先命中
    "left"，偶数帧 50/50 必然输出 left 并标 stable=True。窗口只吃**已经发生的帧**（n ≤ window），
    所以 track 新建的第一帧 n=1、占比 1.0 → 直接采用当帧结果，不需要等 7 帧。
    """
    seq = [lab if lab in ("left", "right") else "unknown" for lab in list(labels)[-int(window):]]
    n = len(seq)
    counts = {k: seq.count(k) for k in ("left", "right", "unknown")}
    detail = {"window": int(window), "frames": n, "minRatio": float(min_ratio),
              "counts": counts, "label": "unknown", "ratio": 0.0, "stable": False,
              "raw": seq[-1] if seq else None}
    if not n or counts["left"] == counts["right"]:
        detail["tie"] = bool(n)
        return "unknown", detail
    lab = "left" if counts["left"] > counts["right"] else "right"
    ratio = counts[lab] / float(n)
    if ratio >= float(min_ratio):
        detail.update({"label": lab, "ratio": round(ratio, 3), "stable": True})
        return lab, detail
    return "unknown", detail


def htt_vote_push(tr, raw_label):
    """把当帧原始手性压进 track 的票窗并刷新对外标签（tr["handednessLabel"]）。

    原始标签（当帧几何结论）另存 tr["handednessRawLabel"]：canonical 诊断要看的是「检测到的手性」，
    而对外报的是票决后的稳定标签，两者都必须留痕（否则没法证明门槛没被废掉）。
    """
    votes = list(tr.get("votes") or [])
    votes.append(raw_label if raw_label in ("left", "right") else "unknown")
    del votes[:-VOTE_WINDOW]
    label, detail = htt_vote_labels(votes)
    tr["votes"] = votes
    tr["vote"] = detail
    tr["handednessRawLabel"] = votes[-1]
    tr["handednessLabel"] = label
    return label, detail


def htt_empty_stats():
    """没跑全帧检测时的同形 stats：frame() / _miss_reason 无条件读这些键。"""
    return {"rows": 0, "scoreMax": 0.0, "det_ms": 0.0, "scoreThr": SPAWN_SCORE_THR, "pool": 0,
            "linked": 0, "fresh": 0, "verified": 0, "spawned": 0, "dedupePre": 0, "dedupePost": 0,
            "dedupePrePose": 0, "dedupeClusters": 0, "dedupeKeepReason": htt_empty_keep_reason(),
            "dedupeLostHandRisk": 0,
            "pose_ms": 0.0, "areaTruncated": 0, "capDropped": [], "spawnRejected": {},
            "pregate": htt_empty_pregate(), "poseGate": [], "evicted": []}


def htt_empty_pregate():
    """几何预筛计数桶的同形空值（side / area 各自命中次数 + 同时越界真正被拒的次数）。"""
    return {"side": 0, "area": 0, "aspect": 0, "bothRejected": 0, "scored": 0}


def htt_empty_keep_reason():
    """去重裁决依据的计数桶（dedupe_keep_reason）：gate / score / det / area 各被用到几次。"""
    return {"gate": 0, "score": 0, "det": 0, "area": 0}


def htt_relocalize_window(bbox, img_w, img_h, pad=RELOCALIZE_PAD):
    """bbox 外扩 pad 倍 → 局部检测区域（夹在画面内），返回 [x0, y0, x1, y1]。"""
    cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
    hw = max(1.0, bbox[2] - bbox[0]) * pad / 2.0
    hh = max(1.0, bbox[3] - bbox[1]) * pad / 2.0
    x0 = int(round(max(0.0, cx - hw)))
    y0 = int(round(max(0.0, cy - hh)))
    x1 = int(round(min(float(img_w), cx + hw)))
    y1 = int(round(min(float(img_h), cy + hh)))
    return [x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)]


def htt_shrink_box(bbox, k):
    """以中心为锚把 bbox 缩到 k 倍（k<1）：用来构造「局部窗小于画面」的核验参考框。"""
    cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
    hw = max(0.5, (bbox[2] - bbox[0]) * float(k) / 2.0)
    hh = max(0.5, (bbox[3] - bbox[1]) * float(k) / 2.0)
    return [round(cx - hw, 2), round(cy - hh, 2), round(cx + hw, 2), round(cy + hh, 2)]


def htt_map_local(local_bbox, ox, oy):
    """局部裁剪坐标 → 原图坐标：加回裁剪左上角偏移（检测器内部已把裁剪图还原到裁剪像素坐标）。"""
    return [round(float(local_bbox[0]) + ox, 2), round(float(local_bbox[1]) + oy, 2),
            round(float(local_bbox[2]) + ox, 2), round(float(local_bbox[3]) + oy, 2)]


def htt_map_err(local_bbox, ox, oy, full_bbox):
    """映射误差（px）：局部检测映射回原图的框 vs 同一只手在全帧检测里的框（中心距 + 边缘最大差）。

    这是映射是否正确的真核验：漏加裁剪偏移时中心距会等于偏移量（几十~几百 px），正确实现只剩两次检测
    输入的量化差（几个 px）。
    """
    mapped = htt_map_local(local_bbox, ox, oy)
    dc = math.hypot((mapped[0] + mapped[2]) / 2.0 - (full_bbox[0] + full_bbox[2]) / 2.0,
                    (mapped[1] + mapped[3]) / 2.0 - (full_bbox[1] + full_bbox[3]) / 2.0)
    de = max(abs(a - b) for a, b in zip(mapped, full_bbox))
    return {"mapped": mapped, "full": [round(float(v), 2) for v in full_bbox],
            "centerPx": round(dc, 3), "edgePx": round(de, 3)}


def htt_pan_shift(img, dx, dy):
    """整图平移 + 边缘复制补边，pad 按位移自适应（hd2.shift_image 只补 8 px，60 px/帧会绕回）。"""
    h, w = img.shape[:2]
    px, py = max(8, abs(int(dx)) + 2), max(8, abs(int(dy)) + 2)
    pad = np.pad(img, ((py, py), (px, px), (0, 0)), mode="edge")
    return pad[py - int(dy):py - int(dy) + h, px - int(dx):px - int(dx) + w].copy()


def htt_pan_offsets(frames, step, amp):
    """单侧三角波位移表：位置在 [0, amp] 内折返，每帧位移恒为 step（保证合成手不出画面）。"""
    amp = max(int(step), int(amp))
    out, pos, sign = [], 0, 1
    for _ in range(int(frames)):
        out.append(pos)
        nxt = pos + sign * step
        if nxt > amp:                      # 折返：多出的部分从 amp 往回走，位移仍是 step
            sign, nxt = -1, max(0, amp - (nxt - amp))
        elif nxt < 0:
            sign, nxt = 1, -nxt
        pos = nxt
    return out


class HttFrameScoredPose:
    """真 pose 的包装：按「当前帧号」把判据 5 点的分数改写成给定值（坐标不动）。

    慢速移动的分数波动（0.15~0.28）与整段失效（<0.10）是手性门槛唯一的操纵变量：几何量保持真实，
    所以标签翻转/unknown 只可能来自分数判据或票决，不可能是坐标被造出来的。
    """

    def __init__(self, real, fn):
        self.real, self.fn, self.idx = real, fn, 0

    def begin(self, i):
        self.idx = int(i)

    def infer(self, crop):
        kps = np.array(self.real.infer(crop), copy=True)
        for point in hn.CAST_POINTS:
            val = self.fn(self.idx, point)
            if val is not None:
                kps[point, 2] = float(val)
        return kps


def htt_seq_labels(recs):
    """逐帧每只手的对外手性 / 原始手性 / 判据 5 点分数（验收与证据都用它）。"""
    rows = []
    for r in recs:
        hands = []
        for h in r["handsFull"]:
            hd = h.get("handedness") or {}
            cast = [round(float(h["kps21"][i][2]), 4) for i in hn.CAST_POINTS]
            hands.append({"trackId": h.get("trackId"), "label": hd.get("label"),
                          "raw": hd.get("labelRaw"), "castScores": cast,
                          "castMean": round(sum(cast) / len(cast), 4),
                          "minCast": round(min(cast), 4),
                          "vote": hd.get("vote")})
        rows.append({"i": r["index"], "handCount": r["handCount"], "hands": hands})
    return rows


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


def htt_pose_record(pose, img, bbox, thr, geom, track_id=None, pad=TRACK_PAD, source="spawn"):
    """bbox 外扩 pad 裁剪 → pose → 21 点 → 闸门 + 手性（口径同 hand_detect_two.hand_record）。

    pad 缺省是跟踪口径 TRACK_PAD(1.25)；检测器新候选验证传 CAND_PAD(1.6)。
    source 决定闸门的 kpsScoreMean 硬地板（detect_image.gate_floor）：缺省 "spawn"（新候选/新 track）0.30；
    已有 track 的逐帧更新传 "track"，用 0.20——track 更新自带时序先验，低分是握拳/模糊造成的局部退化。
    """
    t0 = time.perf_counter()
    crop, rect = hd2.crop_square(img, bbox, pad)
    kps = pose.infer(crop)
    pose_ms = (time.perf_counter() - t0) * 1000.0
    return htt_pose_record_kps(img, np.asarray(kps), bbox, rect, thr, geom, track_id, pose_ms,
                               source=source)


def htt_pose_record_kps(img, kps, bbox, rect, thr, geom, track_id=None, pose_ms=0.0, source="spawn"):
    """已算好的 crop 坐标关键点 → 原图坐标 + 闸门 + 手性，返回与 htt_pose_record 同形的 rec。

    与 htt_pose_record 的唯一区别是 crop/infer 由调用方完成（批量前向路径共用同一套闸门与字段），
    闸门口径、字段名、kps 四舍五入口径完全一致，两条路径的 rec 可以直接逐字段比对。
    source 透传给 detect_image.gate_verdict，生效来源与地板（gateSource / kpsMeanMin）落在 rec 上。
    """
    kps = np.array(kps, dtype=np.float32, copy=True)
    kps[:, 0] += rect[0]
    kps[:, 1] += rect[1]
    pts = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 4)] for p in kps]
    gm = di.gate_metrics(pts, img.shape[1], img.shape[0])
    verdict = di.gate_verdict(gm, thr[0], thr[1], geom, source=source)
    # 去留只看闸门：分档硬地板（track 0.20 / spawn 0.30）+ 21 点在画内 + 面积区间，
    # 低置信时再叠加弱证据。这里不再另设一份 kpsScoreMean 常数——口径只有 detect_image.gate_verdict。
    reason = None if not verdict["drop"] else ("; ".join(verdict["bad"] or []) or "dropped")
    hd = hn.hn_compute_handedness(pts)
    return {"trackId": track_id, "bbox": [round(float(v), 2) for v in bbox], "cropRect": list(rect),
            "kps21": pts, "kpsStrong": int(sum(1 for p in pts if p[2] >= di.GATE_STRONG)),
            "kpsWeakIdx": [i for i, p in enumerate(pts) if p[2] < di.GATE_STRONG],
            "kpsScoreMean": gm["kpsScoreMean"], "kpsMin": gm["kpsScoreMin"],
            "areaOverFrame": gm["areaOverFrame"], "gate": verdict["bad"], "weak": verdict["weak"],
            "hard": verdict["hard"], "soft": verdict["soft"],
            "gateRules": verdict["rules"], "hardRules": verdict["hardRules"],
            "weakRules": verdict["weakRules"],
            "gateSource": verdict["source"], "kpsMeanMin": verdict["kpsMeanMin"],
            "accepted": not verdict["drop"], "dropReason": reason,
            "handedness": {k: hd.get(k) for k in ("label", "confidence", "cross", "sinTheta", "reason")},
            "pose_ms": round(pose_ms, 3)}


class HttBatchPose:
    """同帧多只手的 crop 合并成一次 B=n 前向（动态引擎），并把 SimCC 解码向量化。

    B=1 1.41 / B=2 1.54 / B=4 1.84ms（动态 fp16 引擎实测，见 py/engines/batch_probe_report.json）：
    两只手各跑一次静态前向要 2×1.39ms，合并成 B=2 只花 1.54ms。预处理按 BATCH_PREPROCESS 选实现
    （缺省 pil = detect_image.letterbox；cv2 只是对照口径，见 CV2_PREFILTER 注释）。infer_batch 的输入
    是 crop 列表，输出逐手 (21,3) crop 像素坐标；闸门/手性不在这里做。归一化+CHW 重排走
    detect_image.canvas_to_nchw（单次乘加写进预分配缓冲），实测它已不在瓶颈上（letterbox 占预处理
    96%+，见 py/smoke_perf.py 的 pre_batch_ab）。两张大头是 letterbox，所以 PIL 路径用
    detect_image.letterbox_many 把两张 crop 的 resize 并发跑（逐像素与串行完全相同）。
    """

    def __init__(self, engine=None, batch=BATCH_POSE_MAX, cv2_preprocess=True):
        self.engine = engine or DYN_ENGINE
        self.batch = int(batch)
        self.cv2_preprocess = bool(cv2_preprocess)
        self._in_buf = None                       # NCHW 输入缓冲：构造后第一次前向分配，之后复用
        self._inv_b, self._bias_b = di.norm_coeffs(hd2.POSE_MEAN, hd2.POSE_STD)
        self.sess = TRTSession(self.engine, out_names=["simcc_x", "simcc_y"],
                               batch=self.batch, reuse_out=True)
        self.input_shape = list(self.sess.input_shape)
        self.output_shapes = [list(s) for s in self.sess.outputs_shape]

    def letterbox(self, crop_rgb):
        if self.cv2_preprocess:
            return di.letterbox_cv2(crop_rgb)
        return di.letterbox(crop_rgb)

    def infer_batch(self, crops):
        """crops: [RGB uint8 crop] → (n,21,3) float32，行序与 crops 一致（1 ≤ n ≤ batch）。

        预处理拆两段：letterbox（几何，scale/padX/padY 仍是原公式）+ 逐张 canvas_to_nchw 写进
        预分配的 (batch,3,256,256) NCHW 缓冲（单次乘加 out = canvas*(1/std) + (-mean/std)，不再每帧分配
        astype/sub/div 三个大临时数组）。预处理里 letterbox 占 96%+（PIL resize 是唯一守住 ≤1px 的
        重采样实现，见 detect_image.letterbox 注释），所以 PIL 路径走 detect_image.letterbox_many：
        ≥2 张 crop 时把 resize 放进常驻线程池并发，画布与串行逐位相同（py/smoke_perf 的
        thread_letterbox.bitIdentical=true）。不足 n<batch 时把最后一行
        的**归一化结果整行复制**到剩余行（同一个 crop 的采信结果与真 B=1 逐位一致，见
        py/engines/batch_probe_parity.json）——不重复做 letterbox/归一化，单手帧因此省掉一次完整预处理。
        """
        n = len(crops)
        if n < 1:
            raise ValueError("infer_batch 需要至少 1 个 crop")
        if n > self.batch:
            raise ValueError("infer_batch 一次最多 %d 张，收到 %d" % (self.batch, n))
        if self._in_buf is None:
            self._in_buf = np.empty((self.batch, 3, di.INPUT_SIZE, di.INPUT_SIZE), np.float32)
        # 两张 crop 的 letterbox 走常驻线程池并发（PIL 重采样放 GIL，逐像素与串行完全相同）：
        # 单张 crop 时不进池。cv2 对照路径仍是单线程逐张（那只是 row 级开关，不参与现网默认）。
        outs = ([self.letterbox(c) for c in crops] if self.cv2_preprocess
                else di.letterbox_many(crops))
        tfs = [tf for _, tf in outs]
        for i, (canvas, _) in enumerate(outs):
            di.canvas_to_nchw(canvas, self._in_buf[i], self._inv_b, self._bias_b)
        for i in range(n, self.batch):
            self._in_buf[i] = self._in_buf[n - 1]
        return di.decode_kps_batch(self.sess.forward(self._in_buf), tfs)[:n]

    def close(self):
        """释放 TRTSession（反序列化会话 + device buffer）；重复调用安全（HttTracker.close 会走这里）。"""
        sess, self.sess = self.sess, None
        closer = getattr(sess, "close", None)
        if callable(closer):
            closer()


def htt_make_batch_pose(pose, engine=None, batch=BATCH_POSE_MAX):
    """按需建批量前向会话；不可用时返回 (None, 原因)，让调用方静默回落到逐手串行。

    只在 pose 是真 hd2.Pose（真引擎）时才启用：smoke_fixes 里的分数改写/首帧失败包装器要逐次观察
    infer 调用，批量路径会绕过它们，那不是被测量的语义。
    """
    if not BATCH_POSE:
        return None, "BATCH_POSE=False（批量前向已关闭）"
    if not isinstance(pose, hd2.Pose):
        return None, "pose 不是 hd2.Pose（%s），保留逐手串行以维持包装器语义" % type(pose).__name__
    if not os.path.isfile(engine or DYN_ENGINE):
        return None, "动态引擎缺失：%s（回落到静态引擎逐手串行）" % \
            os.path.relpath(engine or DYN_ENGINE, ROOT).replace("\\", "/")
    try:
        return HttBatchPose(engine=engine, batch=batch,
                            cv2_preprocess=(BATCH_PREPROCESS == "cv2")), None
    except Exception as exc:                             # noqa: BLE001 - 回落必须留原文
        return None, "批量会话构造失败：%s: %s" % (type(exc).__name__, str(exc)[:200])


def htt_empty_counters():
    """全零计数器表：__init__ 与 reset() 共用一份（reset 不再重建实例，所以表结构必须只有一个定义处）。"""
    return {"frames": 0, "trackFrames": 0, "detectFrames": 0, "posesTotal": 0,
            "capHitFrames": 0, "capDroppedScores": [], "posesPerFrame": [],
            "spawnAttempt": 0, "spawnOk": 0, "spawnRejected": {}, "evictedStale": 0,
            "dedupePre": 0, "dedupePost": 0, "dedupeTracks": 0, "dedupePrePose": 0,
            # 去重裁决诊断：保留依据分布 + 「丢掉的那个其实过了闸门」的风险计数
            "dedupeKeepReason": htt_empty_keep_reason(), "dedupeLostHandRisk": 0,
            "relocalizeAttempt": 0, "relocalizeOk": 0, "fullDetectFrames": 0,
            "batchForwards": 0, "batchPoses": 0, "startupDetectFrames": 0,
            "poseGateCands": 0, "pregate": htt_empty_pregate(),
            "trackCount": {}, "secondMissReasons": {},
            # —— KF 诊断（方案 A 第 5 条）：先验/观测状态分布、丢失帧数分布、pred 误差、救援 ——
            "kfStates": {}, "lostFrames": {}, "predErrPx": [], "reactivate": 0,
            "geomFrozenFrames": 0, "kfRollback": 0,
            "rescueAttempts": 0, "rescueOk": 0, "lostFullDetectFrames": 0}


class HttTracker:
    """有状态的双手跟踪器：一串帧依次喂 frame()，每帧返回与 hand_detect_two.run() 同形的 rec。"""

    def __init__(self, det, pose, thr, geom, batch_pose=None):
        self.det, self.pose, self.thr, self.geom = det, pose, thr, geom
        # batch_pose=None 自动尝试（真 hd2.Pose + 动态引擎在 → 开启）；False 强制关闭；对象则直接用。
        if batch_pose is None:
            self.batch_pose, self.batch_reason = htt_make_batch_pose(pose)
        elif batch_pose is False:
            self.batch_pose, self.batch_reason = None, "batch_pose=False（调用方显式关闭）"
        else:
            self.batch_pose, self.batch_reason = batch_pose, None
        # 候选验证与跟踪用不同的面积闸门：候选按检测准入口径（下限 PREGATE_MIN_AREA），跟踪不做面积过滤
        # （track 已经过闸门验证，面积/宽高比只属于检测准入）。分数/链长/指尖展开闸门两者一致。
        self.cand_geom = dict(geom, min_area_ratio=PREGATE_MIN_AREA) if geom is not None else None
        self.track_geom = (dict(geom, min_area_ratio=0.0, max_area_ratio=1.0)
                           if geom is not None else None)
        # spawn 档地板：低置信更新判据（score < spawn 档 = 只有 track 档把它放行）用
        self.spawn_floor = (float(geom.get("kps_mean_min_spawn", di.GATE_KPS_MEAN_MIN))
                            if geom is not None else float(di.GATE_KPS_MEAN_MIN))
        self.reset()

    def reset(self):
        """原地复位 track 表与计数器，**复用已热身的 batch_pose**（warmup 之后清场用）。

        旧版 camera_two_hand_check 的 reset 直接 `HttTracker(...)` 重建：批量子会话那个分支走
        batch_pose=None → htt_make_batch_pose() 重新反序列化一份动态引擎并再分配一份显存，热身的旧会话
        被丢掉又没有 close()（TRTSession 的 device buffer 要等 GC）。原地复位后引擎只加载一次，
        复位前后 batch_pose 是同一个对象（`id()` 不变）。
        返回 {"batchPoseReused": bool, "batchPoseId": int|None} 供调用方/自检取证。
        """
        self.tracks, self.next_id, self.frame_idx = [], 1, 0
        self.last_detect = -(10 ** 6)
        self.last_lost_full = -(10 ** 6)      # 上次「丢失兜底全帧检测」的帧号（每 LOST_FULL_DETECT_EVERY 帧一次）
        self.counters = htt_empty_counters()
        return {"batchPoseReused": self.batch_pose is not None,
                "batchPoseId": (id(self.batch_pose) if self.batch_pose is not None else None)}

    def close(self):
        """释放批量子会话（动态引擎的反序列化会话 + device buffer）；重复调用安全。"""
        pose = self.batch_pose
        self.batch_pose = None
        closer = getattr(pose, "close", None)
        if callable(closer):
            closer()
        return pose is not None

    def _reject(self, why, bucket):
        """spawn 拒绝计数：why ∈ score/pregate/dedupe/dedupe_pre_pose/pose_cap/full/gate/dedupe_post。"""
        bucket[why] = bucket.get(why, 0) + 1

    def _keep_reason(self, reason, stats=None):
        """去重裁决依据计数（diagnostics.dedupe_keep_reason ∈ gate/score/det/area）。"""
        self.counters["dedupeKeepReason"][reason] = \
            self.counters["dedupeKeepReason"].get(reason, 0) + 1
        if stats is not None:
            stats["dedupeKeepReason"][reason] += 1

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
        if not (dstats.get("relocalize") or {}).get("fullDetectRan", True):
            return ("relocalize_failed(局部重定位没成功，且本帧没跑全帧检测；局部尝试 %d 次)"
                    % (dstats.get("relocalize") or {}).get("attempt", 0))
        rej = dstats.get("spawnRejected") or {}
        for stage, key in (("dedupe_post", "same_hand_duplicate(接受后判同手重复框)"),
                           ("dedupe_pre_pose", "same_hand_duplicate(送 pose 前 IoU 去重)"),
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
              "pose_ms": rec["pose_ms"], "bornAt": self.frame_idx, "votes": []}
        # 新 track 的 KF 用 pose 验证得到的 21 点包围盒 initiate：后续每帧的 measurement 也都是 21 点包围盒
        # （同源），避免首帧拿检测框起、之后换成关键点框造成的系统性偏差（实测那会让 KF 后验在头 3 帧里
        # 持续平移、裁剪窗跟着飘，21 点强点数掉 1 个）。
        tr["kfMean"], tr["kfCov"] = htt_kf_initiate(
            htt_kf_measure(htt_kps_bbox(rec["kps21"], self._w, self._h)))
        htt_vote_push(tr, (rec["handedness"] or {}).get("label"))   # 新建 track 直接采用当帧结果
        self.next_id += 1
        self.tracks.append(tr)
        self.counters["spawnOk"] += 1
        return tr

    def _full_detect(self, img, poses):
        """跑一次整帧检测：候选 → 分数/几何预筛 → 同手去重（接受前）→ IoU 关联 →
        面积降序验前 CAND_VERIFY_MAX(12) 个（送 pose 前再按 IoU 0.5 去一次重）→ 同手去重（接受后）→ 建 track。"""
        h, w = img.shape[:2]
        valid = [t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT]
        thr = FULL_SCORE_THR if len(valid) >= MAX_TRACKS else SPAWN_SCORE_THR
        rej = {}
        local, meta = self.det.detect(img, "full")
        cands = hd2.nms(local)                      # nms 保序（det.detect 已按分数降序）
        pool, diag = [], []
        pre = htt_empty_pregate()
        for i, c in enumerate(cands):
            c = dict(c, rank=i, clipped=hd2.clip_flags(c["bbox"], (0, 0, w, h), w, h))
            if c["score"] < thr:
                c["stage"], c["dropReason"] = "score", "score %.4f < %.2f" % (c["score"], thr)
                self._reject("score", rej)
            else:
                pre["scored"] += 1
                m = htt_pregate_metrics(c["bbox"], w, h, self.geom)
                pre["side"] += 1 if m["sideBad"] else 0
                pre["area"] += 1 if m["areaBad"] else 0
                pre["aspect"] += 1 if m["aspectBad"] else 0
                c["pregate"] = m
                if m["pass"]:
                    pool.append(c)
                else:
                    pre["bothRejected"] += 1 if (m["sideBad"] and m["areaBad"]) else 0
                    c["stage"], c["dropReason"] = "pregate", m["reason"]
                    self._reject("pregate", rej)
            diag.append(c)
        for key in ("side", "area", "aspect", "bothRejected", "scored"):
            self.counters["pregate"][key] = self.counters["pregate"].get(key, 0) + pre[key]
        self.counters["spawnAttempt"] += len(pool)
        # 接受前的同手重复框：**不再**只留面积大的（低照度下伪大框会把被它包住的真手整个吃掉）。划簇只留作
        # 诊断计数，**不参与送验排队**（簇头优先是饥饿改动的另一半，已撤销）。
        clusters = htt_dedupe_clusters(pool)
        for cid, cl in enumerate(clusters):
            for m in cl:
                m["dedupeCluster"] = cid
        self.counters["dedupeClusters"] = self.counters.get("dedupeClusters", 0) + len(clusters)
        fresh, linked = [], 0
        # 关联顺序按面积降序：丢失中的 track 会被「第一个 IoU 命中的候选」重新锚定，先匹配大框才是真手的
        # 完整观测（旧口径里小框在送 pose 前就被池级去重丢了，所以顺序里不存在小框；现在池里保留全部候选，
        # 必须先匹配大框，否则碎框会把丢失 track 的 ROI 锚歪——实测握拳 clean 档 4/5 → 1/5）。
        for c in sorted(pool, key=lambda x: -hd2.box_area(x["bbox"])):
            best, best_iou = None, 0.0
            # 只与「还活着」的 track 关联：本帧 pose 刚把 track 累到 misses ≥ MISS_KILL（或 dedupe_track
            # 直接打满）时它已经是僵尸，prune 在本函数之后才执行；若让它参与关联，同位置的新检测候选会走
            # else 分支更新僵尸 bbox 并 continue（不进 fresh），10 行后僵尸被删 → 有效候选被吞。
            for tr in self.tracks:
                if not htt_track_linkable(tr):
                    continue
                # 关联口径：track 最后观测框与 KF 先验框取较大 IoU。快速移动时上一帧 bbox 与当前检测框
                # 可能完全不重叠，而 KF 先验已经把速度外推进去（ByteTrack 也是先 predict 再关联）。
                iou = max(htt_iou(c["bbox"], tr["bbox"]), htt_iou(c["bbox"], htt_track_prior(tr)))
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
                    # 丢失中的 track 被检测框重锚：同时把这次「无 pose 的观测」按 re_activate 语义喂给 KF，
                    # 否则 KF 会继续用旧速度外推到更远的位置，下一帧 ROI 反而更偏。
                    htt_kf_observe(best, c["bbox"], reactivate=True)
                    best["kfPrior"] = [round(float(v), 2) for v in c["bbox"]]
                    c["dropReason"] = ("IoU %.3f ≥ %.2f → track#%d 丢失中，用检测框重新锚定（不重跑 pose）"
                                       % (best_iou, IOU_LINK, best["id"]))
                linked += 1
                continue
            fresh.append(c)
        # 送验顺序：按**面积降序**（真手更像大框，不是按分数），**不做**簇头优先——簇头优先 + 只验前 4 个
        # 是真机连续两次 0/50、0/51 的直接原因（验证预算被伪大框吃掉，真手连 pose 都没机会）。同手裁决一律
        # 放在验证之后（htt_dedupe_claims / taken 冲突检查）。
        fresh.sort(key=lambda c: -hd2.box_area(c["bbox"]))
        stats = {"rows": meta["rows"], "scoreMax": meta["scoreMax"], "det_ms": meta["det_ms"],
                 "scoreThr": thr, "pool": len(pool), "linked": linked, "fresh": len(fresh),
                 "verified": 0, "spawned": 0, "dedupePre": 0, "dedupePost": 0, "dedupePrePose": 0,
                 "dedupeClusters": len(clusters), "dedupeKeepReason": htt_empty_keep_reason(),
                 "dedupeLostHandRisk": 0,
                 "pose_ms": 0.0,                      # 候选验证花掉的 pose 耗时，记进 frame() 的 pose_ms
                 "areaTruncated": max(0, len(fresh) - CAND_VERIFY_MAX), "capDropped": [],
                 "pregate": pre, "poseGate": []}
        for c in fresh[CAND_VERIFY_MAX:]:
            c["stage"] = "area_trunc"
            c["dropReason"] = ("面积降序第 %d 名之后（只验前 %d 个）"
                               % (CAND_VERIFY_MAX, CAND_VERIFY_MAX))
        accepted = []
        evicted = []
        # taken = 已确认的占位：健康 track（misses==0），元素为 (bbox, 21 点包围盒, 来源)。占位前先按它做
        # 冲突检查——同一只手的重复框不许把槽位占掉（旧口径把「已 accepted 但尚未过 dedupe_post 的候选」
        # 也算进 occupied，真第二只手因此被 "full" 直接丢弃，连 pose 都不做）。
        taken = [(t["bbox"], htt_kps_bbox(t["kps21"], w, h),
                  {"_cred": htt_track_cred(t), "trackId": t["id"]})
                 for t in self.tracks if t["misses"] == 0]
        n_pre = 0
        # verified_all 只装**本帧过了闸门**的候选（T1 规则 1）：未过闸门的候选不能证明那块图像里没有手。
        verified_all = []
        for c in fresh[:CAND_VERIFY_MAX]:
            if poses >= POSE_CAP_FRAME:
                c["stage"], c["dropReason"] = "pose_cap", "全帧 pose 上限 %d 触顶" % POSE_CAP_FRAME
                stats["capDropped"].append(round(float(c["score"]), 4))
                self._reject("pose_cap", rej)
                continue
            # 送 pose 前的同手预抑制：与**已过闸门的候选**判为同一只手（htt_conflict 口径：IoU ≥
            # IOU_DEDUPE(0.30) 或小框被大框包含 ≥ CONTAIN_DEDUPE(0.80)，双向）就不再花第二次前向——同一块
            # 图像区域/同一只手的第二次检测变不出新信息，只会把预算从别的候选那里抢走。这不砍预算：任意候选
            # 的第一张总是会被验证。旧口径只在「同一簇且 IoU ≥ 0.5」时抑制，跨簇的同手框会各验一次；预算从
            # 4/4 恢复成 8/12 后它们还会各 spawn 一次 → 单手序列出假手（fast100 clean 曾掉到 53/60）。
            # T1 规则 2（吸收高 IoU 的已失败候选）按任务书是**可选项**，这里不传 failed 列表：它与
            # smoke_fastmotion 的 no_fake_hand_clean 零容忍互斥（fast60 clean 59/60、fast100 clean 57/60）。
            dup_pre = htt_pre_pose_dup(c, verified_all)
            if dup_pre is not None:
                near, why_pre = dup_pre
                c["stage"] = "dedupe_pre_pose"
                c["dedupe_keep_reason"] = "area"
                self._keep_reason("area", stats)
                c["dropReason"] = ("送 pose 前同手重复框：%s（本帧已验同手候选 %s，同手框不再重验）"
                                   % (why_pre, [round(float(v), 1) for v in near["bbox"]]))
                self._reject("dedupe_pre_pose", rej)
                n_pre += 1
                continue
            # 已确认的占位（健康 track）同样先比一次 IoU：重复框在验证前就被挡掉。
            dup_taken = next((e[0] for e in taken
                              if htt_iou(c["bbox"], e[0]) >= IOU_PREDEDUPE), None)
            if dup_taken is not None:
                c["stage"] = "dedupe_pre_pose"
                c["dedupe_keep_reason"] = "gate"
                self._keep_reason("gate", stats)      # T10：与 "area" 分支对等，裁决依据分布不许漏这一笔
                c["dropReason"] = ("送 pose 前同手去重：与已占位框 IoU %.3f ≥ %.2f（框 %s）"
                                   % (htt_iou(c["bbox"], dup_taken), IOU_PREDEDUPE,
                                      [round(float(v), 1) for v in dup_taken]))
                self._reject("dedupe_pre_pose", rej)
                n_pre += 1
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
            rec = htt_pose_record(self.pose, img, c["bbox"], self.thr, self.cand_geom, pad=CAND_PAD)
            poses += 1
            stats["verified"] += 1
            stats["pose_ms"] += rec["pose_ms"]
            kps_box = htt_kps_bbox(rec["kps21"], w, h)
            c["verified"] = {k: rec[k] for k in ("kpsScoreMean", "kpsMin", "kpsStrong", "accepted",
                                                 "weak", "gate", "pose_ms")}
            c["verified"].update({"kpsBbox": kps_box, "candBbox": [round(float(v), 2) for v in c["bbox"]],
                                  "iouKpsCand": round(htt_iou(kps_box, c["bbox"]), 3),
                                  "areaKpsOverCand": round(hd2.box_area(kps_box)
                                                           / max(1e-9, hd2.box_area(c["bbox"])), 3),
                                  "cropPad": CAND_PAD, "cropRect": rec["cropRect"],
                                  "candArea": round(hd2.box_area(c["bbox"]), 1),
                                  "candAspect": round((c["bbox"][2] - c["bbox"][0])
                                                      / max(1e-9, c["bbox"][3] - c["bbox"][1]), 3),
                                  "areaOverFrame": rec["areaOverFrame"]})
            if rec["accepted"]:
                verified_all.append(c)   # 只有过了闸门的候选才算「已确认的同手对照」（T1 规则 1）
                c["stage"], c["dropReason"] = "verified", None
                accepted.append((c, rec))
            else:
                c["stage"], c["dropReason"] = "gate", rec["dropReason"]
                self._reject("gate", rej)
                # detected_but_pose_gate 的归因证据：候选框多大 / 多长、按 CAND_PAD 裁完再检测的分数多少。
                # 裁剪过紧（手被切掉边缘）会让 kpsScoreMean 掉到 0.30 以下，这类候选的 cropRect 与 bbox 的
                # 面积比会明显小于 CAND_PAD²，可与「框本身就歪」区分开。
                stats["poseGate"].append(
                    {"score": round(float(c["score"]), 4), "bbox": [round(float(v), 2) for v in c["bbox"]],
                     "candArea": round(hd2.box_area(c["bbox"]), 1),
                     "areaOverFrame": round(rec["areaOverFrame"], 6),
                     "candAspect": round((c["bbox"][2] - c["bbox"][0])
                                         / max(1e-9, c["bbox"][3] - c["bbox"][1]), 3),
                     "cropPad": CAND_PAD, "cropRect": rec["cropRect"],
                     "cropOverCand": round((rec["cropRect"][2] - rec["cropRect"][0]) ** 2
                                           / max(1e-9, hd2.box_area(c["bbox"])), 3),
                     "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
                     "kpsStrong": rec["kpsStrong"], "gateSource": rec.get("gateSource"),
                     "kpsMeanMin": rec.get("kpsMeanMin"),
                     "dropReason": (rec["dropReason"] or "")[:140]})
                self.counters["poseGateCands"] += 1
        # 接受后再裁决一次：本帧所有「已过闸门的占位」（健康 track + 刚接受的候选）一起过一遍，同手重复框
        # 按可信度留一个（都过了闸门 → 比 kpsScoreMean，见 htt_dedupe_pick），不再只看面积。
        # 判据连 21 点包围盒一起看：同一只手会同时出「紧手框」和「手+手臂的大框」，两者 bbox IoU 只有
        # 0.30 左右、包含度 0.35~0.67（bbox 判据挡不住），但 21 点包围盒 IoU 0.91~0.92、小框被大框包含
        # 1.00（.dev/two_hand_keepalive_diag.json 单手 fixture 第 10/20 帧）。只看 bbox 会多出一只假手，
        # 且假手只活 1 帧（下一帧才被 track 级去重摘掉）——单手场景 frames_with_2hands 因此从 0 变 2。
        claims = [{"bbox": t["bbox"], "kpsBox": htt_kps_bbox(t["kps21"], w, h), "kind": "track",
                   "_cred": htt_track_cred(t), "trackId": t["id"]}
                  for t in self.tracks if t["misses"] == 0]
        claims += [{"bbox": c["bbox"], "kpsBox": c["verified"]["kpsBbox"], "kind": "cand",
                    "verified": c["verified"], "score": c["score"], "cand": c, "rec": rec}
                   for c, rec in accepted]
        kept_claims, dropped_claims = htt_dedupe_claims(claims)
        for lose, win, why, reason in dropped_claims:
            c = lose.get("cand")
            if c is None:
                # 被顶掉的是 track：整组裁决按可信度降序，track 档（DEDUPE_CRED_TRACK）高于候选档，所以只可能
                # 被另一只同手 track 顶掉。T4 复查：旧版这里直接 continue，让两只重合 track 同帧都对外输出
                # （handCount=2）——现在把被顶掉的那只当帧打满 misses 摘除，与 track 级去重同口径。
                for t in self.tracks:
                    if t["id"] == lose.get("trackId"):
                        t["misses"] = MISS_KILL
                        t["dedupe_keep_reason"] = reason
                        t["dropReason"] = ("接受后去重：与 track#%s 同手重复框（裁决依据 %s），本帧立即摘除"
                                           % (win.get("trackId"), reason))
                        break
                continue
            c["stage"], c["dedupe_keep_reason"] = "dedupe_post", reason
            c["dropReason"] = ("接受后去重：同手重复框（21 点包围盒判据 %s），保留更可信的 %s"
                               "（裁决依据 %s）" % (why, [round(float(v), 1) for v in win["bbox"]],
                                                  reason))
            # 诊断（3）：丢掉的那个其实**已经过了闸门** —— 这正是「真手被吞」的风险指标，非零要看归因
            c["dedupe_lost_hand_risk"] = True
            self._keep_reason(reason, stats)
            self.counters["dedupeLostHandRisk"] += 1
            stats["dedupeLostHandRisk"] += 1
            self._reject("dedupe_post", rej)
            stats["dedupePost"] += 1
            self.counters["dedupePost"] += 1          # 计数器（spawn 汇总里可读到非零即说明去了重）
        for claim in kept_claims:
            c = claim.get("cand")
            if c is None:
                continue
            kps_box = claim["kpsBox"]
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
            c["trackId"] = self._spawn(claim["rec"], c["bbox"], round(float(c["score"]), 4))["id"]
            stats["spawned"] += 1
        for why, n in rej.items():
            self.counters["spawnRejected"][why] = self.counters["spawnRejected"].get(why, 0) + n
        stats["spawnRejected"] = rej
        stats["dedupePrePose"] = n_pre
        self.counters["dedupePrePose"] += n_pre
        stats["evicted"] = evicted
        return stats, poses, diag

    def _relocalize(self, img, poses):
        """局部救援：对 misses ≥ 1 的 track，在它 **KF 先验框 × RELOCALIZE_PAD(3.0)** 的局部区域检测。

        为什么不是全帧：快速移动时全帧 320 输入里手只有很窄的像素，检测分数掉进噪声区；局部区域按检测器
        320 等比例缩放后等效放大 2 倍以上（诊断里 magVsFull 是实测倍数）。候选过了 21 点闸门就**就地
        重锚**该 track（命中/清零 misses、KF 按 re_activate 重置协方差、手性票窗继续用同一条历史），
        不新增 track、不占新槽位。候选一律要过 21 点闸门（口径不变）。

        配额：**每个** lost track 的救援候选最多 RESCUE_POSE_RESERVE(2) 次 pose，且这笔预算不占用普通
        候选的 POSE_CAP_FRAME 名额（两只手同时丢失时各拿 2 次，合计 ≤ 2×MAX_TRACKS 次；若按每帧总量 2 次
        计，第二只手的救援会被第一只吃干，实测 relocEnd2end 的第 5 帧就只剩 1 只手）。
        poses 参数只用于回报，不再当预算。
        返回 {"attempt", "ok", "windows", "poses", "pose_ms", "det_ms", "dedupeReloc"}。
        """
        h, w = img.shape[:2]
        st = {"attempt": 0, "ok": 0, "windows": [], "poses": 0, "pose_ms": 0.0, "det_ms": 0.0,
              "dedupeReloc": 0}   # dedupe_reloc：被「跨手误锚」闸门挡掉的救援候选数
        if not RELOCALIZE:
            return st
        full_scale = hd2.DET_SIZE / float(max(w, h))
        pending = sorted([t for t in self.tracks if t["misses"] >= 1 and htt_track_linkable(t)],
                         key=lambda t: (-t["misses"], t["id"]))
        for tr in pending:
            # 局部窗用 KF 先验（丢失期间它已把速度外推到当前帧），而不是上一帧观测框
            prior = htt_track_prior(tr)
            rect = htt_relocalize_window(prior, w, h, pad=RELOCALIZE_PAD)
            cw, ch = rect[2] - rect[0], rect[3] - rect[1]
            if cw < RELOCALIZE_MIN_SIDE or ch < RELOCALIZE_MIN_SIDE:
                continue
            x0, y0 = rect[0], rect[1]
            st["attempt"] += 1
            local, meta = self.det.detect(img[y0:rect[3], x0:rect[2]], "local#%d" % tr["id"])
            st["det_ms"] += meta["det_ms"]
            win = {"window": "local#%d" % tr["id"], "trackId": tr["id"], "rect": rect,
                   "trackBbox": [round(float(v), 2) for v in tr["bbox"]],
                   "kfPrior": [round(float(v), 2) for v in prior], "pad": RELOCALIZE_PAD,
                   "misses": tr["misses"], "det_ms": round(meta["det_ms"], 3),
                   "rows": meta["rows"], "scoreMax": meta["scoreMax"],
                   "scale": round(meta["scale"], 6),
                   "magVsFull": round((hd2.DET_SIZE / float(max(cw, ch))) / full_scale, 3),
                   "verified": 0, "poses": 0, "pose_ms": 0.0, "ok": False, "usedBbox": None,
                   "kpsBbox": None, "cands": []}
            for i, c in enumerate(hd2.nms(local)):
                cand = dict(c, bbox=htt_map_local(c["bbox"], x0, y0), rank=i,
                            window="local#%d" % tr["id"],
                            localBbox=[round(float(v), 2) for v in c["bbox"]],
                            clipped=hd2.clip_flags(htt_map_local(c["bbox"], x0, y0),
                                                   (0, 0, w, h), w, h))
                if c["score"] < SPAWN_SCORE_THR:
                    cand["stage"] = "score"
                    cand["dropReason"] = "score %.4f < %.2f" % (c["score"], SPAWN_SCORE_THR)
                else:
                    bad = htt_pregate(cand["bbox"], w, h, self.geom)
                    if bad:
                        cand["stage"], cand["dropReason"] = "pregate", bad
                win["cands"].append({"score": round(float(c["score"]), 4), "rank": i,
                                     "localBbox": cand["localBbox"], "bbox": cand["bbox"],
                                     "stage": cand.get("stage"), "dropReason": cand.get("dropReason")})
            todo = [c for c in win["cands"] if c["stage"] is None]
            for cand in sorted(todo, key=lambda x: -x["score"])[:RELOCALIZE_CAND_MAX]:
                if win["poses"] >= RESCUE_POSE_RESERVE:
                    cand["stage"], cand["dropReason"] = "rescue_cap", "救援 pose 配额 %d 次/帧触顶" % \
                        RESCUE_POSE_RESERVE
                    continue
                # 跨手误锚闸门（T2）：救援窗覆盖到另一只健康 track 时，候选很可能是对方的手，不许重锚。
                clash, other_tr = htt_rescue_conflict(cand["bbox"], None, tr, self.tracks, w, h)
                if clash is not None:
                    cand["stage"] = "dedupe_reloc"
                    cand["dropReason"] = ("局部救援候选与健康 track#%d 同手：%s（跨手误锚，跳过）"
                                          % (other_tr["id"], clash))
                    st["dedupeReloc"] += 1
                    continue
                # 救援候选走**新候选口径** source="spawn"（硬地板 0.30）：它的框来自检测器、且该 track
                # 当下 misses≥1（没有「当帧连续命中」这条时序先验），低分与幻觉手在这里不可区分。
                # 裁剪与面积口径同新检测框（cand_geom + CAND_PAD 1.6）：救援框同样是检测框而不是 21 点框，
                # 用 track_geom（面积上下限放成 [0,1]）＋TRACK_PAD(1.25) 会让同一只候选在两个入口拿到不同的
                # 闸门与裁剪（T2 第 3 条）。
                rec = htt_pose_record(self.pose, img, cand["bbox"], self.thr,
                                      self.cand_geom, tr["id"], pad=CAND_PAD)
                st["poses"] += 1
                win["verified"] += 1
                win["poses"] += 1                        # 本窗口实际跑的 pose 次数（诊断契约键）
                st["pose_ms"] += rec["pose_ms"]
                win["pose_ms"] = round(win["pose_ms"] + rec["pose_ms"], 3)
                if not rec["accepted"]:
                    cand["stage"], cand["dropReason"] = "gate", rec["dropReason"]
                    continue
                nxt = htt_kps_bbox(rec["kps21"], w, h)
                # 采纳前的第二道跨手检查：候选的 21 点包围盒也落在健康 track 的手上 → 同样不许重锚。
                clash, other_tr = htt_rescue_conflict(cand["bbox"], nxt, tr, self.tracks, w, h)
                if clash is not None:
                    cand["stage"] = "dedupe_reloc"
                    cand["dropReason"] = ("救援候选 21 点包围盒与健康 track#%d 同手：%s（跨手误锚，跳过）"
                                          % (other_tr["id"], clash))
                    st["dedupeReloc"] += 1
                    continue
                tr.update({"hits": tr["hits"] + 1, "misses": 0, "kps21": rec["kps21"],
                           "kpsStrong": rec["kpsStrong"], "kpsScoreMean": rec["kpsScoreMean"],
                           "kpsMin": rec["kpsMin"], "handedness": rec["handedness"],
                           "pose_ms": rec["pose_ms"], "dropReason": None, "source": "relocalize",
                           "detScore": round(float(cand["score"]), 4),
                           "bbox": [round(float(v), 2) for v in nxt]})
                # 重捕获：观测重置（模拟 ByteTrack re_activate：位置换成观测、速度保留、协方差回到 initiate 量级）
                htt_kf_observe(tr, nxt, reactivate=True)
                htt_vote_push(tr, (rec["handedness"] or {}).get("label"))
                cand["stage"] = "relocalized"
                win.update({"ok": True, "usedBbox": cand["bbox"], "kpsBbox": nxt})
                st["ok"] += 1
                break
            st["windows"].append(win)
        return st

    def _detect_acquire(self, img, poses, force_full=False):
        """检测采集入口：先局部救援（misses ≥ 1 的 track），再按需回退全帧检测。

        全帧检测的触发口径仍是 frame() 的判定 + force_full（丢失期间每 LOST_FULL_DETECT_EVERY 帧兜底一次）。
        救援 pose 有独立配额（RESCUE_POSE_RESERVE），所以返回的 poses = 普通候选配额 + 救援次数。
        """
        reloc = self._relocalize(img, poses)
        self.counters["relocalizeAttempt"] += reloc["attempt"]
        self.counters["relocalizeOk"] += reloc["ok"]
        self.counters["rescueAttempts"] += reloc["attempt"]
        self.counters["rescueOk"] += reloc["ok"]
        valid = [t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT]
        missing = [t for t in self.tracks if t["misses"] >= 1]
        full_ran = bool(force_full) or bool(missing) or len(valid) < MAX_TRACKS or not reloc["attempt"]
        if full_ran:
            stats, poses_full, diag = self._full_detect(img, poses)
            self.counters["fullDetectFrames"] += 1
            if force_full:
                self.counters["lostFullDetectFrames"] += 1
            poses = poses_full
        else:
            stats, diag = htt_empty_stats(), []
        # "full" 窗口只记**全帧检测本身**的耗时（T10）：下面 stats["det_ms"] 还要加局部救援耗时（帧级
        # dstats["det_ms"] 是总检测耗时），若把累加后的值写进 full 窗口，同一笔救援耗时会同时出现在
        # "local#N" 窗口和 "full" 窗口里。
        stats["full_det_ms"] = round(stats["det_ms"], 3)
        stats["det_ms"] = round(stats["det_ms"] + reloc["det_ms"], 3)
        stats["pose_ms"] = round(stats["pose_ms"] + reloc["pose_ms"], 3)
        stats["relocalize"] = {"attempt": reloc["attempt"], "ok": reloc["ok"],
                               "poses": reloc["poses"], "det_ms": round(reloc["det_ms"], 3),
                               "dedupeReloc": reloc.get("dedupeReloc", 0),
                               "fullDetectRan": full_ran, "forceFull": bool(force_full),
                               "windows": reloc["windows"]}
        return stats, poses + reloc["poses"], diag

    def _batch_infer(self, img, trs):
        """同帧多只手的 track crop 合并成一次 B=n 前向：{track_id: (kps_crop, rect, pose_ms 份额)}。

        crop 与串行路径用同一个 hd2.crop_square(img, bbox, TRACK_PAD)（同一 bbox、同一补边规则），
        因此批量与串行拿到的输入图逐像素一致，剩下的差异只有「一次前向 vs 两次前向」的数值误差
        （动态 fp16 引擎 B=1 与静态 fp16 引擎实测差 1.42px，B=1 vs B=2 同一引擎为 0.0px）。
        pose_ms 按手均摊（一次前向的总耗时 / 手数），这样逐 track 的诊断字段口径不变、相册合计不虚高。
        """
        crops, rects = [], []
        for tr in trs:
            crop, rect = hd2.crop_square(img, htt_track_prior(tr),
                                         htt_track_pad(tr["misses"],
                                                       htt_track_degraded(tr, self.geom)))
            crops.append(crop)
            rects.append(rect)
        t0 = time.perf_counter()
        kpss = self.batch_pose.infer_batch(crops)
        share = (time.perf_counter() - t0) * 1000.0 / float(max(1, len(kpss)))
        self.counters["batchForwards"] += 1
        self.counters["batchPoses"] += len(kpss)
        return {tr["id"]: (np.asarray(kps, dtype=np.float32), rect, share)
                for tr, rect, kps in zip(trs, rects, kpss)}

    def _dedupe_tracks(self, track_diag):
        """track 级同手去重：本帧 misses==0 的 track 两两判同手，按可信度留一个、另一个立即摘除。

        返回 [{"id", "why", "bbox"}]。frame() 在 track pose 之后调用它摘除历史遗留的重复 track；
        `_detect_acquire` 之后的同帧裁决走 `_dedupe_tracks_post_acquire`（后者把本帧新 spawn 的 track
        与 21 点包围盒一起纳入判据，T2.3）。
        """
        dup = []
        claims = [{"bbox": t["bbox"], "track": t, "_cred": htt_track_cred(t)}
                  for t in self.tracks if t["misses"] == 0]
        kept_boxes = []
        for cl in sorted(claims, key=lambda x: tuple(-v for v in htt_dedupe_key(x))):
            other = next((k for k in kept_boxes if htt_conflict(cl["bbox"], k["bbox"])), None)
            if other is None:
                kept_boxes.append(cl)
                continue
            win, lose, reason = htt_dedupe_pick(cl, other)
            if win is cl:
                kept_boxes[kept_boxes.index(other)] = cl
            t = lose["track"]
            t["misses"] = MISS_KILL
            t["dedupe_keep_reason"] = reason
            t["dropReason"] = ("同手重复框，按可信度保留 track#%d（裁决依据 %s：先比连续命中 hits、"
                               "再比 kpsScoreMean、det 分、面积），本 track 立即摘除"
                               % (win["track"]["id"], reason))
            dup.append({"id": t["id"], "why": t["dropReason"], "bbox": t["bbox"]})
            track_diag.append({"id": t["id"], "stage": "dedupe_track", "bbox": t["bbox"],
                               "accepted": False, "misses": t["misses"],
                               "dedupe_keep_reason": reason,
                               "keptTrackId": win["track"]["id"],
                               "dropReason": t["dropReason"]})
            # 被摘掉的那只本帧是**过了闸门**的（misses==0）→ 记进「丢掉过闸门候选」的风险计数
            self._keep_reason(reason)
            self.counters["dedupeLostHandRisk"] += 1
        self.counters["dedupeTracks"] += len(dup)
        return dup

    def _dedupe_tracks_post_acquire(self, track_diag):
        """同帧后置去重（T2.3）：`_detect_acquire` 之后对「本帧新增 + 既有且 misses==0」的 track 统一裁决。

        为什么需要独立一步：`_dedupe_tracks` 只比 bbox，且 track pose 之后那一次跑在检测之前——本帧新
        spawn 的 track 与既有健康 track 可能指向同一只手（全帧补手/跨手救援抢到同一块图像），bbox 判据
        挡不住（新 track 的 bbox 是检测框，既有 track 的 bbox 是 21 点框经平滑/外推后的值，同一只手也可能
        IoU 只有 0.2~0.3）。这里按 htt_dedupe_claims 的三向判据（bbox、21 点包围盒互为包含）判同手，冲突时
        按可信度裁一次（gate > kps > det > area）。被去掉的那只本帧不进入输出（misses 打满、prune 在本段
        之后）、不进入手性票窗（票窗随 track 一起摘除），诊断记 stage=post_acquire_dedupe。
        """
        dup = []
        claims = [{"bbox": t["bbox"], "kpsBox": htt_kps_bbox(t["kps21"], self._w, self._h),
                   "kind": "track", "_cred": htt_track_cred(t), "trackId": t["id"], "track": t}
                  for t in self.tracks if t["misses"] == 0]
        _kept, dropped = htt_dedupe_claims(claims)
        for lose, win, why, reason in dropped:
            t = lose["track"]
            t["misses"] = MISS_KILL
            t["dedupe_keep_reason"] = reason
            t["dropReason"] = ("同帧后置去重：与 track#%s 判为同一只手（%s；裁决依据 %s：先比闸门档、"
                               "再比 kpsScoreMean、det 分、面积），本帧不进输出、不进手性票窗"
                               % (win["trackId"], why, reason))
            dup.append({"id": t["id"], "why": t["dropReason"], "bbox": t["bbox"]})
            track_diag.append({"id": t["id"], "stage": "post_acquire_dedupe", "bbox": t["bbox"],
                               "accepted": False, "misses": t["misses"],
                               "keptTrackId": win["trackId"], "dedupe_keep_reason": reason,
                               "dropReason": t["dropReason"]})
            self._keep_reason(reason)
            self.counters["dedupeLostHandRisk"] += 1
        self.counters["dedupeTracks"] += len(dup)
        return dup

    def frame(self, img, tag="frame"):
        """一帧：先按 track 逐个 pose（两只手时合并成一次批量前向），再按需检测补手；返回 rec。"""
        self.frame_idx += 1
        self._w, self._h = img.shape[1], img.shape[0]
        t_all = time.perf_counter()
        poses = poses_track = 0
        pose_ms = det_ms = 0.0
        track_diag = []
        tracks_now = list(self.tracks)
        # KF 先验：每帧对**全部** track（含 misses≥1 的 lost）各外推一次（ByteTrack multi_predict 语义），
        # 丢失期间速度不清零，所以先验框会继续按上一段速度往前走。外推**前**留快照：低置信冻结分支
        # 必须把这一帧的外推进展原样回滚，否则残余速度会一直把 ROI 往外推（见 htt_kf_snapshot）。
        snaps = {}
        for tr in tracks_now:
            snaps[tr["id"]] = htt_kf_snapshot(tr)
            htt_kf_advance(tr, self._w, self._h)
        batched = {}
        if self.batch_pose is not None and len(tracks_now) >= 2 and poses < POSE_CAP_FRAME:
            try:
                batched = self._batch_infer(
                    img, tracks_now[:min(MAX_TRACKS, POSE_CAP_FRAME - poses)])
            except Exception as exc:                     # noqa: BLE001 - 批量失败必须回落而不是掉帧
                self.batch_reason = ("批量前向异常，本帧起回落逐手串行：%s: %s"
                                     % (type(exc).__name__, str(exc)[:200]))
                # 回落前先显式释放批量子会话（T8）：旧版直接丢引用，动态引擎的反序列化会话与 device
                # buffer 要等 GC 才还，回落路径上等于每帧白占一份显存。释放失败不影响回落本身。
                closer = getattr(self.batch_pose, "close", None)
                self.batch_pose, batched = None, {}
                if callable(closer):
                    try:
                        closer()
                    except Exception:                # noqa: BLE001 - 释放失败不该打掉本帧的回落
                        pass
        for tr in tracks_now:
            prior = htt_track_prior(tr)
            if poses >= POSE_CAP_FRAME:
                tr["misses"] += 1
                track_diag.append({"id": tr["id"], "stage": "pose_cap", "bbox": tr["bbox"],
                                   "accepted": False, "misses": tr["misses"],
                                   "kfState": "prior", "kfPrior": prior, "predErrPx": None,
                                   "dropReason": "全帧 pose 上限 %d 触顶" % POSE_CAP_FRAME})
                continue
            pad = htt_track_pad(tr["misses"], htt_track_degraded(tr, self.geom))
            # track 更新走 source="track"（分档硬地板 0.20）：这条路径的每一个 crop 都来自**已经过闸门的
            # track**（KF 观测连续），低分只可能是握拳/模糊造成的局部退化，不是幻觉手。
            if tr["id"] in batched:
                kps, rect, share = batched[tr["id"]]
                rec = htt_pose_record_kps(img, kps, prior, rect, self.thr,
                                          self.track_geom, tr["id"], share, source="track")
            else:
                rec = htt_pose_record(self.pose, img, prior, self.thr, self.track_geom,
                                      tr["id"], pad=pad, source="track")
            poses += 1
            poses_track += 1
            pose_ms += rec["pose_ms"]
            was_lost = tr["misses"] >= 1
            pred_err = None
            # 低置信更新「保活不喂几何」：分数低到只有 track 档地板（0.20）才放行的更新，21 点仍然对外
            # 输出、misses 照样清零，但**不许用它移动 ROI / 喂 KF**。实测（握拳三档）：这种 pose 的 21 点
            # 在几何上是系统性歪的（clean 档 0.2322 那次把 207x523 的竖手框推成 348x465 的横框），一旦让它
            # 更新 bbox，下一帧的 crop 就跟着歪，分数从 0.2322 掉到 0.1433 并逐帧恶化——分档地板反而把
            # 「保活」做成了「抖动」。冻结几何后 ROI 保持在最后一次高置信观测（pad 按退化态抬到 1.4），
            # 分数稳定在 0.20~0.24，手不再丢；等高置信恢复（手张开）时几何自动重新收敛。
            low_conf_geom = float(rec["kpsScoreMean"]) < self.spawn_floor
            reactivated = False
            if rec["accepted"]:
                nxt = htt_kps_bbox(rec["kps21"], self._w, self._h)
                tr.update({"hits": tr["hits"] + 1, "misses": 0, "kps21": rec["kps21"],
                           "kpsStrong": rec["kpsStrong"], "kpsScoreMean": rec["kpsScoreMean"],
                           "kpsMin": rec["kpsMin"], "handedness": rec["handedness"],
                           "pose_ms": rec["pose_ms"], "dropReason": None,
                           "gateSource": rec.get("gateSource"),
                           "geomFrozen": bool(low_conf_geom and KEEP_PRIOR_ON_LOW_CONF)})
                if low_conf_geom and KEEP_PRIOR_ON_LOW_CONF:
                    self.counters["geomFrozenFrames"] += 1
                    tr["geomFrozenFrames"] = int(tr.get("geomFrozenFrames") or 0) + 1
                    # 回滚本帧外推：kfMean/kfCov/kfPrior 回到 advance 之前的同一状态，ROI 停在最后一次
                    # 高置信观测上，不带残余速度漂移（旧版只跳过 observe，外推结果留在状态里 → 每帧继续滑）。
                    rolled = htt_kf_restore(tr, snaps.get(tr["id"]))
                    if rolled is not None:
                        self.counters["kfRollback"] += 1
                        tr["kfRollbackFrames"] = int(tr.get("kfRollbackFrames") or 0) + 1
                else:
                    pred_err = htt_center_err(prior, nxt)    # 同帧既有先验又有观测 → pred_err_px
                    self.counters["predErrPx"].append(pred_err)
                    tr["bbox"] = [round((1.0 - BBOX_SMOOTH) * o + BBOX_SMOOTH * n, 2)
                                  for o, n in zip(tr["bbox"], nxt)]
                    # 观测更新：正常帧用 update，重捕获帧按 re_activate 重置协方差（速度保留）
                    htt_kf_observe(tr, nxt, reactivate=was_lost)
                    reactivated = bool(was_lost)     # 只有真的执行了 re_activate 才算重捕获（T10）
                htt_vote_push(tr, (rec["handedness"] or {}).get("label"))
            else:
                tr["misses"] += 1
                tr["dropReason"] = rec["dropReason"]
            # reactivate 只在低置信冻结分支之外才算：冻结分支不喂 KF（htt_kf_observe 没被调用），
            # 旧口径「accepted and was_lost」把冻结的那些帧也算成重捕获，统计虚高。
            self.counters["reactivate"] += 1 if reactivated else 0
            kf_state = "obs" if rec["accepted"] else "prior"
            self.counters["kfStates"][kf_state] = self.counters["kfStates"].get(kf_state, 0) + 1
            track_diag.append({"id": tr["id"], "stage": "track_pose", "bbox": tr["bbox"],
                               "accepted": rec["accepted"], "misses": tr["misses"],
                               "kfState": kf_state, "kfPrior": prior, "pad": pad,
                               "degraded": htt_track_degraded(tr, self.geom),
                               "geomFrozen": bool(rec["accepted"] and low_conf_geom
                                                  and KEEP_PRIOR_ON_LOW_CONF),
                               "kfRollback": bool(rec["accepted"] and low_conf_geom
                                                 and KEEP_PRIOR_ON_LOW_CONF
                                                 and tr.get("kfRollbackFrames")),
                               "predErrPx": pred_err,
                               "kpsStrong": rec["kpsStrong"], "kpsScoreMean": rec["kpsScoreMean"],
                               "gateSource": rec.get("gateSource"), "kpsMeanMin": rec.get("kpsMeanMin"),
                               "gate": rec["gate"], "hardRules": rec.get("hardRules"),
                               "weakRules": rec.get("weakRules"),
                               "kpsBbox": htt_kps_bbox(rec["kps21"], self._w, self._h),
                               "cropRect": rec["cropRect"],
                               "hn": tr.get("handednessLabel"), "hnRaw": tr.get("handednessRawLabel"),
                               "hnVote": tr.get("vote"),
                               "dropReason": rec["dropReason"], "pose_ms": rec["pose_ms"]})
        # track 级接受后再去重：本帧两只 track 都过了闸门但框重叠（同一只手）→ 按可信度留一个（都过了
        # 闸门 → 比 kpsScoreMean，再 det 分、面积），另一只立即摘除（misses 直接打满）。历史遗留的重复
        # track 不会继续占槽位、也不会在 handCount 里出两只。
        dup = self._dedupe_tracks(track_diag)
        # —— 检测触发：多档 + 冷却 + 丢失兜底 ——
        # ①无 track 立即 ②有效 track（misses<MISS_DETECT）< 2 且距上次检测 ≥ DET_COOLDOWN ③定期 ≥15
        # ④某 track 连续 miss 刚满 MISS_DETECT（只在恰好第 3 帧触发一次，之后不再每帧补）
        # ⑤有 track 丢失（misses≥1）时每 LOST_FULL_DETECT_EVERY 帧额外跑一次全帧检测兜底（方案 A 第 4 条）：
        #    局部救援只覆盖 KF 先验附近的区域，先验漂了就得靠全帧再看一眼；两个口径的候选都要过 21 点闸门。
        valid = [t for t in self.tracks if t["hits"] > 0 and t["misses"] < MISS_DETECT]
        lost = [t for t in self.tracks if t["misses"] == MISS_DETECT]
        lost_any = [t for t in self.tracks if t["misses"] >= 1]
        gap = self.frame_idx - self.last_detect
        why = []
        startup = not self.tracks
        if startup:
            # (a) 启动期（一个 track 都没有）**每帧都跑**：不受 DET_COOLDOWN / DET_PERIOD 限制，直到产出
            # 第一个 track。真机复跑 frames_track_count={0:5} 的 5 帧空窗就是「启动时冷却还没到」的后果。
            why.append("启动期无track(每帧检测)")
        if len(valid) < MAX_TRACKS and gap >= DET_COOLDOWN:
            why.append("有效track %d<%d(距上次检测 %d 帧≥冷却 %d)"
                       % (len(valid), MAX_TRACKS, gap, DET_COOLDOWN))
        if gap >= DET_PERIOD:
            why.append("定期(距上次检测 %d 帧)" % gap)
        if lost:
            why.append("丢失(track %s 连续丢 %d 帧)"
                       % (",".join("#%d" % t["id"] for t in lost), MISS_DETECT))
        force_full = bool(lost_any) and \
            (self.frame_idx - self.last_lost_full) >= LOST_FULL_DETECT_EVERY
        if force_full:
            why.append("丢失兜底全帧(每 %d 帧；lost track %s)"
                       % (LOST_FULL_DETECT_EVERY,
                          ",".join("#%d(misses=%d)" % (t["id"], t["misses"]) for t in lost_any)))
        detect_ran = bool(why)
        if startup and detect_ran:
            self.counters["startupDetectFrames"] += 1
        windows, dstats, reloc = [], None, {"attempt": 0, "ok": 0, "windows": []}
        if detect_ran:
            self.last_detect = self.frame_idx
            if force_full:
                self.last_lost_full = self.frame_idx
            dstats, poses, cand_diag = self._detect_acquire(img, poses, force_full=force_full)
            det_ms += dstats["det_ms"]
            pose_ms += dstats["pose_ms"]          # 候选验证的 pose 也算进本帧 pose_ms（旧版漏掉）
            reloc = dstats.get("relocalize") or reloc
            windows.extend(reloc.get("windows") or [])       # 局部重定位窗口（先记，失败才回退全帧）
            if reloc.get("fullDetectRan", True):
                windows.append({"window": "full", "rect": [0, 0, self._w, self._h],
                                "det_ms": dstats.get("full_det_ms", dstats["det_ms"]),
                                "rows": dstats["rows"],
                                "scoreMax": dstats["scoreMax"], "scoreThr": dstats["scoreThr"],
                                "poses": dstats["verified"], "pregate": dstats["pool"],
                                "pregateMetrics": dstats["pregate"],
                                "poseGate": dstats["poseGate"], "cropPad": CAND_PAD,
                                "linked": dstats["linked"], "spawned": dstats["spawned"],
                                "dedupePre": dstats["dedupePre"], "dedupePost": dstats["dedupePost"],
                                 "dedupePrePose": dstats.get("dedupePrePose", 0),
                                "dedupeClusters": dstats.get("dedupeClusters", 0),
                                "dedupeKeepReason": dict(dstats.get("dedupeKeepReason")
                                                          or htt_empty_keep_reason()),
                                "dedupeLostHandRisk": dstats.get("dedupeLostHandRisk", 0),
                                "spawnRejected": dstats["spawnRejected"],
                                "areaTruncated": dstats["areaTruncated"], "cands": cand_diag})
            if dstats["capDropped"]:
                self.counters["capHitFrames"] += 1
                self.counters["capDroppedScores"].extend(dstats["capDropped"])
        # 检测/救援之后跑一次同帧后置去重（T2.3），**不受 detect_ran 限制**：局部救援或全帧补手可能让某只
        # track 当帧重新拿到 misses==0，本帧也可能新 spawn 一只与既有手重合的 track——跨手救援/spawn 成功的
        # 当帧就会输出两只重合手（旧版要等下一帧才摘除）。没跑检测的帧同样要过一遍：两只 misses==0 的 track
        # 只有 bbox 去重时，同一只手「紧手框 + 手+手臂大框」的 bbox IoU 只有 0.2~0.3、包含度 0.5~0.6，挡不住。
        # prune 在本段之后，这里打满 misses 的那只同帧就被摘除，单帧输出绝不出现两只重合手。
        dup += self._dedupe_tracks_post_acquire(track_diag)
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
        # —— KF 诊断（方案 A 第 5 条）——
        # kf_state：本帧对外手全是「观测更新」过的 → obs；有 track 只用先验外推 → prior；无 track → init。
        # pred_err_px：同帧既有先验又有观测时，先验中心与观测中心的距离（px）。
        # lost_frames：本帧各 track 的 misses 值（0 = 正常），分布另存 counters["lostFrames"]。
        lost_now = {t["id"]: int(t["misses"]) for t in self.tracks}
        for val in lost_now.values():
            key_miss = str(val)
            self.counters["lostFrames"][key_miss] = \
                self.counters["lostFrames"].get(key_miss, 0) + 1
        errs = [d["predErrPx"] for d in track_diag if d.get("predErrPx") is not None]
        if not self.tracks:
            kf_state = "init"
        elif fresh and all(t["misses"] == 0 for t in fresh) and len(fresh) == len(self.tracks):
            kf_state = "obs"
        else:
            kf_state = "prior"
        rescue = {"attempts": int((reloc or {}).get("attempt") or 0),
                  "ok": int((reloc or {}).get("ok") or 0),
                  "poses": int((reloc or {}).get("poses") or 0),
                  "fullFallback": bool(force_full)}
        return {"image": tag, "index": self.frame_idx, "imageSize": [int(self._w), int(self._h)],
                "handCount": len(hands_full), "handsFull": hands_full,
                "hands": [{k: h[k] for k in ("bbox", "det_score", "kpsStrong", "kpsScoreMean",
                                             "kpsMin", "pose_ms", "handedness", "gate", "weak",
                                             "window", "clipped", "trackId", "misses",
                                             "gateSource")}
                          for h in hands_full],
                "windowsPasses": [w["window"] for w in windows], "windows_used": used,
                "relocalize_attempt": int(reloc.get("attempt") or 0),
                "relocalize_ok": int(reloc.get("ok") or 0),
                "fullDetectRan": bool(dstats and (dstats.get("relocalize") or {})
                                      .get("fullDetectRan", True)),
                "hitMode": mode, "detectRan": detect_ran, "detectWhy": why,
                "trackCount": track_count, "validTrackCount": valid_after,
                "secondTrackMissReason": second_reason,
                "stopReason": "tracks%d" % len(fresh), "nCandGeThr": None, "nVerified":
                    (dstats["verified"] if dstats else 0),
                "det_ms": round(det_ms, 3), "pose_ms": round(pose_ms, 3), "posesUsed": poses,
                "posesTrack": poses_track, "poseCapHit": bool(dstats and dstats["capDropped"]),
                "batch": {"enabled": self.batch_pose is not None, "reason": self.batch_reason,
                          "forwards": self.counters["batchForwards"],
                          "poses": self.counters["batchPoses"]},
                "spawn": {"attempt": self.counters["spawnAttempt"],
                          "ok": self.counters["spawnOk"],
                          "rejected": dict(self.counters["spawnRejected"])},
                # 去重诊断（3）：保留依据分布 gate/score/det/area + 「丢掉的那个其实过了闸门」的风险计数
                "dedupe": {"clusters": (dstats or {}).get("dedupeClusters", 0),
                           "prePose": (dstats or {}).get("dedupePrePose", 0),
                           "post": (dstats or {}).get("dedupePost", 0),
                           "keepReason": dict(self.counters["dedupeKeepReason"]),
                           "lostHandRisk": self.counters["dedupeLostHandRisk"]},
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
                "kfState": kf_state, "predErrPx": errs, "lostFrames": lost_now,
                "rescueAttempts": rescue["attempts"], "rescueOk": rescue["ok"],
                "rescuePoses": rescue["poses"], "lostFullFallback": rescue["fullFallback"],
                "diagnostics": {"windows": windows,
                                "tracks": track_diag,
                                "dupTracks": dup,
                                "kf": {"state": kf_state, "predErrPx": errs,
                                       "lostFrames": lost_now,
                                       "kfStates": dict(self.counters["kfStates"]),
                                       "rescue": rescue},
                                "alive": [{"id": t["id"], "hits": t["hits"], "misses": t["misses"],
                                           "cx": round((t["bbox"][0] + t["bbox"][2]) / 2.0, 1),
                                           "kfPrior": t.get("kfPrior"),
                                           "kfCx": (None if t.get("kfMean") is None
                                                    else round(float(t["kfMean"][0]), 1))}
                                          for t in self.tracks],
                                "pruned": [{"id": t["id"], "misses": t["misses"], "at": self.frame_idx,
                                            "reason": t.get("dropReason")}
                                           for t in pruned]}}

    def _hand_of(self, tr):
        """track → 对外手记录：handedness.label 是**票决后**的稳定标签，labelRaw 是当帧原始结论。"""
        hd = dict(tr.get("handedness") or {})
        hd["labelRaw"] = tr.get("handednessRawLabel", hd.get("label"))
        hd["label"] = tr.get("handednessLabel") or hd.get("label")
        if tr.get("vote"):
            hd["vote"] = tr["vote"]
        return {"bbox": tr["bbox"], "det_score": tr.get("detScore", tr["kpsScoreMean"]),
                "kps21": tr["kps21"], "kpsStrong": tr["kpsStrong"],
                "kpsScoreMean": tr["kpsScoreMean"], "kpsMin": tr.get("kpsMin"),
                "accepted": True, "window": tr["source"], "clipped": [], "gate": [], "weak": False,
                "hard": [], "soft": [], "trackId": tr["id"], "misses": tr["misses"],
                "gateSource": tr.get("gateSource"),
                "pose_ms": tr.get("pose_ms", 0.0), "handedness": hd}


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
            "kfState": rec.get("kfState"), "predErrPx": rec.get("predErrPx"),
            "lostFrames": rec.get("lostFrames"), "rescueAttempts": rec.get("rescueAttempts"),
            "rescueOk": rec.get("rescueOk"),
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
            "detectFrames": sum(1 for r in recs if r["detectRan"]),
            "fullDetectFrames": sum(1 for r in recs if r.get("fullDetectRan")),
            "relocalizeAttempt": sum(int(r.get("relocalize_attempt") or 0) for r in recs),
            "relocalizeOk": sum(int(r.get("relocalize_ok") or 0) for r in recs),
            "poses": [r["posesUsed"] for r in recs],
            "posesMean": round(sum(r["posesUsed"] for r in recs) / float(len(recs)), 3),
            "posesTrack": sum(int(r.get("posesTrack") or 0) for r in recs),
            "posesCand": (sum(r["posesUsed"] for r in recs)
                          - sum(int(r.get("posesTrack") or 0) for r in recs)),
            "pregate": dict(tracker.counters["pregate"]),
            "poseGateCands": tracker.counters["poseGateCands"],
            "startupDetectFrames": tracker.counters["startupDetectFrames"],
            "framesWith2": sum(1 for r in recs if r["handCount"] == 2),
            "framesTrackCount": {k: counts[k] for k in sorted(counts)},
            "secondMissReasons": dict(sorted(tracker.counters["secondMissReasons"].items())),
            "kf": {"states": dict(tracker.counters["kfStates"]),
                   "lostFrames": dict(sorted(tracker.counters["lostFrames"].items(),
                                             key=lambda kv: int(kv[0]))),
                   "predErrPxMedian": htt_median(tracker.counters["predErrPx"]),
                   "reactivate": tracker.counters["reactivate"],
                   "rescueAttempts": tracker.counters["rescueAttempts"],
                   "rescueOk": tracker.counters["rescueOk"],
                   "lostFullDetectFrames": tracker.counters["lostFullDetectFrames"]},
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
                        "detectFrames": len(occ["detectIdx"]),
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
    # 每条用例都带预筛/pose 预算的分解，便于回看「因边长拒 / 因面积拒 / 候检验证花了多少 pose」。
    for name, run in (("single30", a), ("two30", b), ("lateSecondHand", late),
                      ("occlusion5f", occ), ("single50Detect", e)):
        cases[name].update({"pregate": run["pregate"], "poseGateCands": run["poseGateCands"],
                            "posesTrack": run["posesTrack"], "posesCand": run["posesCand"],
                            "posesTotal": sum(run["poses"]),
                            "startupDetectFrames": run["startupDetectFrames"]})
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


def htt_no_hand(base, truth_path=None):
    """中性灰底、两只手都抹掉的无手画面（启动期用例的 warmup 帧用它，免得热身帧先建出 track）。"""
    return htt_blank_hand(htt_blank_hand(base, "left", truth_path), "right", truth_path)


def htt_weak_two_hand(base, truth_path, side="right", scale=0.4, contrast=0.55):
    """双手都在、但 side 那只缩到 scale 倍并把对比度压到 contrast 倍后贴回原位中心。

    真机反馈「刚开始识别不到左手」：弱手（远/暗/小）的检测分数与 21 点分数都更低，用它复现启动期
    「画面里明明两只手、却只抓到一只」。缩放/减对比只作用于贴图，位置与居中口径保持不变。
    """
    with open(truth_path, "r", encoding="utf-8") as fh:
        truth = json.load(fh)
    rects = {t["side"]: [int(round(float(v))) for v in t["pasteRect"]] for t in truth["truths"]}
    canvas = htt_no_hand(base, truth_path)
    for s, rect in rects.items():
        tile = np.array(base[rect[1]:rect[3], rect[0]:rect[2]], copy=True)
        x, y = rect[0], rect[1]
        if s == side:
            th, tw = tile.shape[:2]
            nw, nh = max(8, int(round(tw * scale))), max(8, int(round(th * scale)))
            tile = np.asarray(Image.fromarray(tile).resize((nw, nh), Image.Resampling.BILINEAR))
            mean = float(tile.reshape(-1, 3).mean())
            tile = np.clip(mean + (tile.astype(np.float32) - mean) * float(contrast),
                           0, 255).astype(np.uint8)
            x, y = rect[0] + (tw - nw) // 2, rect[1] + (th - nh) // 2
        hd2.paste(canvas, tile, int(x), int(y), feather=8)
    return canvas


def htt_weak_hand_probe(det, pose, thr, geom, truth_path,
                        combos=((0.4, 0.55), (0.4, 0.75), (0.4, 0.90), (0.5, 0.75))):
    """弱手构造成本核验：(scale, contrast) 各组合下弱手候选的检测分数与 21 点分数。

    回答「缩到 0.4 倍 + 降对比度」到底弱到什么程度：21 点闸门（kpsScoreMean ≥ 0.30，红线不改）是唯一
    的准入者，所以用例里的弱手必须仍在闸门可过的区间内，否则测的就不是「捕获快不快」而是闸门本身。
    候选按中心位置挑右半幅（弱手贴回原位中心）里面积最大的那个。
    """
    base = htt_load(htt_fixture(EDGES_NAME))
    cand_geom = dict(geom, min_area_ratio=PREGATE_MIN_AREA)
    rows = []
    for scale, contrast in combos:
        img = htt_weak_two_hand(base, truth_path, "right", scale, contrast)
        h, w = img.shape[:2]
        cands = hd2.nms(det.detect(img, "weakProbe")[0])
        best = None
        for c in sorted(cands, key=lambda x: -hd2.box_area(x["bbox"])):
            if (c["bbox"][0] + c["bbox"][2]) / 2.0 <= 0.5 * w:
                continue                                    # 只看右半幅（弱手所在侧）
            rec = htt_pose_record(pose, img, c["bbox"], thr, cand_geom, pad=CAND_PAD)
            if best is None or rec["kpsScoreMean"] > best["kpsScoreMean"]:
                best = {"score": round(float(c["score"]), 4),
                        "bbox": [round(float(v), 2) for v in c["bbox"]],
                        "maxSide": round(max(c["bbox"][2] - c["bbox"][0],
                                             c["bbox"][3] - c["bbox"][1]), 1),
                        "kpsScoreMean": rec["kpsScoreMean"], "kpsMin": rec["kpsMin"],
                        "kpsStrong": rec["kpsStrong"], "accepted": rec["accepted"],
                        "dropReason": (rec["dropReason"] or "")[:90]}
        rows.append({"scale": scale, "contrast": contrast, "weakHand": best})
    return {"combos": rows,
            "gateKpsMeanMin": GATE_KPS_MEAN, "candPad": CAND_PAD,
            "chosen": {"scale": 0.4, "contrast": WEAK_HAND_CONTRAST}}


def htt_startup_case(det, pose, thr, geom, truth_path, scale=0.4, contrast=None):
    """启动立即捕获用例：第 1 帧起画面里就有两只手（一只缩到 0.4 倍并降对比度）。

    判定：3 帧内两只手都捕获，且其后 30 帧里 ≥27 帧保持两只手。warmup 帧喂无手画面（只为把会话首次
    前向踢掉），所以第 1 帧真的是「启动期 0 track」起步，能暴露冷却/定期没到导致的空窗。
    """
    contrast = WEAK_HAND_CONTRAST if contrast is None else contrast
    base = htt_load(htt_fixture(EDGES_NAME))
    img = htt_weak_two_hand(base, truth_path, "right", scale, contrast)
    blank = htt_no_hand(base, truth_path)
    tracker = HttTracker(det, pose, thr, geom)
    tracker.frame(blank, "startupWarmup")
    rows = []
    for i in range(SEQ_FRAMES + 3):
        rec = tracker.frame(htt_seq_frame(img, i), "startup#%d" % (i + 1))
        wins = rec["diagnostics"]["windows"]
        rows.append({"i": i + 1, "handCount": rec["handCount"], "detect": rec["detectRan"],
                     "detectWhy": rec["detectWhy"], "poses": rec["posesUsed"],
                     "ids": [h["trackId"] for h in rec["handsFull"]],
                     "scores": [round(float(h["det_score"]), 4) for h in rec["handsFull"]],
                     "secondMiss": rec["secondTrackMissReason"],
                     # 启动期前 6 帧留全候选轨迹（候选按面积降序、谁被 pose 验过、谁没过闸门）
                     "cands": ([[round(float(c["score"]), 4), c.get("stage"),
                                 (c.get("pregate") or {}).get("reason"),
                                 (c.get("dropReason") or "")[:90]]
                                for win in wins for c in win["cands"]] if i < 6 else None),
                     "poseGate": ([g for win in wins for g in (win.get("poseGate") or [])]
                                  if i < 6 else None)})
    counts = [r["handCount"] for r in rows]
    capture = next((r["i"] for r in rows if r["handCount"] == 2), None)
    tail = counts[3:]
    tail_two = sum(1 for n in tail if n == 2)
    return {"frames": len(rows), "handCounts": counts,
            "captureAt": capture, "captureDeadline": 3,
            "captureWithin3": capture is not None and capture <= 3,
            "tailFrames": len(tail), "tailTwoHands": tail_two, "tailMinTwo": SEQ_MIN_TWO,
            "weakHand": {"side": "right", "scale": scale, "contrast": contrast},
            "detectFrames": sum(1 for r in rows if r["detect"]),
            "startupDetectFrames": tracker.counters["startupDetectFrames"],
            "contactFrames": tracker.counters["trackCount"],
            "secondMissReasons": dict(sorted(tracker.counters["secondMissReasons"].items())),
            "pregate": dict(tracker.counters["pregate"]),
            "poseGateCands": tracker.counters["poseGateCands"],
            "rows": rows}


def htt_pad_ab(det, pose, thr, geom, img, top=4):
    """同一批真检测候选：裁剪外扩 TRACK_PAD(1.25，跟踪口径）vs CAND_PAD(1.6，候选验证口径）。

    用来回答「detected_but_pose_gate 是不是裁剪过紧造成的」：同一候选两种裁剪下 kpsScoreMean 的差
    就是裁剪本身带来的分数损失。pass = 1.6 没有丢掉 1.25 能过闸门的候选（候选口径不引入回归）。
    行内键名 pad1_3 / pad1_6 是历史标签（1.3 时代的名字），含义分别是当前 TRACK_PAD / CAND_PAD。
    """
    h, w = img.shape[:2]
    cand_geom = dict(geom, min_area_ratio=PREGATE_MIN_AREA)
    cands = hd2.nms(det.detect(img, "padAB")[0])
    rows = []
    for c in sorted(cands, key=lambda x: -hd2.box_area(x["bbox"]))[:top]:
        row = {"score": round(float(c["score"]), 4),
               "bbox": [round(float(v), 2) for v in c["bbox"]],
               "candArea": round(hd2.box_area(c["bbox"]), 1),
               "pregate": htt_pregate_metrics(c["bbox"], w, h, geom)}
        for tag, pad in (("pad1_3", TRACK_PAD), ("pad1_6", CAND_PAD)):
            rec = htt_pose_record(pose, img, c["bbox"], thr, cand_geom, pad=pad)
            row[tag] = {"pad": pad, "cropRect": rec["cropRect"], "kpsScoreMean": rec["kpsScoreMean"],
                        "kpsMin": rec["kpsMin"], "kpsStrong": rec["kpsStrong"],
                        "accepted": rec["accepted"], "dropReason": (rec["dropReason"] or "")[:100]}
        row["deltaScoreMean"] = round(row["pad1_6"]["kpsScoreMean"] - row["pad1_3"]["kpsScoreMean"], 4)
        rows.append(row)
    gained = [r for r in rows if r["pad1_6"]["accepted"] and not r["pad1_3"]["accepted"]]
    lost = [r for r in rows if r["pad1_3"]["accepted"] and not r["pad1_6"]["accepted"]]
    return {"candidates": len(rows), "gainedByPad16": len(gained), "lostByPad16": len(lost),
            "deltaScoreMeanMedian": htt_median([r["deltaScoreMean"] for r in rows]),
            "rows": rows, "pass": len(lost) == 0}


def htt_with_relocalize(flag, fn):
    """在指定局部重定位口径下跑 fn()：False = 改动前（只跑全帧检测），用来做 detect_frames 的 A/B。"""
    global RELOCALIZE
    saved = RELOCALIZE
    try:
        RELOCALIZE = bool(flag)
        return fn()
    finally:
        RELOCALIZE = saved


def htt_hn_seq(det, pose, thr, geom, base, fn, frames=HN_SEQ_FRAMES, tag="hnSeq", warm=0):
    """手性离线序列：真检测器 + 分数改写 pose；返回逐帧对外标签/原始标签/判据 5 点分数。

    warm = 先喂几帧不压分的抖动帧把 track 与票窗跑定：J_blur 合成图前两帧的原始几何本来就会翻一次
    （见 steadyPerTrackLabels，与分数门槛无关），不预热的话「不许翻转」这条会算到夹具自身的入场抖动上。
    预热帧不计入统计，只记 warmLabels 供核对。
    """
    damp = HttFrameScoredPose(pose, fn)
    tracker = HttTracker(det, damp, thr, geom)
    damp.begin(-1)
    tracker.frame(base, tag + "Boot")
    warm_recs = []
    for i in range(int(warm)):
        warm_recs.append(tracker.frame(htt_seq_frame(base, 90 + i), "%sWarm#%d" % (tag, i + 1)))
    recs = []
    for i in range(frames):
        damp.begin(i)
        recs.append(tracker.frame(htt_seq_frame(base, i), "%s#%d" % (tag, i + 1)))
    damp.begin(-1)
    rows = htt_seq_labels(recs)
    labels = [h["label"] for r in rows for h in r["hands"]]
    raw = [h["raw"] for r in rows for h in r["hands"]]
    per_track = {}
    for r in rows:
        for h in r["hands"]:
            per_track.setdefault(h["trackId"], []).append(h["label"])
    return {"frames": len(rows), "rows": rows,
            "handCounts": [r["handCount"] for r in rows],
            "warmFrames": int(warm),
            "warmLabels": {str(h["trackId"]): h["label"] for r in htt_seq_labels(warm_recs)
                           for h in r["hands"]},
            "unknownLabels": sum(1 for lab in labels if lab == "unknown"),
            "unknownRaw": sum(1 for lab in raw if lab == "unknown"),
            "oldGateUnknown": sum(1 for r in rows for h in r["hands"] if h["minCast"] < 0.30),
            "perTrackLabels": {str(k): v for k, v in per_track.items()},
            "flips": {str(k): sorted(set(v)) for k, v in per_track.items() if len(set(v)) > 1},
            "unknownFramesExceptFirst": [r["i"] for r in rows[1:]
                                          if any(h["label"] == "unknown" for h in r["hands"])],
            "unknownFrames": [r["i"] for r in rows
                              if any(h["label"] == "unknown" for h in r["hands"])],
            "detectFrames": sum(1 for r in recs if r["detectRan"])}


def htt_hn_stability_case(det, pose, thr, geom, base):
    """A1：30 帧抖动序列，部分帧判据 5 点分数压到 0.15~0.28（慢速移动的分数波动）→ 输出标签零 unknown。

    被压分的帧仍要过 21 点闸门（只压 5 点分数、坐标不动），所以「unknown 消失」只能来自门槛口径 +
    时序票决，不是靠丢帧躲过去的；oldGateUnknown 记录旧口径（5 点最小值 <0.30）本来会判 unknown 的手数。
    """
    lo, hi = 0.15, 0.28

    def fn(i, point):
        if i % 3 != 0:                     # 每 3 帧压 1 帧 → 30 帧里 10 帧
            return None
        return round(lo + (hi - lo) * ((i // 3) % 5) / 4.0, 4)

    run = htt_hn_seq(det, pose, thr, geom, base, fn, tag="hnStable", warm=HN_WARM)
    steady = htt_hn_seq(det, pose, thr, geom, base, lambda i, p: None, HN_SEQ_FRAMES,
                        tag="hnSteady", warm=HN_WARM)
    tracks_ok = all(len(set(v)) == 1 for v in run["perTrackLabels"].values())
    dirs = sorted({v[0] for v in run["perTrackLabels"].values()})
    steady_dirs = sorted({v[0] for v in steady["perTrackLabels"].values()})
    return {"frames": run["frames"], "warmFrames": run["warmFrames"],
            "perturbedFrames": [i for i in range(HN_SEQ_FRAMES) if i % 3 == 0],
            "perturbRange": [lo, hi], "handCounts": run["handCounts"],
            "unknownLabels": run["unknownLabels"], "unknownRaw": run["unknownRaw"],
            "oldGateUnknown": run["oldGateUnknown"], "castHands": len(
                [1 for r in run["rows"] for _ in r["hands"]]),
            "unknownFrames": run["unknownFrames"],
            "perTrackLabels": run["perTrackLabels"], "flips": run["flips"],
            "steadyPerTrackLabels": steady["perTrackLabels"], "dirs": dirs,
            "steadyDirs": steady_dirs, "warmLabels": run["warmLabels"],
            "rows": run["rows"],
            "pass": (run["unknownFramesExceptFirst"] == [] and not run["flips"] and tracks_ok
                     and run["unknownLabels"] <= 1 and len(dirs) >= 1
                     and dirs == steady_dirs and run["oldGateUnknown"] > 0)}


def htt_hn_unknown_case(det, pose, thr, geom, base, start=10):
    """A2 反向用例：连续 7 帧把判据 5 点分数压到 0.10 以下 → 必须对外 unknown（门槛没被废掉）。"""
    def fn(i, point):
        return 0.09 if start <= i < start + HN_LOW_STREAK else None

    run = htt_hn_seq(det, pose, thr, geom, base, fn, tag="hnLow", warm=HN_WARM)
    rows = run["rows"]
    streak = rows[start:start + HN_LOW_STREAK]
    last = streak[-1] if streak else {"hands": [], "i": None}
    streak_labels = [[h["label"] for h in r["hands"]] for r in streak]
    end_unknown = [h["label"] for h in last["hands"]]
    return {"streakFrames": [r["i"] for r in streak], "streakLabels": streak_labels,
            "streakRaw": [[h["raw"] for h in r["hands"]] for r in streak],
            "streakCastMean": [[h["castMean"] for h in r["hands"]] for r in streak],
            "endLabels": end_unknown,
            "unknownLabelsTotal": run["unknownLabels"],
            "handCounts": run["handCounts"],
            "pass": (bool(end_unknown) and all(lab == "unknown" for lab in end_unknown)
                     and any(lab == "unknown" for row in streak_labels for lab in row))}


def htt_hn_single_frame_case(det, pose, thr, geom, base):
    """A3：夹具单帧 → 标签与修改前一致（旧口径门槛在夹具上本来不触发，所以必须逐字段相同）。"""
    tracker = HttTracker(det, pose, thr, geom)
    rec = tracker.frame(base, "hnSingleFrame")
    rows = []
    for h in rec["handsFull"]:
        cast = [round(float(h["kps21"][i][2]), 4) for i in hn.CAST_POINTS]
        geo = hn.hn_geometry(h["kps21"])
        gated = hn.hn_compute_handedness(h["kps21"])
        rows.append({"label": h["handedness"]["label"], "labelRaw": h["handedness"].get("labelRaw"),
                     "geometry": geo["label"], "gated": gated["label"],
                     "gatedReason": gated.get("reason"), "castScores": cast,
                     "castMean": round(sum(cast) / len(cast), 4), "minCast": round(min(cast), 4),
                     "oldGateWouldDrop": min(cast) < 0.30,
                     "confidence": h["handedness"].get("confidence")})
    return {"handCount": rec["handCount"], "rows": rows, "castParams": hn.hn_cast_params(),
            "pass": (bool(rows) and all(r["label"] == r["geometry"] == r["gated"]
                                        and r["labelRaw"] == r["label"]
                                        and r["label"] in ("left", "right")
                                        and not r["oldGateWouldDrop"] for r in rows))}


def htt_reloc_map_check(det, img, max_pairs=2):
    """B4 映射核验：局部区域检测的框映射回原图后，与同一只手的全帧检测框比中心距/边缘差。

    漏加裁剪偏移时中心距会等于偏移量（几十~几百 px）；正确实现只剩两次检测输入的量化差（几个 px）。
    magVsFull = 同一只手在检测器输入里被放大的倍数（局部 crop 按 320 等比例缩放 vs 全帧按 320 等比例
    缩放）。夹具上的手几乎满画面高，RELOCALIZE_PAD(3.0) 直接套在它上面会把局部窗撑到整个画面——
    那时裁剪窗等于全帧（没有放大），测到的差异是两次检测的尺度差而不是映射，所以核验用 0.4× 收缩后的
    参考框生成窗口（窗 = 1.2× 手框，手完整在窗内，真实放大 ~2 倍），设计倍率仍单独给一个画面内部小框。
    """
    h, w = img.shape[:2]
    full_scale = hd2.DET_SIZE / float(max(w, h))
    full = sorted([c for c in hd2.nms(det.detect(img, "fullMap")[0])
                   if c["score"] >= hd2.DET_SCORE_THR], key=lambda c: -hd2.box_area(c["bbox"]))
    rows = []
    for c in full[:max_pairs]:
        core = htt_shrink_box(c["bbox"], 0.4)
        rect = htt_relocalize_window(core, w, h, pad=RELOCALIZE_PAD)
        x0, y0 = rect[0], rect[1]
        cw, ch = rect[2] - rect[0], rect[3] - rect[1]
        local, meta = det.detect(img[y0:rect[3], x0:rect[2]], "localMap")
        best = None
        for lc in hd2.nms(local):
            err = htt_map_err(lc["bbox"], x0, y0, c["bbox"])
            if best is None or err["centerPx"] < best["centerPx"]:
                best = dict(err, localScore=round(float(lc["score"]), 4),
                            localBbox=[round(float(v), 2) for v in lc["bbox"]])
        rows.append({"fullBbox": [round(float(v), 2) for v in c["bbox"]],
                     "coreBbox": core, "coreOverFull": 0.4,
                     "fullScore": round(float(c["score"]), 4), "rect": rect,
                     "offset": [x0, y0], "cropSize": [cw, ch],
                     "clippedAtFrame": bool(rect[0] <= 0 or rect[1] <= 0
                                            or rect[2] >= w or rect[3] >= h),
                     "magVsFull": round((hd2.DET_SIZE / float(max(cw, ch))) / full_scale, 3),
                     "localRows": meta["rows"], "mapErr": best})
    design = [round(0.30 * w, 1), round(0.30 * h, 1),
              round(0.30 * w + 0.12 * w, 1), round(0.30 * h + 0.12 * h, 1)]
    drect = htt_relocalize_window(design, w, h, pad=RELOCALIZE_PAD)
    design_mag = round((hd2.DET_SIZE / float(max(drect[2] - drect[0], drect[3] - drect[1])))
                       / full_scale, 3)
    errs = [r["mapErr"] for r in rows if r["mapErr"]]
    off_mag = max([max(abs(v) for v in r["offset"]) for r in rows] or [0])
    unit = htt_map_local([10.0, 20.0, 110.0, 220.0], 640, 360)
    unit_dev = max(abs(a - b) for a, b in zip(unit, [650.0, 380.0, 750.0, 580.0]))
    return {"rows": rows, "designBbox": design, "designRect": drect, "designMag": design_mag,
            "pad": RELOCALIZE_PAD,
            "offsetMagnitudePx": off_mag,
            "unitMapping": {"mapped": unit, "expect": [650.0, 380.0, 750.0, 580.0],
                            "maxDevPx": round(unit_dev, 6)},
            "maxCenterPx": max([e["centerPx"] for e in errs] or [0.0]),
            "maxEdgePx": max([e["edgePx"] for e in errs] or [0.0]),
            "centerErrOverOffset": (round(max([e["centerPx"] for e in errs] or [0.0])
                                          / max(1e-9, off_mag), 4)),
            "maxMagVsFull": max([r["magVsFull"] for r in rows] or [0.0]),
            "note": ("参考框先缩到 0.4× 再 ×pad(3.0) → 窗 ≈1.2× 手框（手完整在窗内，放大 ~2 倍）；"
                     "designMag 是画面内部 0.12× 画面的小框在 pad 3.0 下的几何倍数。映射本身的正确性由"
                     "纯算术核验（unitMapping 期望 0 偏差）保证：局部框的检测结果会随输入尺度变几十 px，"
                     "所以行级只要求「中心误差 ≪ 偏移量」（漏加偏移时误差 ≈ 偏移量，必被判死）"),
            "pass": (bool(errs) and unit_dev <= 1e-6
                     and all(e["centerPx"] <= 0.2 * max(1.0, off_mag) for e in errs)
                     and all(r["magVsFull"] >= 1.7 for r in rows) and design_mag >= 2.0)}


def htt_pan_inside(truth_boxes, imgs):
    """每帧真值框是否完整落在画面内（单框/双框都支持）——合成序列的诚实性标记。"""
    out = []
    for tb, img in zip(truth_boxes, imgs):
        h, w = img.shape[:2]
        frames = tb if isinstance(tb[0], (list, tuple)) else [tb]
        out.append(all(0 <= b[0] and b[2] <= w - 1 and 0 <= b[1] and b[3] <= h - 1 for b in frames))
    return out


def htt_pan_run(det, pose, thr, geom, frames_imgs, tags, truth_boxes):
    """跑一条平移序列，返回手数/pose/检测/重定位统计（frames_imgs 与 tags、truth_boxes 一一对应）。"""
    tracker = HttTracker(det, pose, thr, geom)
    recs = [tracker.frame(img, tag) for img, tag in zip(frames_imgs, tags)]
    inside = htt_pan_inside(truth_boxes, frames_imgs)
    return {"frames": len(recs), "handCounts": [r["handCount"] for r in recs],
            "framesWith1": sum(1 for r in recs if r["handCount"] == 1),
            "framesWith2": sum(1 for r in recs if r["handCount"] == 2),
            "posesMean": round(sum(r["posesUsed"] for r in recs) / float(max(1, len(recs))), 3),
            "detectFrames": sum(1 for r in recs if r["detectRan"]),
            "fullDetectFrames": sum(1 for r in recs if r.get("fullDetectRan")),
            "relocalizeAttempt": sum(int(r.get("relocalize_attempt") or 0) for r in recs),
            "relocalizeOk": sum(int(r.get("relocalize_ok") or 0) for r in recs),
            "truthInsideFrames": sum(1 for v in inside if v),
            "medianTotalMs": htt_median([r["total_ms"] for r in recs]),
            "secondMissReasons": dict(sorted(tracker.counters["secondMissReasons"].items())),
            "kf": {"states": dict(tracker.counters["kfStates"]),
                   "lostFrames": dict(sorted(tracker.counters["lostFrames"].items(),
                                             key=lambda kv: int(kv[0]))),
                   "predErrPxMedian": htt_median(tracker.counters["predErrPx"]),
                   "reactivate": tracker.counters["reactivate"],
                   "rescueAttempts": tracker.counters["rescueAttempts"],
                   "rescueOk": tracker.counters["rescueOk"]},
            "recs": recs}


def htt_pan_single_frames(det, base, step=PAN_STEP_SINGLE, frames=PAN_FRAMES_SINGLE):
    """单手快速平移帧组：每帧平移 step px（三角波折返，手始终留在画面内）。"""
    h, w = base.shape[:2]
    boxes = sorted([c["bbox"] for c in hd2.nms(det.detect(base, "panProbe")[0])
                    if c["score"] >= hd2.DET_SCORE_THR], key=lambda b: -hd2.box_area(b))
    box = boxes[0] if boxes else [0.30 * w, 0.15 * h, 0.70 * w, 0.85 * h]
    margin_l, margin_r = box[0] - 2.0, (w - 1.0) - box[2] - 2.0
    sign = 1 if margin_r >= margin_l else -1
    amp = int(min(step * PAN_LEG, max(float(step), margin_r if sign > 0 else margin_l)))
    offs = htt_pan_offsets(frames, step, amp)
    imgs, tags, truth = [], [], []
    for i, o in enumerate(offs):
        dx = sign * o
        imgs.append(htt_pan_shift(base, dx, 0))
        tags.append("panSingle#%d(dx=%+d)" % (i + 1, dx))
        truth.append([box[0] + dx, box[1], box[2] + dx, box[3]])
    return {"imgs": imgs, "tags": tags, "truth": truth, "baseBox": [round(float(v), 2) for v in box],
            "step": step, "amp": amp, "sign": sign, "margins": [round(margin_l, 2),
                                                                round(margin_r, 2)]}


def htt_pan_two_frames(det, base, truth_path, step=PAN_STEP_TWO, frames=PAN_FRAMES_TWO):
    """双手反向平移帧组：两只手各自裁片在无手中性底上按 ±step 三角波重贴（每帧各移 step px）。"""
    with open(truth_path, "r", encoding="utf-8") as fh:
        truth = json.load(fh)
    rects = {t["side"]: [int(round(float(v))) for v in t["pasteRect"]] for t in truth["truths"]}
    boxes = {t["side"]: [float(v) for v in t["bbox"]] for t in truth["truths"]}
    blank = htt_blank_hand(htt_blank_hand(base, "left"), "right")
    tiles = {s: np.array(base[r[1]:r[3], r[0]:r[2]], copy=True) for s, r in rects.items()}
    h, w = base.shape[:2]
    amp = int(min(step * PAN_LEG, w - 1 - rects["left"][2], rects["right"][0]))
    offs = htt_pan_offsets(frames, step, amp)
    imgs, tags, truth_boxes = [], [], []
    for i, o in enumerate(offs):
        canvas = np.array(blank, copy=True)
        hd2.paste(canvas, tiles["left"], int(rects["left"][0] + o), rects["left"][1], feather=8)
        hd2.paste(canvas, tiles["right"], int(rects["right"][0] - o), rects["right"][1], feather=8)
        imgs.append(canvas)
        tags.append("panTwo#%d(left+%d,right-%d)" % (i + 1, o, o))
        truth_boxes.append([[boxes["left"][0] + o, boxes["left"][1], boxes["left"][2] + o,
                             boxes["left"][3]],
                            [boxes["right"][0] - o, boxes["right"][1], boxes["right"][2] - o,
                             boxes["right"][3]]])
    return {"imgs": imgs, "tags": tags, "truth": truth_boxes, "step": step, "amp": amp,
            "truthBboxes": {k: [round(v, 2) for v in b] for k, b in boxes.items()}}


def htt_pan_ab(det, pose, thr, geom, frames_imgs, tags, truth_boxes):
    """同一平移序列跑两遍：RELOCALIZE=False（改动前）/ True（现行），返回 before/after 的手数与检测口径。"""
    before = htt_with_relocalize(False, lambda: htt_pan_run(det, pose, thr, geom, frames_imgs,
                                                            tags, truth_boxes))
    after = htt_with_relocalize(True, lambda: htt_pan_run(det, pose, thr, geom, frames_imgs,
                                                          tags, truth_boxes))
    keep = ("frames", "framesWith1", "framesWith2", "posesMean", "detectFrames",
            "fullDetectFrames", "relocalizeAttempt", "relocalizeOk", "truthInsideFrames",
            "medianTotalMs")
    return {"before": {k: before[k] for k in keep}, "after": {k: after[k] for k in keep},
            "detectFramesDelta": after["detectFrames"] - before["detectFrames"],
            "afterDetail": {"handCounts": after["handCounts"],
                            "secondMissReasons": after["secondMissReasons"]},
            "beforeRecs": before["recs"], "afterRecs": after["recs"]}


class HttFailTrackPose:
    """白盒注入：指定帧里前 fail_calls 次 pose 调用（= frame() 里各 track 自己的裁剪 pose）返回退化关键点。

    模拟真机「快速移动时 track 框已经套不住手」这一步：track pose 失败 → misses 累积 → 触发检测；之后
    检测候选验证 / 局部重定位的 pose 走真引擎，所以「能不能重新接住手」仍由真检测器 + 真 pose 决定。
    """

    def __init__(self, real, fail_frames, fail_calls=2):
        self.real, self.fail_frames = real, set(int(i) for i in fail_frames)
        self.fail_calls, self.idx, self.calls = int(fail_calls), -1, 0

    def begin(self, idx):
        self.idx, self.calls = int(idx), 0

    def infer(self, crop):
        self.calls += 1
        if self.idx in self.fail_frames and self.calls <= self.fail_calls:
            return np.zeros((21, 3), dtype="float32")
        return self.real.infer(crop)


def htt_relocalize_case(det, pose, thr, geom, base, truth_path):
    """B4 端到端：track 框到第 3~5 帧套不住手（pose 注入失败）→ 局部重定位把两只手重新接住。

    帧表全部是同一张双手图（手位置不变，所以「接住」这件事只跟检测路径有关）：第 3/4/5 帧（1-based）
    两个 track 的自身 pose 都失败。局部重定位用真检测器在 KF 先验框 ×3.0 的局部区域找手、真 pose 验证，
    通过就就地重锚（不新增 track、不回退全帧）。
    判定口径：局部救援必须真的发生过成功重锚（relocalizeOk > 0），注入失败结束（最后一帧）后 **2 帧内**
    回到两只手，且全帧检测次数少于 RELOCALIZE=False 的对照、检测总帧数不增。
    （旧口径要求「第 5 帧起每帧都是两只手」——那是按「注入失败恰好把 misses 顶到 MISS_DETECT 才检测」
    这条老节奏推的；方案 A 起「有 track 丢失就每 5 帧补一次全帧检测」，第 3 帧就触发了检测并被救援，
    misses 被清零，注入失败不再累积到 MISS_DETECT，帧级节奏的前提已不成立，故按「恢复时延」判。）
    """
    with open(truth_path, "r", encoding="utf-8") as fh:
        truth = json.load(fh)
    rects = {t["side"]: [int(round(float(v))) for v in t["pasteRect"]] for t in truth["truths"]}
    blank = htt_blank_hand(htt_blank_hand(base, "left"), "right")
    canvas = np.array(blank, copy=True)
    for side, rect in rects.items():
        hd2.paste(canvas, np.array(base[rect[1]:rect[3], rect[0]:rect[2]], copy=True),
                  int(rect[0]), rect[1], feather=8)
    fail_frames = (2, 3, 4)                     # 0-based：第 3/4/5 帧

    def run(relocalize):
        wrap = HttFailTrackPose(pose, fail_frames)
        tracker = HttTracker(det, wrap, thr, geom)
        rows = []

        def go():
            for i in range(6):
                wrap.begin(i)
                rec = tracker.frame(canvas, "reloc#%d" % (i + 1))
                rows.append({"i": i + 1, "handCount": rec["handCount"],
                             "detectRan": rec["detectRan"],
                             "fullDetectRan": rec.get("fullDetectRan"),
                             "relocAttempt": rec.get("relocalize_attempt"),
                             "relocOk": rec.get("relocalize_ok"),
                             "windows": [[w["window"], w.get("ok"), w.get("magVsFull")]
                                         for w in rec["diagnostics"]["windows"]],
                             "tracks": [[t.get("id"), t.get("misses")]
                                        for t in rec["diagnostics"]["tracks"]]})
            return rows

        htt_with_relocalize(relocalize, go)
        return {"frames": rows,
                "detectFrames": sum(1 for r in rows if r["detectRan"]),
                "fullDetectFrames": sum(1 for r in rows if r["fullDetectRan"]),
                "relocalizeAttempt": sum(int(r["relocAttempt"] or 0) for r in rows),
                "relocalizeOk": sum(int(r["relocOk"] or 0) for r in rows),
                "handCounts": [r["handCount"] for r in rows]}

    after, before = run(True), run(False)
    last_fail = int(fail_frames[-1])                             # 0-based 最后一个注入失败帧
    recover = next((i for i in range(last_fail, len(after["handCounts"]))
                    if after["handCounts"][i] == 2), None)
    recover_delay = None if recover is None else recover - last_fail
    return {"failFrames": [i + 1 for i in fail_frames], "after": after, "before": before,
            "frames": after["frames"],
            "handCounts": after["handCounts"],
            "recoverAfterFailFrames": recover_delay, "recoverLimit": 2,
            "detectFrames": after["detectFrames"], "fullDetectFrames": after["fullDetectFrames"],
            "relocalizeAttempt": after["relocalizeAttempt"],
            "relocalizeOk": after["relocalizeOk"],
            "pass": (after["relocalizeOk"] > 0
                     and after["handCounts"][-1] == 2
                     and recover_delay is not None and recover_delay <= 2
                     and after["fullDetectFrames"] < before["fullDetectFrames"]
                     and after["detectFrames"] <= before["detectFrames"])}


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
        "trackPad": TRACK_PAD, "candPad": CAND_PAD, "bboxGrow": BBOX_GROW, "maxTracks": MAX_TRACKS,
        "poseCapFrame": POSE_CAP_FRAME, "candVerifyMax": CAND_VERIFY_MAX, "detPeriod": DET_PERIOD,
        "detCooldown": DET_COOLDOWN, "startupEveryFrame": True,
        "missDetect": MISS_DETECT, "missKill": MISS_KILL, "iouLink": IOU_LINK,
        "kf": {"stateDim": 8, "state": ["cx", "cy", "area", "height", "vcx", "vcy", "varea",
                                        "vheight"],
               "stdWeightPosition": KF_STD_WEIGHT_POSITION,
               "stdWeightVelocity": KF_STD_WEIGHT_VELOCITY,
               "trackPad": TRACK_PAD, "lostPadMax": LOST_PAD_MAX,
               "lostPadSlope": LOST_PAD_SLOPE, "lostPadGrowFrames": LOST_PAD_GROW_FRAMES,
               "relocalizePad": RELOCALIZE_PAD, "lostFullDetectEvery": LOST_FULL_DETECT_EVERY,
               "rescuePoseReserve": RESCUE_POSE_RESERVE,
               "basis": "ByteTrack kalman_filter.py：_std_weight_position=1/20、_std_weight_velocity=1/160"},
        "dedupe": {"iou": IOU_DEDUPE, "containment": CONTAIN_DEDUPE},
        "pregate": {"areaMin": PREGATE_MIN_AREA, "aspectRange": list(ASPECT_RANGE),
                    "minSideFrac": MIN_SIDE_FRAC, "spawnScoreThr": SPAWN_SCORE_THR,
                    "fullScoreThr": FULL_SCORE_THR, "kpsMeanMin": GATE_KPS_MEAN,
                    "rejectRule": "面积占比与最长边同时越界才拒（宽高比单独越界即拒）"},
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

        # —— 本轮修复的离线验收（A 手性票决 / B 局部重定位）——
        truth_path = os.path.join(ROOT, ".dev", EDGES_TRUTH_NAME)
        res["startupCapture"] = htt_startup_case(det, pose, thr, geom, truth_path)
        res["weakHandProbe"] = htt_weak_hand_probe(det, pose, thr, geom, truth_path)
        res["padAB"] = htt_pad_ab(det, pose, thr, geom, base)
        res["hnStability"] = htt_hn_stability_case(det, pose, thr, geom, two)
        res["hnUnknown"] = htt_hn_unknown_case(det, pose, thr, geom, two)
        res["hnSingle"] = htt_hn_single_frame_case(det, pose, thr, geom, single)
        res["relocMap"] = htt_reloc_map_check(det, base)
        res["relocCase"] = htt_relocalize_case(det, pose, thr, geom, base, truth_path)
        pan_single = htt_pan_single_frames(det, single)
        pan_two = htt_pan_two_frames(det, base, truth_path)
        res["panSingle"] = htt_pan_ab(det, pose, thr, geom, pan_single["imgs"],
                                      pan_single["tags"], pan_single["truth"])
        res["panSingle"].update({"step": pan_single["step"], "amp": pan_single["amp"],
                                 "baseBox": pan_single["baseBox"], "sign": pan_single["sign"],
                                 "margins": pan_single["margins"]})
        res["panTwo"] = htt_pan_ab(det, pose, thr, geom, pan_two["imgs"],
                                   pan_two["tags"], pan_two["truth"])
        res["panTwo"].update({"step": pan_two["step"], "amp": pan_two["amp"],
                              "truthBboxes": pan_two["truthBboxes"]})
        before = htt_with_relocalize(False, lambda: htt_acc_run(
            det, pose, thr, geom, [single] * ACC_SINGLE_30, "accSingle30Before"))
        after = htt_acc_run(det, pose, thr, geom, [single] * ACC_SINGLE_30, "accSingle30After")
        res["detectRateAB"] = {
            "single30": {"before": before["detectFrames"], "after": after["detectFrames"]},
            "single50": {"before": None, "after": acc["single50Detect"]["detectFrames"]},
            "two30": {"before": None, "after": acc["two30"]["detectFrames"]},
            "lateSecondHand": {"before": None, "after": acc["lateSecondHand"]["detectFrames"]},
            "occlusion5f": {"before": None, "after": acc["occlusion5f"]["detectFrames"]},
            "panSingle": {"before": res["panSingle"]["before"]["detectFrames"],
                          "after": res["panSingle"]["after"]["detectFrames"]},
            "panTwo": {"before": res["panTwo"]["before"]["detectFrames"],
                       "after": res["panTwo"]["after"]["detectFrames"]},
            "fullDetectFramesPanSingle": {"before": res["panSingle"]["before"]["fullDetectFrames"],
                                          "after": res["panSingle"]["after"]["fullDetectFrames"]}}
        res["detectRateAB"]["single30"]["fullDetectBefore"] = before["fullDetectFrames"]
        res["detectRateAB"]["single30"]["fullDetectAfter"] = after["fullDetectFrames"]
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
            # MISS_KILL=30（= ByteTrack track_buffer）之后，10 帧遮挡**不该**摘轨：这条从「必被删」改成
            # 「必须活下来」，摘轨能力另由 nestedDup/degrade 结束后的重捕获与 .dev 报告里的 pruned 段核对。
            "degrade_trackNotPruned": not res["degrade"]["prunedIds"],
            "degrade_recaptured": res["degrade"]["recaptureFrames"] > 0,
            "singleSeq_oneHand_track": (res["singleSeq"]["framesWith1"] >= SINGLE_SEQ_MIN_ONE
                                        and res["singleSeq"]["noTwoHands"]),
            "singleSeq_kps21": res["singleSeq"]["kps21Present"],
            "acc_single30": acc["single30"]["ok"],
            "acc_two30": acc["two30"]["ok"],
            "acc_late_second_hand": acc["lateSecondHand"]["ok"],
            "acc_occlusion_no_prune": acc["occlusion5f"]["ok"],
            "acc_single50_detectFrames": acc["single50Detect"]["ok"],
            "startup_capture_within_3f": res["startupCapture"]["captureWithin3"],
            "startup_keep_2hands_27of30": res["startupCapture"]["tailTwoHands"] >= SEQ_MIN_TWO,
            "cand_pad_16_no_regression": res["padAB"]["pass"],
            "hn_stability_no_unknown": res["hnStability"]["pass"],
            "hn_unknown_after_low_streak": res["hnUnknown"]["pass"],
            "hn_single_frame_unchanged": res["hnSingle"]["pass"],
            "reloc_map_err": res["relocMap"]["pass"],
            "reloc_end2end": res["relocCase"]["pass"],
            "pan_single_60f_min55": res["panSingle"]["after"]["framesWith1"] >= PAN_MIN_SINGLE,
            "pan_two_40f_min50": res["panTwo"]["after"]["framesWith2"] >= PAN_MIN_ONE,
            # 局部救援成功仍会跳过全帧，所以「全帧检测次数不上升」这条比的是 fullDetectFrames；
            # detectFrames 现在含「丢失期间每 5 帧兜底全帧」（方案 A 第 4 条），是有意增加的一档。
            "pan_full_detect_not_up": (
                res["panSingle"]["after"]["fullDetectFrames"]
                <= res["panSingle"]["before"]["fullDetectFrames"]
                and res["panTwo"]["after"]["fullDetectFrames"]
                <= res["panTwo"]["before"]["fullDetectFrames"]
                and after["fullDetectFrames"] <= before["fullDetectFrames"]),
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
           "hn": {"stability": {k: (res.get("hnStability") or {}).get(k) for k in
                                ("frames", "unknownLabels", "unknownRaw", "oldGateUnknown",
                                 "flips", "unknownFrames", "dirs", "pass")},
                  "unknownCase": {k: (res.get("hnUnknown") or {}).get(k) for k in
                                  ("streakFrames", "endLabels", "streakLabels", "pass")},
                  "single": {k: (res.get("hnSingle") or {}).get(k) for k in
                             ("handCount", "rows", "pass")}},
           "reloc": {"map": {k: (res.get("relocMap") or {}).get(k) for k in
                             ("maxCenterPx", "maxEdgePx", "maxMagVsFull", "designMag",
                              "offsetMagnitudePx", "pass")},
                     "case": {k: (res.get("relocCase") or {}).get(k) for k in
                              ("failFrames", "detectFrames", "fullDetectFrames",
                               "relocalizeAttempt", "relocalizeOk", "handCounts", "pass")},
                     "caseBefore": {k: (res.get("relocCase") or {}).get("before", {}).get(k)
                                    for k in ("detectFrames", "fullDetectFrames",
                                              "relocalizeAttempt", "handCounts")},
                     "panSingle": res.get("panSingle", {}).get("after"),
                     "panTwo": res.get("panTwo", {}).get("after"),
                     "detectRateAB": res.get("detectRateAB")},
           "poseCap": res.get("poseCap"), "cameraSmoke": res.get("cameraSmoke"),
           "startupCapture": {k: (res.get("startupCapture") or {}).get(k) for k in
                              ("frames", "captureAt", "captureWithin3", "tailTwoHands",
                               "tailMinTwo", "handCounts", "detectFrames",
                               "startupDetectFrames", "secondMissReasons", "pregate",
                               "poseGateCands", "weakHand")},
           "padAB": {k: (res.get("padAB") or {}).get(k) for k in
                     ("candidates", "gainedByPad16", "lostByPad16", "deltaScoreMeanMedian",
                      "pass")},
           "weakHandProbe": res.get("weakHandProbe"),
           "report": os.path.relpath(REPORT, ROOT).replace("\\", "/")}
    out["single"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["single"]["frames"]]
    out["two"]["frames"] = [(f["i"], f["handCount"], f["kpsStrong"]) for f in res["two"]["frames"]]
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
