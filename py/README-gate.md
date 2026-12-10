# 误检闸门取证与阈值（`py/score_probe.py` 实测）

脚本：`py/score_probe.py`（关闸取原始分数，另算闸门判定）。命令：`py_run {"path":"py/score_probe.py","probe":true}`。
正样本 = `tests/fixtures/hand.png`（真手，584×727）；负样本 = `_shots/camera-probe.png`（宿舍空场景 + 背影，1280×720）。

## 1 模型事实（决定 bboxScore 的定义）

`end2end.onnx` 输入 `tensor(float) 1×3×256×256`（NCHW），输出只有 `simcc_x (1,21,512)` 与 `simcc_y (1,21,512)`，
**没有 bbox head**。因此 `bboxScore` 只能是热图峰值的框级代理：取 21 点峰值均值（= `kpsScoreMean`）。
（先试过「掌锚点 0/5/9/13/17 峰值均值」作框级分数：正样本 0.4667 < 负样本 0.4991，方向相反、不可用，故弃用。）

## 2 各样本实测值（mean 口径历史记录；口径修正见 §7）

| 样本 | 文件字节 | bboxScore | kpsScoreMean | kpsScoreMin | 手框面积/全帧 | 中指链长/掌尺度 | 指尖最大距/掌尺度 | 掌尺度px |
|---|---|---|---|---|---|---|---|---|
| pos `hand.png` | 413,447 | 0.5460 | 0.5460 | 0.4298 | 16.43% | 0.9904 | 0.9336 | 200.08 |
| neg#1 修复前落盘帧 | 1,389,029 | 0.4959 | 0.4959 | 0.4359 | 0.0% | 0.5714 | 0.7143 | 17.50 |
| neg#2 | 1,418,113 | 0.3804 | 0.3804 | 0.3367 | 4.85% | 0.6000 | 51.10 | 25.00 |
| neg#3 最终落盘帧 | 1,300,017 | 0.3412 | 0.3412 | 0.2657 | 5.89% | 18.7335 | 30.06 | 42.50 |

`_shots/camera-probe.png` 每次 `camera_probe` 跑完都会被同一路径首帧覆盖，故三张 neg 帧是同一空场景的不同采样帧。

21 点峰值（pos，索引 0→20）：
`0.5025 0.4505 0.5045 0.5795 0.7114 0.4775 0.5495 0.5971 0.6751 0.4298 0.5215 0.5993 0.6738 0.4525 0.5086 0.5598 0.6401 0.4713 0.5210 0.5248 0.5167`

21 点峰值（neg#3，索引 0→20）：
`0.4167 0.3248 0.2657 0.2867 0.3024 0.2960 0.3300 0.3183 0.3008 0.3236 0.3548 0.3469 0.3034 0.3429 0.3618 0.3848 0.3749 0.3563 0.4159 0.3850 0.3742`

## 3 阈值推导（只用上面这两组数；mean 口径历史记录，现用阈值见 §7）

- `detect_min_score`：pos 0.5460，neg 最大值 0.4959（neg#1）→ 无重叠，取中点 (0.4959+0.5460)/2 = 0.52095 → **0.52**。
  余量：正样本 +0.026，负样本 −0.024（对 neg#1），对 neg#2/#3 为 −0.14 / −0.18。
- `kps_min_score`：pos 0.4298，neg 区间 0.2657–0.4359 → **反向重叠、无分界**（neg#1 的 min 比正样本还高 0.006），
  按任务缺省取 **0.35**；该条只拦住 neg#2/#3（0.3367 / 0.2657），不作为主要拦截手段。
- 几何三条固定：链长比 [0.55,1.35]、指尖距比 ≥0.45、面积比 [0.5%,60%]。
  实测：pos 全过；neg#1 唯一被「面积 0%」拦住（链长比 0.5714、指尖距比 0.7143 都在允许范围内，勉强过），
  neg#2 面积 4.85% 过、被两条分数闸门拦，neg#3 被两条分数闸门 + 链长比 18.73 拦。
  即：不同采样帧的误检形态不固定，分数闸门与几何闸门互为兜底。

## 4 实现位置

- `py/detect_image.py:199-266`：`GATE_*` 常量、`gate_metrics`、`gate_reasons`、`gate_thresholds`（读 `py/config.json`）。
- `py/track.py:132-176`：`detect()` 过闸才返回；丢弃时 `dropped=1`、`gate_reasons` 记原因、`roi` 复位（不拿误检框继续喂 ROI）。
  返回的每只手新增 `bboxScore` / `kpsScoreMean` / `kpsScoreMin` / `gate`。
- `py/app.py:147,163`：`step()` 返回 `dropped`；`py/app.py:441`：`camera_probe` 每帧 JSON 增加 `dropped`。
- `py/config.json`：`detect_min_score: 0.485`、`kps_min_score: 0.3`（min 口径，见 §7）；代码缺省仍是 0.5 / 0.35。

## 5 验收记录（本次实测）

| 对照 | 命令 | 结果 |
|---|---|---|
| 阴性（真实摄像头，空场景，45 帧，阈值 0.52） | `py_run py/app.py`（`mode=camera_probe`） | `handFrames: 0`、`handsSeen: []`、45 帧全部 `hands:0`+`dropped:1`、`avgMs 21.79` |
| 阴性（阈值 0.5 时同样跑过一遍） | 同上 | `handFrames: 0`、`handsSeen: []`、45/45 `dropped:1` |
| 正样本 A | `py_run py/detect_image.py` | `hands: 1`、`gate: []`、bboxScore 0.546 |
| 正样本 B | `py_run py/app.py`（`mode=offline_image`） | `handsFrames: 30`/30、`handedness {left:30}`、`foldedLast [false×5]`、`calibration 标定完成` |

折叠 / 匹配 / 模板 / 手性代码未改动；摄像头服务 8848 未触碰；`_shots/` 未删任何文件。

## 6 已知风险（未验证项）

- `detect_min_score 0.52` 距正样本仅 0.026：真实摄像头下偏小 / 偏暗的手可能被 fail-closed 丢弃。
  单帧首检（整帧）是这道闸的最严时刻，一旦过闸即转 ROI（放大后峰值更高），因此实测风险集中在「首次进入」。
  未在真实带手摄像场景复测（无摄像头操作授权范围外的验证手段），如需放宽可只改 `py/config.json`。
- 三条几何阈值来自解剖学常识而非本批样本的分布（本批样本只用于确认它们不会误杀正样本）。

## 7 口径修正（关键点分数 mean → min，对齐官方）

`.research/decode-audit.md` 是与 MMPose 官方实现的逐项对照。官方 `mmpose/codecs/utils/post_processing.py:93-98`
的 `get_simcc_maximum` 取 `vals = min(max_x, max_y)`，我方原为两轴均值（`py/detect_image.py:135`、`py/track.py:112`），已改为官方口径。

| 量 | mean 口径（旧） | min 口径（现） | 比值 |
|---|---|---|---|
| pos bboxScore | 0.5460 | 0.5094 | 0.933 |
| pos kpsScoreMin | 0.4298 | 0.3683 | 0.857 |
| neg（`_shots/camera-probe.png`） | 有候选，bboxScore 0.4959 | **无候选**（strong<5，`gate:["no-candidate"]`） | — |

阈值按实测比值同比迁移以保持同一操作点（正样本余量仍约 −0.026）：`detect_min_score 0.52→0.485`、`kps_min_score 0.35→0.30`。
min 口径下 21 点坐标与改前逐字节相同；`camera_probe` 45 帧空场景 `dropped:1` 从 45/45 降到 1/45（负样本更早被 `GATE_STRONG` 单点线拦掉）。

## 8 分级闸门与 config 化的几何阈值（`py/fn_audit.py` / `py/fn_accept.py` 实测）

取证与逐条数值见 `_shots/fn-audit-report.md`（明细 `_shots/fn-audit.json`、`_shots/fn-gate-scan.json`）。

- `py/detect_image.py`：`GATE_TIP_SPREAD_MIN` / `GATE_AREA_RANGE` 常量改为 `gate_config()` 从 `py/config.json` 读
  `min_area_ratio 0.005` / `max_area_ratio 0.60` / `min_tip_spread 0.25` / `weak_min_score 0.30`（缺省值 = 原常量）。
  `min_tip_spread` 现由 `gate_rules` 从 `gate_config()` 结果直接取值（0.45 是几何比值当硬门槛时代的遗留，
  弱证据口径实测为 0.25；详见 `py/detect_image.py` 的 `GATE_GEOM_DEFAULT` 注释）。
- `gate_verdict()`：几何闸门（链长/间距/面积）任一不过仍丢弃；只有「仅分数不过」且 `bboxScore ≥ weak_min_score`
  的手保留并标 `weak=True`（`track.detect` 返回 `weak`，弱手不喂 ROI）；`app.step` 对该手五指 `certain=False`（fold 判据未改）。
- 两张 0 检出图的结论：`sunglasses` 是墨镜图标、图中无手（框宽 0、面积 0.00%、指尖距 0.0274 掌尺度）→ 正确拒识；
  `33` 的真实手在 256 输入下未被定位（21 点落在桌面边缘、掌尺度 26.69px、bboxScore 0.1727 反低于空场景 0.2761），
  放宽任何分数阈值都会先放进空场景误检，故保持 0；裁到手部区域后为得分不足但几何合格 → 由 weak 通路保留。

