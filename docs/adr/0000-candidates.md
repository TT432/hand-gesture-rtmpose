# 0000 候选长名单（开放式发现阶段，非定稿 ADR）

状态：发现阶段草稿。**本文不选型、不下结论**，只列候选与证据；`.research/` 抓取失败（GitHub API 403 限流），凡未落盘证据一律标「未取证」。
只读声明：本轮未改 `src/**`、`index.html`、`styles.css`、`tests/**`、`assets/**`、`vendor/**`，未装依赖、未联网抓二进制、未停 8848。

## 1. 检索结果先报诚实结论

- `.research/` 实际落盘：**0 文件 / 0 字节**。`gh_repo_snapshot` 共 5 次调用：1 次 `ok:true` 但 `matched:0`，4 次 `HTTP 403 API rate limit exceeded (58.152.20.140)`。限流是 IP 级未认证配额，换仓库无效，故按熔断停止重试。
- 因此本轮候选里**只有一类字段有硬证据**：本机 `node_modules/@mediapipe/tasks-vision@1.3.0` 的 `vision.d.ts`／`README.md`／`package.json` 与项目源码。其余仓库的许可、体积、活跃度、遮挡表现**全部未取证**，不得据此选型。

## 2. 候选长名单（A 层：手部检测与关键点）

| # | 候选 | 地址 | 许可 | 类型 / 输出 | 需构建 | 维护活跃度 | 证据 |
|---|---|---|---|---|---|---|---|
| A1 | MediaPipe Tasks Vision · `HandLandmarker`（本项目现状） | npm `@mediapipe/tasks-vision` | Apache-2.0 | 21 点 normalized landmarks + worldLandmarks + handedness；IMAGE/VIDEO 两模式；delegate CPU\|GPU | 否（纯 ESM） | 包版本 1.3.0 | `node_modules/@mediapipe/tasks-vision/package.json:3,22`；`vision.d.ts:943-1065`；`vision.d.ts:2828,29` |
| A2 | MediaPipe Tasks Vision · `GestureRecognizer` | 同上包 | Apache-2.0 | 在 A1 输出上再加 `gestures` 离散类别（canned 仅 7 类 + None） | 否 | 同上 | `vision.d.ts:799-940,899-905` |
| A3 | MediaPipe GestureRecognizer + 自定义分类器（Model Maker 自训） | `customGesturesClassifierOptions` | 未取证（训练侧） | 自定义手势类别，需自备数据集与训练管线 | 是（需训练环境） | 未取证 | 能力位存在：`vision.d.ts:910`；训练流程未取证 |
| A4 | MediaPipe 旧版 solutions（`@mediapipe/hands` 等） | mediapipe 仓库 legacy solutions | 未取证 | 21 点 + 手性 | 未取证 | 未取证（传闻已转 Tasks，未取证） | **未取证**（403） |
| A5 | `@tensorflow-models/hand-pose-detection`（TFJS） | tensorflow/tfjs-models | 未取证 | keypoints(+3D) + handedness，含 mediapipe/tfjs 两种 runtime | 未取证（疑需打包器，未取证） | 未取证 | **未取证**（403） |
| A6 | open-mmlab/mmpose（RTMPose-hand → ONNX） | open-mmlab/mmpose | 未取证 | 手部 21 点，ONNX 交付，需 onnxruntime-web 跑浏览器 | 是（Python 导出） | 未取证 | **未取证**（403）；体积/许可未取证 |
| A7 | handtrack.js | victordibia/handtrack.js | 未取证 | 仅手掌检测框/朝向，**无 21 点**（能力面属传闻，未取证） | 未取证 | 未取证 | **未取证** |
| A8 | 系统级 WebXR Hand Input | W3C WebXR Hand Input 规范 | 未取证 | 由设备提供关节姿态，浏览器网页可读 | 否 | 规范级 | **未取证**（且需特定硬件） |
| A9 | Kazuhito00/hand-gesture-recognition-mediapipe | 同名仓库 | 未取证 | MediaPipe 关键点 + Keras 分类 + 历史点 CSV 记录 | 是（Python 训练） | 未取证 | **未取证** |

## 3. 候选长名单（B 层：把关键点变成「逐指折叠」语义）

| # | 候选 | 地址 | 许可 | 机制 / 输出 | 需构建 | 维护 | 证据 |
|---|---|---|---|---|---|---|---|
| B1 | 自研三 cue 融合（现状） | `src/core/fingers.mjs` | 项目自有 | 外张角 0.45 + 指尖到腕距离 0.35 + 关节链长 0.2 → curl∈[0,1]，≥0.5 判折叠；链长塌缩时兜底抬 curl | 否 | 本项目 | `fingers.mjs:15,31-38,112-116,135-150` |
| B2 | fingerpose（andfc/fingerpose） | andfc/fingerpose | 未取证 | 声明式 per-finger curl 区间描述 + 手势定义列表，纯 JS 消费 21 点 | 未取证 | 未取证 | **未取证**（403） |
| B3 | MediaPipe canned gesture 分类器 | 同 A2 | Apache-2.0 | 只给 8 个离散标签，**无法表达任意手指组合** | 否 | 同上 | `vision.d.ts:899-905` |
| B4 | MediaPipe ImageClassifier 自训 tflite（关键点或图片当输入） | 同包 | Apache-2.0 | 离散类别分类 | 是（训练） | 同上 | `vision.d.ts:1380`（仅证明 API 存在） |

## 4. 候选长名单（C 层：动作记录与匹配）

| # | 候选 | 地址 | 许可 | 机制 | 现状/证据 |
|---|---|---|---|---|---|
| C1 | DTW + 32 帧重采样（现状） | `src/core/motion.mjs` | 项目自有 | 63 维帧特征（21 点×xyz，腕为原点除以掌尺度）→ 线性重采样 32 帧 → Sakoe-Chiba band 0.25 的 DTW → 平均代价 / SCORE_K 0.42 归一为分数，阈值 0.72，仅同手性模板参与 | `motion.mjs:5-8,72-141,231-246`；`landmarks.mjs:65-79` |
| C2 | $P Point-Cloud Recognizer | 论文/JS 实现均未取证 | 未取证 | 点云 + 贪婪匹配，样本少时无需训练 | **未取证** |
| C3 | $1 Unistroke Recognizer | 同上 | 未取证 | 单笔模板 + 重采样旋转归一 | **未取证** |
| C4 | HMM | 同上 | 未取证 | 状态序列概率模型，需多序列训练 | **未取证** |
| C5 | 小型 MLP/分类器（TFJS 或 tflite） | 未取证 | 未取证 | 需每类多段样本训练；样本极少时易过拟合 | **未取证** |
| C6 | 关键点/图像 embedding + 最近邻 | 同包 `ImageEmbedder` | Apache-2.0 | 向量检索式匹配，疑对时序动作不敏感 | `vision.d.ts:1471`（仅证明 API 存在，适用性未取证） |

## 5. 本机能证实的硬事实（可用于后续 ADR 的事实底）

- F1 `HandLandmarker` 输出含 `landmarks`、`worldLandmarks`、`handedness`；`numHands` **默认 1**，要双手必须显式设 2。[`vision.d.ts:1026,1047-1065`]
- F2 手性语义：类注释明确 `Left/Right` 指**被摄者**的手，输入水平镜像会翻转输出。[`vision.d.ts:1052-1064`]
- F3 本包类型层只有 `RunningMode = "IMAGE" | "VIDEO"`，即视频需自己按帧喂 `detectForVideo`。[`vision.d.ts:2828,1017`]
- F4 GPU 需显式传 `canvas`，否则按 CPU 走；`delegate: "CPU" | "GPU"`。[`vision.d.ts:2881,29`]
- F5 canned 手势类别全集：`None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou`（7 类 + None）——**不含任意三指组合**。[`vision.d.ts:899-905`]
- F6 `GestureRecognizerResult` 的 `gestures[i].index` 恒为 -1，多分类器结果无法合并成有序索引。[`vision.d.ts:934-939`]
- F7 模型资产实测 `assets/hand_landmarker.task` = 7,819,105 B；`vendor/vision_bundle.mjs` = 155,808 B。[`fs_stat` 实测]
- F8 `vendor/vision_bundle.mjs` 里 `FilesetResolver`、`HandLandmarker`、`GestureRecognizer`、`as GestureRecognizer` 四处字符串均可命中；项目实际只从包里 import 了前两者。[`vendor/vision_bundle.mjs:1`（整包单行，只能证明符号存在）]
- F9 官方 README 的隐私声明：处理在本机完成、不上传输入，但会向 Google 发送性能/使用指标。[`node_modules/@mediapipe/tasks-vision/README.md:212-227`]
- F10 现状匹配层是「2s 滑动窗 + 32 帧 + 同手性 DTW + 固定阈值 0.72」。[`README.md:31-32`；`motion.mjs:6-8`]

## 6. 本轮发现不了的部分（缺口，留给检索能力补齐）

- G1 **无关键词搜索**：工具只能按已知仓库/路径抓取，无法「搜『浏览器 手势 DTW 库』」这类开放式发现，候选长名单必然有漏（尤其 npm 生态与中文项目）。
- G2 **GitHub API 403 限流**：`gh_repo_snapshot` 现在对任何仓库都取不到树；A4-A9、B2、C2-C5 的许可/README 全部因此未取证。
- G3 **拿不到 issue/PR/发布日期**：无法判断维护活跃度与「已知遮挡/侧向缺陷」，所有「维护活跃度」列只能是未取证。
- G4 **无法比较模型体积**：不能下二进制，7.8 MB 只有本机这一个数据点。
- G5 **`zip_list` 打不开 `assets/hand_landmarker.task`**：文件头前 4 字节为 `00 00 50 4b`（PK 前有 2 字节前缀），工具要求偏移 0 即 `PK\x03\x04`，故 metadata JSON 与类别标签无法在此读取；缺口建议：新增「读取文件头 N 字节」只读工具（fs-read 域，无副作用）。
- G6 **无 GUI/无头截图能力**：本会话没有 `web_check` 类工具，无法跑真机或伪视频注入验证，也无法复现「伪视频恒 0 检出」以定位是注入链路还是模型问题。
- G7 **不能装依赖**：无法实装 TFJS / onnxruntime-web / fingerpose 做对照实验，方案优劣只能靠文档，不能靠实测。
- G8 **无 GPU 环境信息**：A1 的 `delegate` 实际表现（GPU 是否 init 成功）只有项目 SOP 的历史记录，本轮未复测。
- G9 **手指遮挡/侧向精度无任何一手证据**：官方 `hand_landmarker.md`、`gesture_recognizer.md` 两次抓取均失败，用户实测的「折叠被遮 → 判成伸直」「侧向骨架错位」目前只有用户口述，**未取证**。
- G10 **多人/双手同时的策略**：`numHands` 语义已证（默认 1），但官方对「双手互遮挡」是否降级的说明未取证。

## 7. 下一步需要的支持（不写在本文档内决策）

1. 给一把能按关键词检索 GitHub/npm 的能力（或一次性解除 403：token 或等配额刷新），用来补齐 A4-A9、B2、C2-C5 的 README/许可/活跃度证据。
2. 给「读文件头/解包 .task」的只读能力，用来取出 `hand_landmarker.task` 内 metadata 的类别标签，直接回答「内置能识别哪些手势」。
3. 给一次真机浏览器验证通道（或明确接受「真值只能来自人工口述」），否则「遮挡/侧向」相关结论永远停在未取证。
