# 0000 候选证据补齐（证据层，**不是定稿 ADR、不含选型结论**）

状态：对 `docs/adr/0000-candidates.md`（19 候选）的字段补证。本文只写「取到什么/没取到什么」与出处，**不做取舍排序、不写方案定稿**。
只读声明：本轮未改 `src/**`、`index.html`、`styles.css`、`tests/**`、`assets/**`、`vendor/**`；未装依赖、未停 8848（pid 50812）、未抓二进制、未新建 `.research/` 与 `docs/adr/` 之外的文件。
限流：本轮 12 次 `gh_search{"op":"repos"}` 全部 `ok:true`，**0 次 403**，故 `rate_limited=false`；`gh_search` 的 `query` 不接受 `/`，故按仓库 basename 检索后核对 `full_name`。

## 1. 证据表（19 候选；★/推送/许可 均来自 `gh_search{"op":"repos"}` 返回）

| 候选 | 仓库 | 许可 | stars | 最后推送 | 归档 | 证据来源 | 未取证件 |
|---|---|---|---|---|---|---|---|
| A1 MediaPipe HandLandmarker | unknown（文档只给 npm `@mediapipe/tasks-vision`） | Apache-2.0（疑在 mediapipe 仓，**推断**） | 38,068（同上，推断） | 2026-12-08（同上，推断） | 否 | 上轮 npm 硬证据 + 本轮 `google-ai-edge/mediapipe` search 结果 | 文档未写 owner/repo，**映射关系未取证** |
| A2 MediaPipe GestureRecognizer | 同上 unknown | Apache-2.0（推断同上） | 同上（推断） | 同上（推断） | 否 | 同上 | 同上 |
| A3 GestureRecognizer 自定义分类器 | unknown（`customGesturesClassifierOptions` 能力位） | 未取证 | 未取证 | 未取证 | 未取证 | 上轮 `vision.d.ts:910` | 训练侧仓库/许可/数据集 全未取证 |
| A4 MediaPipe legacy solutions | unknown（文档写「mediapipe 仓库」） | Apache-2.0（推断） | 38,068（推断） | 2026-12-08（推断） | 否 | `google-ai-edge/mediapipe` search 结果（`Cross-platform, customizable ML solutions for live and streaming media.`，C++） | legacy solutions 现存路径/是否废弃 **未取证**（取到的根 README 未提 legacy） |
| A5 TFJS hand-pose-detection | `tensorflow/tfjs-models` | Apache-2.0 | 14,818 | 2026-06-23T19:24:12Z | 否 | search 结果（`Pretrained models for TensorFlow.js`，TypeScript） | 是否需打包器：README 未陈述，**未取证** |
| A6 mmpose | `open-mmlab/mmpose` | Apache-2.0 | 8,108 | 2025-08-04T07:30:50Z | 否 | search 结果（`OpenMMLab Pose Estimation Toolbox and Benchmark.`，Python） | 体积/ONNX 产物/RTMPose-hand 是否在库内 **未取证** |
| A7 handtrack.js | `victordibia/handtrack.js` | MIT | 2,930 | 2022-07-20T05:33:23Z | 否 | search 结果（`A library for prototyping realtime hand detection (bounding box), directly in the browser.`，JavaScript） | 「无 21 点」仍是传闻：仓库 README 未取（本轮只取元数据） |
| A8 WebXR Hand Input | unknown（W3C 规范，非 GitHub 仓库） | 未取证 | 未取证 | 未取证 | 未取证 | 上轮 candidates.md:22 | 规范级证据未取证 |
| A9 Kazuhito00 手势识别 | `Kazuhito00/hand-gesture-recognition-using-mediapipe`（**与文档写的 `...-mediapipe` 结尾不同，实为 `-using-mediapipe`**） | Apache-2.0 | 777 | 2023-04-05T00:51:50Z | 否 | search 结果（Jupyter Notebook，描述原文见 JSON 回报） | README/训练产物未取 |
| B1 自研三 cue 融合 | 项目自有（`src/core/fingers.mjs`） | 项目自有 | — | — | — | candidates.md:29 | 无外部证据需求 |
| B2 fingerpose | `andfc/fingerpose` **不存在**（`andfc` 未命中该 owner；HTTP 404）；实际为 `andypotato/fingerpose` | MIT | 513 | 2023-05-01T11:11:50Z | 否 | `query=andfc` search 结果（无该仓库）+ `andfc/fingerpose` doc → HTTP 404 + `andypotato/fingerpose` search 结果 | 文档写错的 owner 已定位，但 **candidates.md 原文仍是 andfc**（不改他人文档） |
| B3 MediaPipe canned 分类器 | unknown（同 A2） | Apache-2.0（推断） | 推断同 A2 | 推断同 A2 | 否 | 上轮 `vision.d.ts:899-905` | 同 A2 |
| B4 ImageClassifier 自训 tflite | unknown（同包） | Apache-2.0（推断） | 推断同 A2 | 推断同 A2 | 否 | 上轮 `vision.d.ts:1380` | 训练侧未取证 |
| C1 DTW + 32 帧重采样 | 项目自有（`src/core/motion.mjs`） | 项目自有 | — | — | — | candidates.md:38 | — |
| C2 $P Point-Cloud | unknown | 未取证 | 未取证 | 未取证 | 未取证 | 本轮 `gesture sequence recognition dtw` 查询共 3 条结果，**无 $P/$1 的 JS 实现** | 论文/JS 实现未取证 |
| C3 $1 Unistroke | unknown | 未取证 | 未取证 | 未取证 | 未取证 | 同上 | 同上 |
| C4 HMM | unknown | 未取证 | 未取证 | 未取证 | 未取证 | 同上（命中项多为 Python/C# 学术项目） | 具体候选未取证 |
| C5 小型 MLP/分类器（TFJS 或 tflite） | unknown | 未取证 | 未取证 | 未取证 | 未取证 | 未做专门关键词检索（任务给定 5 个关键词已用尽） | 候选仓库未取证 |
| C6 embedding + 最近邻 | unknown（同包 `ImageEmbedder`） | Apache-2.0（推断） | 推断同 A2 | 推断同 A2 | 否 | 上轮 `vision.d.ts:1471` | 适用性未取证 |

> 「推断」= 由 npm 包名映射到 mediapipe 仓库的推理，**非**候选文档原文给出的地址，故不计为硬证据。

## 2. 新发现候选（上一轮长名单里**没有**的，来自 5 个开放式关键词 + 1 个补充查询）

5 个指定关键词各调用 1 次，前 5 条（不足 5 条则全列）逐条如下，**21 条命中全部不在** `0000-candidates.md` 中（即全部为新候选）；另加 1 条补充查询意外命中（`yeemachine/kalidokit`），合计新候选 22 条。

| 查询 | full_name | stars | 许可 | description（原文，超长截断） |
|---|---|---|---|---|
| hand gesture recognition javascript | Johnsuuuu/gesture-recognition | 16 | null | web-based real-time hand gesture recognition with React.js, Tensorflow.js and Fingerpose |
| 同上 | Pavankumar-Mhaske/Musition | 7 | null | Musition: Real-time emotion-driven music recommendations system using AI and deep learning.… |
| 同上 | Nasrin-99/A-Gesture-Controlled-3D-Voxel-Modeling-System | 6 | null | Voxel Architect is a browser-based 3D voxel modeling application controlled entirely through hand gestures.… |
| 同上 | martatesar/webxr-hands-gestures-recognition | 4 | null | webxr hands gestures recognition (typescript, three.js) |
| 同上 | ChiragBorse/OmniGesture-AI | 4 | null | 🤖 Real-time AI-powered hand gesture & sign language recognition using MediaPipe • ASL • BSL • ISL • 60FPS… |
| finger curl gesture（total 3） | ADITYASHAH-IITP/GESTURED-CONTROLLED | 5 | null | This project objective is to recognize the gesture of the fingers here assumed as individual flex sensor.… |
| 同上 | pratishthagolia-commits/Hand-Gesture-Youtube | 0 | null | A real-time, contactless YouTube controller that uses your webcam and hand gestures to control video playback.… |
| 同上 | kiruthic-avinash/Volume-Gesture-Win | 0 | null | Control Windows volume using your webcam. Point your index finger at the camera, curl the rest of your hand… |
| gesture sequence recognition dtw（total 3） | hiremutt/Embedded-Gesture-Access-Control-System-using-STM32F429I-DISC1 | 1 | null | Formalized a high-accuracy gesture recognition using DTW, microcontroller firmware to record and save hand movement sequence… |
| 同上 | Yusuf-Bulut-1907/Hand-Gesture-Recognition | 0 | null | Supervised classification of 3D hand gesture sequences (digits 0-9) using DTW, Edit Distance, and Deep Learning.… |
| 同上 | drmrashid/KinnectSignLang | 0 | MIT | A C# Kinect-based Omani Sign Language recognition system using Dynamic Time Warping (DTW).… |
| hand pose landmark browser | Absurd28/Hand_Gesture_racing_car_game | 2 | null | Racing game controlled by hand gestures in the browser. Uses MediaPipe Hand Landmarker… (fist=accelerate, open palm=brake)… |
| 同上 | 0dayfpv/pose-skeleton-hud | 1 | MIT | Real-time 553-landmark Cybernetic Pose (33), Hand/5-Finger (42) & 3D Face/Iris/Head (478) Biometrics Lab in the browser… |
| 同上 | KalpKan/emote-detector-web | 1 | null | Clash Royale emote detector in the browser: MediaPipe face/hand/pose landmarks + three gesture rules (flex, yawn, thumbs-up)… |
| 同上 | yerevanAudit/terminator-vision | 1 | MIT | Real-time computer-vision HUD in your browser — face mesh, head pose, gaze, emotion, hand gestures, age & distance.… |
| 同上 | mennaAltear78/hand_pose_recognition | 0 | null | A real-time hand pose estimation app built with React.js, TensorFlow.js, and JavaScript.… |
| hand gesture mediapipe web | ericwei97-cloud/gesture-synth | 176 | NOASSERTION | A camera-based musical instrument that transforms hand gestures into chords, melodies, and expressive synth controls… |
| 同上 | collidingScopes/stark-shapes | 92 | null | Animate shapes with hand gestures. Web tool built with threejs and mediapipe hand-tracking |
| 同上 | collidingScopes/iron-interface | 43 | null | An interactive 3D particle visualization controlled through hand gestures and voice.… |
| 同上 | DerpZhenjun/Web-based-Interactive-Particle-Solar-System | 26 | MIT | Interactive 3D particle solar system controlled by real-time hand gestures. Built with React Three Fiber, GLSL, and MediaPipe. |
| 同上 | Basasai/hand-gesture-game-controller | 21 | null | Control web or offline games using hand gestures detected via webcam, with MediaPipe and OpenCV.… |
| （补充查询 mediapipe，用于核 A1/A2/A4 仓库身份） | google-ai-edge/mediapipe | 38,068 | Apache-2.0 | Cross-platform, customizable ML solutions for live and streaming media. |
| 同上 | yeemachine/kalidokit | 5,734 | MIT | Blendshape and kinematics calculator for Mediapipe/Tensorflow.js Face, Eyes, Pose, and Finger tracking models. |

值得注意的是（**只是事实，不是结论**）：5 个关键词里 `finger curl gesture` 与 `gesture sequence recognition dtw` 全库仅各 3 条命中，且**没有一条是浏览器可用的 JS 库**；上述 21 条关键词命中中 16 条 `license=null`（1 条 `NOASSERTION`）。`google-ai-edge/mediapipe` 一行只用于核 A1/A2/A4 仓库身份，不计入新候选。

## 3. 三份文档取证与关键原句（原句逐字引用，仅标行号）

**(1) fingerpose**：请求路径 `andfc/fingerpose/README.md` → **HTTP 404**（该 owner 下无 fingerpose）；改用真实仓库 `andypotato/fingerpose/README.md` → **HTTP 200**，落盘 `.research/fetch/andypotato__fingerpose__README.md`（9,757 B，sha256 前缀 `77aafd9e0126`）。
- 「Gesture detection works in three steps: 1. Detect the hands' landmarks inside the video picture 2. Estimating the direction and curl of each individual finger 3. Comparing the result to a set of gesture descriptions」
- 「A gesture is defined by describing the expected curl and direction of each individual finger.」
- curl 只有三档：`| 0 | FingerCurl.NoCurl |` / `| 1 | FingerCurl.HalfCurl |` / `| 2 | FingerCurl.FullCurl |`
- 「The "score" is a number between 0 and 10 which describes how well a given combination of finger curl / positions matches a predefined gesture.」
- 「Currently, only one hand is supported at the same time. This is a limitation of the underlying `handpose` model and may or may not change in the future.」+「The `handpose` model has issues detecting a single stretched-out finger (for example index finger). It will occasionally not detect a finger going from "curled" to "not curled" or vice-versa.」

**(2) tfjs-models hand-pose-detection**：`tensorflow/tfjs-models/hand-pose-detection/README.md` → **HTTP 200**，落盘 `.research/fetch/tensorflow__tfjs-models__README.md`（4,283 B，sha256 前缀 `80aedc92db70`）。
- 「MediaPipe Hands can detect multiple hands, each hand contains 21 3D hand keypoints.」
- 「MediaPipeHands returns 21 keypoints. Each keypoint contains x and y, as well as a name. In addition, an array of 3D keypoints is returned.」
- 「For the `keypoints3D`, x, y and z represent absolute distance in a metric scale, where the origin is formed as an average between the first knuckles of index, middle, ring and pinky fingers.」
- runtime 配置原文：`runtime: 'mediapipe', // or 'tfjs'` 与 `solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/hands',`
- **关于「是否需构建 / 离线可行性」：README 全文没有相关陈述**（只在 `demos/` 里引用示例），该列仍标未取证；唯一可引的相干事实是上面的 `solutionPath` 示例走 CDN。

**(3) mediapipe 官方文档**：请求 `google-ai-edge/mediapipe/mediapipe/tasks/web/vision/gesture_recognizer/README.md` → **HTTP 404**；按规定换真实路径再试，`mediapipe/tasks/README.md` → **404**、`mediapipe/tasks/web/vision/hand_landmarker/README.md` → **404**、`mediapipe/tasks/web/README.md` → **404**、`README.md`（仓库根）→ **HTTP 200**，落盘 `.research/fetch/google-ai-edge__mediapipe__README.md`（8,294 B，sha256 前缀 `d42c778ce6fd`）。
- 「See https://developers.google.com/edge/mediapipe for the primary developer documentation site for MediaPipe.」
- 「MediaPipe contains everything that you need to customize and deploy to mobile (Android, iOS), web, desktop, edge devices, and IoT, effortlessly.」
- 「You can get started with MediaPipe Solutions by following the developer guides for each solution」+ 列表含 `vision`
- **gesture_recognizer 的任务级断言（web 端 API/模型/离线）本轮一条都没取到**，只有 HTTP 404 记录。

## 4. 仍缺什么证据（`still_missing`）

| 缺口 | 现状证据 |
|---|---|
| `gesture_recognizer` web 文档正文 | 4 条路径 404（见 §3(3)），一条原句都没有 |
| tfjs hand-pose-detection 是否需打包器 / 能否完全离线 | README 未陈述；只有 CDN `solutionPath` 示例 |
| A1/A2/A3/B3/B4/C6 与 mediapipe 仓库的**对应关系** | 候选文档只给 npm 包名，「Apache-2.0/38,068★」是对仓库的取值，映射属推断 |
| A4 legacy solutions 是否仍在 mediapipe 仓库 | 只取到仓库元数据与根 README |
| A8 WebXR Hand Input 规范 | 非 GitHub 仓库，本轮工具无法取证 |
| A7「无 21 点」、A6「ONNX 交付」 | 只有元数据，README/产物未取 |
| C2/C3 的 $P/$1 JS 实现 | 关键词查询全库仅 3 条命中且无 JS 实现 |
| C4/C5 具体候选仓库 | 未做专门关键词检索（给定关键词已用尽） |
| 所有候选的体积 / 性能 / 遮挡与侧向表现 | 无一手证据（不能下二进制） |
| `0000-candidates.md` 里 `andfc/fingerpose` 笔误 | 该文件只读，未修；正确址为 `andypotato/fingerpose` |
