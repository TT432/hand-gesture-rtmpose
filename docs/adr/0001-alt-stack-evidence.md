# 0001 换栈候选事实证据（证据层；本文只记录事实与出处，不做取舍排序）

只读声明：未改 `src/**`、`index.html`、`styles.css`、`tests/**`、`assets/**`、`vendor/**`；未装依赖、未抓二进制、未停 8848；除 `.research/fetch/` 与本文外未落任何文件。
取件方式：`gh_search` op=`doc` 成功即 HTTP 200（`ok:true` 并落盘给 sha256）；失败原样回报 `http_status`，未重试掩盖。
限流：`op=doc`/`op=repos` 全部 `ok:true`；`op=code` 1 次 → HTTP 403「API rate limit exceeded」，按工具契约不重试。

## 1. 事实表

| 目标 | 关键事实（原文引用） | 出处（repo/path，HTTP） | 未取证项 |
|---|---|---|---|
| 1 onnxruntime-web 版本/依赖 | `"version": "1.33.0"`、`"license": "MIT"`；dependencies = `flatbuffers ^25.1.24`、`guid-typescript ^1.0.9`、`long ^5.2.3`、`onnxruntime-common file:../common`、`platform ^1.3.6`、`protobufjs ^7.2.4` | microsoft/onnxruntime `js/web/package.json` 200（L2、L10、L12-L19） | 该 version 是主分支 HEAD 值，**不是 npm registry 已发布版本**（无 registry 能力） |
| 1 是否要求 Node 构建 | `"prepare": "tsc --build ./script"`、`"build": "node ./script/build"`、`"prepack": "node ./script/build && node ./script/prepack"`、`"pull:wasm": "node ./script/pull-prebuilt-wasm-artifacts"` | 同上 `js/web/package.json` 200（L20-L30） | 发布产物是否含预构建 dist/ 未取证（未取 npm tarball） |
| 1 后端 | 「ONNX Runtime Web is a Javascript library for running ONNX models on browsers and on Node.js.」「has adopted WebAssembly and WebGL technologies」；兼容表：WebAssembly(CPU) 全平台+Node.js「✔️[1]」，「Node.js only support single-threaded `wasm` EP」；WebGPU 仅 Win/Mac Chromium（iOS/Safari/FF/Node 为 ❌）；「WebGL support is in maintenance mode」「WebGPU backend is still an experimental feature」 | microsoft/onnxruntime `js/web/README.md` 200（L3-L5、L41-L52、L64-L66） | — |
| 1 包体积说明 | 该 README 共 74 行，**全文无体积/字节数表述**（L1-L74 已读完） | 同上 200 | 体积原文**未取证**：`docs/execution-providers/Web-ExecutionProvider.md` → 404，无第二来源命中 |
| 2 RTMPose-Hand 21 点 | 「### Hand 2d (21 Keypoints)」；表行 RTMPose-m(alpha) 输入 `256x256`，PCK@0.2(COCO-Wholebody-Hand) `81.5`、PCK@0.2(Hand5) `96.4`、AUC(Hand5) `83.9`、FLOPS `2.581` G；下载列同时给 `pth` 与 `onnx_sdk/*.zip` | open-mmlab/mmpose `projects/rtmpose/README.md` 200（L377-L398） | 模型**文件体积**未取证：该表只有 FLOPS/PCK/AUC，无 Params(M)/MB；zip 未下载 |
| 2 训练数据集/遮挡 | Hand5 = `COCO-Wholebody-Hand`、`OneHand10K`、`FreiHand2d`、`RHD2d`、`Halpe`（L389-L394）；Cocktail14 14 数据集含 `COCO-Wholebody`(L307)、`Halpe`(L305)、`InterHand`(L314，链到 InterHand2.6M)；顶层「InterHand2.6M ... (ECCV'2020)」列为已支持数据集 | 同上 200 + `README.md` 200（L270） | InterHand2.6M 属 RTMW/wholebody 一路，**是否进 hand_2d 主干训练集未取证** |
| 2 ONNX 导出 | 「multiple inference backends such as ONNXRuntime, TensorRT, ncnn, etc.」；「ONNX」章节给 `pose-detection_simcc_onnxruntime_dynamic.py for RTMPose`；mmdeploy 转化产物默认 `{work-dir}/end2end.onnx` | 同上 200（L23、L806、L822、L876） | 导出后的输入/输出张量名与形状（21×2 或 21×3）未取证 |
| 2 许可证 | 「This project is released under the [Apache 2.0 license](LICENSE).」；中文「该项目采用 Apache 2.0 license 开源协议」 | open-mmlab/mmpose `README.md` 200（L326-L328）、`README_CN.md` 200（L321） | `LICENSE` 文件原文**取不到**：op=doc 扩展名白名单拒绝无扩展名文件，未旁路 |
| 3 YOLO 许可类型 | GitHub 元数据 `license: "AGPL-3.0"`（64,083 stars）；README「**AGPL-3.0 License**: This OSI-approved open-source license is ideal for students...」+「**Ultralytics Enterprise License**: ... bypassing the open-source requirements of AGPL-3.0」 | `gh_search op=repos query=ultralytics yolo` ok；ultralytics/ultralytics `README.md` 200（L276-L281、L33） | `LICENSE` 原文**首段取不到**（同上扩展名限制），故只有元数据+README 两类来源 |
| 3 YOLO hand keypoints | Hand Keypoints 数据集「26,768 images of hands annotated with 21 keypoints each」、`(x, y, visibility)`、「Download size: ~369 MB」、「compatible with Ultralytics YOLO26 formats for training pose estimation models」；训练 `model.train(data="hand-keypoints.yaml", epochs=100, imgsz=640)`；文档 front-matter `license: CC-BY-NC-SA-4.0`（数据集许可，非代码许可）；该数据集标注「generated using the Google MediaPipe library」 | ultralytics/ultralytics `docs/en/datasets/pose/hand-keypoints.md` 200（L2-L20、L44-L49、L74-L97）、`docs/en/tasks/pose.md` 200（L84） | 权重体积/参数量未取证；21 点模型的**预训练权重是否存在**未取证（文档给的是训练流程） |
| 4 Holistic 文档路径 | 指定路径 `mediapipe/tasks/web/vision/holistic_landmarker/README.md` → **HTTP 404**；同级 `.../gesture_recognizer/README.md` 也 404，说明 per-task 子目录不存在；实际任务清单在 `mediapipe/tasks/web/vision/README.md`（200）内，含「## Holistic Landmarker」：「The MediaPipe Holistic Landmarker task task lets you combine components of the...」（原文含重复 task）；示例模型 URL 为 `holistic_landmarker/holistic_landmarker/float16/1/hand_landmark.task`（原文如此，疑似笔误，照抄不改） | google-ai-edge/mediapipe `mediapipe/tasks/web/vision/README.md` 200（L81-L95）；两次 404 已记 | Holistic 的模型文件真实字节数与输出结构未取证 |
| 5 两阶段 ROI / palm | `mediapipe/modules/palm_detection/README.md`（200，391 B）：「[`PalmDetectionCpu`](.../palm_detection_cpu.pbtxt)| Detects palms/hands. (CPU input.)」「[`PalmDetectionGpu`](.../palm_detection_gpu.pbtxt)| Detects palms/hands. (GPU input.)」→ palm 检测是**可单独调用的 subgraph**，不绑定整帧 Holistic 管线 | google-ai-edge/mediapipe `mediapipe/modules/palm_detection/README.md` 200 | Web/JS tasks 层是否暴露 palm 检测 API **未取证**：`tasks/web/vision/README.md` 任务清单只有 Face Detector/Face Landmarker/Gesture Recognizer/Hand Landmarker/Holistic Landmarker/Image Classifier/Image Embedder/Image Segmenter/Interactive Segmenter/Object Detector/Pose Landmarker，无独立 palm detector 条目 |
| 5 palm 代码检索 | `gh_search op=code query="palm detection mediapipe"` → **HTTP 403**「API rate limit exceeded for 58.152.20.140... needs auth; not retried」 | 403 原样回报 | 代码级入口（pbtxt/tflite 直用路径）**未取证**，被限流阻断 |
| 6 npm 包体积/依赖 | `gh_search` 无 npm registry 能力（工具仅访问 api.github.com / raw.githubusercontent.com） | — | 包体积/解压体积/node_modules 实际版本：**无法取证**，不估算 |

## 2. 落盘取件清单（`.research/fetch/`，sha256 前 12 位便于复核）

| 文件 | bytes | sha256_hint |
|---|---|---|
| `microsoft__onnxruntime__package.json` | 4602 | `2031fcfc6509` |
| `microsoft__onnxruntime__README.md` | 5284 | `3089f92ffb02` |
| `open-mmlab__mmpose__README.md`（末次落盘=顶层 README） | 27213 | `a3c23bb64606` |
| `open-mmlab__mmpose__README_CN.md` | 27487 | `88506320adfe` |
| `ultralytics__ultralytics__pose.md` | 15557 | `c43dd8701aa8` |
| `ultralytics__ultralytics__hand-keypoints.md` | 7953 | `98a1b2bb3bf6` |
| `ultralytics__ultralytics__README.md` | 38323 | `f44c94df16c7` |
| `google-ai-edge__mediapipe__README.md`（末次落盘=tasks/web/vision/README.md） | 9259 | `8326ed0beb19` |

注：工具按 `owner__repo__<basename>` 命名，`projects/rtmpose/README.md`（96122 B，`21a455d285fb`）与 `modules/palm_detection/README.md`（391 B，`60c6bb64706e`）曾落盘后被同名覆盖，其引用行与原文片段已抄录在上表。

## 3. 仍然缺什么证据

- **npm 侧一切数值**：六个目标包的 tarball 体积、解压体积、真实安装版本——工具无 npm registry 访问能力，属能力缺口而非未查。
- **onnxruntime-web 官方体积说明原文**：`js/web/README.md` 无体积表述，`docs/execution-providers/Web-ExecutionProvider.md` 与 `holistic_landmarker/README.md` 均 404；需 docs 站点或 `docs/` 其它路径另找。
- **模型文件真实字节数**：RTMPose-hand onnx_sdk zip、YOLO pose 权重、holistic/hand_landmarker `.task`——本轮规定不抓二进制，仅取到文档级数值（FLOPS/PCK/AP/下载页文字）。
- **ONNX 张量契约**：RTMPose-hand 导出后输入尺寸/输出 name 与 21 点坐标布局（2D 还是 3D、是否含 score 通道）无文档级原文。
- **palm 检测的 Web 可用性**：只取到 `modules/palm_detection/*.pbtxt` 属 C++/MediaPipe graph 层；`@mediapipe/tasks-vision` 是否导出可用入口，`op=code` 被 403 限流挡住，未查。
- **InterHand2.6M 与 hand_2d 模型的训练关系**：只在 RTMW/cocktail14 与「已支持数据集」两处命中，未取到 hand_2d 配置文件的训练集清单。
- **ultralytics `LICENSE` 首段原文**：仅有 GitHub license 元数据（AGPL-3.0）与 README 双许可段落，文件正文因扩展名白名单取不到。
