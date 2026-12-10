# AGENTS.md

本文件只做路由索引：仓库边界 / 分流 / 长期红线 / 文档索引。实现细节与踩坑一律在 `docs/sop/local-dev.md`。

## 1. 仓库拓扑

- 纯静态 ESM Demo：无构建、无打包器、无测试框架依赖（`package.json` 只有 `@mediapipe/tasks-vision` 一条依赖），静态服务根 = 项目根。
- `index.html`：唯一页面，只加载 `src/app/main.mjs`；`styles.css`：全部样式，画面镜像只在这里用 `scaleX(-1)`。
- 核心纯逻辑（零 DOM 依赖，Node 可直接导入）：`src/core/landmarks.mjs`（手性/局部坐标/尺度）、`src/core/fingers.mjs`（逐指几何折叠判定）、`src/core/gesture_fold.mjs`（类别→五指编码 `GESTURE_EXT`、中文名 `GESTURE_ZH`、`foldFromGesture` 类别优先 + 几何兜底 + `certain` 标记）、`src/core/motion.mjs`（帧特征/重采样/DTW/评分/模板）。
- 浏览器接线与 UI：`src/app/main.mjs`、`src/app/tracking.mjs`（取流 + GestureRecognizer，VIDEO 跟踪 + IMAGE 重捕获）、`src/app/fingers_view.mjs`、`src/app/overlay.mjs`、`src/app/recorder.mjs`、`src/app/matcher.mjs`、`src/app/cards.mjs`、`src/app/store.mjs`（localStorage）、`src/app/probe.mjs`（`/__probe` 自证）。
- 测试：`tests/unit/` 下 `landmarks` / `fingers` / `gesture_fold` / `motion` / `matcher` 五个 `*.test.mjs`（node:test，`tests/unit/index.js` 聚合），`tests/smoke.mjs` 为纯逻辑端到端冒烟。
- 推理运行时 `vendor/vision_bundle.mjs` + `vendor/wasm/`；应用模型只有 `assets/gesture_recognizer.task`，`assets/hand_landmarker.task` 是旧追踪层模型、`src/` 已不引用：一律**勿改勿删**。
- 本地服务态：`.dev/serve-server.mjs`、`.dev/serve.log`、`.dev/serve.pid`、`.dev/probe.log`；验收截图输出到 `_shots/`。
- 桌面栈（当前交付主体）：`py/app.py`（主循环 + 标定状态机 + 按键）、`py/track.py`（RTMPose-Hand 会话与 ROI）、`py/fold.py`（三 cue 折叠 + `calibrate`）、`py/match.py`（63 维帧特征 / DTW / 滚动匹配）、`py/templates.py`（模板存取）、`py/handedness.py`（叉积手性）、`py/detect_image.py`（letterbox / SimCC 解码）。
- 运行环境与数据：`.venv/`（python 3.13.13 + onnxruntime，勿手改内部文件）、`py/models/`（`end2end.onnx` 等模型，勿改勿删）、`py/config.json`（唯一行为开关，含 `mode`）、`py/templates.json`（录制模板落盘）。
- 双环境与 TRT 产物：`.venv`（3.13，CPU/onnxruntime）为交付默认；`.venv-trt`（3.11 + TensorRT 11.5.0.63）为 TRT 实验环境，SDK 解压在 `third_party/TensorRT`（`bin/` 的 `nvinfer*.dll`，wheel 在其 `python/`），engine 落 `py/engines/`；后端开关是 `py/config.json` 的 `backend`（`cpu|trt-fp32|trt-fp16`，可 `py/app.py --backend` 覆盖）。红线不变：不改 `.venv`、不改 `py/models/*`。

## 2. 业务分流与状态机

- 改识别算法 → `src/core/landmarks.mjs`、`src/core/fingers.mjs`、`src/core/gesture_fold.mjs`、`src/core/motion.mjs` + `tests/unit/`；改交互/UI → `src/app/` + `index.html` + `styles.css`。
- 两侧只能经已定接口互通：`computeFingerStates`、`foldFromGesture`、`frameFeature`、`bestMatch`、`createTemplate`、`resolveHandedness`；`src/app/` 不得复制 core 算法。
- 新算法先进 `src/core/` 并在 `tests/` 覆盖，再由 `src/app/` 接线；`src/core/` 不得 import 任何 `src/app/` 模块。
- 识别状态机：未检出 → 追踪（类别优先 + 几何兜底的五指折叠度）→ 采样窗不足显示「采集中」→ 同手性模板 DTW 打分，达 `MATCH_THRESHOLD` 卡片转绿。
- 手卡标签三态：`追踪中 · <中文类别>`、`追踪中 · 折叠不确定`（类别未命中或 `score < 0.5`）、`未检测到`。
- 启动状态机：`#app.dataset.ready` 取 `0` / `1` / `error`，无头验收只认 `1`（首帧推理完成）。

## 3. 长期授权与红线

- 长期授权：用项目库 `gesture-dev` 的 `serve({action})` 起停 8848 静态服务、`run_checks` 跑单测与冒烟、`web_check` 做无头截图。
- 红线：不引入 CDN 或任何联网运行时资源；推理运行时与模型只从 `vendor/`、`assets/` 本地路径读。
- 红线：不动 `vendor/vision_bundle.mjs`、`vendor/wasm/` 与 `assets/*.task`；不改 `@mediapipe/tasks-vision` 版本。
- 红线：折叠判据只准走「类别优先 + 几何兜底」（`foldFromGesture`）——类别未命中或 `score < 0.5` 必须回退几何并在卡片显示「折叠不确定」，不得只留几何判定、不得补造类别或放宽阈值。
- 红线：不加技能层、音效、特效、图标、冷却——本 demo 只做识别与匹配内核。
- 红线：不改测试迁就实现；无头验收只证明管线跑通，不得表述为真实摄像头验证。
- 红线：检测与折叠以桌面栈（`py/`）为准，浏览器版 `src/` 仅作遗留对照，不要在其上继续加功能。
- 红线：不改 `.venv` 内容与模型文件（`py/models/*`）；行为差异只靠 `py/config.json` 调。

## 4. 知识路由索引

| 文档 | 何时读 |
|---|---|
| `docs/sop/local-dev.md` | 浏览器版遗留栈：起停服务、跑单测/冒烟、类别编码约定（`1` = 伸直）、伪视频注入不可信的结论与替代验证方法、`probe_log` 排障 |
| `docs/sop/desktop-stack.md` | 桌面栈：`.venv` 重建与 pip 镜像、依赖版本、模型来源与字节数、bench 方法与稳态耗时、GPU provider 缺 DLL 的结论与回滚、`py_run` 无参数边界、离线模式逐帧 JSON 字段 |
| `README.md` | 面向使用者的说明：录制动作、匹配用法、折叠判定来源与「不确定」的含义、镜像与手性、已知限制 |
