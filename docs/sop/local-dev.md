# 本地开发与验收 SOP

适用：本仓库（纯静态 ESM + MediaPipe Tasks Vision，无构建步骤）。下文数值均为本仓库实测。

## 1. 起停静态服务

用项目库 `gesture-dev` 的 `serve({action})`，`action` 取 `start` | `status` | `health` | `log` | `probe_log` | `stop`。

- 固定地址：`http://127.0.0.1:8848/index.html`；服务根 = 项目根（`index.html` 与 `/src`、`/vendor`、`/assets` 同级）。
- 页面自证端点：`/__probe`（POST，服务端落盘到 `.dev/probe.log`，见 `.dev/serve-server.mjs`）。
- 进程号写在 `.dev/serve.pid`（文件内记录 `41844`）；收尾 `serve({action:"stop"})` 后必须核对该 pid 已退出。
- 运行时与模型全部本地，不走 CDN：

| 路径 | 实测字节数 | 说明 |
|---|---|---|
| `/assets/gesture_recognizer.task` | 8373440 B | 应用唯一引用的模型，`sha256` 前缀 `97952348` |
| `/assets/hand_landmarker.task` | 7819105 B | 旧追踪层模型，`src/` 已不引用，保留勿删 |
| `/vendor/vision_bundle.mjs` | 155808 B | Tasks Vision 打包产物，`GestureRecognizer` 由它导出 |
| `/vendor/wasm/`（`vision_wasm_internal.{js,wasm}`、`vision_wasm_module_internal.{js,wasm}`） | 目录内 4 个文件 | `FilesetResolver.forVisionTasks('/vendor/wasm')` 的根目录 |

- 依赖：`@mediapipe/tasks-vision` 1.3.0（见 `package.json`）；实测初始化 `delegate=GPU`，创建失败自动回退 `CPU`。
- 追踪层用同一个 `gesture_recognizer.task` 开两个 `GestureRecognizer` 实例：VIDEO 模式持续跟踪、IMAGE 模式单帧全图重捕获，两者 `numHands:2`、三条置信度阈值都是 0.3（`src/app/tracking.mjs`）。
- 重捕获策略（`src/app/main.mjs`）：VIDEO 连续 800ms 无手才走 IMAGE；IMAGE 间隔 6 次/秒，最近 5 次耗时中位数 >120ms 时降到 2 次/秒，被跳过的空档仍走 VIDEO。

## 2. 跑测

- `run_checks({suite:"unit"})`：`node:test`，**61 例**（`tests/unit/landmarks.test.mjs` / `fingers.test.mjs` / `gesture_fold.test.mjs` / `motion.test.mjs` / `matcher.test.mjs`，由 `tests/unit/index.js` 聚合）。其中 `gesture_fold.test.mjs` 的 7 类断言由表驱动 `CASES` 逐条生成。
- `run_checks({suite:"smoke"})`：`tests/smoke.mjs` 纯逻辑端到端（合成手 → 手指状态 → 帧特征 → 录制 → 加噪变速匹配）。实测 `sameScore` = 0.9272、异动作 `otherScore` = 0、`MATCH_THRESHOLD` = 0.72。

## 3. 类别编码约定（折叠判定来源）

- 折叠判定的唯一入口是 `src/core/gesture_fold.mjs`；`src/app/main.mjs` 每只手先算几何状态，再调 `foldFromGesture(hand.gesture.name, hand.gesture.score, 几何状态)`。
- `GESTURE_EXT`：五位字符串，顺序 thumb→index→middle→ring→pinky，**`1` = 伸直、`0` = 折叠**，与 `fingers.mjs` 的 `fingerSignature` 同口径。

| 类别 | 编码 | 中文名（`GESTURE_ZH`） |
|---|---|---|
| `Closed_Fist` | `00000` | 握拳 |
| `Open_Palm` | `11111` | 张掌 |
| `Pointing_Up` | `01000` | 比 1 |
| `Victory` | `01100` | 比 V |
| `Thumb_Up` | `10000` | 拇指竖 |
| `Thumb_Down` | `10000` | 拇指下 |
| `ILoveYou` | `11001` | 我爱你 |

- `foldFromGesture(name, score, landmarkStates, {minScore})` 返回 `{ states, source:'gesture'|'landmarks', gestureName, gestureScore, certain }`：
  类别命中且 `score ≥ DEFAULT_MIN_SCORE`（0.5）→ 用类别状态、`certain:true`；类别为 `None` / 未收录 / score 不够 → 原样沿用几何状态、`certain:false`，卡片标签显示「追踪中 · 折叠不确定」。
- 类别状态里的 `curl` 只取 0 或 1，不臆造中间态；几何兜底路径的 `curl` 仍是 `computeFingerStates` 的连续弯曲度。

## 4. 无头验收的两个实测坑

1. **摄像头授予与合成画面必须同时给。** Chrome headless 需同时传 `--use-fake-ui-for-media-stream`（自动授权）与 `--use-fake-device-for-media-stream`（合成画面）。只给后者会永久卡在 `getUserMedia`：状态栏停在「正在请求摄像头…」，且 `/assets/*` 从不被请求。
2. **不要用虚拟时钟等首帧。** `--virtual-time-budget` 的虚拟时钟不驱动媒体管线的真实时间，表现是「永远等不到首帧」。改用 CDP 真实时间轮询 `#app.dataset.ready`，取到 `1` 即首帧推理完成（`src/app/main.mjs` 写入该属性）。

截图输出到 `_shots/`（例如 `_shots/webcheck.png`）。

## 5. `/__probe` state 行字段

`reportHandState` 每秒（或状态变化时）上报一行 `{"event":"state","t":…,"hands":[…]}`，每只手含：

| 字段 | 含义 |
|---|---|
| `side` | `left` / `right`（已过 `resolveHandedness` 换算） |
| `curls` / `sig` | 五指弯曲度与折叠签名（`1` = 折叠，注意与 `GESTURE_EXT` 的 `1` = 伸直相反） |
| `gesture` | 模型类别名，缺失为 `None` |
| `src` | 折叠状态来源，`gesture`（类别优先）或 `landmarks`（几何兜底） |
| `match` / `score` | 最佳匹配模板名与分数 |

单行硬上限 400 字节：超限先降 `curls` 精度到 1 位，再丢 `match`。

## 6. 伪视频注入不可信（结论 + 替代验证）

实测结论：把真实画面做成 Y4M 经 `--use-file-for-fake-video-capture` 伪摄像头注入后，页面与模型对**任何**画面恒 0 检出——无头与有头、VIDEO 与 IMAGE 两条支路、提亮/对比拉伸/裁剪放大、GPU 与 CPU delegate 均已排除；阳性对照（真机上检出过的画面，含 2× 放大版与近似去骨架版）同样 0 检出。

- 伪摄像头链路只能证明「取流 → 推理 → 匹配 → `#app.dataset.ready=1`」管线跑通，**不能**作为检出或类别能力的验收依据；图像级自动化验收在该环境下不可用。
- 识别能力真值只能来自真机浏览器；写结项结论时必须标明真值源是「真机浏览器 + 人工判读」。

替代验证方法（真机浏览器，逐条记录）：

1. 打开 `http://127.0.0.1:8848/index.html`，允许摄像头，确认 `#app.dataset.ready` 为 `1`、`#fps` 稳定。
2. 依次做 7 类手势，对照卡片标签 `追踪中 · <中文类别>` 与五指胶囊的「折叠/伸直」，记录类别判对与否。
3. 手部侧向或类别模糊时，确认标签落到「追踪中 · 折叠不确定」，且此时五指状态等于几何兜底结果。
4. 读 `serve({action:"probe_log"})` 里的 `{"event":"state","hands":[…]}` 行，核对每只手的 `gesture` 与 `src` 是否与屏幕一致（无手时为 `hands:[]`）。
5. 取证截图归档到 `_shots/`，并在结论里写明真值源与判定方法。

伪视频夹具仅作取证、不入验收：生成器 `tests/fixtures/png_to_y4m.mjs`、`tests/fixtures/make_controls.mjs`，素材 `tests/fixtures/hand.png`；
历史结论见 `tests/fixtures/ctrl-report.md`、`_shots/detect-instrument-report.md`、`_shots/exposure-ab-report.md`、`_shots/image-reacquire-report.md`、`_shots/gesture-class-evidence.md`。

## 7. 排障判别（`serve({action:"probe_log"})`）

| 观测 | 结论 |
|---|---|
| 有 `{"event":"ready","delegate":...}` | 首帧推理完成，链路通 |
| 0 条事件，且 `.dev/serve.log` 无 `/vendor/wasm/*` 请求 | 卡在摄像头阶段（授权/合成设备参数缺失） |
| 有 `/vendor/wasm/*` 请求，但无 `/assets/gesture_recognizer.task` 请求 | 卡在 tracker 创建（模型路径或 FilesetResolver 初始化） |
| 有 `{"event":"error","message":...}` | 直接看 message；脚本错误与未处理 rejection 都会经 `src/app/probe.mjs` 上报 |
| `{"event":"state","hands":[]}` 持续 | 模型 0 检出（伪摄像头下属正常）；真机上才代表画面里没有可信手 |

## 8. 手性语义（易错点）

- MediaPipe 的 `Left` / `Right` 标签假设输入帧已镜像；本 demo 把**未镜像**的原始帧喂给模型。
- 因此必须用 `resolveHandedness(label, { inputMirrored: false })` 做翻转，卡片标题与模板手性归属都以它的结果为准。
- 画面镜像只允许 CSS `transform: scaleX(-1)`（`styles.css`），**不得翻转送给模型的像素**。
- 匹配只在同手性模板之间进行（`bestMatch(sequence, templates, { handedness })`），左右手不会互撞。

## 9. 已知限制

- 最多同时识别 2 只手。
- 类别集合固定为模型内置 7 类加 `None`；表外手势走几何兜底并显示「折叠不确定」。
- 模板存在浏览器 `localStorage`，键 `gesture-demo.templates.v1`（`src/app/store.mjs`），换浏览器或清缓存即丢失。
- 逆光、手部出画、手过近会降低精度；GPU 委托初始化失败会自动回退 CPU。
- 伪摄像头注入路径恒 0 检出（见第 6 节），无头验收只覆盖管线，识别效果须真机人工判读。
