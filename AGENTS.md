# AGENTS.md

本文件只做路由索引：仓库拓扑 / 分流 / 长期红线 / 文档索引。实现细节在 `docs/sop/desktop-stack.md`。
**仓库只剩双手检测栈**（RTMDet-Hand 检测 + RTMPose-Hand 21 点 + TensorRT fp16）；浏览器 MediaPipe 版
（`src/`、`vendor/`、`assets/`、`index.html`、`styles.css`、`package*`）、单手折叠/匹配链
（`app.py`、`track.py`、`match.py`、`fold.py`、`templates.*`）与一次性探针/诊断/基准脚本均已删除。

## 1. 仓库拓扑

- 检测栈入口：`py/camera_two_hand_check.py`（真机摄像头验证，唯一带窗口的脚本）。
- 跟踪主路径：`py/hand_track_two.py`（`HttTracker`，Track-by-Pose + Detect-on-Demand）；旧整帧/半幅窗口方案
  留在 `py/hand_detect_two.py`（`Detector` / `Pose` / `run`），两个模块共用同一套闸门与手性。
- 纯逻辑：`py/detect_image.py`（letterbox / SimCC 解码 / `gate_metrics` / `gate_verdict` / `gate_config`）、
  `py/handedness.py`（叉积手性）、`py/trt_backend.py`（DLL 注册 + `TRTSession`）、`py/cams.py`（分辨率协商）。
- 构建与抓取：`py/hand_det_fetch.py`、`py/fetch_model.py`（模型）、`py/rtmdet_trt_build.py`、`py/trt_build.py`
  （引擎，依赖 `py/trt_fp16_onnx.py`）、`py/trt_probe.py`（只读自检）。
- 自检：`py/smoke_two_hand.py`（3 帧双手合成图 + 3 帧单手图，末行单行 JSON）。
- 行为开关只有 `py/config.json`（闸门阈值、`max_area_ratio` 等，`detect_image.gate_config` 读取）。
- 不入库、可重建：`py/models/*`（两个 onnx）、`py/engines/*`（fp16 引擎与中间 onnx）、`third_party/TensorRT/`
  （SDK 解压）、`.venv/`、`.venv-trt/`；`.dev/`、`_shots/`、`.research/`、`.dsh/` 是本机运行态与证据。

## 2. 业务分流与状态机

- 改跟踪策略（何时跑检测、track 生命周期、去重）→ `py/hand_track_two.py`；改检测窗口/候选验证 →
  `py/hand_detect_two.py`；改闸门或解码 → `py/detect_image.py`；改手性 → `py/handedness.py`。
- 一键对照：`GESTURE_TWO_HAND_MODE=detect` 走 `hand_detect_two.run`，缺省 `track` 走 `HttTracker.frame`。
- 每帧状态机：track 逐个 pose → 过闸门即更新（`misses` 清零）→ 按需触发检测补手 → 同手去重 → 连续丢
  `MISS_KILL(6)` 帧才摘除；末行 JSON 带 `frames_track_count` 与 `second_track_miss_reasons`。
- 会话/窗口/摄像头只允许出现在 `cthc_run()` / `__main__`：`import camera_two_hand_check` 不得开摄像头。

## 3. 长期授权与红线

- 红线：不改 `.venv` 内容，不改 `py/models/*` 与 `py/engines/*`（要换就重跑构建脚本重新生成）。
- 红线：不用无头验收替代真机验证——离线合成图与 `py/smoke_two_hand.py` 只证明管线跑通，摄像头链路的
  双手效果必须真机跑 `py/camera_two_hand_check.py` 并看标注图。
- 红线：闸门与手性口径只有一份（`detect_image.gate_verdict` + `kpsScoreMean ≥ 0.30`、
  `handedness.hn_compute_handedness`）；不许在别处复制一份阈值另立标准。
- 红线：不加技能层、音效、特效、图标、冷却——本仓库只做检测/关键点/手性内核。
- 红线：不改测试迁就实现；新一次性脚本不得进仓（放 `.dev/`）。

## 4. 文档索引

| 文档 | 何时读 |
|---|---|
| `README.md` | 面向使用者：环境与 SDK 路径、模型获取与引擎构建、运行与离线自检命令、能力与已知限制 |
| `docs/sop/desktop-stack.md` | 环境重建与 pip 镜像、依赖版本、模型来源与字节数、TRT 构建参数、`py_run` 边界与逐帧 JSON 字段 |
| `docs/sop/local-dev.md` | 历史遗留：已删除的浏览器版栈记录，仅供追溯，不要据此加功能 |
| `docs/adr/` | 技术选型与候选方案证据（MediaPipe 与桌面栈对比、替代栈评估） |
