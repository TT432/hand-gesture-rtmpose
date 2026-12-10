# 双手检测栈（RTMDet-Hand + RTMPose-Hand + TensorRT）

单目摄像头取流 → RTMDet-nano-hand 检测手框（TensorRT fp16）→ 逐手 RTMPose-Hand 21 关键点（TensorRT fp16）
→ 21 点闸门 + 几何手性。仓库**只保留这一条双手链路**：浏览器 MediaPipe 版、单手交付链（折叠 + 模板 DTW
匹配）、一次性探针/诊断/基准脚本已全部删除。

## 环境

- 运行环境 `.venv-trt`（Python 3.11），TensorRT 11.5.0.63（wheel 装在环境里）。
- TensorRT SDK 解压在 `third_party/TensorRT/`：`bin/` 提供 `nvinfer*.dll`，`python/` 里是 wheel。
  `py/trt_backend.py` 的 `trt_register_dll()` 在 `import tensorrt` 之前把 SDK `bin/` 与 CUDA 12.x `cudart64_12.dll`
  目录前置进 DLL 搜索路径——引擎初始化失败先怀疑这两条路径。
- 引擎缺失时检测器回落 `onnxruntime` CPU（`py/models/rtmdet_hand.onnx`），此时不再是 fp16 时延。

## 模型与引擎（不入库，可重建）

```
.venv-trt\Scripts\python.exe py\hand_det_fetch.py     :: py/models/rtmdet_hand.onnx
.venv-trt\Scripts\python.exe py\fetch_model.py        :: py/models/end2end.onnx
.venv-trt\Scripts\python.exe py\rtmdet_trt_build.py   :: py/engines/rtmdet_hand_fp16.engine + rtmdet_hand_pre_nms.onnx
.venv-trt\Scripts\python.exe py\trt_build.py          :: py/engines/end2end_fp16.engine
```

- 检测引擎图截在 NMS 之前，NMS 用 numpy 复刻（score 0.05 / IoU 0.6 / max 200 → top-100）。
- `py/trt_probe.py` 是只读自检：打印 TensorRT 版本、SDK 路径与可用 builder 能力，不写任何文件。

## 运行

```
.venv-trt\Scripts\python.exe py\camera_two_hand_check.py
```

- 流程：开 index 0 摄像头 → 3 秒倒计时 → 采 ~5 秒（≤60 帧）→ 带标注预览窗，按 `Q` 提前结束。
- 逐帧窗口/候选/track 丢弃原因写 `.dev/two_hand_camera_report.json`，最佳帧标注图落
  `_shots/two_hand_camera.png`，末行打印单行 JSON 汇总。
- `GESTURE_TWO_HAND_MODE=detect` 可切回旧窗口方案（整帧 + 左右半幅兜底）做对照；缺省 `track` 走
  Track-by-Pose 主路径（每 track 逐帧 pose，检测器四档触发）。

## 离线自检（不需要摄像头）

```
.venv-trt\Scripts\python.exe py\smoke_two_hand.py
```

双手合成图 `py/fixtures/hand_two_edges_1280x720.png` 跑 3 帧须至少 2 帧凑齐 2 只手且每只 21 点全强点；
单手图 `py/fixtures/hand.png` 跑 3 帧须恰好 1 只手（两张夹具都在仓库内，任一缺失即失败、退出码 1）。

## 当前能力

- 双手同时：检测器只在「无 track / 有效 track<2 且冷却到 / 定期 15 帧 / 某 track 刚连续丢 3 帧」时触发，其余帧只对 track 做 pose；prune 阈值 6 帧。
- 同手重复框抑制：IoU ≥ 0.30 或小框被大框包含 ≥ 0.80 只留面积大的；21 点闸门与手性口径统一在 `py/detect_image.py`（闸门 fail-closed）与 `py/handedness.py`（叉积手性）。

## 已知限制

- **快速移动跟丢**：单帧位移大到 track bbox 与手错位时，本帧 pose 过不了闸门即记 miss，连续 6 帧才摘除，
  期间只能等下一次检测触发重新锚定。
- **无运动模糊鲁棒性**：检测器与 pose 都没做模糊/低照度增广，手在快门下拖影时分数会整体下移。
- **手性前提是手掌朝相机**：几何叉积约定按手掌朝相机推导，手背朝相机时左右标签会反。
- 单目 RGB 固有限制：严重遮挡、手出画、极端透视时关键点漂移会同时带错手性与手框。
- 只验证了离线合成图与真机人工目检，**没有**运动模糊/快速移动的量化验收。
