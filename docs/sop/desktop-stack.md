# 双手检测栈 SOP（`py/` + `.venv-trt` + TensorRT）

适用：RTMDet-Hand 检测手框 → 逐手 RTMPose-Hand 21 关键点 → 闸门 + 几何手性的双手链路。
单手栈（`app.py`/`track.py`/`match.py`/`templates`/`flip_tta`/`roi_bench`/`speed_bench`）已删除，不要按旧文档操作。

## 1 环境
- 运行环境 `.venv-trt`：Python 3.11 + TensorRT 11.5.0.63（wheel 装在该环境）；`.venv`（3.13 + onnxruntime CPU）只作 ORT 基线对照。
- TensorRT SDK 解压在 `third_party/TensorRT`（不入库）：`bin/` 提供 `nvinfer*.dll` + `trtexec.exe`（`lib/` 只有 `.lib`）；
  python wheel 在 SDK 自带 `python/` 目录（含 cp311 的 `tensorrt`/`tensorrt_lean`/`tensorrt_dispatch`），
  装法 `py_install target=.venv-trt local_wheels=[...]`，只认该目录树内的 `.whl`。
- `py/trt_backend.py` 的 `trt_register_dll()` 必须在 `import tensorrt` 之前把 SDK `bin/` 与 CUDA 12.6 `cudart64_12.dll`
  目录前置进 DLL 搜索路径；报 `Could not find: nvinfer_11.dll` 先查这两条路径。
- 依赖装法走 `py_install`（`mirror:tuna`）；`py_run` 只能跑 `py/*.py` 且**不能传命令行参数**，改行为只能改脚本常量或 `py/config.json`。

## 2 模型获取（不入库，可重建）
```
.venv-trt\Scripts\python.exe py\hand_det_fetch.py     :: py/models/rtmdet_hand.onnx（检测）
.venv-trt\Scripts\python.exe py\fetch_model.py        :: py/models/end2end.onnx（21 点）
```
- 源为 OpenMMLab `download.openmmlab.com` 的 onnx_sdk 目录；该目录条目列举不可用，脚本按固定文件名直取。
- 下载件字节数与哈希写在各脚本输出的 JSON 里；两个 onnx 均被 `.gitignore` 排除，外部 clone 后必须重跑上面两条命令。

## 3 引擎构建（不入库，可重建）
```
.venv-trt\Scripts\python.exe py\rtmdet_trt_build.py   :: py/engines/rtmdet_hand_fp16.engine + rtmdet_hand_pre_nms.onnx
.venv-trt\Scripts\python.exe py\trt_build.py          :: py/engines/end2end_fp16.engine
```
- 检测图截在 NMS 之前，NMS 用 numpy 复刻（score 0.05 / IoU 0.6 / max 200 → top-100）。
- fp16 走**全图 fp16 ONNX + `create_network(STRONGLY_TYPED)`**：TRT 11.5 的 python 绑定已无精度 flag（无 `BuilderFlag.FP16`）。
- 引擎绑定具体 GPU 与 TRT 版本，换机必须重建；`py/trt_probe.py` 是只读自检（版本 / SDK 路径 / builder 能力）。

## 4 运行与离线自检
```
.venv-trt\Scripts\python.exe py\camera_two_hand_check.py   :: 真机摄像头，唯一带窗口的脚本
.venv-trt\Scripts\python.exe py\smoke_two_hand.py          :: 离线自检，无摄像头无窗口
```
- 真机：index 0 → 3 秒倒计时 → 采 ~5 秒（≤60 帧）→ 标注预览窗，`Q` 提前结束；逐帧证据写 `.dev/two_hand_camera_report.json`。
- `GESTURE_TWO_HAND_MODE=detect` 切回旧窗口方案对照，缺省 `track` 走 Track-by-Pose + Detect-on-Demand。
- 离线自检用仓库内夹具 `py/fixtures/hand_two_edges_1280x720.png`（3 帧须 ≥2 帧凑齐 2 只手、每只 21 点全强点）与
  `py/fixtures/hand.png`（3 帧各恰好 1 只手）；**夹具缺失即 `ok:false` 并报缺图错误**，不跳过。
- 引擎缺失时检测器回落 `onnxruntime` CPU（`py/models/rtmdet_hand.onnx`），此时不再是 fp16 时延。

## 5 已测性能（AC 供电；纯前向 RUNS=20 / WARMUP=2，含 H2D/D2H 同步后停表）
- 纯前向：ORT-CPU **11.06 ms** / TRT-fp32 **3.49 ms** / TRT-fp16 **1.39 ms**（首轮有冷启离群值，取稳态）。
- 双手慢速真机（`py/camera_two_hand_check.py`）：51 帧里 **46 帧检出两只手**，末行 `total_ms` **8.7 ms**，每帧 pose **2 次**。

## 6 两个开放问题
1. **双手快速移动跟丢**：失败帧 `bboxScore 0.07~0.10 < 0.48`、`kpsScoreMin 0.0`——pose 是对着已失效的裁剪框在推理，
   低分不是 pose 弱而是检测框先错位；需在 track 生命周期里加位移预测或按位移提前重检测。
2. **同手去重误抑制 72 次**：IoU ≥ 0.30 或小框被大框包含 ≥ 0.80 只留面积大的那只，快速靠近时两只手被合并成一只；
   去重判据要加尺度比 / 中心距维度，不能只看 IoU。

## 7 闸门口径（唯一一份：`py/detect_image.py` + `py/handedness.py`）
- 硬条件：`kpsScoreMean ≥ 0.30`、21 点不越出画面 5% 容差、`areaOverFrame ∈ [min_area_ratio, max_area_ratio]`。
- 软条件：`bboxScore < detect_min_score` 或 `kpsScoreMin < kps_min_score`，但框级分数 ≥ `weak_min_score` 时降级保留为弱手。
- 几何比值（`chainOverPalm` / `tipSpreadOverPalm`）**已降为弱证据**：仅当 `kpsScoreMean < 0.45` 时才参与否决。
- 手性只走 `handedness.hn_compute_handedness` 叉积约定（前提手掌朝相机）；别处不许复制阈值另立标准。
- `py/config.json` 只保留被代码读取的键（`gate_thresholds` / `gate_config`）；改键前先 `grep` 确认引用点。
