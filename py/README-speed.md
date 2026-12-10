# CPU 实时性与手性实测（RTMPose-Hand）

环境：python 3.13.13 / onnxruntime 1.32.0（另装 onnxruntime-gpu 1.32.0，实际仍走 CPU）/ numpy 2.5.5 / pillow 13.0.0 / 无 cv2；输入 `tests/fixtures/hand.png` 584x727；模型 `py/models/end2end.onnx`（55,080,248 B，float32 NCHW 256x256）。

## 1 稳态耗时（20 次计时，跳前 2 次暖机）
| 模型 | 输入 | session 创建 | 首次 | 中位数 | P90 | min/max | 生效 EP |
|---|---|---|---|---|---|---|---|
| end2end.onnx | 256x256 | 174.82 ms | 13.48 ms | 12.76 ms | 13.18 ms | 11.67/13.56 | CPU |

- 30fps 预算 33.33 ms → **够**：中位 12.76 ms（余量 20.57 ms）、P90 13.18 ms。
- 复跑波动：另一次同条件为 15.10 / P90 29.63 ms（宿主后台噪声）；中位数稳定在预算内，但 P90 曾逼近 33 ms，实时性由中位数支撑、P90 无硬保证。
- session 创建 175~197 ms 属一次性开销，与稳态耗时无关。

## 2 更小手部模型候选
| 候选 zip（同一 onnx_sdk 目录） | HTTP | 结论 |
|---|---|---|
| rtmpose-s_simcc-hand5_pt-aic-coco_210e-256x256.zip | 404 | 不存在 |
| rtmpose-t_simcc-hand5_pt-aic-coco_210e-256x256.zip | 404 | 不存在 |
| rtmpose-s_simcc-hand5_pt-aic-coco_210e-256x192.zip | 404 | 不存在 |

- 目录列举不可用（`onnx_sdk/?list-type=2` → 200/0 字节）；mmpose 官方 README（raw 200，95908 字符）的 Hand5 表只有 RTMPose-m 256x256 一行。
- 结论：**无可用的更小手部模型**，该目录只发布 hand5 的 RTMPose-M；分辨率对比只有 256x256 一档。

## 3 GPU 通道
- `onnxruntime-gpu` 1.32.0 装成（tuna，157.8 MB）；`get_available_providers()` 列出 TensorRT/CUDA/CPU，但**只请求 CUDA 建 session 仍返回 `["CPUExecutionProvider"]`**。
- stderr 原文（20 行摘录见 `py/gpu-provider-error.txt`）：`Error loading "...\onnxruntime_providers_cuda.dll" which depends on "cublasLt64_13.dll" which is missing. (Error 126)` / `Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 13.*`。
- **CUDA provider 不可用，走 CPU**；未装 CUDA/cuDNN（超范围）。CPU 未破坏：`py/detect_image.py` 仍 hands=1、providers=`["CPUExecutionProvider"]`。
- 回滚：`.venv\Scripts\python.exe -m pip install --force-reinstall --no-cache-dir onnxruntime==1.32.0`（`py_install` 不传 `--force-reinstall`，需手工执行）。

## 4 手性规则与自测
- v1 = 腕(0)→中指MCP(9)，v2 = 腕→拇指CMC(1)；二维叉积 z = v1×v2：`z>0 → right`、`z<0 → left`、`|sinθ|<0.15 → unknown`。
- 二次确认：横向差 index(5)−pinky(17) 与拇指同侧才加分；`|v2|/|v1|` 越界（0.25~1.30）降权；conf = 0.6·min(1,|sinθ|/0.6) + 0.4·一致（冲突×0.7）。
- 实测：叉积 −11484.9、sinθ −0.7409、横向 thumb −57.4 / index −30.43 / pinky +53.96、index−pinky −84.4、|v2|/|v1| 0.3872 → **left**（conf 1.0，两判据一致）。
- 镜像（x' = (w−1)−x）后：叉积 +11484.9、sinθ +0.7409、横向 +57.4 / +30.43 / −53.96、index−pinky +84.4 → **right**（conf 1.0）。
- 镜像前后相反 ✅（crossSignFlip=true），说明规则对手性敏感而非恒返回同值；**不等于已确认真实左右手**——约定（手掌朝相机、手指朝上时叉积>0 记 right）来自几何推导，真值须真机确认，手背朝相机时该约定反号。

## 5 脚本
`py/speed_bench.py`（1）、`py/hand_model_probe.py` + `py/hand_model_fetch.py`（2）、`py/gpu_probe.py` + `py/gpu-provider-error.txt`（3）、`py/handedness.py`（4）。
