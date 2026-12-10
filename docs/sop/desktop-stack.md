# 桌面栈 SOP（`py/` + `.venv` + 本地 ONNX）

适用：`py/app.py` 桌面 Python 栈。数值取自本机实测或仓库内已有记录，来源见每节引用的文件。

## 1 venv 重建与 pip 镜像

- 重建（`pyvenv.cfg` 记录的原始命令；Python 在 `C:\Users\q2437\AppData\Local\Programs\Python\Python313`）：
  `C:\Users\q2437\AppData\Local\Programs\Python\Python313\python.exe -m venv E:\____手势识别\.venv`
- 装依赖走 `py_install` 的 `mirror:tuna`（清华 PyPI 镜像）：本机直连 PyPI 实测只有 35–58 kB/s，不挂镜像基本装不动（`onnxruntime-gpu` 单包 157.8 MB）。
- `py_install` 不接 `--force-reinstall` 这类组合，需要重装/回滚时手工跑 `.venv\Scripts\python.exe -m pip install ...`。
- 不要走 `py_env({"action":"create"})`：本机 conda repodata 抓取单步超过宿主 120s 兜底，环境建不出来（取证 `py/BLOCKED-report.md`）。

## 2 依赖清单与版本（取 `.venv\Lib\site-packages` 的 dist-info）

| 包 | 版本 | 备注 |
|---|---|---|
| python | 3.13.13 | `pyvenv.cfg` |
| numpy | 2.5.5 | 主体计算 |
| onnxruntime | 1.32.0 | 实际生效 EP = CPU |
| onnxruntime-gpu | 1.32.0 | 已装但未生效，见 §5 |
| pillow | 13.0.0 | 图片读取 / 中文叠字 |
| opencv-python | 5.1.0.95 | `camera` 模式的 `VideoCapture` / `imshow` 依赖它 |
| protobuf / flatbuffers / packaging | 7.36.2 / 25.12.19 / 26.4 | onnxruntime 传递依赖 |

## 3 模型来源

- 源目录：OpenMMLab `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/`；该目录列举返回 200/0 字节，故 `py/fetch_model.py` 直取文件名。
- 下载件：`rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip`，51,270,352 B（51.27 MB），下载记录的 sha256 前缀 `45c9e1aa…`（本次只核验了文件存在与字节数，未复算哈希）。
- 解出的推理文件：`py/models/end2end.onnx`，55,080,248 B，float32 NCHW 256×256 输入。
- 没有更小的 hand5 变体（RTMPose-s/t 的 zip 均 404），分辨率只有 256×256 一档：见 `py/README-speed.md` §2。

## 4 稳态耗时与 bench 方法

- 方法：`py/speed_bench.py`，输入 `tests/fixtures/hand.png`（584×727），20 次计时、跳前 2 次暖机，报中位 / P90 / min / max 与生效 EP。
- 结果：中位 12.76 ms、P90 13.18 ms、session 创建 174.82 ms，生效 EP = CPU。
- 复跑波动：同条件另一次 15.10 ms / P90 29.63 ms（宿主后台噪声）；实时性由中位数支撑，P90 无硬保证。

## 5 GPU provider 缺失的结论与回滚

- 现象：`onnxruntime-gpu` 装成、`get_available_providers()` 列出 TensorRT/CUDA/CPU，但只请求 CUDA 建 session 仍返回 `["CPUExecutionProvider"]`。
- 原因（stderr 原文见 `py/gpu-provider-error.txt`）：`onnxruntime_providers_cuda.dll` 依赖 `cublasLt64_13.dll` 缺失（Error 126），并提示需要 cuDNN 9.* 与 CUDA 13.*。
- 结论：**当前一律走 CPU**；补 CUDA / cuDNN 不在交付范围，CPU 通道未受影响。
- 回滚：`.venv\Scripts\python.exe -m pip install --force-reinstall --no-cache-dir onnxruntime==1.32.0`。

## 6 `py_run` / `py_install` 的边界

- `py_run` 只能跑 `py/` 下的脚本，形式如 `{"path":"py/detect_image.py","probe":true}`，**不能传命令行参数**；要改行为只能改 `py/config.json` 或脚本内常量。
- 单次调用受宿主 120s 兜底，长任务必须在脚本里自带时间预算与续传（参考 `py/fetch_model.py` 的 `BUDGET_SEC`）。

## 7 离线模式（`mode: "offline_image"`）

用途：无摄像头/无显示设备时自证管线——不建窗口、不碰摄像头，连读 30 帧 `offline_image` 指定图片（虚拟帧间隔 33 ms），每帧一行 JSON，末行汇总。

逐帧行（`app.app_record_line`）：`i`、`hands`（0/1）、`handedness`（`left`/`right`/`unknown`）、`folds`（五指 curl 小数）、`folded`（五指布尔，顺序 thumb→index→middle→ring→pinky）、`certain`（五指布尔；`false` = 未标定 / 弱手 / 该指 4 个关节分数最小值 < `config.json` 的 `finger_kps_min`，缺省 0.35）、`match`（`{name, score}` 或 `null`）。

- 离线 30 帧里前 29 帧 `certain` 必为 `false`：`app.CALIB_FRAMES = 30`，第 30 帧才完成标定，而 `certain` 绑 `calibrated`。要逐帧全 `true` 必须改标定帧数或改「certain 是否绑标定」（会破 `py/verify_core.py` 的既有断言）。

- 标定状态的中文文本行（`标定完成` / `使用默认判据`）也走 stdout，解析时按行 `json.loads` 失败即跳过。

汇总行：`summary`、`mode`、`frames`、`avgMs`、`fps`、`handsFrames`、`handedness`（各标签帧数）、`foldedLast`、`match`、`calibration`、`templates`、`paths`（整帧 / ROI）、`model`、`providers`、`totalMs`。

## 8 摄像头实时路径耗时定位（`camera_probe` 分段计时）

逐帧 JSON 新增 `tRead`（`cap.read`）/`tDetect`（检测，含 flip TTA）/`tFold`（手性+折叠+匹配）/`tDraw`（仅首/中/末三帧绘制，其余为 0）/`tTotal`（整帧节拍），以及 `path`（`roi`/`full`/`null`）、`inferCalls`（本帧推理路数）、`flipTTA`。汇总行给 `segMedian`、`firstMs`、`medianMs`、`steadyMs`、`steadyAfterWarmupMs`、`resolution`、`roi{hit,miss,none}`、`tta{start,offAt,offMs,final,afterMs}`。

- 实测（本机 index 0 / dshow / 1280x720 / 桌面无手，45 帧）：`tRead` 0.92、`tDetect` 28.89、`tFold` 0.01、`tTotal` 32.06 ms（31.2 fps）。TTA 开启段约 49–52 ms，关闭后 26–29 ms；`tRead` 常年 <5 ms，读帧不是瓶颈（DSHOW 有缓冲帧，`read` 不按 33 ms 阻塞）。
- **`avgMs` 对 45 帧无意义**：首帧冷启 2103 ms，另观测到单帧 2099 ms 的宿主级停顿；判稳态只看 `medianMs` / `steadyAfterWarmupMs` / `segMedian`。
- 99.6 ms 的三层成因：① flip TTA 让每帧变两路前向（+约 24 ms）；② `TRK_ROI_EXPAND` 为 1.0 时 ROI 紧贴 bbox，关键点被裁到边界外，闸门按分数丢弃 → 每帧回退整帧再翻一倍；③ 冷启/停顿帧混进均值。
- ROI 实测（`py/roi_bench.py`，正样本 584x727 静态帧）：外扩 1.0 → ROI 命中 0/12、每帧 2 路推理、36.39 ms；外扩 1.4 → 命中 11/12、1 路、16.55 ms。离线 30 帧 `paths` 随之由 `{full:30}` 变 `{full:1, roi:29}`，`avgMs` 148.11 → 36.81。
- 修法（只动摄像头打开与计时）：`py/cams.py` 新增 `cams_request_props/cams_apply_resolution/cams_report_resolution`，枚举与实时打开**走同一条**「请求 1280x720 + `BUFFERSIZE=1` → 丢陈旧帧 → 按真实帧 shape 回读 → 不达标再试 MJPG」路径，并打印 `实际分辨率 WxH`（此前 `list_cameras` 不请求分辨率，把设备开成 640x480 并误报）；`py/app.py` 加 `flip_tta_video` 与 `app_tta_guard`（稳态 10 帧中位数 > 40 ms 就关 TTA，打一行 `实时模式已关闭 flip TTA（帧耗时 X ms）`，离线图片模式仍按 `flip_tta` 用满 TTA）。
- 最终配置：`py/config.json` 的 `flip_tta: true`（离线）、`flip_tta_video: true`（实时起始值，超 40 ms 自动降级）。

## 9 摄像头枚举与运行时切换（`py/cams.py`）

`py/cams.py` 只回答「哪些 index 现在可用、真实分辨率多大、走的哪个后端」，检测/折叠/匹配一概不碰。

- **枚举**：`list_cameras(max_index, timeout_s)` 逐 index 探测 `0..max_index`（含末端）。`max_index` 非法按 6 处理，并 clamp 到 `0..32`。每个 index 先试 DSHOW 后端（`cv2.CAP_DSHOW`，OpenCV 没有该 flag 时直接记不可用再试默认后端），再试默认后端。
- **预算**：单项预算 `CAMS_PROBE_BUDGET_S = 5.0 s`（`app.app_scan_cameras` 传的是 `config.json` 的 `open_timeout_s`），整轮另有 `CAMS_SCAN_TOTAL_S = 20.0 s` 硬顶，防多个卡死 index 叠加顶爆宿主 120 s 兜底；总预算用尽后剩余 index 直接标 `整轮枚举 20s 总预算已用尽`。探测跑在 daemon 线程里 + `join(预算)`，超时即视为不可用且**放弃该 index**（不阻塞主线程），`cap` 一律由探测线程 `finally` 里 `release()`，不在主线程留句柄。
- **分辨率真值**：探测与实时打开走同一条 `cams_apply_resolution`（请求 1280x720 + `BUFFERSIZE=1` → 连读 3 帧丢陈旧帧 → 按真实帧 `shape` 回读 → 不达标再用 MJPG 重试并取面积更大的那组），所以清单里的 `WxH` 是真实帧分辨率；读不到首帧时才退回 `CAP_PROP_FRAME_WIDTH/HEIGHT`，两者都拿不到就记不可用。`cams_report_resolution` 打印 `实际分辨率 WxH` 并在不达标时说明该设备/后端不支持。
- **启动选路**：`app.app_camera_start` = 枚举 → `app_choose_camera` → 打开。`app_cam_pick` 在 `config.json` 的 `camera_index` 不在可用清单时打印 `已回退到 index=<首个可用>` 并继续；枚举一个可用都没有则打中文报错并以退出码 3 结束。实测：`camera_index` 填 9（不存在的设备）→ 打印 `已回退到 index=0`，随后正常工作。
- **运行中切换（`C` 键）**：`pick_next_camera(current, cams)` 按 `ok=True` 的顺序循环取下一个；`app.app_camera_switch` 先开新句柄，成功才让调用方 `release` 旧句柄并把 `fps` 窗口清空，失败则打印原因并保留原摄像头。只有一个可用摄像头时 `pick_next_camera` 会循环回自己，此时只打印 `只有一个可用摄像头（index=N），无需切换` 且**不动句柄**（同一设备重复打开会被驱动判为占用，重开反而丢画面）。
- **画面标识**：`app_draw` 在 `info["cam"]` 存在时把 `CAM <index> <W>x<H>` 作为左上角第一行（颜色 `(0,220,255)`），其余行整体下移 22 px；窗口标题由 `app_window_title_set` 改成 `手势识别 Demo - CAM <index>`（后端没有 `setWindowTitle` 时保持原样，不影响主循环）。

三个新增配置键（`py/config.json`，`app.DEFAULT_CONFIG` 里有同值兜底）：

| 键 | 缺省 | 语义 |
|---|---|---|
| `camera_scan_max` | `6` | 枚举上限，探测 `0..camera_scan_max`（含）；越大启动越慢，单个卡死 index 最多吃掉一个单项预算 |
| `camera_select_on_start` | `false` | `true` **且** `sys.stdin.isatty()` 为真时，启动打印清单并 `input()` 要 index；回车用 `camera_index`，非法输入打印 `输入非法 ...` 后回退 config，非交互（重定向/无 tty）时静默跳过 |
| `flip_tta_video` | `true` | 实时路径的翻转 TTA 起始开关（离线图片模式仍只用 `flip_tta`）；稳态过慢时会被自动降级为 `false` |

TTA 降级策略（`app.app_tta_guard`）：前 `REALTIME_TTA_WARMUP = 8` 帧含冷启与标定、不参与判定；之后取最近 `REALTIME_TTA_WINDOW = 10` 帧「检测+折叠」耗时的中位数，超过 `REALTIME_TTA_OFF_MS = 40.0 ms` 就把 `tracker.flip_tta` 置 `false`（只留单次推理）并打一行 `实时模式已关闭 flip TTA（帧耗时 X ms）`。降级是单向的：之后不再自动开回，要恢复需重启。

分段耗时（`camera_probe`，本机 index 0 / dshow / 1280x720 / 桌面无手，45 帧，取中位数）：`tRead` 0.92 ms、`tDetect` 28.89 ms、`tFold` 0.01 ms、`tTotal` 32.06 ms；关闭实时 TTA 后平均 **26.1 ms（31.2 fps）**。字段口径与 `avgMs` 不可用的告警见 §8。

**枚举会临时打开设备**：逐个 index 真的 `VideoCapture` 打开、请求 1280x720、读首帧后 `release`，不是纯软件枚举。所以多摄像头机器上首次列出可能要数秒（最坏 = 逐项 5 s × index 个数，整轮 20 s 兜底），这期间窗口还没出来，属正常现象；不要在枚举阶段按 `Ctrl+C` 之外的方式打断驱动。

**证据边界**：上述枚举/回退/分辨率/分段耗时均有本机实测（见 §8）；**`C` 键循环切换与多摄像头之间的切换未实测**——本机只有一台摄像头，`pick_next_camera` 走的是「循环回自己 → 只打印提示」分支。不要据此宣称多摄像头切换已验证。

## 10 TensorRT 后端与双环境

- **分工**：`.venv`（Python 3.13.13 + onnxruntime 1.32.0，生效 EP=CPU）是交付默认环境；`.venv-trt`（Python 3.11.6 + TensorRT 11.5.0.63）是 TRT 实验环境，**只有它**装了 `tensorrt` 绑定。
- **SDK 位置与装法**：TensorRT Windows SDK 解压在 `third_party/TensorRT`（68 个文件 / 2,458,494,102 B）。`bin/` 提供 `nvinfer_11.dll` 等 14 个 DLL + `trtexec.exe`（`lib/` 只有 `.lib`，**没有** DLL）；python wheel 在 SDK 自带 `python/` 目录（21 个，含 cp311 的 `tensorrt` / `tensorrt_lean` / `tensorrt_dispatch`），装法 `py_install target=.venv-trt local_wheels=[...]`（只认 `third_party/TensorRT/` 目录树内的 `.whl`）。
- **后端开关**：`py/config.json` 的 `backend` 取 `cpu` / `trt-fp32` / `trt-fp16`（当前 `cpu`）；`py/app.py --backend trt-fp16` 可命令行覆盖（相对 config 优先，其它参数报错退出）。加载走 `py/trt_backend.py`，**DLL 目录注册必须先于 `import tensorrt`**，否则 `FileNotFoundError: Could not find: nvinfer_11.dll`。
- **engine 重建**：`py/trt_build.py`（`py_run target=.venv-trt`，无参数）→ `py/engines/end2end_fp32.engine`（约 42 s）与 `end2end_fp16.engine`。fp16 走「全图 fp16 ONNX（`py/engines/end2end_fp16.onnx`）+ `create_network(STRONGLY_TYPED)`」，因为 TRT 11.5 的 python 绑定已无精度 flag。**engine 绑定具体 GPU 与 TRT 版本，换机必须重建**。
- **实测口径（AC 供电，`ACLineStatus=1`，GPU 1980/3105 MHz，每项取两次）**：纯前向 `RUNS=20` / `WARMUP=2`，含 H2D/D2H 同步后停表，buffer 预分配复用、每次前向显式同步。本节数字均为此口径下的稳态值。
- **纯前向**（输入 `tests/fixtures/hand.png`）：ORT-CPU **11.06 ms** / TRT-fp32 **3.49 ms** / TRT-fp16 **1.39 ms**。fp32 首轮曾出现 11.40 ms 冷启动离群值——**首轮离群，取稳态**，不要拿首轮数当基准。
- **tracker 真实路径**（`py/trt_track_check.py`，含 ROI + flip-TTA）：CPU **27.66 ms** / TRT-fp32 **9.89 ms** / TRT-fp16 **5.81 ms**；三路均 30/30 帧检出、21 点齐。
- **引擎策略（修正前一版错误结论）**：动态 batch 引擎 `py/engines/end2end_fp16_dyn.engine` 在统一口径下 B=1 **1.41 ms** / B=2 **1.54 ms** / B=4 **1.84 ms**；静态 `end2end_fp16.engine` 串行跑 1/2/4 次为 1.26 / 2.48 / 4.93 ms。结论：**单手用静态 batch=1；双手或含 flip-TTA（2～4 路）改用动态 batch-4，快 2.68×**。
- **前一版「动态 batch 更慢」为何错**：① `py/trt_batch_probe.py` 当时的计时把 engine/context 开销混进单次前向——同轮同引擎在 `trt_bench` 里 1.46 ms、在 `batch_probe` 里 4.31 ms，虚高 2.95×；② 电池轮又拿 B=1 作基准横向比。统一口径（buffer 预分配复用、每次前向显式同步、`WARMUP=2` / `RUNS=20`）后才是上面那组数字。
- **已知坑**：① PyPI 没有 Windows `nvinfer` DLL 的 wheel；② `tensorrt-cu12-libs` 无 `win_amd64` 分发（`No matching distribution`）；③ TRT 11.5 python 绑定无 `BuilderFlag.FP16`（仅 22 个非精度成员），fp16 只能靠 strongly-typed ONNX；④ `detect_image._decode` 只取 `arr[0]`，喂 batch>1 会静默丢样本（实测偏差 **291 px**）——**采用动态批量前必须先把 SimCC 解码向量化**；⑤ `end2end_fp16_dyn.engine` 与静态引擎的 21 点差异实测 **2.008 px**。
- **双手检测目前是实验特性，真机召回（历史最好 11/50 帧）尚未达标**。

## 外部静态走查结论

外部静态走查 13 条已全部核验；下表结论照抄核验记录，未改写。「未改」项是**有意取舍**，不是待办。

| 条目 | 判定 | 处理 | 证据/提交 |
|---|---|---|---|
| c1（kps 第三列当 z 用） | 成立但影响极小 | 当前不改特征数学，仅标注：将来若改特征维度或尺度归一，必须用 py 侧数据重标 `SCORE_K`（0.42 继承自浏览器版） | 第三列是 SimCC 分数（0~1，非深度；放大 2× 分数不变即证）；归一化后 z 项 ≤0.0036，对距离最坏贡献 0.0046 = 判定预算的 1.1% |
| c2（开口 DTW 重复触发） | 成立，已修 | 同一段轨迹不再重复命中 | 原实测同一段轨迹命中 5 次（间隔 528ms、终点距最新帧 1980ms）；修复后 S1 单次手势=1 次命中、S2 重复 5 次手势=5 次（间隔 1503ms）、S3 不应期内其它模板可独立命中（对照旧码：S1=5 且 B 永不命中）；`d601bfb` |
| c3（unknown 手性录制崩溃） | 成立，已修 | 录制入口要求手性确定；模板写入异常捕获 `(ValueError, OSError)` 且回滚内存，不再 `exit(1)` | `d601bfb`、`14ed0e1` |
| c4（未镜像时手性符号反了） | 不成立 | 不改；前提是**手掌朝相机**，手背朝相机或镜像输入会反号 | 代码全程无 `cv2.flip`；y 向下坐标系里 `cross>0` = 顺时针 = 拇指落在图像右侧 = 右手；用户面向相机时其左手落在画面右侧 → 判 `left` 正确，与真机两次实测一致 |
| c5（录制结束 `input()` 阻塞主循环） | 成立，已修 | 改守护线程 + 队列非阻塞，取消时重置匹配器与时间基准 | `c932e90`、`d6e1f38` |
| c6（DTW 拖慢并误关 flip TTA） | 成立，已修 | `steps` 只记 `tDetect`；DTW 最多每 2 帧一次；TTA 守卫阈值改 30ms 并改口径注释 | 实测每帧一次 100 次/105.49ms → 每 2 帧一次 50 次/56.69ms；TTA 实测 25ms 不关、31ms 关；`c932e90`、`14ed0e1` |
| c7（切摄像头不清状态等） | 成立，已修 | `roi`/`matcher`/`last_match` 清理、`steps` 定长、标题仅切换时设 | `d601bfb`、`14ed0e1` |
| c8（配置分裂） | 成立，已修 | `DEFAULT_CONFIG` 补齐 `min_area_ratio`/`max_area_ratio`/`min_tip_spread`/`weak_min_score`/`finger_kps_min`；`gate_config`/`fold_conf_min` 支持显式覆盖（缓存 key 含 mtime 与 overrides）；`app` 显式透传 | 实测 `min_area_ratio=0.9` → 0/30 检出、`weak_min_score=0.95` 全丢、默认 cfg 与 `py/config.json` 完全一致；`4895638` |
| c9（标定过松且不可重来） | 成立，已修 | 标定样本过滤 `weak`/低置信/拇指内收帧，新增 `K` 键重标定 | `c932e90` |
| c10（镜像还原差 1px、分数取 min） | 部分成立 | **未改**，留作已知取舍 | `flip_map` 用 `width-x`、`hn_mirror` 用 `(width-1)-x`，差 1px（均值后 0.5px，可忽略）；`flip_merge` 分数取 `min` 比官方「合并 SimCC 分布再取峰」更严，但阈值本就在含 TTA 的 min 口径下标定（`score_probe.py` 记录 pos 0.5094/余量 +0.024） |
| c11（`TRTSession` 无 `cudaFree`、`execute_v2` 传参类型） | 部分成立 | **未改**，记为已知限制 | 显存为进程级、不逐帧泄漏；`execute_v2` 分支在 TRT 11 走 `execute_async_v3` 时不可达 |
| c12（`GATE_KPS_MEAN` 硬编码、`rot_tile` 旋转方向） | 部分成立 | **未改**，记为已知限制 | 仅影响探针脚本（`app.py`/`track.py` 不导入 `hand_detect_two`）；`GATE_KPS_MEAN=0.30` 与当前 `weak_min_score=0.30` 恰好重合，若将来调低 `weak_min_score` 需同步 |
