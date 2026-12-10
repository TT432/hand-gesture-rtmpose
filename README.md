# 手势识别 Demo（桌面栈：RTMPose-Hand + 三 cue 折叠 + DTW 匹配）

桌面 Python 栈应用：摄像头取流 → 本地 ONNX（RTMPose-Hand hand5）检测手部 21 关键点 → 几何手性判定 → 三 cue 融合的五指折叠判定 → 63 维帧特征滚动窗口 → 与你录制的模板做同手性 DTW 匹配，画面显示最佳匹配名称与分数。

**只做识别与匹配内核**：没有技能、图标、冷却、特效与音效。

## 启动（在项目根执行）

```
.venv\Scripts\python.exe py\app.py
```

- 配置读 `py/config.json`，交付默认 `"mode": "camera"`（真机摄像头）。环境重建、依赖版本与模型来源见 `docs/sop/desktop-stack.md`。
- **启动后先标定**：张开手对准摄像头约 1 秒（连续 30 帧四指外张角都 < 35° 才算张开手），屏幕出现「标定完成」；8 秒内没标定成功会打印「使用默认判据」并沿用内置张开手参考。
- 无摄像头的自证模式：把 `config.json` 的 `mode` 改成 `offline_image`，连读 30 帧 `tests/fixtures/hand.png`，每帧一行 JSON、末行汇总（字段见 `docs/sop/desktop-stack.md`）。

## 选摄像头

- **开机选择**：把 `py/config.json` 的 `camera_select_on_start` 改成 `true`，启动时终端先打印可用摄像头清单（每项形如 `[i] WxH (后端)`），再提示 `选择摄像头 index（回车用 <camera_index>）`。直接回车用配置里的 `camera_index`；输入不在清单里的 index 会回退到清单第一个可用的。
- **运行中切换**：画面窗口里按 **`C`** 按可用顺序循环切到下一台摄像头；新摄像头打开成功才关掉旧的，切换失败保留当前摄像头。
- **画面标识**：画面左上角第一行显示当前 `CAM <index> <W>x<H>`，窗口标题追加 `- CAM <index>`；`WxH` 是真实帧分辨率（本机实测 1280x720），不是请求值。
- 枚举范围由 `camera_scan_max` 决定（缺省 6，即探测 index 0..6）。枚举会逐个临时打开设备，多摄像头机器上启动可能多花几秒，细节见 `docs/sop/desktop-stack.md` §9。
- 证据边界：本机只有一台摄像头，**`C` 键与多摄像头切换未实测**；已实测的只是「`camera_index=9`（不存在）→ 打印 `已回退到 index=0` 并正常工作」和单摄像头 1280x720 链路。

## 按键

| 键 | 作用 |
|---|---|
| `R` | 录制 `record_seconds`（默认 2 秒）的同手轨迹；结束后在终端输入模板名称，空名即取消（输入期间画面照常刷新，30 秒无输入按取消处理） |
| `K` | 重新标定：清空已采集样本与标定结果，回到「标定中」，张开手对准摄像头约 1 秒即可重新标定 |
| `D` | 删除最近录制的模板 |
| `C` | 切换到下一台可用摄像头（见上文「选摄像头」） |
| `Q` / `ESC` | 退出 |

模板存 `py/templates.json`（`templates.py` 的 `DEFAULT_PATH`），匹配只在同手性模板之间比较。

## 检测怎么跑

- 模型：`py/models/end2end.onnx`，OpenMMLab RTMPose-Hand hand5，55,080,248 B，float32 NCHW 256×256 输入；onnxruntime 单会话、`CPUExecutionProvider`。
- 稳态耗时：本机 CPU 中位 **12.76 ms**、P90 13.18 ms（20 次计时、跳前 2 次暖机），30fps 预算 33.33 ms 够用；session 创建一次性约 175 ms。取证 `py/README-speed.md`。
- letterbox 预处理与 SimCC 解码（split=2.0）在 `py/detect_image.py`，`py/track.py` 复用它做 ROI 推理 + 整帧回退。

## 左右手怎么判定

- 纯几何规则：v1 = 腕→中指根（关键点 9）、v2 = 腕→拇指根（关键点 1），二维叉积 z 定侧（手掌朝相机、手指朝上时 z>0 记 right、z<0 记 left），再用食指/小指根的横向位置与 |v2|/|v1| 比值二次确认。
- 镜像自检：把 21 点水平镜像后标签必须相反（实测叉积 −11484.9 → +11484.9、left → right），说明规则对手性敏感。该左右约定是几何推导结果，未在真机上按人眼核对。
- 手背朝相机时该约定反号，属已知限制。

## 折叠怎么判定

`py/fold.py` 的三 cue 融合：`curl = 0.45·外张角 + 0.35·指尖到腕距离 + 0.20·关节链长度`，三项都是「相对张开手标定值掉了多少」的归一量（`REACH_SPAN` / `CHAIN_SPAN`），`curl ≥ 0.5` 记折叠。

`calibrate()` 用张开手样本每指的 90 分位覆盖内置参考（`DEFAULT_OPEN_REACH` 取自 `tests/fixtures/hand.png` 的真实检出）；未标定或有效样本 < 3 帧时不校准、沿用内置参考，状态里 `certain:false`。拇指没有关节链 cue，curl 上限 0.80。

逐指置信（`states(kps, kps_score=...)`）：每指取其 4 个关节（四指 MCP/PIP/DIP/TIP，拇指 CMC/MCP/IP/TIP）分数的最小值 `fmin`，`fmin < finger_kps_min`（`py/config.json` 的键，缺省 0.35）时该指 `certain:false` 且带 `why:"low_kps"`，其余手指不受影响；不传 `kps_score` 时按全 1.0 处理，与旧行为一致。弯指被手掌遮住、关键点塌缩时宁可显示「不确定」，也不报「伸直」。叠加层因此是三态：`折叠` / `伸直` / `不确定 curl (0.42?)`（curl 照常显示、加括号加问号表示仅供参考）。门槛取 0.35 的实测依据：`tests/fixtures/hand.png` 五指 fmin 0.3683/0.4074/0.3683/0.4123/0.4512（最低 0.3683），实景手图（`.research/ref_images/` 的 1402/784/9）0.4704–0.6545——门槛必须低于真手下限 0.3683，同时要拦住人为压到 0.2 的手指。取证 `_shots/certain-evidence.md`。

## 已知限制

- GPU 未生效：本机装了 `onnxruntime-gpu` 1.32.0，但 CUDA provider 加载失败——缺 `cublasLt64_13.dll`（Error 126），当前实际走 CPU；回滚方式见 `docs/sop/desktop-stack.md`。
- 单目 RGB 的固有限制：手掌背向相机、严重遮挡或手出画时仍会退化（关键点漂移会同时带错手性与折叠）。
- **手性判定前提是手掌朝相机，手背朝相机时左右会反**（镜像输入同样反号）。
- **真实摄像头链路只验证到 `camera_probe` 自检**：枚举、实际分辨率 1280x720、分段耗时已实测（见 `docs/sop/desktop-stack.md` §8/§9）；实时窗口模式与 `C` 键多摄像头切换未验证。
- 每帧只用第一只手（`app.step` 取 `hands[0]`），左右手不会同时跟踪。
- 浏览器版 `src/` 是遗留对照实现，不再在其上加功能。
