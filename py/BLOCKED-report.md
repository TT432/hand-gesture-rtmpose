# 阻塞取证：gesture-hand 环境无法在本会话内建成

任务 ID：fc3b907c-ab43-4d46-b9a9-ddeb740ba585

## 结论
第 1 步 `py_env({"action":"create"})` 连续 3 次在宿主的 **120s 单次调用硬上限**处被杀，`gesture-hand`
从未落地；第 3–7 步（probe / 真实逆光照片推理 / 几何度量 / 对照图）全部不可达。
`py_run` 已确认硬门禁在环境存在性上，故连探针都跑不了。

## 证据（逐条可复核）
1. `py_env status` ×3（首次 + 两次重试前后）：`existed:false`，`envs:["base","GPTSoVits",
   "llamafactory","osimverify"]`，`python:null`，`packages:null`。
2. `py_env create` ×3 → `Error: tool "py_env" timed out after 120000ms`（每次整 120s）。
3. `D:\miniconda3\envs` 实时列举：仍只有 `.conda_envs_dir_test` / GPTSoVits / llamafactory /
   osimverify —— 没有 `gesture-hand`，即 create 在“解包事务”之前就被终止。
4. `D:\miniconda3\pkgs\cache\59ba4880.b45c.tmp` 存在且 **55967744 字节**，未被 rename 成正式
   repodata —— 说明 120s 几乎全耗在 repodata 下载/解压上，未进入包事务。
5. `py_run({"path":"py/probe_env.py","probe":true})` →
   `exitCode:1`，stderr=`EnvironmentLocationNotFound: Not a conda environment:
   D:\miniconda3\envs\gesture-hand`，`durationMs:2171`。

## 根因（一句话）
`py_env create` 内部 600s 预算被宿主 120s 兜底截断，而本机 conda 的 repodata 抓取单步就超过
120s（观测到 55.9MB 未完成的临时文件），因此“建 python=3.11 环境”这一原子操作永远无法在一次调用内完成。

## 已产出但**未执行**（不得计为验证通过）
- `py/probe_env.py`：打印 python/ort/providers/cv2/numpy/pillow 一行 JSON。
- `py/detect_image.py`：优先 rtmlib，缺失则从 OpenMMLab `onnx_sdk` 目录抓 hand5 的 RTMPose-M zip
  （记录 URL/HTTP/字节/sha256），256×256 letterbox 预处理，解析 SimCC 输出（split=2.0）反变换回原图，
  输出 keypoints 与手掌尺度/四指外张角与骨长/拇指 IP 外张角等度量。
  该脚本**从未被执行**，其 ONNX 输入 dtype/layout 适配与 SimCC 打分口径均未经真实运行校验。
- 未做：安装依赖、providers 判定（CUDA 是否可用）、真实图检出结论、第二张真实图对照
  （`tests/fixtures/` 下只有 `hand.png` 一张位图，另有 4 个 .mjs 脚本，无第二张真实照片）。

## 下一步需要的工具缺口
`py_env({action:"create"})` 需要可脱离 120s 宿主兜底的执行方式，例如：
- `py_env({action:"create", mode:"background"})` 返回 job id，配合轮询/`py_env status` 收尾；
- 或 `py_env({action:"create", timeoutMs:600000})` 由宿主按参数放宽单次上限。

## 红线遵守
未改 `src/`、`index.html`、`styles.css`、`vendor/`、`assets/`；未停 8848；除 `py/` 外未写任何文件；
未安装白名单外的包（实际一个包都没装上）。
