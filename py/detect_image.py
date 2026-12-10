"""离线手部 21 点推理：优先 rtmlib，否则直接跑 RTMPose-Hand 的 OpenMMLab ONNX。

输出一行 JSON（probe 模式读取末行）。模型缓存落在 py/models/。
"""
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DEFAULT = os.path.join(ROOT, "py", "fixtures", "hand.png")
MODELS_DIR = os.path.join(ROOT, "py", "models")
# py/models/ 里同时放检测模型 rtmdet_hand.onnx 与关键点模型 end2end.onnx，缓存判断只认确切文件名
# （zip 内条目名 = end2end.onnx，py/trt_build.py 也只读这个名字）；旧口径取 existing[0] 会把检测
# onnx 当成关键点模型返回，run_onnx 直接跑错模型。
KEYPOINT_ONNX_NAME = "end2end.onnx"
SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
DIRECT_ZIP = ("rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip")
INPUT_SIZE = 256
SPLIT = 2.0
# 官方 bbox_xyxy2cs / top_down 约定：检测框按原样使用（外扩 1.0 = 不额外放大）。
BBOX_EXPAND = 1.0

# hand5 21 点：0 腕；拇指 1-4(CMC/MCP/IP/TIP)；食指 5-8(MCP/PIP/DIP/TIP) …
MCP = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
PIP = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
DIP = {"index": 7, "middle": 11, "ring": 15, "pinky": 19}
TIP = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
WRIST, THUMB_MCP, THUMB_IP, THUMB_TIP = 0, 2, 3, 4


def _http_get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "gesture-hand-probe/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def keypoint_cached(models_dir=None):
    """关键点模型缓存状态：只看确切文件名 KEYPOINT_ONNX_NAME，且要求非零字节。"""
    d = models_dir or MODELS_DIR
    path = os.path.join(d, KEYPOINT_ONNX_NAME)
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    others = []
    if os.path.isdir(d):
        try:
            others = sorted(f for f in os.listdir(d) if f.endswith(".onnx"))
        except OSError:
            others = []
    return {"name": KEYPOINT_ONNX_NAME, "path": path, "cached": size > 0, "bytes": size,
            "modelsDir": d, "otherOnnx": others}


def ensure_model(models_dir=None, download=True):
    """在官方 onnx_sdk 目录里挑 hand5 的 RTMPose zip，下载并解压到 py/models/。

    models_dir 可指向临时目录（自检用）；download=False 时只做缓存判断、不联网。
    """
    d = models_dir or MODELS_DIR
    info = {"indexUrl": SDK_INDEX, "http": None, "bytes": 0, "sha256": None, "zip": None,
            "onnx": None, "cached": False, "modelsDir": d, "downloaded": False}
    state = keypoint_cached(d)
    info["cache"] = state
    if state["cached"]:
        info.update({"cached": True, "onnx": state["path"]})
        return info
    if not download:
        info["skipped"] = "cache miss（%s 不存在或为 0 字节）且 download=False，未联网" % state["name"]
        return info
    os.makedirs(d, exist_ok=True)

    status, body = _http_get(SDK_INDEX)
    info["indexHttp"] = status
    info["indexBytes"] = len(body)
    hrefs = re.findall(r'href="([^"]+\.zip)"', body.decode("utf-8", "replace"))
    hand = [h for h in hrefs if "hand5" in h.lower()]
    if hand:
        hand.sort(key=lambda h: (0 if "rtmpose-m" in h else 1, len(h)))
        zip_rel = hand[0].split("/")[-1]
    else:  # 索引页实测返回 200/0 字节，回落到官方直链文件名
        zip_rel = DIRECT_ZIP
    zip_url = SDK_INDEX + zip_rel

    status, blob = _http_get(zip_url)
    info.update({"http": status, "zipUrl": zip_url, "zip": zip_rel,
                 "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".onnx")]
        if not names:
            raise RuntimeError("zip has no .onnx: " + ",".join(zf.namelist()[:20]))
        name = sorted(names, key=len)[0]
        target = os.path.join(d, KEYPOINT_ONNX_NAME)      # 统一落成 trt_build 认的确切文件名
        with open(target, "wb") as fh:
            fh.write(zf.read(name))
    info["onnx"] = target
    info["downloaded"] = True
    return info


def letterbox(img_rgb):
    """纯 Pillow letterbox 到 INPUT_SIZE 正方形，返回 RGB uint8 画布与反变换参数。

    四边补边量为 0 时（正方形 crop 的常见情形）直接返回 resize 结果，不建 np.zeros 画布也不做整块赋值。
    逐步骤实测（py/smoke_perf.py 的 steps_ms_sets，752/745/605/557/639 五张真实 crop，30 次取中位）：
    letterbox 2.1~2.7ms，其中 **PIL resize 1.6~2.0ms（占 76%~79%）**、crop→PIL 的拷贝 0.22~0.25ms
    （约 10%，ascontiguousarray + frombuffer 只拷一次；旧 Image.fromarray 是 tobytes + 内部再拷一次，
    0.38~0.53ms）、np.asarray(196KB) 0.05ms、补边画布 0.003ms（正方形 crop 不走补边）。
    所以热点就是 Pillow 的三角滤波重采样本身，不是 numpy↔PIL 的边界拷贝。
    换掉它的 10 个候选全部越 1px 硬线（kpsDevPx，见 resize_lab）：cv2.INTER_LINEAR 0.13ms 但偏 16.0px；
    cv2.INTER_AREA 1.79ms 偏 5.8px；box3⊛AREA 偏 2.9px；triangle 预算子⊛INTER_LINEAR 1.05ms 偏 2.9px；
    Pillow reducing_gap 1.4（reduce(2)+resize）1.8ms 偏 2.9px。原因是 PIL 下采样=三角滤波（支撑随缩放比
    展宽到 2f），任何等价的近似都带来 ±1~3 灰阶的画布差，而 SimCC 有一个关键点的相邻 bin 几乎并列，
    1 灰阶就够它跳 2 个 bin（= 2.94px）。唯一守住 1px 的加速口径是**并发**（见 letterbox_many）。
    这里只做两件不改变任何一个像素的事：crop→PIL 换 frombuffer（少一次拷贝，画布逐位相同），
    补边量为 0 时跳过画布分配。
    """
    return _letterbox_impl(img_rgb)


def _letterbox_impl(img_rgb):
    """letterbox 的真实现（letterbox_many 直接调它，避免被计时补丁重复计数）。"""
    import numpy as np
    from PIL import Image

    arr = img_rgb
    h, w = arr.shape[:2]
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    src = np.ascontiguousarray(arr)
    if src.ndim == 3 and src.shape[2] == 3:
        im = Image.frombuffer("RGB", (w, h), src, "raw", "RGB", 0, 1)
    else:                                            # 非三通道输入走通用路径（仓库内不出现，保留兜底）
        im = Image.fromarray(src)
    resized = np.asarray(im.resize((nw, nh), Image.Resampling.BILINEAR))
    pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    right, bottom = INPUT_SIZE - nw - pad_x, INPUT_SIZE - nh - pad_y
    if pad_x or pad_y or right or bottom:
        canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized[:, :, :3]
    else:
        canvas = resized
    return canvas, {"scale": scale, "padX": int(pad_x), "padY": int(pad_y),
                    "resized": [int(nw), int(nh)], "orig": [int(w), int(h)],
                    "resize": "PIL.BILINEAR"}


# 常驻线程池：只在真有 2 张 crop 时才建，进程内复用（每帧新建线程池会吃掉并发收益的一半）。
_LB_POOL = None
_LB_POOL_SIZE = 0


def letterbox_many(crops, workers=2):
    """多张 crop 的 letterbox：≥2 张时并发，逐像素与串行完全一致（实测画布 bitIdentical=True）。

    为什么并发而不是换实现：Pillow 的三角滤波重采样会释放 GIL，两张 crop 各自独立 → 2 线程实测
    letterbox 4.5~5.1ms→3.4~3.9ms（逐帧在真实管线里量的；背靠背循环量更快，见 smoke_perf 的
    thread_letterbox / gil_lab：16 核上 2 路 1.3~1.9×、4 路 2.2~2.4×）。而任何「换重采样实现」的候选
    都让 21 点偏 2.9~16px（见 letterbox 注释与 smoke_perf.resize_lab），越 1px 硬线，所以这里一个像素
    都不动，只把两件事同时做。第 0 张留在**调用线程**自己算，只有其余交给线程池：线程池唤醒在
    Windows 上有 0.3~0.8ms 延迟，调用线程本来就醒着，让它干活可以把这段延迟摊掉。
    单张 crop 时纯串行，不进池（单手帧不受影响）。
    """
    items = list(crops)
    if len(items) < 2 or workers < 2:
        return [_letterbox_impl(c) for c in items]
    pool = _lb_pool(max(2, min(int(workers), len(items))))
    pending = [pool.submit(_letterbox_impl, c) for c in items[1:]]
    out = [_letterbox_impl(items[0])]
    out.extend(f.result() for f in pending)
    return out


def _lb_pool(workers):
    """按需建常驻 ThreadPoolExecutor；并发度变化时重建（本仓库只用 2）。"""
    global _LB_POOL, _LB_POOL_SIZE
    if _LB_POOL is None or _LB_POOL_SIZE != int(workers):
        from concurrent.futures import ThreadPoolExecutor

        _LB_POOL = ThreadPoolExecutor(max_workers=int(workers),
                                      thread_name_prefix="detect_image.lb")
        _LB_POOL_SIZE = int(workers)
    return _LB_POOL


# —— cv2 letterbox 的重采样口径：复现 PIL.BILINEAR 的滤波相位 ——
# 通道序：模型侧 mean/std 是 **RGB 序**（hand_detect_two.POSE_MEAN=[123.675,116.28,103.53]、
# POSE_STD=[58.395,57.12,57.375]，即 mmpose pose pipeline 的 to_rgb=true；检测器的 DET_MEAN=
# [103.53,116.28,123.675] 才是 BGR 序，对应 to_rgb=false）。cv2 的 BGR 只出现在 imread/cvtColor，
# resize/blur/copyMakeBorder 都不动通道顺序，所以 cv2 版与 PIL 版天然同序（这里不许加任何换色域）。
# 插值：PIL 下采样用「支撑域随缩放比展宽再归一化」的三角滤波（Pillow Resample.c：filterscale=in/out，
# support=1*filterscale，权重=triangle(t/filterscale)），而 cv2 INTER_AREA 是 box 面积平均，
# box 的支撑只有 triangle 的一半 → 边缘差 13 灰阶。box(k)⊛box(f) 恰好是 triangle(f)，
# 所以先做 ksize≈f 的 box 预滤波（cv2.blur），再做 INTER_AREA（= box(f) 点采样）以复现 PIL 相位。
# 实测（py/smoke_perf.py 的 pre_ablation，752/745/605 三张真实 crop）：画布差从 13 灰阶压到 ≤1 灰阶
# （752/745 两张，diffGt1=0），但 21 点仍偏 2.9px（SimCC argmax 跳 2 个半像素格），且 2.6ms/次比 PIL
# 的 2.4ms 还慢；cv2 真正快的组合（INTER_LINEAR 0.13ms）关键点偏 16px。故默认仍用 PIL，cv2 留作对照
# （hand_track_two.BATCH_PREPROCESS 一行可切）。
CV2_PREFILTER = "box3"      # 下采样前预滤波算子：none / box3 / box5 / boxauto / tri5 / gauss<sigma>
CV2_DOWNSCALE = "INTER_AREA"
CV2_UPSCALE = "INTER_LINEAR"
_CV2 = None


def _cv2():
    """按需 import cv2（.venv-trt 已装 opencv-python；缺 cv2 时由调用方回落到 PIL 版）。"""
    global _CV2
    if _CV2 is None:
        import cv2

        _CV2 = cv2
    return _CV2


def cv2_prefilter(cv2, arr, tag, factor):
    """下采样前的抗混叠预算子：同 dtype、同通道序地返回（只做空间滤波，不换色域）。"""
    if not tag or tag == "none":
        return arr
    if tag == "boxauto":                    # ksize 跟随缩放比：box(f) 的整数近似
        k = int(round(float(factor)))
        k = k + 1 if k % 2 == 0 else k
        return arr if k < 3 else cv2.blur(arr, (k, k))
    if tag.startswith("box"):
        k = int(tag[3:] or 3)
        return arr if k < 3 else cv2.blur(arr, (k, k))
    if tag == "tri5":                       # PIL 的三角权重按整数延迟取样（1-|t|/f，t=-(n-1)..n-1）
        import numpy as np

        f = max(1.0, float(factor))
        n = int(math.ceil(f))
        taps = np.arange(-n + 1, n, dtype=np.float32)
        k = np.maximum(0.0, 1.0 - np.abs(taps) / f)
        k = (k / k.sum()).astype(np.float32)
        return cv2.sepFilter2D(arr, -1, k.reshape(1, -1), k.reshape(-1, 1))
    if tag.startswith("gauss"):
        sigma = float(tag[5:].replace("p", "."))
        k = int(2 * round(3.0 * sigma) + 1)
        return cv2.GaussianBlur(arr, (k, k), sigma)
    raise ValueError("未知预算子 tag：%s" % tag)


def letterbox_cv2(img_rgb, downscale=None, upscale=None, prefilter=None):
    """cv2 版 letterbox：几何与 PIL 版逐字段一致，重采样与之同相位（见 CV2_* 常量注释）。

    缩放比例 / 缩放后尺寸 / 居中偏移的算法与 letterbox() 同一份（scale=min(256/w,256/h)、round 到
    整数、pad 取整除法），所以 tf 参数逐字段相同，下游 SimCC 解码口径不变。缩小走
    「cv2.blur(k≈f) → INTER_AREA」= box(f)⊛box(f) = PIL 的 triangle(f)；放大走 INTER_LINEAR
    （PIL 上采样就是 triangle(1)）。补边值 0，与 PIL 版 np.zeros 画布一致；四边补边量全为 0 时
    （正方形 crop 的常见情形）直接用 resize 结果，省掉一次整块拷贝。
    """
    import numpy as np

    cv2 = _cv2()
    arr = np.asarray(img_rgb)
    h, w = arr.shape[:2]
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    down = nw < w or nh < h
    interp = (downscale or CV2_DOWNSCALE) if down else (upscale or CV2_UPSCALE)
    src = arr[:, :, :3] if (arr.ndim == 3 and arr.shape[2] > 3) else arr
    if not src.flags["C_CONTIGUOUS"]:
        src = np.ascontiguousarray(src)
    if down:
        src = cv2_prefilter(cv2, src, CV2_PREFILTER if prefilter is None else prefilter,
                            max(w / float(nw), h / float(nh)))
    resized = cv2.resize(src, (nw, nh), interpolation=getattr(cv2, interp))
    pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    right, bottom = INPUT_SIZE - nw - pad_x, INPUT_SIZE - nh - pad_y
    if pad_x or pad_y or right or bottom:
        canvas = cv2.copyMakeBorder(resized, pad_y, bottom, pad_x, right,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        canvas = resized
    return canvas, {
        "scale": scale, "padX": int(pad_x), "padY": int(pad_y),
        "resized": [int(nw), int(nh)], "orig": [int(w), int(h)],
        "resize": "cv2." + interp}


def norm_coeffs(mean, std):
    """(canvas - mean)/std 合并成单次乘加的系数：out = canvas*inv + bias，形状 (3,1,1) 便于广播。"""
    import numpy as np

    inv = (1.0 / np.asarray(std, dtype=np.float32)).astype(np.float32)
    bias = (-np.asarray(mean, dtype=np.float32) * inv).astype(np.float32)
    return inv.reshape(-1, 1, 1), bias.reshape(-1, 1, 1)


def canvas_to_nchw(canvas, out_row, inv_b, bias_b):
    """HWC uint8 画布 → 预分配的 (3,256,256) float32 行：out = canvas*inv + bias，零大数组分配。

    直接拿 uint8 的 transpose 视图乘进 float32 目标行（np.multiply 的 out= 允许输入/输出不同 dtype），
    既有实现是 (canvas.astype(np.float32) - mean) / std，每帧分配 3 个 (256,256,3) float32 临时数组。
    乘加与「先减后除」只差浮点结合律（量级 1e-5，见 smoke_perf.normalize_probe 的 maxDev）。
    第二个 `+= bias` 是原地操作，不新增缓冲。
    """
    import numpy as np

    np.multiply(canvas.transpose(2, 0, 1), inv_b, out=out_row)
    out_row += bias_b
    return out_row


# RTMPose-Hand 的归一化常量（RGB 序）：与 hand_detect_two.POSE_MEAN / POSE_STD 同值，这里单独给一份
# 缺省值，串行/批量两条路径就不必各自维护系数（hand_detect_two 反向依赖本模块）。
POSE_MEAN_DEFAULT = (123.675, 116.28, 103.53)
POSE_STD_DEFAULT = (58.395, 57.12, 57.375)


def pose_nchw(canvas, out=None, mean=None, std=None):
    """HWC uint8 画布 → (1,3,256,256) float32 输入张量（out 给定则写进 out[0]，零分配复用）。

    这是本项目实测最快且与 PIL 基线逐点一致的归一化实现：一次「乘 1/std + 加 -mean/std」写进目标
    缓冲（canvas_to_nchw），没有 astype/sub/div/ascontiguousarray 四个中间数组。
    cv2.dnn.blobFromImage(s) 也做过完整对照（py/smoke_perf.py 的 blob_ablation / pre_batch_ab）：数值
    与这里逐元素相同（tensorMaxDev=0.0、21 点偏差 0.00px），但两张 crop 的完整预处理反而慢 0.78ms/帧
    （convertTo/subtract/multiply/split 各一遍 + 每次新分配 1.6MB），所以融合优化只保留本函数，
    blobFromImage 不参与现网路径。
    """
    import numpy as np

    inv_b, bias_b = norm_coeffs(mean if mean is not None else POSE_MEAN_DEFAULT,
                                std if std is not None else POSE_STD_DEFAULT)
    buf = out if out is not None else np.empty((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32)
    canvas_to_nchw(canvas, buf[0], inv_b, bias_b)
    return buf


def decode_kps_batch(outs, tfs):
    """SimCC 批量解码：一次 argmax 解出所有样本，返回 (B,21,3) 的 float32。

    tfs 是与 outs 第 0 维逐行对应的 letterbox 变换参数（{scale,padX,padY}）。向量化口径与
    _decode_kps 完全一致：argmax/SPLIT → 减 pad → 除 scale；分数取 min(max_x, max_y)。
    B=1 时与旧实现逐位相同；试过旧实现只取 arr[0]，喂 B=2 会把第 2 只手静默丢掉。
    """
    import numpy as np

    xs = ys = None
    for out in outs:
        arr = np.asarray(out)
        if arr.ndim != 3:
            continue
        if xs is None:
            xs = arr
        elif ys is None:
            ys = arr
    if xs is None or ys is None:
        raise RuntimeError("unexpected onnx outputs: " + str([np.asarray(o).shape for o in outs]))
    tfs = list(tfs)
    b = int(min(len(tfs), xs.shape[0], ys.shape[0]))
    if b <= 0:
        raise ValueError("decode_kps_batch 需要至少 1 个样本，收到 tfs=%d" % len(tfs))
    ix = np.argmax(xs[:b], axis=2).astype(np.float32)
    iy = np.argmax(ys[:b], axis=2).astype(np.float32)
    sx = np.asarray([float(t["scale"]) for t in tfs[:b]], dtype=np.float32)
    px = np.asarray([float(t["padX"]) for t in tfs[:b]], dtype=np.float32)
    py = np.asarray([float(t["padY"]) for t in tfs[:b]], dtype=np.float32)
    kps = np.empty((b, int(xs.shape[1]), 3), dtype=np.float32)
    kps[:, :, 0] = (ix / SPLIT - px[:, None]) / sx[:, None]
    kps[:, :, 1] = (iy / SPLIT - py[:, None]) / sx[:, None]
    kps[:, :, 2] = np.minimum(xs[:b].max(axis=2), ys[:b].max(axis=2))   # 官方 get_simcc_maximum
    return kps


def _decode_kps(outs, tf):
    """SimCC 解码到「输入画布对应原图像素」：argmax / SPLIT，分数取 min(max_x, max_y)。"""
    return decode_kps_batch(outs, [tf])[0]


def run_onnx(img_rgb, model_path):
    """整帧推理（单次前向，无翻转 TTA）。"""
    import numpy as np
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    sess = ort.InferenceSession(model_path, sess_opts, providers=providers)
    inp = sess.get_inputs()[0]
    is_uint8 = "uint8" in inp.type
    shape = list(inp.shape)
    nhwc = len(shape) == 4 and shape[-1] == 3
    meta = {}

    def infer(rgb):
        canvas, tf = letterbox(rgb)
        meta["transform"] = tf
        feed = canvas.astype("float32")
        if is_uint8:
            feed = feed.astype("uint8")
        else:
            feed = (feed - np.array([123.675, 116.28, 103.53], dtype="float32")) / \
                   np.array([58.395, 57.12, 57.375], dtype="float32")
        tensor = feed[None, ...] if nhwc else np.transpose(feed, (2, 0, 1))[None, ...]
        outs = sess.run(None, {inp.name: tensor})
        meta["outputs"] = [list(np.asarray(o).shape) for o in outs]
        return _decode_kps(outs, tf)

    merged = infer(img_rgb)
    kps = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 4)] for p in merged]
    meta.update({"source": "onnx", "onnx": os.path.basename(model_path),
                 "inputType": inp.type, "inputName": inp.name,
                 "providers": sess.get_providers()})
    return kps, meta


def di_rgb_to_bgr(img_rgb):
    """PIL 读出的 RGB uint8 图 → rtmlib / OpenCV 期望的 BGR（通道序 0=B 1=G 2=R）。

    cv2 可用就走 cvtColor（与 rtmlib 内部同一实现），否则用等价的切片反转；
    灰度图按三通道复制，避免把 (H,W) 数组当 (H,W,3) 误当 BGR1 通道图送进模型。
    """
    import numpy as np

    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("期望 HxWx3 图像，收到 shape %s" % (list(arr.shape),))
    try:
        import cv2
    except ImportError:
        return np.ascontiguousarray(arr[:, :, :3][:, :, ::-1])
    return cv2.cvtColor(np.ascontiguousarray(arr[:, :, :3]), cv2.COLOR_RGB2BGR)


def run_rtmlib(img_bgr):
    from rtmlib import RTMPose  # type: ignore

    model = RTMPose(model="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                          "onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
                    model_input_size=(INPUT_SIZE, INPUT_SIZE))
    kps_all, scores_all = model(img_bgr)
    kps = []
    if len(kps_all):
        for pt, sc in zip(kps_all[0], scores_all[0]):
            kps.append([round(float(pt[0]), 2), round(float(pt[1]), 2), round(float(sc), 4)])
    return kps, {"source": "rtmlib", "providers": model.session.get_providers()
                 if hasattr(model, "session") else []}


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def kps_scores(kps):
    """21 点分数列 → fold.FoldClassifier.states(kps_score=...) 的输入；缺点时按 1.0 兜底。

    kps 可以是 (21,3) 的 numpy 数组或 [[x, y, score], ...]；分数在第 3 列（与解码口径一致）。
    """
    out = []
    for point in kps:
        seq = list(point)
        out.append(float(seq[2]) if len(seq) >= 3 else 1.0)
    return out


def _angle(a, b, c):
    """顶点 b 处的外张角（度）。"""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def compute_metrics(kps):
    palm = _dist(kps[WRIST], kps[MCP["middle"]])
    out = {"palmScalePx": round(palm, 2), "fingers": {}}
    if palm < 1e-6:
        return out
    for name in MCP:
        mcp, pip, dip, tip = kps[MCP[name]], kps[PIP[name]], kps[DIP[name]], kps[TIP[name]]
        spread = (_angle(mcp, pip, dip) + _angle(pip, dip, tip)) / 260.0
        bone = (_dist(mcp, pip) + _dist(pip, dip) + _dist(dip, tip)) / palm
        out["fingers"][name] = {
            "pipDipSpreadOver260": round(spread, 4),
            "tipToWristOverPalm": round(_dist(tip, kps[WRIST]) / palm, 4),
            "bonesOverPalm": round(bone, 4),
        }
    out["thumb"] = {
        "ipSpreadOver150": round(_angle(kps[THUMB_MCP], kps[THUMB_IP], kps[THUMB_TIP]) / 150.0, 4),
        "tipToIndexMcpOverPalm": round(_dist(kps[THUMB_TIP], kps[MCP["index"]]) / palm, 4),
    }
    return out


# —— 解剖学闸门：**分档硬地板** + 弱证据 ——
# 硬条件只有三条（GATE_HARD_RULES）：kpsScoreMean ≥ 分档硬地板（见下）、
# 21 点全部落在画面内并留 5% 余量、bbox 面积占比在 [min_area_ratio, max_area_ratio]。
# 分档硬地板（gate_floor，config 新键）：来源 source="spawn"（新候选 / 新 track，无时序先验）用
# kps_mean_min_spawn 0.30；source="track"（已有 track 的逐帧更新，前面若干帧都过闸、KF 观测连续）用
# kps_mean_min_track 0.20。依据：握拳/运动模糊造成的局部退化会让 21 点 SimCC 分数掉到 0.25~0.32，
# 但 track 更新自带时序先验，低分不等于幻觉；新 spawn 没有先验，低分与幻觉手不可区分，必须严格。
# 实测（.dev/smoke_fastmotion_report.json）：握拳图 spawn 档 0.319/0.253/0.259（模糊与偏暗档被 0.30 拒掉），
# track 档 0.20 地板下三档全部过闸并输出 21 点。
# 其余全部是**弱证据**（GATE_WEAK_RULES）：bboxScore 与两条几何比值 chainOverPalm / tipSpreadOverPalm
# 只在低置信（kpsScoreMean < GATE_WEAK_GEO_SCORE 0.45）时才参与否决，高置信手一律不看它们。
# 为什么把 bboxScore 从硬否决里摘掉：真机 27 次 drop 的原因串是「bboxScore 0.1151/0.1244/0.1047 < 0.48;
# kpsScoreMin 0.0」，握拳/运动模糊时 21 点 SimCC 分数本来就会掉，用 0.48 当硬门槛等于要求「手必须张开
# 且不动」。注意 bboxScore 与 kpsScoreMean 在本模型里是**同一个数**（无 bbox head，框级置信度就是 21 点
# 峰值均值），所以软/硬的差别只体现在「0.25 弱证据 vs 0.30 硬地板」这条窄带里，真正决定去留的是硬地板。
GATE_MIN_SCORE_DEFAULT = 0.485    # 只作 info 记录（config.detect_min_score），不再是否决条件
GATE_KPS_MIN_DEFAULT = 0.3        # 只作 info 记录（config.kps_min_score），不再是否决条件
GATE_STRONG = 0.3
GATE_KPS_MEAN_MIN = 0.30         # spawn 档（新候选/新 track）硬地板缺省值；实际取值 geom["kps_mean_min_spawn"]
GATE_KPS_MEAN_MIN_TRACK = 0.20   # track 档（已有 track 逐帧更新）硬地板缺省值；实际取值 geom["kps_mean_min_track"]
GATE_SOURCES = ("spawn", "track")   # gate_verdict 的 source 闭集；非法值一律按最严格的 spawn 处理
# 硬条件：21 点必须落在画面内，边上留 5% 画面尺寸的越界容差（贴边/半只手出画是真实现象，
# .dev/fixtures/hand_two_edges_1280x720.png 的双手就压着边框）；越出容差的点只可能来自幻觉手。
GATE_FRAME_MARGIN = 0.05
GATE_WEAK_GEO_SCORE = 0.45       # kpsScoreMean 低于它，弱证据（bboxScore/几何比值）才参与否决
GATE_WEAK_CHAIN_RANGE = (0.25, 1.60)   # 弱证据：中指链长 / 掌尺度
GATE_WEAK_TIP_SPREAD = 0.25            # 弱证据缺省：指尖最大间距 / 掌尺度（config.min_tip_spread 覆盖它）
GATE_WEAK_BBOX_SCORE = 0.25            # 弱证据：bboxScore 下限（原 0.48 硬否决已废，见上方注释）
# 几何 / 弱手阈值改为 py/config.json 驱动（缺省值 = 原常量）：
#   min_area_ratio 0.005 / max_area_ratio 0.60：真手 6.46%(33) ~ 34.53%(1402)，空场景帧 2.25%，
#     sunglasses 0.0%（21 点共线成一条竖线、宽度 0）→ 下限只用于挡退化框，不抬高。
#   weak_min_score 0.30：空场景两次各 45 帧里，几何合格帧的 bboxScore 上限 0.2421 / 0.182
#     （全帧上限 0.3039 那帧几何不过，被硬闸门挡掉），真手裁剪 0.3778 / 正样本 0.5082 → 0.30 落在这段空档。
#     **它已不再是硬地板本身**：硬地板由下面两个按来源分档的键决定，本键只在缺键时作 spawn 档回落别名。
#   kps_mean_min_spawn 0.30 / kps_mean_min_track 0.20：见文件头「分档硬地板」注释与 gate_floor。
#   min_tip_spread 0.25：**弱证据分支真正读这个键**（gate_rules 用 g["min_tip_spread"]，不再是硬编码）。
#     值由旧口径 0.45 改为 0.25：0.45 是「几何比值当硬门槛」时代的遗留，实测正样本张开手 0.8996、
#     平面内握拳 0.4408、透视握拳 0.5457，0.45 会把两种握拳当幻觉手误杀；现在它只在
#     kpsScoreMean < GATE_WEAK_GEO_SCORE(0.45) 的低置信分支参与否决，0.25 才是这条分支的实测口径。
GATE_GEOM_DEFAULT = {"min_area_ratio": 0.005, "max_area_ratio": 0.60,
                     "min_tip_spread": GATE_WEAK_TIP_SPREAD, "weak_min_score": 0.30,
                     "kps_mean_min_spawn": GATE_KPS_MEAN_MIN,
                     "kps_mean_min_track": GATE_KPS_MEAN_MIN_TRACK}
# 规则分档（gate_rules 的 kind）：hard = 硬否决（唯一一组）；weak = 弱证据（低置信才否决）；
# info = 只记录不否决（检测器的框级分数门槛在这里已经不参与去留，但保留以便与旧报告对齐）。
GATE_HARD_RULES = ("kpsScoreMean", "kpsOutsideFrame", "areaOverFrame")
GATE_WEAK_RULES = ("bboxScore", "chainOverPalm", "tipSpreadOverPalm")
GATE_SOFT_RULES = ("kpsScoreMin",)               # 旧称「软闸门」，现在只作 info
GATE_RULE_NAMES = ("bboxScore", "kpsScoreMin", "kpsScoreMean", "kpsOutsideFrame",
                   "areaOverFrame", "chainOverPalm", "tipSpreadOverPalm")
GATE_GEOM_KEYS = tuple(GATE_GEOM_DEFAULT)
_GATE_GEOM = None        # 最近一次 gate_config 结果（只读引用兼容）
_GATE_GEOM_CACHE = {}    # (配置文件绝对路径, mtime_ns, 覆盖值元组) -> geom
_GATE_OVERRIDES = None   # 进程级显式覆盖：DemoApp(cfg) 构造时写入，供不 thread 参数的调用点用


def gate_metrics(kps, frame_w, frame_h):
    """手框置信度 + 解剖学比值 + 画面内余量；纯数学，不碰会话。kps 为 (21,3) 序列。"""
    pts = [(float(p[0]), float(p[1])) for p in kps]
    scores = [float(p[2]) for p in kps]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = [min(xs), min(ys), max(xs), max(ys)]
    palm = _dist(pts[WRIST], pts[MCP["middle"]])
    chain = (_dist(pts[MCP["middle"]], pts[PIP["middle"]])
             + _dist(pts[PIP["middle"]], pts[DIP["middle"]])
             + _dist(pts[DIP["middle"]], pts[TIP["middle"]]))
    tips = [pts[THUMB_TIP], pts[TIP["index"]], pts[TIP["middle"]],
            pts[TIP["ring"]], pts[TIP["pinky"]]]
    spread = max((_dist(a, b) for i, a in enumerate(tips) for b in tips[i + 1:]), default=0.0)
    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    frame_area = float(max(1, int(frame_w) * int(frame_h)))
    mx, my = GATE_FRAME_MARGIN * float(frame_w), GATE_FRAME_MARGIN * float(frame_h)
    out_margin = [i for i, (x, y) in enumerate(pts)
                  if x < -mx or x > float(frame_w) + mx or y < -my or y > float(frame_h) + my]
    out = {"bbox": [round(v, 2) for v in bbox],
           "bboxScore": round(sum(scores) / len(scores), 4),
           "kpsScoreMean": round(sum(scores) / len(scores), 4),
           "kpsScoreMin": round(min(scores), 4),
           "strongCount": int(sum(1 for s in scores if s >= GATE_STRONG)),
           "palmSpanPx": round(palm, 2), "chainPx": round(chain, 2),
           "tipSpreadPx": round(spread, 2), "areaOverFrame": round(area / frame_area, 6),
           "frameMarginFrac": GATE_FRAME_MARGIN,
           "frameMarginPx": [round(mx, 2), round(my, 2)],
           "kpsInsideMargin": not out_margin,
           "kpsOutMarginIdx": out_margin}
    out["chainOverPalm"] = round(chain / palm, 4) if palm > 1e-6 else 0.0
    out["tipSpreadOverPalm"] = round(spread / palm, 4) if palm > 1e-6 else 0.0
    return out


def gate_floor(geom, source="spawn"):
    """kpsScoreMean 硬地板按来源分档：返回 (生效来源, 地板值)。

    source="track"（已有 track 的逐帧更新）取 geom["kps_mean_min_track"]（config 0.20）；
    source="spawn"（新候选 / 新 track，无时序先验）取 geom["kps_mean_min_spawn"]（config 0.30）。
    非法/缺省 source 一律按最严格的 spawn；两个键都缺时回落 geom["weak_min_score"]（旧口径 0.30）。
    """
    src = source if source in GATE_SOURCES else "spawn"
    key = "kps_mean_min_track" if src == "track" else "kps_mean_min_spawn"
    try:
        return src, float(geom[key])
    except (KeyError, TypeError, ValueError):
        return src, float(geom.get("weak_min_score", GATE_KPS_MEAN_MIN))


def gate_rules(m, min_score, kps_min, geom=None, overrides=None, source="spawn"):
    """逐条规则求值：返回 [{"rule", "kind", "detail"}]，kind ∈ hard / weak / info。

    硬条件只有三条（GATE_HARD_RULES）：kpsScoreMean ≥ gate_floor(geom, source)（track 档 0.20 / spawn 档
    0.30）、21 点在画内（5% 余量）、面积占比区间。后两条不随来源变化（不许放宽）。弱证据三条
    （GATE_WEAK_RULES：bboxScore / chainOverPalm / tipSpreadOverPalm）只在
    kpsScoreMean < GATE_WEAK_GEO_SCORE(0.45) 时参与否决。kpsScoreMin 只作 info 记录，不再否决
    （真机握拳/模糊时单点分数会掉到 0.0，拿它否决等于拒绝一切非张开手）。
    每条否决都带具体规则名（GATE_RULE_NAMES 之一），便于排障时按规则定位。
    """
    g = geom or gate_config(overrides=overrides)
    src, kps_mean_min = gate_floor(g, source)
    hits = []

    def hit(rule, kind, detail):
        hits.append({"rule": rule, "kind": kind, "detail": detail})

    low_conf = m["kpsScoreMean"] < GATE_WEAK_GEO_SCORE
    if m["kpsScoreMean"] < kps_mean_min:
        hit("kpsScoreMean", "hard",
            "kpsScoreMean %.4f < %.2f（source=%s 档硬地板）"
            % (m["kpsScoreMean"], kps_mean_min, src))
    if not m.get("kpsInsideMargin", True):
        mx, my = (m.get("frameMarginPx") or [0.0, 0.0])[:2]
        hit("kpsOutsideFrame", "hard",
            "kpsOutsideFrame %d/21 点越出画面 %.0f%% 容差（x 容差 %.1fpx、y 容差 %.1fpx）"
            % (len(m.get("kpsOutMarginIdx") or []), GATE_FRAME_MARGIN * 100.0, mx, my))
    am, ax = float(g["min_area_ratio"]), float(g["max_area_ratio"])
    if not am <= m["areaOverFrame"] <= ax:
        hit("areaOverFrame", "hard",
            "areaOverFrame %.6f not in [%.3f,%.2f]" % (m["areaOverFrame"], am, ax))
    if low_conf:                                     # 弱证据：只有低置信手才看
        # bboxScore 与本模型里的 kpsScoreMean 是**同一个数**（无 bbox head），所以这条弱证据的实际效果
        # 是给低置信手再压一道地板。它必须跟随生效地板，否则 track 档的 0.20 会被它悄悄顶回 0.25
        # （握拳 blur/dark 实测 0.2056~0.2329 全死在这一条上，硬地板其实已经放行了）。
        bbox_min = min(GATE_WEAK_BBOX_SCORE, kps_mean_min)
        if m["bboxScore"] < bbox_min:
            hit("bboxScore", "weak",
                "bboxScore %.4f < %.2f（低置信 %.4f < %.2f 才否决；min(%.2f, %s 地板 %.2f)）"
                % (m["bboxScore"], bbox_min, m["kpsScoreMean"], GATE_WEAK_GEO_SCORE,
                   GATE_WEAK_BBOX_SCORE, src, kps_mean_min))
        lo, hi = GATE_WEAK_CHAIN_RANGE
        if not lo <= m["chainOverPalm"] <= hi:
            hit("chainOverPalm", "weak",
                "chainOverPalm %.4f not in [%.2f,%.2f]（低置信 %.4f < %.2f 才否决）"
                % (m["chainOverPalm"], lo, hi, m["kpsScoreMean"], GATE_WEAK_GEO_SCORE))
        if m["tipSpreadOverPalm"] < float(g["min_tip_spread"]):
            hit("tipSpreadOverPalm", "weak",
                "tipSpreadOverPalm %.4f < %.2f（低置信 %.4f < %.2f 才否决）"
                % (m["tipSpreadOverPalm"], float(g["min_tip_spread"]),
                   m["kpsScoreMean"], GATE_WEAK_GEO_SCORE))
    if m["bboxScore"] < float(min_score) or m["kpsScoreMin"] < float(kps_min):
        hit("kpsScoreMin", "info",
            "info: bboxScore %.4f / kpsScoreMin %.4f 低于检测器口径 %.3f/%.2f（不再否决）"
            % (m["bboxScore"], m["kpsScoreMin"], float(min_score), float(kps_min)))
    return hits


def gate_reasons(m, min_score, kps_min, geom=None, overrides=None, source="spawn"):
    """返回否决条件（hard + weak）的文本列表；空列表 = 通过。info 规则不进这里。"""
    return [h["detail"] for h in gate_rules(m, min_score, kps_min, geom, overrides, source)
            if h["kind"] in ("hard", "weak")]


def gate_overrides_norm(overrides):
    """把显式覆盖规整成 {key: float}：只认 GATE_GEOM_KEYS，None/非数值/NaN 一律丢弃。"""
    out = {}
    if not isinstance(overrides, dict):
        return out
    for key in GATE_GEOM_KEYS:
        if key not in overrides:
            continue
        try:
            value = float(overrides[key])
        except (TypeError, ValueError):
            continue
        if value == value:
            out[key] = value
    return out


def gate_overrides_set(overrides=None):
    """设置进程级显式覆盖（None/空 = 清空并回到纯文件语义），返回生效中的覆盖。"""
    global _GATE_OVERRIDES
    _GATE_OVERRIDES = gate_overrides_norm(overrides) or None
    return dict(_GATE_OVERRIDES or {})


def gate_overrides_get():
    return dict(_GATE_OVERRIDES or {})


def gate_config(config_path=None, overrides=None):
    """几何/弱手阈值：GATE_GEOM_DEFAULT ← py/config.json ← 进程级覆盖 ← 本次 overrides（后者优先）。

    缓存 key = 配置文件绝对路径 + mtime_ns + 覆盖值元组，所以文件改了或换了 overrides 都不会吃到
    陈旧值；不传 overrides 且进程级覆盖为空时，语义与旧的「进程内只读一次」完全一致。
    """
    global _GATE_GEOM
    path = os.path.abspath(config_path or os.path.join(ROOT, "py", "config.json"))
    over = gate_overrides_norm(_GATE_OVERRIDES)
    over.update(gate_overrides_norm(overrides))
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = None
    key = (path, mtime, tuple(sorted(over.items())))
    cached = _GATE_GEOM_CACHE.get(key)
    if cached is not None:
        _GATE_GEOM = cached
        return dict(cached)
    geom = dict(GATE_GEOM_DEFAULT)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            for name in geom:
                if name in raw:
                    geom[name] = float(raw[name])
    except (OSError, ValueError, TypeError):
        pass
    geom.update(over)
    _GATE_GEOM_CACHE[key] = geom
    _GATE_GEOM = geom
    return dict(geom)


def gate_verdict(m, min_score, kps_min, geom=None, overrides=None, source="spawn"):
    """分档硬地板的闸门：任一 hard 规则失败、或低置信时任一 weak 证据失败 → 丢弃；否则保留。

    source 二选一（缺省 spawn = 旧语义）："spawn" 新候选/新 track 用 kps_mean_min_spawn(0.30)，
    "track" 已有 track 的逐帧更新用 kps_mean_min_track(0.20)，依据见 gate_floor。
    返回 {"bad", "soft", "hard", "weak", "drop", "rules", "softRules", "hardRules", "weakRules",
    "source", "kpsMeanMin"}：drop 只由 hard ∪ weak 决定（info 规则不影响去留）；bad = hard + weak 的
    文本列表（排障用）；source/kpsMeanMin 是本次实际生效的来源与地板，随 rec 落进诊断。
    rules 系列是**规则名**列表，按 hard（硬否决）/ weak（弱证据，仅低置信手参与）/ soft（info）分类。
    weak 布尔是「低置信但过闸门」的档位标记，不再表示保留为弱手——去留只看 drop。
    """
    g = geom or gate_config(overrides=overrides)
    src, floor = gate_floor(g, source)
    hits = gate_rules(m, min_score, kps_min, g, source=src)
    hard_hits = [h for h in hits if h["kind"] == "hard"]
    weak_hits = [h for h in hits if h["kind"] == "weak"]
    info_hits = [h for h in hits if h["kind"] == "info"]
    veto = hard_hits + weak_hits
    verdict = {"bad": [h["detail"] for h in veto],
               "soft": [h["detail"] for h in info_hits],
               "hard": [h["detail"] for h in hard_hits],
               "rules": [h["rule"] for h in veto],
               "softRules": [h["rule"] for h in info_hits],
               "hardRules": [h["rule"] for h in hard_hits],
               "weakRules": [h["rule"] for h in weak_hits],
               "source": src, "kpsMeanMin": floor,
               "weak": False, "drop": bool(veto)}
    verdict["weak"] = (not veto) and m["kpsScoreMean"] < GATE_WEAK_GEO_SCORE
    return verdict


def gate_thresholds(config_path=None):
    """从 py/config.json 读 detect_min_score / kps_min_score，缺省回落到常量。"""
    target = config_path or os.path.join(ROOT, "py", "config.json")
    min_score, kps_min = GATE_MIN_SCORE_DEFAULT, GATE_KPS_MIN_DEFAULT
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            min_score = float(raw.get("detect_min_score", min_score))
            kps_min = float(raw.get("kps_min_score", kps_min))
    except (OSError, ValueError, TypeError):
        pass
    return min_score, kps_min


def main():
    t0 = time.time()
    img_path = sys.argv[1] if len(sys.argv) > 1 else IMG_DEFAULT
    result = {"ok": False, "model": None, "providers": [], "hands": 0, "ms": 0,
              "keypoints": None, "download": {}, "image": img_path, "error": None,
              "scores": None, "gate": [], "thresholds": None, "weak": None}
    try:
        import numpy as np
        from PIL import Image

        if not os.path.isfile(img_path):
            raise RuntimeError("image missing: " + img_path)
        with Image.open(img_path) as pil:
            img = np.asarray(pil.convert("RGB"))
        if img is None or img.size == 0:
            raise RuntimeError("image decode failed")
        result["imageSize"] = [int(img.shape[1]), int(img.shape[0])]
        result["imageLoader"] = "PIL"
        try:
            import onnxruntime as ort
            result["providers"] = list(ort.get_available_providers())
        except Exception:  # noqa: BLE001
            result["providers"] = []

        try:
            # PIL 读的是 RGB，rtmlib/OpenCV 吃 BGR：这里必须先换色域再喂（旧版直接传 RGB → 通道错序）
            kps, meta = run_rtmlib(di_rgb_to_bgr(img))
        except Exception as exc:  # noqa: BLE001 - rtmlib 缺失/失败即降级到 ONNX
            result["rtmlibError"] = type(exc).__name__ + ": " + str(exc)[:200]
            result["download"] = ensure_model()
            kps, meta = run_onnx(img, result["download"]["onnx"])
        result["model"] = meta.get("onnx") or meta.get("source")
        result["run"] = meta
        if meta.get("providers"):
            result["providers"] = meta["providers"]

        min_score, kps_min = gate_thresholds()
        geom = gate_config()
        gm = gate_metrics(kps, img.shape[1], img.shape[0])
        verdict = gate_verdict(gm, min_score, kps_min, geom)
        strong = [k for k in kps if k[2] >= GATE_STRONG]
        result["thresholds"] = {"detect_min_score": min_score, "kps_min_score": kps_min,
                                "geom": geom}
        result["scores"] = {k: gm[k] for k in ("bboxScore", "kpsScoreMean", "kpsScoreMin",
                                              "bbox", "palmSpanPx", "chainOverPalm",
                                              "tipSpreadOverPalm", "areaOverFrame")}
        result["gate"] = verdict["bad"]
        result["weak"] = verdict["weak"]
        result["hands"] = 1 if (len(strong) >= 5 and not verdict["drop"]) else 0
        result["keypoints"] = kps
        if result["hands"]:
            result["metrics"] = compute_metrics(kps)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        result["error"] = type(exc).__name__ + ": " + str(exc)[:400]
        result["traceback"] = traceback.format_exc()[-1500:]
    result["ms"] = int((time.time() - t0) * 1000)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
