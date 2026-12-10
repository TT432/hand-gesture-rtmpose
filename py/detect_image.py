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
SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
DIRECT_ZIP = ("rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip")
INPUT_SIZE = 256
SPLIT = 2.0
# 官方 bbox_xyxy2cs / top_down 约定：检测框按原样使用（外扩 1.0 = 不额外放大）。
BBOX_EXPAND = 1.0
FLIP_TTA_DEFAULT = True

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


def ensure_model():
    """在官方 onnx_sdk 目录里挑 hand5 的 RTMPose zip，下载并解压到 py/models/。"""
    info = {"indexUrl": SDK_INDEX, "http": None, "bytes": 0, "sha256": None, "zip": None,
            "onnx": None, "cached": False}
    os.makedirs(MODELS_DIR, exist_ok=True)
    existing = [f for f in os.listdir(MODELS_DIR) if f.endswith(".onnx")]
    if existing:
        info.update({"cached": True, "onnx": os.path.join(MODELS_DIR, existing[0])})
        return info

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
        target = os.path.join(MODELS_DIR, os.path.basename(name))
        with open(target, "wb") as fh:
            fh.write(zf.read(name))
    info["onnx"] = target
    return info


def letterbox(img_rgb):
    """纯 Pillow letterbox 到 INPUT_SIZE 正方形，返回 RGB uint8 画布与反变换参数。"""
    import numpy as np
    from PIL import Image

    h, w = img_rgb.shape[:2]
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.BILINEAR))
    pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized[:, :, :3]
    return canvas, {"scale": scale, "padX": int(pad_x), "padY": int(pad_y),
                    "resized": [int(nw), int(nh)], "orig": [int(w), int(h)],
                    "resize": "PIL.BILINEAR"}


def flip_tta_enabled(config_path=None):
    """读 py/config.json 的 flip_tta（缺省 True，与官方 hand5 config 的 flip_test=True 对齐）。"""
    target = config_path or os.path.join(ROOT, "py", "config.json")
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict) and "flip_tta" in raw:
            return bool(raw["flip_tta"])
    except (OSError, ValueError, TypeError):
        pass
    return FLIP_TTA_DEFAULT


def flip_map(kps, width):
    """水平翻转图上的 kps 映射回原坐标系：连续坐标 x -> width - x（y、分数不变）。"""
    import numpy as np

    arr = np.array(kps, dtype=np.float32, copy=True)
    arr[:, 0] = float(width) - arr[:, 0]
    return arr


def flip_merge(kps, kps_flip, width):
    """官方 flip_test 口径：翻转结果映射回原坐标系后坐标取平均、分数取 min。"""
    import numpy as np

    base = np.array(kps, dtype=np.float32, copy=True)
    back = flip_map(kps_flip, width)
    n = min(len(base), len(back))
    out = np.empty((n, 3), dtype=np.float32)
    out[:, 0] = (base[:n, 0] + back[:n, 0]) / 2.0
    out[:, 1] = (base[:n, 1] + back[:n, 1]) / 2.0
    out[:, 2] = np.minimum(base[:n, 2], back[:n, 2])
    return out


def detect_with_flip(img_rgb, infer, enabled=True):
    """同一输入推理两次（原图 + 水平翻转）再按官方口径合并，返回 (n, 3) 的 numpy kps。

    img_rgb 为 HxWx3 RGB 数组；infer(rgb) 必须返回**该图自身像素坐标系**下的 (n, 3) kps。
    enabled=False 退化成单次推理，行为与只有原图时逐字节相同。
    """
    import numpy as np

    base = infer(img_rgb)
    if not enabled:
        return np.array(base, dtype=np.float32, copy=True)
    width = int(np.asarray(img_rgb).shape[1])
    flipped = infer(np.ascontiguousarray(np.asarray(img_rgb)[:, ::-1]))
    return flip_merge(base, flipped, width)


def _decode_kps(outs, tf):
    """SimCC 解码到「输入画布对应原图像素」：argmax / SPLIT，分数取 min(max_x, max_y)。"""
    import numpy as np

    xs = ys = None
    for out in outs:
        arr = np.asarray(out)
        if arr.ndim != 3:
            continue
        if xs is None:
            xs = arr[0]
        elif ys is None:
            ys = arr[0]
    if xs is None or ys is None:
        raise RuntimeError("unexpected onnx outputs: " + str([np.asarray(o).shape for o in outs]))
    ix = np.argmax(xs, axis=1).astype(np.float32)
    iy = np.argmax(ys, axis=1).astype(np.float32)
    kps = np.empty((int(xs.shape[0]), 3), dtype=np.float32)
    kps[:, 0] = (ix / SPLIT - tf["padX"]) / tf["scale"]
    kps[:, 1] = (iy / SPLIT - tf["padY"]) / tf["scale"]
    kps[:, 2] = np.minimum(xs.max(axis=1), ys.max(axis=1))   # 官方 get_simcc_maximum
    return kps


def run_onnx(img_rgb, model_path, flip=None):
    """整帧推理；flip=None 时按 config.json 的 flip_tta（缺省 true）做水平翻转 TTA。"""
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

    tta = flip_tta_enabled() if flip is None else bool(flip)
    merged = detect_with_flip(img_rgb, infer, tta)
    kps = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 4)] for p in merged]
    meta.update({"source": "onnx", "onnx": os.path.basename(model_path),
                 "inputType": inp.type, "inputName": inp.name,
                 "providers": sess.get_providers(), "flipTTA": tta})
    return kps, meta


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


# —— 解剖学闸门：硬条件 + 几何比值（弱证据） ——
# 硬条件（必须满足）：kpsScoreMean ≥ 0.30、21 点全部落在画面内并留 5% 余量、bbox 面积占比在
# [min_area_ratio, max_area_ratio]。几何比值 chainOverPalm / tipSpreadOverPalm 降级为**弱证据**：只有
# 低置信（kpsScoreMean < GATE_WEAK_GEO_SCORE）时才参与否决，高置信手一律不看这两项。
# 设计依据：这套几何闸门原本用于「整帧喂 Top-Down 模型时事后识别幻觉手」；双手栈里 pose 只跑在检测器
# 给的框或 track 的框上，幻觉手来源消失，故比值不能再当硬门槛。
GATE_MIN_SCORE_DEFAULT = 0.5      # 框级置信度 = 21 点峰值均值（本模型无 bbox head）
GATE_KPS_MIN_DEFAULT = 0.35       # 单点最低峰值
GATE_STRONG = 0.3
GATE_KPS_MEAN_MIN = 0.30         # 硬条件：21 点峰值均值（同 hand_detect_two.GATE_KPS_MEAN）
# 硬条件：21 点必须落在画面内，边上留 5% 画面尺寸的越界容差（贴边/半只手出画是真实现象，
# .dev/fixtures/hand_two_edges_1280x720.png 的双手就压着边框）；越出容差的点只可能来自幻觉手。
GATE_FRAME_MARGIN = 0.05
GATE_WEAK_GEO_SCORE = 0.45       # 低于它才让几何比值参与否决
GATE_WEAK_CHAIN_RANGE = (0.25, 1.60)   # 弱证据：中指链长 / 掌尺度
GATE_WEAK_TIP_SPREAD = 0.25            # 弱证据：指尖最大间距 / 掌尺度
# 几何 / 弱手阈值改为 py/config.json 驱动（数值不改，缺省值 = 原常量）：
#   min_area_ratio 0.005 / max_area_ratio 0.60：真手 6.46%(33) ~ 34.53%(1402)，空场景帧 2.25%，
#     sunglasses 0.0%（21 点共线成一条竖线、宽度 0）→ 下限只用于挡退化框，不抬高。
#   weak_min_score 0.30：空场景两次各 45 帧里，几何合格帧的 bboxScore 上限 0.2421 / 0.182
#     （全帧上限 0.3039 那帧几何不过，被硬闸门挡掉），真手裁剪 0.3778 / 正样本 0.5082 → 0.30 落在这段空档。
#   min_tip_spread 0.45：仍保留在 config 里可读，但弱证据路径改用 GATE_WEAK_TIP_SPREAD(0.25)——
#     实测正样本张开手 0.8996、平面内握拳 0.4408、透视握拳 0.5457，0.45 会把两种握拳误杀。
GATE_GEOM_DEFAULT = {"min_area_ratio": 0.005, "max_area_ratio": 0.60,
                     "min_tip_spread": 0.45, "weak_min_score": 0.30}
GATE_SOFT_RULES = ("bboxScore", "kpsScoreMin")   # 只挡分数的软闸门；其余规则都是硬条件或弱证据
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


def gate_rules(m, min_score, kps_min, geom=None, overrides=None):
    """逐条规则求值：返回 [{"rule", "kind", "detail"}]，kind ∈ soft / hard / weak(几何弱证据)。

    每条否决都带具体规则名（GATE_RULE_NAMES 之一），便于排障时按规则定位。
    """
    g = geom or gate_config(overrides=overrides)
    hits = []

    def hit(rule, kind, detail):
        hits.append({"rule": rule, "kind": kind, "detail": detail})

    if m["bboxScore"] < float(min_score):
        hit("bboxScore", "soft", "bboxScore %.4f < %.2f" % (m["bboxScore"], float(min_score)))
    if m["kpsScoreMin"] < float(kps_min):
        hit("kpsScoreMin", "soft", "kpsScoreMin %.4f < %.2f" % (m["kpsScoreMin"], float(kps_min)))
    if m["kpsScoreMean"] < GATE_KPS_MEAN_MIN:
        hit("kpsScoreMean", "hard",
            "kpsScoreMean %.4f < %.2f" % (m["kpsScoreMean"], GATE_KPS_MEAN_MIN))
    if not m.get("kpsInsideMargin", True):
        mx, my = (m.get("frameMarginPx") or [0.0, 0.0])[:2]
        hit("kpsOutsideFrame", "hard",
            "kpsOutsideFrame %d/21 点越出画面 %.0f%% 容差（x 容差 %.1fpx、y 容差 %.1fpx）"
            % (len(m.get("kpsOutMarginIdx") or []), GATE_FRAME_MARGIN * 100.0, mx, my))
    am, ax = float(g["min_area_ratio"]), float(g["max_area_ratio"])
    if not am <= m["areaOverFrame"] <= ax:
        hit("areaOverFrame", "hard",
            "areaOverFrame %.6f not in [%.3f,%.2f]" % (m["areaOverFrame"], am, ax))
    if m["kpsScoreMean"] < GATE_WEAK_GEO_SCORE:      # 只有低置信手才看几何比值
        lo, hi = GATE_WEAK_CHAIN_RANGE
        if not lo <= m["chainOverPalm"] <= hi:
            hit("chainOverPalm", "weak",
                "chainOverPalm %.4f not in [%.2f,%.2f]（低置信 %.4f < %.2f 才否决）"
                % (m["chainOverPalm"], lo, hi, m["kpsScoreMean"], GATE_WEAK_GEO_SCORE))
        if m["tipSpreadOverPalm"] < GATE_WEAK_TIP_SPREAD:
            hit("tipSpreadOverPalm", "weak",
                "tipSpreadOverPalm %.4f < %.2f（低置信 %.4f < %.2f 才否决）"
                % (m["tipSpreadOverPalm"], GATE_WEAK_TIP_SPREAD,
                   m["kpsScoreMean"], GATE_WEAK_GEO_SCORE))
    return hits


def gate_reasons(m, min_score, kps_min, geom=None, overrides=None):
    """返回未通过条件的文本列表；空列表 = 通过。文本以规则名开头。"""
    return [h["detail"] for h in gate_rules(m, min_score, kps_min, geom, overrides)]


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


def gate_verdict(m, min_score, kps_min, geom=None, overrides=None):
    """分级闸门：硬条件（kpsScoreMean / 画面余量 / 面积）与低置信几何异常一律丢弃；
    仅分数不足（bboxScore / kpsScoreMin）但框级分数达 weak_min_score 的手保留为弱手。

    返回 {"bad", "soft", "hard", "weak", "drop", "rules", "softRules", "hardRules", "weakRules"}：
    bad/soft/hard 是与旧口径兼容的文本列表（文本以规则名开头），rules 系列是**规则名**列表，
    按 soft（只挡分数）/ hard（硬条件）/ weak（几何比值弱证据，仅低置信手参与）分类，便于排障。
    弱手要求没有任何硬条件或弱证据失败，因此不会与「几何异常」混淆。
    """
    g = geom or gate_config(overrides=overrides)
    hits = gate_rules(m, min_score, kps_min, g)
    bad = [h["detail"] for h in hits]
    soft = [h["detail"] for h in hits if h["kind"] == "soft"]
    hard = [h["detail"] for h in hits if h["kind"] == "hard"]
    weak_hits = [h for h in hits if h["kind"] == "weak"]
    verdict = {"bad": bad, "soft": soft, "hard": hard,
               "rules": [h["rule"] for h in hits],
               "softRules": [h["rule"] for h in hits if h["kind"] == "soft"],
               "hardRules": [h["rule"] for h in hits if h["kind"] == "hard"],
               "weakRules": [h["rule"] for h in weak_hits], "weak": False, "drop": False}
    if not hits:
        return verdict
    keep_weak = (bool(soft) and not hard and not weak_hits
                 and m["bboxScore"] >= float(g["weak_min_score"]))
    verdict["weak"] = bool(keep_weak)
    verdict["drop"] = not keep_weak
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
              "scores": None, "gate": [], "thresholds": None, "flipTTA": None, "weak": None}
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
            kps, meta = run_rtmlib(img)
        except Exception as exc:  # noqa: BLE001 - rtmlib 缺失/失败即降级到 ONNX
            result["rtmlibError"] = type(exc).__name__ + ": " + str(exc)[:200]
            result["download"] = ensure_model()
            kps, meta = run_onnx(img, result["download"]["onnx"])
        result["model"] = meta.get("onnx") or meta.get("source")
        result["run"] = meta
        result["flipTTA"] = meta.get("flipTTA")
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
