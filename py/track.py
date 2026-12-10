"""HandTracker：RTMPose-Hand 单会话手部 21 点推理，ROI 复用 + 整帧回退。

预处理/解码复用 py/detect_image.py 的纯数学实现（letterbox、SPLIT、INPUT_SIZE），
本模块只负责「会话只建一次、按 ROI 裁剪推理、坐标映射回整帧」。
后端由 config["backend"] 选择：cpu（onnxruntime，缺省）/ trt-fp32 / trt-fp16（py/trt_backend.TRTSession，
只在 .venv-trt 里可用）；两条路径共用同一套预处理、ROI、解码与闸门逻辑，初始化失败直接抛错不回落。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_image as di  # noqa: E402  letterbox / INPUT_SIZE / SPLIT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFERRED_MODEL = "end2end.onnx"
TRK_BACKENDS = ("cpu", "trt-fp32", "trt-fp16")   # cpu 走 onnxruntime，其余走 TRTSession
# 检测器 bbox 本身就是手部框：外扩 1.0（= 紧贴 bbox）会把关键点裁到边界外，闸门按分数丢弃后
# 每帧回退整帧（两路推理）。实测 1.0 → roi 命中 0/12、每帧 36.39ms；1.4 → 命中 11/12、16.55ms。
TRK_ROI_EXPAND = 1.4
TRK_ROI_KEEP_MARGIN = 0.08
TRK_MIN_KPS_SCORE = 0.3
TRK_STRONG_MIN = 5
TRK_MIN_ROI_PX = 48


def trk_check_backend(name):
    """取值校验：cpu / trt-fp32 / trt-fp16（大小写不敏感），其它抛 ValueError。"""
    value = str(name).strip().lower()
    if value not in TRK_BACKENDS:
        raise ValueError("backend 只支持 %s，收到 %r" % (" / ".join(TRK_BACKENDS), name))
    return value


def trk_config_backend(config_path=None):
    """读 py/config.json 的 backend（缺省 cpu），与 di.gate_thresholds 同款容错。"""
    target = config_path or os.path.join(ROOT, "py", "config.json")
    name = "cpu"
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict) and "backend" in raw:
            name = raw["backend"]
    except (OSError, ValueError, TypeError):
        pass
    return trk_check_backend(name)


def trk_open_trt(backend, dll_dir=None):
    """建 TRT 会话：engine 路径由 trt_backend.TRT_ENGINES 唯一决定；失败打一行原因后原样抛。"""
    from trt_backend import TRTSession, trt_engine_path

    path = trt_engine_path(backend)
    rel = os.path.relpath(path, ROOT)
    try:
        sess = TRTSession(rel, dll_dir=dll_dir)
    except Exception as exc:                       # noqa: BLE001 - 原文进 stderr 后不吞掉
        print("TensorRT 后端初始化失败（backend=%s，engine=%s）：%s: %s"
              % (backend, rel, type(exc).__name__, exc), file=sys.stderr, flush=True)
        raise
    return sess, [backend], path


def trk_find_model(model_dir="py/models"):
    """在 model_dir 里找 end2end.onnx，缺则退回目录内任意 .onnx。"""
    base = model_dir if os.path.isabs(model_dir) else os.path.join(ROOT, model_dir)
    if not os.path.isdir(base):
        raise FileNotFoundError("模型目录不存在: " + base)
    onnx = sorted(f for f in os.listdir(base) if f.lower().endswith(".onnx"))
    if not onnx:
        raise FileNotFoundError("模型目录内没有 .onnx: " + base)
    name = PREFERRED_MODEL if PREFERRED_MODEL in onnx else onnx[0]
    return os.path.join(base, name)


def trk_bbox(kps):
    """21 点的轴对齐框 (x0, y0, x1, y1)。"""
    xs, ys = kps[:, 0], kps[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def trk_expand(bbox, factor, width, height):
    """以框中心为基准外扩 factor 倍并夹进画面。"""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw = max(TRK_MIN_ROI_PX, (x1 - x0) * factor / 2.0)
    hh = max(TRK_MIN_ROI_PX, (y1 - y0) * factor / 2.0)
    return (max(0, int(cx - hw)), max(0, int(cy - hh)),
            min(width, int(cx + hw)), min(height, int(cy + hh)))


def trk_inside(bbox, roi, margin_ratio):
    """手框是否完整落在 ROI 内（留 margin 边距）：是则 ROI 原样复用，避免逐帧重算引起抖动。"""
    x0, y0, x1, y1 = (float(v) for v in roi)
    mx, my = (x1 - x0) * margin_ratio, (y1 - y0) * margin_ratio
    return (float(bbox[0]) >= x0 + mx and float(bbox[1]) >= y0 + my
            and float(bbox[2]) <= x1 - mx and float(bbox[3]) <= y1 - my)


def trk_strong(kps):
    return int((kps[:, 2] >= TRK_MIN_KPS_SCORE).sum())


class HandTracker:
    """detect(frame_bgr) -> [{"kps","kpsScore","bbox","score","bboxScore","kpsScoreMean","kpsScoreMin","weak"}]。

    kps 是 (21,3) 的 (x, y, score)，kpsScore 同一列分数的 21 元数组（显式透传给 fold.states）。
    分级闸门（见 py/detect_image.gate_verdict）：几何异常一律丢弃；仅分数不足但几何合格、
    且框级分数达 config.weak_min_score 的手保留并标 weak=True（折叠判定据此转 certain=False）。
    丢弃次数记在 self.dropped（0/1），失败原因字符串记在 self.gate_reasons。
    """

    def __init__(self, model_dir="py/models", providers=None, min_score=None, kps_min=None,
                 gate_enabled=True, flip_tta=None, backend=None):
        self.backend = trk_check_backend(trk_config_backend() if backend is None else backend)
        if self.backend == "cpu":       # 现状路径：onnxruntime（providers 过滤后回落 CPU）
            import onnxruntime as ort

            self.model_path = trk_find_model(model_dir)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            avail = ort.get_available_providers()
            want = list(providers or ["CPUExecutionProvider"])
            self.providers = [p for p in want if p in avail] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(self.model_path, opts, providers=self.providers)
            inp = self.session.get_inputs()[0]
            self.input_name, self.input_type = inp.name, inp.type
            self.input_shape = list(inp.shape)
        else:                           # TensorRT：同一 run()/get_inputs() 口径，失败直接抛
            self.session, self.providers, self.model_path = trk_open_trt(self.backend)
            self.input_name = self.session.input_name
            self.input_type = self.session.input_dtype
            self.input_shape = list(self.session.input_shape)
        self.is_uint8 = "uint8" in self.input_type
        dims = [d if isinstance(d, int) else 1 for d in self.input_shape]
        self.nhwc = len(dims) == 4 and dims[-1] == 3
        cfg_min, cfg_kps_min = di.gate_thresholds()
        self.min_score = float(cfg_min if min_score is None else min_score)
        self.kps_min = float(cfg_kps_min if kps_min is None else kps_min)
        self.gate_enabled = bool(gate_enabled)
        self.flip_tta = di.flip_tta_enabled() if flip_tta is None else bool(flip_tta)
        self.dropped = 0         # 本帧被闸门丢弃的手数（0/1）
        self.gate_reasons = []   # 最近一次丢弃未通过的条件
        self.weak = False        # 本帧保留的手是否为「几何合格但分数不足」的弱手
        self.roi = None          # 上一帧框外扩后的 (x0, y0, x1, y1)
        self.last_path = None    # "roi" | "full" | None
        self.infer_ms = 0.0
        self.infer_calls = 0     # 本帧实际推理路数（1=单路；2=ROI 失手后回退整帧）

    def _decode(self, outs, tf, off_x, off_y):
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
        n = int(xs.shape[0])
        ix = np.argmax(xs, axis=1).astype(np.float32)
        iy = np.argmax(ys, axis=1).astype(np.float32)
        # 官方 mmpose get_simcc_maximum：vals = min(max_x, max_y)
        scores = np.minimum(xs.max(axis=1), ys.max(axis=1))
        kps = np.empty((n, 3), dtype=np.float32)
        kps[:, 0] = (ix / di.SPLIT - tf["padX"]) / tf["scale"] + off_x
        kps[:, 1] = (iy / di.SPLIT - tf["padY"]) / tf["scale"] + off_y
        kps[:, 2] = scores
        return kps

    def _infer_rgb(self, rgb):
        """单次前向：RGB 数组 → 该图自身像素坐标系下的 (n,3) kps（不加裁剪偏移）。"""
        canvas, tf = di.letterbox(rgb)
        feed = canvas.astype("float32")
        if self.is_uint8:
            feed = feed.astype("uint8")
        else:
            feed = (feed - np.array([123.675, 116.28, 103.53], dtype="float32")) / \
                   np.array([58.395, 57.12, 57.375], dtype="float32")
        tensor = feed[None, ...] if self.nhwc else np.transpose(feed, (2, 0, 1))[None, ...]
        outs = self.session.run(None, {self.input_name: tensor})
        return self._decode(outs, tf, 0.0, 0.0)

    def _infer(self, crop_bgr, off_x, off_y):
        """原图 + 水平翻转两路推理（flip TTA）后映射回整帧坐标。"""
        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        kps = di.detect_with_flip(rgb, self._infer_rgb, self.flip_tta)
        kps = np.array(kps, dtype=np.float32, copy=True)
        kps[:, 0] += off_x
        kps[:, 1] += off_y
        return kps

    def detect(self, frame_bgr):
        """先裁上一帧框（按 TRK_ROI_EXPAND 外扩）推理，有效点不足则整帧重试；过闸才返回。"""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            raise ValueError("frame_bgr 为空")
        h, w = frame_bgr.shape[:2]
        plans = []
        if self.roi is not None:
            plans.append(("roi", self.roi))
        plans.append(("full", (0, 0, w, h)))
        self.dropped = 0
        self.gate_reasons = []
        self.weak = False
        self.infer_calls = 0
        for kind, (x0, y0, x1, y1) in plans:
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            t0 = time.perf_counter()
            kps = self._infer(frame_bgr[y0:y1, x0:x1], x0, y0)
            self.infer_ms = (time.perf_counter() - t0) * 1000.0
            self.infer_calls += 1
            if trk_strong(kps) < TRK_STRONG_MIN:
                continue
            bbox = trk_bbox(kps)
            gm = di.gate_metrics(kps, w, h)
            verdict = (di.gate_verdict(gm, self.min_score, self.kps_min) if self.gate_enabled
                       else {"bad": [], "weak": False, "drop": False})
            if verdict["drop"]:
                self.dropped = 1
                self.gate_reasons = verdict["bad"]
                self.roi = None          # 不放纵误检框继续喂 ROI
                self.last_path = None
                continue
            self.weak = bool(verdict["weak"])
            # 弱手不喂 ROI：避免「分数不足的框→放大→分数抬升」把误检自我强化成强手
            if kind == "full" or not trk_inside(bbox, self.roi, TRK_ROI_KEEP_MARGIN):
                if not self.weak:
                    self.roi = trk_expand(bbox, TRK_ROI_EXPAND, w, h)
            self.last_path = kind
            return [{
                "kps": kps,
                "kpsScore": di.kps_scores(kps),
                "bbox": bbox,
                "score": gm["kpsScoreMean"],
                "bboxScore": gm["bboxScore"],
                "kpsScoreMean": gm["kpsScoreMean"],
                "kpsScoreMin": gm["kpsScoreMin"],
                "weak": self.weak,
                "gate": gm,
            }]
        self.roi = None
        self.last_path = None
        return []
