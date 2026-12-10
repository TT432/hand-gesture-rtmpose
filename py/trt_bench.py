"""三路同口径对比：ORT-CPU（现状） / TRT-fp32 / TRT-fp16。

预处理与解码不复制任何参数：把 onnxruntime.InferenceSession 换成路由对象后调用
detect_image.run_onnx，letterbox / 归一化 / NCHW 转置 / SimCC 解码全部由 detect_image 自己跑，
路由对象只把「前向」换成别的后端。只计前向耗时（TRT 含 H2D/D2H，同步后停表），
WARMUP=2、RUNS=20；另报「预处理+前向+解码」端到端中位数。一致性以同进程 ORT-CPU 的
21 点像素坐标为基准。末行输出一行 JSON（probe 读末行）。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import detect_image as di  # noqa: E402
from trt_backend import TRTSession, trt_register_dll  # noqa: E402  与桌面栈共用同一份前向实现

ONNX = os.path.join(ROOT, "py", "models", "end2end.onnx")
ENGINES_DIR = os.path.join(ROOT, "py", "engines")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
RUNS, WARMUP = 20, 2

_DLL = trt_register_dll()   # 进程内 DLL 目录解析（trt_backend 持有句柄）；未命中时 dir=None


def _src():
    """当前文件行号，用于把失败定位到 文件:行号。"""
    try:
        return "py/trt_bench.py:%d" % sys._getframe(1).f_lineno
    except Exception:                                     # noqa: BLE001
        return "py/trt_bench.py:?"


def _fail(stage, exc, where=None):
    """失败记录：阶段 + 触发点 + 类型 + 原文 + traceback 尾部。"""
    import traceback

    text = str(exc)
    win = getattr(exc, "winerror", None)
    if win:
        text += " [winerror=%s]" % win
    lineno = None
    try:
        lineno = sys.exc_info()[2].tb_lineno
    except Exception:                                     # noqa: BLE001
        pass
    return {"stage": stage, "where": where or ("py/trt_bench.py:%s" % (lineno or "?")),
            "type": type(exc).__name__, "text": text[:1500],
            "traceback": traceback.format_exc()[-1200:]}


def stats_ms(times):
    s = sorted(times)
    return {"medianMs": round(statistics.median(s), 2),
            "p90Ms": round(s[max(0, int(round(0.9 * len(s))) - 1)], 2),
            "minMs": round(s[0], 2), "maxMs": round(s[-1], 2),
            "meanMs": round(statistics.fmean(s), 2), "runs": len(s)}

def bench(times_fn):
    for _ in range(WARMUP):
        times_fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        times_fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return stats_ms(times)

def judge(kps, w, h):
    """复用 detect_image 的闸门口径判定是否检出（与 detect_image.main 一致）。"""
    min_score, kps_min = di.gate_thresholds()
    gm = di.gate_metrics(kps, w, h)
    verdict = di.gate_verdict(gm, min_score, kps_min, di.gate_config())
    strong = sum(1 for k in kps if float(k[2]) >= di.GATE_STRONG)
    return 1 if (strong >= 5 and not verdict["drop"]) else 0

class Router:
    """顶替 ort.InferenceSession：把 run() 的前向转发给 forward，其余元信息透传真实会话。"""

    def __init__(self, real, forward):
        self._real, self._forward = real, forward
        self.last_feed = None
        self.last_outs = None

    def __call__(self, *args, **kwargs):
        return self

    def get_inputs(self):
        return self._real.get_inputs()

    def get_outputs(self):
        return self._real.get_outputs()

    def get_providers(self):
        return self._real.get_providers()

    def run(self, output_names, feed):
        self.last_feed = list(feed.values())[0]
        self.last_outs = self._forward(self.last_feed)
        return self.last_outs

def pipeline(img, routers):
    """跑一次 detect_image.run_onnx（不翻转）：预处理/前向/解码全走它的代码。"""
    import onnxruntime as ort

    router = routers["router"]
    orig = ort.InferenceSession
    ort.InferenceSession = router
    try:
        di.run_onnx(img, ONNX, flip=False)
    finally:
        ort.InferenceSession = orig
    return di._decode_kps(router.last_outs, di.letterbox(img)[1]), router.last_feed

class OrtCpu:
    tag = "ort_cpu"

    def __init__(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(ONNX, opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.providers = self.sess.get_providers()
        self.version = ort.__version__

    def forward(self, tensor):
        return self.sess.run(None, {self.inp.name: tensor})

ENGINES = (("trt_fp32", "end2end_fp32.engine"), ("trt_fp16", "end2end_fp16.engine"))

def dev_px(a, b):
    """21 点逐点欧氏偏差的最大值（px）+ 逐点偏差数组。"""
    import numpy as np

    d = np.linalg.norm(np.asarray(a)[:, :2] - np.asarray(b)[:, :2], axis=1)
    return float(np.max(d)), d

def order_ok(a, b):
    """顺序一致判据：ORT 第 i 点的最近邻必须是后端第 i 点（恒等置换），否则算错序。"""
    import numpy as np

    d = np.linalg.norm(np.asarray(a)[:, None, :2] - np.asarray(b)[None, :, :2], axis=2)
    perm = d.argmin(axis=1)
    return bool((perm == np.arange(len(perm))).all())

def samples(img):
    """tests/fixtures 只有 hand.png 一张图：内存里派生尺度/镜像，不落盘。"""
    import numpy as np
    from PIL import Image

    out = []
    h, w = img.shape[:2]
    for scale in (0.75, 1.0, 1.25):
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        arr = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
        out.append({"name": "scale_%.2f" % scale, "scale": scale, "mirror": False,
                    "size": [int(nw), int(nh)], "img": np.ascontiguousarray(arr)})
    out.append({"name": "mirror_1.00", "scale": 1.0, "mirror": True, "size": [int(w), int(h)],
                "img": np.ascontiguousarray(img[:, ::-1])})
    out.append({"name": "mirror_0.75", "scale": 0.75, "mirror": True,
                "size": list(out[0]["size"]), "img": np.ascontiguousarray(out[0]["img"][:, ::-1])})
    return out

def parity_multi(ort_cpu, backends, imgs, res):
    """逐样本：每路关键点最大偏差 px、是否检出、与 ORT-CPU 的 21 点顺序是否一致。"""
    rows = []
    for smp in imgs:
        img = smp["img"]
        w, h = int(img.shape[1]), int(img.shape[0])
        kps_by = {}
        for label, fwd in backends:
            kps_by[label], _ = pipeline(img, {"router": Router(ort_cpu.sess, fwd)})
        base = kps_by["ort_cpu"]
        row = {"sample": smp["name"], "scale": smp["scale"], "mirror": smp["mirror"],
               "size": smp["size"], "ort_cpu_hands": judge(base, w, h)}
        for label, _ in backends:
            if label == "ort_cpu":
                continue
            dev, _ = dev_px(base, kps_by[label])
            row[label] = {"maxErrPx": round(dev, 3), "hands": judge(kps_by[label], w, h),
                          "orderOk": order_ok(base, kps_by[label])}
        rows.append(row)
    res["parity_multi"] = rows
    worst = {}
    for row in rows:
        for label in ("trt_fp32", "trt_fp16"):
            if label in row:
                worst[label] = max(worst.get(label, 0.0), row[label]["maxErrPx"])
    res["parity_multi_max_err_px"] = {k: round(v, 3) for k, v in worst.items()}
    res["parity_multi_order_all_ok"] = bool(
        all(row.get(l, {}).get("orderOk", True) for row in rows
            for l in ("trt_fp32", "trt_fp16")))

def flip_tta_cost(ort_cpu, backends, img, res):
    """flip_tta=true 的成本：同一图两路前向（原图 + 水平镜像）的总耗时中位值。"""
    import numpy as np

    flip_img = np.ascontiguousarray(np.asarray(img)[:, ::-1])
    width = int(img.shape[1])
    cost = {"enabledInConfig": di.flip_tta_enabled(), "runs": RUNS, "warmup": WARMUP}
    for label, fwd in backends:
        routers = {"router": Router(ort_cpu.sess, fwd)}
        a, feed_a = pipeline(img, routers)
        b, feed_b = pipeline(flip_img, routers)
        merged = di.flip_merge(a, b, width)
        infer = lambda rgb, r=routers: pipeline(rgb, r)[0]      # noqa: E731 - 两路同口径
        cost[label] = {"twoForwardMs": bench(lambda f=fwd, x=feed_a, y=feed_b: (f(x), f(y))),
                       "singleForwardMs": bench(lambda f=fwd, x=feed_a: f(x))["medianMs"],
                       "e2eTwoPassMs": bench(lambda i=infer: di.detect_with_flip(img, i, True))["medianMs"],
                       "mergedHands": judge(merged, width, img.shape[0]),
                       "mirrorSelfDevPx": round(dev_px(a, di.flip_map(b, width))[0], 3)}
    res["flip_tta_cost"] = cost

def assemble(ort_cpu, res):
    """装配后端：ORT-CPU 必装；两个 engine 各自独立装配，缺一个不影响另一个。"""
    backends = [("ort_cpu", ort_cpu.forward)]
    res["_backends"] = {"ort_cpu": ort_cpu.forward}
    try:
        import tensorrt  # noqa: F401
    except BaseException as exc:                      # noqa: BLE001 - 原文回传
        res["errors"].append(_fail("import tensorrt", exc, _src()))
        return backends
    out_names = [o.name for o in ort_cpu.sess.get_outputs()]
    res["trt"] = None
    for label, fname in ENGINES:
        path = os.path.join(ENGINES_DIR, fname)
        where = _src()
        if not os.path.isfile(path):
            res["errors"].append("%s: engine 缺失 %s（先跑 py/trt_build.py）" % (label, fname))
            continue
        try:
            runner = TRTSession(path, out_names=out_names)
        except Exception as exc:                      # noqa: BLE001 - 单路失败不中断
            res.setdefault("trt_errors", []).append(_fail(label + ":load", exc, where))
            continue
        res["trt"] = runner.version
        res[label] = {"engineBytes": runner.engine_bytes,
                      "execApi": getattr(runner, "lastApi", None),
                      "ctxApi": getattr(runner, "ctx_api", None),
                      "io": [{k: i[k] for k in ("name", "shape", "dtype", "isInput")}
                             for i in runner.io]}
        backends.append((label, runner.forward))
        res["_backends"][label] = runner.forward
        res["_runners"][label] = runner
    return backends

def logits_delta(res, feed):
    """数值证伪：fp16 与 fp32 若走同一算力单元，输出应逐位相等（fp32 自比=0 作对照）。"""
    import numpy as np

    fw = res.get("_backends") or {}
    out = {}
    if "trt_fp32" not in fw or "trt_fp16" not in fw:
        return out

    def rel(x, y):
        d = max(float(np.max(np.abs(a - b))) for a, b in zip(x, y))
        s = max(float(np.max(np.abs(a))) for a in x) or 1.0
        return {"absMax": round(d, 6), "relMax": round(d / s, 9)}

    try:
        a1, a2 = fw["trt_fp32"](feed), fw["trt_fp32"](feed)
        b = fw["trt_fp16"](feed)
        out["trt_fp32_vs_self"] = rel(a1, a2)
        out["trt_fp16_vs_trt_fp32"] = rel(b, a1)
        if "ort_cpu" in fw:
            out["trt_fp32_vs_ort_cpu"] = rel(fw["ort_cpu"](feed), a1)
    except Exception as exc:                              # noqa: BLE001
        out["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    return out

def main():
    import numpy as np
    from PIL import Image

    t_all = time.perf_counter()
    res = {"ok": False, "runs": RUNS, "warmup": WARMUP, "image": "tests/fixtures/hand.png",
           "ort": None, "trt": None, "ort_providers": None, "flipTTA": None,
           "ort_cpu": None, "trt_fp32": None, "trt_fp16": None, "e2e_ms": {},
           "parity_max_err_px": None, "parity": {}, "parity_multi": [],
           "parity_multi_max_err_px": {}, "flip_tta_cost": None, "logitsDelta": {},
           "_backends": {}, "_runners": {}, "errors": [], "notes": []}
    try:
        with Image.open(IMG) as pil:
            img = np.asarray(pil.convert("RGB"))
        h, w = img.shape[:2]
        res["imageSize"] = [int(w), int(h)]
        res["flipTTA"] = di.flip_tta_enabled()
        res["notes"].append("config.flip_tta=%s；bench 的 forward 只计单次前向（TRT 含 H2D/D2H 后"
                            "cudaDeviceSynchronize 才停表），TTA 成本单列 flip_tta_cost"
                            % res["flipTTA"])
        res["notes"].append("dllDir=%s source=%s nvinfer=%s"
                            % (_DLL["dir"], _DLL["source"], ",".join(_DLL["nvinfer"]) or "-"))
        res["notes"].append("dllDirProbe=" + " | ".join(_DLL["tried"]))

        ort_cpu = OrtCpu()
        res["ort"] = ort_cpu.version
        res["ort_providers"] = ort_cpu.providers
        routers = {"router": Router(ort_cpu.sess, ort_cpu.forward)}
        base, feed = pipeline(img, routers)            # 一次完整管线拿到基准点与张量
        res["ort_cpu"] = bench(lambda: ort_cpu.forward(feed))
        res["parity"]["basis"] = "同进程 ort_cpu 的 21 点像素坐标"
        res["parity"]["ort_cpu_hands"] = judge(base, w, h)
        res["e2e_ms"]["ort_cpu"] = bench(lambda: pipeline(img, routers)[0])["medianMs"]

        backends = assemble(ort_cpu, res)
        for label, fwd in backends:
            if label == "ort_cpu":
                continue
            kps = pipeline(img, {"router": Router(ort_cpu.sess, fwd)})[0]
            dev, _ = dev_px(base, kps)
            res[label].update(bench(lambda f=fwd, x=feed: f(x)))
            res[label]["execApi"] = getattr(res["_runners"][label], "lastApi", None)
            res[label]["maxErrPx"] = round(dev, 3)
            res[label]["hands"] = judge(kps, w, h)
            res[label]["orderOk"] = order_ok(base, kps)
            res["parity"][label + "_maxErrPx"] = round(dev, 3)
            res["parity"][label + "_hands"] = res[label]["hands"]
            res["parity"][label + "_orderOk"] = res[label]["orderOk"]
            res["parity_max_err_px"] = round(max(res["parity_max_err_px"] or 0.0, dev), 3)
            res["e2e_ms"][label] = bench(
                lambda f=fwd: pipeline(img, {"router": Router(ort_cpu.sess, f)})[0]
            )["medianMs"]

        imgs = samples(img)
        res["notes"].append("一致性扩样=%d 个（tests/fixtures 仅 hand.png，其余内存派生）"
                            % len(imgs))
        res["logitsDelta"] = logits_delta(res, feed)
        parity_multi(ort_cpu, backends, imgs, res)
        flip_tta_cost(ort_cpu, backends, img, res)
        res["ok"] = bool(res["ort_cpu"])
    except Exception as exc:                          # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:500])
        res["notes"].append("traceback=" + traceback.format_exc()[-1200:])
    res.pop("_backends", None)
    res.pop("_runners", None)
    res["wallMs"] = int((time.perf_counter() - t_all) * 1000)
    full_path = os.path.join(ENGINES_DIR, "bench_report.json")
    try:
        with open(full_path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False)
    except OSError as exc:
        res["notes"].append("bench_report.json 写入失败: %s" % exc)
    def slim(entry):
        """末行摘要省掉 io 明细（完整版在 bench_report.json），只留数与口径。"""
        if not isinstance(entry, dict):
            return entry
        out = {k: v for k, v in entry.items() if k != "io"}
        out["ioDtypes"] = [i["dtype"] for i in entry.get("io") or []]
        return out

    summary = {"ok": res["ok"], "runs": RUNS, "warmup": WARMUP, "ort": res["ort"],
               "trt": res["trt"], "ort_providers": res["ort_providers"],
               "bench_ort_cpu": slim(res["ort_cpu"]), "bench_trt_fp32": slim(res["trt_fp32"]),
               "bench_trt_fp16": slim(res["trt_fp16"]), "e2e_ms": res["e2e_ms"],
               "parity": res["parity"], "parity_max_err_px": res["parity_max_err_px"],
               "parity_multi": res["parity_multi"],
               "parity_multi_max_err_px": res["parity_multi_max_err_px"],
               "parity_multi_order_all_ok": res["parity_multi_order_all_ok"],
               "flip_tta_cost": res["flip_tta_cost"], "logitsDelta": res["logitsDelta"],
               "errors": res["errors"],
               "trt_errors": res.get("trt_errors"), "notes": res["notes"],
               "report": "py/engines/bench_report.json", "wallMs": res["wallMs"]}
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if res["ok"] else 1

if __name__ == "__main__":
    sys.exit(main())
