"""RTMPose-Hand ONNX 稳态耗时基准：对 py/models 下每个 .onnx 跑 20 次计时（跳过前 2 次暖机）。

首次 ms 为「新建 session 后的第一次推理」（含图优化/内存池冷启），
稳态中位数/P90 只统计跳过暖机后的 20 次；预算判据为 30fps → 33.3ms。
输出一行 JSON（probe 模式读末行）。
"""
import json
import os
import statistics
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "py", "models")
IMG_DEFAULT = os.path.join(ROOT, "tests", "fixtures", "hand.png")
RUNS = 20
WARMUP = 2
BUDGET_MS = 1000.0 / 30.0
MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]


def find_models():
    out = []
    for dirpath, _dirs, files in os.walk(MODELS_DIR):
        for f in sorted(files):
            if f.endswith(".onnx"):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def letterbox(img_rgb, size):
    import numpy as np
    from PIL import Image

    h, w = img_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.BILINEAR))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = resized[:, :, :3]
    return canvas


def make_feed(canvas, inp):
    """按 ONNX 输入类型/布局把画布变成张量，返回 (name, tensor)。"""
    import numpy as np

    rgb = canvas.astype("float32")
    if "uint8" in inp.type:
        feed = rgb.astype("uint8")
    else:
        feed = (rgb - np.array(MEAN, dtype="float32")) / np.array(STD, dtype="float32")
    shape = list(inp.shape)
    if len(shape) == 4 and shape[-1] == 3:
        tensor = feed[None, ...]
    else:
        tensor = np.transpose(feed, (2, 0, 1))[None, ...]
    return inp.name, tensor


def bench_one(path, img_rgb):
    import numpy as np
    import onnxruntime as ort

    rec = {"name": os.path.basename(os.path.dirname(path)) if
           os.path.dirname(path) != MODELS_DIR else os.path.splitext(os.path.basename(path))[0],
           "file": os.path.relpath(path, ROOT).replace("\\", "/"), "ok": False,
           "bytes": os.path.getsize(path)}
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider",) if p in avail] + ["CPUExecutionProvider"]
        t_sess = time.perf_counter()
        sess = ort.InferenceSession(path, opts, providers=providers)
        rec["sessionMs"] = round((time.perf_counter() - t_sess) * 1000.0, 2)
        inp = sess.get_inputs()[0]
        dims = [d if isinstance(d, int) else 1 for d in inp.shape]
        if len(dims) != 4:
            raise RuntimeError("unexpected input shape " + str(inp.shape))
        if dims[-1] == 3:                                   # NHWC
            h, w = dims[1], dims[2]
        else:                                                # NCHW
            h, w = dims[2], dims[3]
        rec.update({"input": "%dx%d" % (w, h), "inputType": inp.type,
                    "providers": sess.get_providers()})
        canvas = letterbox(img_rgb, max(h, w))
        name, tensor = make_feed(canvas, inp)

        t0 = time.perf_counter()
        sess.run(None, {name: tensor})
        first_ms = (time.perf_counter() - t0) * 1000.0

        for _ in range(WARMUP):
            sess.run(None, {name: tensor})

        times = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            sess.run(None, {name: tensor})
            times.append((time.perf_counter() - t0) * 1000.0)

        times_sorted = sorted(times)
        p90 = times_sorted[max(0, int(round(0.9 * len(times_sorted))) - 1)]
        med = statistics.median(times_sorted)
        rec.update({"firstMs": round(first_ms, 2), "medianMs": round(med, 2),
                    "p90Ms": round(p90, 2), "minMs": round(times_sorted[0], 2),
                    "maxMs": round(times_sorted[-1], 2),
                    "meanMs": round(statistics.fmean(times_sorted), 2),
                    "runs": len(times), "ok": True})
    except Exception as exc:  # noqa: BLE001 - 基准脚本要报错不中断
        rec["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    return rec


def main():
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    result = {"ok": False, "image": os.path.relpath(IMG_DEFAULT, ROOT).replace("\\", "/"),
              "runs": RUNS, "warmup": WARMUP, "budgetMs": round(BUDGET_MS, 2),
              "executionProviders": [], "models": [], "error": None}
    try:
        import onnxruntime as ort
        result["ort"] = ort.__version__
        result["executionProviders"] = list(ort.get_available_providers())

        with Image.open(IMG_DEFAULT) as pil:
            img = np.asarray(pil.convert("RGB"))
        result["imageSize"] = [int(img.shape[1]), int(img.shape[0])]

        for path in find_models():
            result["models"].append(bench_one(path, img))

        good = [m for m in result["models"] if m.get("ok")]
        if not good:
            raise RuntimeError("no model benchmarked ok")
        primary = min(good, key=lambda m: m["medianMs"])
        result["bench"] = {"firstMs": primary["firstMs"], "medianMs": primary["medianMs"],
                           "p90Ms": primary["p90Ms"], "model": primary["name"],
                           "realtime30": primary["medianMs"] <= BUDGET_MS,
                           "realtime30P90": primary["p90Ms"] <= BUDGET_MS,
                           "headroomMs": round(BUDGET_MS - primary["medianMs"], 2)}
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        result["error"] = type(exc).__name__ + ": " + str(exc)[:400]
        result["traceback"] = traceback.format_exc()[-1200:]
    result["wallMs"] = int((time.perf_counter() - t0) * 1000)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
