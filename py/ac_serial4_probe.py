"""双手算力预算：静态 fp16 engine 串行 1/2/4 次 + 动态 batch-4 对照组。

口径与 py/trt_bench.py 一致：WARMUP=2、RUNS=20、perf_counter 单次停表，
每次前向含 H2D+D2H+同步（TRTSession 内部实现）。串行 N 次 = 同一张 1×3×256×256 张量连调 N 次：
N=1 单一手无 TTA；N=2 双手无 TTA；N=4 双手含 flip-TTA（每手原图+镜像各一次）。
动态 batch-4 一路只作对照（复用 py/engines/end2end_fp16_dyn.engine，不重建），不作推荐。
末行一行 JSON；完整结果落 .dev/ac_serial4_probe.json。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
STATIC_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16.engine")
DYN_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16_dyn.engine")
RUNS, WARMUP = 20, 2
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def stats_ms(times):
    s = sorted(times)
    return {"medianMs": round(statistics.median(s), 2),
            "p90Ms": round(s[max(0, int(round(0.9 * len(s))) - 1)], 2),
            "minMs": round(s[0], 2), "maxMs": round(s[-1], 2), "runs": len(s)}


def bench(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return stats_ms(times)


def acsp_tensor():
    import detect_image as di
    from PIL import Image

    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    canvas, _tf = di.letterbox(img)
    feed = (canvas.astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...])


def acsp_main():
    import trt_batch_probe as tbp                    # 复用其 DynSession（不动源码）
    from trt_backend import TRTSession

    res = {"ok": False, "runs": RUNS, "warmup": WARMUP, "image": "tests/fixtures/hand.png",
           "staticEngine": "py/engines/end2end_fp16.engine",
           "dynEngine": "py/engines/end2end_fp16_dyn.engine", "errors": [], "notes": []}
    x1 = acsp_tensor()
    res["inputShape"] = list(x1.shape)
    sess = TRTSession(STATIC_FP16)
    res["staticIO"] = [i["name"] + str(i["shape"]) for i in sess.io]

    for n in (1, 2, 4):
        key = "serial%d" % n
        ms = bench(lambda k=n: [sess.forward(x1) for _ in range(k)])
        ms["perCallMs"] = round(ms["medianMs"] / n, 2)
        res[key] = ms

    if os.path.isfile(DYN_FP16):
        try:
            dyn = tbp.DynSession(DYN_FP16)
            x4 = np.ascontiguousarray(np.repeat(x1, 4, axis=0))
            ms = bench(lambda: dyn.forward(x4))
            ms["perCallMs"] = round(ms["medianMs"] / 4, 2)
            res["dyn4"] = ms
        except BaseException as exc:                  # noqa: BLE001 - 对照组失败不影响串行结论
            res["errors"].append("dyn4: %s: %s" % (type(exc).__name__, str(exc)[:400]))
    else:
        res["errors"].append("动态 engine 缺失，跳过对照组: py/engines/end2end_fp16_dyn.engine")

    res["notes"].append("串行与动态都含 H2D/D2H+同步；串行 N 次是 N 次完整前向（每次 1 手）")
    res["notes"].append("serial4 ≈ 双手含 flip-TTA；serial2 ≈ 双手无 TTA；serial1 ≈ 单手无 TTA")
    res["ok"] = bool(res.get("serial4")) and not res["errors"]
    path = os.path.join(ROOT, ".dev", "ac_serial4_probe.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        res["evidence"] = ".dev/ac_serial4_probe.json"
    except OSError as exc:
        res["errors"].append("evidence: %s" % exc)
    print(json.dumps(res, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(acsp_main())
