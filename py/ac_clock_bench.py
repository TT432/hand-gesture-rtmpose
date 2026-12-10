"""时钟斜坡取证：同一 engine 的「22 次冷突发」与「持续 5s 带载」两种口径下的前向耗时。

trt_bench.py 的 WARMUP=2/RUNS=20 累计只有几十毫秒 GPU 负载，GPU 来不及升频；
本脚本在同一进程里先按 trt_bench 口径跑一遍，再持续前向 5s 让时钟拉满跑一遍，
并同步采 nvidia-smi 的 SM 时钟，用来解释两者差异（不写任何 engine/配置）。末行 JSON。
"""
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ENG_DIR = os.path.join(ROOT, "py", "engines")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
RUNS, WARMUP = 20, 2
SUSTAIN_SEC = 5.0
ENGINES = (("trt_fp32", "end2end_fp32.engine"), ("trt_fp16", "end2end_fp16.engine"))


def sm_clock():
    cp = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,utilization.gpu,power.draw",
                         "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                        encoding="utf-8", errors="replace")
    return cp.stdout.strip()


def stats_ms(times):
    s = sorted(times)
    return {"medianMs": round(statistics.median(s), 2),
            "p90Ms": round(s[max(0, int(round(0.9 * len(s))) - 1)], 2),
            "minMs": round(s[0], 2), "maxMs": round(s[-1], 2), "runs": len(s)}


def burst(fwd, x):
    """与 trt_bench.py 完全同口径：WARMUP=2、RUNS=20、perf_counter 单次停表。"""
    for _ in range(WARMUP):
        fwd(x)
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fwd(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return stats_ms(times)


def sustained(fwd, x, seconds=SUSTAIN_SEC):
    times = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        fwd(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    ms = stats_ms(times)
    ms["last200MedianMs"] = round(statistics.median(times[-200:]), 2) if len(times) >= 200 else None
    return ms


def main():
    import numpy as np
    from PIL import Image

    import detect_image as di
    from trt_backend import TRTSession

    res = {"ok": False, "runs": RUNS, "warmup": WARMUP, "sustainSec": SUSTAIN_SEC,
           "clockBefore": sm_clock(), "engines": {}, "errors": []}
    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    canvas, _tf = di.letterbox(img)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    feed = (canvas.astype(np.float32) - mean) / std
    x = np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...])

    for label, fname in ENGINES:
        path = os.path.join(ENG_DIR, fname)
        rec = {"engine": fname, "clockAtStart": sm_clock()}
        try:
            sess = TRTSession(path)
        except BaseException as exc:                       # noqa: BLE001 - 单路失败不中断
            rec["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:400])
            res["engines"][label] = rec
            res["errors"].append(label + ":load")
            continue
        rec["coldBurst"] = burst(sess.forward, x)
        rec["clockAfterBurst"] = sm_clock()
        rec["sustained"] = sustained(sess.forward, x)
        rec["clockAfterSustain"] = sm_clock()
        res["engines"][label] = rec
    res["clockEnd"] = sm_clock()
    res["ok"] = bool(res["engines"]) and not res["errors"]
    print(json.dumps(res, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
