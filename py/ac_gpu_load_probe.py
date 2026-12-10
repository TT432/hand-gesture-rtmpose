"""负载下 GPU 状态取证：空闲/带载两轮 nvidia-smi 采样 + 计算进程 + 限流原因。

带载 = 用既有静态 fp16 engine（py/engines/end2end_fp16.engine）连续前向，
期间每 SAMPLE_MS 采一次 clocks.sm / clocks.mem / pstate / 利用率 / 功耗 / 温度。
只读既有 engine，不建不写。末行一行 JSON。
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

FIELDS = "pstate,clocks.sm,clocks.max.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu"
SAMPLE_MS = 250
LOAD_SEC = 6.0
ENGINE = os.path.join(ROOT, "py", "engines", "end2end_fp16.engine")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")


def gpu_smi():
    cmd = ["nvidia-smi", "--query-gpu=" + FIELDS, "--format=csv"]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=25,
                        encoding="utf-8", errors="replace")
    lines = [ln for ln in cp.stdout.splitlines() if ln.strip()]
    if cp.returncode != 0 or len(lines) < 2:
        return {"ok": False, "stderr": cp.stderr.strip()[:400], "stdout": cp.stdout.strip()[:400]}
    head = [h.strip().split(" [")[0] for h in lines[0].split(",")]   # 去掉单位后再做键
    vals = [v.strip() for v in lines[1].split(",")]
    row = dict(zip(head, vals))
    row["raw"] = lines[0].strip() + " | " + lines[1].strip()
    row["ok"] = True
    return row


def apps():
    cp = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv"], capture_output=True, text=True, timeout=25,
                        encoding="utf-8", errors="replace")
    return {"returncode": cp.returncode, "stdout": cp.stdout.strip(), "stderr": cp.stderr.strip()}


def throttles():
    """全文里与时钟/限流相关的行（Clocks Event Reasons、SW Power Cap 等）。"""
    cp = subprocess.run(["nvidia-smi", "-q", "-d", "PERFORMANCE,CLOCK,POWER,TEMPERATURE"],
                        capture_output=True, text=True, timeout=30,
                        encoding="utf-8", errors="replace")
    keep = []
    for ln in cp.stdout.splitlines():
        low = ln.lower()
        if any(k in low for k in ("clock", "throttle", "power", "slowdown", "temp",
                                  "perf", "pstate", "active")):
            keep.append(ln.rstrip())
    return {"returncode": cp.returncode, "lines": keep[:80]}


def sampler(stop, sink):
    while not stop.is_set():
        try:
            sink.append(gpu_smi())
        except BaseException:                       # noqa: BLE001 - 采样失败不中断负载
            pass
        stop.wait(SAMPLE_MS / 1000.0)


def nums(rows, key):
    out = []
    for r in rows:
        val = str(r.get(key, ""))
        try:
            out.append(float(val.split()[0]))
        except (ValueError, IndexError):
            continue
    return out


def main():
    from trt_backend import TRTSession
    import numpy as np
    import detect_image as di
    from PIL import Image

    res = {"ok": False, "idle": None, "load": None, "apps": None, "throttle": None,
           "forwardMsUnderLoad": None, "errors": []}
    res["idle"] = gpu_smi()
    res["apps"] = apps()
    res["throttle"] = throttles()

    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    canvas, _tf = di.letterbox(img)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    feed = (canvas.astype(np.float32) - mean) / std
    x = np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...])

    sess = TRTSession(ENGINE)
    for _ in range(5):
        sess.forward(x)                            # 预热，避免把首次上下文初始化算进负载
    sink, times = [], []
    stop = threading.Event()
    th = threading.Thread(target=sampler, args=(stop, sink), daemon=True)
    th.start()
    t_end = time.perf_counter() + LOAD_SEC
    try:
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            sess.forward(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        stop.set()
        th.join(timeout=5)
    res["forwardMsUnderLoad"] = {"runs": len(times),
                                 "medianMs": round(statistics.median(times), 2) if times else None,
                                 "minMs": round(min(times), 2) if times else None,
                                 "maxMs": round(max(times), 2) if times else None}
    rows = [s for s in sink if s.get("ok")]
    res["load"] = {"samples": len(rows),
                   "clocks_current_sm": [r.get("clocks.current.sm") for r in rows][:3] + ["..."] +
                                        [r.get("clocks.current.sm") for r in rows][-3:],
                   "smClockMedian": statistics.median(nums(rows, "clocks.current.sm"))
                   if rows else None,
                   "maxSm": rows[0].get("clocks.max.sm") if rows else None,
                   "smClockRatio": (round(statistics.median(nums(rows, "clocks.current.sm"))
                                          / float(str(rows[0].get("clocks.max.sm")).split()[0]), 4)
                                    if rows and nums(rows, "clocks.current.sm") else None),
                   "memClockMedian": statistics.median(nums(rows, "clocks.current.mem"))
                   if nums(rows, "clocks.current.mem") else None,
                   "utilMedian": statistics.median(nums(rows, "utilization.gpu"))
                   if nums(rows, "utilization.gpu") else None,
                   "powerMedianW": statistics.median(nums(rows, "power.draw"))
                   if nums(rows, "power.draw") else None,
                   "tempMaxC": max(nums(rows, "temperature.gpu")) if nums(rows, "temperature.gpu")
                   else None,
                   "pstates": sorted({r.get("pstate") for r in rows})}
    res["ok"] = bool(res["load"]["samples"])
    print(json.dumps(res, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
