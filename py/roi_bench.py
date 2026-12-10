"""ROI 路径基准：拿正样本当输入帧，逐帧记录路径（roi/full）、推理路数与丢弃原因。

诊断脚本（只读数、不改算法）：回答「ROI 外扩 1.0 / 1.4 下 ROI 是否反复失手回退整帧」，
即每帧是否白跑两路推理。离线夹具 584x727（检测稳定为强手），最能暴露 ROI 复用问题。
输出一行 JSON（probe 模式读末行）。
"""
import json
import os
import statistics
import sys
import time

import numpy as np

PY_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PY_DIR)
ROOT = os.path.dirname(PY_DIR)

import track as trk  # noqa: E402
from track import HandTracker  # noqa: E402

FRAMES = 12
EXPANDS = (1.0, 1.4)
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "hand.png")


def roi_bench_frame():
    from PIL import Image

    with Image.open(FIXTURE) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1]), [int(rgb.shape[1]), int(rgb.shape[0])]


def roi_bench_run(tracker, frame, frames=FRAMES):
    tracker.roi = None
    seq, times = [], []
    for _ in range(frames):
        t0 = time.perf_counter()
        out = tracker.detect(frame)
        times.append((time.perf_counter() - t0) * 1000.0)
        seq.append({"path": tracker.last_path, "calls": int(tracker.infer_calls),
                    "hands": 1 if out else 0, "dropped": int(tracker.dropped),
                    "why": list(tracker.gate_reasons)[:2],
                    "roi": [int(v) for v in tracker.roi] if tracker.roi else None})
    return {"paths": {k: [s["path"] for s in seq].count(k)
                      for k in set(s["path"] for s in seq)},
            "callsMedian": statistics.median(s["calls"] for s in seq),
            "handFrames": sum(s["hands"] for s in seq),
            "medianMs": round(statistics.median(times), 2),
            "seq": seq[:4]}


def main():
    frame, size = roi_bench_frame()
    orig = trk.TRK_ROI_EXPAND
    result = {"ok": False, "frame": size, "frames": FRAMES, "expand": {}, "error": None}
    try:
        tracker = HandTracker()
        tracker.flip_tta = False
        result["providers"] = tracker.providers
        for factor in EXPANDS:
            trk.TRK_ROI_EXPAND = factor
            result["expand"]["%.1f" % factor] = roi_bench_run(tracker, frame)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - 基准脚本要报错不中断
        result["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    finally:
        trk.TRK_ROI_EXPAND = orig
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
