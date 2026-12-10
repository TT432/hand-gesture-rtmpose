"""统一口径重测：静态 fp16 串行 1/2/4 vs 动态 fp16 B=1/2/4（同进程 / 同数据 / 同预热）。

口径（三条与前两轮对齐，其余补齐）：
- WARMUP=2、RUNS=20，与 py/trt_batch_probe.py:34、py/ac_serial4_probe.py:24 相同；
- 每次计时前先 cudaDeviceSynchronize，前向内部 D2H 后同步才停表（TRTSession py/trt_backend.py:295、
  DynSession py/trt_batch_probe.py:459）；
- engine 反序列化在计时窗口之外（本脚本单独计 initMs）；
- buffer 全部预分配复用：TRTSession 在 __init__ 一次性 cudaMalloc（py/trt_backend.py:228-239），
  DynSession._buf 按 (name,shape,dtype) 缓存（py/trt_batch_probe.py:409-423），本脚本记录 buffer 计数
  在 pass1/pass2 之间不变，证明计时窗口内无 cudaMalloc；
- 两遍测量：pass1 顺序 静1→静2→静4→动1→动2→动4，pass2 逆序，用于暴露顺序/爬频偏差。
正确性：动态 B=4 一次前向的输出数组 vs 静态引擎串行 4 次的输出数组，两边各自独立向量化 argmax 解码
（不经 detect_image._decode_kps：它取 arr[0]，见 py/detect_image.py:157-159），逐点欧氏偏差 px。
末行打印紧凑 JSON；完整结果落 .dev/trt_dyn_recheck.json。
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

import numpy as np  # noqa: E402

IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
STATIC_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16.engine")
DYN_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16_dyn.engine")
OUT_JSON = os.path.join(ROOT, ".dev", "trt_dyn_recheck.json")
RUNS, WARMUP = 20, 2
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def tdr_stats(times):
    s = sorted(times)
    return {"medianMs": round(statistics.median(s), 2),
            "p90Ms": round(s[max(0, int(round(0.9 * len(s))) - 1)], 2),
            "minMs": round(s[0], 2), "maxMs": round(s[-1], 2),
            "meanMs": round(statistics.fmean(s), 2), "runs": len(s)}


def tdr_bench(fn, sync, count=None):
    """WARMUP 次预热后 RUNS 次计时；每次计时前后各同步一次。

    count 返回 session 的 buffer 数，用于证明计时窗口内没有 cudaMalloc（预热前后各取一次）。
    """
    for _ in range(WARMUP):
        sync()
        fn()
        sync()
    n_warm = count() if count else None
    times = []
    for _ in range(RUNS):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    snap = {"bufAfterWarmup": n_warm, "bufAfterRuns": count() if count else None}
    return times, tdr_stats(times), snap


def tdr_tensor(img_rgb):
    import detect_image as di

    canvas, tf = di.letterbox(img_rgb)
    feed = (canvas.astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...]), tf


def tdr_kps(out_x, out_y, tf):
    """独立向量化解码：(B,21,512)×2 → (B,21,3) px；B>1 时逐行各解各的，不取 arr[0]。"""
    import detect_image as di

    ox, oy = np.asarray(out_x), np.asarray(out_y)
    ix = np.argmax(ox, axis=-1).astype(np.float32)
    iy = np.argmax(oy, axis=-1).astype(np.float32)
    k = np.empty(ix.shape + (3,), dtype=np.float32)
    k[..., 0] = (ix / di.SPLIT - tf["padX"]) / tf["scale"]
    k[..., 1] = (iy / di.SPLIT - tf["padY"]) / tf["scale"]
    k[..., 2] = np.minimum(ox.max(axis=-1), oy.max(axis=-1))
    return k


def tdr_dev(a, b):
    return float(np.max(np.linalg.norm(np.asarray(a)[:, :2] - np.asarray(b)[:, :2], axis=1)))


def tdr_gpu_snapshot(res):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20)
        res["gpuSnapshot"] = (out.stdout or out.stderr).strip()[:300]
    except BaseException as exc:                                  # noqa: BLE001 - 采样失败不中断
        res["errors"].append("nvidia-smi: %s: %s" % (type(exc).__name__, str(exc)[:200]))


def tdr_power_status(res):
    """GetSystemPowerStatus：本轮是否真的接电（ACLineStatus=1）。"""
    try:
        import ctypes

        class TdrPwr(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        pwr = TdrPwr()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(pwr))
        res["acPower"] = {"callOk": bool(ok), "ACLineStatus": int(pwr.ACLineStatus),
                          "BatteryFlag": int(pwr.BatteryFlag),
                          "BatteryLifePercent": int(pwr.BatteryLifePercent)}
    except BaseException as exc:                                  # noqa: BLE001
        res["errors"].append("GetSystemPowerStatus: %s: %s" % (type(exc).__name__, str(exc)[:200]))


def tdr_correctness(res, st, dyn, x_a, x_b, tf_a):
    """动态 B=4 输出数组 vs 静态串行 4 次输出数组（同进程、行 [a,b,a,b] 各异）。"""
    import detect_image as di

    seq = [x_a, x_b, x_a, x_b]
    st_rows = []
    for x in seq:
        outs = st.forward(x)                        # [simcc_x, simcc_y]，各 (1,21,512)
        st_rows.append((np.asarray(outs[0]), np.asarray(outs[1])))
    dyn_outs = dyn.forward(np.ascontiguousarray(np.concatenate(seq, axis=0)))
    dx, dy = np.asarray(dyn_outs["simcc_x"]), np.asarray(dyn_outs["simcc_y"])
    kd = tdr_kps(dx, dy, tf_a)                      # (4,21,3)
    ks = [tdr_kps(sx, sy, tf_a)[0] for sx, sy in st_rows]
    matrix = [[round(tdr_dev(kd[i], ks[j]), 3) for j in range(4)] for i in range(4)]
    rows = []
    for i in range(4):
        sx, sy = st_rows[i]
        rows.append({"row": i, "input": os.path.basename("hand_mirror.png" if i % 2 else "hand.png"),
                     "kpsMaxDevPx": matrix[i][i],
                     "simccAbsMax": round(float(max(np.max(np.abs(dx[i] - sx[0])),
                                                    np.max(np.abs(dy[i] - sy[0])))), 6),
                     "kpsFinite": bool(np.isfinite(kd[i]).all()),
                     "argmaxDistinct": int(len(np.unique(np.argmax(dx[i], axis=-1)))),
                     "kpsXyRangePx": [round(float(kd[i][:, 0].min()), 2),
                                      round(float(kd[i][:, 0].max()), 2),
                                      round(float(kd[i][:, 1].min()), 2),
                                      round(float(kd[i][:, 1].max()), 2)]})
    res["correctness"] = {
        "outShapes": {"dynB4": [list(dx.shape), list(dy.shape)],
                      "staticSerial": [[list(st_rows[0][0].shape), list(st_rows[0][1].shape)]]},
        "rows": rows,
        "devMatrixPx": matrix,
        "maxDevPx": max(r["kpsMaxDevPx"] for r in rows),
        "diagMaxPx": round(max(matrix[i][i] for i in range(4)), 3),
        "crossSampleMinPx": round(min(matrix[i][j] for i in (0, 2) for j in (1, 3)), 3),
        "refHandIsDistinct": round(tdr_dev(ks[0], ks[1]), 3),
        "dynRowIsDistinct": round(tdr_dev(kd[0], kd[1]), 3),
    }
    try:                                            # 旧解码取 arr[0] 的行为（仅记录，不作判据）
        legacy = di._decode_kps([dx, dy], tf_a)
        res["correctness"]["legacyDecodeOnB4"] = {
            "shapeOut": list(np.asarray(legacy).shape),
            "devPx_vs_staticRow0": round(tdr_dev(legacy, ks[0]), 3),
            "devPx_vs_staticRow1": round(tdr_dev(legacy, ks[1]), 3)}
    except BaseException as exc:                                  # noqa: BLE001
        res["correctness"]["legacyDecodeOnB4"] = {"error": str(exc)[:300]}


def tdr_main():
    import trt_batch_probe as tbp                                 # 复用 DynSession，不改其源码
    from PIL import Image
    from trt_backend import TRTSession

    res = {"ok": False, "runs": RUNS, "warmup": WARMUP, "passes": 2,
           "image": "tests/fixtures/hand.png", "errors": [], "notes": []}
    res["notes"].append("每次计时前后都 cudaDeviceSynchronize；engine 反序列化与 buffer 分配均在计时窗口外")
    res["notes"].append("serialN = 同一张 1×3×256×256 连调 N 次（与前两轮一致）；dynB = 一次 B 张前向")

    with Image.open(IMG) as pil:
        img = np.asarray(pil.convert("RGB"))
    mirror = np.ascontiguousarray(img[:, ::-1])
    x1, tf1 = tdr_tensor(img)
    x_mirror, _ = tdr_tensor(mirror)
    res["inputShape"] = list(x1.shape)

    t0 = time.perf_counter()
    st = TRTSession(STATIC_FP16)
    res["staticInitMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
    t0 = time.perf_counter()
    dyn = tbp.DynSession(DYN_FP16)
    res["dynInitMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
    res["staticIO"] = [f'{i["name"]}{i["shape"]}' for i in st.io]
    res["dynIO"] = [f'{i["name"]}{dyn.engine.get_tensor_shape(i["name"])}' for i in dyn.io]

    sync_st = st.cuda.cudaDeviceSynchronize
    sync_dyn = dyn.cuda.cudaDeviceSynchronize
    x4 = np.ascontiguousarray(np.repeat(x1, 4, axis=0))

    def tdr_serial(n):
        def fn():
            for _ in range(n):
                st.forward(x1)
        return fn

    jobs = {"staticSerial1": (sync_st, tdr_serial(1), 1, None),
            "staticSerial2": (sync_st, tdr_serial(2), 2, None),
            "staticSerial4": (sync_st, tdr_serial(4), 4, None),
            "dynB1": (sync_dyn, lambda: dyn.forward(x4[:1]), 1, lambda: len(dyn.bufs)),
            "dynB2": (sync_dyn, lambda: dyn.forward(x4[:2]), 2, lambda: len(dyn.bufs)),
            "dynB4": (sync_dyn, lambda: dyn.forward(x4), 4, lambda: len(dyn.bufs))}
    order = list(jobs)
    for seq in (order, list(reversed(order))):
        for key in seq:
            sync, fn, n, count = jobs[key]
            times, stat, snap = tdr_bench(fn, sync, count)
            stat["perCallMs"] = round(stat["medianMs"] / n, 2)
            entry = res.setdefault(key, {"passes": [], "allMs": [], "bufs": []})
            entry["passes"].append(stat)
            entry["allMs"].extend(times)
            entry["bufs"].append(snap)
    for key in order:
        merged = tdr_stats(res[key]["allMs"])
        merged["perCallMs"] = round(merged["medianMs"] / jobs[key][2], 2)
        res[key]["merged"] = merged
    pairs = [tuple(s.get(k) for k in ("bufAfterWarmup", "bufAfterRuns"))
             for k in ("dynB1", "dynB2", "dynB4") for s in res[k]["bufs"]]
    res["dynBufPairs"] = [list(p) for p in pairs]
    res["dynBufAllocDuringTiming"] = any(a != b for a, b in pairs)
    res["dynBufCount"] = len(dyn.bufs)

    tdr_power_status(res)
    tdr_gpu_snapshot(res)
    try:
        tdr_correctness(res, st, dyn, x1, x_mirror, tf1)
    except BaseException as exc:                                  # noqa: BLE001 - 原文回传
        res["errors"].append("correctness: %s: %s" % (type(exc).__name__, str(exc)[:400]))

    res["ok"] = (not res["errors"] and bool(res.get("correctness"))
                 and all(res[k]["merged"]["runs"] == 2 * RUNS for k in order))
    try:
        with open(OUT_JSON, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        res["evidence"] = ".dev/trt_dyn_recheck.json"
    except OSError as exc:
        res["errors"].append("evidence: %s" % exc)
    summary = {"ok": res["ok"], "runs": RUNS, "warmup": WARMUP, "passes": 2,
               "medianMs": {k: res[k]["merged"]["medianMs"] for k in order},
               "perCallMs": {k: res[k]["merged"]["perCallMs"] for k in order},
               "p90Ms": {k: res[k]["merged"]["p90Ms"] for k in order},
               "minMs": {k: res[k]["merged"]["minMs"] for k in order},
               "maxMs": {k: res[k]["merged"]["maxMs"] for k in order},
               "passesDetail": {k: res[k]["passes"] for k in order},
               "correctnessMaxDevPx": res.get("correctness", {}).get("maxDevPx"),
               "crossSampleMinPx": res.get("correctness", {}).get("crossSampleMinPx"),
               "speedup_dynB4_vs_staticSerial4": round(
                   res["staticSerial4"]["merged"]["medianMs"] / res["dynB4"]["merged"]["medianMs"], 2),
               "speedup_dynB1_vs_staticSerial1": round(
                   res["staticSerial1"]["merged"]["medianMs"] / res["dynB1"]["merged"]["medianMs"], 2),
               "dynBufPairs": res["dynBufPairs"], "dynBufAllocDuringTiming": res["dynBufAllocDuringTiming"],
               "acPower": res.get("acPower"), "gpuSnapshot": res.get("gpuSnapshot"),
               "staticInitMs": res["staticInitMs"], "dynInitMs": res["dynInitMs"],
               "errors": res["errors"], "evidence": res.get("evidence")}
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(tdr_main())
