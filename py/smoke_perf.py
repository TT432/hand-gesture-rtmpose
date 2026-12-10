"""单帧性能分段测量 + 优化前后对比（py_run target=.venv-trt path=py/smoke_perf.py，末行单行 JSON）。

为什么要有它：真机每帧 poses_per_frame_median=2.0、pose_ms_median=11.2ms（每次 pose ≈5.6ms），
而静态 fp16 引擎纯前向只有 1.39ms —— 说明每次 pose 里约 4ms 不是前向。本脚本把一次 pose 拆成
crop / 预处理(letterbox+归一化) / H2D / forward / D2H / SimCC 解码 / gate / track 更新去重 逐段计时，
用同一张仓库内双手合成图跑 60 帧取中位数，再把「批量前向 + cv2 预处理 + buffer 复用」的优化版跑一遍，
给出逐段对比表。计时全部来自**真实函数**（见 sp_patch：只包住真实现，不重写逻辑），逐帧差分取中位数。

同时给出三条口径证据：
  · 解码并行性：B=2 一次前向的两行 SimCC 解码结果 vs 逐手串行结果，逐点最大偏差 px；
  · 预处理等价：cv2 letterbox vs PIL letterbox 的逐像素最大差异 / 不一致像素数，以及关键点偏差 px；
  · 显存分配：会话构造期 cudaMalloc 次数 + 60 帧运行期 cudaMalloc 次数（真值来自包住 cudart 的计数器），
    以及输出主机缓冲的分配次数（优化前每帧 np.empty，优化后 0）。
明细写 .dev/smoke_perf_report.json，末行 JSON 是同一份结论的紧凑版。
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import detect_image as di                                # noqa: E402
import hand_detect_two as hd2                            # noqa: E402
import hand_track_two as htt                             # noqa: E402
import handedness as hn                                  # noqa: E402
import trt_backend as tb                                 # noqa: E402
from trt_backend import trt_register_dll                 # noqa: E402

SP_FRAMES = 60
SP_ROUNDS = 3
SP_WARM = 2
SP_IMG = os.path.join(HERE, "fixtures", "hand_two_edges_1280x720.png")
SP_SINGLE = os.path.join(HERE, "fixtures", "hand.png")
SP_REPORT = os.path.join(ROOT, ".dev", "smoke_perf_report.json")
ACC = {}                                                 # 分段累计器：key → 毫秒
PATCHES = []


def sp_add(key, ms):
    ACC[key] = ACC.get(key, 0.0) + ms


def sp_patch(owner, name, key):
    """把 owner.name 换成计时包装（内部仍调真实现），返回还原三元组。"""
    orig = getattr(owner, name)

    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            sp_add(key, (time.perf_counter() - t0) * 1000.0)

    setattr(owner, name, wrapped)
    return (owner, name, orig)


def sp_patch_all():
    """只包真入口：crop / letterbox / 解码 / 闸门 / 手性 / 探测 / 前向总时长（段内明细由 sess.perf 提供）。

    decode 只包 decode_kps_batch（_decode_kps 内部就是它，包两个会重复计时）；letterbox 同时包 PIL 版与
    cv2 版并落同一个 key，所以前后两版预处理的口径可比。
    """
    PATCHES.extend([
        sp_patch(hd2, "crop_square", "crop"),
        sp_patch(hd2.Detector, "detect", "detect"),
        sp_patch(di, "letterbox", "letterbox"),
        sp_patch(di, "letterbox_cv2", "letterbox"),
        sp_patch(di, "decode_kps_batch", "decode"),
        sp_patch(di, "gate_metrics", "gate"),
        sp_patch(di, "gate_verdict", "gate"),
        sp_patch(hn, "hn_compute_handedness", "handedness"),
        sp_patch(hd2.Pose, "infer", "pose_total"),
        sp_patch(htt.HttBatchPose, "infer_batch", "pose_total"),
    ])


def sp_unpatch():
    for owner, name, orig in PATCHES:
        setattr(owner, name, orig)
    PATCHES.clear()


class SpCudaCounter:
    """包住 cudart：只做计数（cudaMalloc / cudaMemcpy），其余属性原样转发到真 DLL。"""

    def __init__(self, cuda):
        self.cuda, self.malloc, self.memcpy = cuda, 0, 0

    def cudaMalloc(self, *args, **kwargs):
        self.malloc += 1
        return self.cuda.cudaMalloc(*args, **kwargs)

    def cudaMemcpy(self, *args, **kwargs):
        self.memcpy += 1
        return self.cuda.cudaMemcpy(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.cuda, name)


def sp_snap(sessions):
    snap = dict(ACC)
    for i, sess in enumerate(sessions):
        for k, v in sess.perf.items():
            snap["s%d.%s" % (i, k)] = float(v)
    return snap


def sp_segments(delta, total_ms):
    """一次 pose 的逐段耗时：段值全部来自被包住的真实函数与 TRTSession.perf。

    preprocess 是「letterbox + 归一化/转置」的合计；letterbox 单独再给一列（preprocess 内部含它，
    算残差时要减掉，否则 track_update 会被双重计数压成负数）。
    """
    def tot(suffix):
        return sum(v for k, v in delta.items() if k.endswith(suffix))

    h2d, fwd, d2h, syn = tot(".h2d_ms"), tot(".exec_ms"), tot(".d2h_ms"), tot(".sync_ms")
    lb, dec = delta.get("letterbox", 0.0), delta.get("decode", 0.0)
    # 预处理 = letterbox + 归一化/转置/ascontiguousarray（后者由「前向总时长」减去各已计时段得到）
    norm = delta.get("pose_total", 0.0) - (lb + h2d + fwd + d2h + syn + dec)
    seg = {"crop": delta.get("crop", 0.0), "letterbox": lb,
           "preprocess": lb + max(0.0, norm),
           "h2d": h2d, "forward": fwd, "d2h": d2h, "sync": syn, "decode": dec,
           "gate": delta.get("gate", 0.0), "handedness": delta.get("handedness", 0.0),
           "detect": delta.get("detect", 0.0)}
    seg["track_update"] = total_ms - sum(v for k, v in seg.items() if k != "letterbox")
    return seg


def sp_measure(tracker, img, sessions, frames=SP_FRAMES, warm=SP_WARM):
    """跑 frames 帧：逐帧差分快照 → 每段每帧耗时；返回逐帧行。"""
    for i in range(warm):
        tracker.frame(img, "warmup%d" % i)
    ACC.clear()
    for sess in sessions:
        for k in sess.perf:
            sess.perf[k] = type(sess.perf[k])(0)
    rows, prev = [], sp_snap(sessions)
    for i in range(frames):
        t0 = time.perf_counter()
        rec = tracker.frame(img, "perf#%d" % (i + 1))
        total = (time.perf_counter() - t0) * 1000.0
        cur = sp_snap(sessions)
        delta, prev = {k: v - prev.get(k, 0.0) for k, v in cur.items()}, cur
        rows.append({"i": i + 1, "total_ms": total, "seg": sp_segments(delta, total),
                     "handCount": rec["handCount"], "poses": rec["posesUsed"],
                     "pose_ms": rec["pose_ms"], "det_ms": rec["det_ms"], "batch": rec["batch"]})
    return rows


def sp_med(values):
    return round(statistics.median(values), 3) if values else None


def sp_summary(rows):
    """逐段中位数 + 每帧总耗时 / pose_ms / 手数分布 / 批量前向次数。"""
    keys = list(rows[0]["seg"])
    out = {k: sp_med([r["seg"][k] for r in rows]) for k in keys}
    out["total_ms"] = sp_med([r["total_ms"] for r in rows])
    out["pose_ms"] = sp_med([r["pose_ms"] for r in rows])
    out["det_ms"] = sp_med([r["det_ms"] for r in rows])
    out["posesPerFrame"] = round(sum(r["poses"] for r in rows) / float(len(rows)), 3)
    out["handsPerFrame"] = round(sum(r["handCount"] for r in rows) / float(len(rows)), 3)
    out["frames2Hands"] = sum(1 for r in rows if r["handCount"] == 2)
    out["batchForwards"] = rows[-1]["batch"]["forwards"] if rows else 0
    out["batchPoses"] = rows[-1]["batch"]["poses"] if rows else 0
    out["batchEnabled"] = bool(rows[-1]["batch"]["enabled"]) if rows else False
    det = [r["det_ms"] for r in rows if r["det_ms"] > 0]
    out["detectFrames"] = len(det)
    out["detectMsOnFrames"] = sp_med(det)
    out["segSum"] = round(sum(out[k] for k in keys), 3)
    return out


def sp_two_crops(det, pose, thr, geom, img):
    """跑 4 帧真跟踪拿到两只手的 bbox，按跟踪口径裁出 crop（批量前向的真实输入）。"""
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=False)
    for i in range(4):
        tracker.frame(img, "crop#%d" % i)
    boxes = [t["bbox"] for t in tracker.tracks][:2]
    return [hd2.crop_square(img, b, htt.TRACK_PAD)[0] for b in boxes], boxes


def sp_kps_np(kps):
    return np.asarray(kps, dtype=np.float32)


def sp_dev_px(a, b):
    """两组 kps 的逐点最大偏差（只看 x/y，单位 px）。"""
    a, b = sp_kps_np(a), sp_kps_np(b)
    return round(float(np.abs(a[:, :2] - b[:, :2]).max()), 4)


def sp_decode_parity(pose, batch, crops):
    """批量解码 / 动态引擎 / cv2 预处理三件事分开定死（每项都用同一批真实 crop）。

    A = 静态引擎 + PIL（现网口径）；B = 动态引擎 + PIL，真 B=1；C = 动态引擎 + PIL，B=2 一次前向；
    D = 动态引擎 + cv2 预处理，B=2（优化后的实际路径）。四个两两比对各自只反映一个变量：
      decodeParityPx = C vs B：向量化批量解码（batch>1 会不会丢样本）
      engineDevPx   = B vs A：动态 fp16 引擎 vs 静态 fp16 引擎的数值差
      preprocessDevPx = D vs C：cv2 letterbox vs PIL letterbox
      totalPx       = D vs A：优化后路径 vs 现网串行路径的合计偏差
    """
    pil1 = htt.HttBatchPose(batch=1, cv2_preprocess=False)
    pil2 = htt.HttBatchPose(batch=2, cv2_preprocess=False)
    ka = [pose.infer(c) for c in crops]
    kb = [pil1.infer_batch([c]).reshape(-1, 3) for c in crops]
    kc = pil2.infer_batch(crops)
    kd = batch.infer_batch(crops)
    rows = []
    for i in range(len(crops)):
        rows.append({"hand": i + 1,
                     "decodeParityPx": sp_dev_px(kc[i], kb[i]),
                     "engineDevPx": sp_dev_px(kb[i], ka[i]),
                     "preprocessDevPx": sp_dev_px(kd[i], kc[i]),
                     "totalPx": sp_dev_px(kd[i], ka[i]),
                     "decodeParityScore": round(float(np.abs(np.asarray(kc[i])[:, 2]
                                                              - np.asarray(kb[i])[:, 2]).max()), 6),
                     "strongOpt": int((np.asarray(kd[i])[:, 2] >= di.GATE_STRONG).sum()),
                     "strongSerial": int((np.asarray(ka[i])[:, 2] >= di.GATE_STRONG).sum())})
    out = {"rows": rows}
    for key in ("decodeParityPx", "engineDevPx", "preprocessDevPx", "totalPx"):
        out[key] = max(r[key] for r in rows)
    out["shapes"] = {"A": list(np.asarray(ka).shape), "C": list(np.asarray(kc).shape),
                     "D": list(np.asarray(kd).shape)}
    return out


def sp_geom(tf):
    """letterbox 的几何字段（resize 实现名不算差异：PIL.BILINEAR vs cv2.*）。"""
    return {k: tf[k] for k in ("scale", "padX", "padY", "resized", "orig")}


def sp_cv2_parity(crops, pose):
    """cv2 letterbox vs PIL letterbox：逐像素差异 + 关键点偏差（同一引擎、各自 tf 解码）。"""
    def tensor(canvas):
        feed = (canvas.astype(np.float32) - hd2.POSE_MEAN) / hd2.POSE_STD
        return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...])

    rows = []
    for i, crop in enumerate(crops):
        pil, tf_p = di.letterbox(crop)
        cands = {}
        for tag, kw in (("INTER_AREA", {}),
                        ("INTER_LINEAR", {"downscale": "INTER_LINEAR", "upscale": "INTER_LINEAR"})):
            canvas, tf_c = di.letterbox_cv2(crop, **kw)
            diff = np.abs(pil.astype(np.int16) - canvas.astype(np.int16))
            kps_p = di._decode_kps(pose.sess.forward(tensor(pil)), tf_p)
            kps_c = di._decode_kps(pose.sess.forward(tensor(canvas)), tf_c)
            cands[tag] = {"geomEqual": sp_geom(tf_p) == sp_geom(tf_c),
                          "canvasShape": list(canvas.shape),
                          "maxDiff": int(diff.max()), "diffPx": int((diff > 0).sum()),
                          "diffGt1": int((diff > 1).sum()), "pixels": int(diff.size),
                          "kpsDevPx": sp_dev_px(kps_p, kps_c),
                          "strongPil": int((kps_p[:, 2] >= di.GATE_STRONG).sum()),
                          "strongCv2": int((kps_c[:, 2] >= di.GATE_STRONG).sum())}
        rows.append({"crop": i + 1, "origSize": list(crop.shape[:2]), "pilResize": tf_p["resize"],
                     "candidates": cands})
    out = {"rows": rows}
    for tag in ("INTER_AREA", "INTER_LINEAR"):
        out[tag] = {"maxDiff": max(r["candidates"][tag]["maxDiff"] for r in rows),
                    "diffPx": sum(r["candidates"][tag]["diffPx"] for r in rows),
                    "diffGt1": sum(r["candidates"][tag]["diffGt1"] for r in rows),
                    "pixels": sum(r["candidates"][tag]["pixels"] for r in rows),
                    "kpsDevPx": max(r["candidates"][tag]["kpsDevPx"] for r in rows),
                    "geomEqualAll": all(r["candidates"][tag]["geomEqual"] for r in rows)}
    return out


def sp_norm_probe(crops, reps=30):
    """预处理里的「归一化+转置」四种写法在同一批真实画布上的耗时与数值一致性（ms/次）。

    这一段的成本不在前向里也不在 letterbox 里，只能单独量：现网写法每次分配 3 个 (n,256,256,3)
    float32 临时数组；inplace 省分配、cv2Inplace 用 SIMD 原地写、prealloc 直接写进 NCHW 缓冲。
    四种写法必须逐位相同（maxDevVsBase==0），否则不是同一种预处理、不能换。
    """
    import cv2

    canvases = [di.letterbox_cv2(c)[0] for c in crops]
    mean, std = hd2.POSE_MEAN, hd2.POSE_STD
    inv = (1.0 / std).astype(np.float32)
    mean_t, inv_t = tuple(float(v) for v in mean), tuple(float(v) for v in inv)
    n, size = len(canvases), di.INPUT_SIZE

    def base():
        f = np.stack(canvases).astype(np.float32)
        return np.ascontiguousarray(np.transpose((f - mean) / std, (0, 3, 1, 2)))

    def inplace():
        f = np.stack(canvases).astype(np.float32)
        f -= mean
        f *= inv
        return np.ascontiguousarray(f.transpose(0, 3, 1, 2))

    def cv2_inplace():
        f = np.stack(canvases).astype(np.float32)
        cv2.subtract(f, mean_t, dst=f)
        cv2.multiply(f, inv_t, dst=f)
        return np.ascontiguousarray(f.transpose(0, 3, 1, 2))

    def prealloc():
        out = np.empty((n, 3, size, size), np.float32)
        for i, cav in enumerate(canvases):
            f = cav.astype(np.float32)
            f -= mean
            f *= inv
            out[i] = f.transpose(2, 0, 1)
        return out

    def prealloc_div():
        out = np.empty((n, 3, size, size), np.float32)
        for i, cav in enumerate(canvases):
            out[i] = ((cav.astype(np.float32) - mean) / std).transpose(2, 0, 1)
        return out

    outs, ms = {}, {}
    for tag, fn in (("base", base), ("inplace", inplace), ("cv2Inplace", cv2_inplace),
                    ("prealloc", prealloc), ("preallocDiv", prealloc_div)):
        t0 = time.perf_counter()
        for _ in range(reps):
            outs[tag] = fn()
        ms[tag] = round((time.perf_counter() - t0) * 1000.0 / reps, 3)
    ref = outs["base"]
    return {"ms": ms,
            "maxDevVsBase": {t: round(float(np.abs(outs[t] - ref).max()), 8) for t in outs},
            "canvases": n}


def sp_before(det, pose, thr, geom, img, probe):
    """优化前的一轮：静态引擎逐手串行 + PIL letterbox + 输出主机缓冲逐帧 np.empty。"""
    pose.sess.reuse_out = False
    for k in pose.sess.perf:
        pose.sess.perf[k] = type(pose.sess.perf[k])(0)
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=False)
    m0 = probe.malloc
    rows = sp_measure(tracker, img, [pose.sess])
    out = sp_summary(rows)
    out["preprocessImpl"] = "pil"
    out["cudaMallocDuring"] = probe.malloc - m0
    out["hostAllocDuring"] = int(pose.sess.perf["hostAlloc"])
    out["hostAllocPerForward"] = round(pose.sess.perf["hostAlloc"]
                                       / max(1, pose.sess.perf["forwardCalls"]), 3)
    return out


def sp_after(det, pose, thr, geom, img, batch, probe):
    """优化后的一轮：批量前向 + 复用缓冲 +（批量路径自己的预处理实现）。"""
    pose.sess.reuse_out = True
    for k in pose.sess.perf:
        pose.sess.perf[k] = type(pose.sess.perf[k])(0)
    tracker = htt.HttTracker(det, pose, thr, geom, batch_pose=batch)
    m0 = probe.malloc
    rows = sp_measure(tracker, img, [pose.sess, batch.sess])
    out = sp_summary(rows)
    out["preprocessImpl"] = "cv2" if batch.cv2_preprocess else "pil"
    out["cudaMallocDuring"] = probe.malloc - m0
    out["hostAllocDuring"] = int(batch.sess.perf["hostAlloc"])
    out["hostAllocPerForward"] = round(batch.sess.perf["hostAlloc"]
                                       / max(1, batch.sess.perf["forwardCalls"]), 3)
    return out


def sp_agg(configs):
    """同一配置跨多轮的中位数：GPU 时钟/负载漂移会让单轮 A/B 偏 10%~35%（实测），必须交错多轮取准。"""
    keys = [k for k, v in configs[0].items() if isinstance(v, (int, float))]
    out = {k: sp_med([c[k] for c in configs if isinstance(c.get(k), (int, float))]) for k in keys}
    out["preprocessImpl"] = configs[0].get("preprocessImpl")
    out["rounds"] = len(configs)
    return out


def sp_main():
    res = {"ok": False, "frames": SP_FRAMES, "warmup": SP_WARM, "errors": [], "notes": [],
           "fixtures": {"twoHand": os.path.relpath(SP_IMG, ROOT).replace("\\", "/"),
                        "single": os.path.relpath(SP_SINGLE, ROOT).replace("\\", "/")}}
    for path in (SP_IMG, SP_SINGLE):
        if not os.path.isfile(path):
            res["errors"].append("夹具缺失：%s" % path)
    if res["errors"]:
        return res

    trt_register_dll()
    tb.perf_enable(True)
    img = htt.htt_load(SP_IMG)
    det = hd2.Detector()
    pose = hd2.Pose()                                     # 静态 fp16（现网口径）
    thr, geom = di.gate_thresholds(), di.gate_config()
    probe = SpCudaCounter(pose.sess.cuda)
    pose.sess.cuda = probe
    res["detector"] = {"backend": det.backend, "ortFallbackError": det.error}
    res["engine"] = {"static": os.path.relpath(pose.sess.engine_path, ROOT).replace("\\", "/"),
                     "staticBytes": pose.sess.engine_bytes,
                     "staticMallocInit": pose.sess.mallocCalls}

    sp_patch_all()
    batch, reason = htt.htt_make_batch_pose(pose)
    res["batch"] = {"built": batch is not None, "reason": reason,
                    "engine": None if batch is None else
                    os.path.relpath(batch.engine, ROOT).replace("\\", "/"),
                    "inputShape": None if batch is None else batch.input_shape,
                    "outputShapes": None if batch is None else batch.output_shapes,
                    "preprocessDefault": None if batch is None else
                    ("cv2" if batch.cv2_preprocess else "pil")}
    probe = SpCudaCounter(pose.sess.cuda)
    pose.sess.cuda = probe
    res["engine"]["staticMallocInit"] = pose.sess.mallocCalls
    if batch is None:
        res["errors"].append("批量前向不可用：%s" % reason)
        return res
    batch_probe = SpCudaCounter(batch.sess.cuda)
    batch.sess.cuda = batch_probe
    res["batch"]["mallocInit"] = batch.sess.mallocCalls
    cv2_batch = None if batch.cv2_preprocess else \
        htt.HttBatchPose(batch=htt.BATCH_POSE_MAX, cv2_preprocess=True)
    if cv2_batch is not None:
        cv2_probe = SpCudaCounter(cv2_batch.sess.cuda)
        cv2_batch.sess.cuda = cv2_probe
    rounds = []
    for _ in range(SP_ROUNDS):
        row = {"before": sp_before(det, pose, thr, geom, img, probe),
               "after": sp_after(det, pose, thr, geom, img, batch, batch_probe)}
        if cv2_batch is not None:
            row["afterCv2"] = sp_after(det, pose, thr, geom, img, cv2_batch, cv2_probe)
        rounds.append(row)
    stages = ("crop", "letterbox", "preprocess", "h2d", "forward", "d2h", "sync", "decode",
              "gate", "handedness", "detect", "track_update", "total_ms", "pose_ms")
    for name in ("before", "after", "afterCv2"):
        if name in rounds[0]:
            res[name] = sp_agg([r[name] for r in rounds])
    res["rounds"] = [{name: {k: r[name][k] for k in ("total_ms", "pose_ms", "forward",
                                                    "letterbox", "preprocess")}
                      for name in r} for r in rounds]
    res["delta"] = {k: round(res["after"][k] - res["before"][k], 3) for k in stages
                    if isinstance(res["before"].get(k), (int, float))
                    and isinstance(res["after"].get(k), (int, float))}
    res["delta"]["totalRatio"] = round(res["after"]["total_ms"]
                                      / max(1e-9, res["before"]["total_ms"]), 4)
    if "afterCv2" in res:
        res["deltaCv2VsShipped"] = {k: round(res["afterCv2"][k] - res["after"][k], 3)
                                    for k in ("preprocess", "letterbox", "total_ms", "pose_ms")}
        res["deltaCv2VsBefore"] = {k: round(res["afterCv2"][k] - res["before"][k], 3)
                                   for k in ("preprocess", "letterbox", "total_ms", "pose_ms")}
    res["bottlenecks"] = sorted(
        [{"stage": k, "ms": res["before"][k],
          "shareOfPose": round(100.0 * res["before"][k] / max(1e-9, res["before"]["pose_ms"]), 1)}
         for k in ("crop", "preprocess", "h2d", "forward", "d2h", "sync", "decode", "gate",
                   "handedness", "track_update", "detect")],
        key=lambda r: -r["ms"])[:6]
    crops, boxes = sp_two_crops(det, pose, thr, geom, img)
    res["crops"] = {"boxes": boxes, "shapes": [list(c.shape) for c in crops]}
    res["decode_parity"] = sp_decode_parity(pose, batch, crops)
    single_crop, _ = sp_two_crops(det, pose, thr, geom, htt.htt_load(SP_SINGLE))
    res["cv2_vs_pil"] = sp_cv2_parity(crops + single_crop, pose)
    res["normalize_probe"] = sp_norm_probe(crops + single_crop)
    res["ok"] = True
    return res


if __name__ == "__main__":
    try:
        RES = sp_main()
    except Exception as exc:                              # noqa: BLE001 - 失败必须原文上报
        import traceback

        RES = {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)],
               "traceback": traceback.format_exc()[-1800:]}
    finally:
        sp_unpatch()
    os.makedirs(os.path.dirname(SP_REPORT), exist_ok=True)
    with open(SP_REPORT, "w", encoding="utf-8") as fh:
        json.dump(RES, fh, ensure_ascii=False, indent=1)
    print(json.dumps(RES, ensure_ascii=True), flush=True)
    sys.exit(0 if RES.get("ok") else 1)
