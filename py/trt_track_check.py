"""track.HandTracker 的**真实 detect() 路径**三后端验收：cpu / trt-fp32 / trt-fp16。

无参数：cpu 必跑；本进程能 import tensorrt 且两个 engine 都在时追加 trt-fp32 / trt-fp16
（.venv 里没有 tensorrt → 只跑 cpu；.venv-trt → 三路全跑，三路偏差可同进程直接算）。
每路连续 detect() 30 次，第 1 次整帧、其后走上一帧 ROI，因此覆盖「ROI 裁剪 → letterbox →
SimCC 解码 → 坐标映射回整帧 → 闸门 → flip TTA」全链路，走的不是 detect_image 直调。
偏差归因也一并报：tracker 整帧首帧 vs detect_image.run_onnx（同帧同预处理，理论应为 0），
以及 ROI 稳态帧 vs detect_image（差异只可能来自 ROI 裁剪后 letterbox 的缩放/栅格量化）。
末行输出一行 JSON（probe 读末行）。
"""
import importlib.util
import json
import os
import statistics
import sys
import traceback

import numpy as np

PY_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PY_DIR)
ROOT = os.path.dirname(PY_DIR)

import detect_image as di  # noqa: E402
import track as trk  # noqa: E402

FRAMES = 30
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "hand.png")
MODEL = os.path.join(ROOT, "py", "models", "end2end.onnx")
ENGINES_DIR = os.path.join(ROOT, "py", "engines")
TRT_BACKENDS = ("trt-fp32", "trt-fp16")
TIPS = (4, 8, 12, 16, 20)          # 拇指尖 + 四指尖
PALM = (0, 1, 5, 9, 13, 17)        # 腕 + 拇指 CMC + 四指 MCP（掌根侧）


def ttc_load():
    """原图读成 (BGR 给 tracker, RGB 给 detect_image)；两者只是通道顺序不同，同一张图。"""
    from PIL import Image

    with Image.open(FIXTURE) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1]), np.ascontiguousarray(rgb), list(rgb.shape[:2][::-1])


def ttc_trt_ready():
    """能否在本进程跑 TRT：(可用, 原因)。包缺失或 engine 缺失都不硬失败，只跳过并记原因。"""
    if not os.path.isfile(MODEL):
        return False, "模型缺失 " + MODEL
    try:
        if importlib.util.find_spec("tensorrt") is None:
            return False, "tensorrt 未安装（.venv 只跑 cpu）"
    except (ImportError, ValueError) as exc:                  # noqa: BLE001 - 原因原样上报
        return False, "find_spec(tensorrt) %s: %s" % (type(exc).__name__, exc)
    from trt_backend import TRT_ENGINES

    miss = [n for n in TRT_ENGINES.values() if not os.path.isfile(os.path.join(ENGINES_DIR, n))]
    if miss:
        return False, "engine 缺失: " + ",".join(miss)
    return True, "tensorrt 可用"


def ttc_trt_import():
    """走 trt_backend.trt_import（先注册 DLL 目录再 import tensorrt），返回 (trt, info)。

    这里刻意不用裸 `import tensorrt`：裸 import 不注册 third_party/TensorRT/bin，
    会以 FileNotFoundError: nvinfer_11.dll 失败（本机实测），正是 track.py 依赖的注册路径。
    """
    from trt_backend import trt_import

    return trt_import()


def ttc_dll_probe(info):
    """DLL 注册自证：句柄被模块级列表持有、重复注册不重复调用（幂等）。

    info["registered"] == "added" 表示本次真的调了 os.add_dll_directory；
    再调一次应为 "cached"，且 _DLL_DIR_HANDLES 长度不增。
    """
    import trt_backend as tb

    before = len(tb._DLL_DIR_HANDLES)
    again = tb.dll_dir_register(info["dir"]) if info.get("dir") else None
    cuda = [tb.dll_dir_register(d) for d in tb.trt_register_cuda()]
    return {"firstRegister": info.get("registered"), "trtDir": info.get("dir"),
            "handlesBefore": before, "handlesAfter": len(tb._DLL_DIR_HANDLES),
            "reRegisterTrtDir": again, "reRegisterCudaDirs": cuda,
            "idempotent": bool(again == "cached" and len(tb._DLL_DIR_HANDLES) == before)}


def ttc_dev_px(a, b):
    """21 点逐点欧氏偏差的最大值 px（只比 x/y）。"""
    if a is None or b is None:
        return None
    d = np.linalg.norm(np.asarray(a)[:, :2] - np.asarray(b)[:, :2], axis=1)
    return round(float(np.max(d)), 3)


def ttc_letterbox_quant(region_w, region_h):
    """该裁剪尺寸下 letterbox 的缩放与 SimCC 栅格量化：1 个画布像素 = 1/scale 原图像素。"""
    scale = min(di.INPUT_SIZE / float(region_w), di.INPUT_SIZE / float(region_h))
    return {"scale": round(scale, 6), "stepPx": round((1.0 / di.SPLIT) / scale, 3)}


def ttc_group_dev(a, b):
    """21 点偏差按「指尖 / 掌根」分组取最大值：分辨偏差是散在指尖还是集中在掌根。"""
    if a is None or b is None:
        return None
    d = np.linalg.norm(np.asarray(a)[:, :2] - np.asarray(b)[:, :2], axis=1)
    return {"tipsMaxPx": round(float(max(d[i] for i in TIPS)), 3),
            "palmBaseMaxPx": round(float(max(d[i] for i in PALM)), 3),
            "maxPointIndex": int(np.argmax(d)), "maxPointPx": round(float(d.max()), 3)}


def ttc_crop_probe(frame_bgr, roi, steady):
    """把 ROI 原样当独立图像跑 detect_image 整帧路径，坐标加回偏移后与 tracker 稳态比。

    差值≈0 ⇒ ROI 路径的裁剪/letterbox 反变换/坐标映射没有代码错，剩余差只可能来自
    「裁剪后手在输入画布上的占比变了」这一内容层面差异（viewZoom 量化这个占比变化）。
    """
    x0, y0, x1, y1 = roi
    crop_rgb = np.ascontiguousarray(frame_bgr[y0:y1, x0:x1][:, :, ::-1])
    kps, _ = di.run_onnx(crop_rgb, MODEL)
    shifted = np.asarray(kps, dtype=np.float32, copy=True)
    shifted[:, 0] += x0
    shifted[:, 1] += y0
    fh, fw = frame_bgr.shape[:2]
    full_scale = ttc_letterbox_quant(fw, fh)["scale"]
    crop_scale = ttc_letterbox_quant(x1 - x0, y1 - y0)["scale"]
    return {"cropSize": [int(x1 - x0), int(y1 - y0)],
            "fullLetterboxScale": full_scale, "cropLetterboxScale": crop_scale,
            "viewZoom": round(crop_scale / full_scale, 3),
            "maxDiffPx": ttc_dev_px(steady, shifted)}


def ttc_run(backend, frame_bgr):
    """单后端：连续 FRAMES 次 detect()，逐帧记录路径/耗时，稳态关键点 = 末帧。"""
    tracker = trk.HandTracker(backend=backend)
    h, w = frame_bgr.shape[:2]
    times, paths, calls = [], [], []
    hits, first_kps, last_out = 0, None, None
    for idx in range(FRAMES):
        out = tracker.detect(frame_bgr)
        times.append(float(tracker.infer_ms))
        paths.append(tracker.last_path)
        calls.append(int(tracker.infer_calls))
        if out:
            hits += 1
            last_out = out[0]
            if idx == 0:
                first_kps = np.array(out[0]["kps"], dtype=np.float32, copy=True)
    kps = None if last_out is None else np.array(last_out["kps"], dtype=np.float32, copy=True)
    roi = [int(v) for v in tracker.roi] if tracker.roi else None
    row = {"backend": backend, "providers": list(tracker.providers),
           "model": os.path.basename(str(tracker.model_path)), "frames": FRAMES,
           "detectedFrames": hits, "hit": bool(hits == FRAMES),
           "kps21": bool(kps is not None and kps.shape == (21, 3)
                         and bool(np.isfinite(kps).all())),
           "strongCount": int((kps[:, 2] >= di.GATE_STRONG).sum()) if kps is not None else 0,
           "inferMs": {"median": round(statistics.median(times), 2), "min": round(min(times), 2),
                       "max": round(max(times), 2)},
           "inferCallsMedian": statistics.median(calls),
           "lastPath": tracker.last_path,
           "paths": {k: paths.count(k) for k in sorted(set(paths), key=str)},
           "pathSeq": paths[:6],
           "roi": roi,
           "weak": bool(tracker.weak), "gate": list(tracker.gate_reasons)[:3],
           "kpsScoreMean": round(float(kps[:, 2].mean()), 4) if kps is not None else None,
           "kpsScoreMin": round(float(kps[:, 2].min()), 4) if kps is not None else None,
           "firstFramePath": paths[0],
           "quant": (ttc_letterbox_quant(roi[2] - roi[0], roi[3] - roi[1]) if roi
                     else ttc_letterbox_quant(w, h))}
    row["kps"] = None if kps is None else [[round(float(p[0]), 2), round(float(p[1]), 2),
                                            round(float(p[2]), 4)] for p in kps]
    return row, kps, first_kps


def ttc_dump(res):
    """完整结果落盘 .dev/（cpu 与 trt 两套文件名互不覆盖），末行 JSON 只留摘要与路径。"""
    name = "trt_track_check_trt.json" if res.get("tensorrt") else "trt_track_check_cpu.json"
    path = os.path.join(ROOT, ".dev", name)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        res["evidence"] = ".dev/" + name
    except OSError as exc:
        res["errors"].append({"stage": "write evidence", "type": type(exc).__name__,
                              "text": str(exc)[:200]})


def main():
    res = {"ok": False, "image": "tests/fixtures/hand.png", "frames": FRAMES,
           "python": "%d.%d.%d" % sys.version_info[:3], "onnxruntime": None,
           "tensorrt": None, "providers": [], "backends": [], "results": {},
           "maxDiffPx": {}, "maxDiffAllPx": None, "vsDetectImage": {}, "errors": [], "notes": []}
    try:
        frame_bgr, frame_rgb, size = ttc_load()
        res["frameSize"] = size
        res["flipTTA"] = di.flip_tta_enabled()
        try:
            import onnxruntime as ort
            res["onnxruntime"] = ort.__version__
            res["providers"] = list(ort.get_available_providers())
        except Exception as exc:                              # noqa: BLE001
            res["errors"].append({"stage": "import onnxruntime", "type": type(exc).__name__,
                                  "text": str(exc)[:300]})
        ready, why = ttc_trt_ready()
        res["trtReady"] = {"ok": bool(ready), "why": why}
        want = ["cpu"]
        if ready:
            try:
                trt, info = ttc_trt_import()
            except Exception as exc:                          # noqa: BLE001 - 原文上报，仍跑 cpu
                res["errors"].append({"stage": "trt_backend.trt_import",
                                      "type": type(exc).__name__, "text": str(exc)[:800],
                                      "traceback": traceback.format_exc()[-900:]})
            else:
                res["tensorrt"] = trt.__version__
                res["dllChecks"] = ttc_dll_probe(info)
                eng = sorted(f for f in os.listdir(ENGINES_DIR) if f.endswith(".engine"))
                res["notes"].append("engines=" + (",".join(eng) or "无"))
                want.extend(TRT_BACKENDS)
        res["backends"] = want

        steady, firsts = {}, {}
        for backend in want:
            try:
                row, kps, first_kps = ttc_run(backend, frame_bgr)
            except Exception as exc:                          # noqa: BLE001 - 单路失败不中断
                res["errors"].append({"stage": backend, "type": type(exc).__name__,
                                      "text": str(exc)[:800],
                                      "traceback": traceback.format_exc()[-900:]})
                continue
            res["results"][backend] = row
            steady[backend], firsts[backend] = kps, first_kps

        if steady:
            base = steady.get("cpu")
            for name, kps in steady.items():
                if name == "cpu":
                    continue
                res["maxDiffPx"]["cpu_vs_" + name] = ttc_dev_px(base, kps)
            for i, a in enumerate(list(steady)):
                for b in list(steady)[i + 1:]:
                    res["maxDiffPx"]["%s_vs_%s" % (a, b)] = ttc_dev_px(steady[a], steady[b])
            vals = [v for v in res["maxDiffPx"].values() if v is not None]
            res["maxDiffAllPx"] = max(vals) if vals else None

        try:                                                  # detect_image 整帧路径作偏差基准
            di_kps, di_meta = di.run_onnx(frame_rgb, MODEL)
            res["vsDetectImage"] = {"onnx": di_meta.get("onnx"), "flipTTA": di_meta.get("flipTTA"),
                                    "detectImageKps": di_kps}
            for name in steady:
                row = res["results"].get(name) or {}
                res["vsDetectImage"][name] = {
                    "fullFirstFrameMaxDiffPx": ttc_dev_px(firsts.get(name), di_kps),
                    "roiSteadyMaxDiffPx": ttc_dev_px(steady.get(name), di_kps),
                    "roiSteadyGroups": ttc_group_dev(steady.get(name), di_kps),
                    "fullFirstFrameGroups": ttc_group_dev(firsts.get(name), di_kps)}
                if row.get("roi"):
                    res["vsDetectImage"][name]["cropProbe"] = ttc_crop_probe(
                        frame_bgr, row["roi"], steady.get(name))
        except Exception as exc:                              # noqa: BLE001
            res["errors"].append({"stage": "detect_image.run_onnx", "type": type(exc).__name__,
                                  "text": str(exc)[:600],
                                  "traceback": traceback.format_exc()[-700:]})

        res["ok"] = bool(res["results"].get("cpu", {}).get("hit")) and not res["errors"]
        if ready:
            res["ok"] = bool(res["ok"] and res["results"].get("trt-fp32", {}).get("hit")
                             and res["results"].get("trt-fp16", {}).get("hit"))
        ttc_dump(res)
    except Exception as exc:                                  # noqa: BLE001
        res["errors"].append({"stage": "main", "type": type(exc).__name__, "text": str(exc)[:800],
                              "traceback": traceback.format_exc()[-1200:]})
    print(json.dumps(res, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
