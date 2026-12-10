"""GPU 通道实测：真建 session 才算可用，并抓 ORT 原生 stderr 原文（Windows 下是 UTF-16）。

A) 严格只给 CUDAExecutionProvider → 若 DLL 缺失会静默回落到 CPU，此时把 fd 2 的原文落盘。
B) CUDA + CPU 回落组合 → 记录 sess.get_providers() 实际 EP 与 10 次均值。
输出一行 JSON（probe 模式读末行）；错误原文写 py/gpu-provider-error.txt。
"""
import json
import os
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "py", "models")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
ERR_OUT = os.path.join(ROOT, "py", "gpu-provider-error.txt")
ERR_RAW = os.path.join(ROOT, ".dev", "gpu_stderr_raw.bin")
MAX_LINES = 20
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def find_model():
    for dirpath, _d, files in os.walk(MODELS_DIR):
        for f in sorted(files):
            if f.endswith(".onnx"):
                return os.path.join(dirpath, f)
    return None


def decode_err(raw):
    """ORT 在 Windows 用宽字符写 fd2，字节流里混着 \\x00；先按 utf-16-le 解，再兜底 utf-8。"""
    text = raw.decode("utf-16-le", "replace") if b"\x00" in raw else raw.decode("utf-8", "replace")
    text = ANSI.sub("", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-MAX_LINES:]


def capture(callback):
    """把进程 fd 2 临时指向文件，跑 callback，回来解码出末 N 行并落成 UTF-8 文本。"""
    saved = os.dup(2)
    try:
        with open(ERR_RAW, "wb") as fh:
            os.dup2(fh.fileno(), 2)
            try:
                callback()
            finally:
                os.dup2(saved, 2)
    finally:
        os.close(saved)
    with open(ERR_RAW, "rb") as fh:
        lines = decode_err(fh.read())
    with open(ERR_OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return lines


def main():
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    out = {"ok": False, "ort": ort.__version__, "available": list(ort.get_available_providers()),
           "strictCuda": None, "fallback": None, "stderrLines": [], "error": None}
    model = find_model()
    out["model"] = os.path.relpath(model, ROOT).replace("\\", "/") if model else None

    def strict():
        rec = {"requested": ["CUDAExecutionProvider"]}
        try:
            sess = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
            rec["ok"] = True
            rec["providers"] = sess.get_providers()
        except Exception as exc:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = type(exc).__name__ + ": " + str(exc)[:600]
        out["strictCuda"] = rec

    out["stderrLines"] = capture(strict)

    try:
        import detect_image as di

        with Image.open(IMG) as pil:
            img = np.asarray(pil.convert("RGB"))
        canvas, _tf = di.letterbox(img)
        rec_b = {"requested": ["CUDAExecutionProvider", "CPUExecutionProvider"]}
        sess = ort.InferenceSession(model, providers=rec_b["requested"])
        rec_b["ok"] = True
        rec_b["providers"] = sess.get_providers()
        inp = sess.get_inputs()[0]
        name, tensor = di_feed(canvas, inp)
        sess.run(None, {name: tensor})
        t0 = time.perf_counter()
        for _ in range(10):
            sess.run(None, {name: tensor})
        rec_b["meanMs10"] = round((time.perf_counter() - t0) * 1000.0 / 10.0, 2)
        out["fallback"] = rec_b
        out["effectiveProvider"] = (rec_b["providers"] or ["?"])[0]
        out["cudaUsable"] = "CUDAExecutionProvider" in (rec_b["providers"] or [])
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        out["error"] = type(exc).__name__ + ": " + str(exc)[:400]
        out["traceback"] = traceback.format_exc()[-1200:]
    out["errorFile"] = os.path.relpath(ERR_OUT, ROOT).replace("\\", "/")
    print(json.dumps(out, ensure_ascii=True))


def di_feed(canvas, inp):
    """按输入类型/布局把 letterbox 画布变成张量。"""
    import numpy as np

    rgb = canvas.astype("float32")
    if "uint8" in inp.type:
        feed = rgb.astype("uint8")
    else:
        feed = (rgb - np.array([123.675, 116.28, 103.53], dtype="float32")) / \
               np.array([58.395, 57.12, 57.375], dtype="float32")
    shape = list(inp.shape)
    if len(shape) == 4 and shape[-1] == 3:
        return inp.name, feed[None, ...]
    return inp.name, np.transpose(feed, (2, 0, 1))[None, ...]


if __name__ == "__main__":
    main()
