"""模型分片下载器（每轮 ≤85s，可续传）：从 OpenMMLab onnx_sdk 抓 hand5 RTMPose zip。

单次 py_run 受宿主 120s 兜底，故不能一次下完时用 Range 续传；完整后解出 .onnx 供 detect_image 复用。
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "py", "models")
# 缓存按键**确切文件名**判断：py/models/ 里同时存在检测模型 rtmdet_hand.onnx 与关键点模型 end2end.onnx
# （zip 内条目名就叫 end2end.onnx，py/trt_build.py 只认这个名字）。旧口径「目录里存在任何 .onnx 就算
# 缓存」会让先跑 py/hand_det_fetch.py 的克隆永远拿不到 end2end.onnx → trt_build 必败。
ONNX_NAME = "end2end.onnx"
SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
DIRECT_ZIP = ("rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip")
BUDGET_SEC = 85.0
CHUNK = 64 * 1024


def cache_state(models_dir=None):
    """关键点模型缓存状态：只看确切文件名 ONNX_NAME，且要求非零字节。"""
    d = models_dir or MODELS_DIR
    path = os.path.join(d, ONNX_NAME)
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    others = []
    if os.path.isdir(d):
        try:
            others = sorted(f for f in os.listdir(d) if f.endswith(".onnx"))
        except OSError:
            others = []
    return {"name": ONNX_NAME, "path": path, "cached": size > 0, "bytes": size,
            "modelsDir": d, "otherOnnx": others}


def pick_zip():
    """索引页返回空体（实测 200/0 字节），故直接回落到官方直链文件名。"""
    try:
        req = urllib.request.Request(SDK_INDEX, headers={"User-Agent": "gesture-hand-probe/1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, body = resp.status, resp.read()
        hrefs = re.findall(r'href="([^"]+\.zip)"', body.decode("utf-8", "replace"))
        hand = [h for h in hrefs if "hand5" in h.lower()]
        if hand:
            hand.sort(key=lambda h: (0 if "rtmpose-m" in h else 1, len(h)))
            return status, hand[0].split("/")[-1], len(hrefs)
        return status, DIRECT_ZIP, len(hrefs)
    except Exception:  # noqa: BLE001 - 索引不可用不阻塞，走直链
        return None, DIRECT_ZIP, 0


def main():
    out = {"ok": False, "stage": "init", "url": None, "indexHttp": None, "zip": None,
           "total": None, "have": 0, "gotThisRun": 0, "kBps": 0.0, "complete": False,
           "sha256": None, "onnx": None, "error": None}
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        state = cache_state()
        out["cache"] = state
        if state["cached"]:
            out.update({"ok": True, "stage": "cached", "complete": True, "onnx": state["path"]})
            print(json.dumps(out, ensure_ascii=True))
            return

        status, zip_rel, n_href = pick_zip()
        url = SDK_INDEX + zip_rel
        out.update({"indexHttp": status, "zip": zip_rel, "url": url, "hrefs": n_href,
                    "stage": "download"})
        part = os.path.join(MODELS_DIR, zip_rel + ".part")
        have = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": "gesture-hand-probe/1"}
        if have:
            headers["Range"] = "bytes=%d-" % have
        req = urllib.request.Request(url, headers=headers)
        t0 = time.time()
        got = 0
        with urllib.request.urlopen(req, timeout=30) as resp:
            out["http"] = resp.status
            total = resp.headers.get("Content-Length")
            if total is not None and resp.status == 206:
                out["total"] = have + int(total)
            elif total is not None:
                out["total"] = int(total)
            mode = "ab" if resp.status == 206 and have else "wb"
            if mode == "wb":
                have = 0
            with open(part, mode) as fh:
                while time.time() - t0 < BUDGET_SEC:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    got += len(chunk)
        have = os.path.getsize(part)
        dt = max(1e-6, time.time() - t0)
        out.update({"have": have, "gotThisRun": got, "kBps": round(got / 1024.0 / dt, 1)})
        if out["total"] and have >= out["total"]:
            with open(part, "rb") as fh:
                blob = fh.read()
            out["sha256"] = hashlib.sha256(blob).hexdigest()
            out["complete"] = True
            final = os.path.join(MODELS_DIR, zip_rel)
            os.replace(part, final)
            with zipfile.ZipFile(final) as zf:
                names = [n for n in zf.namelist() if n.endswith(".onnx")]
                if not names:
                    raise RuntimeError("zip has no .onnx: " + ",".join(zf.namelist()[:20]))
                with zf.open(sorted(names, key=len)[0]) as src:
                    target = os.path.join(MODELS_DIR, os.path.basename(sorted(names, key=len)[0]))
                    with open(target, "wb") as dst:
                        dst.write(src.read())
            out["onnx"] = target
            out["stage"] = "done"
        else:
            out["stage"] = "partial"
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    print(json.dumps(out, ensure_ascii=True))
    sys.exit(0)


if __name__ == "__main__":
    main()
