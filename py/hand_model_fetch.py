"""hand5 小模型候选：上游 README/配置目录取证 + 最多 3 个候选 zip 直链探测。

命中 200 时下载并解出 .onnx 到 py/models/<name>/；失败逐个记录 HTTP 状态。
输出一行 JSON。
"""
import io
import json
import os
import re
import urllib.error
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "py", "models")
SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
GH = "https://api.github.com/repos/open-mmlab/mmpose/contents/"
CANDIDATES = [
    "rtmpose-s_simcc-hand5_pt-aic-coco_210e-256x256.zip",
    "rtmpose-t_simcc-hand5_pt-aic-coco_210e-256x256.zip",
    "rtmpose-s_simcc-hand5_pt-aic-coco_210e-256x192.zip",
]
UA = {"User-Agent": "gesture-hand-probe/1"}


def fetch(url, method="GET", timeout=25, limit=None):
    req = urllib.request.Request(url, headers=UA, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read() if method != "HEAD" else b""
            if limit and len(body) > limit:
                body = body[:limit]
            return {"http": resp.status, "bytes": len(body), "body": body}
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "bytes": 0, "body": b"", "err": "HTTPError"}
    except Exception as exc:  # noqa: BLE001
        return {"http": None, "bytes": 0, "body": b"",
                "err": type(exc).__name__ + ": " + str(exc)[:160]}


def dir_listing(path):
    r = fetch(GH + path)
    names = []
    try:
        data = json.loads(r["body"].decode("utf-8"))
        if isinstance(data, list):
            names = sorted(d.get("name", "") for d in data)
    except Exception:  # noqa: BLE001
        pass
    return {"path": path, "http": r["http"], "names": names}


def main():
    out = {"ok": True, "dirs": [], "readmeHandSection": [], "candidates": [], "downloaded": []}

    out["dirs"].append(dir_listing("configs/hand_2d_keypoint/rtmpose"))
    out["dirs"].append(dir_listing("configs/hand_2d_keypoint/rtmpose/hand5"))

    rd = fetch("https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/README.md")
    text = rd["body"].decode("utf-8", "replace")
    out["readmeHttp"] = rd["http"]
    out["readmeChars"] = len(text)
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if "hand5" in ln.lower():
            lo = max(0, i - 1)
            out["readmeHandSection"].append("L%d: %s" % (i + 1, ln.strip()[:260]))

    for rel in CANDIDATES:
        url = SDK_INDEX + rel
        rec = {"zip": rel, "url": url}
        head = fetch(url, method="HEAD")
        rec["headHttp"] = head["http"]
        if head.get("err"):
            rec["headErr"] = head["err"]
        rec["contentLength"] = None
        if head["http"] == 200:
            get = fetch(url, timeout=90)
            rec["getHttp"] = get["http"]
            rec["bytes"] = get["bytes"]
            if get["http"] == 200 and get["bytes"] > 0:
                dest = os.path.join(MODELS_DIR, rel.split("_")[0])
                os.makedirs(dest, exist_ok=True)
                with zipfile.ZipFile(io.BytesIO(get["body"])) as zf:
                    names = [n for n in zf.namelist() if n.endswith(".onnx")]
                    if names:
                        onnx = sorted(names, key=len)[0]
                        target = os.path.join(dest, os.path.basename(onnx))
                        with open(target, "wb") as fh:
                            fh.write(zf.read(onnx))
                        rec["onnx"] = os.path.relpath(target, ROOT).replace("\\", "/")
                        rec["onnxBytes"] = os.path.getsize(target)
                        out["downloaded"].append(rec["onnx"])
        out["candidates"].append(rec)

    print(json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
