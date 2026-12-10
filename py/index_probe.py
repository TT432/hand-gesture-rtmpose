"""索引目录体检：拉取 OpenMMLab onnx_sdk 目录页，报告 HTTP/长度/zip 链接与片段。"""
import json
import re
import urllib.request

SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"


def main():
    out = {"ok": False, "http": None, "len": 0, "zipCount": 0, "zips": [], "error": None}
    try:
        req = urllib.request.Request(SDK_INDEX, headers={"User-Agent": "gesture-hand-probe/1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            out["http"] = resp.status
            out["contentType"] = resp.headers.get("Content-Type")
            body = resp.read()
        text = body.decode("utf-8", "replace")
        out["len"] = len(text)
        out["head"] = text[:300]
        zips = re.findall(r'href="([^"]*\.zip)"', text)
        out["zipCount"] = len(zips)
        out["zips"] = zips[:40]
        out["hand"] = [z for z in zips if "hand" in z.lower()][:20]
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    print(json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
