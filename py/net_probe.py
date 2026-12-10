"""网络吞吐诊断：20 秒内尽量下载 numpy 的 cp313 win_amd64 wheel，报 HTTP 状态与 kB/s。"""
import json
import sys
import time
import urllib.request

PKG = "numpy"
VER = "2.5.5"
CAP_SEC = 20.0


def main():
    out = {"ok": False, "url": None, "http": None, "bytes": 0, "kBps": 0.0, "error": None}
    try:
        meta = urllib.request.urlopen(
            "https://pypi.org/pypi/%s/%s/json" % (PKG, VER), timeout=20).read()
        files = json.loads(meta)["urls"]
        wheel = [f for f in files
                 if f["filename"].endswith(".whl") and "cp313" in f["filename"]
                 and "win_amd64" in f["filename"]][0]
        out["url"] = wheel["url"]
        out["size"] = wheel["size"]
        req = urllib.request.Request(wheel["url"], headers={"User-Agent": "gesture-hand-probe/1"})
        t0 = time.time()
        total = 0
        with urllib.request.urlopen(req, timeout=30) as resp:
            out["http"] = resp.status
            while time.time() - t0 < CAP_SEC:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                total += len(chunk)
        dt = max(1e-6, time.time() - t0)
        out["bytes"] = total
        out["kBps"] = round(total / 1024.0 / dt, 1)
        out["complete"] = total >= wheel["size"]
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__ + ": " + str(exc)[:200]
    print(json.dumps(out, ensure_ascii=True))
    sys.exit(0)


if __name__ == "__main__":
    main()
