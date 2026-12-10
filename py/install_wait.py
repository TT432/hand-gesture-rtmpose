"""授权范围内等待：轮询 venv/site-packages 与 pyinstall.pid，最长 280s，输出一行 JSON。

只为减少等待轮次（py_run 单次可覆盖 ~4.5 分钟），不改变 pip 任务本身。
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, ".venv", "Lib", "site-packages")
PIDFILE = os.path.join(ROOT, ".dev", "pyinstall.pid")
WATCH = ("numpy", "onnxruntime", "cv2", "PIL", "numpy.libs")
CAP_SEC = 100.0


def snapshot():
    try:
        names = os.listdir(SITE)
    except OSError:
        names = []
    return [n for n in WATCH if n in names]


def pid_alive():
    try:
        with open(PIDFILE, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read().strip()
    except OSError:
        return False, None
    pid = int(raw) if raw.isdigit() else None
    return os.path.exists(PIDFILE), pid


def main():
    t0 = time.time()
    seen0 = snapshot()
    seen = seen0
    pidfile, pid = pid_alive()
    while time.time() - t0 < CAP_SEC:
        time.sleep(5)
        seen = snapshot()
        pidfile, pid = pid_alive()
        if seen != seen0 or not pidfile:
            break
    print(json.dumps({
        "waitedMs": int((time.time() - t0) * 1000),
        "sitePackagesSeen": seen,
        "pidFilePresent": pidfile,
        "pid": pid,
        "changed": seen != seen0,
    }, ensure_ascii=True))


if __name__ == "__main__":
    main()
