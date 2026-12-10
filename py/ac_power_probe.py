"""供电与 GPU 频率取证：ctypes GetSystemPowerStatus + nvidia-smi 原文。

只读：不写配置、不改 engine、不动模型。末行一行 JSON（probe 读末行）；
nvidia-smi 的 stdout 原文放在 nvidiaSmiRaw，便于直接贴进文档。
"""
import ctypes
import json
import subprocess
import sys
from ctypes import wintypes

SMI_QUERY = "clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu"
SMI_CMD = ["nvidia-smi", "--query-gpu=" + SMI_QUERY, "--format=csv"]


class acp_PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", wintypes.BYTE),
                ("BatteryFlag", wintypes.BYTE),
                ("BatteryLifePercent", wintypes.BYTE),
                ("SystemStatusFlag", wintypes.BYTE),
                ("BatteryLifeTime", wintypes.DWORD),
                ("BatteryFullLifeTime", wintypes.DWORD)]


def acp_power():
    """GetSystemPowerStatus 原文：ACLineStatus 1=接电 0=电池 255=未知。"""
    st = acp_PowerStatus()
    ok = bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)))
    return {"callOk": ok, "getLastError": ctypes.get_last_error(),
            "ACLineStatus": int(st.ACLineStatus),
            "acOnline": int(st.ACLineStatus) == 1,
            "BatteryFlag": int(st.BatteryFlag),
            "BatteryLifePercent": int(st.BatteryLifePercent),
            "SystemStatusFlag": int(st.SystemStatusFlag),
            "BatteryLifeTimeSec": int(st.BatteryLifeTime),
            "BatteryFullLifeTimeSec": int(st.BatteryFullLifeTime)}


def acp_smi():
    """nvidia-smi 原文（stdout/stderr/returncode 全留）。"""
    rec = {"cmd": " ".join(SMI_CMD), "ok": False, "stdout": "", "stderr": "",
           "returncode": None, "parsed": None}
    try:
        cp = subprocess.run(SMI_CMD, capture_output=True, text=True, timeout=25,
                            encoding="utf-8", errors="replace")
        rec.update({"returncode": cp.returncode, "stdout": cp.stdout.strip(),
                    "stderr": cp.stderr.strip(), "ok": cp.returncode == 0})
    except BaseException as exc:                      # noqa: BLE001 - 原文回传
        rec["stderr"] = "%s: %s" % (type(exc).__name__, exc)
        return rec
    lines = [ln for ln in rec["stdout"].splitlines() if ln.strip()]
    if len(lines) >= 2:
        head = [h.strip() for h in lines[0].split(",")]
        vals = [v.strip() for v in lines[1].split(",")]
        rec["parsed"] = dict(zip(head, vals))
        try:
            cur = float(rec["parsed"]["clocks.sm"].split()[0])
            mx = float(rec["parsed"]["clocks.max.sm"].split()[0])
            rec["smClockRatio"] = round(cur / mx, 4) if mx else None
        except (KeyError, ValueError):
            rec["smClockRatio"] = None
    return rec


def main():
    out = {"python": "%d.%d.%d" % sys.version_info[:3], "power": acp_power(),
           "gpu": acp_smi(), "errors": []}
    if not out["power"]["callOk"]:
        out["errors"].append("GetSystemPowerStatus 调用返回 0")
    if not out["gpu"]["ok"]:
        out["errors"].append("nvidia-smi 失败: " + (out["gpu"]["stderr"] or "?")[:400])
    out["onAC"] = bool(out["power"]["acOnline"])
    print(json.dumps(out, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
