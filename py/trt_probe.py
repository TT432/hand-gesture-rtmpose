"""TensorRT 运行期 DLL / python 绑定诊断：只回答「现在缺什么」，不建 engine、不装包、不写盘。

DLL 目录解析：优先 py/trt_dll_dir.txt 首行（存在时），否则按序探测候选目录，命中含 nvinfer*.dll
的目录后 os.add_dll_directory() 注册并把该目录前置进本进程 PATH（脚本内自理，不依赖工具注入）。
末行输出一行 JSON（probe 读末行）：
{ok, dll_dir, nvinfer_dlls, other_dlls, import_tensorrt:{ok,error}, trt_version, fp16,
 gpu_name, gpu_mem_mib, cuda_version, notes}
"""
import ctypes
import glob
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
_DLL_DIR_FILE = os.path.join(ROOT, "py", "trt_dll_dir.txt")
_DLL_CANDIDATES = (r"E:\____手势识别\third_party\TensorRT\lib",
                   r"E:\____手势识别\third_party\TensorRT\bin",
                   r"C:\Program Files\TensorRT\lib",
                   r"C:\Program Files\TensorRT\bin",
                   r"C:\TensorRT\lib")


def _resolve_trt_dll_dir():
    """返回 {dir, source, nvinfer, addDllDirectory, handle, tried}；未命中时 dir=None 且 tried 含原因。"""
    cands, tried = [], []
    try:
        with open(_DLL_DIR_FILE, "r", encoding="utf-8-sig") as fh:
            first = (fh.readline() or "").strip().strip('"').strip("'")
        if first:
            cands.append((os.path.expanduser(os.path.expandvars(first)), "trt_dll_dir.txt"))
        else:
            tried.append(_DLL_DIR_FILE + " 首行为空")
    except OSError as exc:
        tried.append("%s: %s" % (_DLL_DIR_FILE, getattr(exc, "strerror", None) or type(exc).__name__))
    cands.extend((d, "candidate") for d in _DLL_CANDIDATES)
    for path, origin in cands:
        if not os.path.isdir(path):
            tried.append(path + " 不存在")
            continue
        hits = sorted(glob.glob(os.path.join(path, "nvinfer*.dll")))
        if not hits:
            tried.append(path + " 无 nvinfer*.dll")
            continue
        try:
            handle = os.add_dll_directory(path)      # 句柄必须活到进程结束，随结果持有
        except (OSError, AttributeError):
            handle = None
        os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        return {"dir": path, "source": origin, "nvinfer": [os.path.basename(h) for h in hits],
                "addDllDirectory": bool(handle), "handle": handle, "tried": tried}
    return {"dir": None, "source": None, "nvinfer": [], "addDllDirectory": False,
            "handle": None, "tried": tried}


_DLL = _resolve_trt_dll_dir()


def _cuda_dirs():
    out = [CUDA_BIN]
    for key in ("CUDA_PATH", "CUDA_PATH_V12_6"):
        val = os.environ.get(key)
        if val:
            out.append(os.path.join(val, "bin"))
    out.extend(glob.glob(os.path.join(ROOT, ".venv-trt", "Lib", "site-packages", "tensorrt_libs*")))
    if _DLL["dir"]:
        out.extend([_DLL["dir"], os.path.dirname(_DLL["dir"])])
    seen, uniq = set(), []
    for d in out:
        if d and os.path.isdir(d) and d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
    return uniq


def _cudart():
    dirs = _cuda_dirs()
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):
            pass
    for d in dirs:
        for name in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"):
            cand = os.path.join(d, name)
            if os.path.isfile(cand):
                return ctypes.WinDLL(cand)
    return None


def _ver(lib, fn, info):
    """cudaRuntimeGetVersion / cudaDriverGetVersion -> "12.6"。"""
    try:
        v = ctypes.c_int(0)
        getattr(lib, fn)(ctypes.byref(v))
        return "%d.%d" % (v.value // 1000, (v.value % 1000) // 10)
    except Exception:                                     # noqa: BLE001
        info.setdefault("errors", []).append(fn + " failed")
        return None


def _gpu():
    info = {"gpu_name": None, "gpu_mem_mib": None, "cuda_version": None,
            "deviceCount": None, "cudaDriver": None, "cudart": None, "error": None}
    try:
        lib = _cudart()
        if lib is None:
            info["error"] = "cudart64_1x.dll 未找到，已搜索: " + " | ".join(_cuda_dirs())
            return info
        info["cudart"] = os.path.basename(lib._name)
        info["cudaDriver"] = _ver(lib, "cudaDriverGetVersion", info)
        info["cuda_version"] = _ver(lib, "cudaRuntimeGetVersion", info)
        n = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(n)) != 0 or n.value <= 0:
            info["error"] = "cudaGetDeviceCount -> %d" % n.value
            return info
        info["deviceCount"] = int(n.value)
        prop = ctypes.create_string_buffer(16384)        # cudaDeviceProp：只读开头的 char name[256]
        if lib.cudaGetDeviceProperties(ctypes.byref(prop), ctypes.c_int(0)) == 0:
            info["gpu_name"] = prop.value.decode("utf-8", "replace")
        free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
        if lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            info["gpu_mem_mib"] = round(total.value / (1 << 20), 1)
    except Exception as exc:                              # noqa: BLE001
        info["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:400])
    return info


def _other_dlls(roots):
    """cudnn* / cublas* / cudart* 的实际命中文件名（去重、保序）。"""
    seen, out = set(), []
    for d in roots:
        for pat in ("cudnn*.dll", "cublas*.dll", "cudart*.dll"):
            for hit in sorted(glob.glob(os.path.join(d, pat))):
                base = os.path.basename(hit)
                if base.lower() not in seen:
                    seen.add(base.lower())
                    out.append(base)
    return out


def _import_trt():
    """{ok, error}；失败时 error 抄完整异常原文（含缺失 DLL 名 / WinError / traceback）。"""
    try:
        import tensorrt as trt
    except BaseException as exc:                          # noqa: BLE001 - 原文必须原样保留
        import traceback

        parts = ["%s: %s" % (type(exc).__name__, str(exc))]
        for attr in ("winerror", "filename"):
            val = getattr(exc, attr, None)
            if val:
                parts.append("[%s=%s]" % (attr, val))
        parts.append("traceback=" + traceback.format_exc())
        return {"ok": False, "error": "  ".join(parts)}, None
    return {"ok": True, "error": None}, trt


def main():
    t0 = time.perf_counter()
    notes = []
    gpu = _gpu()
    roots = ([_DLL["dir"]] if _DLL["dir"] else []) + _cuda_dirs()
    notes.append("candidates: %s" % ("; ".join(_DLL["tried"]) or "全部命中"))
    if _DLL["dir"]:
        notes.append("dllDirSource=%s addDllDirectory=%s；该目录已前置进本进程 PATH"
                     % (_DLL["source"], _DLL["addDllDirectory"]))
        python_roots = [os.path.dirname(_DLL["dir"]), os.path.join(os.path.dirname(_DLL["dir"]), "python")]
        pkgs = [p for p in python_roots if os.path.isdir(os.path.join(p, "tensorrt"))]
        wheels = [os.path.basename(w) for p in python_roots
                  for w in sorted(glob.glob(os.path.join(p, "tensorrt*.whl")))]
        notes.append("zip 自带 python 包: %s；wheel: %s（本脚本不 pip 安装）"
                     % ("; ".join(pkgs) or "未找到", "; ".join(wheels) or "未找到"))
    else:
        notes.append("未解析到 TRT DLL 目录，PATH 未改动；解压 zip 到候选目录或写 py/trt_dll_dir.txt 即可")

    site = os.path.join(ROOT, ".venv-trt", "Lib", "site-packages")
    trunks = sorted(os.path.basename(p) for p in glob.glob(os.path.join(site, "tensorrt*")))
    notes.append(".venv-trt/site-packages 里的 tensorrt* : %s" % (", ".join(trunks) or "无"))
    try:
        import tensorrt_bindings  # noqa: F401
        notes.append("import tensorrt_bindings: ok")
    except BaseException as exc:                          # noqa: BLE001 - 缺 DLL 原文
        notes.append("import tensorrt_bindings: %s: %s" % (type(exc).__name__, str(exc)))

    imp, trt = _import_trt()
    trt_version = fp16 = None
    if trt is not None:
        trt_version = getattr(trt, "__version__", None)
        try:
            builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
            fp16 = bool(builder.platform_has_fp16)
        except Exception as exc:                          # noqa: BLE001
            notes.append("platform_has_fp16 读取失败: %s: %s" % (type(exc).__name__, str(exc)[:300]))
    else:
        notes.append("import tensorrt 失败，逐项比对 error 里的缺失 DLL 名与 zip 是否已解压到候选目录")

    result = {"ok": bool(imp["ok"]), "dll_dir": _DLL["dir"],
              "nvinfer_dlls": _DLL["nvinfer"], "other_dlls": _other_dlls(roots),
              "import_tensorrt": imp, "trt_version": trt_version, "fp16": fp16,
              "gpu_name": gpu["gpu_name"], "gpu_mem_mib": gpu["gpu_mem_mib"],
              "cuda_version": gpu["cuda_version"], "notes": notes}
    result["notes"].append("python=%s platform=%s" % (platform.python_version(), platform.platform()))
    result["notes"].append("cudart=%s driverCUDA=%s deviceCount=%s gpuError=%s"
                           % (gpu["cudart"], gpu["cudaDriver"], gpu["deviceCount"], gpu["error"]))
    result["notes"].append("ok 仅表示 import tensorrt 成功；wallMs=%d"
                           % int((time.perf_counter() - t0) * 1000))
    print(json.dumps(result, ensure_ascii=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
