"""用 TensorRT python API 把 py/models/end2end.onnx 造成 fp32 / fp16 两个 engine。

TRT 11 口径：Builder / OnnxParser / BuilderConfig + build_serialized_network；
workspace 走 MemoryPoolType.WORKSPACE。BuilderFlag 已删掉 FP16（22 个成员里没有精度位，
见 py/trt_api_probe.py 的实枚举），所以 fp16 走两条腿：
 a) 若 BuilderFlag 里日后又出现精度位 → 直接 set_flag；
 b) 否则按 strongly-typed 口径：把 ONNX 权重/值类型整体转 float16（py/trt_fp16_onnx.py，
    写 py/engines/end2end_fp16.onnx，io 仍是 float32），再用
    create_network(1 << NetworkDefinitionCreationFlag.STRONGLY_TYPED) 构建，
    建成后反序列化 engine 统计 HALF 层数，作为「fp16 真生效」的验伪证据。
静态输入 1x3x256x256。
每步失败都带原始异常文本与触发点（py/trt_build.py:行号，运行时由 tb_lineno 取真实行号）；
缺失 DLL 由 PE 导入表逐条比对搜索路径得出，不靠猜。
末行输出一行 JSON（probe 读末行）。
"""
import ctypes
import glob
import json
import os
import platform
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "py")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# 与推理侧共用同一套 DLL 路径解析（py/trt_backend.py）：trt_dll_dir.txt 首行 →
# <ROOT>/third_party/TensorRT/{bin,lib} → PATH 兜底。本文件不再另写一份绝对路径，
# 换目录 clone 后构建与推理仍指向同一处 SDK。
from trt_backend import trt_cuda_dirs, trt_register_dll       # noqa: E402

MODELS_DIR = os.path.join(ROOT, "py", "models")
ENGINES_DIR = os.path.join(ROOT, "py", "engines")
ONNX = os.path.join(MODELS_DIR, "end2end.onnx")
FP16_ONNX = os.path.join(ENGINES_DIR, "end2end_fp16.onnx")
WORKSPACE_BYTES = 1 << 30
INPUT_SHAPE = (1, 3, 256, 256)
PRECISIONS = ("fp32", "fp16")
_SELF = "py/trt_build.py:%d"


def _src(depth=1):
    """异常捕获处的真实文件行号（默认取直接调用 _src() 的那一行）。"""
    try:
        return _SELF % sys._getframe(depth).f_lineno
    except Exception:                                     # noqa: BLE001
        return "py/trt_build.py:?"


def _err(stage, exc, where=None):
    """统一错误记录：阶段 + 触发点 + 类型 + 原文 + traceback 尾部。"""
    tb = ""
    try:
        tb = traceback.format_exc()
    except Exception:                                     # noqa: BLE001
        pass
    lineno = None
    try:
        lineno = sys.exc_info()[2].tb_lineno
    except Exception:                                     # noqa: BLE001
        pass
    text = str(exc)
    win = getattr(exc, "winerror", None)
    if win:
        text += " [winerror=%s]" % win
    return {"stage": stage, "where": where or (_SELF % (lineno or 0)),
            "type": type(exc).__name__, "text": text[:2000],
            "traceback": tb[-1500:]}


def _resolve_trt_dll_dir():
    """DLL 目录解析直接复用 trt_backend.trt_register_dll()（同一份候选与注册逻辑）。"""
    info = trt_register_dll()
    return {"dir": info["dir"], "source": info["source"], "nvinfer": info["nvinfer"],
            "registered": info.get("registered"), "tried": info["tried"]}


_DLL = _resolve_trt_dll_dir()


def _cuda_dirs():
    """cudart / TRT 搜索目录：trt_backend.trt_cuda_dirs（CUDA_BIN、CUDA_PATH*、TRT 目录）+ tensorrt 包目录。"""
    out = list(trt_cuda_dirs(_DLL["dir"]))
    out.extend(glob.glob(os.path.join(ROOT, ".venv-trt", "Lib", "site-packages", "tensorrt*")))
    if _DLL["dir"]:
        out.append(os.path.dirname(_DLL["dir"]))
    seen, uniq = set(), []
    for d in out:
        if d and os.path.isdir(d) and d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
    return uniq


def _search_dirs():
    """DLL 解析搜索面：TRT bin/lib、CUDA bin、tensorrt 包目录、System32、PATH。"""
    out = list(_cuda_dirs())
    sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
    out.extend([os.path.join(sysroot, "System32"), os.path.join(sysroot, "SysWOW64")])
    out.extend(p for p in os.environ.get("PATH", "").split(os.pathsep) if p)
    seen, uniq = set(), []
    for d in out:
        if d and os.path.isdir(d) and d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
    return uniq


def _pe_imports(path):
    """轻量 PE 导入表：返回该 dll/pyd 依赖的 DLL 名列表（顺带 Read 失败返回空）。"""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] != b"MZ":
        return []
    lfanew = int.from_bytes(data[0x3C:0x40], "little")
    if data[lfanew:lfanew + 4] != b"PE\0\0":
        return []
    coff = lfanew + 4
    nsec = int.from_bytes(data[coff + 2:coff + 4], "little")
    optsz = int.from_bytes(data[coff + 16:coff + 20], "little")
    opt = coff + 20
    dd = opt + (96 if int.from_bytes(data[opt:opt + 2], "little") == 0x10b else 112)
    imp_rva = int.from_bytes(data[dd + 8:dd + 12], "little")
    secs = []
    for i in range(nsec):
        o = opt + optsz + i * 40
        vsz = int.from_bytes(data[o + 8:o + 12], "little")
        va = int.from_bytes(data[o + 12:o + 16], "little")
        rsz = int.from_bytes(data[o + 16:o + 20], "little")
        rp = int.from_bytes(data[o + 20:o + 24], "little")
        secs.append((va, max(vsz, rsz), rp))

    def off_of(rva):
        for va, size, rp in secs:
            if va <= rva < va + size:
                return rva - va + rp
        return None

    out, off = [], off_of(imp_rva) if imp_rva else None
    while off and off + 20 <= len(data):
        name_rva = int.from_bytes(data[off + 12:off + 16], "little")
        no = off_of(name_rva) if name_rva else None
        if no is None:
            break
        end = data.find(b"\0", no)
        out.append(data[no:end if end > 0 else no + 64].decode("ascii", "replace"))
        off += 20
    return out


def _probe_dlls(dirs, targets):
    """对 targets 里的每个 dll/pyd：能否 LoadLibrary + 依赖名 + 全搜索面缺失的依赖。"""
    names = {}
    for d in dirs:
        try:
            for fn in os.listdir(d):
                names.setdefault(fn.lower(), os.path.join(d, fn))
        except OSError:
            continue
    loadable, imports, missing = {}, {}, []
    for path in targets:
        base = os.path.basename(path)
        if base.lower().endswith(".dll"):                 # .pyd 只扫导入表，不主动 LoadLibrary
            try:
                ctypes.WinDLL(path)
                loadable[base] = {"ok": True, "error": None}
            except Exception as exc:                      # noqa: BLE001 - WinError 原文
                loadable[base] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        try:
            deps = _pe_imports(path)
        except Exception:                                 # noqa: BLE001
            deps = []
        imports[base] = deps
        for dep in deps:
            key = dep.lower()
            if key not in names and key not in ("kernel32.dll", "user32.dll", "msvcrt.dll"):
                entry = {"dll": dep, "needed_by": base}
                if entry not in missing:
                    missing.append(entry)
    return {"loadable": loadable, "imports": imports, "missing": missing,
            "searchedDirs": len(dirs)}


def _load_cudart():
    for d in _cuda_dirs():
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):
            pass
    for d in _cuda_dirs():
        for name in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"):
            if os.path.isfile(os.path.join(d, name)):
                return ctypes.WinDLL(os.path.join(d, name))
    return None


def _gpu_info():
    info = {"deviceCount": None, "gpuName": None, "gpuTotalMiB": None,
            "cudaRuntime": None, "cudaDriver": None, "cudart": None, "error": None}
    try:
        lib = _load_cudart()
        if lib is None:
            info["error"] = "cudart64_1x.dll 未找到，已搜: " + " | ".join(_cuda_dirs())
            return info
        info["cudart"] = os.path.basename(lib._name)
        for fn in ("cudaRuntimeGetVersion", "cudaDriverGetVersion", "cudaGetDeviceCount"):
            getattr(lib, fn).argtypes = [ctypes.POINTER(ctypes.c_int)]
        n, rt, drv = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(n)) != 0:
            info["error"] = "cudaGetDeviceCount failed"
            return info
        info["deviceCount"] = int(n.value)
        lib.cudaRuntimeGetVersion(ctypes.byref(rt))
        lib.cudaDriverGetVersion(ctypes.byref(drv))
        info["cudaRuntime"] = "%d.%d" % (rt.value // 1000, (rt.value % 1000) // 10)
        info["cudaDriver"] = "%d.%d" % (drv.value // 1000, (drv.value % 1000) // 10)
        if n.value > 0:
            buf = ctypes.create_string_buffer(16384)      # cudaDeviceProp：只读开头 char name[256]
            if lib.cudaGetDeviceProperties(ctypes.byref(buf), ctypes.c_int(0)) == 0:
                info["gpuName"] = buf.value.decode("utf-8", "replace")
            free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
            if lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
                info["gpuTotalMiB"] = round(total.value / (1 << 20), 1)
    except Exception as exc:                              # noqa: BLE001
        info["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    return info


def _import_trt():
    try:
        import tensorrt as trt
    except BaseException as exc:                          # noqa: BLE001 - 原文必须原样保留
        raw = str(exc)
        for attr in ("filename", "winerror"):
            val = getattr(exc, attr, None)
            if val:
                raw += " [%s=%s]" % (attr, val)
        return None, _err("import tensorrt", exc)
    return trt, None


def _pkg_report(trt, notes):
    """tensorrt 包位置 + 其中的 pyd/dll 清单（说明绑定到底从哪加载）。"""
    rep = {"file": getattr(trt, "__file__", None), "pyd": [], "dll": [], "dirs": []}
    base = os.path.dirname(rep["file"] or "")
    roots = [base, os.path.join(base, "libs"), os.path.join(base, "tensorrt_libs")]
    for d in roots:
        if not d or not os.path.isdir(d):
            continue
        hits = sorted(fn for fn in os.listdir(d) if fn.lower().endswith((".pyd", ".dll")))
        if hits:
            rep["dirs"].append({"dir": os.path.relpath(d, ROOT).replace("\\", "/"), "files": hits})
    rep["pyd"] = [p for d in rep["dirs"] for p in d["files"] if p.lower().endswith(".pyd")]
    rep["dll"] = [p for d in rep["dirs"] for p in d["files"] if p.lower().endswith(".dll")]
    notes.append("tensorrt.__file__=%s；包内 pyd=%s dll=%s"
                 % (rep["file"], ",".join(rep["pyd"]) or "-", ",".join(rep["dll"]) or "-"))
    return rep


def _apis(trt, builder, notes):
    """把 TRT 11 实际具有的 API 逐项记录（供上层判断该走哪条分支）。"""
    flags = getattr(trt.BuilderFlag, "__members__", {})
    apis = {
        "hasBuilder": bool(builder),
        "hasOnnxParser": hasattr(trt, "OnnxParser"),
        "hasCreateBuilderConfig": bool(builder) and hasattr(builder, "create_builder_config"),
        "hasBuildSerializedNetwork": bool(builder) and hasattr(builder, "build_serialized_network"),
        "hasBuildEngine": bool(builder) and hasattr(builder, "build_engine"),
        "hasMemoryPoolType": hasattr(trt, "MemoryPoolType"),
        "hasBuilderFlagFP16": "FP16" in flags,
        "hasPlatformFlag": "PLATFORM_HAS_FP16" in flags,
        "platformHasFp16Attr": bool(builder) and hasattr(builder, "platform_has_fp16"),
        "builderFlags": sorted(flags)[:40],
        "trtVersion": getattr(trt, "__version__", None),
    }
    notes.append("apis=" + json.dumps({k: v for k, v in apis.items() if k != "builderFlags"},
                                     ensure_ascii=True))
    return apis


def _set_workspace(trt, config, notes):
    """显式 workspace 上限：优先 MemoryPoolType.WORKSPACE，否则老接口，都没有就明说。"""
    pool = getattr(getattr(trt, "MemoryPoolType", None), "WORKSPACE", None)
    if pool is not None and hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(pool, WORKSPACE_BYTES)
        notes.append("workspace=set_memory_pool_limit(WORKSPACE,%d) ok" % WORKSPACE_BYTES)
        return "set_memory_pool_limit"
    if hasattr(config, "max_workspace_size"):
        config.max_workspace_size = WORKSPACE_BYTES
        notes.append("workspace=max_workspace_size(%d) ok" % WORKSPACE_BYTES)
        return "max_workspace_size"
    notes.append("workspace=unset(no matching API on %s)" % type(config).__name__)
    return None


def _new_network(trt, builder, notes, strongly_typed=False):
    """strongly_typed=True 时按 STRONGLY_TYPED 位建网（TRT 11 用它替代已删的 FP16 flag）。"""
    nf = getattr(trt, "NetworkDefinitionCreationFlag", None)
    if strongly_typed:
        st = getattr(nf, "STRONGLY_TYPED", None)
        if st is None:
            raise RuntimeError("NetworkDefinitionCreationFlag 无 STRONGLY_TYPED 成员，"
                               "成员=%s" % (sorted(getattr(nf, "__members__", {}) or {})))
        net = builder.create_network(1 << int(st))
        notes.append("network=create_network(1<<STRONGLY_TYPED=%d)" % int(st))
        return net
    flag = getattr(nf, "EXPLICIT_BATCH", None)
    try:
        if flag is not None:
            net = builder.create_network(1 << int(flag))
            notes.append("network=create_network(EXPLICIT_BATCH)")
            return net
    except Exception as exc:                              # noqa: BLE001 - TRT 10+ 默认显式 batch
        notes.append("create_network(EXPLICIT_BATCH) 失败: %s: %s" % (type(exc).__name__, str(exc)[:200]))
    net = builder.create_network()
    notes.append("network=create_network()")
    return net


def _ensure_fp16_onnx(notes, rec):
    """保证 py/engines/end2end_fp16.onnx 存在；report 里的转换统计写进 rec 供验收。"""
    if os.path.isfile(FP16_ONNX) and os.path.getsize(FP16_ONNX) > 0:
        rec["fp16Onnx"] = {"path": os.path.relpath(FP16_ONNX, ROOT).replace("\\", "/"),
                           "bytes": os.path.getsize(FP16_ONNX), "reused": True}
        notes.append("fp16 onnx 已存在（%d 字节），复用" % os.path.getsize(FP16_ONNX))
        return FP16_ONNX
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import trt_fp16_onnx
    rep = trt_fp16_onnx.convert(ONNX, FP16_ONNX)
    keep = ("ok", "bytes", "initConverted", "castsInserted", "blockedOps",
            "opsHistogram", "inputs", "outputs", "error")
    rec["fp16Onnx"] = {k: rep.get(k) for k in keep}
    rec["fp16Onnx"]["path"] = os.path.relpath(FP16_ONNX, ROOT).replace("\\", "/")
    if not rep.get("ok"):
        raise RuntimeError("fp16 ONNX 转换失败: %s（src=%s）"
                           % (rep.get("error"), os.path.relpath(ONNX, ROOT)))
    notes.append("fp16 onnx 生成: init=%d casts=%d blocked=%s bytes=%s"
                 % (rep["initConverted"], rep["castsInserted"],
                    json.dumps(rep["blockedOps"], ensure_ascii=True), rep["bytes"]))
    return FP16_ONNX


def _flag_members(trt):
    """BuilderFlag 真实成员表 {名: 整数值}——精度位是否存在的唯一判据。"""
    flags = getattr(trt, "BuilderFlag", None)
    members = getattr(flags, "__members__", None) if flags is not None else None
    out = {}
    if isinstance(members, dict):
        for name, val in members.items():
            try:
                out[name] = int(val)
            except Exception:                             # noqa: BLE001
                out[name] = str(val)
    return out


# 精度候选只列**真的表示 fp16 的**枚举名。**不含 "FP32"**：旧版把它放在候选列表末尾，在没有 FP16 只有
# FP32 的 TRT 版本上 set_flag(BuilderFlag.FP32) 不报错地成功（它本来就是默认精度），于是被当成「fp16 开关
# 已打开」，静默产出 fp32 engine 却报 fp16 成功。枚举里没有精度位时只能走 strongly-typed 那条腿。
_FLAG_CANDIDATES = ("FP16", "HALF", "FP16_ALLOWED", "ALLOW_FP16", "PREFER_FP16", "FP16_FAST",
                    "ALLOW_PRECISION_REDUCTION")


def _flag_pick(members):
    """纯枚举探测（**不碰任何 config**）：BuilderFlag 里第一个存在的 fp16 精度位名，没有则 None。

    只回答「哪条腿可用」，不许在这里 set_flag——探测用的临时 config 与真正建网的 config 不是同一个对象，
    旧版就是在这个临时 config 上设了 flag、真正建网用的 config 从未被设过（TRT 10 静默出 fp32）。
    真正的 set_flag 由 _flag_bind 作用到真 config 上。
    """
    for name in _FLAG_CANDIDATES:
        if name in members:
            return name
    return None


def _flag_bind(trt, config, name, notes):
    """把精度 flag 作用到**真正用于建网的 config** 上，并（可用时）用 get_flag 断言它真生效。

    返回生效的 API 名；无法生效时抛 RuntimeError（明确写清枚举成员与原因），不再把「探测可用」当「已生效」。
    """
    if not name:
        raise RuntimeError("fp16 精度 flag 不可用：BuilderFlag 里没有 fp16 精度位（候选 %s 均不存在）；"
                           "既没有 set_flag 可达的精度位，也没有可用的 strongly-typed 兜底"
                           % (list(_FLAG_CANDIDATES),))
    flag = getattr(trt.BuilderFlag, name)
    config.set_flag(flag)
    getter = getattr(config, "get_flag", None)
    if callable(getter):
        if not bool(getter(flag)):
            raise RuntimeError("config.set_flag(BuilderFlag.%s) 调用成功但 get_flag 读回 False："
                               "该精度位在这个 TRT 版本上是空操作，拒绝按 fp16 继续建网" % name)
        notes.append("fp16: config.set_flag(BuilderFlag.%s) 生效（get_flag=True）" % name)
    else:
        notes.append("fp16: config.set_flag(BuilderFlag.%s) ok（该版本无 config.get_flag，无法读回校验）"
                     % name)
    return "config.set_flag(BuilderFlag.%s)" % name


def _engine_evidence(path, trt, notes):
    """建成/复用的 engine 真身取证：字节数、io dtype、层数、inspector 文本。

    TRT 11.5 的 ICudaEngine 没有 get_layer（只有 num_layers），IEngineInspector 的输出只有层名
    不含精度，所以 fp16 是否生效只能靠「权重/张量类型 + 规模 + 与 fp32 的数值差」三路互证：
    这里记录可核对的部分，数值差由 py/trt_bench.py 的三路同口径 bench 给出。
    """
    out = {"bytes": os.path.getsize(path) if os.path.isfile(path) else None,
           "layers": None, "ioTensors": {}, "inspector": {}, "precisionApi": None}
    try:
        logger = trt.Logger(trt.Logger.ERROR)
        with open(path, "rb") as fh:
            eng = trt.Runtime(logger).deserialize_cuda_engine(fh.read())
        if eng is None:
            raise RuntimeError("deserialize_cuda_engine returned None")
        out["layers"] = int(getattr(eng, "num_layers", 0) or 0)
        if hasattr(eng, "num_io_tensors"):
            for i in range(int(eng.num_io_tensors)):
                nm = eng.get_tensor_name(i)
                out["ioTensors"][nm] = str(eng.get_tensor_dtype(nm))
        if hasattr(eng, "get_layer"):
            out["precisionApi"] = "engine.get_layer(i).precision"
        else:
            out["precisionApi"] = "absent: ICudaEngine 无 get_layer（TRT 11.5 删除了逐层精度查询）"
        if hasattr(eng, "create_engine_inspector"):
            insp = eng.create_engine_inspector()
            fmt = getattr(getattr(trt, "LayerInformationFormat", None), "ONELINE", None)
            if fmt is not None:
                txt = insp.get_engine_information(fmt)
                layers = [ln for ln in txt.splitlines()[1:] if ln.strip()]
                out["inspector"] = {"chars": len(txt), "layerLines": len(layers),
                                    "firstFused": layers[:4]}
    except Exception as exc:                              # noqa: BLE001
        out["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    notes.append("engine %s: bytes=%s layers=%s io=%s inspector=%s"
                 % (os.path.basename(path), out["bytes"], out["layers"],
                    json.dumps(out["ioTensors"], ensure_ascii=True),
                    json.dumps(out["inspector"], ensure_ascii=True)[:400]))
    return out



def build_one(trt, logger, builder, precision, notes):
    """单精度构建；任何异常都写进 attempt 并从 build_one 层带真实行号返回。"""
    path = os.path.join(ENGINES_DIR, "end2end_%s.engine" % precision)
    rec = {"precision": precision, "ok": False, "stage": "start", "where": _src(),
           "error": None, "buildMs": None, "path": None, "bytes": None}
    if os.path.isfile(path) and os.path.getsize(path) > 0:   # 增量：已有 engine 不重建
        stale = (precision == "fp16" and os.path.isfile(FP16_ONNX)
                 and os.path.getmtime(FP16_ONNX) > os.path.getmtime(path))
        if stale:
            notes.append("%s: engine 比 fp16 onnx 旧，重建" % precision)
        else:
            notes.append("%s: engine 已存在（%d 字节），跳过重建" % (precision, os.path.getsize(path)))
            rec.update({"ok": True, "stage": "reuse_existing", "reused": True, "buildMs": 0.0,
                        "path": os.path.relpath(path, ROOT).replace("\\", "/"),
                        "bytes": os.path.getsize(path), "inputShape": list(INPUT_SHAPE)})
            if precision == "fp16":
                rec["stronglyTyped"] = True
                rec["precisionRoute"] = "strongly_typed_onnx_fp16"
                rec["layerPrecision"] = _engine_evidence(path, trt, notes)
            return rec

    network = config = None
    members = _flag_members(trt)
    rec["builderFlagMembers"] = members
    try:
        rec["stage"] = "route_probe"
        rec["where"] = _src()
        flag_api = None
        flag_name = None
        if precision == "fp16":
            # 路线 a 是否可行：**只看 BuilderFlag 枚举**（_flag_pick 不碰 config，也不 set_flag）。
            # 真正的 set_flag 留到真 config 建好之后（见下面 set_flag_FP16 段），这样不会出现
            # 「临时 config 设成功、建网用的 config 从没设过」的静默 fp32。
            flag_name = _flag_pick(members)
            rec["precisionTried"] = ["BuilderFlag.%s %s" % (n, "存在" if n in members else "不存在")
                                     for n in _FLAG_CANDIDATES]
            notes.append("fp16: BuilderFlag 精度位候选=%s → %s"
                         % (list(_FLAG_CANDIDATES), flag_name or "无（走 strongly-typed）"))
        strongly = precision == "fp16" and flag_name is None

        onnx_path = ONNX
        if strongly:
            rec["stage"] = "convert_onnx_fp16"
            rec["where"] = _src()
            onnx_path = _ensure_fp16_onnx(notes, rec)
            rec["precisionRoute"] = "strongly_typed_onnx_fp16"

        rec["stage"] = "create_network"
        rec["where"] = _src()
        network = _new_network(trt, builder, notes, strongly_typed=strongly)
        rec["stronglyTyped"] = bool(strongly)

        rec["stage"] = "onnx_parse"
        rec["where"] = _src()
        parser = trt.OnnxParser(network, logger)
        with open(onnx_path, "rb") as fh:
            blob = fh.read()
        if not parser.parse(blob):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("OnnxParser.parse(%s) failed: %s"
                               % (os.path.basename(onnx_path), " | ".join(errs)[:1200]))
        rec["onnx"] = os.path.relpath(onnx_path, ROOT).replace("\\", "/")

        rec["stage"] = "input_shape"
        rec["where"] = _src()
        inp = network.get_input(0)
        shape = [int(d) for d in inp.shape]
        if len(shape) != 4 or any(d <= 0 for d in shape):
            frm = list(shape)
            inp.shape = INPUT_SHAPE
            notes.append("%s: input %s 动态/异常 → 静态 %s" % (precision, frm, list(INPUT_SHAPE)))
        elif tuple(shape) != INPUT_SHAPE:
            notes.append("%s: input %s ≠ %s，按 ONNX 原样构建" % (precision, shape, list(INPUT_SHAPE)))
        rec["inputShape"] = [int(d) for d in inp.shape]
        notes.append("%s: inputs=%s outputs=%s" % (
            precision,
            ", ".join("%s%s" % (network.get_input(i).name, list(network.get_input(i).shape))
                      for i in range(network.num_inputs)),
            ", ".join("%s%s" % (network.get_output(i).name, list(network.get_output(i).shape))
                      for i in range(network.num_outputs))))

        rec["stage"] = "create_builder_config"
        rec["where"] = _src()
        config = builder.create_builder_config()
        rec["workspaceApi"] = _set_workspace(trt, config, notes)

        if precision != "fp32":
            rec["stage"] = "set_flag_FP16"
            rec["where"] = _src()
            if flag_name:
                # 关键：作用在**真正用于 build_serialized_network 的 config** 上，并读回断言生效
                flag_api = _flag_bind(trt, config, flag_name, notes)
                rec["precisionApi"] = flag_api
                rec["flagAppliedToRealConfig"] = True
                notes.append("fp16: 生效 API = " + flag_api)
            elif strongly:
                rec["precisionApi"] = None
                notes.append("fp16: 无精度 flag，精度由 np.float16 权重/张量类型 + STRONGLY_TYPED 表达")
            else:
                raise RuntimeError("fp16 精度开关不可用；BuilderFlag 成员=%s；候选=%s"
                                   % (sorted(members), list(_FLAG_CANDIDATES)))

        rec["stage"] = "build_serialized_network"
        rec["where"] = _src()
        t0 = time.perf_counter()
        serialized = builder.build_serialized_network(network, config)
        rec["buildMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
        if serialized is None:
            raise RuntimeError("build_serialized_network 返回 None（precision=%s）" % precision)

        rec["stage"] = "serialize_write"
        rec["where"] = _src()
        data = bytes(serialized)
        with open(path, "wb") as fh:
            fh.write(data)
        rec.update({"ok": True, "path": os.path.relpath(path, ROOT).replace("\\", "/"),
                    "bytes": len(data)})
        if precision == "fp16":
            rec["layerPrecision"] = _engine_evidence(path, trt, notes)
    except Exception as exc:                              # noqa: BLE001 - 单精度失败不中断
        rec.update(_err("build:%s" % rec["stage"], exc, rec["where"]))
        notes.append("%s 在 %s 失败（%s）: %s: %s"
                     % (precision, rec["where"], rec["stage"], rec["type"], rec["text"][:400]))
    return rec


def main():
    t_start = time.perf_counter()
    notes, errors = [], []
    gpu = _gpu_info()
    result = {"ok": False, "trtVersion": None, "python": platform.python_version(),
              "dllDir": {"dir": _DLL["dir"], "source": _DLL["source"],
                         "nvinfer": _DLL["nvinfer"], "tried": _DLL["tried"]},
              "selftest": gpu, "package": None, "apis": {}, "dllScan": None,
              "buildAttempt": [], "engines": [], "errors": errors, "notes": notes}
    try:
        notes.append("dllDir=%s source=%s nvinfer=%s"
                     % (_DLL["dir"], _DLL["source"], ",".join(_DLL["nvinfer"]) or "-"))
        targets = sorted(glob.glob(os.path.join(_DLL["dir"], "nvinfer*.dll"))) if _DLL["dir"] else []
        trt, err = _import_trt()
        if trt is None:
            errors.append(err)
            dll_dirs = _search_dirs()
            result["dllScan"] = _probe_dlls(dll_dirs, targets)
            notes.append("import 失败，已按 PE 导入表比对缺失依赖")
            return _finish(result, t_start)
        result["trtVersion"] = getattr(trt, "__version__", None)
        result["package"] = _pkg_report(trt, notes)

        pkg_root = os.path.dirname(result["package"]["file"] or "")
        for fn in result["package"]["pyd"]:
            cand = os.path.join(pkg_root, fn)
            if os.path.isfile(cand):
                targets.append(cand)
        dll_dirs = _search_dirs()
        result["dllScan"] = _probe_dlls(dll_dirs, sorted(set(targets)))
        miss = [m["dll"] for m in result["dllScan"]["missing"]]
        notes.append("dllScan: %d 个目标，缺失依赖=%s"
                     % (len(result["dllScan"]["loadable"]), ",".join(miss) or "无"))
        unloadable = {k: v["error"] for k, v in result["dllScan"]["loadable"].items() if not v["ok"]}
        if unloadable:
            notes.append("LoadLibrary 失败=" + json.dumps(unloadable, ensure_ascii=True)[:800])

        notes.append("onnx=%s bytes=%d" % (os.path.relpath(ONNX, ROOT).replace("\\", "/"),
                                           os.path.getsize(ONNX)))
        os.makedirs(ENGINES_DIR, exist_ok=True)
        logger = trt.Logger(trt.Logger.WARNING)
        if hasattr(trt, "init_libnvinfer_plugins"):
            try:
                trt.init_libnvinfer_plugins(logger, "")
                notes.append("plugins=init_libnvinfer_plugins ok")
            except Exception as exc:                      # noqa: BLE001
                notes.append("plugins init failed: %s: %s" % (type(exc).__name__, str(exc)[:200]))
        try:
            builder = trt.Builder(logger)
            notes.append("trt.Builder(logger) ok")
        except Exception as exc:                          # noqa: BLE001
            errors.append(_err("trt.Builder(logger)", exc, _src()))
            notes.append("trt.Builder(logger) 失败: %s: %s" % (type(exc).__name__, str(exc)[:600]))
            builder = None
        result["apis"] = _apis(trt, builder, notes)

        if builder is not None:
            for precision in PRECISIONS:
                rec = build_one(trt, logger, builder, precision, notes)
                result["buildAttempt"].append(rec)
                if rec["ok"]:
                    result["engines"].append({"path": rec["path"], "bytes": rec["bytes"],
                                              "precision": precision,
                                              "buildMs": rec["buildMs"],
                                              "reused": bool(rec.get("reused")),
                                              "precisionApi": rec.get("precisionApi"),
                                              "precisionRoute": rec.get("precisionRoute"),
                                              "stronglyTyped": rec.get("stronglyTyped"),
                                              "onnx": rec.get("onnx"),
                                              "fp16Onnx": rec.get("fp16Onnx"),
                                              "layerPrecision": rec.get("layerPrecision"),
                                              "inputShape": rec.get("inputShape")})
                else:
                    errors.append({"stage": rec.get("stage"), "where": rec.get("where"),
                                   "type": rec.get("type"), "text": rec.get("text"),
                                   "traceback": rec.get("traceback")})
            result["ok"] = bool(result["engines"])
            if not result["engines"]:
                result["error"] = "no engine built"
    except Exception as exc:                              # noqa: BLE001
        errors.append(_err("main", exc, _src()))
    return _finish(result, t_start)


def _finish(result, t_start):
    result["wallMs"] = int((time.perf_counter() - t_start) * 1000)
    missing = (result.get("dllScan") or {}).get("missing") or []
    result["missingDlls"] = sorted({m["dll"] for m in missing})
    report = {"ok": result["ok"], "trtVersion": result["trtVersion"],
              "builderFlagMembers": (result.get("buildAttempt") or [{}])[0].get("builderFlagMembers"),
              "engines": result["engines"],
              "failed": [{k: b.get(k) for k in ("precision", "stage", "where", "type", "text",
                                                "precisionApi", "precisionTried",
                                                "precisionRoute", "fp16Onnx")}
                         for b in result["buildAttempt"] if not b.get("ok")],
              "missingDlls": result["missingDlls"]}
    try:                                                  # 紧凑报告，省得从超长 stdout 里捞
        with open(os.path.join(ENGINES_DIR, "build_report.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False)
    except OSError as exc:
        result["notes"].append("build_report.json 写入失败: %s" % exc)
    print(json.dumps(result, ensure_ascii=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
