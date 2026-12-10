"""TensorRT 前向会话：对外暴露与 onnxruntime.InferenceSession 相同的最小签名。

用法与 ORT 完全一致：```
    sess = TRTSession("py/engines/end2end_fp16.engine")
    outs = sess.run(None, {sess.input_name: tensor_fp32_nchw})   # -> list[np.ndarray]
```
构造时自行注册 TensorRT DLL 目录（third_party/TensorRT/bin 优先，其次 py/trt_dll_dir.txt 首行）
并把该目录前置进本进程 PATH；注册（含 cudart 目录）全部早于 import tensorrt，且 add_dll_directory
返回的句柄由模块级 _DLL_DIR_HANDLES 持有（句柄被回收等于撤销注册）；engine 不存在抛
TRTEngineMissing、DLL/cudart 缺失抛 TRTDllMissing、engine 含动态 shape（-1 维）抛 TRTDynamicShape，
都是 RuntimeError 子类，异常文本里带具体路径与已探测目录，不做静默回落。
close() 释放本会话的 CUDA 显存（幂等，__del__ 里安全调用）；关闭后再前向会明确报错。
显存/主机缓冲都在构造期一次分配（forward 期间零 cudaMalloc、零 np.empty），动态 batch 引擎用 batch=N
绑定第 0 维；perf_enable() 打开后 forward 按 H2D/前向/D2H/同步分段计时并累计进 sess.perf（默认关，
供 py/smoke_perf.py 分段测量）。py/trt_bench.py 与本模块共用同一份实现（bench 只把 run() 换成 forward 计时）。
"""
import ctypes
import glob
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES_REL = os.path.join("py", "engines")
# backend 名 → engine 文件名（track.py / app.py 的取值都经这里，避免多处各写一遍）
TRT_ENGINES = {"trt-fp32": "end2end_fp32.engine", "trt-fp16": "end2end_fp16.engine"}
DLL_DIR_FILE = os.path.join(ROOT, "py", "trt_dll_dir.txt")
DLL_DIR_DEFAULT = os.path.join(ROOT, "third_party", "TensorRT", "bin")
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
H2D, D2H = 1, 2                                          # cudaMemcpyKind
_DLL = None                                              # 进程内只解析一次，句柄必须活到进程结束
_DLL_DIR_HANDLES = []        # add_dll_directory 的返回值：句柄一旦被 GC，该目录注册立即撤销
_DLL_DIRS_ADDED = set()      # 已注册目录（normcase）→ 重复调用不重复注册
_PERF_ON = False             # 分段计时开关：默认关，py/smoke_perf.py 打开后才累计 sess.perf


def perf_enable(on=True):
    """开关 TRTSession 的分段计时（h2d/exec/d2h/sync 累计进 sess.perf），返回当前状态。"""
    global _PERF_ON
    _PERF_ON = bool(on)
    return _PERF_ON


class TRTBackendMissing(RuntimeError):
    """TensorRT 后端不可用的基类（engine 缺失 / DLL 缺失）。"""


class TRTEngineMissing(TRTBackendMissing):
    """engine 文件不存在或反序列化失败。"""


class TRTDllMissing(TRTBackendMissing):
    """TensorRT python 绑定或 cudart DLL 缺失。"""


class TRTDynamicShape(TRTBackendMissing):
    """engine 含动态 shape（-1 维）：本会话按静态 shape 预分配显存，不做动态绑定。"""


class TRTUnsupportedDtype(ValueError):
    """engine 张量的 dtype 不在 _NP_DTYPE 映射里：宁可显式报错，也不回落 float32 按错尺寸分配显存。"""


def trt_engine_path(backend):
    """"trt-fp16" → <项目根>/py/engines/end2end_fp16.engine；未知取值抛 ValueError。"""
    name = TRT_ENGINES.get(str(backend))
    if name is None:
        raise ValueError("backend 只支持 %s，收到 %r"
                         % ("/".join(["cpu"] + list(TRT_ENGINES)), backend))
    return os.path.join(ROOT, ENGINES_REL, name)


def trt_dll_candidates(dll_dir=None):
    """[(目录, 来源)]：显式目录优先，否则 trt_dll_dir.txt 首行 → third_party/TensorRT/{bin,lib}。"""
    if dll_dir:
        return [(os.path.expanduser(os.path.expandvars(str(dll_dir))), "explicit")]
    cands = []
    try:
        with open(DLL_DIR_FILE, "r", encoding="utf-8-sig") as fh:
            first = (fh.readline() or "").strip().strip('"').strip("'")
    except OSError:
        first = ""
    if first:
        cands.append((os.path.expanduser(os.path.expandvars(first)), "trt_dll_dir.txt"))
    cands.append((DLL_DIR_DEFAULT, "third_party/TensorRT/bin"))
    cands.append((os.path.join(ROOT, "third_party", "TensorRT", "lib"), "third_party/TensorRT/lib"))
    return cands


def dll_dir_register(path):
    """把目录加进本进程 DLL 搜索路径：句柄收进模块级 _DLL_DIR_HANDLES，同一目录只注册一次。

    Windows 3.8+ 的 os.add_dll_directory 返回的句柄被回收即撤销该目录，故不能就地丢弃返回值；
    返回 "added" / "cached"（已注册过）/ "unsupported"（无该 API 或调用失败，此时靠 PATH 兜底）。
    """
    target = os.path.abspath(str(path))
    key = os.path.normcase(target)
    if key in _DLL_DIRS_ADDED:
        return "cached"
    _DLL_DIRS_ADDED.add(key)                # 先占位：add_dll_directory 不可用时也不反复尝试
    try:
        handle = os.add_dll_directory(target)
    except (OSError, AttributeError):
        return "unsupported"
    if handle is None:
        return "unsupported"
    _DLL_DIR_HANDLES.append(handle)         # 引用活到进程结束 = 目录注册不失效
    return "added"


def trt_register_dll(dll_dir=None):
    """命中含 nvinfer*.dll 的目录即 add_dll_directory + 前置 PATH，返回解析结果（含 tried）。"""
    global _DLL
    if dll_dir is None and _DLL is not None:
        return _DLL
    tried = []
    for path, origin in trt_dll_candidates(dll_dir):
        if not os.path.isdir(path):
            tried.append(path + " 不存在")
            continue
        hits = sorted(glob.glob(os.path.join(path, "nvinfer*.dll")))
        if not hits:
            tried.append(path + " 无 nvinfer*.dll")
            continue
        registered = dll_dir_register(path)
        os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        info = {"dir": path, "source": origin, "nvinfer": [os.path.basename(h) for h in hits],
                "registered": registered, "tried": tried}
        if dll_dir is None:
            _DLL = info
        return info
    if dll_dir is not None:
        raise TRTDllMissing("TensorRT DLL 目录不可用（%s）：%s" % (dll_dir, " | ".join(tried)))
    return {"dir": None, "source": None, "nvinfer": [], "registered": None, "tried": tried}


def trt_cuda_dirs(dll_dir=None):
    out = [CUDA_BIN]
    for key in ("CUDA_PATH", "CUDA_PATH_V12_6"):
        val = os.environ.get(key)
        if val:
            out.append(os.path.join(val, "bin"))
    if dll_dir:
        out.append(dll_dir)
    seen, uniq = set(), []
    for d in out:
        if d and os.path.isdir(d) and d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
    return uniq


def trt_register_cuda(dll_dir=None):
    """把 cudart 所在目录注册进 DLL 搜索路径，返回目录列表（幂等，句柄由模块级列表持有）。

    nvinfer*.dll 依赖 cudart64_*.dll，因此这一步必须早于任何 import tensorrt / 构造 Runtime。
    """
    dirs = trt_cuda_dirs(dll_dir)
    for d in dirs:
        dll_dir_register(d)
    return dirs


def trt_load_cudart(dll_dir=None):
    """Windows 无 pycuda：直接用 ctypes 调 CUDA toolkit 的 cudart 做显存分配/搬运。"""
    dirs = trt_register_cuda(dll_dir)
    for d in dirs:
        for name in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"):
            cand = os.path.join(d, name)
            if os.path.isfile(cand):
                return ctypes.WinDLL(cand)
    raise TRTDllMissing("cudart 缺失（cudart64_13/12/11.dll）：已搜索 "
                        + " | ".join(dirs or ["<无可用目录>"]))


def trt_import(dll_dir=None):
    """先注册 TensorRT 与 cudart 的 DLL 目录，再 import tensorrt；失败原文（含缺失 DLL 名）进异常。"""
    info = trt_register_dll(dll_dir)
    trt_register_cuda(dll_dir)                            # cudart 必须先于 nvinfer 就位
    try:
        import tensorrt as trt
    except BaseException as exc:                          # noqa: BLE001 - 原文必须原样保留
        win = getattr(exc, "winerror", None)
        raise TRTDllMissing("import tensorrt 失败（DLL 目录=%s）：%s: %s%s"
                            % (info["dir"] or "未解析到", type(exc).__name__, exc,
                               (" [winerror=%s]" % win) if win else "")) from exc
    return trt, info


def _io_names(engine, trt):
    """TRT 10/11 的 tensor API 与老 binding API 都列一遍，返回 [(name, shape, dtypeStr, isInput)]。"""
    out = []
    if hasattr(engine, "num_io_tensors"):
        mode_in = getattr(getattr(trt, "TensorIOMode", None), "INPUT", None)
        for i in range(int(engine.num_io_tensors)):
            name = engine.get_tensor_name(i)
            shape = [int(d) for d in engine.get_tensor_shape(name)]
            dt = str(engine.get_tensor_dtype(name))
            mode = engine.get_tensor_mode(name)
            is_in = (str(mode) == str(mode_in)) if mode_in is not None else int(mode) == 0
            out.append((name, shape, dt, is_in))
        return out
    for i in range(int(engine.num_bindings)):
        out.append((engine.get_binding_name(i), [int(d) for d in engine.get_binding_shape(i)],
                    str(engine.get_binding_dtype(i)), bool(engine.binding_is_input(i))))
    return out


_NP_DTYPE = {
    "float32": "float32", "fp32": "float32", "float": "float32",
    "float16": "float16", "fp16": "float16", "half": "float16",
    "int8": "int8", "int32": "int32", "int64": "int64",
    "uint8": "uint8", "bool": "bool",
}


def _np_dtype(dtype):
    """TRT dtype（`DataType.INT64` / `np.float16` / 裸名 `half`）→ numpy dtype 名字。

    覆盖 float32/float16/int32/int64/uint8/int8/bool；**未知类型抛 TRTUnsupportedDtype**——旧版对
    INT64 静默回落 float32，会让 cudaMalloc 只分配一半显存（8 字节值塞进 4 字节缓冲）。
    """
    s = str(dtype).lower()
    for prefix in ("datatype.", "numpy.", "np.", "torch."):
        s = s.replace(prefix, "")
    s = s.strip().strip("'_ ")
    name = _NP_DTYPE.get(s)
    if name is None:
        raise TRTUnsupportedDtype(
            "不支持的 engine tensor dtype %r（已支持：%s）"
            % (dtype, "/".join(sorted(set(_NP_DTYPE.values())))))
    return name


class TRTSession:
    """engine → 绑定 → H2D → 前向 → D2H → numpy 输出；属性/方法对齐 InferenceSession 的最小面。

    input_name / input_dtype / input_shape / outputs_dtype 供调用方按输入元信息走同一套预处理；
    run(None, {input_name: ndarray}) 与 ort 一致返回 list[np.ndarray]（顺序即 outputs)；forward()
    是 run() 的单张量快捷方式（bench 计时用，同一份实现）。

    显存与主机缓冲都是**构造期一次性分配、forward 期间零分配**：每个 io 张量各一次 cudaMalloc
    （次数记在 mallocCalls），输出主机缓冲预分配后每帧复用（reuse_out=False 可回到旧的逐帧 np.empty
    口径做 A/B）。因此返回的 np.ndarray 是会话内部缓冲的视图，**下次 forward 会覆盖**；需要跨帧保留
    请自行 copy()。动态 batch 引擎用 batch=N 绑定第 0 维（-1），输出形状从 context 解析后按批分配。
    """

    def __init__(self, engine_path, out_names=None, dll_dir=None, batch=None, reuse_out=True):
        self._closed = False
        self.io, self.outs, self.by_name = [], [], {}
        self.inp = self.context = self.engine = self.runtime = None
        self.cuda = None
        self.batch = None if batch is None else int(batch)
        self.reuse_out = bool(reuse_out)
        self.mallocCalls = 0                  # cudaMalloc 调用次数（构造期全部分配，forward 期间为 0）
        self.hostAlloc = 0                    # 输出主机缓冲分配次数（复用后每帧 0）
        self.perf = {"h2d_ms": 0.0, "exec_ms": 0.0, "d2h_ms": 0.0, "sync_ms": 0.0,
                     "forwardCalls": 0, "h2dBytes": 0, "d2hBytes": 0, "hostAlloc": 0}
        self._out_raw, self._out_f32 = [], []
        path = str(engine_path)
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        if not os.path.isfile(path):
            raise TRTEngineMissing("engine 不存在: %s（先跑 py/trt_build.py 构建）" % path)
        self.engine_path = path
        self.trt, self.dll = trt_import(dll_dir)
        self.cuda = trt_load_cudart(self.dll["dir"])
        self.logger = self.trt.Logger(self.trt.Logger.ERROR)
        with open(path, "rb") as fh:
            blob = fh.read()
        self.engine_bytes = len(blob)
        self.runtime = self.trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        if self.engine is None:
            raise TRTEngineMissing("deserialize_cuda_engine 返回 None: %s" % path)
        self.context = self.engine.create_execution_context()
        self.io, self.by_name = [], {}
        raw_io = _io_names(self.engine, self.trt)
        self.dynamic = any(int(d) < 0 for _n, shape, _t, _i in raw_io for d in shape)
        # 动态 batch 引擎必须先 set_input_shape 绑定第 0 维，context 才能解析出输出形状，再据此分配显存
        resolved = []
        for name, shape, dt_str, is_in in raw_io:
            dims = self._bind_dims(name, [int(d) for d in shape])
            if is_in and any(int(d) < 0 for d in shape):
                try:
                    self.context.set_input_shape(name, tuple(dims))
                except Exception as exc:                   # noqa: BLE001 - 绑定失败必须带名字原文
                    raise TRTDynamicShape("set_input_shape(%s, %s) 失败：%s: %s"
                                          % (name, dims, type(exc).__name__, exc)) from exc
            resolved.append((name, dims, dt_str, is_in, [int(d) for d in shape]))
        for name, dims, dt_str, is_in, raw_shape in resolved:
            dt = _np_dtype(dt_str)
            if not is_in and any(d < 0 for d in raw_shape):
                dims = self._ctx_dims(name, dims)
            count = 1
            for d in dims:
                count *= d
            item = {"name": name, "shape": dims, "dtype": dt, "count": count,
                    "nbytes": count * np.dtype(dt).itemsize, "isInput": is_in}
            ptr = ctypes.c_void_p()
            self.mallocCalls += 1
            if self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(item["nbytes"])) != 0:
                item["ptr"] = None
                raise RuntimeError("cudaMalloc failed for " + name)
            item["ptr"] = ptr
            item["addr"] = int(ptr.value or 0)            # set_tensor_address 只收 SupportsInt
            self.io.append(item)
            self.by_name[name] = item
        self.inp = [i for i in self.io if i["isInput"]][0]
        self.input_name = self.inp["name"]
        self.input_dtype = self.inp["dtype"]
        self.input_shape = list(self.inp["shape"])
        order = [n for n in (out_names or []) if n in self.by_name] or \
                [i["name"] for i in self.io if not i["isInput"]]
        self.outs = [self.by_name[n] for n in order]
        self.output_names = [i["name"] for i in self.outs]
        self.outputs_dtype = [i["dtype"] for i in self.outs]
        self.outputs_shape = [list(i["shape"]) for i in self.outs]
        # 输出主机缓冲：构造期一次分配、每帧复用（按 self.outs 的顺序，与 run() 返回顺序一致）
        if self.reuse_out:
            self._out_raw = [np.empty(i["count"], dtype=i["dtype"]) for i in self.outs]
            self._out_f32 = [np.empty(i["shape"], dtype=np.float32) for i in self.outs]
            self.hostAlloc += len(self.outs)
        self.version = self.trt.__version__
        for item in self.io:
            if hasattr(self.context, "set_tensor_address"):   # TRT 10+ tensor API
                self.context.set_tensor_address(item["name"], item["addr"])
                self.ctx_api = "set_tensor_address+execute_async_v3"
            else:                                             # 老 binding API：execute_v2 收指针表
                self.ctx_api = "execute_v2(pointers)"
                break

    def _bind_dims(self, name, dims):
        """engine 张量形状 → 具体形状：-1 维只允许出现在第 0 维（batch），用构造参数 batch 绑定。

        batch=None（默认）时行为与改动前一致：动态 shape 一律抛 TRTDynamicShape，不静默猜尺寸。
        """
        if not any(d < 0 for d in dims):
            return dims
        if self.batch is None:
            raise TRTDynamicShape(
                "engine 张量 %s 含动态 shape %s（-1 维）：本会话只支持静态 shape，"
                "请用静态引擎（py/trt_build.py 构建时固定输入尺寸）后重试，"
                "或显式传 batch=N 绑定第 0 维，文件 %s" % (name, dims, self.engine_path))
        bad = [i for i, d in enumerate(dims) if d < 0]
        if bad != [0]:
            raise TRTDynamicShape("动态维只允许出现在第 0 维（batch），张量 %s 的 shape %s 越界"
                                  % (name, dims))
        if self.batch <= 0:
            raise TRTDynamicShape("batch 必须为正整数，收到 %r" % (self.batch,))
        return [self.batch] + dims[1:]

    def _ctx_dims(self, name, fallback):
        """输出张量的动态维从 context 解析（set_input_shape 之后才有具体值）；解析不到就用 fallback。"""
        try:
            got = [int(d) for d in self.context.get_tensor_shape(name)]
        except Exception:                                  # noqa: BLE001 - 老 API/未绑定即回落
            return list(fallback)
        return [fallback[i] if d < 0 else d for i, d in enumerate(got)] or list(fallback)

    def _chk(self, err, where):
        if err != 0:
            raise RuntimeError("%s failed: cudaError %d" % (where, err))

    def close(self):
        """释放本会话占用的 CUDA 显存并断开引擎/上下文引用；重复调用幂等。

        返回 True = 本次真的释放过，False = 之前已关闭。关闭后 run()/forward() 会明确报错。
        """
        if getattr(self, "_closed", False):
            return False
        self._closed = True
        cuda = getattr(self, "cuda", None)
        for item in getattr(self, "io", None) or []:
            addr = item.get("addr") or 0
            if addr and cuda is not None:
                try:
                    cuda.cudaFree(ctypes.c_void_p(addr))
                except Exception:                          # noqa: BLE001 - 关闭阶段不抛
                    pass
            item["ptr"] = None
            item["addr"] = 0
        self.io, self.outs, self.inp = [], [], None
        self._out_raw, self._out_f32 = [], []
        self.context = self.engine = self.runtime = None
        return True

    def __del__(self):
        """解释器关闭阶段 ctypes/TRT 可能已失效：任何异常都吞掉，绝不让 GC 抛到外层。"""
        try:
            self.close()
        except BaseException:                              # noqa: BLE001
            pass

    def _launch(self, stream):
        """TRT 11 只留 execute_async_v3；老版本退 enqueue_v3 / execute_v2。"""
        for fn in ("execute_async_v3", "enqueue_v3", "execute_v2"):
            if not hasattr(self.context, fn):
                continue
            if fn == "execute_v2":                         # 老 binding API 收整型地址表
                ok = getattr(self.context, fn)([i["addr"] for i in self.io])
            else:
                ok = getattr(self.context, fn)(stream)
            if not ok:
                raise RuntimeError("%s returned false" % fn)
            return fn
        raise RuntimeError("no execute API on %s" % type(self.context).__name__)

    def forward(self, tensor):
        """单张量前向：H2D → execute → D2H，返回本次输出列表。

        D2H 走默认流且主机缓冲是 pageable 的，cudaMemcpy 返回时数据已落地，默认路径因此不再补末段
        cudaDeviceSynchronize（旧版无条件补一次，等于每帧白等一次同步）。
        PERF_ON 打开时按段计时并累计进 self.perf（h2d/exec/d2h/sync，单位 ms），为了让 GPU 前向与 D2H
        各自停表会在 execute 之后补一次同步，末段那次也只在这个模式下发生。
        """
        if getattr(self, "_closed", False) or self.inp is None:
            raise RuntimeError("TRTSession 已关闭（close() 后不能再前向）：%s" % self.engine_path)
        host_in = np.ascontiguousarray(tensor, dtype=self.inp["dtype"])
        if host_in.size != self.inp["count"]:
            raise ValueError("输入尺寸不匹配：engine %s 期望 %d 个元素（shape %s），收到 %d（shape %s）"
                             % (self.input_name, self.inp["count"], self.input_shape,
                                host_in.size, list(host_in.shape)))
        perf = self.perf if _PERF_ON else None
        t = time.perf_counter() if perf is not None else 0.0
        self._chk(self.cuda.cudaMemcpy(self.inp["ptr"],
                                       host_in.ctypes.data_as(ctypes.c_void_p),
                                       ctypes.c_size_t(host_in.nbytes), H2D), "cudaMemcpyH2D")
        if perf is not None:
            now = time.perf_counter()
            perf["h2d_ms"] += (now - t) * 1000.0
            perf["h2dBytes"] += int(host_in.nbytes)
            perf["forwardCalls"] += 1
            t = now
        self.lastApi = self._launch(0)
        if perf is not None:                               # 停表 GPU 前向（launch 本身是异步的）
            self._chk(self.cuda.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
            now = time.perf_counter()
            perf["exec_ms"] += (now - t) * 1000.0
            t = now
        bufs = self._host_out_buffers()
        outs = []
        for k, item in enumerate(self.outs):
            buf, ret = bufs[k]
            self._chk(self.cuda.cudaMemcpy(buf.ctypes.data_as(ctypes.c_void_p), item["ptr"],
                                           ctypes.c_size_t(item["nbytes"]), D2H),
                      "cudaMemcpyD2H")
            if ret is None:
                outs.append(buf.reshape(item["shape"]).astype(np.float32))
            elif item["dtype"] == "float32":
                outs.append(ret)                           # 复用缓冲本身：零拷贝、零分配
            else:
                np.copyto(ret, buf.reshape(item["shape"]), casting="unsafe")
                outs.append(ret)
        if perf is not None:
            now = time.perf_counter()
            perf["d2h_ms"] += (now - t) * 1000.0
            perf["d2hBytes"] += sum(int(i["nbytes"]) for i in self.outs)
            t = now
        if perf is not None:                               # 只有 PERF_ON 分段计时才需要这次同步（给 d2h 停表）
            self._chk(self.cuda.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
            perf["sync_ms"] += (time.perf_counter() - t) * 1000.0
        return outs

    def _host_out_buffers(self):
        """[(拷贝目标 raw 缓冲, 返回给调用方的 array 或 None)]：复用模式不分配，非复用模式每帧 np.empty。"""
        out = []
        for k, item in enumerate(self.outs):
            if self.reuse_out:
                if item["dtype"] == "float32":
                    out.append((self._out_f32[k].reshape(-1), self._out_f32[k]))
                else:
                    out.append((self._out_raw[k], self._out_f32[k]))
            else:
                self.hostAlloc += 1
                self.perf["hostAlloc"] += 1
                out.append((np.empty(item["count"], dtype=item["dtype"]), None))
        return out

    def _resolve_outputs(self, output_names):
        """把 run() 的 output_names 解析成 self.outs 下标表：None = 引擎输出顺序。

        名字未知（不在本会话输出里，例如把输入名当输出）或数量与引擎输出数不符 → ValueError；
        名字合法但顺序不同 → 按请求顺序重排下标（旧版直接忽略 output_names，永远返回引擎顺序）。
        """
        order = list(self.outs)
        if output_names is None:
            return list(range(len(order)))
        req = [str(n) for n in output_names] if isinstance(output_names, (list, tuple)) \
            else [str(output_names)]
        known = {i["name"] for i in order}
        unknown = [n for n in req if n not in known]
        if unknown:
            raise ValueError("未知的输出名 %s：本会话输出只有 %s"
                             % (unknown, [i["name"] for i in order]))
        if len(req) != len(order):
            raise ValueError("输出名数量不符：请求 %d 个 %s，引擎有 %d 个 %s"
                             % (len(req), req, len(order), [i["name"] for i in order]))
        pos = {i["name"]: k for k, i in enumerate(order)}
        return [pos[n] for n in req]

    def run(self, output_names, feed):
        """InferenceSession.run 等价物：feed 只取第一个输入张量，返回顺序遵循 output_names。

        校验顺序（T8）：先查 feed 键名、再解析 output_names，两项都通过才真正跑前向——旧版先跑 GPU
        前向再校验输出名，名字写错等于白跑一次推理还改了上下文状态。
        """
        if not isinstance(feed, dict) or not feed:
            raise ValueError("feed 必须是非空 dict({input_name: ndarray})")
        unknown = [k for k in feed if k != self.input_name]
        if unknown:
            raise ValueError("未知的输入名 %s：本会话输入只有 %s"
                             % (unknown, [self.input_name]))
        order = self._resolve_outputs(output_names)
        outs = self.forward(feed[self.input_name])
        return [outs[i] for i in order]

    def get_providers(self):
        return ["TensorRTExecutionProvider"]
