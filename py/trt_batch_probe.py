"""实测三条外部主张：(1) ONNX 是否把 batch 写死 1；(2) dynamic profile 1/4/4 + FP16 能否建 engine；
(3) SimCC 解码在 batch>1 时是否仍正确。

分阶段：py/engines/batch_probe_ctl.json 的 stages 列表决定本次跑哪些（缺省全跑）；
每阶段结果各自落 py/engines/batch_probe_<stage>.json，末行打印所有已存在阶段的汇总 JSON。
engine 已存在则复用不重建（dynamic engine 不覆盖既有静态 fp32/fp16 engine）。
py_run 不传脚本参数，故阶段选择走这个 ctl 文件。
"""
import ctypes
import json
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

ONNX = os.path.join(ROOT, "py", "models", "end2end.onnx")
FP16_ONNX = os.path.join(ROOT, "py", "engines", "end2end_fp16.onnx")
STATIC_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16.engine")
DYN_FP16 = os.path.join(ROOT, "py", "engines", "end2end_fp16_dyn.engine")
DYN_FP32 = os.path.join(ROOT, "py", "engines", "end2end_fp32_dyn.engine")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
ENG = os.path.join(ROOT, "py", "engines")
CTL = os.path.join(ENG, "batch_probe_ctl.json")
STAGES = ("onnx", "build", "bench", "parity")
PROFILE = {"min": (1, 3, 256, 256), "opt": (4, 3, 256, 256), "max": (4, 3, 256, 256)}
WORKSPACE = 1 << 30
RUNS, WARMUP = 20, 2
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
H2D, D2H = 1, 2


def rel(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def _np_dtype(dtype):
    s = str(dtype).lower()
    for key, val in (("float16", "float16"), ("half", "float16"), ("int8", "int8"),
                     ("int32", "int32"), ("bool", "bool"), ("uint8", "uint8")):
        if key in s:
            return val
    return "float32"


def stats_ms(times):
    s = sorted(times)
    return {"medianMs": round(statistics.median(s), 2),
            "p90Ms": round(s[max(0, int(round(0.9 * len(s))) - 1)], 2),
            "minMs": round(s[0], 2), "maxMs": round(s[-1], 2), "runs": len(s)}


def bench(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return stats_ms(times)


def _save(stage, data):
    os.makedirs(ENG, exist_ok=True)
    path = os.path.join(ENG, "batch_probe_%s.json" % stage)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    return rel(path)


# —— 主张 1：ONNX 里的 batch 硬编码扫描 ——
def _const_map(g):
    """initializer + Constant 节点 → {tensor名: np 数组}（只留有值的常量）。"""
    from onnx import numpy_helper

    out = {}
    for init in g.initializer:
        try:
            out[init.name] = numpy_helper.to_array(init)
        except Exception:  # noqa: BLE001
            pass
    for nd in g.node:
        if nd.op_type != "Constant":
            continue
        for attr in nd.attribute:
            try:
                if attr.name == "value":
                    out[nd.output[0]] = numpy_helper.to_array(attr.t)
                elif attr.name == "value_int":
                    out[nd.output[0]] = np.array([attr.i], dtype=np.int64)
                elif attr.name == "value_ints":
                    out[nd.output[0]] = np.array(list(attr.ints), dtype=np.int64)
            except Exception:  # noqa: BLE001
                pass
    return out


def _eval_shape(name, cmap, prod, depth=0):
    """把一个 shape 输入追溯到常量：常量 / Concat / Cast / Squeeze / Unsqueeze / Gather 链。"""
    if not name:
        return None
    if name in cmap:
        try:
            return np.asarray(cmap[name]).ravel().astype(np.int64)
        except Exception:  # noqa: BLE001
            return None
    nd = prod.get(name)
    if nd is None or depth > 8:
        return None
    op = nd.op_type
    if op == "ConstantOfShape":
        return _eval_shape(nd.input[0], cmap, prod, depth + 1) if nd.input else None
    if op not in ("Concat", "Cast", "Squeeze", "Unsqueeze", "Reshape", "Identity"):
        return None
    if op == "Concat":
        parts = [_eval_shape(i, cmap, prod, depth + 1) for i in nd.input]
        if any(p is None for p in parts):
            return None
        return np.concatenate(parts)
    base = _eval_shape(nd.input[0], cmap, prod, depth + 1) if nd.input else None
    return None if base is None else base.ravel()


def _chain(name, cmap, prod, depth=0, seen=None):
    """shape 输入的来源链（逐层 op 名 + 常量叶子值）：证明它是运行时 Shape 推出来的还是写死的。"""
    seen = seen if seen is not None else set()
    if not name or depth > 6 or len(seen) > 12 or name in seen:
        return []
    seen.add(name)
    if name in cmap:
        try:
            vals = np.asarray(cmap[name]).ravel().tolist()[:8]
        except Exception:  # noqa: BLE001
            vals = ["?"]
        return ["const%s" % vals]
    nd = prod.get(name)
    if nd is None:
        return ["graphInput:" + name]
    head = nd.op_type + "(" + (nd.name or nd.output[0]) + ")"
    kids = [c for i in nd.input for c in _chain(i, cmap, prod, depth + 1, seen)]
    return [head] + kids[:6]


def stage_onnx():
    import onnx
    from onnx import TensorProto

    res = {"ok": False, "onnx": rel(ONNX), "ioShapes": {}, "dimParams": {},
           "opsHistogram": {}, "scanned": {}, "shapeConsts": [], "hardcodedNodes": [],
           "errors": []}
    model = onnx.load(ONNX)
    g = model.graph

    def dims(vi):
        out = []
        for d in vi.type.tensor_type.shape.dim:
            out.append(d.dim_param if d.dim_param else (int(d.dim_value) if d.HasField("dim_value") else None))
        return out

    res["ioShapes"] = {"inputs": [{"name": v.name, "elemType": TensorProto.DataType.Name(
        v.type.tensor_type.elem_type), "shape": dims(v)} for v in g.input],
        "outputs": [{"name": v.name, "elemType": TensorProto.DataType.Name(
            v.type.tensor_type.elem_type), "shape": dims(v)} for v in g.output]}
    res["dimParams"] = sorted({d for io in ("inputs", "outputs")
                               for e in res["ioShapes"][io] for d in e["shape"] if isinstance(d, str)})
    for nd in g.node:
        res["opsHistogram"][nd.op_type] = res["opsHistogram"].get(nd.op_type, 0) + 1
    res["opset"] = [{"domain": o.domain or "ai.onnx", "version": o.version}
                    for o in model.opset_import]

    cmap = _const_map(g)
    prod = {o: nd for nd in g.node for o in nd.output if o}
    shapeslot = {"Reshape": 1, "Expand": 1, "ConstantOfShape": 0, "Tile": 1}
    shape_inputs = {nd.input[shapeslot[nd.op_type]] for nd in g.node
                    if nd.op_type in shapeslot and len(nd.input) > shapeslot[nd.op_type]}
    res["scanned"] = {k: 0 for k in ("Reshape", "Expand", "ConstantOfShape", "Tile", "Concat")}
    for nd in g.node:
        op = nd.op_type
        if op not in res["scanned"]:
            continue
        res["scanned"][op] += 1
        if op == "Concat":
            val = _eval_shape(nd.output[0], {}, prod, 0)
            srcs = list(nd.input)
            is_shape = nd.output[0] in shape_inputs
        else:
            idx = shapeslot[op]
            srcs = [nd.input[idx]] if len(nd.input) > idx else []
            val = _eval_shape(srcs[0], cmap, prod) if srcs else None
            is_shape = True
        entry = {"node": nd.name or nd.output[0], "op": op,
                 "resolved": None if val is None else [int(v) for v in val]}
        if op == "Concat":
            entry["usedAsShapeInput"] = is_shape
        if val is None:
            if is_shape:                              # 不是常量 → 记录它到底由什么推出来
                entry["chain"] = [c for s in srcs for c in _chain(s, cmap, prod)][:10]
        elif val.size >= 2 and int(val[0]) == 1:
            entry["batchDimLiteral1"] = True
            res["hardcodedNodes"].append(entry)
        res["shapeConsts"].append(entry)
    small_ints = {}
    for key, val0 in cmap.items():
        arr = np.asarray(val0)
        if arr.size and arr.size <= 8 and arr.dtype.kind in "iu":
            small_ints[key] = [int(v) for v in arr.ravel()[:8]]
    res["constIntTensors"] = dict(sorted(small_ints.items())[:20])

    try:                                              # 经验证伪：ORT 直接喂 batch=2 会发生什么
        import onnxruntime as ort

        sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        t = np.zeros((2, 3, 256, 256), dtype=np.float32)
        res["ortBatch2Shapes"] = [list(np.asarray(o).shape) for o in sess.run(None, {name: t})]
        res["ortBatch2Ok"] = True
    except BaseException as exc:                      # noqa: BLE001 - 原文必须留存
        res["ortBatch2Ok"] = False
        res["ortBatch2Error"] = "%s: %s" % (type(exc).__name__, str(exc)[:900])
    res["batchHardcoded"] = bool(res["hardcodedNodes"]) or res.get("ortBatch2Ok") is False
    res["ok"] = True
    res["report"] = _save("onnx", res)
    return res


# —— 主张 2：dynamic profile engine ——
class Collector:
    """TRT logger 子类：把 TRT 自己的原始错误行留下来（构建失败必须回传原文）。"""

    def __init__(self, trt):
        self.lines = []
        self.cls = type("CollectorLogger", (trt.Logger,), {"log": self._log})
        self.logger = self.cls(trt.Logger.INTERNAL_ERROR)

    def _log(self, severity, msg):
        try:
            self.lines.append([int(severity), str(msg)])
        except Exception:  # noqa: BLE001
            pass

    def errors(self):
        return [m for s, m in self.lines if s <= 2][:40]


def _layer_hits(network, texts):
    """错误原文里提到的层名：与 network 真实层名对齐（失败节点/层名的唯一可靠来源）。"""
    if network is None or not hasattr(network, "num_layers"):
        return []
    names = []
    for i in range(int(network.num_layers)):
        try:
            names.append(network.get_layer(i).name)
        except Exception:  # noqa: BLE001
            pass
    blob = "\n".join(str(t) for t in texts if t)
    return [n for n in names if n and n in blob][:20]


def _build(trt, builder, tag, onnx_path, strongly, want_fp16, out_path):
    rec = {"route": tag, "onnx": rel(onnx_path), "stronglyTyped": bool(strongly),
           "profile": {k: list(v) for k, v in PROFILE.items()}, "ok": False,
           "engine": rel(out_path), "buildMs": None, "bytes": None,
           "fp16FlagApi": None, "error": None, "logErrors": [], "nominatedLayers": []}
    col = Collector(trt)
    network = None
    try:
        if strongly:
            flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
            if flag is None:
                raise RuntimeError("NetworkDefinitionCreationFlag 无 STRONGLY_TYPED")
            network = builder.create_network(1 << int(flag))
        else:
            network = builder.create_network(1)
        parser = trt.OnnxParser(network, col.logger)
        with open(onnx_path, "rb") as fh:
            blob = fh.read()
        if not parser.parse(blob):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("OnnxParser.parse(%s) 失败: %s"
                               % (os.path.basename(onnx_path), " | ".join(errs)[:1500]))
        inp = network.get_input(0)
        rec["onnxInputShape"] = [int(d) for d in inp.shape]
        inp.shape = (-1, 3, 256, 256)
        rec["networkInputShape"] = [int(d) for d in inp.shape]
        rec["networkOutputShapes"] = [[int(d) for d in network.get_output(i).shape]
                                      for i in range(network.num_outputs)]
        cfg = builder.create_builder_config()
        pool = getattr(trt.MemoryPoolType, "WORKSPACE", None)
        if pool is not None and hasattr(cfg, "set_memory_pool_limit"):
            cfg.set_memory_pool_limit(pool, WORKSPACE)
        if want_fp16:
            members = {}
            for name, val in getattr(trt.BuilderFlag, "__members__", {}).items():
                try:
                    members[name] = int(val)
                except Exception:  # noqa: BLE001
                    members[name] = str(val)
            rec["builderFlagMembers"] = members
            if "FP16" in members:
                cfg.set_flag(trt.BuilderFlag.FP16)
                rec["fp16FlagApi"] = "config.set_flag(BuilderFlag.FP16)"
            else:
                rec["fp16FlagApi"] = "absent"
                try:                                  # 故意调一次，取 AttributeError 原文
                    cfg.set_flag(trt.BuilderFlag.FP16)
                except BaseException as exc:          # noqa: BLE001
                    raise RuntimeError(
                        "TRT %s 拒绝 FP16 精度 flag：config.set_flag(BuilderFlag.FP16) → %s: %s；"
                        "BuilderFlag 实有成员=%s"
                        % (getattr(trt, "__version__", "?"), type(exc).__name__, exc,
                           sorted(members))) from exc
        prof = builder.create_optimization_profile()
        prof.set_shape(inp.name, PROFILE["min"], PROFILE["opt"], PROFILE["max"])
        cfg.add_optimization_profile(prof)
        t0 = time.perf_counter()
        ser = builder.build_serialized_network(network, cfg)
        rec["buildMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
        if ser is None:
            raise RuntimeError("build_serialized_network 返回 None（dynamic profile 构建失败）")
        data = bytes(ser)
        with open(out_path, "wb") as fh:
            fh.write(data)
        rec.update({"ok": True, "bytes": len(data)})
        eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(data)
        if eng is None:
            raise RuntimeError("反序列化刚建好的 engine 返回 None")
        rec["engineIO"] = {eng.get_tensor_name(i): {
            "shape": [int(d) for d in eng.get_tensor_shape(eng.get_tensor_name(i))],
            "dtype": str(eng.get_tensor_dtype(eng.get_tensor_name(i))),
            "mode": str(eng.get_tensor_mode(eng.get_tensor_name(i)))}
            for i in range(int(eng.num_io_tensors))}
        rec["layerCount"] = int(getattr(eng, "num_layers", 0) or 0)
    except BaseException as exc:                      # noqa: BLE001 - 原文与层名必须留存
        rec["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:2500])
        rec["traceback"] = traceback.format_exc()[-1200:]
        rec["nominatedLayers"] = _layer_hits(network, [rec["error"]] + col.errors())
    rec["logErrors"] = col.errors()
    if rec["nominatedLayers"] == []:
        rec["nominatedLayers"] = _layer_hits(network, col.errors())
    return rec


def stage_build():
    from trt_backend import trt_import

    res = {"ok": False, "attempts": [], "errors": []}
    trt, info = trt_import()
    res["dllDir"] = {"dir": info["dir"], "source": info["source"]}
    res["trtVersion"] = getattr(trt, "__version__", None)
    builder_col = Collector(trt)                      # logger 必须活到循环结束（收原始错误行）
    builder = trt.Builder(builder_col.logger)
    routes = [("a_static_fp32_onnx_dynprofile_fp16flag", ONNX, False, True, DYN_FP16),
              ("a2_static_fp32_onnx_dynprofile_no_fp16", ONNX, False, False, DYN_FP32),
              ("b_fp16_onnx_dynprofile_stronglytyped", FP16_ONNX, True, False, DYN_FP16)]
    for tag, onnx_path, strongly, want_fp16, out_path in routes:
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0 and tag.startswith(("a2", "b")):
            res["attempts"].append({"route": tag, "ok": True, "reused": True,
                                    "engine": rel(out_path), "bytes": os.path.getsize(out_path)})
            res["ok"] = True
            continue
        rec = _build(trt, builder, tag, onnx_path, strongly, want_fp16, out_path)
        rec["reused"] = False
        res["attempts"].append(rec)
        if rec["ok"]:
            res["ok"] = True
        else:
            res["errors"].append({"route": tag, "error": rec["error"],
                                  "logErrors": rec["logErrors"][:12],
                                  "nominatedLayers": rec["nominatedLayers"]})
    res["dynEngine"] = rel(DYN_FP16) if os.path.isfile(DYN_FP16) else None
    res["dynEngineFp32"] = rel(DYN_FP32) if os.path.isfile(DYN_FP32) else None
    res["report"] = _save("build", res)
    return res


# —— dynamic engine 前向（像素级复用 trt_backend 的 DLL/cudart 解析，不改它） ——
class DynSession:
    """支持 set_input_shape 的最小前向会话：H2D → execute_async_v3 → D2H → 同步后停表。"""

    def __init__(self, path):
        from trt_backend import trt_import, trt_load_cudart

        self.trt, self.dll = trt_import()
        self.cuda = trt_load_cudart(self.dll["dir"])
        logger = self.trt.Logger(self.trt.Logger.ERROR)
        with open(path, "rb") as fh:
            blob = fh.read()
        self.engine = self.trt.Runtime(logger).deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError("deserialize_cuda_engine 返回 None: %s" % path)
        self.ctx = self.engine.create_execution_context()
        self.io = []
        for i in range(int(self.engine.num_io_tensors)):
            name = self.engine.get_tensor_name(i)
            is_in = "INPUT" in str(self.engine.get_tensor_mode(name)).upper()
            self.io.append({"name": name, "isInput": is_in,
                            "dtype": _np_dtype(self.engine.get_tensor_dtype(name))})
        self.inp = [i for i in self.io if i["isInput"]][0]
        self.bufs = {}

    def _buf(self, name, shape, dtype):
        key = (name, tuple(shape), dtype)
        buf = self.bufs.get(key)
        if buf is None:
            count = 1
            for d in shape:
                count *= int(d)
            nbytes = count * np.dtype(dtype).itemsize
            ptr = ctypes.c_void_p()
            if self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)) != 0:
                raise RuntimeError("cudaMalloc(%d) 失败: %s %s" % (nbytes, name, list(shape)))
            buf = {"ptr": ptr, "addr": int(ptr.value or 0), "count": count, "nbytes": nbytes}
            self.bufs[key] = buf
            self.ctx.set_tensor_address(name, buf["addr"])
        return buf

    def _out_shapes(self):
        out = {}
        for it in self.io:
            if it["isInput"]:
                continue
            shape = [int(d) for d in self.ctx.get_tensor_shape(it["name"])]
            if any(d <= 0 for d in shape):
                raise RuntimeError("输出 %s 形状未解析: %s（set_input_shape 未生效）"
                                   % (it["name"], shape))
            self._buf(it["name"], shape, it["dtype"])
            out[it["name"]] = shape
        return out

    def forward(self, host_in):
        arr = np.ascontiguousarray(host_in, dtype=self.inp["dtype"])
        if not self.ctx.set_input_shape(self.inp["name"], tuple(int(d) for d in arr.shape)):
            raise RuntimeError("set_input_shape(%s, %s) 返回 False"
                               % (self.inp["name"], list(arr.shape)))
        shapes = self._out_shapes()
        ibuf = self._buf(self.inp["name"], list(arr.shape), self.inp["dtype"])
        if self.cuda.cudaMemcpy(ibuf["ptr"], arr.ctypes.data_as(ctypes.c_void_p),
                                ctypes.c_size_t(arr.nbytes), H2D) != 0:
            raise RuntimeError("cudaMemcpyH2D 失败")
        if not self.ctx.execute_async_v3(0):
            raise RuntimeError("execute_async_v3 返回 false")
        outs = {}
        for name, shape in shapes.items():
            it = [i for i in self.io if i["name"] == name][0]
            buf = self.bufs[(name, tuple(shape), it["dtype"])]
            host = np.empty(buf["count"], dtype=it["dtype"])
            if self.cuda.cudaMemcpy(host.ctypes.data_as(ctypes.c_void_p), buf["ptr"],
                                    ctypes.c_size_t(buf["nbytes"]), D2H) != 0:
                raise RuntimeError("cudaMemcpyD2H 失败: " + name)
            outs[name] = host.reshape(shape).astype(np.float32)
        if self.cuda.cudaDeviceSynchronize() != 0:
            raise RuntimeError("cudaDeviceSynchronize 失败")
        return outs


def _tensor(img):
    import detect_image as di

    canvas, tf = di.letterbox(img)
    feed = (canvas.astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(np.transpose(feed, (2, 0, 1))[None, ...]), tf


def _load_imgs():
    from PIL import Image

    with Image.open(IMG) as pil:
        a = np.asarray(pil.convert("RGB"))
    b = np.ascontiguousarray(a[:, ::-1])          # 派生第二张不同图（水平镜像）
    return a, b


def stage_bench():
    from trt_backend import TRTSession

    res = {"ok": False, "runs": RUNS, "warmup": WARMUP, "errors": [],
           "staticFp16Serial4": None, "dyn": {}}
    img, _ = _load_imgs()
    x1, _ = _tensor(img)
    x4 = np.repeat(x1, 4, axis=0)
    sess = TRTSession(STATIC_FP16)
    res["staticFp16"] = {"engine": rel(STATIC_FP16), "io": [i["name"] + str(i["shape"])
                                                           for i in sess.io]}

    def serial4():
        for _ in range(4):
            sess.forward(x1)

    res["staticFp16Single"] = bench(lambda: sess.forward(x1))
    res["staticFp16Serial4"] = bench(serial4)
    try:
        dyn = DynSession(DYN_FP16)
    except Exception as exc:                          # noqa: BLE001
        res["errors"].append("DynSession(%s): %s: %s" % (rel(DYN_FP16), type(exc).__name__, exc))
        res["report"] = _save("bench", res)
        return res
    for batch in (1, 2, 4):
        x = np.ascontiguousarray(x4[:batch])
        try:
            outs = dyn.forward(x)
            res["dyn"]["b%d" % batch] = bench(lambda y=x: dyn.forward(y))
            res["dyn"]["b%d" % batch]["outShapes"] = {k: list(v.shape) for k, v in outs.items()}
        except Exception as exc:                      # noqa: BLE001 - 原文回传
            res["errors"].append("forward b%d: %s: %s" % (batch, type(exc).__name__, str(exc)[:600]))
    res["ok"] = bool(res["staticFp16Serial4"]) and bool(res.get("dyn"))
    res["report"] = _save("bench", res)
    return res


def _decode_vec(outs, tf, batch):
    """主张 3 要的向量化口径：一次 argmax 覆盖 (B,21,512)，B 行各解各的。"""
    import detect_image as di

    x = np.argmax(outs["simcc_x"], axis=-1).astype(np.float32)     # (B,21)
    y = np.argmax(outs["simcc_y"], axis=-1).astype(np.float32)
    kps = np.empty((batch, x.shape[1], 3), dtype=np.float32)
    kps[:, :, 0] = (x / di.SPLIT - tf["padX"]) / tf["scale"]
    kps[:, :, 1] = (y / di.SPLIT - tf["padY"]) / tf["scale"]
    kps[:, :, 2] = np.minimum(outs["simcc_x"].max(axis=-1), outs["simcc_y"].max(axis=-1))
    return kps


def _dev(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(np.max(np.linalg.norm(a[:, :2] - b[:, :2], axis=1)))


def stage_parity():
    import detect_image as di
    from trt_backend import TRTSession

    res = {"ok": False, "errors": [], "devPx": {}, "notes": [], "refs": {}}
    a, b = _load_imgs()
    xa, tfa = _tensor(a)
    xb, tfb = _tensor(b)
    dyn = DynSession(DYN_FP16)
    single_a = _decode_vec(dyn.forward(xa), tfa, 1)[0]
    single_b = _decode_vec(dyn.forward(xb), tfb, 1)[0]
    # 参照系：静态 fp16 engine（既有产物）与 ORT-fp32 ONNX，防止「dyn engine 一致地胡说」蒙混过关
    try:
        st = TRTSession(STATIC_FP16)
        outs = st.forward(xa)
        names = st.output_names
        st_dict = {n: o for n, o in zip(names, outs)}
        res["refs"]["staticFp16DecodeKps"] = list(np.asarray(
            di._decode_kps([st_dict["simcc_x"], st_dict["simcc_y"]], tfa)).shape)
        res["devPx"]["dynB1_vs_staticFp16"] = round(
            _dev(single_a, di._decode_kps([st_dict["simcc_x"], st_dict["simcc_y"]], tfa)), 3)
    except Exception as exc:                          # noqa: BLE001
        res["errors"].append("static fp16 对照: %s: %s" % (type(exc).__name__, str(exc)[:400]))
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        o = sess.run(None, {name: xa})
        od = {"simcc_x": np.asarray(o[0]), "simcc_y": np.asarray(o[1])}
        res["devPx"]["dynB1_vs_ortFp32"] = round(_dev(single_a, di._decode_kps(o, tfa)), 3)
        res["refs"]["ortFp32OutShapes"] = [list(od["simcc_x"].shape), list(od["simcc_y"].shape)]
    except Exception as exc:                          # noqa: BLE001
        res["errors"].append("ORT 对照: %s: %s" % (type(exc).__name__, str(exc)[:400]))
    dup = dyn.forward(np.ascontiguousarray(np.repeat(xa, 2, axis=0)))
    two = dyn.forward(np.ascontiguousarray(np.concatenate([xa, xb], axis=0)))
    four = dyn.forward(np.ascontiguousarray(np.repeat(xa, 4, axis=0)))
    res["outShapes"] = {"dup": {k: list(v.shape) for k, v in dup.items()},
                        "twoDiff": {k: list(v.shape) for k, v in two.items()},
                        "four": {k: list(v.shape) for k, v in four.items()}}
    res["dupRowIdentical"] = bool(np.array_equal(dup["simcc_x"][0], dup["simcc_x"][1]))
    kdup = _decode_vec(dup, tfa, 2)
    res["devPx"]["vecB2_dup_row0_vs_single"] = round(_dev(kdup[0], single_a), 3)
    res["devPx"]["vecB2_dup_row1_vs_single"] = round(_dev(kdup[1], single_a), 3)
    ktwo = _decode_vec(two, tfa, 2)
    res["devPx"]["vecB2_row0_vs_singleA"] = round(_dev(ktwo[0], single_a), 3)
    res["devPx"]["vecB2_row1_vs_singleB"] = round(_dev(ktwo[1], single_b), 3)
    kfour = _decode_vec(four, tfa, 4)
    res["devPx"]["vecB4_rows_vs_single"] = round(
        max(_dev(kfour[i], single_a) for i in range(4)), 3)
    # 现有解码（detect_image._decode_kps 只用 arr[0]）：喂 (B,21,512) 时会怎样
    legacy = di._decode_kps([two["simcc_x"], two["simcc_y"]], tfa)
    res["legacyDecode"] = {"shapeOut": list(np.asarray(legacy).shape),
                           "devPx_vs_singleA": round(_dev(legacy, single_a), 3),
                           "devPx_vs_trueSampleB": round(_dev(legacy, single_b), 3)}
    res["notes"].append("现有 _decode_kps 取 arr[0] 且返回 (21,3)：喂 B=2 输出时第 2 只手"
                        "被静默丢弃，得到的是样本 0 的坐标，与样本 1 真值差 %s px"
                        % res["legacyDecode"]["devPx_vs_trueSampleB"])
    res["vecDecodeMaxDevPx"] = round(max(v for k, v in res["devPx"].items()
                                         if k.startswith("vec")), 3)
    res["ok"] = True
    res["report"] = _save("parity", res)
    return res


def main():
    t0 = time.perf_counter()
    try:
        with open(CTL, "r", encoding="utf-8") as fh:
            stages = json.load(fh).get("stages") or list(STAGES)
    except (OSError, ValueError):
        stages = list(STAGES)
    summary = {"ok": False, "stagesRun": [], "stagesSkipped": [], "ctl": rel(CTL)}
    for stage in STAGES:
        if stage not in stages:
            summary["stagesSkipped"].append(stage)
            continue
        try:
            out = {"onnx": stage_onnx, "build": stage_build,
                   "bench": stage_bench, "parity": stage_parity}[stage]()
            summary[stage] = {k: v for k, v in out.items() if k != "traceback"}
            summary["stagesRun"].append(stage)
        except BaseException as exc:                  # noqa: BLE001 - 单阶段失败不中断
            summary[stage] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:800]),
                              "traceback": traceback.format_exc()[-1000:]}
            summary["stagesRun"].append(stage + ":failed")
    summary["ok"] = all(summary.get(s, {}).get("ok") for s in STAGES if s in stages)
    summary["wallMs"] = int((time.perf_counter() - t0) * 1000)
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
