"""把 py/models/rtmdet_hand.onnx 造成 fp16 静态引擎 py/engines/rtmdet_hand_fp16.engine。

路线照 py/trt_build.py 的 fp16 腿：TRT 11.5 的 BuilderFlag 没有精度位，故先用 py/trt_fp16_onnx.py
把整图权重/值类型转 float16（io 仍 float32，首尾插 Cast；NonMaxSuppression/TopK/Resize 等
FP32_ONLY_OPS 两翼插 Cast 保原精度），再用 create_network(1<<STRONGLY_TYPED) 建网，静态输入
1x3x320x320。只写 py/engines/ 下 rtmdet_hand_{pre_nms,fp16}.onnx 与 rtmdet_hand_fp16.engine，
对 end2end_*.engine 做硬禁止（那份归 py/trt_build.py）。

截断点：原图末段是 NMS → Gather → Shape/Less/Where 求 min(100, m) → 动态 K 的 TopK。
TRT 11.5 解析器在「数据相关 K 的 TopK」处直接报 symbolicCoord 断言失败（见 .dev 报告），
故 engine 只图到 NMS 的两个输入（topk 后的框 boxes=[k,4] 与分数 scores=[1,k]），
NMS 与末段 top-100 由调用侧 numpy 复刻（阈值/参数在建引擎时从原图 initializer 读出并记录）。
末行输出一行 JSON（probe 读末行），含构建耗时 buildMs、字节数 bytes、io 形状/类型与失败原文。
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ONNX = os.path.join(HERE, "models", "rtmdet_hand.onnx")
ENGINES = os.path.join(HERE, "engines")
PRE_NMS_ONNX = os.path.join(ENGINES, "rtmdet_hand_pre_nms.onnx")
FP16_ONNX = os.path.join(ENGINES, "rtmdet_hand_fp16.onnx")
ENGINE = os.path.join(ENGINES, "rtmdet_hand_fp16.engine")
REPORT = os.path.join(ENGINES, "rtmdet_hand_build_report.json")
INPUT_SHAPE = (1, 3, 320, 320)
WORKSPACE_BYTES = 1 << 30
FORBIDDEN_PREFIX = "end2end_"
# 截断点：NMS 的两个输入张量（topk 后的框 [k,4] 与分数 [1,k]），以及输出改名
NMS_IN_BOXES, NMS_IN_SCORES = "1462", "1465"
OUT_BOXES, OUT_SCORES = "boxes", "scores"


def _guard(path):
    """end2end_*.engine 是 pose 侧既有产物，本脚本一律不许写。"""
    if os.path.basename(path).startswith(FORBIDDEN_PREFIX):
        raise RuntimeError("拒绝写入 %s：end2end_*.engine 由 py/trt_build.py 独占" % path)
    return path


def _other_engines():
    """既有 engine（end2end_*.engine 等）的字节数+mtime：构建后逐条对账，证明没被本脚本碰过。"""
    import glob

    out = {}
    for path in sorted(glob.glob(os.path.join(ENGINES, "*.engine"))):
        if path == ENGINE:
            continue
        out[os.path.basename(path)] = {"bytes": os.path.getsize(path),
                                       "mtime": round(os.path.getmtime(path), 3)}
    return out


def _src(depth=1):
    try:
        return "py/rtmdet_trt_build.py:%d" % sys._getframe(depth).f_lineno
    except Exception:                                     # noqa: BLE001
        return "py/rtmdet_trt_build.py:?"


def _err(stage, exc, where=None):
    return {"stage": stage, "where": where or _src(), "type": type(exc).__name__,
            "text": str(exc)[:1500], "traceback": traceback.format_exc()[-1200:]}


def _io(trt, engine):
    """engine 的 io 清单（TRT 10/11 tensor API 优先，老 binding API 兜底）。"""
    out = []
    if hasattr(engine, "num_io_tensors"):
        for i in range(int(engine.num_io_tensors)):
            name = engine.get_tensor_name(i)
            out.append({"name": name,
                        "shape": [int(d) for d in engine.get_tensor_shape(name)],
                        "dtype": str(engine.get_tensor_dtype(name)),
                        "mode": str(engine.get_tensor_mode(name))})
    else:
        for i in range(int(engine.num_bindings)):
            out.append({"name": engine.get_binding_name(i),
                        "shape": [int(d) for d in engine.get_binding_shape(i)],
                        "dtype": str(engine.get_binding_dtype(i)),
                        "mode": "INPUT" if engine.binding_is_input(i) else "OUTPUT"})
    return out


def _engine_evidence(trt, path):
    """反序列化核验：字节数、层数、io、fp16 张量数（证明 fp16 真进引擎）。"""
    ev = {"bytes": os.path.getsize(path), "layers": None, "io": [],
          "halfIo": [], "deserializeOk": False}
    with open(path, "rb") as fh:
        blob = fh.read()
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(blob)
    if eng is None:
        return ev
    ev["deserializeOk"] = True
    ev["layers"] = int(getattr(eng, "num_layers", 0) or 0)
    ev["io"] = _io(trt, eng)
    ev["halfIo"] = [i["name"] for i in ev["io"] if "HALF" in i["dtype"].upper()]
    if hasattr(eng, "create_engine_inspector"):
        try:
            insp = eng.create_engine_inspector()
            fmt = getattr(getattr(trt, "LayerInformationFormat", None), "ONELINE", None)
            if fmt is not None:
                lines = [ln for ln in insp.get_engine_information(fmt).splitlines()[1:] if ln.strip()]
                ev["inspector"] = {"layerLines": len(lines), "first": lines[:3]}
        except Exception as exc:                          # noqa: BLE001
            ev["inspector"] = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
    return ev


_INT_TYPES = ("INT64", "INT32", "INT8", "UINT8", "BOOL")


def _src_elem_types():
    """源 ONNX 经 shape-inference 后的张量 elem_type 表（判「这个 Cast 是在给非浮点张量套 fp16」）。"""
    import onnx
    from onnx import TensorProto

    inf = onnx.shape_inference.infer_shapes(onnx.load(ONNX))
    types = {}
    for coll in (inf.graph.input, inf.graph.value_info, inf.graph.output):
        for vi in coll:
            et = vi.type.tensor_type.elem_type
            if et:
                types[vi.name] = int(et)
    for init in inf.graph.initializer:
        types.setdefault(init.name, int(init.data_type))
    return types, {int(getattr(TensorProto, n)): n for n in _INT_TYPES}


def _graph_facts(types, int_codes):
    """构建报告用：io 形状、NMS/TopK 前后链条的张量类型（解释解析器为何拒绝某节点）。"""
    import onnx
    from onnx import TensorProto

    model = onnx.load(ONNX)
    named = {int(getattr(TensorProto, n)): n for n in
             ("FLOAT", "FLOAT16", "INT64", "INT32", "INT8", "UINT8", "BOOL")}
    facts = {"io": [], "nmsChain": []}
    for vi in list(model.graph.input) + list(model.graph.output):
        tt = vi.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in tt.shape.dim]
        facts["io"].append({"name": vi.name, "dtype": named.get(int(tt.elem_type)),
                            "shape": dims})
    producers = {}
    for idx, node in enumerate(model.graph.node):
        for out in node.output:
            if out:
                producers[out] = (idx, node)
    interesting = ("TopK", "NonMaxSuppression", "Where", "Less", "Gather", "Concat", "Cast")
    for idx, node in enumerate(model.graph.node):
        if node.op_type not in interesting or idx < 410:
            continue
        item = {"idx": idx, "op": node.op_type, "name": node.name,
                "outputs": list(node.output), "inputs": []}
        for src in node.input:
            if not src:
                continue
            prod = producers.get(src)
            item["inputs"].append({"name": src,
                                   "type": named.get(types.get(src), str(types.get(src))),
                                   "producer": "%s#%d" % (prod[1].op_type, prod[0]) if prod else
                                   ("initializer" if any(i.name == src for i in
                                                         model.graph.initializer) else "?")})
        facts["nmsChain"].append(item)
    return facts


def _truncate_pre_nms():
    """把原图截到 NMS 之前：只保留 boxes/scores 的祖先节点，输出改名 boxes/scores。

    原图末段（NMS → Gather → Shape/Less/Where → 动态 K TopK → dets/labels）在 TRT 11.5 里过不去：
    TopK 的 K 由 NMS 结果数算出来（数据相关），解析器报 symbolicCoord 断言失败。截断后 engine 只算到
    NMS 的两个输入，NMS 与末段 top-100 交给调用侧 numpy 复刻（参数在建图时从原 NMS 节点读出并回报）。
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(ONNX)
    g = model.graph
    nms = next((n for n in g.node if n.op_type == "NonMaxSuppression"), None)
    if nms is None:
        raise RuntimeError("原图里找不到 NonMaxSuppression 节点")
    params = {}
    for key, src in zip(("maxOutputBoxes", "iouThreshold", "scoreThreshold"), nms.input[2:5]):
        init = next((i for i in g.initializer if i.name == src), None)
        params[key] = float(numpy_helper.to_array(init).reshape(-1)[0]) if init is not None else None
    params["iouThresholdFrom"] = nms.input[3]
    params["boxFormat"] = "corners(y1,x1,y2,x2) per ONNX NonMaxSuppression center_point_box=0"

    producers = {}
    for idx, node in enumerate(g.node):
        for out in node.output:
            if out:
                producers[out] = idx
    need, stack = set(), [NMS_IN_BOXES, NMS_IN_SCORES]
    while stack:
        idx = producers.get(stack.pop())
        if idx is None or idx in need:
            continue
        need.add(idx)
        stack.extend(g.node[idx].input)
    # shape 推断：直接把各节点都清空的下游删掉后，用原图推断出来的 value_info 给输出定类型/形状
    infer = onnx.shape_inference.infer_shapes(onnx.load(ONNX))
    vi_by_name = {vi.name: vi for vi in list(infer.graph.value_info) + list(infer.graph.output)}
    rename = {NMS_IN_BOXES: OUT_BOXES, NMS_IN_SCORES: OUT_SCORES}
    kept = []
    for idx, node in enumerate(g.node):
        if idx not in need:
            continue
        for i, out in enumerate(node.output):
            if out in rename:
                node.output[i] = rename[out]
        kept.append(node)
    outs = []
    for name in (OUT_BOXES, OUT_SCORES):
        src_vi = vi_by_name.get(NMS_IN_BOXES if name == OUT_BOXES else NMS_IN_SCORES)
        if src_vi is None:
            raise RuntimeError("原图推断结果里没有 %s 的类型信息" % name)
        vi = helper.ValueInfoProto()
        vi.CopyFrom(src_vi)
        vi.name = name
        outs.append(vi)
    graph = helper.make_graph(kept, g.name + "_pre_nms", list(g.input), outs,
                             initializer=list(g.initializer))
    truncated = helper.make_model(graph, opset_imports=list(model.opset_import),
                                  producer_name="rtmdet_trt_build")
    truncated.ir_version = model.ir_version
    onnx.checker.check_model(truncated)
    onnx.save(truncated, PRE_NMS_ONNX)
    params.update({"onnx": os.path.relpath(PRE_NMS_ONNX, ROOT).replace("\\", "/"),
                   "nodes": len(kept), "droppedNodes": len(g.node) - len(kept),
                   "outputs": [{"name": o.name,
                                "dtype": int(o.type.tensor_type.elem_type),
                                "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param
                                          for d in o.type.tensor_type.shape.dim]} for o in outs],
                   "bytes": os.path.getsize(PRE_NMS_ONNX)})
    return params


def _fix_int_casts(path, types, int_codes):
    """删掉「把 int/bool 张量 Cast 成 float16」的节点（trt_fp16_onnx 对 blocked op 的全部输出
    一律套回 fp16，TopK 的 indices 因此变成 Half，TRT 解析 Gather 时直接报
    「indices input has type Half but must have Int64/Int32」）；消费方改接 Cast 的输入名。
    """
    import onnx

    model = onnx.load(path)
    g = model.graph
    drop, subst = set(), {}
    for idx, node in enumerate(g.node):
        if node.op_type != "Cast" or len(node.input) != 1 or not node.input[0]:
            continue
        to = next((int(a.i) for a in node.attribute if a.name == "to"), None)
        # 判据看 Cast 的输出名（= 源 ONNX 里的原张量名），输入名是转换时新造的 f32out 中间名
        if to is None or int_codes.get(types.get(node.output[0])) not in _INT_TYPES:
            continue
        drop.add(idx)
        subst[node.output[0]] = node.input[0]

    def resolve(name):
        seen = set()
        while name in subst and name not in seen:
            seen.add(name)
            name = subst[name]
        return name

    kept = []
    for idx, node in enumerate(g.node):
        if idx in drop:
            continue
        for i, src in enumerate(node.input):
            if src:
                node.input[i] = resolve(src)
        kept.append(node)
    if drop:
        g.ClearField("node")
        g.node.extend(kept)
        g.ClearField("value_info")
        onnx.checker.check_model(model)
        onnx.save(model, path)
    return {"droppedCasts": len(drop), "rewired": sorted(subst)}


def _convert_fp16(rec, types, int_codes):
    """截断图 → 整图 fp16 ONNX（io 保 float32）+ 修掉 int→fp16 的非法 Cast（TopK 索引）。"""
    rec["stage"] = "convert_onnx_fp16"
    rec["where"] = _src()
    import trt_fp16_onnx
    rep = trt_fp16_onnx.convert(PRE_NMS_ONNX, FP16_ONNX)
    rec["fp16Onnx"] = {k: rep.get(k) for k in
                       ("ok", "bytes", "initConverted", "castsInserted", "blockedOps",
                        "inputs", "outputs", "error", "traceback")}
    rec["fp16Onnx"]["path"] = os.path.relpath(FP16_ONNX, ROOT).replace("\\", "/")
    rec["fp16Onnx"]["reused"] = False
    if not rep.get("ok"):
        raise RuntimeError("fp16 ONNX 转换失败: %s" % rep.get("error"))
    rec["stage"] = "fix_int_casts"
    rec["where"] = _src()
    rec["fp16Onnx"]["intCastFix"] = _fix_int_casts(FP16_ONNX, types, int_codes)
    rec["fp16Onnx"]["bytes"] = os.path.getsize(FP16_ONNX)
    return FP16_ONNX


def build():
    t0 = time.perf_counter()
    rec = {"ok": False, "stage": "start", "where": _src(), "error": None, "nodeCount": None,
           "engine": None, "buildMs": None, "bytes": None, "fp16Onnx": None}
    try:
        _guard(ENGINE)
        os.makedirs(ENGINES, exist_ok=True)
        rec["othersBefore"] = _other_engines()
        from trt_backend import trt_import
        rec["stage"] = "import_tensorrt"
        rec["where"] = _src()
        trt, dll = trt_import()
        rec["trtVersion"] = getattr(trt, "__version__", None)
        rec["dllDir"] = {"dir": dll.get("dir"), "source": dll.get("source")}
        rec["onnx"] = {"path": os.path.relpath(ONNX, ROOT).replace("\\", "/"),
                       "bytes": os.path.getsize(ONNX)}
        types, int_codes = _src_elem_types()
        rec["graphFacts"] = _graph_facts(types, int_codes)
        rec["stage"] = "truncate_pre_nms"
        rec["where"] = _src()
        rec["nmsParams"] = _truncate_pre_nms()
        fp16_onnx = _convert_fp16(rec, types, int_codes)

        logger = trt.Logger(trt.Logger.WARNING)
        if hasattr(trt, "init_libnvinfer_plugins"):
            trt.init_libnvinfer_plugins(logger, "")
        builder = trt.Builder(logger)
        st = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
        if st is None:
            raise RuntimeError("NetworkDefinitionCreationFlag 无 STRONGLY_TYPED")
        rec["precisionRoute"] = "strongly_typed_onnx_fp16"
        rec["stronglyTyped"] = True
        rec["stage"] = "create_network"
        rec["where"] = _src()
        network = builder.create_network(1 << int(st))
        rec["stage"] = "onnx_parse"
        rec["where"] = _src()
        parser = trt.OnnxParser(network, logger)
        with open(fp16_onnx, "rb") as fh:
            blob = fh.read()
        if not parser.parse(blob):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("OnnxParser.parse(%s) 失败: %s"
                               % (os.path.basename(fp16_onnx), " | ".join(errs)[:1500]))
        rec["nodeCount"] = int(network.num_layers)
        rec["stage"] = "input_shape"
        rec["where"] = _src()
        inp = network.get_input(0)
        rec["onnxInputShape"] = [int(d) for d in inp.shape]
        if [int(d) for d in inp.shape] != list(INPUT_SHAPE):
            inp.shape = INPUT_SHAPE
        rec["inputShape"] = [int(d) for d in inp.shape]
        rec["outputs"] = [{"name": network.get_output(i).name,
                           "shape": [int(d) for d in network.get_output(i).shape]}
                          for i in range(network.num_outputs)]

        rec["stage"] = "create_builder_config"
        rec["where"] = _src()
        config = builder.create_builder_config()
        pool = getattr(getattr(trt, "MemoryPoolType", None), "WORKSPACE", None)
        if pool is not None and hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(pool, WORKSPACE_BYTES)
            rec["workspace"] = "set_memory_pool_limit(WORKSPACE,%d)" % WORKSPACE_BYTES
        rec["stage"] = "build_serialized_network"
        rec["where"] = _src()
        tb = time.perf_counter()
        serialized = builder.build_serialized_network(network, config)
        rec["buildMs"] = round((time.perf_counter() - tb) * 1000.0, 1)
        if serialized is None:
            raise RuntimeError("build_serialized_network 返回 None（strongly-typed fp16）")
        rec["stage"] = "serialize_write"
        rec["where"] = _src()
        data = bytes(serialized)
        with open(ENGINE, "wb") as fh:
            fh.write(data)
        rec["engine"] = os.path.relpath(ENGINE, ROOT).replace("\\", "/")
        rec["bytes"] = len(data)
        rec["stage"] = "engine_evidence"
        rec["where"] = _src()
        rec["evidence"] = _engine_evidence(trt, ENGINE)
        rec["ok"] = bool(rec["evidence"]["deserializeOk"] and rec["bytes"] > 0)
    except Exception as exc:                              # noqa: BLE001 - 原文必须原样回传
        rec.update(_err("build:%s" % rec["stage"], exc, rec["where"]))
    rec["othersAfter"] = _other_engines()
    rec["othersUntouched"] = rec["othersBefore"] == rec["othersAfter"]
    rec["wallMs"] = int((time.perf_counter() - t0) * 1000)
    return rec


def main():
    rec = build()
    out = {k: rec.get(k) for k in ("ok", "stage", "where", "error", "traceback", "buildMs",
                                   "bytes", "engine", "trtVersion", "dllDir", "onnx",
                                   "onnxInputShape", "inputShape", "outputs", "nodeCount",
                                   "precisionRoute", "stronglyTyped", "workspace", "wallMs",
                                   "nmsParams", "othersUntouched")}
    out["othersEngines"] = rec.get("othersAfter")
    out["fp16Onnx"] = ({k: rec["fp16Onnx"].get(k) for k in
                        ("path", "bytes", "reused", "initConverted", "castsInserted", "blockedOps")}
                       if rec.get("fp16Onnx") else None)
    ev = rec.get("evidence") or {}
    out["evidence"] = {"bytes": ev.get("bytes"), "layers": ev.get("layers"), "io": ev.get("io"),
                       "halfIo": ev.get("halfIo"), "inspector": ev.get("inspector")}
    try:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        out["reportError"] = str(exc)
    out["report"] = os.path.relpath(REPORT, ROOT).replace("\\", "/")
    print(json.dumps(out, ensure_ascii=True), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
