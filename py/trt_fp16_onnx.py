"""把端到端 ONNX 的权重/值类型整体转成 float16，产出 strongly-typed 网络可用的副本。

TRT 11.5 已无 BuilderFlag.FP16（枚举清单见 py/trt_api_probe.py），精度只能由网络自带的
张量类型表达：whole-graph fp16 + 首尾 Cast 保持 io 仍为 float32，于是调用侧
（letterbox / SimCC 解码）与 fp32 路径逐字节同构，差别只在算力单元。
FP32_ONLY_OPS 里的算子两翼插 Cast 保原精度。
只读 py/models/end2end.onnx，只写调用方给的 out_path。
"""
FP32_ONLY_OPS = frozenset({
    "NonMaxSuppression", "RoiAlign", "Resize", "Upsample", "GridSample", "ScatterND",
    "GatherND", "Range", "NonZero", "TopK", "CropAndResize", "QuantizeLinear",
    "DequantizeLinear", "If", "Loop", "Scan", "TfIdfVectorizer",
})


def convert(onnx_path, out_path, keep_io_types=True):
    """返回 {ok, out, bytes, initConverted, castsInserted, blockedOps, inputs, outputs, error}。"""
    import os

    import numpy as np                                 # noqa: F401 - onnx helper 依赖
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rep = {"ok": False, "src": onnx_path, "out": out_path, "bytes": None,
           "initConverted": 0, "castsInserted": 0, "blockedOps": {}, "opsHistogram": {},
           "inputs": [], "outputs": [], "error": None}
    try:
        model = onnx.load(onnx_path)
        g = model.graph
        dtype = {}
        for init in g.initializer:                        # 权重：float32 → float16
            if init.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(init).astype(np.float16)
                init.CopyFrom(numpy_helper.from_array(arr, init.name))
                rep["initConverted"] += 1
            dtype[init.name] = init.data_type
        for vi in g.input:
            if vi.type.tensor_type.elem_type == TensorProto.FLOAT and keep_io_types:
                dtype[vi.name] = TensorProto.FLOAT        # io 保持 fp32，内部另插 Cast
            else:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT16
                dtype[vi.name] = TensorProto.FLOAT16
        for vi in list(g.value_info) + list(g.output):
            if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT16
                dtype[vi.name] = TensorProto.FLOAT16
        g.ClearField("value_info")                        # 转换后形状信息失效，交解析器推算

        uniq = [0]

        def name_of(base):
            uniq[0] += 1
            return "%s__c%d" % (base, uniq[0])

        new_nodes = []
        for node in g.node:
            rep["opsHistogram"][node.op_type] = rep["opsHistogram"].get(node.op_type, 0) + 1
            if node.op_type == "Cast":                    # 图内 Cast to FLOAT 一并降到 half
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT:
                        attr.i = TensorProto.FLOAT16
            if node.op_type in FP32_ONLY_OPS:
                rep["blockedOps"][node.op_type] = rep["blockedOps"].get(node.op_type, 0) + 1
                for i, src in enumerate(list(node.input)):
                    if src and dtype.get(src) == TensorProto.FLOAT16:
                        wide = name_of(src + "_f32")
                        new_nodes.append(helper.make_node("Cast", [src], [wide],
                                                          to=int(TensorProto.FLOAT)))
                        dtype[wide] = TensorProto.FLOAT
                        node.input[i] = wide
                        rep["castsInserted"] += 1
                nailed = []
                for i, dst in enumerate(list(node.output)):
                    if not dst:
                        continue
                    narrow = name_of(dst + "_f32out")
                    node.output[i] = narrow
                    dtype[narrow] = TensorProto.FLOAT
                    nailed.append((narrow, dst))
                new_nodes.append(node)
                for narrow, dst in nailed:                # 该算子输出再降回 half，下游沿用原名
                    new_nodes.append(helper.make_node("Cast", [narrow], [dst],
                                                      to=int(TensorProto.FLOAT16)))
                    dtype[dst] = TensorProto.FLOAT16
                    rep["castsInserted"] += 1
                continue
            for dst in node.output:
                if dst:
                    dtype[dst] = TensorProto.FLOAT16
            new_nodes.append(node)

        g.ClearField("node")
        g.node.extend(new_nodes)

        if keep_io_types:
            head = []
            for vi in g.input:                            # 首 Cast：fp32 输入 → half 内部名
                if vi.type.tensor_type.elem_type != TensorProto.FLOAT:
                    continue
                half = name_of(vi.name + "_half")
                head.append(helper.make_node("Cast", [vi.name], [half],
                                             to=int(TensorProto.FLOAT16)))
                for nd in g.node:
                    for i, src in enumerate(nd.input):
                        if src == vi.name:
                            nd.input[i] = half
                rep["castsInserted"] += 1
            if head:
                kept = list(g.node)
                g.ClearField("node")
                g.node.extend(head + kept)
            tail = []
            for vi in g.output:                           # 尾 Cast：half → 原 fp32 输出名
                if vi.type.tensor_type.elem_type != TensorProto.FLOAT16:
                    continue
                half = name_of(vi.name + "_out16")
                for nd in reversed(list(g.node)):
                    names = list(nd.output)
                    if vi.name in names:
                        nd.output[names.index(vi.name)] = half
                        break
                tail.append(helper.make_node("Cast", [half], [vi.name],
                                             to=int(TensorProto.FLOAT)))
                vi.type.tensor_type.elem_type = TensorProto.FLOAT
                rep["castsInserted"] += 1
            if tail:
                kept = list(g.node)
                g.ClearField("node")
                g.node.extend(kept + tail)

        onnx.checker.check_model(model)
        onnx.save(model, out_path)
        rep["bytes"] = os.path.getsize(out_path)
        rep["inputs"] = [{"name": i.name, "type": TensorProto.DataType.Name(
            i.type.tensor_type.elem_type)} for i in g.input]
        rep["outputs"] = [{"name": o.name, "type": TensorProto.DataType.Name(
            o.type.tensor_type.elem_type)} for o in g.output]
        rep["opset"] = [{"domain": o.domain or "ai.onnx", "version": o.version}
                        for o in model.opset_import]
        rep["ok"] = True
    except Exception as exc:                              # noqa: BLE001 - 原文回传
        import traceback

        rep["error"] = "%s: %s" % (type(exc).__name__, exc)
        rep["traceback"] = traceback.format_exc()[-1500:]
    return rep
