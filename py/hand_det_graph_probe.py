"""图内硬编码后处理参数取证：把 rtmdet_hand.onnx 里 NonMaxSuppression / TopK 等节点的常量输入解析成真值。

不猜参数：遍历 graph.node，对 op_type 命中 {NonMaxSuppression, TopK, ...} 的节点，逐个把它的输入名
回溯到 initializer 或 Constant 节点，解出数值；再对 NMS 的 score/box 输入做两跳血缘，看分数在进 NMS
前有没有被乘/减/阈值裁剪。末行打印一行 JSON，完整报告落 .dev/hand_det_graph_report.json。
不改任何模型文件。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "py", "models", "rtmdet_hand.onnx")
OUT = os.path.join(ROOT, ".dev", "hand_det_graph_report.json")

INTEREST = ("NonMaxSuppression", "TopK", "Where", "NonZero", "Greater", "GreaterOrEqual",
            "Less", "LessOrEqual", "Clip", "Softmax", "Sigmoid", "ReduceMax", "ArgMax")
MAX_VALS = 8


def const_map(graph, onnx):
    """name -> (来源, 数值列表)。只收能被静态解出的量：initializer 与 Constant 节点属性。"""
    from onnx import numpy_helper

    vals = {}
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        vals[init.name] = ("initializer", [float(v) for v in arr.reshape(-1)[:MAX_VALS]], int(arr.size),
                           str(arr.dtype))
    for n in graph.node:
        if n.op_type != "Constant":
            continue
        for a in n.attribute:
            if a.name == "value":
                from onnx import numpy_helper as nh

                t = nh.to_array(a.t)
                vals[n.output[0]] = ("Constant-node", [float(v) for v in t.reshape(-1)[:MAX_VALS]],
                                     int(t.size), str(t.dtype))
    return vals


def main():
    import onnx

    res = {"model": os.path.relpath(MODEL, ROOT).replace("\\", "/"), "ok": False, "errors": [],
           "opHistogram": {}, "nmsNodes": [], "topkNodes": [], "otherConstOps": [],
           "postNmsChain": [], "scorePathTrace": [], "notes": []}
    try:
        model = onnx.load(MODEL)
        g = model.graph
        vals = const_map(g, onnx)
        producers = {}
        for idx, n in enumerate(g.node):
            for o in n.output:
                producers[o] = (idx, n)

        hist = {}
        for n in g.node:
            hist[n.op_type] = hist.get(n.op_type, 0) + 1
        res["opHistogram"] = dict(sorted(hist.items(), key=lambda kv: -kv[1])[:25])

        def resolve(name):
            if name in vals:
                src, v, size, dt = vals[name]
                return {"name": name, "const": True, "from": src, "value": v, "size": size, "dtype": dt}
            p = producers.get(name)
            return {"name": name, "const": False,
                    "producedBy": (p[1].op_type if p else ("graph-input" if any(
                        i.name == name for i in g.input) else "unknown")),
                    "producerInputs": (list(p[1].input)[:6] if p else [])}

        for idx, n in enumerate(g.node):
            if n.op_type in INTEREST:
                rec = {"idx": idx, "op": n.op_type, "name": n.name, "outputs": list(n.output),
                       "inputs": [resolve(i) for i in n.input],
                       "attrs": {a.name: (list(a.ints) if a.ints else list(a.floats) if a.floats
                                          else (a.i if a.type == onnx.AttributeProto.INT else
                                                a.f if a.type == onnx.AttributeProto.FLOAT else
                                                a.s.decode("utf-8", "replace"))) for a in n.attribute}}
                if n.op_type == "NonMaxSuppression":
                    res["nmsNodes"].append(rec)
                elif n.op_type in ("TopK", "ReduceMax", "Clip"):
                    res["topkNodes"].append(rec)
                else:
                    res["otherConstOps"].append(rec)

        # NMS 之后到输出的链路：谁消费 NMS 输出、谁最后拼出 dets/labels
        nms_idx = [i for i, n in enumerate(g.node) if n.op_type == "NonMaxSuppression"]
        if nms_idx:
            nms_out = set(g.node[nms_idx[0]].output)
            chain = []
            for idx, n in enumerate(g.node):
                if nms_out & set(n.input):
                    chain.append({"idx": idx, "op": n.op_type,
                                  "inputs": [resolve(i) for i in list(n.input)[:4]],
                                  "attrs": {a.name: (list(a.ints) if a.ints else
                                                     (a.i if a.type == onnx.AttributeProto.INT else
                                                      (a.f if a.type == onnx.AttributeProto.FLOAT else "")))
                                            for a in n.attribute}})
                    nms_out |= set(n.output)
            res["postNmsChain"] = chain

        # NMS 的 boxes / scores 输入往上两跳：看分数进 NMS 前被谁处理过
        if nms_idx:
            nms_in = list(g.node[nms_idx[0]].input)
            seen = set()
            frontier = [(i, 0) for i in nms_in[:3]]
            while frontier:
                name, depth = frontier.pop(0)
                if name in seen or depth > 2:
                    continue
                seen.add(name)
                p = producers.get(name)
                if not p:
                    res["scorePathTrace"].append({"name": name, "depth": depth, "op": "const/input"})
                    continue
                rec = {"name": name, "depth": depth, "op": p[1].op_type,
                       "opIdx": p[0], "attrs": {a.name: (list(a.ints) if a.ints else
                                                         (a.i if a.type == onnx.AttributeProto.INT else
                                                          (a.f if a.type == onnx.AttributeProto.FLOAT else "")))
                                                for a in p[1].attribute}}
                res["scorePathTrace"].append(rec)
                for i in list(p[1].input)[:3]:
                    frontier.append((i, depth + 1))

        res["ok"] = bool(res["nmsNodes"])
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1200:]

    try:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)
    print(json.dumps(res, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
