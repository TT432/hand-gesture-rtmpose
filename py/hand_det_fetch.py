"""下载 mmpose onnx_sdk 的 RTMDet-nano-hand 检测器 zip，解出 end2end.onnx → py/models/rtmdet_hand.onnx。

URL 抄自 .dev/hand_detector_report.md 第 20 行（原文命中行），不猜；
校验 zip 字节数 = 3,840,129、内含 end2end.onnx = 4,010,667；把 zip 内 deploy.json /
pipeline.json / detail.json 原文落 .dev/hand_det_zip_meta.json，末行打印一行 JSON（probe 读末行）。
不动 py/models/end2end.onnx（关键点模型）。
"""
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "py", "models")
DEV_DIR = os.path.join(ROOT, ".dev")
TARGET = os.path.join(MODELS_DIR, "rtmdet_hand.onnx")
META_OUT = os.path.join(DEV_DIR, "hand_det_zip_meta.json")
URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
       "rtmdet_nano_8xb32-300e_hand-267f9c8f.zip")
EXPECT_ZIP_BYTES = 3840129
EXPECT_ONNX_BYTES = 4010667
UA = {"User-Agent": "gesture-hand-probe/1"}


def fetch(url, timeout=180):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def onnx_io(path):
    """用 onnx 真实解析：输入/输出名与 shape、dtype、metadata、图内是否已含 NMS。"""
    import onnx

    model = onnx.load(path)
    g = model.graph
    def tinfo(t):
        dims = []
        for d in t.type.tensor_type.shape.dim:
            dims.append(int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or "?"))
        return {"name": t.name, "shape": dims,
                "dtype": onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)}
    ops = [n.op_type for n in g.node]
    nms_ops = sorted({o for o in ops if "NMS" in o.upper() or "SUPPRESS" in o.upper()})
    meta = {p.key: p.value for p in model.metadata_props}
    return {"path": os.path.relpath(path, ROOT).replace("\\", "/"),
            "bytes": os.path.getsize(path),
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "irVersion": int(model.ir_version), "opset": [(o.domain or "ai.onnx", int(o.version))
                                                         for o in model.opset_import],
            "inputs": [tinfo(t) for t in g.input], "outputs": [tinfo(t) for t in g.output],
            "metadata": meta, "nodeCount": len(ops), "nmsOps": nms_ops,
            "dynamicInput": any(not d.HasField("dim_value")
                                for t in g.input for d in t.type.tensor_type.shape.dim)}


GRAPH_PROBE_CONSTS = (103.53, 116.28, 123.675, 57.375, 57.12, 58.395, 114.0, 255.0)


def graph_probe(path, head=10):
    """图内是否自带归一化：打印前 head 个节点，并找与预处理常量接近的 initializer。"""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    g = model.graph
    head_nodes = [{"op": n.op_type, "in": list(n.input)[:3], "out": list(n.output)[:2]}
                  for n in list(g.node)[:head]]
    hits = []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.size > 64:
            continue
        vals = [float(v) for v in arr.reshape(-1)]
        near = [c for c in GRAPH_PROBE_CONSTS if any(abs(v - c) < 0.01 for v in vals[:8])]
        if near:
            hits.append({"name": init.name, "vals": [round(v, 3) for v in vals[:8]], "near": near})
    return {"headNodes": head_nodes, "prepConstInitializers": hits,
            "initializerCount": len(g.initializer)}


def main():
    res = {"ok": False, "url": URL, "http": None, "zipBytes": 0, "zipBytesExpected": EXPECT_ZIP_BYTES,
           "onnxOut": os.path.relpath(TARGET, ROOT).replace("\\", "/"), "onnxBytes": 0,
           "onnxBytesExpected": EXPECT_ONNX_BYTES, "zipEntries": [], "preproc": {},
           "onnx_io": None, "errors": []}
    try:
        cached = (os.path.isfile(TARGET) and os.path.getsize(TARGET) == EXPECT_ONNX_BYTES
                  and os.path.isfile(META_OUT))
        res["cached"] = cached
        if cached:                                     # 已下载过：不再重复拉网络
            with open(META_OUT, "r", encoding="utf-8") as fh:
                meta_raw = json.load(fh)
            res["zipBytes"] = EXPECT_ZIP_BYTES
            res["onnxBytes"] = os.path.getsize(TARGET)
        else:
            status, blob = fetch(URL)
            res["http"] = status
            res["zipBytes"] = len(blob)
            res["zipSha256"] = hashlib.sha256(blob).hexdigest()
            if len(blob) != EXPECT_ZIP_BYTES:
                res["errors"].append("zip 字节数 %d != 期望 %d" % (len(blob), EXPECT_ZIP_BYTES))

            meta_raw = {}
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                res["zipEntries"] = [(i.filename, i.file_size) for i in zf.infolist()]
                for name in zf.namelist():
                    base = os.path.basename(name)
                    if base.endswith(".onnx"):
                        data = zf.read(name)
                        res["onnxBytes"] = len(data)
                        if len(data) != EXPECT_ONNX_BYTES:
                            res["errors"].append("onnx 字节数 %d != 期望 %d"
                                                 % (len(data), EXPECT_ONNX_BYTES))
                        os.makedirs(MODELS_DIR, exist_ok=True)
                        with open(TARGET, "wb") as fh:
                            fh.write(data)
                        res["onnxSrcEntry"] = name
                    elif base in ("deploy.json", "pipeline.json", "detail.json"):
                        meta_raw[base] = zf.read(name).decode("utf-8", "replace")

            os.makedirs(DEV_DIR, exist_ok=True)
            with open(META_OUT, "w", encoding="utf-8") as fh:
                json.dump(meta_raw, fh, ensure_ascii=False, indent=1)

        pipe = json.loads(meta_raw.get("pipeline.json") or "{}")
        deploy = json.loads(meta_raw.get("deploy.json") or "{}")
        detail = json.loads(meta_raw.get("detail.json") or "{}")
        res["preproc"] = {"pipeline": pipe, "deployBackend": deploy.get("backend"),
                          "deployDynamic": deploy.get("dynamic_shape"),
                          "detailTask": (detail.get("task") or detail.get("Task")),
                          "codebase": detail.get("codebase_version"), "metaFile": os.path.relpath(
                              META_OUT, ROOT).replace("\\", "/")}
        res["onnx_io"] = onnx_io(TARGET)
        res["graph"] = graph_probe(TARGET)
        res["ok"] = (res["onnxBytes"] == EXPECT_ONNX_BYTES
                     and res["zipBytes"] == EXPECT_ZIP_BYTES and not res["errors"])
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1200:]

    print(json.dumps(res, ensure_ascii=True)[:9500])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
