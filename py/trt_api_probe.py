"""TRT 11.5 python 绑定的精度相关 API 侦察：只枚举真实成员，不猜。

输出 trt.BuilderFlag 全成员（名+整数值）、NetworkDefinitionCreationFlag 全成员、
IBuilder / IBuilderConfig 实例上所有 precision / strongly-typed / flag / dtype / half 相关属性名，
以及对候选入口逐个 invoke 的原始结果（TypeError 原文照抄）。
末行输出一行 JSON（probe 读末行）。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import trt_build as tb  # noqa: E402 - 复用 DLL 目录解析

KEYS = ("precis", "strong", "typed", "flag", "dtype", "half", "fp16", "fp32", "calib", "type")


def _enum_members(enum_cls):
    """枚举类真实成员：优先 __members__，否则扫 dir 里非下划线且非 callable 的值。"""
    out = {}
    members = getattr(enum_cls, "__members__", None)
    if isinstance(members, dict):
        for name, val in members.items():
            try:
                out[name] = int(val)
            except Exception:                             # noqa: BLE001
                out[name] = str(val)
        return out
    for name in dir(enum_cls):
        if name.startswith("_"):
            continue
        try:
            val = getattr(enum_cls, name)
        except Exception:                                 # noqa: BLE001
            continue
        if callable(val):
            continue
        try:
            out[name] = int(val)
        except Exception:                                 # noqa: BLE001
            out[name] = str(val)
    return out


def _names(obj):
    try:
        return sorted(n for n in dir(obj) if not n.startswith("_"))
    except Exception:                                     # noqa: BLE001
        return []


def _pick(obj, extra=()):
    return sorted(n for n in _names(obj)
                  if any(k in n.lower() for k in KEYS) or n in extra)


def _try(label, fn):
    try:
        return {"call": label, "ok": True, "ret": _short(fn())}
    except BaseException as exc:                          # noqa: BLE001 - 原文照抄
        return {"call": label, "ok": False, "type": type(exc).__name__, "text": str(exc)[:400]}


def _short(v):
    try:
        return int(v)
    except Exception:                                     # noqa: BLE001
        return str(v)[:120]


def _engine_api_probe(trt):
    """反序列化已建成的 engine，列出能查出「层/张量精度」的真实 API，并逐个试调用。"""
    out = {"engines": {}}
    for fname in ("end2end_fp32.engine", "end2end_fp16.engine"):
        path = os.path.join(ROOT, "py", "engines", fname)
        rec = {"path": "py/engines/" + fname, "exists": os.path.isfile(path),
               "names": [], "probes": []}
        out["engines"][fname] = rec
        if not rec["exists"]:
            continue
        rec["bytes"] = os.path.getsize(path)
        try:
            logger = trt.Logger(trt.Logger.ERROR)
            with open(path, "rb") as fh:
                eng = trt.Runtime(logger).deserialize_cuda_engine(fh.read())
        except BaseException as exc:                      # noqa: BLE001
            rec["loadError"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
            continue
        rec["names"] = _names(eng)
        rec["numLayers"] = int(getattr(eng, "num_layers", 0) or 0)
        rec["ioTensors"] = {}
        if hasattr(eng, "num_io_tensors"):
            for i in range(int(eng.num_io_tensors)):
                nm = eng.get_tensor_name(i)
                rec["ioTensors"][nm] = str(eng.get_tensor_dtype(nm))
        for label, fn in (
                ("engine.get_layer(0).precision", lambda: str(eng.get_layer(0).precision)),
                ("engine.get_tensor_dtype(input)",
                 lambda: str(eng.get_tensor_dtype(eng.get_tensor_name(0)))),
                ("engine.num_layers", lambda: int(eng.num_layers)),
        ):
            rec["probes"].append(_try(label, fn))
        rec["layers"] = _layer_dtypes(eng, trt)
        rec["inspector"] = _inspector_info(eng, trt)
    return out


def _inspector_info(eng, trt):
    """IEngineInspector（create_engine_inspector）逐层文本：没有 get_layer 时的唯一逐层证据源。"""
    out = {"available": hasattr(eng, "create_engine_inspector"), "formats": {}}
    if not out["available"]:
        return out
    try:
        insp = eng.create_engine_inspector()
    except BaseException as exc:                          # noqa: BLE001
        out["createError"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
        return out
    out["inspectorNames"] = _names(insp)
    for fmt_name in ("ONELINE", "JSON"):
        fmt = getattr(getattr(trt, "LayerInformationFormat", None), fmt_name, None)
        if fmt is None:
            out["formats"][fmt_name] = {"missing": True}
            continue
        try:
            txt = insp.get_engine_information(fmt)
        except BaseException as exc:                      # noqa: BLE001
            out["formats"][fmt_name] = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
            continue
        out["formats"][fmt_name] = {"chars": len(txt), "HALF": txt.count("HALF"),
                                    "FLOAT": txt.count("FLOAT"), "head": txt[:700]}
    return out


def _layer_dtypes(eng, trt):
    """能拿到的逐层精度/张量类型：先试 engine.get_layer，再试 context 上的张量 API。"""
    try:
        n = int(eng.num_layers)
    except BaseException:                                 # noqa: BLE001
        return None
    got, err = [], None
    try:
        for i in range(n):
            got.append(str(eng.get_layer(i).precision))
    except BaseException as exc:                          # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:200])
        got = []
    return {"count": len(got), "HALF": sum(1 for g in got if "HALF" in g),
            "FLOAT": sum(1 for g in got if g.endswith("FLOAT")), "error": err}


def main():
    res = {"ok": False, "python": sys.version.split()[0], "dllDir": tb._DLL["dir"],
           "errors": [], "notes": []}
    try:
        import tensorrt as trt
    except BaseException as exc:                          # noqa: BLE001
        res["errors"].append({"stage": "import tensorrt", "type": type(exc).__name__,
                              "text": str(exc)[:800]})
        print(json.dumps(res, ensure_ascii=True))
        return 1
    res["trtVersion"] = getattr(trt, "__version__", None)
    res["trtFile"] = getattr(trt, "__file__", None)

    res["BuilderFlag"] = _enum_members(getattr(trt, "BuilderFlag", None))
    res["NetworkDefinitionCreationFlag"] = _enum_members(
        getattr(trt, "NetworkDefinitionCreationFlag", None))
    res["DataType"] = _enum_members(getattr(trt, "DataType", None))
    res["trtTopLevelPrecisionNames"] = _pick(trt)
    res["hasStronglyTypedEnum"] = hasattr(trt, "StronglyTypedConstraint")
    if hasattr(trt, "StronglyTypedConstraint"):
        res["StronglyTypedConstraint"] = _enum_members(trt.StronglyTypedConstraint)

    logger = trt.Logger(trt.Logger.ERROR)
    builder = config = network = None
    try:
        builder = trt.Builder(logger)
        res["builderType"] = type(builder).__name__
        res["IBuilderPrecisionNames"] = _pick(builder)
        net_flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", 0)
        network = builder.create_network(1 << int(net_flag))
        res["networkType"] = type(network).__name__
        res["INetworkPrecisionNames"] = _pick(network)
        config = builder.create_builder_config()
        res["configType"] = type(config).__name__
        res["IBuilderConfigPrecisionNames"] = _pick(config)
        res["configAllNames"] = _names(config)
        res["builderAllNames"] = _names(builder)
        res["networkAllNames"] = _names(network)
    except BaseException as exc:                          # noqa: BLE001
        res["errors"].append({"stage": "create builder/config", "type": type(exc).__name__,
                              "text": str(exc)[:800]})

    probes = []
    if config is not None:
        for name, val in res["BuilderFlag"].items():
            if not isinstance(val, int):
                continue
            probes.append(_try("config.set_flag(BuilderFlag.%s=%d)" % (name, val),
                               lambda n=name: config.set_flag(getattr(trt.BuilderFlag, n))))
        probes.append(_try("config.set_flag(<raw int 2>)  # 历史 FP16 位",
                           lambda: config.set_flag(2)))
        probes.append(_try("config.set_flag(<raw int 1>)  # 历史 FP32 位",
                           lambda: config.set_flag(1)))
        for fn in ("get_flag", "set_flag"):
            if hasattr(config, fn):
                probes.append(_try("config.%s doc" % fn,
                                   lambda n=fn: getattr(config, n).__doc__))
        for fn in ("set_precision", "set_compute_precision", "set_builder_precision",
                   "precision", "set_quantization_flag", "set_tactic_sources"):
            if hasattr(config, fn):
                probes.append(_try("hasattr config.%s → True" % fn, lambda n=fn: n))
        for fn in ("set_precision", "set_compute_precision", "precision",
                   "platform_has_fp16", "set_flag", "get_flag"):
            if hasattr(builder, fn):
                probes.append(_try("hasattr builder.%s → True" % fn, lambda n=fn: n))
        if hasattr(config, "get_flag"):
            for name in res["BuilderFlag"]:
                probes.append(_try("config.get_flag(BuilderFlag.%s)" % name,
                                   lambda n=name: config.get_flag(getattr(trt.BuilderFlag, n))))
    if network is not None:
        for fn in ("get_flag", "set_flag"):
            if hasattr(network, fn):
                probes.append(_try("network.%s doc" % fn,
                                   lambda n=fn: getattr(network, n).__doc__))
        if hasattr(network, "get_flag"):
            for name, val in res["NetworkDefinitionCreationFlag"].items():
                if isinstance(val, int):
                    probes.append(_try("network.get_flag(NetworkDefinitionCreationFlag.%s)" % name,
                                       lambda v=val: network.get_flag(v)))
    res["probes"] = probes
    res["engineApi"] = _engine_api_probe(trt)
    res["ok"] = bool(res["BuilderFlag"]) or bool(res["configAllNames"])
    if res["ok"]:
        res["notes"].append("BuilderFlag 成员数=%d；config 公开名=%d"
                            % (len(res["BuilderFlag"]), len(res.get("configAllNames") or [])))
    print(json.dumps(res, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
