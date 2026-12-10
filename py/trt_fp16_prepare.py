"""生成 py/engines/end2end_fp16.onnx（不改 py/models/end2end.onnx）并回传转换报告。

独立成脚本是为了先快速确认转换/校验/算子直方图，再进 40 秒级的 engine 构建；
trt_build.py 里走同一条 trt_fp16_onnx.convert。
末行输出一行 JSON（probe 读末行）。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import trt_fp16_onnx  # noqa: E402

ONNX = os.path.join(ROOT, "py", "models", "end2end.onnx")
OUT = os.path.join(ROOT, "py", "engines", "end2end_fp16.onnx")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rep = trt_fp16_onnx.convert(ONNX, OUT)
    rep["srcBytes"] = os.path.getsize(ONNX) if os.path.isfile(ONNX) else None
    print(json.dumps(rep, ensure_ascii=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
