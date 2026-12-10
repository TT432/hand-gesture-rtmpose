"""把 .dev/hand_det_raw_report.json 里的 raw dets 全量行整理成可读表格（score>=0.1 的行，>=0.2 打标记）。

只读报告 + 写一张文本表，便于人工核对「哪张图有几个框、坐标多少」。末行打印计数汇总。
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, ".dev", "hand_det_raw_report.json")
DST = os.path.join(ROOT, ".dev", "hand_det_rows_table.txt")


def main():
    with open(SRC, "r", encoding="utf-8") as fh:
        rep = json.load(fh)
    lines = ["# raw dets 全量行（坐标=原图像素；* 表示 score>=0.2）",
             "# 模型: py/models/rtmdet_hand.onnx；图内 NMS: iou=0.6 score=0.05 max=200 + keep_top_k=100",
             "# 真值框（RTMPose 21 点外接框，用于判 IoU）:"]
    for tag, rec in rep["cases"].items():
        lines.append("\n## %s  size=%s  detsRows=%d  rows>0=%d  >=0.2:%d  >=0.1:%d  max=%.4f"
                     % (tag, rec["size"], rec["detsShapeRows"], rec["nRowsScoreGt0"],
                        rec["n_ge_0_20"], rec["n_ge_0_10"], rec["scoreMax"]))
        for t in rec["perTruth"]:
            lines.append("   真值 [%s] %s → 最佳 IoU %.3f @ score %.4f"
                         % (", ".join("%.1f" % v for v in t["truth"]), t.get("name", ""),
                            t["bestIou"], t["score"]))
        shown = [b for b in rec.get("allRows", []) if b["score"] >= 0.10]
        lines.append("   %d 个框 score>=0.10（全部列出）:" % len(shown))
        for b in shown:
            bb = b["bbox"]
            lines.append("     %s x1=%7.1f y1=%7.1f x2=%7.1f y2=%7.1f  score=%.4f"
                         % ("*" if b["score"] >= 0.20 else " ", bb[0], bb[1], bb[2], bb[3], b["score"]))
    with open(DST, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    summary = {tag: {"n_ge_0_20": rec["n_ge_0_20"], "n_ge_0_10": rec["n_ge_0_10"],
                     "rows": rec["detsShapeRows"], "rowsGt0": rec["nRowsScoreGt0"],
                     "max": rec["scoreMax"]} for tag, rec in rep["cases"].items()}
    print(json.dumps({"out": os.path.relpath(DST, ROOT).replace("\\", "/"),
                      "lines": len(lines), "cases": summary}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
