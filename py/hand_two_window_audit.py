"""审计真机双手报告（.dev/two_hand_camera_report.json）：窗口里到底有没有「真手」候选、排第几、
被哪条规则丢掉。只读 JSON，不开摄像头、不建推理会话。

输出：末行单行 JSON（聚合），逐帧明细写 .dev/hand_two_window_audit.json。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, ".dev", "two_hand_camera_report.json")
OUT = os.path.join(ROOT, ".dev", "hand_two_window_audit.json")
WIN_ORDER = ("left", "mid", "right", "full")


def io_min(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])   # noqa: E731
    return (iw * ih) / max(1e-9, min(ar(a), ar(b)))


def cands_by_window(fr):
    """报告里的 cand_reasons 只有 score/裁切/accepted/原因，缺 bbox —— 这里用窗口 rect + 分数序还原不了
    位置，所以只统计「哪个窗口跑了几个 pose / 丢了几条 / 丢的原因」。"""
    out = {}
    for name, rows in fr.get("cand_reasons") or []:
        out[name] = rows
    return out


def main():
    with open(REPORT, encoding="utf-8") as fh:
        rep = json.load(fh)
    frames = rep["frames"]
    poses_by_win, dropped_by_win, accepted_by_win = {}, {}, {}
    per_frame = []
    zero_frames = 0
    for fr in frames:
        cw = cands_by_window(fr)
        row = {"i": fr["i"], "hands": [[h["bbox"], h["window"], h["det_score"], h["kps_strong"]]
                                      for h in fr["hands"]],
               "windows_run": fr["windows_run"], "windows_used": fr["windows_used"],
               "stop": fr["stop_reason"], "det_ms": fr["det_ms"], "pose_ms": fr["pose_ms"],
               "wins": {}}
        if not fr["hands"]:
            zero_frames += 1
        for name, rows in cw.items():
            acc = sum(1 for r in rows if r[2] is True)
            ver = sum(1 for r in rows if r[2] is not None)          # 过了 pose（accepted 真假都算）
            cap = sum(1 for r in rows if (r[3] or "").startswith(("windowPoseCap",
                                                                  "本窗口 pose 用尽")))
            bud = sum(1 for r in rows if (r[3] or "").startswith(("poseBudget", "已凑满")))
            rnk = sum(1 for r in rows if (r[3] or "").startswith("rank "))
            alr = sum(1 for r in rows if (r[3] or "").startswith("alreadyAccepted"))
            degen = sum(1 for r in rows if (r[3] or "").startswith("degenerate"))
            low = sum(1 for r in rows if (r[3] or "").startswith("score "))
            n = len(rows)
            row["wins"][name] = {"n": n, "verified": ver, "accepted": acc, "capHit": cap,
                                 "budgetHit": bud, "rankHit": rnk, "already": alr,
                                 "degenerate": degen, "lowScore": low,
                                 "topScores": [r[0] for r in rows[:5]]}
            poses_by_win[name] = poses_by_win.get(name, 0) + ver
            dropped_by_win[name] = (dropped_by_win.get(name, 0) + cap + bud + rnk + alr
                                    + degen + low)
            accepted_by_win[name] = accepted_by_win.get(name, 0) + acc
        per_frame.append(row)

    # 关键问题：窗口里「真手」在被截断前根本轮不到 pose —— 用 accepted=False 但 verified 的行反证
    # （过了 pose 仍被闸门拒的候选里，最高分是多少），以及每个窗口 top1/2/3 的分数
    agg = {"frames": len(frames), "framesWithZeroHands": zero_frames,
           "posesByWindow": poses_by_win, "acceptedByWindow": accepted_by_win,
           "droppedByWindow": dropped_by_win,
           "framesAnyWindowAccepted": sum(1 for f in per_frame
                                          if any(v["accepted"] for v in f["wins"].values())),
           "framesFullWindowAccepted": sum(1 for f in per_frame
                                           if (f["wins"].get("full") or {}).get("accepted")),
           "verifiedPerFrameMean": round(
               sum(sum(v["verified"] for v in f["wins"].values()) for f in per_frame)
               / max(1, len(frames)), 3)}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"agg": agg, "frames": per_frame}, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"agg": agg, "out": os.path.relpath(OUT, ROOT).replace("\\", "/"),
                      "sampleFrames": [{"i": r["i"], "hands": r["hands"],
                                        "wins": {k: {kk: vv for kk, vv in v.items()
                                                     if kk != "topScores"}
                                                 for k, v in r["wins"].items()}}
                                       for r in per_frame[:3]]},
                     ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
