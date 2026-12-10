"""S1/S2/S3 精确场景回归判定：单次手势是否只命中 1 次（d601bfb 的截断+逐模板不应期是否被 c932e90 破坏）。

只 import py/match.py 与 py/app.py，不改任何产品文件、不写 py/templates.json、不碰摄像头、不开窗口。
两路取证：
  A) matcher 层（每帧都真算 DTW，等价 APP_MATCH_EVERY_N=1）→ 验证 match.py 自身逻辑；
  B) app 层（真 DemoApp.step + 真 frame_feature + APP_MATCH_EVERY_N=2，tracker.detect 用合成手替身）
      → 验证 c932e90 引入的降频是否改变命中次数。
证据落 .dev/s1s2s3.json；末行打印单行 JSON 供 py_run probe。
"""
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import app as appmod  # noqa: E402
import match as mt  # noqa: E402
from handedness import hn_compute_handedness  # noqa: E402

OUT = {}
STEP_MS = 33.4          # 略大于 1000/30，保证每个 app 帧都进 matcher.push
HIGH = [1.0] * 21

BASE = [(0.0, 0.0, 0.0),
        (-0.30, -0.18, 0.0), (-0.48, -0.44, 0.0), (-0.58, -0.66, 0.0), (-0.66, -0.84, 0.0),
        (-0.34, -0.95, 0.0), (-0.38, -1.28, 0.0), (-0.40, -1.48, 0.0), (-0.41, -1.64, 0.0),
        (0.00, -1.05, 0.0), (0.00, -1.42, 0.0), (0.00, -1.62, 0.0), (0.00, -1.80, 0.0),
        (0.31, -0.98, 0.0), (0.36, -1.30, 0.0), (0.38, -1.48, 0.0), (0.39, -1.63, 0.0),
        (0.58, -0.86, 0.0), (0.66, -1.12, 0.0), (0.70, -1.28, 0.0), (0.72, -1.41, 0.0)]
CURL_A = (6, 7, 8, 10, 11, 12)          # 只弯 PIP/DIP/TIP，不动 MCP，手性叉积稳定


def pose(curl_idx=CURL_A, amount=0.0):
    out = []
    for i, (x, y, z) in enumerate(BASE):
        if i in curl_idx and amount:
            x += (0.0 - x) * amount
            y += (-0.45 - y) * amount
        out.append((x, y, z))
    return np.array(out, dtype=np.float32)


def gesture(curl_idx=CURL_A, n=30, peak=0.55):
    """30 帧单峰：正弦包络到峰值再回落，等价「一次完整手势」。"""
    return [pose(curl_idx, peak * float(np.sin(np.pi * (i / (n - 1.0))))) for i in range(n)]


STILL = pose((), 0.0)


def feat(kps):
    return mt.frame_feature(kps)


def make_tpl(name, seq_poses, label, dur=None):
    return mt.template_from(name, label, [feat(p) for p in seq_poses], duration_ms=dur)


def still_label():
    """合成静止手在真 handness 判据下的标签（app.step 用的就是这个）。"""
    return hn_compute_handedness(STILL)["label"]


def raw_scores(rm, templates):
    out = {}
    for tpl in templates:
        q = mt.match_resample(tpl["sequence"], mt.match_query_len(tpl))
        out[tpl["name"]] = round(mt.match_dtw_subsequence(q, rm.frames, rm.band)["score"], 4)
    return out


# ---------------- A) matcher 层 ----------------
def matcher_stream(stream, templates, tag, label):
    rm = mt.RollingMatcher(window_ms=appmod.WINDOW_MS, min_score=0.72)
    hits, trace, aggr = [], [], {}
    for i, kps in enumerate(stream):
        t = i * STEP_MS
        rm.push(feat(kps), t)
        before = len(rm.frames)
        raw = raw_scores(rm, templates)          # 命中前：窗口未被截断时的原始分
        hit = rm.match(templates, label, t)
        if hit:
            hits.append({"t": round(t, 1), "name": hit["template"]["name"],
                         "score": round(hit["score"], 4), "start": hit["start_index"],
                         "end": hit["end_index"], "winBefore": before,
                         "winAfter": len(rm.frames), "rawBeforeHit": raw,
                         "refractoryBefore": {k: round(v, 1) for k, v in rm.last_at.items()
                                              if k != mt.match_template_key(hit["template"], 0)}})
        trace.append({"t": round(t, 1), "raw": raw, "hit": hit["template"]["name"] if hit else None})
    if not hits:
        return {"tag": tag, "hits": [], "hitTimes": [], "gaps": []}
    gaps = [round(hits[j + 1]["t"] - hits[j]["t"], 1) for j in range(len(hits) - 1)]
    first = hits[0]["t"]
    return {"tag": tag, "hits": len(hits),
            "hitTimes": [h["t"] for h in hits], "gaps": gaps,
            "minGap": min(gaps) if gaps else None,
            "detail": hits,
            "maxRawAfterFirstHit": max((max(r["raw"].values()) for r in trace
                                        if r["t"] > first and r["raw"]), default=None),
            "framesAboveThresholdAfterFirstHit": sum(
                1 for r in trace if r["t"] > first and r["raw"]
                and max(r["raw"].values()) >= 0.72),
            "aggr": aggr}


def s1_matcher(tpl, label):
    stream = [STILL] * 10 + gesture() + [STILL] * 90      # 10 帧静止 + 30 帧手势 + 3.0s 静止
    return matcher_stream(stream, [tpl], "S1-matcher-every1", label)


def s2_matcher(tpl, label):
    stream = [STILL] * 5
    for _ in range(5):                                     # 5 次手势，起点间隔 1.5s
        stream += gesture() + [STILL] * 15                  # 45 帧 × 33.4ms ≈ 1503ms
    stream += [STILL] * 15
    return matcher_stream(stream, [tpl], "S2-matcher-every1", label)


def s3_matcher(tplA, tplB, label):
    """A 命中后 500ms 不应期内第二次手势：A 已进不应期，B 同帧也超阈 → B 必须独立命中。"""
    short = gesture(n=10)                                  # 334ms：两次紧邻，第二击落在 A 的不应期内
    stream = [STILL] * 5 + short + short + [STILL] * 10
    return matcher_stream(stream, [tplA, tplB], "S3-matcher-every1", label)


# ---------------- B) app 层 ----------------
def app_stream(app, stream, templates):
    app.templates[:] = list(templates)
    app.matcher.reset()
    app.last_match = None
    app.frame_i = 0
    app.last_push_ms = -1e9
    hits, prev = [], None
    real_match = app.matcher.match
    box = {"calls": 0}

    def wrapped(*a, **k):
        box["calls"] += 1
        return real_match(*a, **k)

    app.matcher.match = wrapped
    events = []
    try:
        for i, kps in enumerate(stream):
            app.tracker.detect = (lambda p: (lambda frame: [{"kps": p, "kpsScore": HIGH,
                                                             "weak": False}]))(kps)
            t = i * STEP_MS
            res = app.step(None, t, t)
            cur = res["match"]
            if cur is not None and cur != prev:
                events.append({"t": round(t, 1), "name": cur["name"], "score": cur["score"]})
            prev = cur
            if cur is not None:
                hits.append({"t": round(t, 1), "name": cur["name"], "score": cur["score"]})
    finally:
        app.matcher.match = real_match
    gaps = [round(events[j + 1]["t"] - events[j]["t"], 1) for j in range(len(events) - 1)]
    return {"matchCalls": box["calls"], "frames": len(stream),
            "stickyFrames": len(hits), "events": len(events),
            "eventTimes": [e["t"] for e in events], "gaps": gaps,
            "minGap": min(gaps) if gaps else None, "detail": events,
            "matchEveryN": appmod.APP_MATCH_EVERY_N}


def main():
    cfg = appmod.app_load_config()
    cfg.update({"mode": "offline_image", "show_window": False, "backend": "cpu",
                "calibrate_on_start": False})
    label = still_label()
    gA = gesture()
    tplA = make_tpl("A", gA, label)
    tplB = make_tpl("B", gesture(peak=0.52), label)
    tplA10 = make_tpl("A10", gesture(n=10), label)
    tplB10 = make_tpl("B10", gesture(n=10, peak=0.53), label)
    OUT["setup"] = {"stepMs": STEP_MS, "minScore": 0.72, "windowMs": appmod.WINDOW_MS,
                    "refractoryMs": mt.DEFAULT_REFRACTORY_MS,
                    "matchEveryN": appmod.APP_MATCH_EVERY_N,
                    "synthLabel": label, "tplDurationMs": tplA["duration_ms"],
                    "queryLen": mt.match_query_len(tplA), "gestureFrames": len(gA),
                    "shortTplDurationMs": tplA10["duration_ms"]}

    OUT["s1_matcher"] = s1_matcher(tplA, label)
    OUT["s2_matcher"] = s2_matcher(tplA, label)
    OUT["s3_matcher"] = s3_matcher(tplA10, tplB10, label)

    app = appmod.DemoApp(cfg)
    s1_stream = [STILL] * 10 + gA + [STILL] * 90
    OUT["s1_app"] = app_stream(app, s1_stream, [tplA])
    s2_stream = [STILL] * 5
    for _ in range(5):
        s2_stream += gA + [STILL] * 15
    s2_stream += [STILL] * 15
    OUT["s2_app"] = app_stream(app, s2_stream, [tplA])
    short = gesture(n=10)
    s3_stream = [STILL] * 5 + short + short + [STILL] * 10
    OUT["s3_app"] = app_stream(app, s3_stream, [tplA10, tplB10])

    # 降频等价性：同一批流在 APP_MATCH_EVERY_N=1 / 2 下命中次数是否一致
    real_n = appmod.APP_MATCH_EVERY_N
    try:
        appmod.APP_MATCH_EVERY_N = 1
        OUT["everyN1"] = {"s1": app_stream(app, s1_stream, [tplA])["events"],
                          "s2": app_stream(app, s2_stream, [tplA])["events"],
                          "s3": app_stream(app, s3_stream, [tplA10, tplB10])["events"]}
    finally:
        appmod.APP_MATCH_EVERY_N = real_n
    OUT["everyN2"] = {"s1": OUT["s1_app"]["events"], "s2": OUT["s2_app"]["events"],
                      "s3": OUT["s3_app"]["events"]}

    OUT["s1_hits"] = OUT["s1_matcher"]["hits"]
    OUT["s1_app_hits"] = OUT["s1_app"]["events"]
    OUT["pass_s1"] = bool(OUT["s1_matcher"]["hits"] == 1 and OUT["s1_app"]["events"] == 1)


def emit():
    with open(os.path.join(ROOT, ".dev", "s1s2s3.json"), "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, ensure_ascii=False, indent=1)
    print(json.dumps({
        "setup": OUT.get("setup"),
        "s1_matcher": {k: OUT["s1_matcher"][k] for k in
                       ("hits", "hitTimes", "detail", "maxRawAfterFirstHit",
                        "framesAboveThresholdAfterFirstHit")} if "s1_matcher" in OUT else None,
        "s1_app": {k: OUT["s1_app"][k] for k in
                   ("events", "eventTimes", "matchCalls", "matchEveryN", "detail")} if "s1_app" in OUT else None,
        "s2_matcher": {k: OUT["s2_matcher"][k] for k in ("hits", "hitTimes", "gaps")} if "s2_matcher" in OUT else None,
        "s2_app": {k: OUT["s2_app"][k] for k in ("events", "eventTimes", "gaps")} if "s2_app" in OUT else None,
        "s3_matcher": {k: OUT["s3_matcher"][k] for k in ("hits", "hitTimes", "detail")} if "s3_matcher" in OUT else None,
        "s3_app": {k: OUT["s3_app"][k] for k in ("events", "eventTimes", "detail")} if "s3_app" in OUT else None,
        "pass_s1": OUT.get("pass_s1"),
        "everyN1": OUT.get("everyN1"), "everyN2": OUT.get("everyN2"),
        "errors": OUT.get("errors", []),
        "evidence": ".dev/s1s2s3.json",
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:  # noqa: BLE001
        OUT["errors"] = [type(exc).__name__ + ": " + str(exc)[:400]]
        OUT["traceback"] = traceback.format_exc()[-1600:]
    emit()
