"""c5/c6/c9 修复验收（可执行版）：真跑 py/app.py 主链路 + 合成场景，逐条断言并落证据。

运行：py_run target=.venv path=py/diag_c5c6c9.py
覆盖：a 离线主链路 30 帧（tDetect 单段计时、21 点齐、DTW 每 2 帧一次）、
b 待命名分支（队列投名字 → add_template 恰好 1 次；空串 → 取消且 matcher 复位）、
c 标定（weak / 低置信 / 拇指内收帧不进样本；K 复位后 calib_done False）、
d DTW 降频（3 模板合成场景，降频前后每帧耗时 + 同一手势只命中 1 次不回归）。
证据写 .dev/diag_c5c6c9.json；末行打印单行 JSON 供 py_run probe 解析。
templates.save 临时打桩，不写 py/templates.json；不打开摄像头、不建窗口、不改 config.json。
"""
import json
import os
import queue
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import app as appmod  # noqa: E402
import templates as tpl_store  # noqa: E402
from match import frame_feature, template_from  # noqa: E402

OUT = {"checks": []}
EVID = os.path.join(ROOT, ".dev", "diag_c5c6c9.json")

# ---------- 合成 21 点（腕在原点、掌长 1.05；四指伸直、拇指自然外张）----------
BASE = [(0.0, 0.0, 0.0),
        (-0.30, -0.18, 0.0), (-0.48, -0.44, 0.0), (-0.58, -0.66, 0.0), (-0.66, -0.84, 0.0),
        (-0.34, -0.95, 0.0), (-0.38, -1.28, 0.0), (-0.40, -1.48, 0.0), (-0.41, -1.64, 0.0),
        (0.00, -1.05, 0.0), (0.00, -1.42, 0.0), (0.00, -1.62, 0.0), (0.00, -1.80, 0.0),
        (0.31, -0.98, 0.0), (0.36, -1.30, 0.0), (0.38, -1.48, 0.0), (0.39, -1.63, 0.0),
        (0.58, -0.86, 0.0), (0.66, -1.12, 0.0), (0.70, -1.28, 0.0), (0.72, -1.41, 0.0)]
# 只弯 PIP/DIP/TIP，不动 MCP（5/9/13/17）——否则手性叉积会跟着漂
CURL_A = (6, 7, 8, 10, 11, 12)
CURL_B = (14, 15, 16, 18, 19, 20)


def dg_pose(curl_idx, amount):
    """把指定手指的关节朝掌心收 amount（0..1），MCP 不动。"""
    out = []
    for i, (x, y, z) in enumerate(BASE):
        if i in curl_idx and amount:
            x += (0.0 - x) * amount
            y += (-0.45 - y) * amount
        out.append((x, y, z))
    return np.array(out, dtype=np.float32)


OPEN = dg_pose((), 0.0)
THUMB_IN = OPEN.copy()          # 拇指内收：拇指尖收进掌心侧，其余不动
THUMB_IN[4] = (-0.34, -0.80, 0.0)
HIGH = [1.0] * 21
LOW = [0.10] * 21


def dg_check(cid, ok, detail):
    """记一条断言：id 稳定、detail 带真实数值，失败也继续跑后续检查。"""
    OUT["checks"].append({"id": cid, "ok": bool(ok), "detail": detail})
    return bool(ok)


def dg_hands(kps, score=HIGH, weak=False):
    return [{"kps": kps, "kpsScore": score, "weak": weak}]


def dg_count_match(m):
    """给 matcher.match 加调用计数与耗时统计（只统计真正进 DTW 的次数）。"""
    box = {"ms": 0.0, "calls": 0}
    orig = getattr(m, "dg_unwrap", m.match)   # 重复包装时先还原，避免耗时/计数层层叠加

    def wrapped(*a, **k):
        t0 = time.perf_counter()
        r = orig(*a, **k)
        box["ms"] += (time.perf_counter() - t0) * 1000.0
        box["calls"] += 1
        return r

    m.match = wrapped
    m.dg_unwrap = orig
    return box


def dg_run_offline(cfg):
    """a：真跑离线主链路 30 帧，每帧只把 tDetect 收进 timing。"""
    app = appmod.DemoApp(cfg)
    img = appmod.app_load_image_bgr(cfg["offline_image"])
    box = dg_count_match(app.matcher)
    det, hands_n, keys, kps21, first_line, label = [], 0, set(), True, "", None
    for i in range(appmod.OFFLINE_FRAMES):
        t_ms = float(i * appmod.OFFLINE_STEP_MS)
        seg = {}
        res = app.step(img, t_ms, t_ms, timing=seg)
        keys |= set(seg.keys())
        det.append(round(float(seg.get("tDetect", -1.0)), 2))
        hands_n += 1 if res["hands"] else 0
        if res["kps"] is None or int(res["kps"].shape[0]) != 21:
            kps21 = False
        else:
            label = res["handedness"]
        if i == 0:
            first_line = appmod.app_record_line(0, res)
    expect_calls = sum(1 for i in range(appmod.OFFLINE_FRAMES)
                       if i % max(1, int(appmod.APP_MATCH_EVERY_N)) == 0)
    OUT["run_a"] = {"frames": len(det), "handsFrames": hands_n, "kps21": bool(kps21),
                    "timingKeys": sorted(keys), "tDetectFirst5": det[:5],
                    "matchCalls": box["calls"], "matchCallsExpected": expect_calls,
                    "matchMsPerCall": round(box["ms"] / max(1, box["calls"]), 3),
                    "calib": app.calib_state, "handedness": label,
                    "firstLine": first_line[:220]}
    dg_check("a.frames30", len(det) == appmod.OFFLINE_FRAMES and hands_n == 30,
             {"frames": len(det), "handsFrames": hands_n})
    dg_check("a.kps21", kps21, {"kps21": bool(kps21), "handedness": label})
    dg_check("a.stepsOnlyTDetect", sorted(keys) == ["tDetect"], {"timingKeys": sorted(keys)})
    dg_check("a.dtwEvery2", box["calls"] == expect_calls and box["calls"] == 15,
             {"calls": box["calls"], "expected": expect_calls})
    return app, label


def dg_check_c5(app, label):
    """b：等待态不阻塞 → 投名字 add_template 一次 → 投空串走取消并复位匹配器。"""
    feat = frame_feature(OPEN)
    saved = []
    real_save = tpl_store.save
    tpl_store.save = lambda tpls, path=None: (saved.append(len(tpls)) or "<stub>")
    calls = {"n": 0}
    real_add = app.add_template

    def counting_add(name, hand, frames, duration_ms):
        calls["n"] += 1
        return real_add(name, hand, frames, duration_ms)

    app.add_template = counting_add
    before = len(app.templates)
    q = queue.Queue()
    out = {}
    try:
        for tag, payload in (("wait", None), ("save", "挥手"), ("cancel", "")):
            rec = {"active": True, "until": 0.0, "hand": label, "frames": [feat] * 6}
            req = appmod.app_record_finish(app, rec, app.cfg)
            pending = {"on": False, "until": 0.0, "frames": [], "hand": None, "duration": 0}
            pending.update(req or {})
            pending["until"] = 1e9            # 永不超时：只走「队列里有/没有」两条路
            if tag == "cancel":               # 垫上可观测匹配器状态，验证取消真的复位
                app.matcher.push(feat, 0.0)
                app.matcher.last_at["probe"] = 0.0
                app.last_match = {"name": "probe", "score": 0.9}
            if payload is not None:
                q.put(payload)
            t0 = time.perf_counter()
            state, reset = appmod.app_rec_name_poll(app, pending, 100.0, q)
            ms = (time.perf_counter() - t0) * 1000.0
            out[tag] = {"state": (state or "")[:40], "elapsedMs": round(ms, 3),
                        "pendingOn": bool(pending["on"]), "framesReset": bool(reset)}
            if tag == "wait":
                out[tag]["nonBlocking"] = bool(ms < 5.0 and pending["on"])
                out[tag]["matcherFrames"] = len(app.matcher.frames)
            elif tag == "save":
                out[tag]["addCalls"] = calls["n"]
                out[tag]["templatesDelta"] = len(app.templates) - before
                out[tag]["matcherAfterAdd"] = len(app.matcher.frames)
            else:
                out[tag]["matcherFrames"] = len(app.matcher.frames)
                out[tag]["matcherLastAt"] = dict(app.matcher.last_at)
                out[tag]["lastMatchCleared"] = app.last_match is None
        # py_run 无 stdin：直接 enumerate() 看不到线程（worker 立即 EOF 退出）。改成
        # 拦构造拿到实例 + 用 gate 卡住 worker，验证「真起来、真是 daemon、EOF 自己退出」。
        created = {}
        real_cls = threading.Thread

        def spy(*a, **k):
            created["t"] = real_cls(*a, **k)
            return created["t"]

        gate = threading.Event()

        def fake_input():
            gate.wait(10.0)
            raise EOFError

        appmod.threading.Thread = spy
        appmod.input = fake_input
        try:
            q2 = appmod.app_rec_name_start()
            t = created.get("t")
            during = {"isDaemon": bool(t and t.daemon), "name": getattr(t, "name", None),
                      "aliveWhileWaiting": bool(t and t.is_alive())}
        finally:
            appmod.threading.Thread = real_cls
            gate.set()
        t.join(5.0)
        del appmod.input
        out["daemonThread"] = {"queueType": type(q2).__name__, "during": during,
                               "aliveAfterEof": bool(t.is_alive())}
    finally:
        tpl_store.save = real_save
        app.add_template = real_add
    out["tplSaveStubCalls"] = len(saved)
    OUT["run_b"] = out
    dg_check("b.waitNonBlocking", out["wait"]["nonBlocking"] and out["wait"]["state"] == "等待模板名",
             out["wait"])
    dg_check("b.addTemplateOnce", out["save"]["addCalls"] == 1
             and out["save"]["templatesDelta"] == 1, out["save"])
    dg_check("b.cancelResetsMatcher",
             out["cancel"]["framesReset"] and out["cancel"]["matcherFrames"] == 0
             and out["cancel"]["matcherLastAt"] == {}
             and out["cancel"]["lastMatchCleared"] and "已取消" in out["cancel"]["state"],
             out["cancel"])
    dg_check("b.daemonThread", out["daemonThread"]["queueType"] == "Queue"
             and out["daemonThread"]["during"]["isDaemon"]
             and out["daemonThread"]["during"]["name"] == "app_rec_name"
             and out["daemonThread"]["during"]["aliveWhileWaiting"]
             and not out["daemonThread"]["aliveAfterEof"], out["daemonThread"])


def dg_check_c9(app):
    """c：weak / 低置信 / 拇指内收帧都不进标定样本；K 键复位回「重新标定」。"""
    def fresh():
        app.calib_done, app.calib_frames, app.calib_deadline = False, [], None
        app.calib_state = "标定中"
        app.clf.calibrated = False
        app.clf.open_ref = appmod.fold_default_open_ref()
        app.clf.calib_frames = 0

    out = {"thumbCurl": {}, "seq": []}
    fresh()
    st_open = app.clf.states(OPEN, kps_score=HIGH)
    st_in = app.clf.states(THUMB_IN, kps_score=HIGH)
    out["thumbCurl"] = {"open": round(st_open["thumb"]["curl"], 4),
                        "in": round(st_in["thumb"]["curl"], 4),
                        "openFolded": bool(st_open["thumb"]["folded"]),
                        "inFolded": bool(st_in["thumb"]["folded"])}
    for tag, kps, wall, weak, score in (
            ("good", OPEN, 100.0, False, None),
            ("weak", OPEN, 200.0, True, HIGH),
            ("low_score", OPEN, 300.0, False, LOW),
            ("thumb_in", THUMB_IN, 400.0, False, HIGH),
            ("good2", OPEN, 500.0, False, None)):
        app.calib_tick(kps, wall, weak, score)
        out["seq"].append({"tag": tag, "calibFrames": len(app.calib_frames),
                           "calibDone": bool(app.calib_done)})
    fresh()
    for i in range(appmod.CALIB_FRAMES):
        app.calib_tick(OPEN, 600.0 + i * 33.0, False, HIGH)
    out["after30"] = {"calibDone": bool(app.calib_done), "state": app.calib_state,
                      "clfCalibrated": bool(app.clf.calibrated),
                      "clfCalibFrames": int(app.clf.calib_frames),
                      "openRefThumb": round(float(app.clf.open_ref["thumb"]["reach"]), 4)}
    state = appmod.app_calib_reset(app)
    out["afterReset"] = {"calibDone": bool(app.calib_done), "calibFrames": len(app.calib_frames),
                         "state": state, "clfCalibrated": bool(app.clf.calibrated),
                         "deadline": app.calib_deadline,
                         "openRefThumb": round(float(app.clf.open_ref["thumb"]["reach"]), 4)}
    OUT["run_c"] = out
    counts = [s["calibFrames"] for s in out["seq"]]
    dg_check("c.thumbInIsFolded", out["thumbCurl"]["inFolded"]
             and not out["thumbCurl"]["openFolded"], out["thumbCurl"])
    dg_check("c.sampleFilter", counts == [1, 0, 0, 0, 1], {"calibFrames": counts,
                                                          "seq": out["seq"]})
    dg_check("c.calibAfter30", out["after30"]["calibDone"]
             and out["after30"]["clfCalibrated"]
             and out["after30"]["clfCalibFrames"] == appmod.CALIB_FRAMES, out["after30"])
    dg_check("c.kResets", out["afterReset"]["calibDone"] is False
             and out["afterReset"]["calibFrames"] == 0
             and out["afterReset"]["clfCalibrated"] is False
             and out["afterReset"]["state"] == "重新标定", out["afterReset"])


def dg_check_c6b(app, label):
    """d：3 模板合成场景，测 DTW 降频前后每帧耗时 + 同一手势不重复命中。"""
    reps = []
    for i in range(20):
        amt = float(0.75 * (0.5 - 0.5 * np.cos(2 * np.pi * i / 20.0)))
        reps.append(dg_pose(CURL_A, amt))
    tpls = []
    for k in range(3):
        idx = CURL_A if k == 0 else (CURL_B if k == 1 else CURL_A + CURL_B)
        seq = [dg_pose(idx, float(0.75 * (0.5 - 0.5 * np.cos(2 * np.pi * (i + 5 * k) / 20.0))))
               for i in range(20)]
        tpls.append(template_from("synth%d" % k, label, [frame_feature(s) for s in seq], 2000))
    app.templates[:] = list(tpls)
    stream = []
    for _rep in range(5):
        stream.extend(reps)
    res = {}
    for every in (1, 2):
        appmod.APP_MATCH_EVERY_N = every
        app.matcher.reset()
        app.last_match = None
        app.frame_i = 0
        app.last_push_ms = -1e9
        box = dg_count_match(app.matcher)
        hits, prev, labels = [], None, set()
        t0 = time.perf_counter()
        for i, kps in enumerate(stream):
            app.tracker.detect = (lambda k: (lambda frame: dg_hands(k)))(kps)
            t_ms = i * 33.3
            out = app.step(None, t_ms, t_ms)
            labels.add(out["handedness"])
            if out["match"] is not None and out["match"] is not prev:
                hits.append({"i": i, "t": round(t_ms, 1), "name": out["match"]["name"],
                             "score": out["match"]["score"]})
            prev = out["match"]
        span = (time.perf_counter() - t0) * 1000.0
        gaps = [round(hits[j + 1]["t"] - hits[j]["t"], 1)
                for j in range(len(hits) - 1) if hits[j + 1]["name"] == hits[j]["name"]]
        res["every%d" % every] = {
            "frames": len(stream), "matchCalls": box["calls"],
            "matchMsTotal": round(box["ms"], 2),
            "matchMsPerFrame": round(box["ms"] / len(stream), 3),
            "matchMsPerCall": round(box["ms"] / max(1, box["calls"]), 3),
            "stepMsTotal": round(span, 1),
            "hits": len(hits), "hitDetail": hits[:8],
            "sameNameGaps": gaps, "minGap": min(gaps) if gaps else None,
            "refractoryOk": all(g >= 500.0 for g in gaps),
            "labels": sorted(labels)}
    OUT["run_d"] = res
    appmod.APP_MATCH_EVERY_N = 2
    speedup = (res["every1"]["matchMsTotal"] / res["every2"]["matchMsTotal"]
               if res["every2"]["matchMsTotal"] else 0.0)
    OUT["run_d"]["matchMsRatio1to2"] = round(speedup, 2)
    dg_check("d.callsHalved", res["every2"]["matchCalls"] * 2 == len(stream)
             and res["every1"]["matchCalls"] == len(stream),
             {"every1": res["every1"]["matchCalls"], "every2": res["every2"]["matchCalls"],
              "frames": len(stream)})
    dg_check("d.msHalved", res["every2"]["matchMsTotal"] <= res["every1"]["matchMsTotal"] * 0.6,
             {"every1Ms": res["every1"]["matchMsTotal"], "every2Ms": res["every2"]["matchMsTotal"],
              "ratio": round(speedup, 2)})
    dg_check("d.oneHitPerGesture", res["every2"]["refractoryOk"] and res["every2"]["hits"] > 0
             and res["every2"]["minGap"] is not None,
             {"hits": res["every2"]["hits"], "minGap": res["every2"]["minGap"],
              "gaps": res["every2"]["sameNameGaps"]})
    dg_check("d.labelsStable", res["every1"]["labels"] == res["every2"]["labels"]
             and label in res["every2"]["labels"],
             {"every1": res["every1"]["labels"], "every2": res["every2"]["labels"]})


def dg_main():
    cfg = appmod.app_load_config()
    cfg.update({"mode": "offline_image", "show_window": False, "backend": "cpu"})
    app, label = dg_run_offline(cfg)
    label = label if label in ("left", "right") else "right"
    OUT["label"] = label
    dg_check_c5(app, label)
    dg_check_c9(app)
    dg_check_c6b(app, label)
    OUT["ok"] = True


try:
    dg_main()
except Exception as exc:  # noqa: BLE001
    OUT["ok"] = False
    OUT["errors"] = ["%s: %s" % (type(exc).__name__, exc), traceback.format_exc()[-1500:]]

failed = [c["id"] for c in OUT.get("checks", []) if not c["ok"]]
OUT["summary"] = {"total": len(OUT.get("checks", [])), "failed": failed,
                  "allOk": not failed and bool(OUT.get("ok"))}
os.makedirs(os.path.dirname(EVID), exist_ok=True)
with open(EVID, "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, ensure_ascii=False, indent=2)
print(json.dumps(OUT["summary"], ensure_ascii=False), flush=True)
