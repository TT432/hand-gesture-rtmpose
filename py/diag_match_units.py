"""匹配单元诊断（py_run target=.venv 真跑）：截断语义 / 不应期前置过滤 / 相邻手势 /
TTA 守卫口径 / 模板保存失败回滚 / 切摄像头清理。

末行输出一行 JSON，同时把同一份 JSON 写到 .dev/diag_match_units.json。
合成手复用 py/verify_core.py 的几何构造（不另造代理模型）。
"""
import collections
import json
import os
import queue
import sys

PY_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PY_DIR)
sys.path.insert(0, PY_DIR)

import app as app_mod  # noqa: E402
import match  # noqa: E402
import verify_core as vc  # noqa: E402

EVIDENCE = os.path.join(ROOT, ".dev", "diag_match_units.json")
TMP_TPL = os.path.join(ROOT, ".dev", "diag_match_units_tpl.json")


class DmFakeApp:
    """鸭子类型替身：不建 HandTracker（不碰摄像头/模型），只补 add_template 的真实实现。"""

    def __init__(self):
        self.templates = []
        self.matcher = type("M", (), {"reset": staticmethod(lambda: None)})()
        self.last_match = "stale"
        self.tracker = type("T", (), {"flip_tta": True})()

    def add_template(self, name, label, frames, duration_ms):
        return app_mod.DemoApp.add_template(self, name, label, frames, duration_ms)


def dm_fake_app():
    return DmFakeApp()


def dm_truncate():
    """窗口 = 10 前导帧 + 40 命中帧 + 10 尾部帧：命中后只删 [0..end_index]。"""
    matcher = match.rolling_matcher()
    still = [vc.HAND_OPEN] * 10
    action = vc.vc_action_frames(40, 20.0)
    tpl = match.template_from("rotate20", "right", action, 40 * 33)
    vc.vc_feed(matcher, still, 0)
    vc.vc_feed(matcher, action, 330)
    tail_end = vc.vc_feed(matcher, still, 1650)
    before_n, before_times = matcher.size, list(matcher.times)
    hit = matcher.match([tpl], "right", tail_end)
    assert hit is not None, "带前导/尾部帧的窗口必须命中"
    end = hit["end_index"]
    assert matcher.size == before_n - (end + 1), (
        "必须只删 [0..end_index]：before=%d after=%d end=%d" % (before_n, matcher.size, end))
    assert matcher.times == before_times[end + 1:], "end_index+1 之后的帧必须原样保留"
    return {"before_len": before_n, "after_len": matcher.size, "end_index": end,
            "start_index": hit["start_index"], "before_first_ms": before_times[0],
            "after_first_ms": matcher.times[0] if matcher.times else None,
            "leading_frames_dropped": hit["start_index"]}


def dm_prefilter():
    """A 在不应期、B 同样超阈：A 被剔除不得挡住 B。"""
    action_a = vc.vc_action_frames(40, 20.0)
    action_b = [vc.vc_rotate_hand(vc.HAND_OPEN, -20.0 * ((i + 1) / 40)) for i in range(40)]
    tpl_a = match.template_from("a_rot+20", "right", action_a, 40 * 33)
    tpl_b = match.template_from("b_rot-20", "right", action_b, 40 * 33)
    matcher = match.rolling_matcher()
    vc.vc_feed(matcher, action_a, 0)
    hit_a = matcher.match([tpl_a, tpl_b], "right", 1300)
    assert hit_a is not None and hit_a["template"]["name"] == "a_rot+20", hit_a
    key_a = match.match_template_key(tpl_a, 0)
    vc.vc_feed(matcher, action_b, 1350)          # 截断后重新填动作帧，窗口非空
    assert matcher.size >= 2, matcher.size
    frames_before = matcher.size
    hit_b = matcher.match([tpl_a, tpl_b], "right", 1500)   # 1300 + 200ms < 500ms 不应期
    assert hit_b is not None, "A 在不应期不得挡掉同样超阈的 B（窗口非空，非空转）"
    assert hit_b["template"]["name"] == "b_rot-20", hit_b["template"]["name"]
    assert hit_b["score"] >= matcher.min_score, hit_b["score"]
    assert matcher.last_at.get(key_a) == 1300.0, matcher.last_at.get(key_a)
    return {"a_in_refractory_at_ms": 1500, "b_hit": True, "b_score": round(hit_b["score"], 4),
            "window_frames": frames_before}


def dm_adjacent():
    """两次相邻手势首尾相接（间隔 0 帧）：手势2 是否仍能命中；丢失只报量，不改逻辑。"""
    g1 = vc.vc_action_frames(40, 20.0)
    g2 = [vc.vc_fold_four(vc.HAND_OPEN, (110.0 * (i + 1) / 40, 110.0 * (i + 1) / 40))
          for i in range(40)]
    tpl1 = match.template_from("g1_rot20", "right", g1, 40 * 33)
    tpl2 = match.template_from("g2_fist", "right", g2, 40 * 33)
    matcher = match.rolling_matcher()
    vc.vc_feed(matcher, g1, 0)                   # 0..1287
    t_all = vc.vc_feed(matcher, g2, 1320)        # 1320..2607（紧接着，0 间隔帧）
    hit1 = matcher.match([tpl1], "right", t_all)
    assert hit1 is not None, "手势1 必须命中"
    kept = list(matcher.times)
    survived = sum(1 for t in kept if t >= 1320)
    end = hit1["end_index"]
    hit2 = matcher.match([tpl2], "right", t_all)
    out = {"g1_end_index": end, "g1_start_index": hit1["start_index"],
           "g2_frames_total": 40, "g2_frames_survived": survived,
           "g2_frames_lost": 40 - survived, "g2_hit": hit2 is not None,
           "window_frames_after_g1": len(kept)}
    if hit2 is None:
        out["reason"] = ("截断按 end_index 整体前移：g1 命中段之后的 g2 首段与本段一起被删"
                         if end >= 40 else
                         "g1 命中未侵入 g2，但残留窗口不足以完成 g2 的开口端对齐")
        out["last_score"] = round(float(matcher.last_score), 4)
    else:
        out["g2_score"] = round(float(hit2["score"]), 4)
        out["g2_end_index"] = hit2["end_index"]
    return out


def dm_tta_guard():
    """口径 = tDetect：25ms（带 TTA 实测）不误关，31ms 才关。"""
    assert app_mod.REALTIME_TTA_OFF_MS == 30.0, app_mod.REALTIME_TTA_OFF_MS
    fast = dm_fake_app()
    steps_fast = collections.deque([12.8] * 4 + [25.0] * 10, maxlen=app_mod.STEPS_MAX)
    off_fast = app_mod.app_tta_guard(fast, steps_fast)
    assert off_fast is None and fast.tracker.flip_tta, "25ms 不得关 TTA"
    slow = dm_fake_app()
    steps_slow = collections.deque([25.0] * 6 + [31.0] * 10, maxlen=app_mod.STEPS_MAX)
    med = app_mod.app_tta_guard(slow, steps_slow)
    assert med is not None and not slow.tracker.flip_tta, "31ms 必须关 TTA"
    warm = dm_fake_app()
    warm_steps = collections.deque([40.0] * (app_mod.REALTIME_TTA_WARMUP - 1),
                                   maxlen=app_mod.STEPS_MAX)
    assert app_mod.app_tta_guard(warm, warm_steps) is None and warm.tracker.flip_tta
    return {"threshold_ms": app_mod.REALTIME_TTA_OFF_MS, "off_at_ms": round(float(med), 2),
            "no_off_at_ms": 25.0, "warmup_frames": app_mod.REALTIME_TTA_WARMUP}


def dm_save_rollback():
    """保存抛 OSError：app 侧捕获为「模板未保存」，内存里不得残留未落盘那条。"""
    frames = vc.vc_action_frames(5, 20.0)
    original = app_mod.tpl_store.save

    def boom(_templates):
        raise OSError("[Errno 13] Permission denied: py/templates.json")

    fake = dm_fake_app()
    app_mod.tpl_store.save = boom
    try:
        try:
            app_mod.DemoApp.add_template(fake, "x", "right", frames, 165)
            raise AssertionError("save 抛 OSError 时 add_template 必须重新抛出")
        except OSError:
            pass
        assert fake.templates == [], "保存失败必须回滚刚 append 的那条：%d" % len(fake.templates)
        name_q = queue.Queue()
        name_q.put("rollback")
        pending = {"on": True, "until": 0.0, "hand": "right", "frames": frames, "duration": 165}
        state, reset = app_mod.app_rec_name_poll(fake, pending, 1e9, name_q)
        assert state == "模板未保存" and reset is True, (state, reset)
        assert fake.templates == [] and fake.last_match is None
    finally:
        app_mod.tpl_store.save = original

    ok_fake = dm_fake_app()
    app_mod.tpl_store.save = lambda tpls: original(tpls, TMP_TPL)
    try:
        path, tpl = app_mod.DemoApp.add_template(ok_fake, "kept", "right", frames, 165)
        assert os.path.isfile(path) and len(ok_fake.templates) == 1 and tpl["name"] == "kept"
        assert ok_fake.last_match is None
    finally:
        app_mod.tpl_store.save = original
        if os.path.exists(TMP_TPL):
            os.remove(TMP_TPL)
    return {"oserror_caught": True, "rollback_len": 0, "success_len": 1,
            "state_on_oserror": "模板未保存"}


def dm_camera_switch():
    """切摄像头分支必须清 last_match（分支在 show_window 内，真跑需摄像头，这里按源码定位）。"""
    with open(os.path.join(PY_DIR, "app.py"), "r", encoding="utf-8") as fh:
        src = fh.read()
    marker = "app.matcher.reset()      # 丢掉旧设备的帧窗口与不应期记录"
    idx = src.index(marker)
    block = src[idx:idx + 400]
    assert "app.last_match = None" in block, "切摄像头分支必须清 last_match"
    return {"marker_line": src[:idx].count("\n") + 1, "clears_last_match": True}


def main():
    out = {"ok": False, "errors": []}
    for key, fn in (("truncate", dm_truncate), ("prefilter", dm_prefilter),
                    ("adjacent", dm_adjacent), ("tta_guard", dm_tta_guard),
                    ("save_rollback", dm_save_rollback), ("camera_switch", dm_camera_switch)):
        try:
            out[key] = fn()
        except AssertionError as exc:
            out[key] = {"fail": str(exc)}
            out["errors"].append("%s: %s" % (key, exc))
        except Exception as exc:  # noqa: BLE001 - 诊断脚本：任何异常都记录后继续
            out[key] = {"error": "%s: %s" % (type(exc).__name__, exc)}
            out["errors"].append("%s: %s" % (key, exc))
    out["ok"] = not out["errors"]
    os.makedirs(os.path.dirname(EVIDENCE), exist_ok=True)
    with open(EVIDENCE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(json.dumps(out, ensure_ascii=False))
    if not out["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
