"""py-core 单测：fold 三 cue 融合 + rolling matcher 子序列 DTW + 模板存取。全部用 assert。

末行输出一行 JSON：{"fold":"ok","match":"ok","cases":N}；任一 assert 失败即打印栈并非 0 退出。
合成手以 tests/fixtures/hand.png 的真实检出（RTMPose-Hand）为基底，按几何变换折指。
"""
import json
import math
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fold  # noqa: E402
import match  # noqa: E402
import templates  # noqa: E402

# py/detect_image.py 对 tests/fixtures/hand.png 的真实检出（x, y, score）。
HAND_OPEN = [
    [239.97, 592.11, 0.5025], [188.85, 533.89, 0.4505], [173.23, 450.12, 0.5045],
    [161.87, 394.74, 0.5795], [146.25, 330.84, 0.7114], [232.87, 386.22, 0.4775],
    [238.55, 319.48, 0.5495], [235.71, 266.95, 0.5971], [234.29, 215.83, 0.6751],
    [262.69, 393.32, 0.4298], [272.62, 315.22, 0.5215], [271.21, 255.59, 0.5993],
    [275.46, 195.95, 0.6738], [289.66, 421.72, 0.4525], [302.44, 354.98, 0.5086],
    [302.44, 296.76, 0.5598], [308.12, 239.97, 0.6401], [309.54, 458.63, 0.4713],
    [320.90, 411.78, 0.5210], [322.32, 362.08, 0.5248], [322.32, 318.06, 0.5167],
]

FOUR_FOLD = (110.0, 110.0)     # 四指 PIP / DIP 各折 110°，外张角和远超 130°
THUMB_FOLD = (0.0, 120.0)      # 拇指 MCP 不折、IP 折 120°，指尖收到食指 MCP 附近


def vc_xy(kps, i):
    return (float(kps[i][0]), float(kps[i][1]))


def vc_dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def vc_unit(a, b):
    length = vc_dist(a, b)
    return ((b[0] - a[0]) / length, (b[1] - a[1]) / length)


def vc_rot(v, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def vc_apply(kps, index, point, src):
    out = [list(p) for p in kps]
    out[index] = [point[0], point[1], src[2]]
    return out


def vc_fold_chain(kps, chain, b1, b2, inward):
    """四指：MCP 固定，PIP / DIP 依次折 b1 / b2 度；旋转方向取「更靠近 inward」的那侧。"""
    mcp, pip, dip, tip = chain
    p0, p1, p2, p3 = vc_xy(kps, mcp), vc_xy(kps, pip), vc_xy(kps, dip), vc_xy(kps, tip)
    l0, l1, l2 = vc_dist(p0, p1), vc_dist(p1, p2), vc_dist(p2, p3)
    base = vc_unit(p0, p1)
    best = None
    for sign in (1.0, -1.0):
        d0 = base
        d1 = vc_rot(d0, sign * b1)
        d2 = vc_rot(d1, sign * b2)
        q1 = (p0[0] + d0[0] * l0, p0[1] + d0[1] * l0)
        q2 = (q1[0] + d1[0] * l1, q1[1] + d1[1] * l1)
        q3 = (q2[0] + d2[0] * l2, q2[1] + d2[1] * l2)
        score = vc_dist(q3, inward)
        if best is None or score < best[0]:
            best = (score, q1, q2, q3)
    out = vc_apply(kps, pip, best[1], kps[pip])
    out = vc_apply(out, dip, best[2], kps[dip])
    return vc_apply(out, tip, best[3], kps[tip])


def vc_fold_four(kps, bends=FOUR_FOLD):
    out = [list(p) for p in kps]
    wrist = vc_xy(kps, fold.WRIST)
    for name in fold.FOUR:
        out = vc_fold_chain(out, fold.FOLD_CHAINS[name], bends[0], bends[1], wrist)
    return out


def vc_fold_thumb(kps, bends=THUMB_FOLD):
    """拇指：CMC 固定，MCP / IP 依次折；方向取「指尖更靠近食指 MCP」的那侧（内收）。"""
    cmc, mcp, ip, tip = 1, 2, 3, 4
    p0, p1, p2, p3 = vc_xy(kps, cmc), vc_xy(kps, mcp), vc_xy(kps, ip), vc_xy(kps, tip)
    l0, l1, l2 = vc_dist(p0, p1), vc_dist(p1, p2), vc_dist(p2, p3)
    base = vc_unit(p0, p1)
    inward = vc_xy(kps, 5)
    best = None
    for sign in (1.0, -1.0):
        d1 = vc_rot(base, sign * bends[0])
        d2 = vc_rot(d1, sign * bends[1])
        q1 = (p0[0] + d1[0] * l0, p0[1] + d1[1] * l0)
        q2 = (q1[0] + d1[0] * l1, q1[1] + d1[1] * l1)
        q3 = (q2[0] + d2[0] * l2, q2[1] + d2[1] * l2)
        score = vc_dist(q3, inward)
        if best is None or score < best[0]:
            best = (score, q1, q2, q3)
    out = vc_apply(kps, mcp, best[1], kps[mcp])
    out = vc_apply(out, ip, best[2], kps[ip])
    return vc_apply(out, tip, best[3], kps[tip])


def vc_hand_fist():
    return vc_fold_thumb(vc_fold_four(HAND_OPEN))


def vc_rotate_hand(kps, deg, pivot=None):
    """整手绕腕旋转（用来合成另外的「动作」，保持 21 点结构）。"""
    center = vc_xy(kps, fold.WRIST) if pivot is None else pivot
    out = []
    for point in kps:
        v = vc_rot((float(point[0]) - center[0], float(point[1]) - center[1]), deg)
        out.append([center[0] + v[0], center[1] + v[1], point[2]])
    return out


def vc_folded_map(states):
    return {name: states[name]["folded"] for name in fold.FINGERS}


def vc_run_fold(cases):
    """fold 侧 6 个用例。"""
    clf = fold.FoldClassifier()
    open_states = clf.states(HAND_OPEN)
    assert not any(s["folded"] for s in open_states.values()), vc_folded_map(open_states)
    assert all(s["certain"] is False for s in open_states.values()), "未标定必须 certain=False"
    assert all(set(s) == {"curl", "folded", "certain"} for s in open_states.values())
    assert all(0.0 <= s["curl"] <= 1.0 for s in open_states.values())
    cases.append("fold.open")

    fist_states = clf.states(vc_hand_fist())
    assert all(s["folded"] for s in fist_states.values()), vc_folded_map(fist_states)
    assert fist_states["index"]["curl"] >= 0.5
    cases.append("fold.fist")

    index_only = [list(p) for p in HAND_OPEN]
    index_only = vc_fold_chain(index_only, fold.FOLD_CHAINS["index"], FOUR_FOLD[0],
                               FOUR_FOLD[1], vc_xy(HAND_OPEN, fold.WRIST))
    idx_states = clf.states(index_only)
    assert idx_states["index"]["folded"] is True, idx_states["index"]
    others = [name for name in fold.FINGERS if name != "index"]
    assert all(idx_states[name]["folded"] is False for name in others), vc_folded_map(idx_states)
    cases.append("fold.index_only")

    thumb_states = clf.states(vc_fold_thumb(HAND_OPEN))
    assert thumb_states["thumb"]["folded"] is True, thumb_states["thumb"]
    assert all(thumb_states[name]["folded"] is False for name in fold.FOUR), vc_folded_map(thumb_states)
    cases.append("fold.thumb_tuck")

    frames = [[list(p) for p in HAND_OPEN] for _ in range(3)]
    assert clf.calibrate(frames[:2]) is False, "样本 <3 帧必须无效"
    assert clf.calibrated is False
    assert clf.calibrate(frames) is True
    calib_open = clf.states(HAND_OPEN)
    assert all(s["certain"] is True for s in calib_open.values()), "标定后必须 certain=True"
    assert not any(s["folded"] for s in calib_open.values()), vc_folded_map(calib_open)
    calib_fist = clf.states(vc_hand_fist())
    assert all(s["folded"] for s in calib_fist.values()), vc_folded_map(calib_fist)
    cases.append("fold.calibrate")

    fresh = fold.FoldClassifier()
    assert fresh.states(HAND_OPEN)["middle"]["certain"] is False, "新建实例必须回到未标定"
    assert fresh.calibrate([]) is False
    cases.append("fold.fresh")

    metrics = fold.finger_metrics(HAND_OPEN)
    assert metrics["palm_scale"] > 0
    assert abs(metrics["index"]["reach"] - fold.DEFAULT_OPEN_REACH["index"]) < 0.02, metrics["index"]
    assert abs(metrics["middle"]["reach"] - fold.DEFAULT_OPEN_REACH["middle"]) < 0.02
    assert abs(metrics["thumb"]["thumb_index"] - fold.DEFAULT_OPEN_REACH["thumb"]) < 0.02
    return metrics


def vc_still_feature():
    return match.frame_feature(HAND_OPEN)


def vc_action_frames(count=40, deg=20.0):
    return [vc_rotate_hand(HAND_OPEN, deg * ((i + 1) / count)) for i in range(count)]


def vc_feed(matcher, kps_frames, start_ms, frame_ms=33):
    for i, frame in enumerate(kps_frames):
        matcher.push(match.frame_feature(frame), start_ms + i * frame_ms)
    return start_ms + (len(kps_frames) - 1) * frame_ms


def vc_run_match(cases):
    """match 侧 5 个用例。"""
    action = vc_action_frames(40, 20.0)
    template = match.template_from("rotate20", "right", action, 40 * 33)
    assert len(template["sequence"]) == 40
    assert all(len(f) == 63 for f in template["sequence"]), "帧特征必须是 63 维"
    assert template["duration_ms"] == 1320
    assert set(template) == {"id", "name", "handedness", "sequence", "duration_ms", "created_at"}
    reused = match.template_from("reuse", "left", template["sequence"], 1000)
    assert reused["duration_ms"] == 1000 and len(reused["sequence"]) == 40
    assert reused["sequence"][0] == template["sequence"][0], "已是 63 维的帧必须原样沿用"
    factory = match.rolling_matcher(window_ms=1500, min_score=0.8, refractory_ms=250, band=0.2)
    assert (factory.window_ms, factory.min_score, factory.refractory_ms, factory.band) == (
        1500.0, 0.8, 250.0, 0.2)
    cases.append("match.template_from")

    still = [HAND_OPEN] * 10
    matcher = match.rolling_matcher()
    vc_feed(matcher, still, 0)                      # 静息 10 帧 → 0..297ms
    end_ms = vc_feed(matcher, action, 330)          # 动作 40 帧 → 330..1617ms
    tail_ms = vc_feed(matcher, still, 1650)         # 静息 10 帧 → 1650..1947ms
    hit = matcher.match([template], "right", tail_ms)
    assert hit is not None, "动作必须命中"
    assert hit["score"] > 0.9, hit["score"]
    assert 10 <= hit["end_index"] <= 49, hit
    assert hit["start_index"] <= hit["end_index"]
    cases.append("match.hit")

    quiet = match.rolling_matcher()
    other = [vc_rotate_hand(HAND_OPEN, -20.0)] * 10
    vc_feed(quiet, other, 0)
    t_quiet = vc_feed(quiet, [HAND_OPEN] * 50, 330)
    miss = quiet.match([template], "right", t_quiet)
    assert miss is None, miss
    assert quiet.last_score < 0.72, quiet.last_score
    cases.append("match.miss")

    burst = match.rolling_matcher()
    vc_feed(burst, action, 0)
    first = burst.match([template], "right", 1300)
    assert first is not None, "首次必须触发"
    assert burst.size == 40 - (first["end_index"] + 1), (
        "命中后只保留 end_index+1 之后的帧：%d" % burst.size)
    kept = burst.size
    vc_feed(burst, action, 1350)                    # 截断后重新填满动作帧，避免空窗空转
    assert burst.size == kept + 40, burst.size
    probe = match.match_dtw_subsequence(
        match.match_resample(template["sequence"], match.match_query_len(template)),
        burst.frames, burst.band)
    assert probe["score"] >= burst.min_score, "窗口内确实有超阈动作，refractory 是唯一否决原因"
    later = burst.match([template], "right", 1500)  # 1300 + 200ms，仍在 refractory 内
    assert later is None, "refractory 内必须不重复触发（窗口已有帧，非空转）"
    assert burst.size == kept + 40, "refractory 拒绝时不得截断窗口：%d" % burst.size
    again = burst.match([template], "right", 1900)  # 1300 + 600ms > refractory 500ms
    assert again is not None, "超过 refractory 后必须能再次触发"
    cases.append("match.refractory")

    burst.reset()
    assert burst.size == 0 and burst.frames == [] and burst.times == [], "reset 必须清空缓冲"
    assert burst.match([template], "right", 2000) is None, "清空后无帧不得命中"
    vc_feed(burst, action, 2100)
    assert burst.match([template], "right", 3400) is not None, "reset 后触发记录也要清空"
    cases.append("match.reset")

    hand = match.rolling_matcher(window_ms=1000)
    vc_feed(hand, still, 0)
    vc_feed(hand, still, 2000)
    assert hand.size == len(still), "超出窗口的旧帧必须被裁剪：%d" % hand.size
    assert hand.match([template], "left", 2000 + 297) is None, "手性不符不得命中"
    assert hand.match([template], "unknown", 2000 + 297) is None
    cases.append("match.window")

    assert templates.load("py/templates.json") == []
    assert templates.load("py/no-such-templates.json") == []
    bad = [
        {"id": "", "name": "x", "handedness": "right", "sequence": [[0.0] * 63]},
        {"id": "a", "name": "x", "handedness": "both", "sequence": [[0.0] * 63]},
        {"id": "b", "name": "y", "handedness": "right", "sequence": [[0.0] * 62]},
        {"id": "c", "name": "z", "handedness": "left", "sequence": [[0.0] * 63]},
    ]
    kept = templates.tpl_normalize(bad)
    assert [t["id"] for t in kept] == ["c"], kept
    assert kept[0]["duration_ms"] == 33, "缺 duration_ms 必须 len(sequence)*33 兜底"
    assert templates.tpl_normalize("nonsense") == []
    cases.append("templates.clean")
    vc_templates_roundtrip(template)
    cases.append("templates.io")
    return template


def vc_templates_roundtrip(template):
    """save → load 往返：只在自己创建后立即删除的临时文件上做，不留残留。"""
    tmp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".verify_templates_tmp.json")
    try:
        written = templates.save([template], tmp_path)
        assert os.path.abspath(written) == os.path.abspath(tmp_path), written
        loaded = templates.load(tmp_path)
        assert len(loaded) == 1, loaded
        one = loaded[0]
        assert one["id"] == template["id"] and one["name"] == template["name"], one["id"]
        assert one["handedness"] == "right"
        assert one["duration_ms"] == 1320, one["duration_ms"]
        assert len(one["sequence"]) == 40 and len(one["sequence"][0]) == 63
        assert one["created_at"] == template["created_at"]
        legacy = dict(template)
        legacy.pop("duration_ms")
        templates.save([legacy], tmp_path)
        assert templates.load(tmp_path)[0]["duration_ms"] == 40 * 33, "缺 duration_ms 兜底"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    assert not os.path.exists(tmp_path), "临时文件必须清理干净"


def main():
    result = {"fold": "fail", "match": "fail", "cases": 0, "error": None}
    fold_cases, match_cases = [], []
    code = 0
    try:
        result["real_metrics"] = vc_run_fold(fold_cases)
        result["fold"] = "ok"
    except AssertionError as exc:
        result["error"] = "fold: %s" % (exc,)
        traceback.print_exc()
        code = 1
    try:
        vc_run_match(match_cases)
        result["match"] = "ok"
    except AssertionError as exc:
        result["error"] = (result["error"] + " | " if result["error"] else "") + "match: %s" % (exc,)
        traceback.print_exc()
        code = 1
    cases = fold_cases + match_cases
    result["cases"] = len(cases)
    result["caseNames"] = cases
    if code:
        print(json.dumps(result, ensure_ascii=True))
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
