"""逐指置信度单测（验收口径 1）：tests/fixtures/hand.png 的真实关键点 + 人为压低某指分数。

断言：
  1) 把食指 4 个关节（5/6/7/8）的分数改成 0.2 → index.certain=False 且 why="low_kps"，
     其余四指 certain=True（各自真实分数不受影响）；
  2) 真实分数原样（不人为改）→ 五指全 certain=True（hand.png 逐指 fmin 最低 0.3683 > 门槛 0.35）；
  3) 21 点分数全 1.0 → 五指全 certain=True；
  4) 缺省 kps_score（不传）与旧行为一致：标定后五指 certain=True、states 键集合不变。
末行输出一行 JSON（py_run probe 读它）；任一 assert 失败即打印栈并非 0 退出。
"""
import json
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as appmod  # noqa: E402
import fold  # noqa: E402
from track import HandTracker  # noqa: E402

INDEX_JOINTS = fold.FINGER_JOINTS["index"]
LOW = 0.2


def vc_real_kps(cfg):
    """hand.png 走真实追踪链路的 21 点 (x, y, score)；拿不到手直接失败。"""
    img = appmod.app_load_image_bgr(cfg["offline_image"])
    trk = HandTracker(min_score=cfg["detect_min_score"], kps_min=cfg["kps_min_score"])
    hands = trk.detect(img)
    assert hands, "hand.png 未检出手，无法取真实关键点"
    return np.array(hands[0]["kps"], dtype=np.float32, copy=True)


def vc_calibrated(kps):
    """用同一帧当「张开手」样本标定，使几何判据进入 certain=True 的基线。"""
    clf = fold.FoldClassifier()
    assert clf.calibrate([np.array(kps, dtype=np.float32, copy=True) for _ in range(3)]) is True
    assert clf.calibrated is True
    return clf


def vc_case_real(kps, out):
    """真实分数原样：五指必须全 certain=True（门槛必须低于真实手的最小 fmin）。"""
    scores = [float(s) for s in kps[:, 2]]
    clf = vc_calibrated(kps)
    out["confMin"] = clf.conf_min
    out["fmin_real"] = {n: round(fold.fold_finger_fmin(scores, n), 4) for n in fold.FINGERS}
    out["minFminReal"] = round(min(out["fmin_real"].values()), 4)
    states = clf.states(kps, kps_score=scores)
    out["state_real"] = states
    assert out["minFminReal"] > clf.conf_min, "真实分数最小值 %s 不得低于门槛 %s" % (
        out["minFminReal"], clf.conf_min)
    assert all(states[n]["certain"] is True for n in fold.FINGERS), states
    assert all("why" not in states[n] for n in fold.FINGERS), states
    return states


def vc_case_index_low(kps, out):
    scores = [float(s) for s in kps[:, 2]]
    for i in INDEX_JOINTS:
        scores[i] = LOW
    clf = vc_calibrated(kps)
    states = clf.states(kps, kps_score=scores)
    out["fmin_index_low"] = {n: round(fold.fold_finger_fmin(scores, n), 4) for n in fold.FINGERS}
    out["state_index_low"] = states
    assert states["index"]["certain"] is False, states["index"]
    assert states["index"].get("why") == "low_kps", states["index"]
    others = {n: states[n]["certain"] for n in fold.FINGERS if n != "index"}
    assert all(isinstance(v, bool) for v in others.values()), others
    assert all(others.values()), "其余四指必须 certain=True：%s" % others
    return states


def vc_case_all_high(kps, out):
    scores = [1.0] * fold.LM_COUNT
    clf = vc_calibrated(kps)
    states = clf.states(kps, kps_score=scores)
    out["state_all_high"] = states
    assert all(states[n]["certain"] is True for n in fold.FINGERS), states
    assert all("why" not in states[n] for n in fold.FINGERS), states
    default_states = clf.states(kps)   # 缺省 kps_score：向后兼容，等价全 1.0
    assert all(default_states[n]["certain"] is True for n in fold.FINGERS), default_states
    assert all(set(default_states[n]) == {"curl", "folded", "certain"} for n in fold.FINGERS)
    return states


def main():
    result = {"verify_certain": "fail", "error": None}
    code = 0
    try:
        cfg = appmod.app_load_config()
        kps = vc_real_kps(cfg)
        result["configFingerKpsMin"] = cfg.get("finger_kps_min")
        result["realScores"] = [round(float(s), 4) for s in kps[:, 2]]
        vc_case_real(kps, result)
        result["case_real"] = "ok"
        vc_case_index_low(kps, result)
        result["case_index_low"] = "ok"
        vc_case_all_high(kps, result)
        result["case_all_high"] = "ok"
        result["verify_certain"] = "ok"
    except AssertionError as exc:
        result["error"] = str(exc)
        traceback.print_exc()
        code = 1
    result["ok"] = code == 0
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(code)


if __name__ == "__main__":
    main()
