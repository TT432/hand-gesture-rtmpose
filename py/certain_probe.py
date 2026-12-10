"""逐指置信度取证：对仓库内已有真实手图 / 阴性样本量逐指 fmin，并给出当前门槛下的 certain。

用法：`py_run {"path":"py/certain_probe.py","probe":true}`（无参数，样本路径写死在 IMAGES）。
输出末行 JSON：`confMin`（= fold.fold_conf_min()，config.json 的 finger_kps_min）、`confDefault`、
每样本一条 {hands, weak, kpsScoreMin, fmin4, fmin3, certain4j, certain3j}、`offline`（离线首/末帧
逐帧行）、`shots`（两张三态叠加层）。
fmin4 = 四指 MCP/PIP/DIP/TIP、拇指 1/2/3/4 的分数最小值（fold.states 实际口径）；
fmin3 = 去掉掌根（四指 PIP/DIP/TIP、拇指 2/3/4）的对照口径。
取证结论见 _shots/certain-evidence.md。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image  # noqa: E402

import fold  # noqa: E402
from track import HandTracker  # noqa: E402

import app as appmod  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = (
    ("hand.png", os.path.join(ROOT, "tests", "fixtures", "hand.png")),
    ("ref-1402", os.path.join(ROOT, ".research", "ref_images", "1402.jpg")),
    ("ref-784", os.path.join(ROOT, ".research", "ref_images", "784.jpg")),
    ("ref-9", os.path.join(ROOT, ".research", "ref_images", "9.jpg")),
    ("neg-33", os.path.join(ROOT, ".research", "ref_images", "33.jpg")),
    ("neg-sunglasses", os.path.join(ROOT, ".research", "ref_images", "sunglasses.jpg")),
    ("neg-empty-camera", os.path.join(ROOT, "_shots", "camera-probe.png")),
)
DISTAL = {"thumb": (2, 3, 4), "index": (6, 7, 8), "middle": (10, 11, 12),
          "ring": (14, 15, 16), "pinky": (18, 19, 20)}


def cp_load(path):
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def cp_row(name, path, trk, conf_min):
    hands = trk.detect(cp_load(path))
    if not hands:
        return {"name": name, "hands": 0}
    kps = hands[0]["kps"]
    scores = [float(s) for s in kps[:, 2]]
    fmin4 = {n: round(fold.fold_finger_fmin(scores, n), 4) for n in fold.FINGERS}
    fmin3 = {n: round(min(scores[i] for i in DISTAL[n]), 4) for n in fold.FINGERS}
    return {"name": name, "hands": 1, "weak": bool(hands[0].get("weak")),
            "kpsScoreMin": round(min(scores), 4), "fmin4": fmin4, "fmin3": fmin3,
            "certain4j": {n: fmin4[n] >= conf_min for n in fold.FINGERS},
            "certain3j": {n: fmin3[n] >= conf_min for n in fold.FINGERS}}


def cp_offline_frames():
    """离线管线（与 app_run_offline 同一 step 链路）只取首帧与末帧的逐帧 JSON 行。"""
    cfg = dict(appmod.app_load_config())
    cfg["mode"] = "offline_image"
    demo = appmod.DemoApp(cfg)
    frame = appmod.app_load_image_bgr(cfg["offline_image"])
    first = last = None
    for i in range(appmod.OFFLINE_FRAMES):
        res = demo.step(frame, i * appmod.OFFLINE_STEP_MS, (i + 1) * appmod.OFFLINE_STEP_MS)
        line = json.loads(appmod.app_record_line(i, res))
        if first is None:
            first = line
        last = line
    return {"firstFrame": first, "lastFrame": last,
            "calibrated": bool(demo.clf.calibrated), "calibState": demo.calib_state}


def cp_draw_shots():
    """把离线未标定帧（帧 0）与标定后帧（帧 29）各画一张叠加层，核对五指三态文字。"""
    import cv2

    cfg = dict(appmod.app_load_config())
    cfg["mode"] = "offline_image"
    out = {}
    for tag in ("uncalibrated", "calibrated"):
        demo = appmod.DemoApp(cfg)
        res = None
        frame = appmod.app_load_image_bgr(cfg["offline_image"])
        for i in range(1 if tag == "uncalibrated" else appmod.OFFLINE_FRAMES):
            res = demo.step(frame, i * appmod.OFFLINE_STEP_MS, (i + 1) * appmod.OFFLINE_STEP_MS)
        appmod.app_draw(frame, res, {"fps": 0.0, "calib": demo.calib_state,
                                     "handedness_zh": {"left": "左手", "right": "右手"}.get(
                                         res["handedness"], "未知"), "record": ""})
        path = os.path.join(ROOT, "_shots", "certain-%s.png" % tag)
        out[tag] = {"path": path, "ok": bool(cv2.imwrite(path, frame)),
                    "calibState": demo.calib_state,
                    "certain": {n: res["states"][n]["certain"] for n in fold.FINGERS}}
    return out


def main():
    trk = HandTracker(min_score=0.485, kps_min=0.3)
    conf_min = fold.fold_conf_min()
    rows = [cp_row(name, path, trk, conf_min) for name, path in IMAGES if os.path.isfile(path)]
    print(json.dumps({"ok": True, "confMin": conf_min,
                      "confDefault": fold.CONF_MIN_SCORE, "rows": rows,
                      "offline": cp_offline_frames(), "shots": cp_draw_shots()},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
