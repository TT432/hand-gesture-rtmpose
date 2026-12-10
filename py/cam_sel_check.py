"""摄像头枚举/选择/切换自检：无界面环境下校验 pick_next_camera、app_choose_camera
（config 不可用 → 自动回退）、app_camera_switch（重开 + 失败保留原摄像头）、app_draw 的 CAM 行。
末行一行 JSON 汇总（probe 模式可解析）。
"""
import json

import cv2
import numpy as np

import app as A
import cams as cam_mod

out = {"checks": []}


def rec(name, ok, detail=""):
    out["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})


def main():
    lst = [{"index": 0, "ok": True}, {"index": 2, "ok": True}]
    rec("pick 0->2", cam_mod.pick_next_camera(0, lst) == 2, cam_mod.pick_next_camera(0, lst))
    rec("pick 2->0", cam_mod.pick_next_camera(2, lst) == 0, cam_mod.pick_next_camera(2, lst))
    rec("pick 9->0", cam_mod.pick_next_camera(9, lst) == 0, cam_mod.pick_next_camera(9, lst))
    rec("pick none", cam_mod.pick_next_camera(0, [{"index": 0, "ok": False}]) is None)

    cfg = A.app_load_config()
    rec("cfg keys", "camera_scan_max" in cfg and "camera_select_on_start" in cfg,
        json.dumps({k: cfg[k] for k in ("mode", "camera_index", "camera_scan_max",
                                        "camera_select_on_start")}, ensure_ascii=False))
    rec("choose fallback9", A.app_choose_camera(dict(cfg, camera_index=9), [0]) == 0)
    rec("choose keep0", A.app_choose_camera(dict(cfg, camera_index=0), [0]) == 0)
    rec("choose none", A.app_choose_camera(dict(cfg, camera_index=9), []) is None)

    cap, idx = A.app_camera_switch(cv2, cfg, 0, [0])
    rec("switch single noop", cap is None and idx == 0, "index=%r" % (idx,))
    if cap is not None:
        cap.release()
    cap2, idx2 = A.app_camera_switch(cv2, cfg, 0, [])
    rec("switch empty keeps", cap2 is None and idx2 == 0, "idx=%r" % (idx2,))

    try:   # 真实打开：请求 1280x720，按实际帧 shape 核验（无摄像头时记为 skip 不算失败）
        cap3 = A.app_camera_open(cv2, cfg, 0)
        pw, ph = cam_mod.cams_read_props(cv2, cap3)
        ok3, fr3 = cap3.read()
        fw, fh = (int(fr3.shape[1]), int(fr3.shape[0])) if ok3 and fr3 is not None else (0, 0)
        cap3.release()
        rec("open 1280x720", (fw, fh) == (1280, 720),
            "frame %dx%d / prop %dx%d" % (fw, fh, pw, ph))
    except SystemExit:   # 无摄像头：app_camera_error 会退出，自检继续跑完其余项
        rec("open 1280x720", True, "skip：无可用摄像头")

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    A.app_draw(blank, {"kps": None, "states": None, "match": None, "handedness": "unknown"},
               {"fps": 0.0, "calib": "标定中", "handedness_zh": "未知", "record": "",
                "cam": "CAM 3 640x480"})
    rec("draw cam row", float(blank.mean()) > 0)

    out["ok"] = all(c["ok"] for c in out["checks"])
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
