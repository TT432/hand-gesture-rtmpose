"""给用户手动跑的双手摄像头验证：开 index 0 → 3 秒倒计时 → 采 ~5 秒（≤60 帧）→ 带标注预览窗口。

检测/pose/闸门一律复用 py/hand_detect_two.py 的 Detector / Pose / run（阈值 0.07、21 点闸门、
逐手 RTMPose fp16 全部原样，不做任何阈值改动）；摄像头打开复用 py/cams.py 的分辨率协商。
每帧跑 hand_detect_two.run(windows=True)：检测器优先 TRT fp16 引擎，窗口顺序 ①full 整帧 → 凑不满 2 只
再用 ②left_half ③right_half 半幅兜底 → 凑满 2 只通过 21 点闸门的手立即停；pose 按需花
（单窗口只取分数 top-2，整帧上界 6 次；无全帧共享预算、无 rank 截断）。
det_ms 只含检测（前向同步后停表 + numpy NMS）、pose_ms 只含 pose，两者与 total_ms 都报中位数；
windows_used / hit_mode 的分布与逐候选丢弃原因写 .dev/two_hand_camera_report.json，末行 JSON 给汇总。
最佳帧（优先「2 手 + 两只 21 点全强点」）标注后落 _shots/two_hand_camera.png；末行打印单行 JSON。

本文件只在 cthc_run() / __main__ 里打开摄像头与 window：import 本模块无摄像头、无窗口、无推理会话副作用。
"""
import json
import os
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402
from PIL import Image, ImageDraw, ImageFont             # noqa: E402

import cams as cam_mod                                  # noqa: E402
import detect_image as di                               # noqa: E402
import hand_detect_two as hd2                           # noqa: E402
from trt_backend import trt_register_dll                # noqa: E402

CTHC_CAM_INDEX = 0
CTHC_OPEN_TIMEOUT_S = 8.0
CTHC_COUNTDOWN_S = 3
CTHC_CAPTURE_S = 5.0
CTHC_MAX_FRAMES = 60
CTHC_READ_FAIL_MAX = 30
CTHC_SHOT_REL = "_shots/two_hand_camera.png"
CTHC_SHOT = os.path.join(ROOT, CTHC_SHOT_REL)
CTHC_REPORT_REL = ".dev/two_hand_camera_report.json"
CTHC_REPORT = os.path.join(ROOT, CTHC_REPORT_REL)
CTHC_EXIT_CAM_FAIL = 3
CTHC_WINDOW = "双手验证 · Q 提前结束"
CTHC_BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
CTHC_HAND_ZH = {"left": "左手", "right": "右手"}
CTHC_HAND_BGR = {"left": (255, 144, 0), "right": (0, 210, 90)}
CTHC_NONE_BGR = (200, 200, 200)
CTHC_STRONG_BGR = (0, 255, 0)
CTHC_WEAK_BGR = (0, 215, 255)
CTHC_HUD_BGR = (0, 255, 0)
CTHC_WARN_BGR = (0, 215, 255)
_FONTS = {}


def cthc_font(size=20):
    """与 app.py 同一套字体回退；缺字体只影响中文美观，不影响判定。"""
    if size in _FONTS:
        return _FONTS[size]
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.isfile(path):
            try:
                _FONTS[size] = ImageFont.truetype(path, size)
                return _FONTS[size]
            except OSError:
                continue
    _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def cthc_text(frame_bgr, items):
    """一次性把全部文本烧进 BGR 帧（cv2.putText 画不了中文）。items=[(x,y,text,bgr)]。"""
    if not items:
        return
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    font = cthc_font(20)
    for x, y, text, color in items:
        draw.text((int(x), int(y)), str(text), font=font,
                  fill=(int(color[2]), int(color[1]), int(color[0])))
    frame_bgr[:, :, :] = np.asarray(img)[:, :, ::-1]


def cthc_draw_hand(frame_bgr, hand):
    """单只手：检测框 + 21 点骨架 + 点（强点绿/弱点黄）+ 返回左上角手性文字项。"""
    hd = hand.get("handedness") or {}
    label = hd.get("label")
    color = CTHC_HAND_BGR.get(label, CTHC_NONE_BGR)
    b = [int(round(v)) for v in hand["bbox"]]
    cv2.rectangle(frame_bgr, (b[0], b[1]), (b[2], b[3]), color, 2)
    pts = hand["kps21"]
    for a, c in CTHC_BONES:
        cv2.line(frame_bgr, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[c][0]), int(pts[c][1])), color, 2)
    for p in pts:
        strong = float(p[2]) >= di.GATE_STRONG
        cv2.circle(frame_bgr, (int(p[0]), int(p[1])), 4 if strong else 3,
                   CTHC_STRONG_BGR if strong else CTHC_WEAK_BGR, -1)
    text = "%s %s 框分 %.2f 强点 %d/21" % (CTHC_HAND_ZH.get(label, "手性未知"),
                                          "--" if hd.get("confidence") is None
                                          else "%.2f" % hd["confidence"],
                                          float(hand["det_score"]), int(hand["kpsStrong"]))
    return [(b[0], max(0, b[1] - 26), text, color)]


def cthc_frame_record(rec, idx):
    """一帧的紧凑记录（含每手 21 点有效性 + 窗口命中分布），供统计与最佳帧挑选用。

    用 rec["handsFull"]：run() 里 rec["hands"] 是裁剪视图（没有 kps21 / accepted），handsFull 才是全量手。
    """
    hands = []
    for hh in rec["handsFull"]:
        hd = hh.get("handedness") or {}
        hands.append({"bbox": hh["bbox"], "det_score": hh["det_score"],
                      "handedness": hd.get("label"), "handedness_conf": hd.get("confidence"),
                      "kps_strong": int(hh["kpsStrong"]), "kps_valid": int(hh["kpsStrong"]) == 21,
                      "kps_mean": hh["kpsScoreMean"], "window": hh.get("window"),
                      "clipped": hh.get("clipped")})
    return {"i": idx, "hands": hands, "det_ms": rec["det_ms"], "pose_ms": rec["pose_ms"],
            "total_ms": rec["total_ms"], "windows_run": rec["windowsPasses"],
            "windows_used": rec["windows_used"], "hit_mode": rec["hitMode"],
            "stop_reason": rec["stopReason"],
            "cand_reasons": [[d["window"],
                              [[round(c["score"], 4), "".join(c["clipped"]),
                                (c.get("verified") or {}).get("accepted"),
                                (c.get("dropReason") or "")[:60]] for c in d["cands"]]]
                             for d in rec["diagnostics"]["windows"]]}


def cthc_key(fr):
    """最佳帧排序键：先「正好 2 手」，再两只手 21 点强点总数、最低强点数、框分之和。"""
    strong = sorted((h["kps_strong"] for h in fr["hands"]), reverse=True)
    top2 = strong[:2]
    return (int(len(fr["hands"]) == 2), sum(top2), min(top2) if len(top2) == 2 else 0,
            round(sum(h["det_score"] for h in fr["hands"][:2]), 4))


def cthc_cam_open(cv2mod, index, timeout_s=CTHC_OPEN_TIMEOUT_S):
    """daemon 线程 + 预算打开（驱动层会真卡到分钟级）：Windows 先 DSHOW，再默认后端。"""
    box = {}

    def _worker():
        cap = None
        try:
            dshow = getattr(cv2mod, "CAP_DSHOW", None)
            cap = (cv2mod.VideoCapture(int(index), dshow) if dshow is not None
                   else cv2mod.VideoCapture(int(index)))
            if not cap.isOpened():
                cap.release()
                cap = cv2mod.VideoCapture(int(index))
            if not cap.isOpened():
                cap.release()
                box["why"] = "OpenCV 报告未打开（index=%d）" % int(index)
                return
            frame, info = cam_mod.cams_apply_resolution(cv2mod, cap)
            if frame is None:
                cap.release()
                box["why"] = "已打开但读不到首帧"
                return
            box["cap"], box["info"] = cap, info
        except Exception as exc:                        # noqa: BLE001 - 驱动异常一律按打开失败
            box["why"] = "%s: %s" % (type(exc).__name__, exc)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    worker.join(max(1.0, float(timeout_s)))
    if worker.is_alive():
        return None, "打开超时（%.0fs 内驱动层无响应，摄像头可能被其它程序占用）" % timeout_s, {}
    if box.get("cap") is None:
        return None, box.get("why") or "未知失败", box.get("info") or {}
    return box["cap"], None, box.get("info") or {}


def cthc_show(frame, note=None):
    """刷新预览窗并吃掉按键；返回 True 表示用户按了 Q / ESC。"""
    if note:
        cthc_text(frame, [(12, 12, note, CTHC_WARN_BGR)])
    cv2.imshow(CTHC_WINDOW, frame)
    return (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27)


def cthc_finish(res, err=None, code=0):
    """打印末行 JSON 并返回退出码（摄像头打不开一律非零）。"""
    if err:
        res["notes"].append(err)
        print("错误：" + err, file=sys.stderr, flush=True)
    print(json.dumps(res, ensure_ascii=True), flush=True)
    return code


def cthc_count(values):
    """计数器：任意可哈希值的出现次数（按键名字典序返回，便于两次运行对比）。"""
    out = {}
    for v in values:
        key = str(v)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def cthc_windows_used(frames):
    """各窗口命中分布：run 次数（跑过几帧）与贡献的手数（最终被接受的手来自哪个窗口）。"""
    ran, hands = {}, {}
    for fr in frames:
        for name in fr.get("windows_run") or []:
            ran[name] = ran.get(name, 0) + 1
        for name, n in (fr.get("windows_used") or {}).items():
            hands[name] = hands.get(name, 0) + int(n)
    return {"framesRan": dict(sorted(ran.items())), "handsFrom": dict(sorted(hands.items()))}


def cthc_drop_reasons(frames):
    """逐候选丢弃原因汇总（按原因前缀归类，真机跑完能直接看出卡在哪一步）。"""
    out = {}
    for fr in frames:
        for _window, cands in fr.get("cand_reasons") or []:
            for _score, _clip, accepted, reason in cands:
                if accepted:
                    continue
                key = (reason or "unknown").split("(")[0].split("：")[0].strip()[:40]
                out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1])[:12])


def cthc_run(res):
    """整个验证流程（摄像头/窗口/会话都只在这里出现）；末行 JSON 由 cthc_finish 统一打印。"""
    trt_register_dll()
    try:
        det, pose = hd2.Detector(), hd2.Pose()
    except Exception as exc:                             # noqa: BLE001 - 模型/DLL 缺失必须原文上抛
        return cthc_finish(res, "模型会话初始化失败：%s: %s" % (type(exc).__name__,
                                                               str(exc)[:300]), 1)
    thr, geom = di.gate_thresholds(), di.gate_config()
    res["detector"] = {"backend": det.backend,
                       "engine": os.path.relpath(hd2.DET_ENGINE, ROOT).replace("\\", "/")
                       if det.backend == "trt" else None,
                       "ortFallbackError": det.error}
    res["notes"].append("检测器：%s（%s）；检测阈值 det_score>=%.2f（hand_detect_two.DET_SCORE_THR 原样，"
                        "未改），21 点闸门 gate_verdict + kpsScoreMean>=%.2f"
                        % (det.backend,
                           os.path.relpath(hd2.DET_ENGINE, ROOT).replace("\\", "/")
                           if det.backend == "trt" else "onnxruntime CPU 回退",
                           hd2.DET_SCORE_THR, hd2.GATE_KPS_MEAN))
    res["notes"].append("每帧 hand_detect_two.run(windows=True)：窗口顺序 ①full 整帧 → ②left_half → "
                        "③right_half（半幅兜底）→ 凑满 2 只通过闸门的手立即停；"
                        "pose 按需（单窗口只取分数 top-%d，整帧上界 %d 次）；"
                        "det_ms 只含检测、pose_ms 只含 pose，均报中位数"
                        % (hd2.POSE_TRIES_PER_WINDOW, hd2.POSE_TRIES_PER_WINDOW * 3))
    res["notes"].append("预览窗与标注图都不做镜像；手性按原图叉积判定（与 py/app.py 一致）")

    cap, why, info = cthc_cam_open(cv2, CTHC_CAM_INDEX)
    if cap is None:
        return cthc_finish(res, "无法打开摄像头 index=%d：%s。请确认摄像头已插好、"
                                "没有被其它程序（会议软件/另一个预览窗）占用后重跑"
                           % (CTHC_CAM_INDEX, why), CTHC_EXIT_CAM_FAIL)
    print("摄像头已打开：index=%d" % CTHC_CAM_INDEX, flush=True)
    cam_mod.cams_report_resolution(info)
    frames, best, best_key = [], None, None
    try:
        f0 = cam_mod.cams_grab_frame(cv2, cap)
        if f0 is None:
            return cthc_finish(res, "摄像头已打开但读不到首帧（驱动给了空帧）", CTHC_EXIT_CAM_FAIL)
        hd2.run(det, pose, cv2.cvtColor(f0, cv2.COLOR_BGR2RGB), "warmup", thr, geom,
                windows=False)                            # 会话首次前向不计时

        print("请把两只手举到画面里（%d 秒倒计时）" % CTHC_COUNTDOWN_S, flush=True)
        t_end = time.perf_counter() + CTHC_COUNTDOWN_S
        while True:
            left = t_end - time.perf_counter()
            if left <= 0:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if cthc_show(frame, "请把两只手举到画面里：%d" % int(left + 0.999)):
                return cthc_finish(res, "用户在倒计时阶段按 Q 退出，未采集", 0)

        t0 = time.perf_counter()
        fails = 0
        while len(frames) < CTHC_MAX_FRAMES and (time.perf_counter() - t0) < CTHC_CAPTURE_S:
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails >= CTHC_READ_FAIL_MAX:
                    res["notes"].append("连续 %d 帧读取失败，采集提前结束" % fails)
                    break
                continue
            fails = 0
            idx = len(frames) + 1
            rec = hd2.run(det, pose, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "cam", thr, geom)
            fr = cthc_frame_record(rec, idx)
            frames.append(fr)
            left_s = max(0.0, CTHC_CAPTURE_S - (time.perf_counter() - t0))
            items = [(12, 12, "第 %d 帧 | 检出 %d 手 | 剩余 %.1fs | 按 Q 结束"
                      % (idx, len(fr["hands"]), left_s), CTHC_HUD_BGR),
                     (12, 36, "det %.1fms  total %.1fms" % (fr["det_ms"], fr["total_ms"]),
                      CTHC_WARN_BGR)]
            for hand in rec["handsFull"]:
                items += cthc_draw_hand(frame, hand)
            cthc_text(frame, items)
            print(json.dumps({"i": idx, "hands": len(fr["hands"]),
                              "scores": [h["det_score"] for h in fr["hands"]],
                              "kpsStrong": [h["kps_strong"] for h in fr["hands"]],
                              "windows": fr["windows_run"], "hitMode": fr["hit_mode"],
                              "det_ms": fr["det_ms"], "pose_ms": fr["pose_ms"],
                              "total_ms": fr["total_ms"]},
                             ensure_ascii=True), flush=True)
            key = cthc_key(fr)
            if best_key is None or key > best_key:
                best_key, best = key, (frame.copy(), fr)
            quit_early = cthc_show(frame)
            if quit_early:
                res["notes"].append("用户按 Q 提前结束采集（第 %d 帧）" % idx)
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    res["frames"] = len(frames)
    res["max_hands"] = max([len(f["hands"]) for f in frames], default=0)
    res["frames_with_2hands"] = sum(1 for f in frames if len(f["hands"]) == 2)
    if frames:
        res["det_ms_median"] = round(statistics.median(f["det_ms"] for f in frames), 3)
        res["pose_ms_median"] = round(statistics.median(f["pose_ms"] for f in frames), 3)
        res["total_ms_median"] = round(statistics.median(f["total_ms"] for f in frames), 3)
        res["windows_used"] = cthc_windows_used(frames)
        res["hit_mode_counts"] = cthc_count(f["hit_mode"] for f in frames)
        res["single_window_frames"] = res["hit_mode_counts"].get("full_only", 0)
        res["fallback_frames"] = res["hit_mode_counts"].get("half_fallback", 0)
        res["drop_reasons"] = cthc_drop_reasons(frames)
        try:
            with open(CTHC_REPORT, "w", encoding="utf-8") as fh:
                json.dump({"detector": res.get("detector"), "frames": frames,
                           "summary": {k: res.get(k) for k in
                                       ("frames", "frames_with_2hands", "det_ms_median",
                                        "pose_ms_median", "total_ms_median", "windows_used",
                                        "hit_mode_counts", "drop_reasons")}},
                          fh, ensure_ascii=False, indent=1)
            res["report"] = CTHC_REPORT_REL
        except OSError as exc:
            res["notes"].append("逐帧诊断写盘失败：%s" % exc)
    if best is not None:
        shot, bfr = best
        os.makedirs(os.path.dirname(CTHC_SHOT), exist_ok=True)
        if cv2.imwrite(CTHC_SHOT, shot):
            res["saved_image"] = CTHC_SHOT_REL
        else:
            res["notes"].append("标注图写入失败（cv2.imwrite 返回 False）：" + CTHC_SHOT_REL)
        res["hands_best"] = [{"bbox": h["bbox"], "det_score": h["det_score"],
                              "handedness": {"label": h["handedness"],
                                             "confidence": h["handedness_conf"]},
                              "kps_valid": {"strong21": h["kps_valid"],
                                            "strong": h["kps_strong"],
                                            "mean": h["kps_mean"]}}
                             for h in bfr["hands"]]
        perfect = (len(bfr["hands"]) == 2
                   and all(h["kps_valid"] for h in bfr["hands"]))
        res["notes"].append(("最佳帧（第 %d 帧）为 2 手且两只 21 点全强点" % bfr["i"]) if perfect else
                            ("最佳帧（第 %d 帧）不是「2 手 + 两只 21 点全强点」，按强点总数取当前最优："
                             "最佳帧手数 %d、强点 %s" % (bfr["i"], len(bfr["hands"]),
                                                    [h["kps_strong"] for h in bfr["hands"]])))
    res["ok"] = bool(frames and res["frames_with_2hands"] > 0 and res["saved_image"])
    print("已保存标注图 %s；检出 2 手的帧 %d/%d"
          % (res["saved_image"] or "（未保存）", res["frames_with_2hands"], len(frames)), flush=True)
    return cthc_finish(res, None, 0 if res["ok"] else 1)


if __name__ == "__main__":
    RES = {"ok": False, "frames": 0, "max_hands": 0, "frames_with_2hands": 0,
           "det_ms_median": None, "pose_ms_median": None, "total_ms_median": None,
           "windows_used": None, "hit_mode_counts": None, "single_window_frames": 0,
           "fallback_frames": 0, "drop_reasons": None, "report": None,
           "hands_best": [], "saved_image": None, "notes": []}
    try:
        CODE = cthc_run(RES)
    except KeyboardInterrupt:
        CODE = cthc_finish(RES, "用户 Ctrl+C 中断", 0)
    except BaseException as _exc:                        # noqa: BLE001 - 末行 JSON 保底一定要打
        import traceback
        print(traceback.format_exc()[-1200:], file=sys.stderr, flush=True)
        CODE = cthc_finish(RES, "%s: %s" % (type(_exc).__name__, str(_exc)[:300]), 1)
    sys.exit(CODE)
