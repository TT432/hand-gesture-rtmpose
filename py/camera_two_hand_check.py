"""给用户手动跑的双手摄像头验证：开 index 0 → 3 秒倒计时 → 采 ~5 秒（≤60 帧）→ 带标注预览窗口。

两种模式（CTHC_MODE_ENV 环境变量选，默认 track）：
  track（默认）= py/hand_track_two.py 的 Track-by-Pose 主路径：每个 track 逐帧 pose 更新，检测器四档触发
                  （启动期 0 track 时**每帧**都跑 / 有效 track<2 且冷却 3 帧 / 定期 ≥15 帧 / 某 track 连续
                  miss 刚到 3 帧），prune 阈值 30 帧（MISS_KILL，= ByteTrack track_buffer）、丢失期由 8 维
                  恒速 KF 把速度外推成先验框继续 pose，并在先验框 ×3.0 的局部区域跑一次救援检测；检测准入
                  面积下限 0.0008、最长边 ≥ 画面短边 4%（面积与边长同时越界才拒，两条各自命中次数分别记进
                  pregate.side / pregate.area）、spawn 分数阈值 0.05（已有 2 个有效 track 时仍用 0.07），
                  新候选裁剪外扩 1.6（track 更新仍 1.25）、候选按面积降序取前 12 个验证、全帧 pose 上限 8；
                  接受前后各做一次同手重复框抑制（IoU ≥ 0.30 或小框被大框包含 ≥ 0.80 判为同一只手，再按可信度
                  裁决留谁：htt_dedupe 的可信度序 gate > kps > det > area，面积只在四条判据全平时兜底，不再
                  「只留面积大的」），跟踪阶段不做任何面积/宽高比过滤。
  detect      = 旧实现 py/hand_detect_two.py run(windows=True)：整帧 → 左右半幅兜底，单窗口按分数 top-2
                pose，留作对照。
21 点闸门两者完全一致（detect_image.gate_verdict + kpsScoreMean ≥ 0.30，分数/链长/指尖展开判据未改）；
检出分数准入两种模式不同：detect 模式 det_score ≥ 0.07，track 模式见上。摄像头打开复用 py/cams.py
的分辨率协商。
det_ms 只含检测、pose_ms 只含 pose，两者与 total_ms 都报中位数；另报 track_frames（检测器未触发、
只靠 pose 跟踪的帧数）、detect_frames（触发了检测器的帧数）、poses_per_frame_median（每帧 pose 次数中位数）。
track 模式还逐帧记 track_count(0/1/2)，末行 JSON 给 frames_track_count（按 track 数分桶的帧数）与
second_track_miss_reasons（存活 track <2 的帧按原因聚合：没跑检测器 / 检测器没框出第二只 / 检测到但
21 点闸门没过 / 同手重复框 / 槽位满 / pass 后被 prune），用于分辨第二只手到底是「没检测到」「检测到
但 pose 没过」还是「pass 后被 prune」。
逐帧窗口/候选/track 命中与丢弃原因写 .dev/two_hand_camera_report.json，末行 JSON 给汇总。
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
import hand_track_two as htt                            # noqa: E402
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
CTHC_MODE_DEFAULT = "track"
CTHC_MODES = ("track", "detect")
CTHC_MODE_ENV = "GESTURE_TWO_HAND_MODE"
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
                                          float(hand.get("det_score") or 0.0),
                                          int(hand.get("kpsStrong") or 0))
    return [(b[0], max(0, b[1] - 26), text, color)]


def cthc_mode(mode=None):
    """模式选择：显式参数 > 环境变量 GESTURE_TWO_HAND_MODE > 默认 track；非法值回落到默认并留痕。"""
    value = mode or os.environ.get(CTHC_MODE_ENV) or CTHC_MODE_DEFAULT
    value = str(value).strip().lower()
    return value if value in CTHC_MODES else CTHC_MODE_DEFAULT


def cthc_engine(mode, det, pose, thr, geom):
    """按模式给出逐帧函数：track 走有状态跟踪器（同一实例跨帧记住 track），detect 走旧窗口方案。

    track 模式带 reset()：warmup 帧会把首帧喂进有状态 tracker，陈旧 track 会被带进正式采集（倒计时
    结束后那个 track 仍是热身的），所以 warmup 之后清场。清场走 **HttTracker.reset() 原地复位**（只清
    track 表与计数器，复用已热身的 batch_pose）：旧版直接新建 HttTracker，批量子会话分支会重新反序列化
    一份动态引擎并再分配一份显存，热身的那份被丢掉且没 close()。
    只在 tracker 不提供 reset()（非本模块 tracker）时才回退到重建，且重建前显式 close() 旧的 batch_pose。
    """
    if mode == "track":
        box = {"tracker": htt.HttTracker(det, pose, thr, geom)}

        def frame(img, tag):
            return box["tracker"].frame(img, tag)

        def reset():
            cur = box["tracker"]
            reuse = getattr(cur, "reset", None)
            if callable(reuse):
                return reuse()
            old = getattr(cur, "batch_pose", None)         # 兜底：确需重建时先显式释放旧的批量子会话
            if old is not None:
                closer = getattr(old, "close", None)
                if callable(closer):
                    closer()
                else:
                    sess = getattr(old, "sess", None)
                    if callable(getattr(sess, "close", None)):
                        sess.close()
            box["tracker"] = htt.HttTracker(det, pose, thr, geom)
            return {"batchPoseReused": False, "rebuilt": True}

        def close():
            closer = getattr(box["tracker"], "close", None)
            if callable(closer):
                closer()

        return {"mode": mode, "frame": frame, "reset": reset, "close": close}
    return {"mode": mode, "frame": lambda img, tag: hd2.run(det, pose, img, tag, thr, geom),
            "reset": lambda: None, "close": lambda: None}



def cthc_release(engine, det, pose):
    """显式释放本模块拉起的会话（T8）：engine["close"]() + det/pose 的 sess.close()。

    track 模式的 engine["close"] 走 HttTracker.close()（动态引擎的批量子会话 + device buffer）；det/pose
    两个 TRT 会话各自持有一份反序列化后的引擎与显存。ORT 的 InferenceSession 没有 close()，所以只对存在
    且可调用的 close 下手；释放阶段任何异常都只记录不抛（不能把真正的退出码吃掉）。
    返回 {"engine": bool, "det": bool, "pose": bool, "errors": [str]}，供离线自检取证。
    """
    out = {"engine": False, "det": False, "pose": False, "errors": []}
    closer = (engine or {}).get("close") if isinstance(engine, dict) else None
    if callable(closer):
        try:
            closer()
            out["engine"] = True
        except Exception as exc:                          # noqa: BLE001 - 释放失败只记录
            out["errors"].append("engine.close: %s: %s" % (type(exc).__name__, str(exc)[:200]))
    for name, obj in (("det", det), ("pose", pose)):
        fn = getattr(getattr(obj, "sess", None), "close", None)
        if not callable(fn):
            continue                                      # ORT 会话没有 close()：跳过，不算失败
        try:
            fn()
            out[name] = True
        except Exception as exc:                          # noqa: BLE001
            out["errors"].append("%s.sess.close: %s: %s" % (name, type(exc).__name__,
                                                            str(exc)[:200]))
    return out


def cthc_frame_record(rec, idx):
    """一帧的紧凑记录（含每手 21 点有效性 + 窗口命中分布），供统计与最佳帧挑选用。

    用 rec["handsFull"]：run()/Tracker.frame() 里 rec["hands"] 是裁剪视图（没有 kps21 / accepted），
    handsFull 才是全量手。diagnostics.windows 在两种模式下都带 poses，但这里仍逐键 .get(..., 0) 兜底：
    dict.get(k, default) 的 default 会被**立即求值**，把窗口求和写进 get 第二参 = 缺 poses 键即崩（真机 P0）。
    """
    diag = rec.get("diagnostics") or {}
    windows = diag.get("windows") or []
    hands = []
    for hh in rec.get("handsFull") or []:
        hd = hh.get("handedness") or {}
        strong = int(hh.get("kpsStrong") or 0)
        hands.append({"bbox": hh.get("bbox"), "det_score": hh.get("det_score"),
                      "handedness": hd.get("label"), "handedness_conf": hd.get("confidence"),
                      "kps_strong": strong, "kps_valid": strong == 21,
                      "kps_mean": hh.get("kpsScoreMean"), "window": hh.get("window"),
                      "clipped": hh.get("clipped")})
    # diagnostics 契约：两种模式都提供 tracks / pruned（detect 模式为同形的空列表），这里仍用 .get()
    # 防御，避免旧版 rec 或未来字段调整时首帧就 KeyError。
    tracks = diag.get("tracks") or []
    pruned = diag.get("pruned") or []
    if "posesUsed" in rec and rec["posesUsed"] is not None:
        poses = int(rec["posesUsed"])
    else:                                                # 回退口径：窗口求和，缺 poses 键按 0 计
        poses = sum(int(d.get("poses") or 0) for d in windows)
    return {"i": idx, "hands": hands, "det_ms": rec.get("det_ms"), "pose_ms": rec.get("pose_ms"),
            "total_ms": rec.get("total_ms"), "windows_run": rec.get("windowsPasses") or [],
            "windows_used": rec.get("windows_used") or {}, "hit_mode": rec.get("hitMode"),
            "detect_ran": bool(rec.get("detectRan", bool(rec.get("windowsPasses")))),
            "poses": poses,
            "track_count": rec.get("trackCount"),
            "second_miss_reason": rec.get("secondTrackMissReason"),
            "track_misses": [[t.get("id"), t.get("misses")] for t in tracks],
            "pruned": [p.get("id") for p in pruned],
            "stop_reason": rec.get("stopReason"),
            "cand_reasons": [[d.get("window"),
                              [[round(float(c.get("score") or 0.0), 4),
                                "".join(c.get("clipped") or ""),
                                (c.get("verified") or {}).get("accepted"),
                                (c.get("dropReason") or "")[:60]] for c in (d.get("cands") or [])]]
                             for d in windows]}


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


def cthc_notes(mode, backend):
    """两种模式的阈值/机制说明行（抽成函数，离线 smoke 可以不打摄像头就验字符串与阈值口径一致）。"""
    notes = ["模式：%s（%s）；检测器 %s；准入口径 track det_score>=%.2f（已有 %d 个有效 track 时 %.2f）"
             "/ detect det_score>=%.2f；track 面积下限 %.4f；21 点闸门 gate_verdict + kpsScoreMean>=%.2f"
             % (mode,
                "Track-by-Pose 主路径 + Detect-on-Demand" if mode == "track"
                else "旧窗口方案（整帧 + 左右半幅兜底，留作对照）",
                backend,
                htt.SPAWN_SCORE_THR, htt.MAX_TRACKS, htt.FULL_SCORE_THR, hd2.DET_SCORE_THR,
                htt.PREGATE_MIN_AREA, hd2.GATE_KPS_MEAN)]
    if mode == "track":
        notes.append("每帧 hand_track_two.HttTracker.frame()：%d 个 track 各做一次 pose（bbox 外扩 "
                     "%.2f 裁剪 → 21 点闸门，过闸即更新，不跑检测器）；检测器四档触发：启动期 0 track "
                     "时每帧检测（不受冷却/定期限制）/ 有效 track<2 且冷却 ≥%d 帧 / 定期 ≥%d 帧 / "
                     "某 track 连续 miss 刚到 %d 帧；prune 阈值 %d 帧（MISS_KILL），丢失期用 8 维恒速 KF 把"
                     "速度外推成先验框继续 pose，并在先验框 ×%.1f 的局部区域做救援检测（每 lost track 至多 "
                     "%d 次 pose，不占普通候选配额）；新候选裁剪外扩 %.1f（track 更新 %.2f）；候选面积降序前 "
                     "%d + 全帧 pose 上限 %d；同手重复框按可信度裁决（htt_dedupe 序 gate > kps > det > area："
                     "先比闸门档（含 track 的连续命中 hits），再比 kpsScoreMean、det 分，面积只在四条判据全平"
                     "时兜底；同手判据 IoU>=%.2f 或小框被包含>=%.2f）；"
                     "det_ms 只含检测、pose_ms 只含 pose，均报中位数"
                     % (htt.MAX_TRACKS, htt.TRACK_PAD, htt.DET_COOLDOWN, htt.DET_PERIOD,
                        htt.MISS_DETECT, htt.MISS_KILL, htt.RELOCALIZE_PAD, htt.RESCUE_POSE_RESERVE,
                        htt.CAND_PAD, htt.TRACK_PAD,
                        htt.CAND_VERIFY_MAX, htt.POSE_CAP_FRAME,
                        htt.IOU_DEDUPE, htt.CONTAIN_DEDUPE))
    else:
        notes.append("每帧 hand_detect_two.run(windows=True)：窗口顺序 ①full 整帧 → ②left_half → "
                     "③right_half（半幅兜底）→ 凑满 2 只通过闸门的手立即停；"
                     "pose 按需（单窗口只取分数 top-%d，整帧上界 %d 次）；"
                     "det_ms 只含检测、pose_ms 只含 pose，均报中位数"
                     % (hd2.POSE_TRIES_PER_WINDOW, hd2.POSE_TRIES_PER_WINDOW * 3))
    return notes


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


def cthc_track_counts(frames):
    """frames_track_count：按存活 track 数（0/1/2）分桶的帧数；detect 模式没有 track_count 时返回空表。"""
    out = {}
    for fr in frames:
        n = fr.get("track_count")
        if n is None:
            continue
        out[str(n)] = out.get(str(n), 0) + 1
    return dict(sorted(out.items()))


def cthc_second_miss_reasons(frames):
    """second_track_miss_reasons：存活 track <2 的帧按原因聚合（第二只手为什么不在）。"""
    vals = [fr["second_miss_reason"] for fr in frames if fr.get("second_miss_reason")]
    return dict(sorted(cthc_count(vals).items(), key=lambda kv: -kv[1]))


def cthc_run(res, mode=None):
    """整个验证流程（摄像头/窗口/会话都只在这里出现）；末行 JSON 由 cthc_finish 统一打印。"""
    trt_register_dll()
    mode = cthc_mode(mode)
    res["mode"] = mode
    try:
        det, pose = hd2.Detector(), hd2.Pose()
    except Exception as exc:                             # noqa: BLE001 - 模型/DLL 缺失必须原文上抛
        return cthc_finish(res, "模型会话初始化失败：%s: %s" % (type(exc).__name__,
                                                               str(exc)[:300]), 1)
    thr, geom = di.gate_thresholds(), di.gate_config()
    engine = cthc_engine(mode, det, pose, thr, geom)
    res["detector"] = {"backend": det.backend,
                       "engine": os.path.relpath(hd2.DET_ENGINE, ROOT).replace("\\", "/")
                       if det.backend == "trt" else None,
                       "ortFallbackError": det.error}
    res["notes"].extend(cthc_notes(mode, det.backend))
    res["notes"].append("预览窗与标注图都不做镜像；手性按原图叉积判定（与 py/app.py 一致）")

    cap, frames, best, best_key = None, [], None, None
    try:
        cap, why, info = cthc_cam_open(cv2, CTHC_CAM_INDEX)
        if cap is None:
            return cthc_finish(res, "无法打开摄像头 index=%d：%s。请确认摄像头已插好、"
                                    "没有被其它程序（会议软件/另一个预览窗）占用后重跑"
                               % (CTHC_CAM_INDEX, why), CTHC_EXIT_CAM_FAIL)
        print("摄像头已打开：index=%d" % CTHC_CAM_INDEX, flush=True)
        cam_mod.cams_report_resolution(info)
        f0 = cam_mod.cams_grab_frame(cv2, cap)
        if f0 is None:
            return cthc_finish(res, "摄像头已打开但读不到首帧（驱动给了空帧）", CTHC_EXIT_CAM_FAIL)
        engine["frame"](cv2.cvtColor(f0, cv2.COLOR_BGR2RGB), "warmup")   # 会话首次前向不计时
        if mode == "track":
            engine["reset"]()                     # 热身帧的 track 不许带进正式采集
            res["notes"].append("warmup 后原地复位 HttTracker：track 与计数器清零，批量子会话复用（不重新分配显存）")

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
            rec = engine["frame"](cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "cam")
            fr = cthc_frame_record(rec, idx)
            frames.append(fr)
            left_s = max(0.0, CTHC_CAPTURE_S - (time.perf_counter() - t0))
            items = [(12, 12, "第 %d 帧 | 检出 %d 手 | 剩余 %.1fs | 按 Q 结束"
                      % (idx, len(fr["hands"]), left_s), CTHC_HUD_BGR),
                     (12, 36, "%s | det %.1fms  pose×%d  total %.1fms"
                      % (fr["hit_mode"], fr["det_ms"], fr["poses"], fr["total_ms"]),
                      CTHC_WARN_BGR)]
            for hand in rec["handsFull"]:
                items += cthc_draw_hand(frame, hand)
            cthc_text(frame, items)
            print(json.dumps({"i": idx, "hands": len(fr["hands"]),
                              "scores": [h["det_score"] for h in fr["hands"]],
                              "kpsStrong": [h["kps_strong"] for h in fr["hands"]],
                              "windows": fr["windows_run"], "hitMode": fr["hit_mode"],
                              "detectRan": fr["detect_ran"], "poses": fr["poses"],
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
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        rel = cthc_release(engine, det, pose)         # 显式释放 TRT 会话/批量子会话（不靠 GC 收显存）
        if rel["errors"]:
            res["notes"].append("会话释放告警：" + "; ".join(rel["errors"]))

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
        res["track_frames"] = sum(0 if f["detect_ran"] else 1 for f in frames)
        res["detect_frames"] = sum(1 for f in frames if f["detect_ran"])
        res["poses_per_frame_median"] = round(statistics.median(f["poses"] for f in frames), 3)
        res["drop_reasons"] = cthc_drop_reasons(frames)
        res["frames_track_count"] = cthc_track_counts(frames)
        if res["frames_track_count"]:
            res["second_track_miss_reasons"] = cthc_second_miss_reasons(frames)
        try:
            os.makedirs(os.path.dirname(CTHC_REPORT), exist_ok=True)   # .dev/ 未入库，克隆后可能不存在
            with open(CTHC_REPORT, "w", encoding="utf-8") as fh:
                json.dump({"mode": mode, "detector": res.get("detector"), "frames": frames,
                           "summary": {k: res.get(k) for k in
                                       ("mode", "frames", "frames_with_2hands", "det_ms_median",
                                        "pose_ms_median", "total_ms_median", "windows_used",
                                        "hit_mode_counts", "track_frames", "detect_frames",
                                        "poses_per_frame_median", "drop_reasons",
                                        "frames_track_count", "second_track_miss_reasons")}},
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
    print("已保存标注图 %s；检出 2 手的帧 %d/%d（模式 %s：只靠 pose 跟踪 %d 帧、触发检测器 %d 帧、"
          "每帧 pose 中位 %.1f 次；track 数分桶 %s、第二只手缺席原因 %s）"
          % (res["saved_image"] or "（未保存）", res["frames_with_2hands"], len(frames), mode,
             res["track_frames"], res["detect_frames"], res["poses_per_frame_median"] or 0.0,
             res.get("frames_track_count") or "（不适用）",
             res.get("second_track_miss_reasons") or "（无）"), flush=True)
    return cthc_finish(res, None, 0 if res["ok"] else 1)


if __name__ == "__main__":
    RES = {"ok": False, "mode": None, "frames": 0, "max_hands": 0, "frames_with_2hands": 0,
           "det_ms_median": None, "pose_ms_median": None, "total_ms_median": None,
           "windows_used": None, "hit_mode_counts": None, "single_window_frames": 0,
           "fallback_frames": 0, "track_frames": 0, "detect_frames": 0,
           "poses_per_frame_median": None, "drop_reasons": None, "report": None,
           "frames_track_count": None, "second_track_miss_reasons": None,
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
