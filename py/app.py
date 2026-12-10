"""手势识别 Demo 主程序：camera 窗口模式 / offline_image 无显示设备自证模式。

每帧：HandTracker 检测 → handedness 手性 → FoldClassifier 五指折叠 →
63 维特征压入 RollingMatcher → 同手性模板匹配。异常写 stderr 并非 0 退出。
"""
import collections
import json
import os
import queue
import statistics
import sys
import threading
import time
import traceback

import numpy as np

PY_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PY_DIR)

import cams as cam_mod  # noqa: E402
import detect_image as di  # noqa: E402
from fold import (FINGERS, FOUR, FoldClassifier, finger_metrics,  # noqa: E402
                  fold_conf_min, fold_default_open_ref, fold_score_array)
from handedness import hn_compute_handedness  # noqa: E402
from match import frame_feature, match_num, rolling_matcher, template_from  # noqa: E402
from track import TRK_BACKENDS, HandTracker  # noqa: E402
import templates as tpl_store  # noqa: E402

ROOT = os.path.dirname(PY_DIR)
CONFIG_DEFAULT = "py/config.json"
DEFAULT_CONFIG = {
    "mode": "offline_image",
    "backend": "cpu",
    "camera_index": 0,
    "camera_scan_max": 6,
    "camera_select_on_start": False,
    "offline_image": "tests/fixtures/hand.png",
    "record_seconds": 2.0,
    "sample_hz": 30,
    "min_match_score": 0.72,
    "show_window": True,
    "calibrate_on_start": True,
    "open_timeout_s": 5,
    "probe_frames": 45,
    "detect_min_score": 0.5,
    "kps_min_score": 0.35,
    "min_area_ratio": 0.005,
    "max_area_ratio": 0.6,
    "min_tip_spread": 0.45,
    "weak_min_score": 0.3,
    "finger_kps_min": 0.35,
    "flip_tta": True,        # 离线图片模式：始终按这个来（默认开 TTA）
    "flip_tta_video": True,  # 实时路径起始值；稳态检测 >30ms 会自动关掉（只留单次推理）
}
CAMERA_EXIT_CODE = 3
CAMERA_OPEN_RETRY = 3
CAMERA_READ_FAIL_MAX = 30
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CALIB_FRAMES = 30
CALIB_TIMEOUT_MS = 8000.0
OPEN_ANGLE_MAX = 35.0
OFFLINE_FRAMES = 30
OFFLINE_STEP_MS = 33
PROBE_FRAMES_DEFAULT = 45
PROBE_FRAMES_MAX = 300
REALTIME_TTA_OFF_MS = 30.0   # 稳态检测耗时 tDetect 超过它就关 flip TTA（CPU 带 TTA 约 25ms，不误触发）
REALTIME_TTA_WARMUP = 8      # 前 8 帧含冷启/标定，不参与判定
REALTIME_TTA_WINDOW = 10     # 稳态取最近 10 帧的中位数
STEPS_MAX = 64               # 实时路径「检测耗时 tDetect」的定长历史（只喂 app_tta_guard）
APP_MATCH_EVERY_N = 2        # DTW 匹配最多每 N 帧一次，其余帧沿用上次匹配结果
APP_REC_NAME_TIMEOUT_MS = 30000.0
APP_REC_NAME_PROMPT = "终端输入模板名，回车确认，空值取消"
RECORD_HANDEDNESS_HINT = "手性未定，请手掌朝向摄像头后再按 R"
PROBE_SHOT = "_shots/camera-probe.png"
PROBE_SHOTS = ("_shots/selfprobe-0.png", "_shots/selfprobe-1.png", "_shots/selfprobe-2.png")
PROBE_LOG = "_shots/selfprobe.log"
WINDOW_TITLE = "手势识别 Demo"
WINDOW_MS = 3000
FINGER_ZH = {"thumb": "拇指", "index": "食指", "middle": "中指",
             "ring": "无名指", "pinky": "小指"}
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))


def app_path(rel):
    """相对路径按项目根解析（不依赖 cwd）。"""
    raw = str(rel)
    return raw if os.path.isabs(raw) else os.path.join(ROOT, raw)


def app_load_config(path=CONFIG_DEFAULT):
    target = app_path(path)
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        return cfg
    if not isinstance(raw, dict):
        raise ValueError("config.json 顶层必须是对象: " + target)
    cfg.update({k: v for k, v in raw.items() if k in DEFAULT_CONFIG})
    return cfg


def app_gate_overrides(cfg):
    """从 cfg 取四项几何/弱手阈值（显式透传给 gate，不让 gate 回读 config.json）。"""
    return {key: float(cfg.get(key, DEFAULT_CONFIG[key])) for key in di.GATE_GEOM_KEYS}


def app_load_image_bgr(path):
    from PIL import Image

    target = app_path(path)
    if not os.path.isfile(target):
        raise FileNotFoundError("离线图片不存在: " + target)
    with Image.open(target) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    if rgb.size == 0:
        raise RuntimeError("离线图片解码失败: " + target)
    return np.ascontiguousarray(rgb[:, :, ::-1])


class DemoApp:
    """一帧流水线的状态机：标定 + 检测 + 手性 + 折叠 + 特征滚动 + 匹配。"""

    def __init__(self, cfg):
        self.cfg = cfg
        # 阈值一律显式来自 cfg：gate 四项几何/弱手、逐指置信（fold）都走覆盖，不回读 config.json
        self.gate_overrides = app_gate_overrides(cfg)
        self.gate_geom = di.gate_config(overrides=self.gate_overrides)
        di.gate_overrides_set(self.gate_overrides)   # track.py 内部 gate_verdict() 的调用点跟着走
        self.gate_thresholds = {"detect_min_score": float(cfg["detect_min_score"]),
                                "kps_min_score": float(cfg["kps_min_score"])}
        self.fold_conf_min = fold_conf_min(overrides=cfg["finger_kps_min"])
        self.tracker = HandTracker(min_score=cfg["detect_min_score"],
                                   kps_min=cfg["kps_min_score"],
                                   backend=str(cfg.get("backend") or "cpu"))
        self.clf = FoldClassifier(conf_min=self.fold_conf_min)
        self.templates = tpl_store.load()
        self.matcher = rolling_matcher(window_ms=WINDOW_MS,
                                       min_score=match_num(cfg["min_match_score"], 0.72))
        self.calib_frames = []
        self.calib_state = "标定中" if cfg["calibrate_on_start"] else "默认判据"
        self.calib_deadline = None
        self.calib_done = not cfg["calibrate_on_start"]
        self.last_push_ms = -1e9
        self.push_interval = 1000.0 / max(1.0, float(cfg["sample_hz"]))
        self.frame_i = 0        # 帧序号：DTW 降频用（每 APP_MATCH_EVERY_N 帧才真算一次）
        self.last_match = None  # 末次真算出来的匹配结果（降频帧沿用）
        # 实时路径用 flip_tta_video，离线图片模式仍用 flip_tta；实时路径稳态过慢时会在循环里自动关掉
        video = str(cfg.get("mode")) in ("camera", "camera_probe")
        tta = cfg.get("flip_tta_video" if video else "flip_tta")
        if tta is not None:
            self.tracker.flip_tta = bool(tta)

    def calib_tick(self, kps, wall_ms, weak=False, kps_score=None):
        """疑似张开手连续 30 帧 → calibrate()。

        采样条件（全部满足才进样本，否则清空已攒样本）：四指 angle_ext 均 < 35°、
        本帧不是弱手（weak）、21 点置信度均值 ≥ finger_kps_min、拇指未判折叠。
        后两项防止「掌心朝侧、拇指内收、关键点塌缩」的帧混进张开手参考。
        """
        if self.calib_done:
            return
        if self.calib_deadline is None:
            self.calib_deadline = wall_ms + CALIB_TIMEOUT_MS
        if wall_ms > self.calib_deadline:
            self.calib_done = True
            self.calib_state = "使用默认判据"
            print("使用默认判据", flush=True)
            return
        if kps is None or weak:
            self.calib_frames = []
            return
        scores = fold_score_array(kps_score)
        if sum(scores) / len(scores) < float(self.clf.conf_min):
            self.calib_frames = []
            return
        metrics = finger_metrics(kps)
        if not all(float(metrics[name]["angle_ext"]) < OPEN_ANGLE_MAX for name in FOUR):
            self.calib_frames = []
            return
        thumb = self.clf.states(kps, kps_score=kps_score)["thumb"]
        if thumb["folded"]:   # 拇指内收 ≠ 张开手：沿用 fold.py 的三 cue 判据，不加新阈值
            self.calib_frames = []
            return
        self.calib_frames.append(np.array(kps, dtype=np.float32, copy=True))
        if len(self.calib_frames) >= CALIB_FRAMES:
            ok = self.clf.calibrate(self.calib_frames)
            self.calib_done = True
            self.calib_state = "标定完成" if ok else "使用默认判据"
            print(self.calib_state, flush=True)

    def step(self, frame_bgr, t_ms, wall_ms, timing=None):
        """单帧：返回 hands/kps/handedness/states/folds/folded/match/dropped，不打印。

        timing 传入 dict 时写入 "tDetect"（检测+flip TTA 的耗时，ms）；其余片段由调用方计时。
        DTW 匹配最多每 APP_MATCH_EVERY_N 帧算一次，其余帧沿用 self.last_match。
        """
        t_det0 = time.perf_counter()
        hands = self.tracker.detect(frame_bgr)
        if timing is not None:
            timing["tDetect"] = (time.perf_counter() - t_det0) * 1000.0
        dropped = int(self.tracker.dropped)
        if not hands:
            self.matcher.reset()
            self.last_match = None
            self.calib_tick(None, wall_ms)
            return {"hands": 0, "kps": None, "handedness": "unknown", "states": None,
                    "folds": None, "folded": None, "match": None, "dropped": dropped,
                    "weak": False, "path": self.tracker.last_path}
        kps = hands[0]["kps"]
        kps_score = hands[0].get("kpsScore")
        weak = bool(hands[0].get("weak"))
        self.calib_tick(kps, wall_ms, weak=weak, kps_score=kps_score)
        hn = hn_compute_handedness(kps)
        label = hn["label"]
        states = self.clf.states(kps, kps_score=kps_score)
        if weak:   # 弱手：几何合格但分数不足，折叠判定降级为「不确定」（不改判据本身）
            for name in FINGERS:
                states[name]["certain"] = False
        folds = {name: states[name]["curl"] for name in FINGERS}
        folded = [states[name]["folded"] for name in FINGERS]
        if t_ms - self.last_push_ms >= self.push_interval:
            self.matcher.push(frame_feature(kps), t_ms)
            self.last_push_ms = t_ms
        self.frame_i += 1
        if (self.frame_i - 1) % max(1, int(APP_MATCH_EVERY_N)) == 0:
            hit = self.matcher.match(self.templates, label, t_ms)
            self.last_match = ({"name": hit["template"]["name"], "score": round(hit["score"], 4)}
                               if hit else None)
        match = self.last_match
        return {"hands": 1, "kps": kps, "handedness": label, "states": states,
                "folds": folds, "folded": folded, "match": match, "dropped": dropped,
                "weak": weak, "path": self.tracker.last_path}

    def add_template(self, name, label, frames, duration_ms):
        tpl = template_from(name, label, frames, duration_ms)
        self.templates.append(tpl)
        try:
            path = tpl_store.save(self.templates)
        except OSError:
            self.templates.pop()   # 落盘失败：撤掉刚 append 的那条，内存与磁盘保持一致
            raise
        self.matcher.reset()
        self.last_match = None
        return path, tpl

    def drop_last_template(self):
        if not self.templates:
            return None
        gone = self.templates.pop()
        tpl_store.save(self.templates)
        self.matcher.reset()
        self.last_match = None
        return gone


def app_record_line(i, res):
    cert = ({name: bool(res["states"][name]["certain"]) for name in FINGERS}
            if res["states"] else None)
    return json.dumps({"i": i, "hands": res["hands"], "handedness": res["handedness"],
                       "folds": res["folds"], "folded": res["folded"],
                       "certain": cert, "match": res["match"]}, ensure_ascii=False)


def app_run_offline(app):
    """不动摄像头、不建窗口：连读 30 帧，每帧一行 JSON，末行汇总。"""
    frame = app_load_image_bgr(app.cfg["offline_image"])
    t0 = time.perf_counter()
    wall_ms = 0.0
    times = []
    labels = {}
    last = None
    paths = {}
    for i in range(OFFLINE_FRAMES):
        t_ms = i * OFFLINE_STEP_MS
        wall_ms += OFFLINE_STEP_MS
        t1 = time.perf_counter()
        res = app.step(frame, t_ms, wall_ms)
        times.append((time.perf_counter() - t1) * 1000.0)
        labels[res["handedness"]] = labels.get(res["handedness"], 0) + 1
        paths[res.get("path")] = paths.get(res.get("path"), 0) + 1
        last = res
        print(app_record_line(i, res), flush=True)
    if not app.calib_done:
        app.calib_done = True
        app.calib_state = "使用默认判据"
        print("使用默认判据", flush=True)
    avg = sum(times) / len(times) if times else 0.0
    summary = {"summary": True, "mode": "offline_image", "frames": OFFLINE_FRAMES,
               "avgMs": round(avg, 2), "fps": round(1000.0 / avg, 1) if avg > 0 else 0.0,
               "handsFrames": labels.get("right", 0) + labels.get("left", 0),
               "handedness": labels, "foldedLast": last["folded"] if last else None,
               "match": last["match"] if last else None,
               "calibration": app.calib_state, "templates": len(app.templates),
               "paths": paths, "model": os.path.basename(app.tracker.model_path),
               "providers": app.tracker.providers,
               "totalMs": round((time.perf_counter() - t0) * 1000.0, 1)}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


_FONTS = {}


def app_font(size=18):
    from PIL import ImageFont

    if size in _FONTS:
        return _FONTS[size]
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.isfile(path):
            try:
                _FONTS[size] = ImageFont.truetype(path, size)
                return _FONTS[size]
            except OSError:
                continue
    _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def app_draw(frame_bgr, res, info):
    """骨架 + 五指（中文名/折叠状态/curl）+ 手性 + 匹配 + FPS + 标定状态（+ 摄像头行）。"""
    import cv2
    from PIL import Image, ImageDraw

    if res["kps"] is not None:
        kps = res["kps"]
        for a, b in BONES:
            cv2.line(frame_bgr, (int(kps[a][0]), int(kps[a][1])),
                     (int(kps[b][0]), int(kps[b][1])), (0, 200, 255), 2)
        for k in range(kps.shape[0]):
            cv2.circle(frame_bgr, (int(kps[k][0]), int(kps[k][1])), 3, (0, 80, 255), -1)

    items = []
    y = 8
    if info.get("cam"):   # 左上角多一行 CAM <index> <W>x<H>，其余行整体下移一行
        items.append((8, y, str(info["cam"]), (0, 220, 255)))
        y += 22
    items.append((8, y, "FPS %.1f" % info["fps"], (0, 255, 0)))
    y += 22
    items.append((8, y, "标定: " + info["calib"], (0, 255, 255)))
    y += 22
    items.append((8, y, "左右手: " + info["handedness_zh"], (255, 255, 0)))
    y += 22
    if res["match"]:
        items.append((8, y, "匹配: %s (%.2f)" % (res["match"]["name"], res["match"]["score"]),
                      (0, 255, 0)))
    else:
        items.append((8, y, "匹配: -", (160, 160, 160)))
    fingers_y = y + 30
    if res["states"]:
        for row, name in enumerate(FINGERS):
            st = res["states"][name]
            if st["certain"]:
                text = "%s %s curl %.2f" % (FINGER_ZH[name], "折叠" if st["folded"] else "伸直",
                                           st["curl"])
                color = (0, 140, 255) if st["folded"] else (0, 255, 0)
            else:   # 关键点塌缩 / 未标定 / 弱手：给「不确定」，curl 加括号表示仅供参考
                text = "%s 不确定 curl (%.2f?)" % (FINGER_ZH[name], st["curl"])
                color = (0, 215, 255)
            items.append((8, fingers_y + row * 22, text, color))
    if info.get("record"):
        items.append((8, fingers_y + 5 * 22, info["record"], (0, 200, 255)))

    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    font = app_font(18)
    for (x, y, text, color) in items:
        draw.text((x, y), text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    frame_bgr[:, :, :] = np.asarray(img)[:, :, ::-1]


def app_camera_error(index, why="", hard=False):
    """统一的中文快速失败提示 + 退出码 3（不抛普通 Exception，避免被顶层改成 1）。"""
    msg = ("无法打开摄像头（index=%s）：请检查是否被其它程序占用或改用 config.json 的 camera_index"
           % index)
    if why:
        msg = msg + "｜" + why
    print(msg, file=sys.stderr, flush=True)
    if hard:
        os._exit(CAMERA_EXIT_CODE)
    raise SystemExit(CAMERA_EXIT_CODE)


def app_camera_raw_open(cv2, index):
    """单次真正的打开动作：Windows 优先 DSHOW，退回默认后端；首帧 read 不通即释放并失败。

    打开成功后统一走 cam_mod.cams_apply_resolution：请求 1280x720 + BUFFERSIZE=1、丢陈旧帧、
    按真实帧坐标回读生效分辨率（不达标再试一次 MJPG）。返回 (cap, None, info) / (None, why, {})。
    """
    cap = None
    try:
        dshow = getattr(cv2, "CAP_DSHOW", None)
        cap = (cv2.VideoCapture(index, dshow) if dshow is not None
               else cv2.VideoCapture(index))
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None, "OpenCV 报告未打开", {}
        frame, info = cam_mod.cams_apply_resolution(cv2, cap)
        if frame is not None:
            return cap, None, info
        cap.release()
        return None, "已打开但首帧读取失败", info
    except Exception as exc:  # noqa: BLE001 - 驱动/后端异常一律按打开失败处理
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
        return None, "%s: %s" % (type(exc).__name__, exc), {}


def app_camera_open_one(cv2, index, timeout_s):
    """在 timeout_s 预算内打开单个索引，并各用一个 read 结果确认。

    cv2 没有原生超时，而且驱动层调用会真的阻塞到分钟级（实测 VideoCapture 卡 120s 以上），
    所以显式丢弃的「打开失败→立即释放→最多重试 3 次」还不够：每次尝试都放进 daemon 线程，
    主线程到点就放弃本次尝试。返回 (cap, None, 是否卡死, 分辨率信息) 或 (None, 失败原因, 是否卡死, {})。
    """
    deadline = time.perf_counter() + max(0.5, float(timeout_s))
    why = "未尝试"
    stuck = False
    for _ in range(CAMERA_OPEN_RETRY):
        budget = deadline - time.perf_counter()
        if budget <= 0.1:
            break
        box = {}

        def _worker(box=box):
            box["cap"], box["why"], box["info"] = app_camera_raw_open(cv2, index)

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(budget)
        if worker.is_alive():
            stuck = True
            why = "打开超时（%.1fs 内拿不到可读帧，驱动层卡住已放弃）" % budget
            break
        cap = box.get("cap")
        if cap is not None:
            return cap, None, False, box.get("info") or {}
        why = box.get("why") or "未知失败"
        time.sleep(0.1)
    return None, why, stuck, {}


def app_scan_cameras(cfg):
    """枚举 index 0..camera_scan_max 并打印清单；返回 (全部探测结果, 可用列表)。"""
    budget = float(cfg.get("open_timeout_s") or 5.0)
    top = int(cfg.get("camera_scan_max") or 0)
    found = cam_mod.list_cameras(top, budget)
    usable = [c for c in found if c.get("ok")]
    if usable:
        print("可用摄像头: " + " | ".join(
            "[%d] %dx%d (%s)" % (c["index"], c["w"], c["h"], c["backend"] or "-")
            for c in usable), flush=True)
    else:
        print("未找到可用摄像头", flush=True)
    print("摄像头枚举耗时 %.2fs（index 0..%d，单项预算 %.1fs）"
          % (sum(int(c.get("ms") or 0) for c in found) / 1000.0, top, budget), flush=True)
    return found, usable


def app_cam_pick(want, usable_idx):
    """config 的 index 不在可用列表 → 回退到枚举里第一个可用的并打印。"""
    if want in usable_idx:
        return want
    if not usable_idx:
        return None
    print("已回退到 index=%d" % usable_idx[0], flush=True)
    return usable_idx[0]


def app_choose_camera(cfg, usable_idx):
    """决定启动用哪个 index：可选交互（tty + camera_select_on_start）→ config → 自动回退。"""
    usable_idx = list(usable_idx)
    if not usable_idx:
        return None
    want = int(cfg["camera_index"])
    if bool(cfg.get("camera_select_on_start")) and sys.stdin.isatty():
        try:
            raw = input("选择摄像头 index（回车用 %d）: " % want).strip()
        except (EOFError, KeyboardInterrupt):
            raw = ""
        if raw:
            try:
                return app_cam_pick(int(raw), usable_idx)
            except ValueError:
                print("输入非法 %r，回退 config 的 index=%d" % (raw, want), flush=True)
    return app_cam_pick(want, usable_idx)


def app_camera_open(cv2, cfg, index):
    """打开指定 index（daemon 线程 + open_timeout_s 预算）；失败 → 中文报错 + 退出码 3。"""
    timeout_s = float(cfg.get("open_timeout_s") or 5.0)
    cap, why, stuck, info = app_camera_open_one(cv2, index, timeout_s)
    if cap is None:
        app_camera_error(index, why, hard=stuck)
    print("摄像头已打开：index=%d" % index, flush=True)
    cam_mod.cams_report_resolution(info)
    return cap


def app_camera_start(cv2, cfg):
    """枚举 → 选 index → 打开；返回 (cap, index, 全部探测结果, 可用 index 列表)。"""
    found, usable = app_scan_cameras(cfg)
    usable_idx = [int(c["index"]) for c in usable]
    index = app_choose_camera(cfg, usable_idx)
    if index is None:
        app_camera_error(int(cfg["camera_index"]),
                         "枚举 index 0..%d 未找到可用摄像头" % int(cfg.get("camera_scan_max") or 0))
    return app_camera_open(cv2, cfg, index), index, found, usable_idx


def app_camera_switch(cv2, cfg, current, usable_idx):
    """C 键：切到下一个可用 index；新句柄开好才 release 旧的，失败返回 (None, current) 不抛错。

    只有一个可用摄像头时 pick_next_camera 会循环回自己，此时只打印提示不动句柄：
    同一设备重复打开会被驱动判为「已占用」，重开反而丢画面。
    """
    target = cam_mod.pick_next_camera(current, [{"index": i, "ok": True} for i in usable_idx])
    if target is None:
        print("切换失败：没有可用摄像头", file=sys.stderr, flush=True)
        return None, current
    if int(target) == int(current):
        print("只有一个可用摄像头（index=%d），无需切换" % current, flush=True)
        return None, current
    cap, why, _stuck, info = app_camera_open_one(cv2, target, float(cfg.get("open_timeout_s") or 5.0))
    if cap is None:
        print("切换摄像头失败（index=%d）：%s，保留 index=%d" % (target, why, current),
              file=sys.stderr, flush=True)
        return None, current
    print("已切换摄像头 index=%d" % target, flush=True)
    cam_mod.cams_report_resolution(info, "切换后")
    return cap, target


def app_window_title_set(cv2, index):
    """窗口标题改成 手势识别 Demo - CAM <index>；后端不支持 setWindowTitle 时保持原样。"""
    setter = getattr(cv2, "setWindowTitle", None)
    if setter is None:
        return
    try:
        setter(WINDOW_TITLE, WINDOW_TITLE + " - CAM %d" % int(index))
    except Exception:  # noqa: BLE001 - 标题设置失败不影响主循环
        pass


def app_probe_save_shot(cv2, frame_bgr, rel_path):
    """把首帧原图写盘：优先 cv2.imwrite，含非 ASCII 路径失败时用 imencode 兜底。"""
    target = app_path(rel_path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        if cv2.imwrite(target, frame_bgr) and os.path.isfile(target):
            return target
    except Exception:  # noqa: BLE001 - 非 ASCII 路径在 Windows 上会直接抛错
        pass
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("首帧编码失败: " + target)
    with open(target, "wb") as fh:
        fh.write(buf.tobytes())
    return target


def app_probe_shot_slots(total):
    """三张自证截图的帧号（首 / 中 / 末）→ 目标路径；重复帧号只落一张。"""
    total = max(1, int(total))
    slots = {}
    for shot_i, frame_i in enumerate((0, total // 2, total - 1)):
        frame_i = max(0, min(frame_i, total - 1))
        if frame_i not in slots:
            slots[frame_i] = PROBE_SHOTS[shot_i]
    return slots


def app_probe_labels(app, res, curls, folded):
    """逐帧标签：手性 / 五指 curl / 折叠编码 / 是否已标定 / 是否弱手 / 匹配结果。"""
    return {"side": res["handedness"], "folds": curls, "folded": folded,
            "calibrated": bool(app.clf.calibrated), "weak": bool(res.get("weak")),
            "match": res["match"]}


def app_tta_guard(app, steps_ms):
    """实时路径：稳态（最近 10 帧中位数）检测耗时 tDetect > 30ms → 关 flip TTA（只留单次推理）。

    口径只吃 tDetect：flip TTA 加倍的正是这一路检测耗时（单路 ≈12.8ms、带 TTA ≈25ms），
    折叠 / DTW 匹配的耗时各自计时、与本开关无关，混进来会误关。
    """
    if not app.tracker.flip_tta or len(steps_ms) < REALTIME_TTA_WARMUP:
        return None
    med = statistics.median(list(steps_ms)[-REALTIME_TTA_WINDOW:])
    if med <= REALTIME_TTA_OFF_MS:
        return None
    app.tracker.flip_tta = False
    print("实时模式已关闭 flip TTA（帧耗时 %.1f ms）" % med, flush=True)
    return med


def app_probe_median(series):
    return round(float(statistics.median(series)), 2) if series else 0.0


def app_run_camera_probe(app):
    """有界自检：打开摄像头 → 只处理 probe_frames 帧 → 逐帧一行 JSON → 首/中/末三张带叠加层截图。

    标定走与 camera 模式同一条 calib_tick 链路（step 内），所以前 30 帧照常尝试标定；
    截图复用同一个 app_draw，叠加层与 camera 模式一致。逐帧 JSON 带分段计时
    tRead / tDetect / tFold / tDraw / tTotal（ms），汇总行给各段中位数。
    """
    import cv2

    cfg = app.cfg
    total = int(cfg.get("probe_frames") or PROBE_FRAMES_DEFAULT)
    total = max(1, min(total, PROBE_FRAMES_MAX))
    cap, index, found, _usable_idx = app_camera_start(cv2, cfg)
    segs = {"tRead": [], "tDetect": [], "tFold": [], "tDraw": [], "tTotal": []}
    times = []
    frames_at = []
    hand_frames = 0
    hands_seen = []
    roi = {"hit": 0, "miss": 0, "none": 0}
    tta = {"start": bool(app.tracker.flip_tta), "offAt": None, "offMs": None}
    first_frame = None
    slots = app_probe_shot_slots(total)
    shots = []
    log_path = app_path(PROBE_LOG)
    log_parent = os.path.dirname(log_path)
    if log_parent:
        os.makedirs(log_parent, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    t0 = time.perf_counter()
    try:
        for i in range(total):
            t_r0 = time.perf_counter()
            ok, frame = cap.read()
            seg = {"tRead": (time.perf_counter() - t_r0) * 1000.0}
            if not ok or frame is None:
                raise RuntimeError("第 %d 帧读取失败（cap.read 返回 False）" % i)
            if first_frame is None:
                first_frame = frame.copy()
            h, w = frame.shape[:2]
            luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
            t1 = time.perf_counter()
            t_ms = (t1 - t0) * 1000.0
            res = app.step(frame, t_ms, t_ms, timing=seg)
            ms = (time.perf_counter() - t1) * 1000.0
            seg["tFold"] = max(0.0, ms - seg.get("tDetect", 0.0))
            seg["tDraw"] = 0.0
            times.append(ms)
            frames_at.append(t_ms)
            while len(frames_at) > 31:
                frames_at.pop(0)
            span = frames_at[-1] - frames_at[0]
            fps = ((len(frames_at) - 1) * 1000.0 / span
                   if len(frames_at) > 1 and span > 0 else 0.0)
            folds = res["folds"]
            curls = [float(folds[name]) for name in FINGERS] if folds else None
            folded = ("".join("1" if f else "0" for f in res["folded"])
                      if res["folded"] else None)
            labels = app_probe_labels(app, res, curls, folded)
            if res["hands"]:
                hand_frames += 1
                if res["handedness"] not in hands_seen:
                    hands_seen.append(res["handedness"])
            if i in slots:
                t_d0 = time.perf_counter()
                zh = {"left": "左手", "right": "右手"}.get(res["handedness"], "未知")
                app_draw(frame, res, {"fps": fps, "calib": app.calib_state,
                                      "handedness_zh": zh, "record": "",
                                      "cam": "CAM %d %dx%d" % (index, w, h)})
                path = app_probe_save_shot(cv2, frame, slots[i])
                seg["tDraw"] = (time.perf_counter() - t_d0) * 1000.0
                shots.append({"i": i, "path": path, "bytes": os.path.getsize(path)})
                print("截图 i=%d → %s（%d 字节）" % (i, path, os.path.getsize(path)), flush=True)
            calls = int(getattr(app.tracker, "infer_calls", 1))
            if res["path"] == "roi":
                roi["hit"] += 1
            elif res["path"] == "full":
                roi["miss" if calls >= 2 else "none"] += 1
            else:
                roi["none"] += 1
            seg["tTotal"] = (time.perf_counter() - t_r0) * 1000.0
            for key in segs:
                segs[key].append(seg[key])
            off = app_tta_guard(app, segs["tDetect"])   # 只按检测耗时判稳态，不含折叠/匹配
            if off is not None and tta["offAt"] is None:
                tta["offAt"], tta["offMs"] = i, round(float(off), 2)
            line = json.dumps({"i": i, "w": w, "h": h, "meanLuma": round(luma, 2),
                               "hands": res["hands"], "handedness": res["handedness"],
                               "dropped": res["dropped"], "folds": curls, "folded": folded,
                               "path": res["path"], "inferCalls": calls,
                               "flipTTA": bool(app.tracker.flip_tta),
                               "tRead": round(seg["tRead"], 2),
                               "tDetect": round(seg.get("tDetect", 0.0), 2),
                               "tFold": round(seg["tFold"], 2),
                               "tDraw": round(seg["tDraw"], 2),
                               "tTotal": round(seg["tTotal"], 2),
                               "ms": round(ms, 2), "labels": labels}, ensure_ascii=False)
            log_fh.write(line + "\n")
            print(line, flush=True)
        shot = app_probe_save_shot(cv2, first_frame, PROBE_SHOT)
    finally:
        cap.release()
        log_fh.close()
    avg = sum(times) / len(times) if times else 0.0
    half = times[len(times) // 2:]
    med = {key: app_probe_median(series) for key, series in segs.items()}
    after = times[tta["offAt"]:] if tta["offAt"] is not None else []
    tta["final"], tta["afterMs"] = bool(app.tracker.flip_tta), app_probe_median(after)
    res_actual = "0x0"
    if first_frame is not None:
        res_actual = "%dx%d" % (int(first_frame.shape[1]), int(first_frame.shape[0]))
    summary = {"frames": len(times), "avgMs": round(avg, 2),
               "firstMs": app_probe_median(times[:1]),
               "medianMs": app_probe_median(times), "steadyMs": app_probe_median(half),
               "steadyAfterWarmupMs": app_probe_median(times[REALTIME_TTA_WARMUP:]),
               "fps": round(1000.0 / med["tTotal"], 1) if med["tTotal"] > 0 else 0.0,
               "steadyFps": round(1000.0 / app_probe_median(segs["tTotal"][len(segs["tTotal"]) // 2:]),
                                  1) if med["tTotal"] > 0 else 0.0,
               "segMedian": med, "resolution": {"requested": "%dx%d" % (CAMERA_WIDTH, CAMERA_HEIGHT),
                                                "actual": res_actual},
               "roi": roi, "tta": tta,
               "handFrames": hand_frames, "handsSeen": hands_seen,
               "usedIndex": index,
               "cams": [{"index": c["index"], "ok": c["ok"], "w": c["w"], "h": c["h"],
                         "backend": c["backend"], "ms": c["ms"]} for c in found],
               "calibrated": bool(app.clf.calibrated), "calibState": app.calib_state,
               "shots": shots, "ok": True}
    print("分段中位数 tRead=%.2f tDetect=%.2f tFold=%.2f tDraw=%.2f tTotal=%.2f（ms）"
          % (med["tRead"], med["tDetect"], med["tFold"], med["tDraw"], med["tTotal"]), flush=True)
    print("首帧已写入 %s（%d 字节）" % (shot, os.path.getsize(shot)), flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def app_record_start(rec, res, t_ms, cfg):
    """R 键入口：手性必须判定为 left/right 才开录，否则打一行提示并拒绝（不抛错、不退出）。"""
    hand = res.get("handedness")
    if res.get("kps") is None or hand not in ("left", "right"):
        print(RECORD_HANDEDNESS_HINT, flush=True)
        return False
    rec.update({"active": True, "hand": hand, "frames": [],
                "until": t_ms + float(cfg["record_seconds"]) * 1000.0})
    return True


def app_record_finish(app, rec, cfg):
    """录制到点：不再阻塞读名字，返回待命名请求（由 app_rec_name_poll 在主循环里非阻塞收取）。"""
    rec["active"] = False
    frames, hand = rec["frames"], rec["hand"]
    rec["frames"] = []
    if not frames:
        print("录制失败：无有效帧", file=sys.stderr, flush=True)
        return None
    print(APP_REC_NAME_PROMPT, flush=True)
    return {"on": True, "hand": hand, "frames": frames,
            "duration": int(round(float(cfg["record_seconds"]) * 1000))}


def app_rec_name_worker(name_q):
    """常驻守护线程体：读终端一行投进队列；EOF / Ctrl-C 直接退出线程。"""
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            return
        name_q.put(line)


def app_rec_name_start():
    """起常驻 daemon 输入线程；返回队列（线程随进程退出，不阻塞）。"""
    name_q = queue.Queue()
    threading.Thread(target=app_rec_name_worker, args=(name_q,), daemon=True,
                     name="app_rec_name").start()
    return name_q


def app_rec_name_drain(name_q):
    """扔掉开录前残留的终端输入，免得上一轮的旧行被当成本次模板名。"""
    while True:
        try:
            name_q.get_nowait()
        except queue.Empty:
            return


def app_rec_name_poll(app, pending, t_ms, name_q):
    """每帧非阻塞收名字：非空 → add_template；空值/超时 → 取消并重置匹配器。

    返回 (状态文字, 是否重置 fps 帧窗口)；pending 未激活时返回 (None, False)，不做任何阻塞读。
    """
    if not pending.get("on"):
        return None, False
    try:
        raw = name_q.get_nowait()
    except queue.Empty:
        if t_ms < float(pending.get("until") or 0.0):
            return "等待模板名", False
        raw = ""
    pending["on"] = False
    name = str(raw or "").strip()
    if not name:
        app.matcher.reset()
        app.last_match = None
        print("已取消录制（空名或超时）", flush=True)
        return "已取消录制", True
    try:
        path, tpl = app.add_template(name, pending["hand"], pending["frames"],
                                     pending["duration"])
    except (ValueError, OSError) as exc:
        app.matcher.reset()
        app.last_match = None
        print("模板未保存：%s（已跳过本次录制，程序继续）" % exc, flush=True)
        return "模板未保存", True
    print("已保存模板 %s → %s" % (tpl["name"], path), flush=True)
    return "已保存模板 %s" % tpl["name"], True


def app_calib_reset(app):
    """K 键：清空标定样本与结果，重新进入「标定中」（可反复重标）。"""
    app.calib_done = False
    app.calib_frames = []
    app.calib_deadline = None
    app.calib_state = "重新标定"
    app.clf.calibrated = False
    app.clf.calib_frames = 0
    app.clf.open_ref = fold_default_open_ref()
    print("重新标定：张开手对准摄像头（四指外张、拇指张开）约 1 秒", flush=True)
    return app.calib_state


def app_run_camera(app):
    import cv2

    cfg = app.cfg
    cap, index, _found, usable_idx = app_camera_start(cv2, cfg)
    show = bool(cfg["show_window"])
    rec = {"active": False, "until": 0.0, "frames": [], "hand": None}
    pending = {"on": False, "until": 0.0, "frames": [], "hand": None, "duration": 0}
    name_q = app_rec_name_start()
    t0 = time.perf_counter()
    frames_at = []
    steps = collections.deque(maxlen=STEPS_MAX)   # 每帧 tDetect 耗时，给 app_tta_guard 判稳态
    fails = 0
    title_index = None   # 窗口标题只在摄像头 index 变化时设置一次
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails >= CAMERA_READ_FAIL_MAX:
                    app_camera_error(index, "连续 %d 帧读取失败" % fails)
                continue
            fails = 0
            t_ms = (time.perf_counter() - t0) * 1000.0
            seg = {}
            res = app.step(frame, t_ms, t_ms, timing=seg)
            steps.append(float(seg.get("tDetect", 0.0)))
            app_tta_guard(app, steps)
            frames_at.append(t_ms)
            while len(frames_at) > 31:
                frames_at.pop(0)
            span = frames_at[-1] - frames_at[0]
            fps = (len(frames_at) - 1) * 1000.0 / span if len(frames_at) > 1 and span > 0 else 0.0

            if rec["active"]:
                if res["kps"] is not None and res["handedness"] == rec["hand"]:
                    rec["frames"].append(frame_feature(res["kps"]))
                if t_ms >= rec["until"]:
                    req = app_record_finish(app, rec, cfg)
                    if req:
                        req["until"] = t_ms + APP_REC_NAME_TIMEOUT_MS
                        pending.update(req)
            _name_state, frames_reset = app_rec_name_poll(app, pending, t_ms, name_q)
            if frames_reset:
                frames_at = []   # 取消/保存后旧帧时间轴已无意义，FPS 重新起算

            if show:
                zh = {"left": "左手", "right": "右手"}.get(res["handedness"], "未知")
                fh, fw = frame.shape[:2]
                if pending["on"]:
                    rec_text = APP_REC_NAME_PROMPT
                elif rec["active"]:
                    rec_text = "录制中 %.1fs" % max(0.0, (rec["until"] - t_ms) / 1000.0)
                else:
                    rec_text = ""
                info = {"fps": fps, "calib": app.calib_state, "handedness_zh": zh,
                        "cam": "CAM %d %dx%d" % (index, fw, fh), "record": rec_text}
                app_draw(frame, res, info)
                cv2.imshow(WINDOW_TITLE, frame)
                if index != title_index:
                    app_window_title_set(cv2, index)
                    title_index = index
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("r"), ord("R")) and not rec["active"] and not pending["on"]:
                    if app_record_start(rec, res, t_ms, cfg):
                        app_rec_name_drain(name_q)
                if key in (ord("k"), ord("K")):
                    app_calib_reset(app)
                if key in (ord("d"), ord("D")):
                    gone = app.drop_last_template()
                    print("已删除模板 %s" % (gone["name"] if gone else "（无）"), flush=True)
                if key in (ord("c"), ord("C")):
                    new_cap, new_index = app_camera_switch(cv2, cfg, index, usable_idx)
                    if new_cap is not None:   # 切换失败则保留原摄像头
                        cap.release()
                        cap, index = new_cap, new_index
                        app.tracker.roi = None   # 旧设备的 ROI 坐标对新画面无意义
                        app.matcher.reset()      # 丢掉旧设备的帧窗口与不应期记录
                        app.last_match = None    # 旧设备的匹配结果不能挂到新画面上
                        frames_at = []
                        fails = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


def app_parse_args(argv):
    """命令行覆盖：只认 --backend cpu|trt-fp32|trt-fp16（相对 config.json 优先），其它参数报错退出。"""
    override = {}
    i = 0
    while i < len(argv):
        arg = str(argv[i])
        if arg == "--backend":
            if i + 1 >= len(argv):
                raise SystemExit("--backend 缺少取值（可选 %s）" % " / ".join(TRK_BACKENDS))
            value, i = str(argv[i + 1]), i + 2
        elif arg.startswith("--backend="):
            value, i = arg.split("=", 1)[1], i + 1
        else:
            raise SystemExit("未知参数 %r：只支持 --backend %s"
                             % (arg, "|".join(TRK_BACKENDS)))
        if value.strip().lower() not in TRK_BACKENDS:
            raise SystemExit("--backend 只支持 %s，收到 %r"
                             % (" / ".join(TRK_BACKENDS), value))
        override["backend"] = value.strip().lower()
    return override


def main(argv=None):
    cfg = app_load_config()
    cfg.update(app_parse_args(sys.argv[1:] if argv is None else argv))
    mode = str(cfg["mode"])
    if mode not in ("camera", "offline_image", "camera_probe"):
        raise ValueError("mode 只支持 camera / offline_image / camera_probe，收到 %r" % mode)
    app = DemoApp(cfg)
    if mode == "offline_image":
        app_run_offline(app)
    elif mode == "camera_probe":
        app_run_camera_probe(app)
    else:
        app_run_camera(app)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - 任何异常都写 stderr 并非 0 退出
        print("%s: %s" % (type(exc).__name__, exc), file=sys.stderr, flush=True)
        print(traceback.format_exc()[-1800:], file=sys.stderr, flush=True)
        sys.exit(1)
