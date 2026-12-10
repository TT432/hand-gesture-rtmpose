"""摄像头枚举与循环切换：daemon 线程 + 预算内探测，驱动层卡住也不阻塞主线程。

只回答「哪些 index 现在可用、分辨率多大、走的哪个后端」；检测/折叠/匹配一概不碰。
"""
import threading
import time

CAMS_BACKEND_DSHOW = "dshow"
CAMS_BACKEND_DEFAULT = "default"
CAMS_PROBE_BUDGET_S = 5.0   # 单个 index 的探测预算（沿用 app.py 的 daemon 线程 + join 方案）
CAMS_SCAN_TOTAL_S = 20.0    # 整轮枚举总预算，防止多个卡死 index 叠加拖爆宿主 120s 上限
CAMS_WIDTH = 1280           # 请求的采集分辨率：枚举与实时打开必须一致，否则枚举会把设备留在 640x480
CAMS_HEIGHT = 720
CAMS_BUFFERSIZE = 1         # 只要最新帧，避免陈旧帧堆积抬高读帧间隔
CAMS_FOURCC_MJPG = "MJPG"   # YUY2 带宽不足时 DSHOW 只能给 640x480，MJPG 才能上 1280x720@30
CAMS_CLEAR_READS = 3        # 打开后连读丢弃的陈旧帧数


def cams_request_props(cv2, cap, width=CAMS_WIDTH, height=CAMS_HEIGHT):
    """请求 1280x720 + BUFFERSIZE=1，返回属性回读值 (w, h)：属性可能与真实帧不一致。"""
    for name, value in (("CAP_PROP_FRAME_WIDTH", width),
                        ("CAP_PROP_FRAME_HEIGHT", height),
                        ("CAP_PROP_BUFFERSIZE", CAMS_BUFFERSIZE)):
        flag = getattr(cv2, name, None)
        if flag is None:
            continue
        try:
            cap.set(flag, int(value))
        except Exception:  # noqa: BLE001 - 后端不支持某条属性不影响其它属性
            pass
    return cams_read_props(cv2, cap)


def cams_read_props(cv2, cap):
    try:
        return (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
    except Exception:  # noqa: BLE001
        return 0, 0


def cams_grab_frame(cv2, cap, reads=CAMS_CLEAR_READS):
    """连读 reads 次只留最后一帧（顺带清掉打开时积压的陈旧帧）。"""
    frame = None
    for _ in range(max(1, int(reads))):
        try:
            ok, got = cap.read()
        except Exception:  # noqa: BLE001
            ok, got = False, None
        if ok and got is not None:
            frame = got
    return frame


def cams_apply_resolution(cv2, cap):
    """请求 1280x720 → 读帧实测真实值 → 不达标再用 MJPG 重试一次；返回 (frame, info)。

    info = {"requested","prop","actual","mjpg","ok"}；真值以实际帧 shape 为准，属性回读只作参考。
    """
    info = {"requested": "%dx%d" % (CAMS_WIDTH, CAMS_HEIGHT), "prop": None,
            "actual": None, "mjpg": False, "ok": False}
    pw, ph = cams_request_props(cv2, cap)
    frame = cams_grab_frame(cv2, cap)
    w, h = (int(frame.shape[1]), int(frame.shape[0])) if frame is not None else (0, 0)
    if (w, h) != (CAMS_WIDTH, CAMS_HEIGHT):
        fourcc = getattr(cv2, "VideoWriter_fourcc", None)
        if fourcc is not None:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, fourcc(*CAMS_FOURCC_MJPG))
            except Exception:  # noqa: BLE001
                pass
            pw, ph = cams_request_props(cv2, cap)
            retry = cams_grab_frame(cv2, cap)
            w2, h2 = ((int(retry.shape[1]), int(retry.shape[0]))
                      if retry is not None else (0, 0))
            if w2 * h2 > w * h:
                info["mjpg"], frame, w, h = True, retry, w2, h2
    info.update({"prop": "%dx%d" % (pw, ph), "actual": "%dx%d" % (w, h),
                 "ok": (w, h) == (CAMS_WIDTH, CAMS_HEIGHT)})
    return frame, info


def cams_report_resolution(info, tag=""):
    """如实打印真实生效分辨率；没拿到请求值时说明该设备/后端不支持。"""
    if not info:
        return None
    prefix = (str(tag) + " ") if tag else ""
    print("%s实际分辨率 %s" % (prefix, info.get("actual") or "0x0"), flush=True)
    if not info.get("ok"):
        print("请求 %s 未生效（属性回读 %s%s）：该设备/后端不支持该分辨率，按 %s 继续"
              % (info["requested"], info.get("prop") or "-",
                 "，已试 MJPG" if info.get("mjpg") else "", info.get("actual")), flush=True)
    return info


def cams_probe_worker(cv2, index, backend, box):
    """打开 + 请求 1280x720 + 读首帧 + 取分辨率，随后无论成败都 release（超时也不给主线程留句柄）。"""
    cap = None
    try:
        if backend == CAMS_BACKEND_DSHOW:
            flag = getattr(cv2, "CAP_DSHOW", None)
            if flag is None:
                box["why"] = "当前 OpenCV 没有 CAP_DSHOW"
                return
            cap = cv2.VideoCapture(int(index), flag)
        else:
            cap = cv2.VideoCapture(int(index))
        if cap is None or not cap.isOpened():
            box["why"] = "OpenCV 报告未打开"
            return
        frame, info = cams_apply_resolution(cv2, cap)   # 与实时打开同一条请求路径
        box["info"] = info
        if frame is not None:
            h, w = frame.shape[:2]
            box["w"], box["h"], box["ok"] = int(w), int(h), True
            return
        pw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        ph = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if pw > 0 and ph > 0:   # 读不到首帧时退回属性值
            box["w"], box["h"], box["ok"] = pw, ph, True
            return
        box["why"] = "已打开但首帧与分辨率属性都拿不到"
    except Exception as exc:  # noqa: BLE001 - 驱动/后端异常一律按不可用处理
        box["why"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass


def cams_probe_index(cv2, index, timeout_s=CAMS_PROBE_BUDGET_S):
    """在 timeout_s 内探测单个 index：先 DSHOW 再默认后端，超时即视为不可用。

    返回 {"index","ok","w","h","backend","ms","why"}；cap 由探测线程自己释放。
    """
    t0 = time.perf_counter()
    budget = max(0.5, float(timeout_s))
    out = {"index": int(index), "ok": False, "w": 0, "h": 0,
           "backend": None, "ms": 0, "why": "未尝试"}
    for backend in (CAMS_BACKEND_DSHOW, CAMS_BACKEND_DEFAULT):
        left = budget - (time.perf_counter() - t0)
        if left <= 0.05:
            out["why"] = "预算 %.2fs 已用尽" % budget
            break
        box = {}
        worker = threading.Thread(target=cams_probe_worker,
                                  args=(cv2, index, backend, box), daemon=True)
        worker.start()
        worker.join(left)
        if worker.is_alive():
            out["why"] = "%s 后端超时（%.2fs 内拿不到可读帧，已放弃）" % (backend, left)
            break
        if box.get("ok"):
            out.update({"ok": True, "w": int(box["w"]), "h": int(box["h"]),
                        "backend": backend, "why": ""})
            break
        out["why"] = box.get("why") or ("%s 后端不可用" % backend)
    out["ms"] = int(round((time.perf_counter() - t0) * 1000.0))
    return out


def list_cameras(max_index=6, timeout_s=CAMS_PROBE_BUDGET_S):
    """逐 index 探测 0..max_index（含），每项试完立即 release；返回探测结果列表。"""
    import cv2

    try:
        top = int(max_index)
    except (TypeError, ValueError):
        top = 6
    top = max(0, min(top, 32))
    deadline = time.perf_counter() + max(1.0, CAMS_SCAN_TOTAL_S)
    found = []
    for index in range(top + 1):
        left = deadline - time.perf_counter()
        if left <= 0.2:
            found.append({"index": index, "ok": False, "w": 0, "h": 0, "backend": None,
                          "ms": 0, "why": "整轮枚举 %.0fs 总预算已用尽" % CAMS_SCAN_TOTAL_S})
            continue
        found.append(cams_probe_index(cv2, index, min(float(timeout_s), left)))
    return found


def pick_next_camera(current, cams):
    """按 cams 里 ok=True 的顺序循环取 current 的下一个；无可用返回 None。"""
    usable = [int(c["index"]) for c in cams if c.get("ok")]
    if not usable:
        return None
    try:
        cur = int(current)
    except (TypeError, ValueError):
        return usable[0]
    if cur in usable:
        return usable[(usable.index(cur) + 1) % len(usable)]
    return usable[0]
