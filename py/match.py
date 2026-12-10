"""滚动窗口 + 开口端子序列 DTW 匹配（与浏览器版 src/core/rolling.mjs 同构）。

帧特征 = 21 点减腕、除以手掌尺度后的 63 维（x,y,z 顺序，与 src/core/landmarks.mjs 的
toLocalCoords 同构）。模板可在窗口内任意起点、任意终点对齐，距离按查询帧数归一，
score = clamp(1 - dist / 0.42, 0, 1)；同一模板在 refractory_ms 内只触发一次；
命中后已匹配的那段轨迹移出窗口（开口端 DTW 否则会在 3s 窗内反复命中同一段）。
"""
import math
import random
import time
from datetime import datetime, timezone

FEATURE_DIM = 63
SCORE_K = 0.42
DEFAULT_WINDOW_MS = 3000
DEFAULT_MIN_SCORE = 0.72
DEFAULT_REFRACTORY_MS = 500
DEFAULT_BAND = 0.3
QUERY_FRAME_MS = 100
FALLBACK_FRAME_MS = 33
LM_COUNT = 21
WRIST = 0
MCP_MIDDLE = 9
EPS = 1e-6


def frame_feature(kps):
    """21 点 → 63 维：减腕后除以手掌尺度（腕到中指 MCP 的三维距离）。"""
    if kps is None or len(kps) < LM_COUNT:
        raise TypeError("frame_feature: 关键点必须是 21 个点")
    point = lambda p: (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 and p[2] is not None else 0.0)
    wrist = point(kps[WRIST])
    mid = point(kps[MCP_MIDDLE])
    scale = math.sqrt((wrist[0] - mid[0]) ** 2 + (wrist[1] - mid[1]) ** 2 + (wrist[2] - mid[2]) ** 2)
    if not (scale > EPS):
        tip = point(kps[12])
        scale = math.sqrt((wrist[0] - tip[0]) ** 2 + (wrist[1] - tip[1]) ** 2 + (wrist[2] - tip[2]) ** 2)
        if not (scale > EPS):
            scale = EPS
    out = []
    for i in range(LM_COUNT):
        p = point(kps[i])
        out.extend(((p[0] - wrist[0]) / scale, (p[1] - wrist[1]) / scale, (p[2] - wrist[2]) / scale))
    return out


def match_frame_array(frame):
    """任意长度帧 → 定长 63 维 float 列表（截断/补零；兼容 numpy 标量）。"""
    out = [0.0] * FEATURE_DIM
    if frame is None:
        return out
    n = min(FEATURE_DIM, len(frame))
    for k in range(n):
        try:
            v = float(frame[k])
        except (TypeError, ValueError):
            v = 0.0
        out[k] = v if v == v else 0.0
    return out


def match_resample(sequence, n):
    """按归一化时间轴线性插值到 n 帧；长度 1 复制，长度 0 抛错。"""
    if not sequence:
        raise ValueError("match_resample: 不能重采样空序列")
    want = int(round(float(n)))
    if want < 2:
        raise ValueError("match_resample: n 必须是 >= 2 的整数，收到 %r" % (n,))
    frames = [match_frame_array(f) for f in sequence]
    if len(frames) == 1:
        return [list(frames[0]) for _ in range(want)]
    out = []
    last = len(frames) - 1
    for i in range(want):
        t = (i * last) / (want - 1)
        i0 = int(math.floor(t))
        i1 = min(i0 + 1, last)
        frac = t - i0
        a, b = frames[i0], frames[i1]
        if frac == 0 or i0 == i1:
            out.append(list(a))
        else:
            out.append([a[k] + (b[k] - a[k]) * frac for k in range(FEATURE_DIM)])
    return out


def match_frame_cost(a, b):
    total = 0.0
    for k in range(FEATURE_DIM):
        d = a[k] - b[k]
        total += d * d
    return math.sqrt(total)


def match_score(distance):
    try:
        d = float(distance)
    except (TypeError, ValueError):
        return 0.0
    if d != d:
        return 0.0
    return max(0.0, min(1.0, 1.0 - d / SCORE_K))


def match_num(value, fallback):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return n if n == n else float(fallback)


MISS = {"score": 0.0, "distance": float("inf"), "end_index": -1, "start_index": -1}


def match_dtw_subsequence(query, stream, band=DEFAULT_BAND):
    """开口端子序列 DTW：查询可落在流内任意起止；distance = 最小总代价 / 查询帧数。

    band 限制相邻查询帧在流上的最大前进量 span = round((m/n)·(1+band))，防止退化对齐。
    """
    n = len(query or ())
    m = len(stream or ())
    if n == 0 or m < 2:
        return dict(MISS)
    q = [match_frame_array(f) for f in query]
    s = [match_frame_array(f) for f in stream]
    ratio = band if isinstance(band, (int, float)) and band >= 0 else 0.0
    span = max(1, int(round((m / n) * (1.0 + ratio))))

    prev_cost = [match_frame_cost(q[0], s[j]) for j in range(m)]
    prev_start = list(range(m))
    for i in range(1, n):
        cur_cost = [0.0] * m
        cur_start = [0] * m
        row = q[i]
        for j in range(m):
            best = None
            best_start = j
            floor = max(0, j - span)
            for jj in range(j, floor - 1, -1):
                if best is None or prev_cost[jj] < best:
                    best = prev_cost[jj]
                    best_start = prev_start[jj]
            cur_cost[j] = best + match_frame_cost(row, s[j])
            cur_start[j] = best_start
        prev_cost, prev_start = cur_cost, cur_start

    best_j, best_cost = -1, float("inf")
    for j in range(m):
        if prev_cost[j] < best_cost:
            best_cost = prev_cost[j]
            best_j = j
    if best_j < 0 or best_cost == float("inf"):
        return dict(MISS)
    distance = best_cost / n
    return {
        "score": match_score(distance),
        "distance": distance,
        "end_index": best_j,
        "start_index": prev_start[best_j],
    }


def match_template_duration(template):
    declared = template.get("duration_ms") if isinstance(template, dict) else None
    if isinstance(declared, (int, float)) and declared == declared and declared > 0:
        return float(declared)
    sequence = template.get("sequence") if isinstance(template, dict) else None
    return float(len(sequence) * FALLBACK_FRAME_MS) if sequence else 0.0


def match_query_len(template):
    want = int(round(match_template_duration(template) / QUERY_FRAME_MS))
    return want if want >= 2 else 2


def match_template_key(template, index):
    tid = template.get("id") if isinstance(template, dict) else None
    if isinstance(tid, str) and tid:
        return tid
    name = template.get("name") if isinstance(template, dict) else None
    if isinstance(name, str) and name:
        return "name:" + name
    return "index:%d" % index


class RollingMatcher:
    """按时间窗裁剪的帧缓冲 + 子序列 DTW；同模板 refractory 内只触发一次。"""

    def __init__(self, window_ms=DEFAULT_WINDOW_MS, min_score=DEFAULT_MIN_SCORE,
                 refractory_ms=DEFAULT_REFRACTORY_MS, band=DEFAULT_BAND):
        self.window_ms = match_num(window_ms, DEFAULT_WINDOW_MS)
        if self.window_ms <= 0:
            self.window_ms = float(DEFAULT_WINDOW_MS)
        self.min_score = match_num(min_score, DEFAULT_MIN_SCORE)
        self.refractory_ms = max(0.0, match_num(refractory_ms, DEFAULT_REFRACTORY_MS))
        self.band = max(0.0, match_num(band, DEFAULT_BAND))
        self.frames = []
        self.times = []
        self.last_at = {}
        # 诊断量：最近一次 match() 的原始最高分（即使低于阈值也记录）。
        self.last_score = 0.0
        self.last_distance = float("inf")

    def __len__(self):
        return len(self.frames)

    @property
    def size(self):
        return len(self.frames)

    def push(self, feature, t_ms):
        """压入一帧并丢弃早于 t_ms - window_ms 的帧；返回窗口帧数。"""
        if feature is None:
            return len(self.frames)
        stamp = t_ms if isinstance(t_ms, (int, float)) else (self.times[-1] if self.times else 0)
        self.frames.append(match_frame_array(feature))
        self.times.append(float(stamp))
        self.trim(stamp)
        return len(self.frames)

    def trim(self, t_ms=None):
        now = t_ms if isinstance(t_ms, (int, float)) else (self.times[-1] if self.times else 0)
        cut = float(now) - self.window_ms
        drop = 0
        while drop < len(self.times) and self.times[drop] < cut:
            drop += 1
        if drop:
            del self.frames[:drop]
            del self.times[:drop]
        return len(self.frames)

    def truncate(self, end_index):
        """把 [0, end_index] 这段已匹配轨迹移出窗口；返回剩余帧数。"""
        cut = int(end_index) + 1
        if cut <= 0:
            return len(self.frames)
        if cut > len(self.frames):
            cut = len(self.frames)
        del self.frames[:cut]
        del self.times[:cut]
        return len(self.frames)

    def match(self, templates, handedness, t_ms=None):
        """同手性模板里取分最高者；低于 min_score 返回 None。

        候选按模板逐个过滤：处于 refractory 内的模板先剔除、不参与 best 比较，所以一个模板
        刚触发不会连带挡掉其它模板；只有真正命中（score >= min_score）的模板才更新自己的
        refractory 时间戳，并把已匹配轨迹截断出窗口（frames/times = [end_index+1:]）。
        """
        now = t_ms if isinstance(t_ms, (int, float)) else (self.times[-1] if self.times else 0)
        self.trim(now)
        self.last_score = 0.0
        self.last_distance = float("inf")
        if handedness not in ("left", "right"):
            return None
        if not templates or len(self.frames) < 2:
            return None
        now_f = float(now)
        best = None
        best_template = None
        best_key = ""
        best_index = -1
        for index, template in enumerate(templates):
            if not isinstance(template, dict) or template.get("handedness") != handedness:
                continue
            key = match_template_key(template, index)
            if now_f - self.last_at.get(key, -float("inf")) < self.refractory_ms:
                continue   # 该模板还在不应期：剔除候选，但不影响其它模板
            try:
                query = match_resample(template.get("sequence") or [], match_query_len(template))
            except (ValueError, TypeError):
                continue
            hit = match_dtw_subsequence(query, self.frames, self.band)
            if hit["end_index"] < 0:
                continue
            if hit["score"] > self.last_score:
                self.last_score = float(hit["score"])
                self.last_distance = float(hit["distance"])
            if best is None or hit["score"] > best["score"]:
                best = hit
                best_template = template
                best_key = key
                best_index = index
        if best is None:
            return None
        if not (best["score"] >= self.min_score):
            return None
        self.last_at[best_key] = now_f
        self.truncate(best["end_index"])
        return {
            "template": best_template,
            "template_index": best_index,
            "score": float(best["score"]),
            "distance": float(best["distance"]),
            "start_index": int(best["start_index"]),
            "end_index": int(best["end_index"]),
        }

    def reset(self):
        """清空缓冲与触发记录（手丢失时必须调用）。"""
        self.frames = []
        self.times = []
        self.last_at = {}
        self.last_score = 0.0
        self.last_distance = float("inf")


def rolling_matcher(window_ms=DEFAULT_WINDOW_MS, min_score=DEFAULT_MIN_SCORE,
                    refractory_ms=DEFAULT_REFRACTORY_MS, band=DEFAULT_BAND):
    """工厂函数：等价于 RollingMatcher(window_ms=..., min_score=..., ...)。"""
    return RollingMatcher(window_ms=window_ms, min_score=min_score,
                          refractory_ms=refractory_ms, band=band)


def match_created_at():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _match_base36(value):
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    n = int(value)
    out = ""
    while n > 0:
        out = digits[n % 36] + out
        n //= 36
    return out or "0"


def template_from(name, handedness, frames, duration_ms=None):
    """由录制帧生成模板；frames 每帧可传 21 点（自动转 63 维）或已是 63 维特征。"""
    if not isinstance(name, str) or not name:
        raise ValueError("template_from: name 必须是非空字符串")
    if handedness not in ("left", "right"):
        raise ValueError("template_from: handedness 必须是 'left' 或 'right'，收到 %r" % (handedness,))
    if not frames:
        raise ValueError("template_from: frames 必须是非空帧数组")
    sequence = []
    for i, frame in enumerate(frames):
        if frame is None or len(frame) not in (FEATURE_DIM, LM_COUNT):
            raise ValueError("template_from: 第 %d 帧不是 63 维特征或 21 点关键点" % i)
        sequence.append(list(frame) if len(frame) == FEATURE_DIM else frame_feature(frame))
    if isinstance(duration_ms, (int, float)) and duration_ms == duration_ms and duration_ms > 0:
        duration = int(round(float(duration_ms)))
    else:
        duration = int(len(sequence) * FALLBACK_FRAME_MS)
    stamp = int(time.time() * 1000)
    suffix = "".join(random.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(4))
    return {
        "id": "tpl_%s_%s" % (_match_base36(stamp), suffix),
        "name": name,
        "handedness": handedness,
        "sequence": sequence,
        "duration_ms": duration,
        "created_at": match_created_at(),
    }
