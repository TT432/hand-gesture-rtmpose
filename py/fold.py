"""五指折叠判定（三 cue 融合）：关节外张角 + 指尖到腕距离 + 关节链长度。纯几何、零第三方依赖。

坐标：21 点 (x, y, score) 图像像素坐标；手掌尺度 = 腕(0) 到中指 MCP(9) 的二维距离。
外张角 angle_ext 是「180° − 内角」：四指取 PIP + DIP 两处之和，拇指取 IP 一处。
逐指置信门槛读 py/config.json 的 finger_kps_min（缺省 0.35），见 fold_conf_min()。
"""
import json
import math
import os

FOLD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLD_CONFIG = os.path.join(FOLD_ROOT, "py", "config.json")

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP = 5
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FOUR = ("index", "middle", "ring", "pinky")
FOLD_CHAINS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
MCP_MIDDLE = 9
LM_COUNT = 21
# 每根手指取来求分数最小值的 4 个关节（拇指无 PIP/DIP，用 CMC/MCP/IP/TIP）
FINGER_JOINTS = {name: FOLD_CHAINS[name] for name in FOUR}
FINGER_JOINTS["thumb"] = (1, 2, 3, 4)
# 逐指置信门槛缺省值（config.json 的 finger_kps_min 可覆盖）：该指 4 个关节分数最小值低于
# 门槛 → 判据不可信（弯指被手掌遮住时关键点塌缩）。取 0.35 的实测依据见 _shots/certain-evidence.md：
#   hand.png 逐指 fmin = 拇指 0.4375 / 食指 0.4074 / 中指 0.3683（最低）/ 无名 0.4123 / 小指 0.4512，
#   实景真实手（.research/ref_images 1402/784/9）= 0.4704–0.6545 → 真手下限 0.3683，
#   门槛必须低于它才不冤枉真手；同时要拦住人为砸到 0.2 的手指 → 0.35 落在中间。
CONF_MIN_SCORE = 0.35
WHY_LOW_KPS = "low_kps"
_CONF_MIN_CACHE = {}


def fold_conf_override(overrides):
    """显式覆盖值：接受数字或 {"finger_kps_min": x}；无效/缺省返回 None（= 走文件）。"""
    if isinstance(overrides, dict):
        overrides = overrides.get("finger_kps_min")
    if overrides is None:
        return None
    try:
        value = float(overrides)
    except (TypeError, ValueError):
        return None
    return None if value != value else value


def fold_conf_min(config_path=None, overrides=None):
    """逐指置信门槛：显式覆盖 > py/config.json 的 finger_kps_min > CONF_MIN_SCORE = 0.35。

    读失败 / 缺键 / 类型不对一律回落缺省值；缓存 key = 路径 + mtime_ns + 覆盖值，
    所以文件改了或换了 overrides 都不会返回陈旧门槛。
    """
    key = os.path.abspath(config_path or FOLD_CONFIG)
    override = fold_conf_override(overrides)
    try:
        mtime = os.stat(key).st_mtime_ns
    except OSError:
        mtime = None
    cache_key = (key, mtime, override)
    if cache_key in _CONF_MIN_CACHE:
        return _CONF_MIN_CACHE[cache_key]
    value = CONF_MIN_SCORE
    try:
        with open(key, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict) and "finger_kps_min" in raw:
            value = float(raw["finger_kps_min"])
    except (OSError, ValueError, TypeError):
        value = CONF_MIN_SCORE
    if override is not None:
        value = override
    _CONF_MIN_CACHE[cache_key] = value
    return value

FOLD_THRESHOLD = 0.5
MIN_CALIB_FRAMES = 3
CALIB_PERCENTILE = 0.9

W_ANGLE, W_REACH, W_CHAIN = 0.45, 0.35, 0.20
REACH_SPAN = 0.55
CHAIN_SPAN = 0.45
REACH_GAIN = 1.35
ANGLE_SPAN = {"four": 130.0, "thumb": 110.0}

# 内置默认「张开手」参考（四指 reach/chain 取自 tests/fixtures/hand.png 的真实检出；
# 拇指用 thumb_index，语义反向：越大越伸，越小越内收）。
DEFAULT_OPEN_REACH = {"index": 1.88, "middle": 1.99, "ring": 1.79, "pinky": 1.43, "thumb": 0.51}
DEFAULT_OPEN_CHAIN = {"index": 0.85, "middle": 0.99, "ring": 0.92, "pinky": 0.71}

EPS = 1e-9


def fold_clamp(value, lo=0.0, hi=1.0):
    """夹到 [lo, hi]；NaN 落到 lo（关键点异常时按「无折叠证据」处理）。"""
    v = float(value)
    if v != v:
        return lo
    return lo if v < lo else hi if v > hi else v


def fold_assert(kps):
    if kps is None or len(kps) < LM_COUNT:
        raise TypeError("关键点数组必须是 21 个点，收到 %r" % (len(kps) if kps is not None else None))
    return kps


def fold_xy(kps, index):
    p = kps[index]
    return (float(p[0]), float(p[1]))


def fold_score_array(kps_score):
    """把逐点分数规整成长度 21 的 float 列表：缺省全 1.0（等价旧行为），短了按 1.0 补齐。"""
    if kps_score is None:
        return [1.0] * LM_COUNT
    vals = [float(v) for v in kps_score]
    if len(vals) < LM_COUNT:
        vals = vals + [1.0] * (LM_COUNT - len(vals))
    return vals


def fold_finger_fmin(scores, name):
    """该指 4 个关节（拇指 CMC/MCP/IP/TIP，四指 MCP/PIP/DIP/TIP）分数的最小值。"""
    return min(scores[i] for i in FINGER_JOINTS[name])


def fold_dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fold_angle_ext(kps, a, b, c):
    """顶点 b 处的外张角（度）= 180° − 内角；退化时返回 0。"""
    pa, pb, pc = fold_xy(kps, a), fold_xy(kps, b), fold_xy(kps, c)
    ax, ay = pa[0] - pb[0], pa[1] - pb[1]
    cx, cy = pc[0] - pb[0], pc[1] - pb[1]
    la, lc = math.hypot(ax, ay), math.hypot(cx, cy)
    if la < EPS or lc < EPS:
        return 0.0
    cos = (ax * cx + ay * cy) / (la * lc)
    cos = -1.0 if cos < -1.0 else (1.0 if cos > 1.0 else cos)
    return 180.0 - math.degrees(math.acos(cos))


def fold_palm_scale(kps):
    return fold_dist(fold_xy(kps, WRIST), fold_xy(kps, MCP_MIDDLE))


def finger_metrics(kps):
    """每指的几何量。

    四指：angle_ext（PIP+DIP 外张角和，度）、reach（指尖到腕 / 手掌尺度）、
    chain（MCP→PIP→DIP→TIP 三段长之和 / 手掌尺度）。
    拇指：angle_ext（IP 处外张角）、thumb_index（拇指尖到食指 MCP / 手掌尺度）。

    返回 {"palm_scale": float, <finger>: {...}, "fingers": {<finger>: 同一个 dict}}，
    两种取用方式等价（顶层键直取或走 "fingers"）。
    """
    fold_assert(kps)
    palm = fold_palm_scale(kps)
    scale = palm if palm > EPS else EPS
    wrist = fold_xy(kps, WRIST)
    out = {"palm_scale": round(palm, 4)}
    for name in FOUR:
        mcp, pip, dip, tip = FOLD_CHAINS[name]
        chain_px = (fold_dist(fold_xy(kps, mcp), fold_xy(kps, pip))
                    + fold_dist(fold_xy(kps, pip), fold_xy(kps, dip))
                    + fold_dist(fold_xy(kps, dip), fold_xy(kps, tip)))
        out[name] = {
            "angle_ext": round(fold_angle_ext(kps, mcp, pip, dip)
                               + fold_angle_ext(kps, pip, dip, tip), 4),
            "reach": round(fold_dist(fold_xy(kps, tip), wrist) / scale, 4),
            "chain": round(chain_px / scale, 4),
        }
    out["thumb"] = {
        "angle_ext": round(fold_angle_ext(kps, THUMB_MCP, THUMB_IP, THUMB_TIP), 4),
        "thumb_index": round(fold_dist(fold_xy(kps, THUMB_TIP), fold_xy(kps, INDEX_MCP)) / scale, 4),
    }
    out["fingers"] = {name: out[name] for name in FINGERS}
    return out


def fold_percentile(values, p=CALIB_PERCENTILE):
    """线性插值分位数；空序列返回 None。"""
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(p)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def fold_default_open_ref():
    ref = {name: {"reach": DEFAULT_OPEN_REACH[name], "chain": DEFAULT_OPEN_CHAIN[name]}
           for name in FOUR}
    ref["thumb"] = {"reach": DEFAULT_OPEN_REACH["thumb"], "chain": None}
    return ref


class FoldClassifier:
    """三 cue 融合的分指折叠度：curl = 0.45*a + 0.35*r + 0.20*c，folded = curl >= 0.5。

    未标定时用内置默认 open_ref（curl 照常给出，但 certain=False）；
    calibrate() 用「张开手」样本的 90 分位覆盖 open_ref，此后 certain=True。
    逐指置信：该指 fmin < self.conf_min 时 certain=False + why="low_kps"（与标定与否无关）；
    conf_min 取自 py/config.json 的 finger_kps_min（缺省 0.35）；构造时显式给 conf_min
    则完全按传入值（DemoApp 就是这样把 cfg 透传下来，不再回读文件）。
    拇指没有关节链 cue（c=0），其 curl 上限为 0.80。
    """

    def __init__(self, conf_min=None):
        self.open_ref = fold_default_open_ref()
        self.conf_min = fold_conf_min() if conf_min is None else float(conf_min)
        self.calibrated = False
        self.calib_frames = 0

    def calibrate(self, kps_list):
        """从若干「张开手」帧记每指 reach / chain 的 90 分位；有效样本 <3 帧返回 False。"""
        frames = []
        for kps in list(kps_list or []):
            try:
                fold_assert(kps)
            except TypeError:
                continue
            frames.append(kps)
        if len(frames) < MIN_CALIB_FRAMES:
            return False
        metrics = [finger_metrics(kps) for kps in frames]
        ref = {}
        for name in FOUR:
            ref[name] = {
                "reach": fold_percentile([m[name]["reach"] for m in metrics]),
                "chain": fold_percentile([m[name]["chain"] for m in metrics]),
            }
        ref["thumb"] = {
            "reach": fold_percentile([m["thumb"]["thumb_index"] for m in metrics]),
            "chain": None,
        }
        self.open_ref = ref
        self.calibrated = True
        self.calib_frames = len(frames)
        return True

    def cues(self, kps):
        """逐指三 cue（调试与单测用）：a 外张角、r 指尖距离、c 关节链。"""
        metrics = finger_metrics(kps)
        ref = self.open_ref
        out = {}
        for name in FOUR:
            base_reach = ref[name]["reach"]
            base_chain = ref[name]["chain"]
            a = fold_clamp(metrics[name]["angle_ext"] / ANGLE_SPAN["four"])
            r = fold_clamp((base_reach - metrics[name]["reach"]) / (REACH_SPAN * base_reach)) * REACH_GAIN
            c = fold_clamp((base_chain - metrics[name]["chain"]) / (CHAIN_SPAN * base_chain))
            out[name] = {"a": a, "r": fold_clamp(r), "c": c}
        thumb_ref = ref["thumb"]["reach"]
        a = fold_clamp(metrics["thumb"]["angle_ext"] / ANGLE_SPAN["thumb"])
        r = fold_clamp((thumb_ref - metrics["thumb"]["thumb_index"])
                       / (REACH_SPAN * thumb_ref)) * REACH_GAIN
        out["thumb"] = {"a": a, "r": fold_clamp(r), "c": 0.0}
        return out

    def states(self, kps, kps_score=None):
        """{finger: {"curl": 0..1, "folded": bool, "certain": bool[, "why": "low_kps"]}}。

        kps_score 是长度 21 的逐点分数（缺省全 1.0，与旧版逐字节等价）：该指 4 个关节分数的
        最小值 fmin < self.conf_min（config.json 的 finger_kps_min，缺省 0.35）时，即便已标定也判
        certain=False 并带 why="low_kps"——弯指被手掌遮住、关键点塌缩时宁可说「不确定」，
        也不许冒充「伸直」。
        """
        scores = fold_score_array(kps_score)
        cues = self.cues(kps)
        states = {}
        for name in FINGERS:
            cue = cues[name]
            curl = fold_clamp(W_ANGLE * cue["a"] + W_REACH * cue["r"] + W_CHAIN * cue["c"])
            low = fold_finger_fmin(scores, name) < self.conf_min
            state = {
                "curl": round(curl, 4),
                "folded": bool(curl >= FOLD_THRESHOLD),
                "certain": bool(self.calibrated) and not low,
            }
            if low:
                state["why"] = WHY_LOW_KPS
            states[name] = state
        return states
