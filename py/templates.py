"""模板存取：JSON 落盘 + 坏数据清洗。模板字段 id/name/handedness/sequence/duration_ms/created_at。

load() 永不对坏数据抛错：坏条目丢弃、缺 duration_ms 用 len(sequence) * 33 兜底、文件缺失返回 []。
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = "py/templates.json"
FEATURE_DIM = 63
FALLBACK_FRAME_MS = 33


def tpl_resolve(path=None):
    """相对路径按项目根解析（不依赖 cwd），绝对路径原样返回。"""
    raw = DEFAULT_PATH if path is None else str(path)
    return raw if os.path.isabs(raw) else os.path.join(ROOT, raw)


def tpl_is_frame(frame):
    if not isinstance(frame, (list, tuple)) or len(frame) != FEATURE_DIM:
        return False
    for v in frame:
        try:
            value = float(v)
        except (TypeError, ValueError):
            return False
        if value != value:
            return False
    return True


def tpl_clean(template):
    """单条模板清洗；不合格返回 None。"""
    if not isinstance(template, dict):
        return None
    tid = template.get("id")
    name = template.get("name")
    handedness = template.get("handedness")
    sequence = template.get("sequence")
    if not isinstance(tid, str) or not tid:
        return None
    if not isinstance(name, str) or not name:
        return None
    if handedness not in ("left", "right"):
        return None
    if not isinstance(sequence, (list, tuple)) or not sequence:
        return None
    frames = [list(frame) for frame in sequence if tpl_is_frame(frame)]
    if len(frames) != len(sequence):
        return None
    duration = template.get("duration_ms")
    if isinstance(duration, (int, float)) and duration == duration and duration > 0:
        duration_ms = int(round(float(duration)))
    else:
        duration_ms = int(len(frames) * FALLBACK_FRAME_MS)
    created = template.get("created_at")
    return {
        "id": tid,
        "name": name,
        "handedness": handedness,
        "sequence": [[float(v) for v in frame] for frame in frames],
        "duration_ms": duration_ms,
        "created_at": created if isinstance(created, str) else "",
    }


def tpl_normalize(raw):
    """整表清洗：非列表返回 []，坏条目丢弃，保持顺序。"""
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for item in raw:
        clean = tpl_clean(item)
        if clean is not None:
            out.append(clean)
    return out


def load(path=DEFAULT_PATH):
    """读模板列表；文件缺失、JSON 坏、结构坏一律降级为 []（不抛错）。"""
    target = tpl_resolve(path)
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return []
    return tpl_normalize(raw)


def save(templates, path=DEFAULT_PATH):
    """清洗后写回 JSON；返回实际写入的绝对路径。"""
    target = tpl_resolve(path)
    data = tpl_normalize(templates)
    parent = os.path.dirname(target)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return target
