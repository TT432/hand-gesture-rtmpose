"""官方参考图叠加核对：拉 3–5 张公开手部测试图 → 检测 → PIL 画 21 点与骨架 → _shots/ref-*.png。

图片缓存落 .research/ref_images/；逐图打印一行 JSON，末行打印汇总 JSON。
拿不到官方图时退回本项目 tests/fixtures/hand.png 与 _shots/ctrl-*.png，并在汇总里写明。
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detect_image as di  # noqa: E402
import fold  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, ".research", "ref_images")
SHOTS_DIR = os.path.join(ROOT, "_shots")
MAX_SIDE = 960
WANT = 5
RAW_HAND = "https://raw.githubusercontent.com/open-mmlab/mmpose/main/tests/data/hand_det/"
RAW_MP = "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/tasks/testdata/vision/"
HTTP_TIMEOUT = 60

# 先探官方目录拿真实文件名（任务书里 tests/data/hand_det/*.jpg 实测 404），再按固定候选兜底。
LISTINGS = [
    ("open-mmlab/mmpose", "main", "tests/data/hand_det"),
    ("open-mmlab/mmpose", "main", "tests/data/onehand10k"),
    ("open-mmlab/mmpose", "main", "demo/resources"),
    ("google-ai-edge/mediapipe", "master", "mediapipe/tasks/testdata/vision"),
]
CANDIDATES = [(f"mmpose-hand{i}", RAW_HAND + name) for i, name in enumerate(
    ["hand.jpg", "hand_01.jpg", "hand_02.jpg", "hand1.jpg", "00000000.jpg"])]
CANDIDATES += [
    ("mp-right_hands", RAW_MP + "right_hands.jpg"),
    ("mp-left_hands", RAW_MP + "left_hands.jpg"),
    ("mp-thumb_up", RAW_MP + "thumb_up.jpg"),
    ("mp-victory", RAW_MP + "victory.jpg"),
    ("mp-pointing_up", RAW_MP + "pointing_up.jpg"),
]

HAND_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4),
              (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16),
              (0, 17), (17, 18), (18, 19), (19, 20),
              (5, 9), (9, 13), (13, 17))


def rc_http_get(url):
    """返回 (http 状态或错误串, 字节)；异常不抛出。"""
    req = urllib.request.Request(url, headers={"User-Agent": "gesture-hand-refcheck/1"})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""
    except Exception as exc:  # noqa: BLE001 - 网络不可用等
        return type(exc).__name__, b""


def rc_tree(repo, branch, path, ext=(".jpg", ".png", ".jpeg")):
    """列 GitHub 目录（HTML 页面里内嵌的 tree JSON，绕开 api.github.com 限流）。

    返回 (http, [(name, raw_url)])；不是图片的条目被丢掉。
    """
    url = "https://github.com/%s/tree/%s/%s" % (repo, branch, path)
    status, body = rc_http_get(url)
    if status != 200 or not body:
        return status, []
    html = body.decode("utf-8", "replace")
    found, seen = [], set()
    for name, rel in re.findall(r'"name":"([^"]+)","path":"([^"]+)","contentType":"file"', html):
        if not name.lower().endswith(ext) or name in seen:
            continue
        seen.add(name)
        found.append((name, "https://raw.githubusercontent.com/%s/%s/%s" % (repo, branch, rel)))
    return status, found


def rc_download():
    """按「目录探测 → 固定候选」顺序下载，返回 (attempts, picked)。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    attempts, picked, seen = [], [], set()
    cands = []
    for repo, branch, path in LISTINGS:
        status, items = rc_tree(repo, branch, path)
        attempts.append({"listing": "%s@%s/%s" % (repo, branch, path), "http": status,
                         "images": [n for n, _ in items[:12]]})
        print("目录 %s@%s/%s → HTTP %s，图片 %d 个" % (repo, branch, path, status, len(items)),
              flush=True)
        cands.extend((os.path.splitext(n)[0], u) for n, u in items[:4])
    cands.extend(CANDIDATES)
    for name, url in cands:
        if name in seen:
            continue
        seen.add(name)
        status, blob = rc_http_get(url)
        attempts.append({"name": name, "url": url, "http": status, "bytes": len(blob)})
        if status != 200 or len(blob) < 1024:
            continue
        path = os.path.join(CACHE_DIR, name + (os.path.splitext(url)[1].lower() or ".jpg"))
        with open(path, "wb") as fh:
            fh.write(blob)
        picked.append({"name": name, "path": path, "http": status, "bytes": len(blob)})
        print("下载 %s → %s（%d 字节，HTTP %s）" % (name, path, len(blob), status), flush=True)
        if len(picked) >= WANT:
            break
    return attempts, picked


def rc_overlay(rgb, kps, name):
    """原图上画 21 点 + 骨架，缩放到最长边 960 落盘，返回路径与尺寸。"""
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    side = max(canvas.size)
    line_w = max(2, int(round(side / 320)))
    dot_r = max(3, int(round(side / 180)))
    for a, b in HAND_EDGES:
        draw.line([kps[a][0], kps[a][1], kps[b][0], kps[b][1]], fill=(0, 230, 60), width=line_w)
    for i, point in enumerate(kps):
        x, y = float(point[0]), float(point[1])
        fill = (255, 40, 40) if i == di.WRIST else (255, 235, 0)
        draw.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=fill)
    scale = MAX_SIDE / float(side)
    if scale < 1.0:
        canvas = canvas.resize((max(1, int(round(canvas.width * scale))),
                                max(1, int(round(canvas.height * scale)))),
                               Image.Resampling.BILINEAR)
    os.makedirs(SHOTS_DIR, exist_ok=True)
    path = os.path.join(SHOTS_DIR, "ref-%s.png" % name)
    canvas.save(path)
    return path, list(canvas.size)


def rc_angles(kps):
    """四指外张角（PIP+DIP 两关节和，度）与五指尖到腕距离比（除以手掌尺度）。"""
    m = fold.finger_metrics(kps)
    wrist, palm = kps[fold.WRIST], float(m["palm_scale"])
    tips = {"thumb": fold.THUMB_TIP}
    tips.update({name: fold.FOLD_CHAINS[name][3] for name in fold.FOUR})
    return {"angles": {name: m[name]["angle_ext"] for name in fold.FOUR},
            "tipToWrist": {name: (round(fold.fold_dist((float(kps[i][0]), float(kps[i][1])),
                                                       (float(wrist[0]), float(wrist[1]))) / palm, 4)
                                  if palm > 1e-6 else 0.0) for name, i in tips.items()}}


def rc_check_image(name, path, model, http):
    """单图：带 flip TTA / 不带 flip TTA 各跑一次，画叠加并组装一行 JSON。"""
    import numpy as np
    from PIL import Image

    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    row = {"name": name, "http": http, "size": [int(rgb.shape[1]), int(rgb.shape[0])],
           "hands": 0}
    try:
        kps, meta = di.run_onnx(rgb, model, flip=True)
        kps_plain, _ = di.run_onnx(rgb, model, flip=False)
    except Exception as exc:  # noqa: BLE001
        row["error"] = type(exc).__name__ + ": " + str(exc)[:200]
        return row
    gm = di.gate_metrics(kps, rgb.shape[1], rgb.shape[0])
    gm_plain = di.gate_metrics(kps_plain, rgb.shape[1], rgb.shape[0])
    bad = di.gate_reasons(gm, *di.gate_thresholds())
    row.update({"flipTTA": meta.get("flipTTA"), "hands": 1 if (not bad and len(kps) >= 21) else 0,
                "gate": bad, "bboxScore": gm["bboxScore"],
                "kpsScoreMean": gm["kpsScoreMean"], "kpsScoreMin": gm["kpsScoreMin"],
                "noFlip": {"bboxScore": gm_plain["bboxScore"],
                           "kpsScoreMean": gm_plain["kpsScoreMean"],
                           "kpsScoreMin": gm_plain["kpsScoreMin"]}})
    row.update(rc_angles(kps))
    row["anglesNoFlip"] = rc_angles(kps_plain)["angles"]
    row["bbox"] = gm["bbox"]
    shot, size = rc_overlay(rgb, kps, name)
    row["overlay"] = os.path.relpath(shot, ROOT).replace("\\", "/")
    row["overlaySize"] = size
    return row


def rc_fallback_images():
    """下载全失败时的本地替代素材。"""
    out = []
    hand = os.path.join(ROOT, "tests", "fixtures", "hand.png")
    if os.path.isfile(hand):
        out.append(("local-hand", hand, "local"))
    for entry in sorted(os.listdir(SHOTS_DIR)) if os.path.isdir(SHOTS_DIR) else []:
        if entry.startswith("ctrl-") and entry.lower().endswith(".png"):
            out.append((os.path.splitext(entry)[0], os.path.join(SHOTS_DIR, entry), "local"))
    return out[:WANT]


def rc_delta(model):
    """正样本（tests/fixtures/hand.png）上 flip TTA 相对单路的角度 / 分数 / 坐标变化。"""
    import numpy as np
    from PIL import Image

    path = os.path.join(ROOT, "tests", "fixtures", "hand.png")
    if not os.path.isfile(path):
        return None
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    out = {"image": "tests/fixtures/hand.png"}
    for key, flag in (("plain", False), ("flip", True)):
        kps, meta = di.run_onnx(rgb, model, flip=flag)
        gm = di.gate_metrics(kps, rgb.shape[1], rgb.shape[0])
        out[key] = {"flipTTA": meta.get("flipTTA"), "bboxScore": gm["bboxScore"],
                    "kpsScoreMean": gm["kpsScoreMean"], "kpsScoreMin": gm["kpsScoreMin"],
                    "kps": kps}
        out[key].update(rc_angles(kps))
    d = [((out["flip"]["kps"][i][0] - out["plain"]["kps"][i][0]),
          (out["flip"]["kps"][i][1] - out["plain"]["kps"][i][1])) for i in range(21)]
    out["meanAbsDx"] = round(sum(abs(x) for x, _ in d) / len(d), 2)
    out["meanAbsDy"] = round(sum(abs(y) for _, y in d) / len(d), 2)
    out["maxAbsDx"] = round(max(abs(x) for x, _ in d), 2)
    out["anglesDelta"] = {name: round(out["flip"]["angles"][name] - out["plain"]["angles"][name], 2)
                          for name in out["plain"]["angles"]}
    return out


def main():
    summary = {"ok": False, "images": [], "attempts": [], "source": None, "model": None,
               "error": None, "flipTTA": di.flip_tta_enabled()}
    try:
        model_dir = os.path.join(ROOT, "py", "models")
        model = sorted(f for f in os.listdir(model_dir) if f.lower().endswith(".onnx"))
        model = os.path.join(model_dir, ("end2end.onnx" if "end2end.onnx" in model else model[0]))
        summary["model"] = os.path.basename(model)
        summary["flipDelta"] = rc_delta(model)

        attempts, picked = rc_download()
        summary["attempts"] = attempts
        if picked:
            summary["source"] = "official"
            subjects = [(p["name"], p["path"], str(p["http"])) for p in picked]
        else:
            summary["source"] = "local-fallback(没有拿到官方参考图)"
            subjects = rc_fallback_images()
        for name, path, http in subjects:
            row = rc_check_image(name, path, model, http)
            summary["images"].append(row)
            print(json.dumps(row, ensure_ascii=True), flush=True)
        summary["ok"] = bool(summary["images"]) and all("error" not in r for r in summary["images"])
    except Exception as exc:  # noqa: BLE001
        import traceback
        summary["error"] = type(exc).__name__ + ": " + str(exc)[:300]
        summary["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
