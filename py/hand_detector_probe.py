"""只读 HTTP 探测：mmpose / mmdeploy 文本里找 hand 检测器线索，并对候选链接做 1KB Range 探测。

不下载权重本体、不落盘模型；详细证据写 .dev/hand_detector_probe.json，stdout 打紧凑 JSON。
"""
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "gesture-hand-probe/1"}
TIMEOUT = 12
TEXT_CAP = 1_500_000
MAX_LINES = 20
MAX_PROBE = 45
RAW = "https://raw.githubusercontent.com/open-mmlab/mmpose/main/"

SOURCES = [
    ("mmpose_readme", RAW + "README.md", None),
    ("rtmpose_readme", RAW + "projects/rtmpose/README.md", RAW + "projects/rtmpose/README_EN.md"),
    ("mmpose_modelzoo", RAW + "docs/en/model_zoo/README.md", None),
    ("mmdeploy_readme", "https://raw.githubusercontent.com/open-mmlab/mmdeploy/main/README.md", None),
    ("hand5_zoo_md", RAW + "configs/hand_2d_keypoint/rtmpose/hand5/rtmpose_hand5.md", None),
]

LISTING = [
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/",
]

GH_DIRS = [
    "https://api.github.com/repos/open-mmlab/mmpose/contents/configs/hand_2d_keypoint/rtmpose",
    "https://api.github.com/repos/open-mmlab/mmpose/contents/configs/hand_2d_keypoint/rtmpose/hand5",
]

# 外部建议「RTMDet-nano-hand + onnx 直链」的实证对象：mmpose rtmpose README hand 表格原文链接
KEY_URLS = [
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmdet_nano_8xb32-300e_hand-267f9c8f.pth",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
    # 已用 hand5 M 的 onnx_sdk 包名形态（用于对照 s/t 是否存在）
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb5940_20221230.zip",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-s_simcc-hand5_pt-aic-coco_210e-256x256-00000000_20221230.zip",
]

URL_RE = re.compile(r"https?://[^\s\)\"'<>\]\[]+")
DL_RE = re.compile(r"\.(zip|onnx|pth)(\?|$)", re.I)
HAND_RE = re.compile(r"hand", re.I)
DET_RE = re.compile(r"detector|rtmdet|det_", re.I)
MODEL_RE = re.compile(r"rtmdet[\w\-]*|rtmpose[\w\-]*|hand[\w\-]*", re.I)


def http_text(url):
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read(TEXT_CAP)
            return {"http": resp.status, "bytes": len(raw),
                    "text": raw.decode("utf-8", "replace")}
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "bytes": 0, "text": "", "err": "HTTPError " + str(exc.code)}
    except Exception as exc:  # noqa: BLE001
        return {"http": None, "bytes": 0, "text": "",
                "err": type(exc).__name__ + ": " + str(exc)[:160]}


def sniff(head, name):
    tags = []
    if head[:4] == b"PK\x03\x04":
        tags.append("zip")
    low = head.lower()
    if b"onnx" in low:
        tags.append("onnx-mark")
    if b"pytorch" in low:
        tags.append("pytorch-mark")
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    kind = {"zip": "zip", "onnx": "onnx", "pth": "pth(torch)"}.get(ext, "unknown")
    if ext == "zip" and b"onnx" in low:
        kind = "zip(前1KB含 onnx 字样)"
    return {"ext": ext, "kind": kind, "tags": tags, "headHex": head[:8].hex(),
            "headText": head[:100].decode("latin-1").replace("\n", " ")}


def probe(url):
    name = url.split("/")[-1].split("?")[0]
    out = {"url": url, "file": name, "http": None, "sizeBytes": None, "ctype": None,
           "rangeBytes": 0, "err": None}
    req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-1023"))
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            head = resp.read(1024)
            out["http"] = resp.status
            out["ctype"] = resp.headers.get("Content-Type")
            out["rangeBytes"] = len(head)
            cr = resp.headers.get("Content-Range") or ""
            m = re.search(r"/(\d+)$", cr)
            out["contentRange"] = cr or None
            out["sizeBytes"] = int(m.group(1)) if m else resp.headers.get("Content-Length")
            out["sniff"] = sniff(head, name)
    except urllib.error.HTTPError as exc:
        out["http"] = exc.code
        out["err"] = "HTTPError " + str(exc.code)
    except Exception as exc:  # noqa: BLE001
        out["err"] = type(exc).__name__ + ": " + str(exc)[:160]
    return out


def grep_source(name, url):
    r = http_text(url)
    text = r.pop("text")
    hits, det_lines, models, urls, hand_urls = [], [], [], [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if HAND_RE.search(s) and DET_RE.search(s) and len(hits) < MAX_LINES:
            hits.append(s[:900])
        elif DET_RE.search(s) and len(det_lines) < MAX_LINES:
            det_lines.append(s[:900])
        models.extend(MODEL_RE.findall(s))
    for u in URL_RE.findall(text):
        u = u.rstrip(".,;:)")
        if DL_RE.search(u):
            urls.append(u)
            if "hand" in u.lower() or "rtmdet" in u.lower():
                hand_urls.append(u)
    r.update({"name": name, "url": url, "chars": len(text),
              "handAndDetectorLines": hits, "detectorLines": det_lines,
              "handUrls": sorted(set(hand_urls))[:25],
              "modelTokens": sorted(set(m.lower() for m in models))[:40],
              "downloadUrls": urls[:60]})
    return r


def main():
    t0 = time.time()
    out = {"ok": True, "sources": [], "listing": [], "ghDirs": {},
           "candidates": [], "errors": []}
    for name, url, fb in SOURCES:
        src = grep_source(name, url)
        if src.get("http") == 404 and fb:
            fb_src = grep_source(name + "_fallback", fb)
            fb_src["fallbackOf"] = url
            if fb_src.get("http") == 200:
                src = fb_src
        if src.get("http") != 200:
            out["errors"].append({"source": name, "http": src.get("http"), "err": src.get("err")})
        out["sources"].append(src)

    cand = {u: {"from": ["seed"]} for u in KEY_URLS}
    for src in out["sources"]:
        for u in src.get("handUrls", []):
            cand.setdefault(u, {"from": []})["from"].append(src["name"] + ":hand")
        for u in src.get("downloadUrls", []):
            cand.setdefault(u, {"from": []})["from"].append(src["name"])

    def listing_probe(url):
        r = http_text(url)
        text = r.pop("text")
        zips = sorted(set(re.findall(r"[\w.\-]+\.zip", text)))
        return {"url": url, "http": r.get("http"), "err": r.get("err"), "chars": len(text),
                "handZips": [z for z in zips if re.search(r"hand", z, re.I)][:40],
                "rtmdetZips": [z for z in zips if re.search(r"rtmdet", z, re.I)][:40]}

    for res in map(listing_probe, LISTING):
        out["listing"].append(res)
        for z in res["handZips"] + res["rtmdetZips"]:
            cand.setdefault("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                            "onnx_sdk/" + z, {"from": []})["from"].append("onnx_sdk_listing")

    for gurl in GH_DIRS:
        r = http_text(gurl)
        try:
            names = sorted(it["name"] for it in json.loads(r.get("text") or "[]"))
        except Exception as exc:  # noqa: BLE001
            names = None
            out["errors"].append({"source": gurl, "err": "parse " + repr(exc)[:100],
                                  "http": r.get("http")})
        out["ghDirs"][gurl.split("/contents/")[-1]] = {"http": r.get("http"), "names": names}

    def prio(u):
        ul = u.lower()
        return (0 if ("rtmdet" in ul and "hand" in ul) else
                1 if ("rtmpose" in ul and "hand" in ul) else
                2 if ("hand" in ul or "rtmdet" in ul) else 3)

    names = sorted(cand, key=lambda u: (prio(u), u))[:MAX_PROBE]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(probe, names))
    for res in results:
        res["from"] = sorted(set(cand[res["url"]]["from"]))
        out["candidates"].append(res)
    out["probeCount"] = len(results)
    out["candidateTotal"] = len(cand)
    out["truncatedCandidates"] = len(cand) > MAX_PROBE
    out["seconds"] = round(time.time() - t0, 1)

    with open(".dev/hand_detector_probe.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=True, indent=1)
    brief = {
        "ok": True, "seconds": out["seconds"],
        "sources": [{"name": s["name"], "http": s.get("http"), "bytes": s.get("bytes"),
                     "handDetLines": len(s.get("handAndDetectorLines", [])),
                     "handUrls": s.get("handUrls", [])[:6], "err": s.get("err")}
                    for s in out["sources"]],
        "handDetLines": [ln for s in out["sources"] for ln in s.get("handAndDetectorLines", [])][:4],
        "ghDirs": out["ghDirs"],
        "listing": out["listing"],
        "candidates": [{"file": c.get("file"), "http": c["http"], "sizeBytes": c["sizeBytes"],
                        "ctype": c["ctype"], "kind": (c.get("sniff") or {}).get("kind"),
                        "tags": (c.get("sniff") or {}).get("tags"), "err": c["err"],
                        "from": c["from"][:2]} for c in out["candidates"]],
        "probeCount": out["probeCount"], "candidateTotal": out["candidateTotal"],
        "errors": out["errors"], "detailFile": ".dev/hand_detector_probe.json",
    }
    print(json.dumps(brief, ensure_ascii=True))


if __name__ == "__main__":
    main()
