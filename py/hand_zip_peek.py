"""只读 zip 元数据窥探：仅取末尾 64KB + 中央目录，列出 zip 内条目名与解压后大小（不下载权重本体）。"""
import json
import re
import struct
import urllib.error
import urllib.request

UA = {"User-Agent": "gesture-hand-probe/1"}
TIMEOUT = 15
TAIL = 65536
ZIPS = [
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
]


def fetch(url, rng):
    req = urllib.request.Request(url, headers=dict(UA, Range=rng))
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.status, resp.headers, resp.read()


def total_size(url):
    _, hdrs, _ = fetch(url, "bytes=0-0")
    m = re.search(r"/(\d+)$", hdrs.get("Content-Range") or "")
    return int(m.group(1)) if m else None


def entries(cd):
    out, i = [], 0
    while i + 46 <= len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        comp, uncomp = struct.unpack("<II", cd[i + 20:i + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[i + 28:i + 34])
        loff = struct.unpack("<I", cd[i + 42:i + 46])[0]
        name = cd[i + 46:i + 46 + nlen].decode("utf-8", "replace")
        out.append({"name": name.rsplit("/", 1)[-1], "comp": comp, "uncomp": uncomp,
                    "loff": loff})
        i += 46 + nlen + elen + clen
    return out


def member_text(url, ent, limit=1500):
    """按中央目录的本地头偏移取该条目的 deflate 数据切片并解压（只读几百字节）。"""
    import zlib
    off = ent["loff"]
    _, _, head = fetch(url, "bytes=%d-%d" % (off, off + 1024))
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = off + 30 + nlen + elen
    _, _, raw = fetch(url, "bytes=%d-%d" % (start, start + ent["comp"] - 1))
    try:
        data = zlib.decompressobj(-15).decompress(raw)
        return data.decode("utf-8", "replace")[:limit]
    except Exception as exc:  # noqa: BLE001
        return "ERR " + repr(exc)[:80]


def peek(url):
    out = {"url": url, "file": url.split("/")[-1], "http": None, "zipBytes": None,
           "entries": [], "err": None}
    try:
        size = total_size(url)
        out["zipBytes"] = size
        if not size:
            out["err"] = "no size from Content-Range"
            return out
        status, _, tail = fetch(url, "bytes=%d-%d" % (max(0, size - TAIL), size - 1))
        out["http"] = status
        pos = tail.rfind(b"PK\x05\x06")
        if pos < 0:
            out["err"] = "no EOCD in tail"
            return out
        cd_size = struct.unpack("<I", tail[pos + 12:pos + 16])[0]
        cd_off = struct.unpack("<I", tail[pos + 16:pos + 20])[0]
        out["cdSize"] = cd_size
        out["cdOffset"] = cd_off
        st, _, cd = fetch(url, "bytes=%d-%d" % (cd_off, cd_off + cd_size - 1))
        out["cdHttp"] = st
        out["entries"] = entries(cd)
        out["end2end"] = [e for e in out["entries"] if "end2end" in e["name"]]
        if "hand" in url and not out["end2end"]:
            out["err"] = "no end2end member"
        if "hand" in url:
            want = {"pipeline.json", "deploy.json", "detail.json"}
            out["meta"] = {e["name"]: member_text(url, e) for e in out["entries"]
                           if e["name"] in want}
    except urllib.error.HTTPError as exc:
        out["http"] = exc.code
        out["err"] = "HTTPError " + str(exc.code)
    except Exception as exc:  # noqa: BLE001
        out["err"] = type(exc).__name__ + ": " + str(exc)[:160]
    return out


def main():
    res = [peek(u) for u in ZIPS]
    with open(".dev/hand_zip_peek.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=True, indent=1)
    print(json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
