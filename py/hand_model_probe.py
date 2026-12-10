"""找更小的 hand5 ONNX 候选：探测 onnx_sdk 目录列举能力 + 从 mmpose README 提取官方 zip 文件名。

只做 HTTP 只读探测，落盘仅写 py/models/ 下候选模型。输出一行 JSON。
"""
import json
import re
import urllib.request

SDK_INDEX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
PROBES = [
    ("sdkListV2", SDK_INDEX + "?list-type=2&prefix=rtmpose-s&max-keys=50"),
    ("mpReadme", "https://raw.githubusercontent.com/open-mmlab/mmpose/main/"
                 "projects/rtmpose/README.md"),
    ("rtm2HandCfg", "https://raw.githubusercontent.com/open-mmlab/mmpose/main/"
                    "configs/hand_2d_keypoint/rtmpose/hand5/"
                    "rtmpose_s_hand5_256x256_aic-coco.py"),
]


def get(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "gesture-hand-probe/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"http": resp.status, "bytes": len(b := resp.read()),
                    "body": b}
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "bytes": 0, "body": b"", "err": "HTTPError"}
    except Exception as exc:  # noqa: BLE001
        return {"http": None, "bytes": 0, "body": b"",
                "err": type(exc).__name__ + ": " + str(exc)[:160]}


def main():
    out = {"ok": True, "probes": [], "hand5Zips": [], "zipNames": []}
    for name, url in PROBES:
        r = get(url)
        text = r.pop("body").decode("utf-8", "replace")
        r["name"] = name
        r["url"] = url
        r["chars"] = len(text)
        r["hand5"] = len(re.findall(r"hand5", text, re.I))
        zips = sorted(set(re.findall(r'[\w.\-]*hand5[\w.\-]*?\.zip', text)))
        r["hand5Zips"] = zips[:20]
        allz = sorted(set(re.findall(r'onnx_sdk/([\w.\-]+\.zip)', text)))
        r["onnxSdkZips"] = allz[:20]
        if zips:
            out["hand5Zips"] = sorted(set(out["hand5Zips"]) | set(zips))
        if allz:
            out["zipNames"] = sorted(set(out["zipNames"]) | set(allz))
        r["head"] = text[:180].replace("\n", " ")
        out["probes"].append(r)
    print(json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
