"""只读：列 mmpose hand_2d_keypoint 配置目录，确认是否有比 hand5-M 更小的 s/t 档 hand 关键点模型。"""
import json
import urllib.error
import urllib.request

UA = {"User-Agent": "gesture-hand-probe/1"}
API = "https://api.github.com/repos/open-mmlab/mmpose/contents/configs/hand_2d_keypoint"
DIRS = [
    API,
    API + "/rtmpose",
    API + "/rtmpose/hand5",
    API + "/rtmpose/coco_wholebody_hand",
]


def listdir(url):
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            items = json.loads(resp.read(500000))
            return {"url": url, "http": resp.status,
                    "names": sorted((it["name"], it["type"]) for it in items)}
    except urllib.error.HTTPError as exc:
        return {"url": url, "http": exc.code, "err": "HTTPError " + str(exc.code)}
    except Exception as exc:  # noqa: BLE001
        return {"url": url, "http": None, "err": type(exc).__name__ + ": " + str(exc)[:160]}


def main():
    out = [listdir(u) for u in DIRS]
    with open(".dev/hand_variants.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=True, indent=1)
    print(json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
