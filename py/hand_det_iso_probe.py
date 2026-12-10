"""隔离「合成方式」的哪个变量决定检测成败：底色 / 画布长宽比 / 旋转 / 手占画面比例。

全部按「裁到手邻域再贴」同一套配方（与 py/hand_detect_two.py 的 fixture 配方一致），只逐项换一个变量：
  E 纯色 114 底 + 482x618 画布 + 0.90/1.10 + 不旋转   ← 旧 fixture 的配方（原失败样本）
  F 模糊自然底 + 482x618 + 0.90/1.10 + 不旋转
  G 模糊自然底 + 482x618 + 0.90/1.10 + 旋转 +12/-15
  H 模糊自然底 + 880x660 + 0.90/1.10 + 不旋转
  I 纯色 114 底 + 880x660 + 0.90/1.10 + 不旋转
  J 模糊自然底 + 880x660 + 0.85/1.20 + 旋转 +12/-15
每例报「两只真值手各自的最佳 IoU 与分数」与命中数，用于给出「怎样合成才不冤枉检测器」的结论。
复用 py/hand_det_raw_probe.py 的 helper。末行打印紧凑 JSON，全量落 .dev/hand_det_iso_report.json。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402

import detect_image as di                             # noqa: E402
import hand_det_raw_probe as rp                       # noqa: E402

DEV = os.path.join(ROOT, ".dev")
REPORT = os.path.join(DEV, "hand_det_iso_report.json")
DET = os.path.join(ROOT, "py", "models", "rtmdet_hand.onnx")
POSE = os.path.join(ROOT, "py", "models", "end2end.onnx")
IMG = os.path.join(ROOT, "tests", "fixtures", "hand.png")
GAP, MARGIN = 24, 0.05


def build(backdrop, canvas_wh, scales, angles, crop, ref, crect):
    """按给定配方拼图，返回 (图, 真值框列表, 说明)。"""
    cw, ch = canvas_wh
    if backdrop == "flat":
        canvas = np.full((ch, cw, 3), rp.PADV, dtype=np.uint8)
    else:
        canvas = rp.blur_bg(SRC_BASE, (cw, ch))
    truths, pastes, x = [], [], 0
    for scale, ang in zip(scales, angles):
        tnw = max(1, int(round(crop.shape[1] * scale)))
        tnh = max(1, int(round(crop.shape[0] * scale)))
        tile = np.asarray(Image.fromarray(crop).resize((tnw, tnh), Image.Resampling.BILINEAR))
        lbox = [(ref[0] - crect[0]) * scale, (ref[1] - crect[1]) * scale,
                (ref[2] - crect[0]) * scale, (ref[3] - crect[1]) * scale]
        if ang:
            tile, lbox = rp.rot_tile(tile, lbox, ang)
        pb = rp.paste(canvas, tile, x, 0)
        truths.append([pb[0] + lbox[0], pb[1] + lbox[1], pb[0] + lbox[2], pb[1] + lbox[3]])
        pastes.append({"scale": scale, "angle": ang, "pasteRect": pb,
                       "tileSize": [int(tile.shape[1]), int(tile.shape[0])]})
        x += tile.shape[1] + GAP
    return canvas, truths, pastes


SRC_BASE = None
CROP_CACHE = {}


def main():
    global SRC_BASE
    res = {"ok": False, "errors": [], "cases": {}, "recipe": {}, "notes": []}
    try:
        with Image.open(IMG) as pil:
            SRC_BASE = np.asarray(pil.convert("RGB"))
        h, w = SRC_BASE.shape[:2]
        kps, _ = di.run_onnx(SRC_BASE, POSE, flip=False)
        xs, ys = [k[0] for k in kps], [k[1] for k in kps]
        ref = [min(xs), min(ys), max(xs), max(ys)]
        bw, bh = ref[2] - ref[0], ref[3] - ref[1]
        x0, y0 = max(0, int(round(ref[0] - bw * MARGIN))), max(0, int(round(ref[1] - bh * MARGIN)))
        x1, y1 = min(w, int(round(ref[2] + bw * MARGIN))), min(h, int(round(ref[3] + bh * MARGIN)))
        crop = SRC_BASE[y0:y1, x0:x1]
        crect = [x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]]
        CROP_CACHE.update({"crop": crop, "ref": ref, "crect": crect})
        res["recipe"] = {"source": "tests/fixtures/hand.png", "size": [int(w), int(h)],
                         "refBbox": [round(v, 1) for v in ref], "cropRect": crect,
                         "cropSize": [int(crop.shape[1]), int(crop.shape[0])]}

        specs = [("E_flat_482x618_s90_110_rot0", "flat", (482, 618), (0.90, 1.10), (0, 0)),
                 ("F_blur_482x618_s90_110_rot0", "blur", (482, 618), (0.90, 1.10), (0, 0)),
                 ("G_blur_482x618_s90_110_rot", "blur", (482, 618), (0.90, 1.10), (12, -15)),
                 ("H_blur_880x660_s90_110_rot0", "blur", (880, 660), (0.90, 1.10), (0, 0)),
                 ("I_flat_880x660_s90_110_rot0", "flat", (880, 660), (0.90, 1.10), (0, 0)),
                 ("J_blur_880x660_s85_120_rot", "blur", (880, 660), (0.85, 1.20), (12, -15))]
        det = rp.Det(DET)
        for tag, backdrop, cwh, scales, angles in specs:
            img, truths, pastes = build(backdrop, cwh, scales, angles, crop, ref, crect)
            names = ["%s %.2fx %+ddeg" % (backdrop, s, a) for s, a in zip(scales, angles)]
            rec, _ = rp.case_of(det, tag, img, truths, names, topk=3)
            rec["backdrop"], rec["canvas"] = backdrop, list(cwh)
            rec["pastes"] = pastes
            rec["handShareInCanvas"] = [round((t[2] - t[0]) / cwh[0], 3) for t in truths]
            res["cases"][tag] = rec
            fn = os.path.join(DEV, "fixtures", tag + ".png")
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            Image.fromarray(img).save(fn)
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["errors"].append(type(exc).__name__ + ": " + str(exc)[:400])
        res["traceback"] = traceback.format_exc()[-1500:]

    # K 贴图位置敏感性：同一配方（J）只平移贴图坐标，看分数波动幅度
    try:
        det = rp.Det(DET)
        cw, ch = 880, 660
        crop, ref, crect = (CROP_CACHE["crop"], CROP_CACHE["ref"], CROP_CACHE["crect"])
        res["placement"] = {}
        for name, pos in (("P1_side_by_side", ((0, 0), (256, 0))),
                          ("P2_diag_low", ((40, 120), (450, 60))),
                          ("P3_diag_deep", ((120, 200), (520, 170))),
                          ("P4_far", ((200, 60), (620, 230)))):
            canvas = rp.blur_bg(SRC_BASE, (cw, ch))
            truths = []
            for (scale, ang), (px_, py_) in zip(((0.85, 12), (1.20, -15)), pos):
                tnw = max(1, int(round(crop.shape[1] * scale)))
                tnh = max(1, int(round(crop.shape[0] * scale)))
                tile = np.asarray(Image.fromarray(crop).resize((tnw, tnh), Image.Resampling.BILINEAR))
                lbox = [(ref[0] - crect[0]) * scale, (ref[1] - crect[1]) * scale,
                        (ref[2] - crect[0]) * scale, (ref[3] - crect[1]) * scale]
                tile, lbox = rp.rot_tile(tile, lbox, ang)
                pb = rp.paste(canvas, tile, px_, py_)
                truths.append([pb[0] + lbox[0], pb[1] + lbox[1], pb[0] + lbox[2], pb[1] + lbox[3]])
            rec, _ = rp.case_of(det, name, canvas, truths, ["0.85x +12", "1.20x -15"], topk=2)
            res["placement"][name] = {"scoreMax": rec["scoreMax"], "handsHit": rec["handsHit"],
                                      "perTruth": [{"iou": t["bestIou"], "score": t["score"]}
                                                   for t in rec["perTruth"]]}
    except Exception as exc:  # noqa: BLE001
        res["errors"].append("placement: " + type(exc).__name__ + ": " + str(exc)[:300])

    # L 多窗口扫描能否救回旧 fixture（E）里那只小的
    try:
        det = rp.Det(DET)
        tag = "E_flat_482x618_s90_110_rot0"
        fn = os.path.join(DEV, "fixtures", tag + ".png")
        with Image.open(fn) as pil:
            img = np.asarray(pil.convert("RGB"))
        truths = [t["truth"] for t in res["cases"][tag]["perTruth"]]
        t_scan = __import__("time").perf_counter()
        wins, raw, keep = rp.scan(det, img)
        scan_ms = round((__import__("time").perf_counter() - t_scan) * 1000.0, 1)
        res["scan_E"] = {"fixture": os.path.relpath(fn, ROOT).replace("\\", "/"),
                         "nWindows": len(wins), "scanMs": scan_ms,
                         "msPerWindow": round(scan_ms / max(1, len(wins)), 2),
                         "nBoxesGe0_10": len(raw), "nAfterNms": len(keep),
                         "perTruth": [{"truth": [round(v, 1) for v in t],
                                       "bestIou": round(max((rp.iou(b, t) for b in keep), default=0.0), 3),
                                       "scoreAtBest": round(max((b[4] for b in keep
                                                                 if rp.iou(b, t) >= 0.4), default=0.0), 4)}
                                      for t in truths],
                         "topRows": [{"bbox": [round(v, 1) for v in b[:4]], "score": round(b[4], 4),
                                      "win": b[5]} for b in keep[:5]]}
    except Exception as exc:  # noqa: BLE001
        res["errors"].append("scan_E: " + type(exc).__name__ + ": " + str(exc)[:300])

    try:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as exc:
        res["errors"].append("report write: %s" % exc)

    brief = {"ok": res["ok"], "errors": res["errors"], "cases": {
        k: {"canvas": v["canvas"], "backdrop": v["backdrop"], "scoreMax": v["scoreMax"],
            "n_ge_0_10": v["n_ge_0_10"], "handsHit": v["handsHit"],
            "shareW": v["handShareInCanvas"],
            "perTruth": [{"iou": t["bestIou"], "score": t["score"], "name": t["name"]}
                         for t in v["perTruth"]]}
        for k, v in res.get("cases", {}).items()}}
    brief["placement"] = res.get("placement", {})
    brief["scan_E"] = res.get("scan_E", {})
    print(json.dumps(brief, ensure_ascii=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
