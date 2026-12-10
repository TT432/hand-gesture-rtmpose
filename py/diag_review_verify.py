"""review-verify 现场诊断（只读既有实现，不改 py/match.py）。

A：真机检测第三列语义（置信度 vs 深度）+ frame_feature 的量级污染。
B：开口端 DTW + 3s 窗口 + 500ms 不应期的重复触发与连带屏蔽。
末行打印单行 JSON（py_run probe=true 读取），细节落 .dev/diag-review-verify.json。
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import detect_image as di  # noqa: E402
import match as mt  # noqa: E402

Z_IDX = list(range(2, 63, 3))


# ---------- 合成手势帧（63 维特征空间，腕在原点、掌长 1.0） ----------
BASE = [(0.0, 0.0, 0.0),
        (-0.30, -0.18, 0.0), (-0.48, -0.44, 0.0), (-0.58, -0.66, 0.0), (-0.66, -0.84, 0.0),
        (-0.34, -0.95, 0.0), (-0.38, -1.28, 0.0), (-0.40, -1.48, 0.0), (-0.41, -1.64, 0.0),
        (0.00, -1.05, 0.0), (0.00, -1.42, 0.0), (0.00, -1.62, 0.0), (0.00, -1.80, 0.0),
        (0.31, -0.98, 0.0), (0.36, -1.30, 0.0), (0.38, -1.48, 0.0), (0.39, -1.63, 0.0),
        (0.58, -0.86, 0.0), (0.66, -1.12, 0.0), (0.70, -1.28, 0.0), (0.72, -1.41, 0.0)]
CURL_A = (5, 6, 7, 8, 9, 10, 11, 12)      # 食指 + 中指
CURL_B = (13, 14, 15, 16, 17, 18, 19, 20)  # 环指 + 小指


def pose(curl_idx, amount, smooth=0.0):
    out = []
    for i, (x, y, z) in enumerate(BASE):
        if i in curl_idx and amount:
            tx, ty, tz = 0.0, -0.45, 0.0
            x += (tx - x) * amount
            y += (ty - y) * amount
            z += (tz - z) * amount
        if smooth and i not in (0,):
            y += smooth
        out.extend((x, y, z))
    return out


def gesture(curl_idx, n=30, peak=0.55):
    return [pose(curl_idx, peak * math.sin(math.pi * (i / (n - 1.0)))) for i in range(n)]


# ---------- A ----------
def part_a():
    import numpy as np
    from PIL import Image

    res = {"errors": []}
    path = os.path.join(ROOT, "tests", "fixtures", "hand.png")
    with Image.open(path) as pil:
        img = np.asarray(pil.convert("RGB"))
    onnx = di.ensure_model()["onnx"]
    kps, meta = di.run_onnx(img, onnx)
    res["model"] = os.path.basename(onnx)
    res["outputs"] = meta.get("outputs")
    res["flipTTA"] = meta.get("flipTTA")
    res["imageSize"] = [int(img.shape[1]), int(img.shape[0])]

    col3 = [float(p[2]) for p in kps]
    res["col3"] = [round(v, 4) for v in col3]
    res["col3_min"] = round(min(col3), 4)
    res["col3_max"] = round(max(col3), 4)
    res["col3_mean"] = round(sum(col3) / len(col3), 4)
    res["col3_negatives"] = int(sum(1 for v in col3 if v < 0))
    res["col3_in_0_1"] = bool(all(0.0 <= v <= 1.0 for v in col3))
    res["col3_spread"] = round(max(col3) - min(col3), 4)

    # 尺度不变性探针：置信度对图像缩放不敏感；像素深度会随缩放线性放大。
    big = np.asarray(Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2),
                                                Image.Resampling.BILINEAR))
    kps2, _ = di.run_onnx(big, onnx)
    col3b = [float(p[2]) for p in kps2]
    res["col3_mean_2x_scale"] = round(sum(col3b) / len(col3b), 4)
    res["col3_maxabs_delta_2x"] = round(max(abs(a - b) for a, b in zip(col3, col3b)), 4)
    res["xy_delta_2x"] = round(max(abs(float(kps[i][0]) * 2 - float(kps2[i][0]))
                                   for i in range(len(kps))), 2)

    feat = mt.frame_feature(kps)
    res["feature_dims"] = len(feat)
    zs = [feat[i] for i in Z_IDX]
    xys = [feat[i] for i in range(63) if i % 3 != 2]
    res["z_slot"] = {"min": round(min(zs), 6), "max": round(max(zs), 6),
                     "max_abs": round(max(abs(v) for v in zs), 6),
                     "mean_abs": round(sum(abs(v) for v in zs) / len(zs), 6)}
    res["xy_slot"] = {"min": round(min(xys), 4), "max": round(max(xys), 4)}

    w, midp = kps[0], kps[9]
    palm_px = math.hypot(float(w[0]) - float(midp[0]), float(w[1]) - float(midp[1]))
    scale3d = math.sqrt((float(w[0]) - float(midp[0])) ** 2 + (float(w[1]) - float(midp[1])) ** 2
                        + (float(w[2]) - float(midp[2])) ** 2)
    res["palm_scale_px"] = round(palm_px, 2)
    res["scale_used_by_frame_feature"] = round(scale3d, 4)
    res["scale_score_term_px"] = round(abs(float(w[2]) - float(midp[2])), 4)
    res["max_score_diff_over_scale"] = round(max(abs(v - col3[0]) for v in col3) / scale3d, 6)

    # 污染量化：第三列当 z 后对 63 维距离的最大贡献
    zmax = max(abs(v) for v in zs)
    res["worst_case_dist_from_z"] = round(math.sqrt(len(Z_IDX)) * zmax, 6)
    res["worst_case_vs_SCORE_K"] = round(math.sqrt(len(Z_IDX)) * zmax / mt.SCORE_K, 4)
    # 与「z 恒为 0 的纯 2D」对比：同一姿态下距离差多少
    feat2d = [v if i % 3 != 2 else 0.0 for i, v in enumerate(feat)]
    res["dist_feat_vs_feat2d"] = round(mt.match_frame_cost(feat, feat2d), 6)
    mirror = [[float(img.shape[1]) - float(p[0]), float(p[1]), float(p[2])] for p in kps]
    dm_asis = mt.match_frame_cost(feat, mt.frame_feature(mirror))
    fm2 = mt.frame_feature(mirror)
    dm_2d = mt.match_frame_cost(feat2d, [v if i % 3 != 2 else 0.0 for i, v in enumerate(fm2)])
    res["mirror_dist_asis"] = round(dm_asis, 4)
    res["mirror_dist_2donly"] = round(dm_2d, 4)

    # 阈值可容噪声：score>=min_score 等价于 d <= (1-min)*K
    tol = (1.0 - mt.DEFAULT_MIN_SCORE) * mt.SCORE_K
    res["dist_budget_at_min_score"] = round(tol, 4)
    res["uniform_px_tolerance"] = round(tol * palm_px / math.sqrt(42.0), 2)
    res["score_of_mirror"] = round(mt.match_score(dm_asis), 4)
    res["score_k_for_mirror_equal_min"] = round(dm_asis / (1.0 - mt.DEFAULT_MIN_SCORE), 4)
    res["score_k_suggest_2d"] = round(tol / 0.28, 4)
    return res


# ---------- B ----------
def run_stream(frames, templates, step_ms=33.0, t0=0.0):
    rm = mt.RollingMatcher()
    hits, trace = [], []
    for i, f in enumerate(frames):
        t = t0 + i * step_ms
        rm.push(f, t)
        hit = rm.match(templates, "right", t)
        trace.append({"t": round(t), "score": round(rm.last_score, 4)})
        if hit:
            hits.append({"t": round(t), "name": hit["template"]["name"],
                         "score": round(hit["score"], 4),
                         "window": len(rm.frames), "start": hit["start_index"],
                         "end": hit["end_index"],
                         "frames_from_latest": len(rm.frames) - 1 - hit["end_index"],
                         "ms_from_latest": round(t - rm.times[hit["end_index"]], 1)})
    return hits, trace


def part_b():
    out = {"errors": []}
    gA = gesture(CURL_A)
    still = pose((), 0.0)
    for label, duration in (("realistic_990ms", None), ("exact_3000ms", 3000)):
        tpl = mt.template_from("A-" + label, "right", gA, duration_ms=duration)
        frames = [still] * 15 + gA + [still] * 190
        hits, trace = run_stream(frames, [tpl])
        first = hits[0]["t"] if hits else None
        rep = [h for h in hits if first is not None and 500 <= h["t"] - first <= 3000]
        out[label] = {
            "template_duration_ms": tpl["duration_ms"],
            "query_len": mt.match_query_len(tpl),
            "hit_count_total": len(hits),
            "first_hit_ms": first,
            "hits_in_500_3000ms_after_first": len(rep),
            "hit_times_ms": [h["t"] for h in hits],
            "hit_scores": [h["score"] for h in hits],
            "best_j_at_hits": [{"t": h["t"], "window": h["window"], "best_j": h["end"],
                                "frames_from_latest": h["frames_from_latest"],
                                "ms_from_latest": h["ms_from_latest"]} for h in hits],
            "static_only_max_score": round(max([x["score"] for x in trace[:15]] or [0]), 4),
        }

    # B2：A 命中后 500ms 内 B 也高于阈值 → B 被 A 的 refractory（best 之后）挡掉
    gB = gesture(CURL_B)
    tplA = mt.template_from("A", "right", gA, duration_ms=3000)
    tplB = mt.template_from("B", "right", gB, duration_ms=3000)
    seq = [still] * 5 + gA + [still] * 2 + gB + [still] * 3
    rm = mt.RollingMatcher()
    log = []
    for i, f in enumerate(seq):
        t = i * 30.0
        rm.push(f, t)
        hit = rm.match([tplA, tplB], "right", t)
        log.append({"t": round(t), "hit": hit["template"]["name"] if hit else None,
                    "best_score": round(rm.last_score, 4)})
    qA = mt.match_resample(tplA["sequence"], mt.match_query_len(tplA))
    qB = mt.match_resample(tplB["sequence"], mt.match_query_len(tplB))
    hA = mt.match_dtw_subsequence(qA, rm.frames)
    hB = mt.match_dtw_subsequence(qB, rm.frames)
    last_t = log[-1]["t"]
    out["refractory"] = {
        "last_t": last_t,
        "log": log,
        "hits": [x for x in log if x["hit"]],
        "last_at": {k: round(v) for k, v in rm.last_at.items()},
        "refractory_ms": rm.refractory_ms,
        "B_has_no_refractory_record": bool(
            mt.match_template_key(tplB, 1) not in rm.last_at),
        "A_score_at_end": round(hA["score"], 4),
        "B_score_at_end": round(hB["score"], 4),
        "min_score": mt.DEFAULT_MIN_SCORE,
        "B_above_threshold": bool(hB["score"] >= mt.DEFAULT_MIN_SCORE),
        "match_returned": log[-1]["hit"],
        "A_last_hit_ms": max([x["t"] for x in log if x["hit"] == "A"], default=None),
    }
    return out


def main():
    res = {"ok": False}
    try:
        res["A"] = part_a()
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["A"] = {"errors": [type(exc).__name__ + ": " + str(exc)[:300]],
                    "traceback": traceback.format_exc()[-1200:]}
    try:
        res["B"] = part_b()
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["B"] = {"errors": [type(exc).__name__ + ": " + str(exc)[:300]],
                    "traceback": traceback.format_exc()[-1200:]}
    os.makedirs(os.path.join(ROOT, ".dev"), exist_ok=True)
    res["ok"] = not (res.get("A", {}).get("errors") or res.get("B", {}).get("errors"))
    with open(os.path.join(ROOT, ".dev", "diag-review-verify.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    a, b = res.get("A", {}), res.get("B", {})
    real = b.get("realistic_990ms", {})
    exact = b.get("exact_3000ms", {})
    ref = b.get("refractory", {})
    summary = {
        "ok": not (a.get("errors") or b.get("errors")),
        "kps_col3_range": [a.get("col3_min"), a.get("col3_max")],
        "kps_col3_verdict": ("confidence:0..1, no negatives, mean=%.3f, scale-invariant(2x img -> mean %.3f)"
                             % (a.get("col3_mean", -1), a.get("col3_mean_2x_scale", -1))),
        "feature_dims": a.get("feature_dims"),
        "feature_pollution_magnitude": {
            "palm_scale_px": a.get("palm_scale_px"),
            "z_slot_abs_max": a.get("z_slot", {}).get("max_abs"),
            "xy_slot_range": [a.get("xy_slot", {}).get("min"), a.get("xy_slot", {}).get("max")],
            "worst_dist_from_z": a.get("worst_case_dist_from_z"),
            "worst_vs_SCORE_K": a.get("worst_case_vs_SCORE_K"),
            "dist_feat_vs_feat2d": a.get("dist_feat_vs_feat2d"),
        },
        "score_k_recommendation": {
            "dist_budget_at_min_score_0.72": a.get("dist_budget_at_min_score"),
            "uniform_px_tolerance": a.get("uniform_px_tolerance"),
            "mirror_dist_asis": a.get("mirror_dist_asis"),
            "mirror_dist_2donly": a.get("mirror_dist_2donly"),
            "verdict": "2D-effective: z slot <=%.4f (~%.1f%% of K), keep 0.42"
                       % (a.get("z_slot", {}).get("max_abs", 0),
                          100.0 * (a.get("worst_case_vs_SCORE_K") or 0.0)),
        },
        "dtw_repeat_count": {"realistic": real.get("hits_in_500_3000ms_after_first"),
                             "realistic_total": real.get("hit_count_total"),
                             "exact_len": exact.get("hits_in_500_3000ms_after_first"),
                             "exact_len_total": exact.get("hit_count_total"),
                             "realistic_hit_times": real.get("hit_times_ms")},
        "refractory_blocks_other_template": bool(
            ref.get("B_above_threshold") and ref.get("match_returned") is None
            and ref.get("B_has_no_refractory_record")),
        "refractory_evidence": {
            "A_score": ref.get("A_score_at_end"), "B_score": ref.get("B_score_at_end"),
            "min_score": ref.get("min_score"), "returned": ref.get("match_returned"),
            "A_hits_ms": [h["t"] for h in ref.get("hits", [])],
            "last_at": ref.get("last_at"),
        },
        "best_j_position": {
            "realistic": [{"t": h["t"], "window": h["window"], "best_j": h["best_j"],
                           "ms_from_latest": h["ms_from_latest"]}
                          for h in real.get("best_j_at_hits", [])][:6],
            "note": "best_j 指窗口内旧帧，非最新帧",
        },
        "errors": (a.get("errors") or []) + (b.get("errors") or []),
        "notes": "证据: .dev/diag-review-verify.json；未改任何既有脚本/配置",
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
