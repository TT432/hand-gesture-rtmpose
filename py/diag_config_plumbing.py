"""配置透传自证：DemoApp(cfg) 的阈值是否真的到 gate / fold（不依赖它们各自回读 config.json）。

只跑离线图（tests/fixtures/hand.png），不开摄像头、不建窗口、不写 py/config.json、
不改 py/models/*。末行输出一行 JSON；同一份结果落到 .dev/config-plumbing.json。

四段：
  a 默认 cfg 基线：检出帧数、21 点齐、gate 实际使用的四个阈值；
  b 自定义 cfg：min_area_ratio=0.9 → 拒检；weak_min_score 0.95 vs 0.3 → 弱手判定翻转；
  c 默认路径不受影响：不传 overrides 的 gate/fold 与 py/config.json 完全一致；
  d 缓存正确性：连续两套 overrides 不互相污染，调用方改返回值也不污染缓存。
"""
import json
import os
import sys

PY_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PY_DIR)

import app as app_mod  # noqa: E402
import detect_image as di  # noqa: E402
import fold  # noqa: E402

ROOT = app_mod.ROOT
CONFIG_PATH = os.path.join(PY_DIR, "config.json")
EVIDENCE = os.path.join(ROOT, ".dev", "config-plumbing.json")
CUSTOM_CONFIG = os.path.join(ROOT, ".dev", "diag-config-custom.json")
FRAMES = app_mod.OFFLINE_FRAMES


def diag_read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def diag_file_values():
    raw = diag_read_json(CONFIG_PATH)
    return ({key: float(raw[key]) for key in di.GATE_GEOM_KEYS}, float(raw["finger_kps_min"]), raw)


def diag_run(demo, frames=FRAMES):
    """连跑 frames 帧离线图，返回检出帧数 / 末帧点数 / 丢弃原因 / 弱手帧数。"""
    frame = app_mod.app_load_image_bgr(demo.cfg["offline_image"])
    wall = 0.0
    with_hand = 0
    weak_frames = 0
    dropped = 0
    reasons = []
    last = None
    for i in range(frames):
        wall += app_mod.OFFLINE_STEP_MS
        last = demo.step(frame, i * app_mod.OFFLINE_STEP_MS, wall)
        with_hand += int(last["hands"])
        weak_frames += int(bool(last["weak"]))
        dropped = max(dropped, int(last["dropped"]))
        for why in demo.tracker.gate_reasons:
            if why not in reasons:
                reasons.append(why)
    certain = None
    if last and last["states"]:
        certain = {name: bool(last["states"][name]["certain"]) for name in app_mod.FINGERS}
    return {"frames": frames, "framesWithHand": with_hand,
            "lastHands": int(last["hands"]) if last else 0,
            "kpsCount": int(last["kps"].shape[0]) if last and last["kps"] is not None else 0,
            "droppedMax": dropped, "gateReasons": reasons[:4], "weakFrames": weak_frames,
            "certainLast": certain, "pathLast": last.get("path") if last else None}


def diag_demo(cfg):
    return app_mod.DemoApp(dict(cfg))


def diag_section_a():
    """默认 cfg（backend=cpu、离线图）基线：gate 实际使用的四个阈值取自 DemoApp 自己的透传值。"""
    cfg = app_mod.app_load_config()
    cfg["backend"] = "cpu"
    demo = diag_demo(cfg)
    res = diag_run(demo)
    res.update({"backend": demo.tracker.backend,
                "gateGeom": demo.gate_geom,
                "gateOverrides": demo.gate_overrides,
                "gateThresholds": demo.gate_thresholds,
                "foldConfMin": demo.fold_conf_min,
                "processGateOverrides": di.gate_overrides_get()})
    return res


def diag_section_b(cfg):
    """自定义 cfg：几何硬闸门与弱手软闸门都必须跟着 cfg 变。"""
    raw = diag_read_json(CONFIG_PATH)
    payload = dict(raw)
    payload.update({"mode": "offline_image", "backend": "cpu", "min_area_ratio": 0.9})
    with open(CUSTOM_CONFIG, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    cfg_area = app_mod.app_load_config(".dev/diag-config-custom.json")
    loaded_area = float(cfg_area.get("min_area_ratio", -1))
    demo_area = diag_demo(cfg_area)
    area = diag_run(demo_area)

    cfg_strict = dict(cfg)
    cfg_strict.update({"detect_min_score": 0.999, "weak_min_score": 0.95})
    demo_strict = diag_demo(cfg_strict)
    strict = diag_run(demo_strict)

    cfg_weak = dict(cfg)
    cfg_weak.update({"detect_min_score": 0.999, "weak_min_score": 0.3})
    demo_weak = diag_demo(cfg_weak)
    weak = diag_run(demo_weak)

    cfg_fold = dict(cfg)
    cfg_fold["finger_kps_min"] = 0.9
    demo_fold = diag_demo(cfg_fold)
    return {"areaRatio": {"cfgMinAreaRatioLoaded": loaded_area,
                          "gateGeom": demo_area.gate_geom,
                          "run": area},
            "weakStrict": {"gateGeom": {"weak_min_score": demo_strict.gate_geom["weak_min_score"]},
                           "run": strict},
            "weakLoose": {"gateGeom": {"weak_min_score": demo_weak.gate_geom["weak_min_score"]},
                          "run": weak},
            "fold": {"cfgFingerKpsMin": cfg_fold["finger_kps_min"],
                     "classifierConfMin": demo_fold.clf.conf_min,
                     "foldConfMinCall": fold.fold_conf_min(overrides=cfg_fold["finger_kps_min"])}}


def diag_section_c():
    """默认路径：不传 overrides 时阈值与 py/config.json 完全一致（逐键对比）。"""
    di.gate_overrides_set(None)
    file_geom, file_conf, raw = diag_file_values()
    pure = di.gate_config()
    cfg = app_mod.app_load_config()
    cfg["backend"] = "cpu"
    demo = diag_demo(cfg)
    return {"fileGeom": file_geom, "pureGateGeom": pure, "pureMatchesFile": pure == file_geom,
            "demoGateGeom": demo.gate_geom, "demoMatchesFile": demo.gate_geom == file_geom,
            "fileFoldConfMin": file_conf, "demoFoldConfMin": demo.fold_conf_min,
            "demoFoldMatchesFile": demo.fold_conf_min == file_conf,
            "legacyClassifierConfMin": fold.FoldClassifier().conf_min,
            "legacyFoldMatchesFile": fold.FoldClassifier().conf_min == file_conf,
            "trackerThresholds": {"detectMin": demo.tracker.min_score,
                                  "kpsMin": demo.tracker.kps_min},
            "fileThresholds": {"detectMin": float(raw["detect_min_score"]),
                               "kpsMin": float(raw["kps_min_score"])},
            "defaultConfigKeysAdded": {key: (app_mod.DEFAULT_CONFIG.get(key), float(raw[key]))
                                       for key in app_mod.DEFAULT_CONFIG
                                       if key in ("min_area_ratio", "max_area_ratio",
                                                  "min_tip_spread", "weak_min_score",
                                                  "finger_kps_min")}}


def diag_section_d(metrics, thresholds):
    """缓存正确性：两套 overrides 交替调用，第二次不被第一次污染。"""
    di.gate_overrides_set(None)
    file_geom, file_conf, _ = diag_file_values()
    g1 = di.gate_config(overrides={"min_area_ratio": 0.9})
    g2 = di.gate_config(overrides={"min_area_ratio": 0.001})
    g3 = di.gate_config()
    g4 = di.gate_config(overrides={"min_area_ratio": 0.9})
    g1_before = g1["min_area_ratio"]
    g1["min_area_ratio"] = 0.5            # 调用方改返回值不得污染缓存
    g5 = di.gate_config(overrides={"min_area_ratio": 0.9})
    c1 = fold.fold_conf_min(overrides=0.9)
    c2 = fold.fold_conf_min()
    c3 = fold.fold_conf_min(overrides={"finger_kps_min": 0.9})
    verdict = di.gate_verdict(metrics, thresholds[0], thresholds[1],
                              overrides={"min_area_ratio": 0.9})
    verdict_ok = di.gate_verdict(metrics, thresholds[0], thresholds[1])
    return {"g1": g1_before, "g1MutatedCopy": g1["min_area_ratio"],
            "g2": g2["min_area_ratio"], "g3": g3["min_area_ratio"],
            "g4": g4["min_area_ratio"], "g5": g5["min_area_ratio"],
            "fileAreaRatio": file_geom["min_area_ratio"],
            "c1": c1, "c2": c2, "c3": c3, "fileFoldConfMin": file_conf,
            "verdictOverrideDrop": verdict["drop"], "verdictOverrideBad": verdict["bad"][:2],
            "verdictDefaultDrop": verdict_ok["drop"],
            "checks": {"noContamination": g2["min_area_ratio"] == 0.001 and g4["min_area_ratio"] == 0.9,
                       "cacheHitStable": g5["min_area_ratio"] == 0.9,
                       "fileUnaffected": g3["min_area_ratio"] == file_geom["min_area_ratio"],
                       "foldNoContamination": c1 == 0.9 and c2 == file_conf and c3 == 0.9,
                       "verdictFollowsOverrides": bool(verdict["drop"]) and not verdict_ok["drop"]}}


def main():
    di.gate_overrides_set(None)
    section_a = diag_section_a()
    cfg = app_mod.app_load_config()
    cfg["backend"] = "cpu"
    section_b = diag_section_b(cfg)
    section_c = diag_section_c()

    di.gate_overrides_set(None)
    demo = diag_demo(cfg)
    frame = app_mod.app_load_image_bgr(cfg["offline_image"])
    hands = demo.tracker.detect(frame)
    kps = hands[0]["kps"] if hands else None
    if kps is None:
        metrics = {"bboxScore": 0.0, "kpsScoreMin": 0.0, "chainOverPalm": 0.0,
                   "tipSpreadOverPalm": 0.0, "areaOverFrame": 0.0}
    else:
        metrics = di.gate_metrics(kps, frame.shape[1], frame.shape[0])
    section_d = diag_section_d(metrics, di.gate_thresholds())

    checks = {
        "baselineHands": section_a["framesWithHand"] == FRAMES,
        "baselineKps21": section_a["kpsCount"] == 21,
        "areaRatioLoaded": section_b["areaRatio"]["cfgMinAreaRatioLoaded"] == 0.9,
        "areaRatioRejects": section_b["areaRatio"]["run"]["framesWithHand"] == 0,
        "areaReasonIsGeom": any(r.startswith("areaOverFrame")
                                for r in section_b["areaRatio"]["run"]["gateReasons"]),
        "weakStrictDrops": section_b["weakStrict"]["run"]["framesWithHand"] == 0,
        "weakLooseKeeps": section_b["weakLoose"]["run"]["weakFrames"] == FRAMES,
        "weakLooseUncertain": all(not v for v in (section_b["weakLoose"]["run"]["certainLast"] or {}).values()),
        "foldFollowsCfg": section_b["fold"]["classifierConfMin"] == 0.9,
        "defaultPureMatchesFile": section_c["pureMatchesFile"],
        "defaultDemoMatchesFile": section_c["demoMatchesFile"],
        "legacyFoldMatchesFile": section_c["legacyFoldMatchesFile"],
        "defaultKeysMatchFile": all(pair[0] == pair[1]
                                    for pair in section_c["defaultConfigKeysAdded"].values()),
        "cacheClean": all(section_d["checks"].values()),
    }
    out = {"ok": all(checks.values()), "checks": checks, "a_baseline": section_a,
           "b_custom": section_b, "c_default": section_c, "d_cache": section_d,
           "evidence": os.path.relpath(EVIDENCE, ROOT).replace("\\", "/")}
    with open(EVIDENCE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
