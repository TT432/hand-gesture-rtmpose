"""对照组：用修复前真码 `d601bfb^:py/match.py` 跑同一 S1/S3 流，验证诊断脚本能检出重复命中。

只读 git（git show 到 .dev/），不改产品文件；证据落 .dev/s1_control.json。
"""
import importlib.util
import json
import os
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEV = os.path.join(ROOT, ".dev")
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import match as mt  # noqa: E402
from handedness import hn_compute_handedness  # noqa: E402
from diag_s1s2s3 import CURL_A, STEP_MS, STILL, feat, gesture, pose  # noqa: E402

OUT = {}
OLD_REF = "d601bfb^"


def extract_old():
    path = os.path.join(DEV, "old_match_d601bfb_parent.py")
    p = subprocess.run(["git", "-C", ROOT, "show", OLD_REF + ":py/match.py"],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    if p.returncode != 0:
        raise RuntimeError("git show 失败: " + p.stderr[:300])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(p.stdout)
    spec = importlib.util.spec_from_file_location("old_match", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path, p.stdout


def run(rm_mod, stream, templates, label):
    rm = rm_mod.RollingMatcher()
    hits = []
    for i, kps in enumerate(stream):
        t = i * STEP_MS
        rm.push(rm_mod.frame_feature(kps), t)
        hit = rm.match(templates, label, t)
        if hit:
            hits.append({"t": round(t, 1), "name": hit["template"]["name"],
                         "score": round(hit["score"], 4),
                         "end": hit["end_index"], "winAfter": len(rm.frames)})
    return {"hits": len(hits), "hitTimes": [h["t"] for h in hits], "detail": hits[:8],
            "hasTruncate": hasattr(rm, "truncate"), "refractoryMs": rm.refractory_ms}


def main():
    old, path, src = extract_old()
    OUT["oldRef"] = OLD_REF
    OUT["oldFile"] = os.path.relpath(path, ROOT).replace("\\", "/")
    OUT["oldBytes"] = len(src)
    OUT["oldHasTruncate"] = hasattr(old.RollingMatcher, "truncate")
    OUT["oldMatchSrc"] = [ln for ln in src.splitlines()
                          if "refractory" in ln or "last_at" in ln][:12]
    label = hn_compute_handedness(STILL)["label"]
    gA = gesture()
    tplA = mt.template_from("A", label, [feat(p) for p in gA], duration_ms=990)
    short = gesture(n=10)
    tplA10 = mt.template_from("A10", label, [feat(p) for p in short], duration_ms=330)
    tplB10 = mt.template_from("B10", label, [feat(p) for p in gesture(n=10, peak=0.53)],
                              duration_ms=330)
    OUT["s1_old"] = run(old, [STILL] * 10 + gA + [STILL] * 90, [tplA], label)
    OUT["s3_old"] = run(old, [STILL] * 5 + short + short + [STILL] * 10,
                        [tplA10, tplB10], label)


try:
    main()
except BaseException as exc:  # noqa: BLE001
    OUT["errors"] = [type(exc).__name__ + ": " + str(exc)[:400]]
    OUT["traceback"] = traceback.format_exc()[-1500:]

with open(os.path.join(DEV, "s1_control.json"), "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, ensure_ascii=False, indent=1)
print(json.dumps({
    "oldRef": OUT.get("oldRef"), "oldFile": OUT.get("oldFile"),
    "oldHasTruncate": OUT.get("oldHasTruncate"),
    "s1_old": OUT.get("s1_old"), "s3_old": OUT.get("s3_old"),
    "errors": OUT.get("errors", []), "evidence": ".dev/s1_control.json",
}, ensure_ascii=False), flush=True)
