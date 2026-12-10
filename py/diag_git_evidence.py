"""只读 git 取证：HEAD、c932e90/d601bfb 的改动面、APP_MATCH_EVERY_N 与 truncate 的引入提交。

不写产品文件；证据落 .dev/git_evidence.json，末行打印单行 JSON。
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def git(*args):
    p = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    return {"args": list(args), "code": p.returncode,
            "stdout": p.stdout.strip(), "stderr": p.stderr.strip()[:400]}


def main():
    out = {}
    out["head"] = git("log", "--oneline", "-12")
    out["status"] = git("status", "--porcelain")
    out["exists"] = {h: git("cat-file", "-t", h)["code"] == 0 for h in
                     ("d601bfb", "c932e90")}
    out["showStat"] = {h: git("show", "--stat", "--oneline", "--no-renames", h)
                       for h in ("d601bfb", "c932e90")}
    out["whoEveryN"] = git("log", "-S", "APP_MATCH_EVERY_N", "--oneline", "--", "py/app.py")
    out["whoTruncate"] = git("log", "-S", "def truncate", "--oneline", "--", "py/match.py")
    out["whoRefractory"] = git("log", "-S", "该模板还在不应期", "--oneline", "--", "py/match.py")
    out["matchDiff"] = {h: git("show", "--unified=2", h, "--", "py/match.py")
                        for h in ("d601bfb", "c932e90")}
    out["appDiff"] = {h: git("show", "--unified=2", h, "--", "py/app.py")
                      for h in ("d601bfb", "c932e90")}
    out["blame"] = git("blame", "-L", "233,298", "--porcelain", "--", "py/match.py")
    path = os.path.join(HERE, "..", ".dev", "git_evidence.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({
        "head": out["head"]["stdout"].splitlines()[:3],
        "exists": out["exists"],
        "whoEveryN": out["whoEveryN"]["stdout"].splitlines(),
        "whoTruncate": out["whoTruncate"]["stdout"].splitlines(),
        "whoRefractory": out["whoRefractory"]["stdout"].splitlines(),
        "dirty": bool(out["status"]["stdout"]),
        "evidence": ".dev/git_evidence.json",
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
