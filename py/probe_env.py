"""gesture-hand 环境探针：打印一行 JSON，报告 python/onnxruntime/providers/cv2/numpy。"""
import json
import platform
import sys


def _ver(mod_name, attr="__version__"):
    try:
        mod = __import__(mod_name)
        return str(getattr(mod, attr, "unknown"))
    except Exception as exc:  # noqa: BLE001 - 探针必须永不抛异常
        return "missing:" + type(exc).__name__ + ":" + str(exc)[:160]


def main():
    providers = []
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        providers = ["error:" + str(exc)[:160]]

    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "pythonFull": platform.python_version(),
                "ort": _ver("onnxruntime"),
                "providers": providers,
                "cv2": _ver("cv2"),
                "numpy": _ver("numpy"),
                "pillow": _ver("PIL"),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
