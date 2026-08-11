"""
Run this first. Verifies the environment and that your data is where the
scripts expect it to be.

  python src/check_setup.py
"""

import sys
from pathlib import Path


def ok(msg):
    print(f"  [ OK ] {msg}")


def bad(msg):
    print(f"  [FAIL] {msg}")


def warn(msg):
    print(f"  [warn] {msg}")


def main():
    failures = 0

    print("\n1. Python")
    v = sys.version_info
    if v >= (3, 9):
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        bad(f"Python {v.major}.{v.minor} -- need 3.9+")
        failures += 1

    print("\n2. Packages")
    for mod, label in [
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
        ("cv2", "opencv-python"),
        ("easyocr", "easyocr"),
        ("numpy", "numpy"),
    ]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            ok(f"{label} {ver}")
        except ImportError:
            bad(f"{label} not installed -- run: pip install -r requirements.txt")
            failures += 1

    print("\n3. GPU")
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            warn("No CUDA GPU. Training will work on CPU but will be SLOW "
                 "(hours not minutes). Consider Google Colab for the training step.")
    except ImportError:
        pass

    print("\n4. Data layout")
    checks = [
        (Path("data/ssbi/annotations/instances_train.json"), "train annotations", True),
        (Path("data/ssbi/annotations/instances_val.json"), "val annotations", False),
        (Path("data/ssbi/train"), "train images folder", True),
        (Path("data/ssbi/val"), "val images folder", False),
    ]
    for path, label, required in checks:
        if path.exists():
            if path.is_dir():
                n = len([p for p in path.iterdir() if p.suffix.lower() in
                         {".jpg", ".jpeg", ".png"}])
                ok(f"{label}: {path} ({n} images)")
            else:
                ok(f"{label}: {path}")
        elif required:
            bad(f"{label} MISSING at {path}")
            failures += 1
        else:
            warn(f"{label} not found at {path} (optional -- will auto-split train)")

    print("\n" + "=" * 55)
    if failures:
        print(f"{failures} problem(s) to fix before proceeding.")
        sys.exit(1)
    print("All good. Next:")
    print("  python src/coco_to_yolo.py --train-ann data/ssbi/annotations/instances_train.json \\")
    print("      --images-dir data/ssbi/train --out dataset --split-strategy template")


if __name__ == "__main__":
    main()
