"""
Train the cheque field detector (YOLO).

Usage
-----
  python src/train.py --data dataset/data.yaml
  python src/train.py --data dataset/data.yaml --model yolo11s.pt --epochs 80 --imgsz 1280

Notes on the defaults
---------------------
* imgsz=1024 : cheque fields are small text regions inside a very wide image
  (SSBI images run from 522x216 up to 3053x1375, aspect ratio ~2.3:1).
  Default 640 squashes the fields too much and recall on `date`/`amount` suffers.
  1024 is the sweet spot for speed vs accuracy; go 1280 if you have VRAM.
* Rotation/shear/perspective augs are ON even though SSBI itself has
  rotation=0.0 everywhere. The training data is perfectly flat and axis-aligned,
  so without these the model will fall over on any real photographed cheque.
* mosaic is reduced -- it stitches 4 images together, which for wide documents
  produces layouts that never occur in reality.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--model", default="yolo11n.pt",
                   help="yolo11n/s/m.pt  (n=fastest, s=good balance, m=best but slow)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8,
                   help="lower to 4 or 2 if you hit CUDA OOM; -1 for auto")
    p.add_argument("--device", default=None,
                   help="'0' for first GPU, 'cpu' to force CPU. Auto-detects if unset.")
    p.add_argument("--workers", type=int, default=4,
                   help="set 0 on Windows if you hit dataloader worker crashes")
    p.add_argument("--name", default="cheque_fields")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"{data_path} not found. Run src/coco_to_yolo.py first."
        )

    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        name=args.name,
        resume=args.resume,
        patience=15,

        # --- augmentation: compensate for SSBI being perfectly clean/flat ---
        degrees=3.0,        # small rotation - scanned cheques are rarely perfect
        translate=0.05,
        scale=0.25,
        shear=2.0,
        perspective=0.0005, # slight keystone, mimics phone photos
        fliplr=0.0,         # NEVER flip: text and layout are direction-dependent
        flipud=0.0,
        mosaic=0.3,         # low: 4-way stitching makes unrealistic documents
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,          # brightness jitter helps with scan exposure variance
    )

    metrics = model.val()
    print("\n=== validation ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50   : {metrics.box.map50:.4f}")
    for i, name in enumerate(model.names.values()):
        try:
            print(f"  {name:14s} mAP50={metrics.box.ap50[i]:.4f}")
        except (IndexError, TypeError):
            pass

    best = Path("runs/detect") / args.name / "weights" / "best.pt"
    print(f"\nBest weights: {best}")
    print(f"Next: python src/predict.py --weights {best} --image path/to/cheque.jpg")


if __name__ == "__main__":
    main()
