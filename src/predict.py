"""
End-to-end cheque parser: image -> structured JSON (+ annotated preview image).

Pipeline
--------
  1. YOLO detects the 5 trained fields (signature, amount, amount_words, date, payee)
  2. Each detected box is cropped and OCR'd individually
  3. A full-page OCR pass feeds heuristics for bank name / account no / cheque no / MICR
  4. Everything is merged into one JSON record

Usage
-----
  python src/predict.py --weights runs/detect/cheque_fields/weights/best.pt \
                        --image samples/cheque.jpg

  # whole folder
  python src/predict.py --weights runs/detect/cheque_fields/weights/best.pt \
                        --image-dir samples/ --out-dir outputs/

  # Indian cheques with Hindi labels
  python src/predict.py ... --langs en hi
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from heuristics import extract_unmodelled_fields
from label_anchor import reassign_detections
from ocr_utils import read_text, read_full_page, clean_amount, clean_date, AMOUNT_ALLOW

# signature is localisation-only -- never OCR a signature, it's not text
NO_OCR_FIELDS = {"signature"}

# every trained field on an SSBI cheque is handwritten -> TrOCR, not EasyOCR
HANDWRITTEN_FIELDS = {"amount", "amount_words", "date", "payee"}

# NOTE: no allowlist for `date`. It was mangling 06/04/2016 into "6/4 /2.1"
# by dropping characters the recogniser was unsure about. TrOCR ignores
# allowlists entirely, so this only affects the easyocr fallback.
FIELD_ALLOWLIST = {
    "amount": AMOUNT_ALLOW,
}

BOX_COLORS = {
    "signature": (255, 80, 80),
    "amount": (80, 200, 80),
    "amount_words": (80, 160, 255),
    "date": (200, 120, 255),
    "payee": (60, 200, 255),
    "bank_name": (180, 180, 100),
    "account_number": (140, 140, 200),
    "cheque_number": (100, 180, 180),
    "micr_line": (160, 160, 160),
    "memo": (200, 160, 120),
    "payer_name": (120, 200, 160),
}


def pad_box(x1, y1, x2, y2, img_w, img_h, pad=0.10):
    """Expand a detection slightly -- tight boxes clip ascenders/descenders."""
    w, h = x2 - x1, y2 - y1
    px, py = int(w * pad), int(h * pad)
    return (
        max(0, x1 - px), max(0, y1 - py),
        min(img_w, x2 + px), min(img_h, y2 + py),
    )


def run_detection(model, image, conf=0.25):
    """Return list of {'field','bbox','det_conf'} keeping only the best box per class."""
    results = model.predict(image, conf=conf, verbose=False)[0]
    names = results.names

    best_per_class = {}
    for box in results.boxes:
        cls_idx = int(box.cls.item())
        field = names[cls_idx]
        det_conf = float(box.conf.item())
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

        # a cheque has exactly one of each field -- keep the highest-confidence box.
        # (if you later want multi-signature cheques, drop this collapse)
        if field not in best_per_class or det_conf > best_per_class[field]["det_conf"]:
            best_per_class[field] = {
                "field": field, "bbox": [x1, y1, x2, y2], "det_conf": det_conf
            }
    return list(best_per_class.values())


def parse_cheque(model, image_path, langs=("en",), gpu=True, conf=0.25,
                 save_crops_dir=None, hw_engine="trocr", anchor_labels=True):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    img_h, img_w = image.shape[:2]

    detections = run_detection(model, image, conf=conf)

    record = {
        "file": Path(image_path).name,
        "image_size": {"width": img_w, "height": img_h},
        "fields": {},
    }

    detected_boxes = []
    for det in detections:
        field = det["field"]
        x1, y1, x2, y2 = det["bbox"]
        detected_boxes.append((x1, y1, x2, y2))

        entry = {
            "bbox": [x1, y1, x2, y2],
            "detection_confidence": round(det["det_conf"], 3),
            "method": "detector",
        }

        if field in NO_OCR_FIELDS:
            entry["value"] = None
            entry["present"] = True
        else:
            px1, py1, px2, py2 = pad_box(x1, y1, x2, y2, img_w, img_h)
            crop = image[py1:py2, px1:px2]
            engine = hw_engine if field in HANDWRITTEN_FIELDS else "easyocr"
            text, ocr_conf = read_text(
                crop, langs=langs, gpu=gpu,
                allowlist=FIELD_ALLOWLIST.get(field),
                engine=engine,
            )
            # TrOCR sometimes emits a stray leading quote or trailing period
            text = text.strip().strip('"\u201c\u201d').strip(" .,;:").strip()
            entry["value"] = text or None
            entry["ocr_confidence"] = round(ocr_conf, 3)
            entry["ocr_engine"] = engine

            if field == "amount":
                entry["parsed_amount"] = clean_amount(text)
            elif field == "date":
                entry["parsed_date"] = clean_date(text)

            if save_crops_dir:
                d = Path(save_crops_dir)
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{Path(image_path).stem}_{field}.png"), crop)

        record["fields"][field] = entry

    # fields with no detector class -> heuristics over full-page OCR
    ocr_items = read_full_page(image, langs=langs, gpu=gpu)
    detected_fields = {d["field"] for d in detections}
    heur = extract_unmodelled_fields(ocr_items, detected_boxes, img_w, img_h,
                                     detected_fields=detected_fields)
    for name, val in heur.items():
        record["fields"][name] = val

    # Re-label using the printed field labels on the cheque itself.
    # The detector inherits SSBI's spatial prior, where `payee` sits on what a
    # real cheque uses as the memo line (true in 9 of 11 templates). Anchoring
    # to "PAY TO THE ORDER OF" / "MEMO" fixes that without retraining.
    if anchor_labels:
        record["fields"], changes = reassign_detections(
            record["fields"], ocr_items, img_w, img_h, verbose=True
        )
        if changes:
            record["label_anchor_changes"] = [
                {"from": a, "to": b, "value": v} for a, b, v in changes
            ]

    # note which trained fields the detector simply didn't find
    for expected in model.names.values():
        record["fields"].setdefault(expected, {
            "value": None, "bbox": None, "method": "detector", "detection_confidence": 0.0,
        })

    return record, image


def draw_overlay(image, record):
    vis = image.copy()
    for field, data in record["fields"].items():
        bbox = data.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = bbox
        color = BOX_COLORS.get(field, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        label = field
        val = data.get("value")
        if val:
            label += f": {str(val)[:28]}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return vis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", default=None)
    p.add_argument("--image-dir", default=None)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--langs", nargs="+", default=["en"],
                   help="e.g. --langs en hi   for Indian cheques")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--cpu", action="store_true", help="force CPU for OCR")
    p.add_argument("--save-crops", action="store_true")
    p.add_argument("--hw-engine", choices=["trocr", "easyocr"], default="trocr",
                   help="engine for the handwritten fields")
    p.add_argument("--no-anchor", action="store_true",
                   help="disable printed-label reassignment (use raw detector classes)")
    args = p.parse_args()

    if not args.image and not args.image_dir:
        raise SystemExit("give --image or --image-dir")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    gpu = not args.cpu

    if args.image_dir:
        exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
        paths = sorted(p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in exts)
    else:
        paths = [Path(args.image)]

    all_records = []
    for path in paths:
        print(f"-> {path.name}")
        try:
            record, image = parse_cheque(
                model, path, langs=tuple(args.langs), gpu=gpu, conf=args.conf,
                save_crops_dir=(out_dir / "crops") if args.save_crops else None,
                hw_engine=args.hw_engine,
                anchor_labels=not args.no_anchor,
            )
        except Exception as e:  # noqa: BLE001
            print(f"   [error] {e}")
            continue

        all_records.append(record)

        (out_dir / f"{path.stem}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        cv2.imwrite(str(out_dir / f"{path.stem}_annotated.jpg"), draw_overlay(image, record))

        for fname, d in record["fields"].items():
            v = d.get("value")
            if fname == "signature":
                v = "<detected>" if d.get("bbox") else "<not found>"
            print(f"   {fname:16s} {v}")

    if len(all_records) > 1:
        (out_dir / "_all_results.json").write_text(
            json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"\nWrote {len(all_records)} result(s) to {out_dir}/")


if __name__ == "__main__":
    main()
