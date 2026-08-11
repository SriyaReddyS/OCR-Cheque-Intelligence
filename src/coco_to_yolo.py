"""
Convert SSBI COCO annotations -> YOLO format.

Key decisions baked in here:
  * signature / signature_f / signature_g  are COLLAPSED into one 'signature' class
    (we dropped forgery verification from scope).
  * If you only have instances_train.json, this script will split it into
    train/val for you. Two strategies:
        random    - shuffle images (default, optimistic score)
        template  - hold out whole templates by image size (harder, more honest
                    measure of "does this generalize to a layout it never saw")

Usage
-----
  # you have both train and val annotation files
  python src/coco_to_yolo.py \
      --images-dir data/ssbi/train \
      --train-ann data/ssbi/annotations/instances_train.json \
      --val-images-dir data/ssbi/val \
      --val-ann data/ssbi/annotations/instances_val.json \
      --out dataset

  # you only have instances_train.json -> auto-split
  python src/coco_to_yolo.py \
      --images-dir data/ssbi/train \
      --train-ann data/ssbi/annotations/instances_train.json \
      --out dataset --split-strategy template --val-frac 0.15

  # sanity check the mapping without touching image files
  python src/coco_to_yolo.py --train-ann instances_train.json --out dataset --dry-run
"""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# Final class list for the model. Order = YOLO class index.
CLASS_NAMES = ["signature", "amount", "amount_words", "date", "payee"]

# SSBI category_id -> our class name.  1/6/7 all collapse to signature.
COCO_ID_TO_CLASS = {
    1: "signature",    # unused parent category, mapped anyway for safety
    6: "signature",    # signature_f (forged)
    7: "signature",    # signature_g (genuine)
    2: "amount",
    3: "amount_words",
    4: "date",
    5: "payee",
}

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_coco(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def coco_bbox_to_yolo(bbox, img_w, img_h):
    """COCO [x_min, y_min, w, h] absolute -> YOLO [xc, yc, w, h] normalised."""
    x, y, w, h = bbox
    xc = (x + w / 2.0) / img_w
    yc = (y + h / 2.0) / img_h
    return xc, yc, w / img_w, h / img_h


def clamp01(v):
    return max(0.0, min(1.0, v))


def build_records(coco):
    """Return {image_id: {'file_name','width','height','boxes':[(cls_idx,xc,yc,w,h)]}}"""
    images = {im["id"]: im for im in coco["images"]}
    records = {
        iid: {
            "file_name": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "boxes": [],
        }
        for iid, im in images.items()
    }

    skipped_cat = Counter()
    skipped_degenerate = 0

    for ann in coco["annotations"]:
        cls_name = COCO_ID_TO_CLASS.get(ann["category_id"])
        if cls_name is None:
            skipped_cat[ann["category_id"]] += 1
            continue

        im = images[ann["image_id"]]
        xc, yc, w, h = coco_bbox_to_yolo(ann["bbox"], im["width"], im["height"])

        # drop zero-area / out-of-frame boxes rather than feeding YOLO garbage
        if w <= 0 or h <= 0:
            skipped_degenerate += 1
            continue

        records[ann["image_id"]]["boxes"].append(
            (CLASS_TO_IDX[cls_name], clamp01(xc), clamp01(yc), clamp01(w), clamp01(h))
        )

    if skipped_cat:
        print(f"  [warn] skipped annotations from unmapped category ids: {dict(skipped_cat)}")
    if skipped_degenerate:
        print(f"  [warn] skipped {skipped_degenerate} degenerate (zero-area) boxes")

    return records


def split_records(records, strategy, val_frac, seed):
    """Split image_ids into (train_ids, val_ids)."""
    rng = random.Random(seed)
    ids = sorted(records.keys())

    if strategy == "random":
        rng.shuffle(ids)
        n_val = int(len(ids) * val_frac)
        return ids[n_val:], ids[:n_val]

    if strategy == "template":
        # (width, height) is a reliable proxy for "which blank check template"
        # in SSBI -- there are ~20 distinct sizes, one per template.
        by_tpl = defaultdict(list)
        for iid in ids:
            r = records[iid]
            by_tpl[(r["width"], r["height"])].append(iid)

        templates = sorted(by_tpl.keys())
        rng.shuffle(templates)
        n_val_tpl = max(1, int(round(len(templates) * val_frac)))
        val_tpls = set(templates[:n_val_tpl])

        train_ids, val_ids = [], []
        for tpl, tpl_ids in by_tpl.items():
            (val_ids if tpl in val_tpls else train_ids).extend(tpl_ids)

        print(f"  held out {n_val_tpl}/{len(templates)} templates for val: {sorted(val_tpls)}")
        return sorted(train_ids), sorted(val_ids)

    raise ValueError(f"unknown split strategy: {strategy}")


def write_split(records, ids, images_dir, out_root, split_name, dry_run, link):
    img_out = out_root / "images" / split_name
    lbl_out = out_root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_missing = 0
    n_empty = 0
    cls_counter = Counter()

    for iid in ids:
        rec = records[iid]
        stem = Path(rec["file_name"]).stem

        # label file (always written -- an empty file = valid "no objects" sample)
        lines = [
            f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for (c, xc, yc, w, h) in rec["boxes"]
        ]
        if not lines:
            n_empty += 1
        for (c, *_rest) in rec["boxes"]:
            cls_counter[CLASS_NAMES[c]] += 1

        (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if dry_run:
            continue

        src = images_dir / rec["file_name"]
        if not src.exists():
            n_missing += 1
            continue
        dst = img_out / rec["file_name"]
        if link:
            if not dst.exists():
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, dst)  # Windows without dev-mode/admin
        else:
            shutil.copy2(src, dst)

    print(f"  [{split_name}] {len(ids)} images | boxes: {dict(cls_counter)}")
    if n_empty:
        print(f"  [{split_name}] {n_empty} images have no boxes (kept as negatives)")
    if n_missing:
        print(f"  [{split_name}] [warn] {n_missing} image files NOT FOUND in {images_dir}")

    return cls_counter


def write_data_yaml(out_root):
    yaml_path = out_root / "data.yaml"
    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml_path.write_text(
        f"path: {out_root.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"  wrote {yaml_path}")
    return yaml_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-ann", required=True, help="instances_train.json")
    p.add_argument("--images-dir", default=None, help="folder holding the train images")
    p.add_argument("--val-ann", default=None, help="instances_val.json (optional)")
    p.add_argument("--val-images-dir", default=None)
    p.add_argument("--out", default="dataset", help="output dataset root")
    p.add_argument("--split-strategy", choices=["random", "template"], default="random")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--link", action="store_true", help="symlink images instead of copying")
    p.add_argument("--dry-run", action="store_true", help="write labels only, skip images")
    args = p.parse_args()

    out_root = Path(args.out)
    images_dir = Path(args.images_dir) if args.images_dir else Path(".")

    print(f"Loading {args.train_ann} ...")
    coco = load_coco(args.train_ann)
    records = build_records(coco)
    print(f"  {len(records)} images, {sum(len(r['boxes']) for r in records.values())} mapped boxes")

    if args.val_ann:
        print(f"Loading {args.val_ann} ...")
        val_coco = load_coco(args.val_ann)
        val_records = build_records(val_coco)
        write_split(records, sorted(records), images_dir, out_root, "train", args.dry_run, args.link)
        val_images_dir = Path(args.val_images_dir) if args.val_images_dir else images_dir
        write_split(val_records, sorted(val_records), val_images_dir, out_root, "val", args.dry_run, args.link)
    else:
        print(f"No val annotations given -> splitting train ({args.split_strategy}, val_frac={args.val_frac})")
        train_ids, val_ids = split_records(records, args.split_strategy, args.val_frac, args.seed)
        write_split(records, train_ids, images_dir, out_root, "train", args.dry_run, args.link)
        write_split(records, val_ids, images_dir, out_root, "val", args.dry_run, args.link)

    write_data_yaml(out_root)
    print("\nDone. Next:  python src/train.py --data dataset/data.yaml")


if __name__ == "__main__":
    main()
