# Cheque Field Extraction — v1

Takes a cheque image, returns structured JSON of its components.

**Trained detector** (from SSBI annotations): `signature`, `amount`, `amount_words`, `date`, `payee`
**Heuristic layer** (no training data exists): `bank_name`, `account_number`, `cheque_number`, `micr_line`

Signature is localisation-only — verification is explicitly out of scope for v1.

---

## 1. Setup

### Get the code into VS Code
Put this folder wherever you keep projects, then `File > Open Folder` in VS Code.

### Create the environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### GPU (optional but strongly recommended)
`pip install -r requirements.txt` gives you CPU-only torch. For NVIDIA GPU:
```powershell
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
No GPU? Training will take hours instead of ~30 min. Use Google Colab for the
training step and bring `best.pt` back locally for inference.

### VS Code
Install the **Python** extension, then `Ctrl+Shift+P` → "Python: Select Interpreter"
→ pick `.venv`.

---

## 2. Get the data

Clone the SSBI dataset repo and follow its download instructions:
```bash
git clone https://github.com/saifkhichi96/ssbi-dataset.git
```

Arrange it like this (this is the layout the scripts assume):

```
cheque-parser/
├── data/
│   └── ssbi/
│       ├── annotations/
│       │   ├── instances_train.json
│       │   └── instances_val.json      # if provided
│       ├── train/                      # the .jpg check images
│       └── val/                        # if provided
├── src/
└── requirements.txt
```

Verify everything:
```bash
python src/check_setup.py
```

---

## 3. Convert annotations to YOLO format

```bash
python src/coco_to_yolo.py \
    --train-ann data/ssbi/annotations/instances_train.json \
    --images-dir data/ssbi/train \
    --out dataset \
    --split-strategy template
```

If you also have val annotations, add `--val-ann ... --val-images-dir ...` and
the split flags are ignored.

**About `--split-strategy`:**
- `random` — shuffles images. Same ~20 templates appear in both train and val,
  so scores look great but tell you little about generalisation.
- `template` — holds out 3 entire templates. Harder, and much more honest about
  whether the model learned "cheque field layout" vs "memorised these 20 designs".
  Use this one for any number you plan to report.

Expected output with the train file alone:
```
3052 images, 13621 mapped boxes
held out 3/20 templates for val
[train] 2607 images | boxes: {'signature': 2607, 'amount': 2607, 'amount_words': 2607, 'date': 2309, 'payee': 1561}
[val]    445 images | ...
```

Note `payee` appears on only ~56% of images — some templates have no payee line.
That class imbalance is expected, not a bug.

---

## 4. Train

```bash
python src/train.py --data dataset/data.yaml
```

Common adjustments:
```bash
# better accuracy, slower
python src/train.py --data dataset/data.yaml --model yolo11s.pt --imgsz 1280 --epochs 100

# out of VRAM
python src/train.py --data dataset/data.yaml --batch 2

# Windows dataloader crashes
python src/train.py --data dataset/data.yaml --workers 0

# no GPU
python src/train.py --data dataset/data.yaml --device cpu --imgsz 640 --epochs 20
```

Weights land in `runs/detect/cheque_fields/weights/best.pt`.

Two defaults worth understanding:
- **`imgsz=1024`, not 640.** Cheque fields are small text regions in very wide
  images (SSBI ranges from 522×216 to 3053×1375). At 640 the fields get squashed
  and recall on `date`/`amount` drops noticeably.
- **Rotation/shear/perspective augmentation is on** even though every SSBI
  annotation has `rotation=0.0` and `occluded=False`. The training data is
  perfectly flat, digitally composited, and noise-free. Without these augs the
  model falls apart on any real scanned or photographed cheque.
- **Horizontal flip is off.** Text and cheque layout are direction-dependent;
  flipping teaches nonsense.

---

## 5. Predict

```bash
# single image
python src/predict.py --weights runs/detect/cheque_fields/weights/best.pt \
                      --image path/to/cheque.jpg

# a folder
python src/predict.py --weights runs/detect/cheque_fields/weights/best.pt \
                      --image-dir samples/ --out-dir outputs/

# Indian cheques (Hindi labels alongside English)
python src/predict.py --weights ... --image cheque.jpg --langs en hi

# keep the cropped field images for debugging
python src/predict.py --weights ... --image cheque.jpg --save-crops
```

First run downloads ~100MB of EasyOCR weights — needs internet once.

Output per image: `<name>.json` plus `<name>_annotated.jpg` with boxes drawn.

```json
{
  "file": "cheque.jpg",
  "image_size": {"width": 2245, "height": 908},
  "fields": {
    "payee":        {"value": "Cody Costello", "bbox": [182,209,484,303], "detection_confidence": 0.94, "ocr_confidence": 0.88, "method": "detector"},
    "amount":       {"value": "918", "parsed_amount": 918.0, "bbox": [...], "method": "detector"},
    "amount_words": {"value": "Thirty-five thousand", "bbox": [...], "method": "detector"},
    "date":         {"value": "19/02/2021", "parsed_date": "19/02/2021", "bbox": [...], "method": "detector"},
    "signature":    {"value": null, "present": true, "bbox": [...], "method": "detector"},
    "bank_name":    {"value": "National Bank", "confidence": 0.94, "method": "heuristic"},
    "account_number": {"value": null, "confidence": 0.0, "method": "heuristic"},
    "cheque_number":  {"value": "0000", "confidence": 0.91, "method": "heuristic"},
    "micr_line":      {"value": "000000000 00000000 0000", "confidence": 0.87, "method": "heuristic"}
  }
}
```

---

## Known limitations (state these in your writeup)

1. **`bank_name` / `account_number` / `cheque_number` / `micr_line` are rule-based,
   not learned.** SSBI has zero annotations for them. The heuristics score
   candidates from full-page OCR by position, text size, and label proximity.
   They work reasonably on clean scans and degrade fast on noisy ones. Replacing
   these with real detector classes is the obvious v2 — it needs hand-annotation.

2. **No amount cross-validation.** Normally you'd check the courtesy amount
   (digits) against the legal amount (words) as a fraud signal. You can't learn
   that from SSBI: the two values are independently randomised by the generator
   and routinely disagree (e.g. `$918` next to "Thirty-five thousand"). Needs a
   corrected synthetic generator or different data.

3. **Amount-in-words is extracted as raw text, not parsed to a number.** Indian
   cheques use the lakh/crore system ("Seventy One lakh Sixty five thousand"),
   Western ones use thousand/million. Locale-aware parsing is a v2 item.

4. **Handwriting OCR is the weak link.** EasyOCR is trained mostly on printed
   text. Handwritten `amount_words` and `payee` will have visibly lower accuracy
   than printed fields. TrOCR fine-tuned on handwriting is the upgrade path.
   Treat low `ocr_confidence` as "flag for human review", not as a failure.

5. **Domain gap.** Trained purely on synthetic composites with no skew, blur,
   shadow, or occlusion. The augmentation settings partially compensate but do
   not replace real training data.

6. **One box per field.** `run_detection` keeps only the highest-confidence
   detection per class, since a cheque has exactly one of each. Remove that
   collapse if you ever handle multi-signature cheques.

---

## Suggested demo flow

1. Train on SSBI with `--split-strategy template`, report mAP per class.
2. Run `predict.py` on held-out SSBI images → clean JSON, good numbers.
3. Run the same weights on a handful of **BCSD** images (real cheques, never seen
   in training) → qualitative "does it generalise" section. Expect the trained
   fields to mostly transfer and the heuristics to be hit-or-miss on real bank
   layouts. That contrast is a genuinely interesting result to write up, not a
   failure.
