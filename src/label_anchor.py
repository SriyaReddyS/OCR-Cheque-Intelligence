"""
Label anchoring: work out what a detected box actually IS by reading the
printed label next to it, instead of trusting position.

Why this exists
---------------
The detector was trained on SSBI, where 9 of 11 templates place the `payee`
box BELOW `amount_words` -- on what a real cheque uses as the memo line.
82% of training samples look like that. So the model learned
"payee = lower-left handwritten field", and on a real cheque it confidently
labels the memo as the payee.

No amount of retraining on SSBI fixes that; the ground truth itself encodes
the wrong spatial prior. What DOES generalise is the printed label: virtually
every cheque on earth prints "PAY TO THE ORDER OF" next to the payee and
"MEMO" next to the memo, wherever those sit on the page.

So: detector finds WHERE the filled-in content is (it is excellent at that --
mAP50-95 0.993), and this module decides WHAT each one is.
"""

# Longest patterns first so "PAY TO THE ORDER OF" wins over "PAY".
LABEL_PATTERNS = {
    "payee": [
        "PAY TO THE ORDER OF", "PAY AGAINST THIS CHEQUE", "PAY TO THE ORDER",
        "PAY TO", "ORDER OF", "PAY",
    ],
    "amount_words": [
        "THE SUM OF", "SUM OF", "RUPEES", "THE SUM",
    ],
    "memo": [
        "MEMO", "FOR:", "RE:", "PURPOSE", "REMARKS", "NOTE",
    ],
    "date": ["DATE"],
    "amount": ["AMOUNT"],
    "payer_name": ["REMITTER", "DRAWER", "ACCOUNT HOLDER"],
    "account_number": ["ACCOUNT #", "ACCOUNT NO", "A/C NO", "AC NO", "ACCT"],
    "cheque_number": ["CHEQUE NO", "CHECK NO", "CHQ NO"],
}

# fields we allow anchoring to override on the detector's output
ANCHORABLE = {"payee", "amount_words", "memo", "date", "amount", "payer_name"}

# A label only governs content within this fraction of the page width to its
# right. Without the cap, "PAY TO THE ORDER OF" on the left reaches all the
# way across and swallows the courtesy-amount box on the far right.
MAX_REACH_FRAC = 0.55


def _norm(s):
    return " ".join(s.upper().replace(".", "").replace("_", " ").split())


def find_labels(ocr_items):
    """
    Locate printed field labels in full-page OCR output.
    Returns list of {'field', 'pattern', 'bbox'}.
    """
    found = []
    for item in ocr_items:
        text = _norm(item["text"])
        if not text:
            continue
        for field, patterns in LABEL_PATTERNS.items():
            for pat in patterns:
                if pat in text:
                    found.append({
                        "field": field,
                        "pattern": pat,
                        "bbox": item["bbox"],
                        "text": item["text"],
                    })
                    break
            else:
                continue
            break
    return found


def _anchor_region(label_bbox, img_w, img_h):
    """
    The area a label 'governs': to its right on the same row, plus a little
    below it (some layouts put the value under the label rather than beside).
    """
    lx1, ly1, lx2, ly2 = label_bbox
    row_h = max(1, ly2 - ly1)
    return (
        lx1,                                    # start at the label itself
        ly1 - row_h * 1.5,                      # above (values often ride high)
        lx2 + img_w * MAX_REACH_FRAC,           # capped reach to the right
        ly2 + row_h * 2.2,                      # and a couple of rows down
    )


def _center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def assign_field(box, labels, img_w, img_h):
    """
    Given a detected box, return the field name implied by the nearest
    governing label, or None if no label claims it.
    """
    cx, cy = _center(box)
    best = None
    best_dist = float("inf")

    for lab in labels:
        rx1, ry1, rx2, ry2 = _anchor_region(lab["bbox"], img_w, img_h)
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            continue
        # nearest label horizontally wins (labels sit left of their value)
        lx2 = lab["bbox"][2]
        dist = abs(cx - lx2) + abs(cy - _center(lab["bbox"])[1]) * 2
        if dist < best_dist:
            best_dist, best = dist, lab["field"]

    return best


def reassign_detections(fields, ocr_items, img_w, img_h, verbose=False):
    """
    Rewrite detector class names using printed-label evidence.

    `fields` is the dict from predict.py: {field_name: {bbox, value, ...}}.
    Returns (new_fields, list_of_changes).
    """
    labels = find_labels(ocr_items)
    if not labels:
        return fields, []

    changes = []
    resolved = {}

    for name, data in fields.items():
        bbox = data.get("bbox")
        if not bbox or name not in ANCHORABLE:
            resolved[name] = (name, data)
            continue

        implied = assign_field(bbox, labels, img_w, img_h)
        if implied and implied != name:
            changes.append((name, implied, data.get("value")))
            data = dict(data)
            data["reassigned_from"] = name
            data["method"] = data.get("method", "detector") + "+label_anchor"
            resolved[name] = (implied, data)
        else:
            resolved[name] = (name, data)

    # rebuild, avoiding collisions (keep higher detection confidence)
    out = {}
    for _orig, (new_name, data) in resolved.items():
        if new_name in out:
            old = out[new_name]
            if data.get("detection_confidence", 0) <= old.get("detection_confidence", 0):
                continue
        out[new_name] = data

    if verbose and changes:
        for old, new, val in changes:
            print(f"   [anchor] {old} -> {new}  ({str(val)[:30]})")

    return out, changes
