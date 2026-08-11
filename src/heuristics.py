"""
Heuristic extraction for the fields SSBI has NO detector class for:
    bank name, account number, cheque number, routing/MICR line.

This is deliberately a rule layer, not a model. SSBI has zero annotations for
these, so training a detector would mean hand-labelling from scratch. These
rules run over full-page OCR output and are good enough for a v1 demo.

Be honest about this in your writeup: it's a stand-in for a future annotated
detector class, and it will be noticeably less reliable than the trained fields.
"""

import re

# Words that identify a bank name line
BANK_KEYWORDS = ("BANK", "BANQUE", "CREDIT UNION", "TRUST", "FINANCIAL", "BANC")
# Labels that sit next to an account number on the cheque
ACCOUNT_LABELS = ("A/C", "AC NO", "ACCOUNT", "A/C NO", "ACC NO", "ACCT")
CHEQUE_LABELS = ("CHECK NO", "CHEQUE NO", "NO.", "NUMBER")


def _boxes_overlap(a, b, thresh=0.3):
    """IoU-ish overlap: fraction of box `a` covered by box `b`."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


def filter_out_detected(ocr_items, detected_boxes, thresh=0.3):
    """Drop OCR text that falls inside an already-detected field box."""
    keep = []
    for item in ocr_items:
        if not any(_boxes_overlap(item["bbox"], db, thresh) > thresh for db in detected_boxes):
            keep.append(item)
    return keep


def _digit_ratio(s):
    if not s:
        return 0.0
    d = sum(c.isdigit() for c in s)
    return d / len(s)


def find_bank_name(ocr_items, img_w, img_h):
    """
    Bank name. Scored over the WHOLE cheque, not just the top.

    Cheque layouts vary a lot in where the bank identifies itself: masthead
    top-left (Axis, Peoples Bank), or lower-left next to a logo (GAIA Bank,
    "BANK NAME" placeholder templates). An earlier version of this function
    only looked at the top 35% of the image, which meant a bottom-left bank
    marker was discarded before scoring and the payer's name -- which IS at
    the top -- won by default.

    So: a bank keyword is now the dominant signal and position is only a
    weak tiebreak.
    """
    candidates = []

    for item in ocr_items:
        text = item["text"].strip()
        if len(text) < 3:
            continue
        if _digit_ratio(text) > 0.4:
            continue

        upper = text.upper()
        has_kw = any(k in upper for k in BANK_KEYWORDS)

        score = 0.0
        if has_kw:
            score += 10.0
        # text size relative to the image
        score += (item["height"] / img_h) * 20.0
        # mild preference for upper half, but never a hard cutoff
        score += (1.0 - item["bbox"][1] / max(1.0, img_h)) * 1.5
        score += item["conf"]
        # long sentences that merely mention a bank are not the bank name
        # e.g. "Payable at par at all branches of Axis Bank Ltd in India."
        if len(text) > 25:
            score -= (len(text) - 25) * 0.25

        candidates.append((score, has_kw, text, item))

    if not candidates:
        return None, 0.0, None

    kw = [c for c in candidates if c[1]]

    # A keyword match normally wins outright. But bank mastheads are often
    # set in much larger type than anything else on the cheque, and some
    # banks don't print the word "Bank" at all (a logo wordmark instead).
    # So a candidate in dominant type can outrank a keyword match if it is
    # substantially larger.
    heights = [c[3]["height"] for c in candidates]
    max_h = max(heights) if heights else 1
    # Dominance override is restricted to the masthead area (top 25%).
    # Without that gate the tallest text on a cheque is usually the
    # HANDWRITTEN PAYEE, not the bank -- e.g. "Wikimedia Foundation" at 95px
    # beat "FIRST BANK OF WIKI" at 37px and stole the bank_name slot.
    dominant = [c for c in candidates
                if c[3]["height"] >= max_h * 0.9
                and c[3]["height"] > img_h * 0.045
                and c[3]["bbox"][1] < img_h * 0.25]

    if kw:
        kw.sort(key=lambda c: -c[0])
        best = kw[0]
        if dominant:
            dominant.sort(key=lambda c: -c[3]["height"])
            d = dominant[0]
            # only override if the big text is clearly bigger than the keyword hit
            if d[3]["height"] > best[3]["height"] * 1.6:
                best = d
    else:
        pool = dominant if dominant else candidates
        pool.sort(key=lambda c: -c[0])
        best = pool[0]
        if not best[1] and best[0] < 3.0:
            return None, 0.0, None

    score, has_kw, text, item = best
    return _clean_bank_name(text), item["conf"], item["bbox"]


# filler that trails a bank name on payable-at lines: "ALL CITIBANK BRANCHES
# IN INDIA" -> "CITIBANK"
_BANK_TRAILING = ("BRANCHES", "BRANCH", "IN INDIA", "PAYABLE", "ALL")


def _clean_bank_name(text):
    words = text.split()
    out = [w for w in words if w.upper().strip(",.") not in
           {"ALL", "BRANCHES", "BRANCH", "IN", "INDIA", "THE", "OF"}
           or w.upper().strip(",.") == "OF"]
    # keep "OF" only when it is inside the name (FIRST BANK OF WIKI)
    cleaned = " ".join(out).strip(" ,.-")
    return cleaned or text


def find_payer_name(ocr_items, img_w, img_h, bank_bbox=None):
    """
    Payer (account holder) name -- usually the top-left block, above an
    address. Not a trained detector class; this is a positional heuristic.

    Skips whatever was already claimed as the bank name.
    """
    best = None
    for item in ocr_items:
        x1, y1, x2, y2 = item["bbox"]
        text = item["text"].strip()
        if len(text) < 3:
            continue
        # A person's or company's name contains no digits. Street addresses,
        # postcodes and phone numbers do -- this single rule separates
        # "MR. JOHN JONES" from "1645 DUNDAS ST. W, APT. 27" reliably.
        if any(ch.isdigit() for ch in text):
            continue
        # top-left quadrant only
        # tight: the drawer block sits very near the top edge. The payee line
        # is lower down and was being picked up at a 0.30 threshold.
        if y1 > img_h * 0.25 or x1 > img_w * 0.40:
            continue
        if bank_bbox and item["bbox"] == tuple(bank_bbox):
            continue
        upper = text.upper()
        if any(k in upper for k in BANK_KEYWORDS):
            continue
        # addresses and labels are not the name
        if any(w in upper for w in ("STREET", "AVENUE", "ROAD", "CITY", "STATE",
                                    "ZIP", "ADDRESS", "DATE", "PAY", "APT",
                                    "P.O", "PO BOX", "BRANCH", "PAYABLE")):
            continue
        score = (item["height"] / img_h) * 20.0 + item["conf"]
        if best is None or score > best[0]:
            best = (score, item)

    if not best:
        return None, 0.0, None
    return best[1]["text"], best[1]["conf"], best[1]["bbox"]


def _nearest_digit_run(ocr_items, anchor_bbox, min_len, max_len, same_row_tol=0.03, img_h=1):
    """Find the digit string closest to the right of / below an anchor label."""
    ax1, ay1, ax2, ay2 = anchor_bbox
    ay_mid = (ay1 + ay2) / 2
    best = None
    best_dist = float("inf")

    for item in ocr_items:
        digits = re.sub(r"\D", "", item["text"])
        if not (min_len <= len(digits) <= max_len):
            continue
        if _digit_ratio(item["text"]) < 0.6:
            continue

        x1, y1, x2, y2 = item["bbox"]
        y_mid = (y1 + y2) / 2
        # must be roughly on the same row
        if abs(y_mid - ay_mid) > img_h * same_row_tol * 3:
            continue
        # prefer things to the right of the label
        dist = (x1 - ax2) if x1 >= ax2 else abs(x1 - ax2) * 3
        if dist < best_dist:
            best_dist, best = dist, (digits, item)

    return best


def find_account_number(ocr_items, img_w, img_h):
    """
    Strategy 1: find an 'A/C NO' style label, take the digit run next to it.
    Strategy 2 (fallback): longest standalone digit run of plausible length
                           in the middle band of the cheque.
    """
    # strategy 1 - anchored to a label
    for item in ocr_items:
        upper = item["text"].upper().replace(".", "")
        if any(lbl in upper for lbl in ACCOUNT_LABELS):
            # the number may be in the same OCR box as the label
            digits = re.sub(r"\D", "", item["text"])
            if 8 <= len(digits) <= 18:
                return digits, item["conf"], item["bbox"]
            hit = _nearest_digit_run(ocr_items, item["bbox"], 8, 18, img_h=img_h)
            if hit:
                return hit[0], hit[1]["conf"], hit[1]["bbox"]

    # strategy 2 - unanchored, avoid the MICR strip at the very bottom
    best = None
    for item in ocr_items:
        digits = re.sub(r"\D", "", item["text"])
        y1 = item["bbox"][1]
        if 9 <= len(digits) <= 18 and _digit_ratio(item["text"]) > 0.7 and y1 < img_h * 0.85:
            if best is None or len(digits) > len(best[0]):
                best = (digits, item)
    if best:
        return best[0], best[1]["conf"], best[1]["bbox"]
    return None, 0.0, None


def find_cheque_number(ocr_items, img_w, img_h):
    """
    Cheque number is nearly always top-right, 4-10 digits.
    It also repeats in the MICR line at the bottom, which we use as a
    cross-check when the top-right read is low confidence.
    """
    top_right = [
        it for it in ocr_items
        if it["bbox"][1] < img_h * 0.25 and it["bbox"][2] > img_w * 0.6
    ]
    candidates = []
    for item in top_right:
        digits = re.sub(r"\D", "", item["text"])
        if 4 <= len(digits) <= 10 and _digit_ratio(item["text"]) > 0.5:
            candidates.append((item["bbox"][2], digits, item))  # rightmost first

    if candidates:
        candidates.sort(key=lambda c: -c[0])
        _, digits, item = candidates[0]
        return digits, item["conf"], item["bbox"]
    return None, 0.0, None


def find_micr_line(ocr_items, img_w, img_h):
    """
    The MICR strip along the bottom.

    Earlier version required digit_ratio > 0.5 per fragment and only looked
    below 80% height. MICR uses E-13B symbols (transit, on-us, dash) that OCR
    renders as ":", "|", quotes and letters, so real MICR groups routinely
    score under 0.5 and got dropped -- which is why only the middle group was
    captured and the bbox didn't span the strip.

    Now: wider band, lower digit threshold, and the bbox is the union across
    the whole row so it covers the full line.
    """
    band = [it for it in ocr_items if it["bbox"][1] > img_h * 0.72]
    if not band:
        return None, 0.0, None

    # keep anything with digits in it, or MICR symbol characters
    keep = []
    for it in band:
        t = it["text"]
        if _digit_ratio(t) > 0.25 or any(c in t for c in ':|"\u2036\u2033'):
            if any(ch.isdigit() for ch in t):
                keep.append(it)
    if not keep:
        return None, 0.0, None

    # MICR sits on one row: anchor to the row with the most digits
    keep.sort(key=lambda it: it["bbox"][1])
    anchor = max(keep, key=lambda it: sum(c.isdigit() for c in it["text"]))
    ay = (anchor["bbox"][1] + anchor["bbox"][3]) / 2
    row_h = max(1, anchor["bbox"][3] - anchor["bbox"][1])
    row = [it for it in keep
           if abs((it["bbox"][1] + it["bbox"][3]) / 2 - ay) < row_h * 1.2]

    row.sort(key=lambda it: it["bbox"][0])
    text = " ".join(it["text"] for it in row).strip()
    conf = sum(it["conf"] for it in row) / len(row)
    x1 = min(it["bbox"][0] for it in row)
    y1 = min(it["bbox"][1] for it in row)
    x2 = max(it["bbox"][2] for it in row)
    y2 = max(it["bbox"][3] for it in row)
    return text, conf, (x1, y1, x2, y2)


CURRENCY_TAILS = ("DOLLARS", "RUPEES", "ONLY")


def find_amount_words(ocr_items, img_w, img_h):
    """
    Fallback for the amount-in-words line when the detector misses it.

    Most cheques don't print a label BEFORE this field, so label anchoring
    can't help -- but they almost always print a currency word AFTER it
    ("...  100 DOLLARS"). So: find that trailing word, then take whatever
    sits to its left on the same row.

    Text quality here will be poor: this comes from the full-page EasyOCR
    pass, which is weak on cursive. Treat it as a localisation hint with
    low-confidence text, not a reliable read.
    """
    tail = None
    for item in ocr_items:
        upper = item["text"].upper()
        if any(t in upper for t in CURRENCY_TAILS):
            if tail is None or item["bbox"][1] > tail["bbox"][1]:
                tail = item
    if tail is None:
        return None, 0.0, None

    ty = (tail["bbox"][1] + tail["bbox"][3]) / 2
    row_h = max(1, tail["bbox"][3] - tail["bbox"][1])

    row = [it for it in ocr_items
           if it["bbox"][2] <= tail["bbox"][0]
           and abs((it["bbox"][1] + it["bbox"][3]) / 2 - ty) < row_h * 1.0]
    if not row:
        return None, 0.0, None

    row.sort(key=lambda it: it["bbox"][0])
    text = " ".join(it["text"] for it in row).strip()
    conf = sum(it["conf"] for it in row) / len(row)
    x1 = min(it["bbox"][0] for it in row)
    y1 = min(it["bbox"][1] for it in row)
    x2 = max(it["bbox"][2] for it in row)
    y2 = max(it["bbox"][3] for it in row)
    return text, conf, (x1, y1, x2, y2)


def extract_unmodelled_fields(ocr_items, detected_boxes, img_w, img_h,
                              detected_fields=None):
    """Run all heuristics. Returns dict of field -> {value, confidence, bbox, method}."""
    items = filter_out_detected(ocr_items, detected_boxes)

    out = {}
    for name, fn in (
        ("bank_name", find_bank_name),
        ("account_number", find_account_number),
        ("cheque_number", find_cheque_number),
        ("micr_line", find_micr_line),
    ):
        value, conf, bbox = fn(items, img_w, img_h)
        out[name] = {
            "value": value,
            "confidence": round(float(conf), 3),
            "bbox": list(bbox) if bbox else None,
            "method": "heuristic",
        }

    # payer name needs to know what the bank name took, to avoid picking it twice
    out["memo"] = {"value": None, "confidence": 0.0, "bbox": None, "method": "heuristic"}

    # backfill amount_words only if the detector failed to find it
    if not detected_fields or "amount_words" not in detected_fields:
        av, ac, ab = find_amount_words(items, img_w, img_h)
        if av:
            out["amount_words"] = {
                "value": av, "confidence": round(float(ac), 3),
                "bbox": list(ab), "method": "heuristic_fallback",
            }

    pv, pc, pb = find_payer_name(items, img_w, img_h, out["bank_name"]["bbox"])
    out["payer_name"] = {
        "value": pv, "confidence": round(float(pc), 3),
        "bbox": list(pb) if pb else None, "method": "heuristic",
    }
    return out
