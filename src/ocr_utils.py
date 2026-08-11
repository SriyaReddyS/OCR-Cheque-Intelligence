"""
OCR helpers. Two engines:

  easyocr : printed text (bank name, MICR, account number). Fast.
  trocr   : handwriting (amount, amount_words, date, payee). Slower but
            actually trained on cursive, which EasyOCR is not.

Swap engines via the `engine=` argument -- the rest of the pipeline doesn't
care which one runs.
"""

import re

import numpy as np

_READER = None          # easyocr
_TROCR = None           # (processor, model, device)


# ------------------------------------------------------------------ easyocr

def get_reader(langs=("en",), gpu=True):
    """Lazily build a singleton EasyOCR reader (model load is slow)."""
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(list(langs), gpu=gpu, verbose=False)
    return _READER


# -------------------------------------------------------------------- trocr

def get_trocr(model_name="microsoft/trocr-base-handwritten", gpu=True):
    """
    Lazily load TrOCR. First call downloads ~1.4GB from HuggingFace.
    Runs fine on a 6GB GPU; also works on CPU at roughly 1-3s per crop.
    """
    global _TROCR
    if _TROCR is None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        device = "cuda" if (gpu and torch.cuda.is_available()) else "cpu"
        processor = TrOCRProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
        model.eval()
        _TROCR = (processor, model, device)
    return _TROCR


def read_text_trocr(crop, gpu=True, max_new_tokens=48):
    """
    OCR one handwritten crop with TrOCR.
    Returns (text, confidence) where confidence is the mean per-token
    probability of the generated sequence.
    """
    if crop is None or crop.size == 0:
        return "", 0.0

    import cv2
    import torch
    from PIL import Image

    processor, model, device = get_trocr(gpu=gpu)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else \
        cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    pil = Image.fromarray(rgb)

    pixel_values = processor(images=pil, return_tensors="pt").pixel_values.to(device)

    with torch.no_grad():
        out = model.generate(
            pixel_values,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True,
        )

    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()

    # mean token probability as a rough confidence
    conf = 0.0
    if getattr(out, "scores", None):
        probs = []
        for step_logits, tok in zip(out.scores, out.sequences[0][1:]):
            p = torch.softmax(step_logits[0], dim=-1)[tok].item()
            probs.append(p)
        if probs:
            conf = float(np.mean(probs))

    return text, conf


# ------------------------------------------------------------ preprocessing

def preprocess_crop(crop, target_h=96, clahe=False):
    """
    Scale a field crop up to a height OCR engines are comfortable with.

    target_h : recognisers expect text roughly 32-100px tall. Cheque field
               crops are often smaller, and a fixed 2x upscale wasn't enough.
               This scales to an absolute target instead.
    clahe    : OFF by default. On SSBI's pale pastel backgrounds with watermark
               patterns, CLAHE amplifies the background texture as much as the
               ink and makes recognition worse. Only turn it on for faint
               scans with a clean background.
    """
    import cv2

    if crop is None or crop.size == 0:
        return crop

    h, w = crop.shape[:2]
    if h < target_h:
        scale = target_h / h
        crop = cv2.resize(crop, (int(w * scale), target_h), interpolation=cv2.INTER_CUBIC)

    if not clahe:
        return crop

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ------------------------------------------------------------------ dispatch

def read_text(crop, langs=("en",), gpu=True, allowlist=None,
              enhance=True, engine="easyocr", clahe=False):
    """
    OCR a single cropped field.
    engine: 'easyocr' (printed) or 'trocr' (handwriting).
    Returns (text, confidence).
    """
    if crop is None or crop.size == 0:
        return "", 0.0

    img = preprocess_crop(crop, clahe=clahe) if enhance else crop

    if engine == "trocr":
        return read_text_trocr(img, gpu=gpu)

    reader = get_reader(langs, gpu)
    kwargs = {"detail": 1, "paragraph": False}
    if allowlist:
        kwargs["allowlist"] = allowlist

    try:
        results = reader.readtext(img, **kwargs)
    except Exception:
        return "", 0.0

    if not results:
        return "", 0.0

    results.sort(key=lambda r: r[0][0][0])
    text = " ".join(r[1] for r in results).strip()
    conf = float(np.mean([r[2] for r in results]))
    return text, conf


def read_full_page(image, langs=("en",), gpu=True):
    """
    OCR the whole cheque with EasyOCR. Returns list of dicts:
        {'text', 'conf', 'bbox': (x1,y1,x2,y2), 'height'}
    Feeds heuristics.py for bank name / account no / cheque no / MICR.
    Always EasyOCR -- these fields are printed, and TrOCR has no detector stage.
    """
    reader = get_reader(langs, gpu)
    try:
        results = reader.readtext(image, detail=1, paragraph=False)
    except Exception:
        return []

    out = []
    for box, text, conf in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        out.append({
            "text": text.strip(),
            "conf": float(conf),
            "bbox": (x1, y1, x2, y2),
            "height": y2 - y1,
        })
    return out


# ---------------------------------------------------------------- cleaners

DATE_ALLOW = "0123456789/-. "
AMOUNT_ALLOW = "0123456789,.$₹ "


def clean_amount(text):
    """Normalise a courtesy-amount string -> float, or None."""
    if not text:
        return None
    t = re.sub(r"[^\d.,]", "", text)
    t = t.replace(",", "")
    if t.count(".") > 1:
        head, _, tail = t.rpartition(".")
        t = head.replace(".", "") + "." + tail
    try:
        return float(t)
    except ValueError:
        return None


def clean_date(text):
    """
    Pull a date-ish string out of OCR noise.
    Handles 19/02/2021, 5-20-04, 20012016 (Indian boxed DDMMYYYY).
    Returns the raw normalised string -- deliberately NOT parsed to a date
    object, since DD/MM vs MM/DD is locale-ambiguous on cheques and guessing
    wrong is worse than returning raw text.
    """
    if not text:
        return None
    t = re.sub(r"[^\d/\-.]", "", text)
    m = re.search(r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}", t)
    if m:
        return m.group(0)
    digits = re.sub(r"\D", "", t)
    if len(digits) == 8:
        return f"{digits[0:2]}/{digits[2:4]}/{digits[4:8]}"
    return t or None
