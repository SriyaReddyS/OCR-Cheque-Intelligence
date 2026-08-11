# Cheque Field Extraction

A computer vision and OCR pipeline for extracting structured information from cheque images.

The pipeline uses a YOLO detector to locate key cheque fields and OCR to extract their contents. It currently detects `signature`, `amount`, `amount_words`, `date`, and `payee`. Additional fields such as `bank_name`, `account_number`, `cheque_number`, and `micr_line` are extracted using rule-based heuristics.

Signature detection only identifies whether and where a signature is present. Signature verification is outside the scope of the current version.

## How It Works

The pipeline has three main stages:

1. **Field detection** – YOLO identifies the location of key fields on the cheque.
2. **OCR** – Detected regions are cropped and passed through OCR to extract their contents.
3. **Post-processing** – OCR results are parsed and combined with heuristic extraction for fields that are not annotated in the training dataset.

The final output is a structured JSON file along with an annotated copy of the cheque image.

## Dataset

The detector is trained on the [SSBI cheque dataset](https://github.com/saifkhichi96/ssbi-dataset).

SSBI provides COCO annotations for the main cheque fields. The annotations are converted to YOLO format before training.

For validation, the project uses a **template-based split** rather than a random image split. Three complete cheque templates are held out from training so that validation measures how well the detector generalizes to cheque layouts it has not seen before.

The dataset contains 3,052 images and 13,621 mapped bounding boxes across the target fields.

## Project Structure

```text
cheque-field-extraction/
├── notebooks/
│   └── cheque_intelligence.ipynb
├── src/
│   ├── coco_to_yolo.py
│   ├── train.py
│   ├── predict.py
│   └── ...
├── requirements.txt
└── README.md
```

The notebook contains the full experimentation and evaluation workflow, while the scripts in `src/` handle preprocessing, training, and inference.

## Setup

Clone the repository and create a virtual environment:

```bash
python -m venv .venv
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-enabled GPU is recommended for training, although inference can also run on CPU.

## Preparing the Data

Download the SSBI dataset and place it under:

```text
data/ssbi/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── train/
└── val/
```

Convert the COCO annotations to YOLO format:

```bash
python src/coco_to_yolo.py \
    --train-ann data/ssbi/annotations/instances_train.json \
    --images-dir data/ssbi/train \
    --out dataset \
    --split-strategy template
```

If separate validation annotations are available, they can also be passed directly to the conversion script.

## Training

Train the field detector with:

```bash
python src/train.py --data dataset/data.yaml
```

The default configuration uses 1024px images to preserve smaller cheque fields that can lose detail at lower resolutions.

Rotation, shear, perspective, translation, and other augmentations are also applied during training to reduce the gap between the clean synthetic training images and real scanned or photographed cheques.

Horizontal flipping is disabled because cheque layout and text direction are spatially meaningful.

The best model weights are saved to:

```text
runs/detect/cheque_fields/weights/best.pt
```

## Inference

Run the complete detection and OCR pipeline on an image:

```bash
python src/predict.py \
    --weights runs/detect/cheque_fields/weights/best.pt \
    --image path/to/cheque.jpg
```

A folder of images can also be processed:

```bash
python src/predict.py \
    --weights runs/detect/cheque_fields/weights/best.pt \
    --image-dir samples/ \
    --out-dir outputs/
```

Each image produces:

* a structured JSON file containing the extracted fields
* an annotated image showing the detected regions


## Limitations

The detector is trained primarily on synthetic cheque images, so performance can degrade on real cheques with unfamiliar layouts, handwriting, blur, shadows, skew, or other image artifacts.

`bank_name`, `account_number`, `cheque_number`, and `micr_line` are currently extracted using heuristics because the SSBI dataset does not provide annotations for these fields.

Handwritten text remains one of the more difficult parts of the pipeline, particularly for payee names and written amounts.

The current version also does not verify signatures or determine whether a cheque is fraudulent. It provides the field extraction layer that can support those downstream checks.

## Future Work

The next step is to extend the extraction pipeline with fraud-focused validation, including:

* comparing numeric and written cheque amounts
* signature verification
* MICR and account-format validation
* duplicate cheque detection
* image tampering detection
* confidence-based human review
* training and evaluation on a larger set of real cheque images

## Notebook

The full model development process, validation strategy, OCR pipeline, and real-world generalization experiments are documented in:

`notebooks/OCR_Cheque_Field_Detection.ipynb`
