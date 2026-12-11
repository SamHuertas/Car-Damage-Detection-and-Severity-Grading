# Car damage detection and severity grading

CSC173 Deep Computer Vision project. Goal: from one photo of a car, find the damage (8 types) and the car parts
(21 parts) with two YOLOv8 segmentation models, match each damage to its part, and grade the photo as none, minor,
moderate or severe.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

For a GPU, install the CUDA build of PyTorch first (see pytorch.org).

## Data

```bash
python -m cardamage download   # Hugging Face dataset into data/raw/
python -m cardamage inspect    # outputs/inspect_report.md
python -m cardamage prepare    # YOLO labels, near-duplicate groups, 70/15/15 split into data/processed/
```


