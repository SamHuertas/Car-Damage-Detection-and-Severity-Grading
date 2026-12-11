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
python -m cardamage download
python -m cardamage inspect
python -m cardamage prepare
```

## Training and evaluation

```bash
python -m cardamage train --task damage
python -m cardamage train --task parts
python -m cardamage evaluate --task damage --weights runs/damage/<run>/weights/best.pt
```
