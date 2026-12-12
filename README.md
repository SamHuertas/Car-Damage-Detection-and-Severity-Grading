# Car damage detection and severity grading

CSC173 Deep Computer Vision project. Goal: from one photo of a car, find the damage (8 types) and the car parts
(21 parts) with two YOLOv8 segmentation models, match each damage to its part, and grade the photo as none, minor,
moderate or severe.

Upload a photo of a car. Two YOLOv8 segmentation models find the damage (8 types) and the car parts (21 parts), each
damage is matched to the part it is on, and rules turn that into one grade: **none, minor, moderate or severe**, with
the reasons.

![example](docs/images/example_1088.jpg)

The web app shows the photo untouched, the grade with its reasons, and one numbered row per damage; hovering a
row (or a spot on the photo) highlights that damage and greys out the rest.

![web app](docs/images/app.jpg)

> Screening demo only. It judges visible damage, not structural or mechanical damage, and is not a repair-cost
> estimate or insurance decision. The damage model is weak (see [TRAINING.md](TRAINING.md)).

## Setup

Python 3.10 or newer. For training, a CUDA GPU is strongly recommended; the app also runs on a CPU.

```bash
git clone <your repository URL> car-damage-grading
cd car-damage-grading
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

For a GPU, install the CUDA build of PyTorch first (see pytorch.org), e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu126`.

The trained weights are included in `weights/`, so the app and `predict` work without training.

## Use

```bash
python -m cardamage serve                        # web app at http://127.0.0.1:7860
python -m cardamage predict --source photo.jpg   # or a folder; writes outputs/predictions/
```

`predict` writes an annotated image and a JSON file per photo:

```json
{
  "image": "photo.jpg",
  "grade": "moderate",
  "reasons": ["fender: damages together cover 40% of the part"],
  "car_coverage": 0.0652,
  "damages": [
    {"type": "dent", "part": "fender", "conf": 0.652, "part_share": 0.2221, "area_fraction": 0.04195},
    "..."
  ]
}
```

## How it works

1. **Damage model** (YOLOv8s-seg): outlines of dents, scratches, paint chips, flaking, corrosion, cracks, broken and
   missing parts.
2. **Parts model** (YOLOv8n-seg): outlines of 21 car parts (hood, doors, bumpers, windshield, ...).
3. **Matching:** each damage goes to the part it overlaps most; this also gives the share of that part that is
   damaged, and how much of the whole visible car is damaged.
4. **Grading:** rules based on the damage type, part, share of the part, number of damaged panels and car
   coverage. The full rules are in [GRADING.md](GRADING.md).

How the models were trained and scored, and what was tried: [TRAINING.md](TRAINING.md).
Progress reports: [progress.md](progress.md).

## Commands

| Command | Does |
|---|---|
| `download` | fetch the dataset from Hugging Face into `data/raw/` |
| `inspect` | report the dataset's classes and counts |
| `prepare` | convert labels, group near-duplicate photos, split train/val/test |
| `train --task damage\|parts` | train a model into `runs/` |
| `evaluate --task ... --weights ...` | score a model on the test split |
| `predict --source ...` | grade photos, save images and JSON |
| `serve` | start the web app (`--share` for a public link, e.g. on Colab) |

Run them as `python -m cardamage <command>`; add `--help` to see the options.

## Files

```
config.yaml           all settings: data, training, models, app, grading rules
src/cardamage/
  data.py             download, inspect, convert, dedupe, split
  train.py            train and evaluate (Ultralytics)
  pipeline.py         run both models on a photo, match damage to parts, grade
  grading.py          the grading rules
  visualize.py        annotated image and the app's hover view
  app.py              Gradio web app
  config.py           reads config.yaml
  __main__.py         command line
tests/                pytest; no models or data needed
weights/              the trained models used by the app
notebooks/            Colab notebook for training on a free GPU
docs/images/          pictures used in these docs
README.md, TRAINING.md, GRADING.md
```

Created when you run the commands (not in the repository): `data/`, `runs/`, `outputs/`.

## Tests

```bash
pytest
ruff check src tests
```

The tests replace the models with small stub functions, so they run in seconds without a GPU, weights or dataset.
