# Training and evaluation

How the two models in `weights/` were made, how they were scored, and what was tried. Every step is a command, so
the whole thing can be repeated.

| Model | File | What it finds | Architecture | Image size |
|---|---|---|---|---|
| Damage | `weights/damage.pt` | 8 damage types, as outlines | YOLOv8s-seg | 640 px |
| Parts | `weights/parts.pt` | 21 car parts, as outlines | YOLOv8n-seg | 512 px |

Both are instance segmentation models: for every object they give a class, a confidence and a pixel mask. The masks
are what the grading needs (share of a panel, coverage of the car), so plain bounding boxes would not be enough.

## 1. Dataset

[DrBimmer/car-parts-and-damage-dataset](https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset) on
Hugging Face. It has two separate sets of photos, both annotated with polygons in Supervisely format:

| Subset | Photos | Classes | Typical photo size |
|---|---|---|---|
| Damage | 814 | missing part, broken part, scratch, cracked, dent, flaking, paint chip, corrosion | about 800 x 600 |
| Parts | 998 | quarter panel, front/back wheel, back window, trunk, front/back door, rocker panel, grille, windshield, front window, headlight, back windshield, hood, fender, tail light, license plate, front/back bumper, mirror, roof | about 800 x 600 |

The dataset's folder names are swapped: "Car damages dataset" holds the parts, "Car parts dataset" holds the
damage. `config.yaml` maps them the right way round.

```bash
python -m cardamage download   # fetch into data/raw/
python -m cardamage inspect    # outputs/inspect_report.md: classes, counts, photo sizes
```

## 2. Preparing the data

```bash
python -m cardamage prepare
```

For each subset this does three things (code in `src/cardamage/data.py`):

1. **Convert** each polygon to a YOLO segmentation label (class id + corner points scaled to 0..1). Polygons with
   holes keep only their outer edge (140 in parts, 4 in damage), since YOLO labels cannot hold holes.
2. **Group near-duplicates.** Every photo gets a perceptual hash; photos whose hashes differ by 6 bits or less are
   treated as the same picture. This found 9 such photos in parts and 4 in damage.
3. **Split 70 / 15 / 15** into train, validation and test, with seed 42. A group of near-duplicates always goes to
   one split together, so the test photos are never copies of training photos.

| Subset | Train | Validation | Test |
|---|---|---|---|
| Damage | 570 | 122 | 122 |
| Parts | 698 | 150 | 150 |

Every class appears in every split (`outputs/split_stats.md` lists the counts). The rarest damage class is
"cracked", with only 53 examples in training.

- The **training** split is what the model learns from.
- The **validation** split is checked after every epoch, to pick the best epoch and to stop early.
- The **test** split is used once at the end for the scores below. It is also what the grading rules were checked on.

## 3. Training

```bash
python -m cardamage train --task damage
python -m cardamage train --task parts
```

`src/cardamage/train.py` hands the settings from `config.yaml` to Ultralytics:

| Setting | Value | Meaning |
|---|---|---|
| Start weights | `yolov8s-seg.pt` (damage), `yolov8n-seg.pt` (parts) | pretrained on COCO, then fine-tuned here |
| Image size | 640 (damage), 512 (parts) | photos are resized to this for training |
| Epochs | 40 | passes over the training photos |
| Patience | 10 | stop if validation has not improved for 10 epochs |
| Batch | 8 | photos per step (fits a 4 GB GPU) |
| Seed | 0, deterministic | repeatable runs |
| Mixed precision | on | faster, less memory |
| Optimizer, learning rate, augmentation | Ultralytics defaults | e.g. mosaic, flips, colour changes |

Each run writes to `runs/<task>/<name>/`: `weights/best.pt` (best validation epoch), `weights/last.pt`,
`results.csv` (losses and scores per epoch) and plots. If a run stops halfway (sleep, Colab disconnect), continue it:

```bash
python -m cardamage train --task damage --resume
```

To use new weights, copy them into place:

```bash
cp runs/damage/yolov8s/weights/best.pt weights/damage.pt
cp runs/parts/yolov8n/weights/best.pt weights/parts.pt
```

**Hardware.** The models were trained on a laptop GPU (NVIDIA GTX 1050 Ti, 4 GB) with Ultralytics 8.4 and PyTorch
2.14. The damage model took about 1.4 hours. `notebooks/colab_train.ipynb` runs the same commands on Google Colab,
with runs saved to Google Drive.

**Why these two sizes.** YOLOv8n has about 3 million parameters and YOLOv8s about 12 million. The parts model
already scores well with the small one, so it stays small and fast. The damage model is harder, and YOLOv8s scored
clearly better than YOLOv8n (below), so it uses the bigger one.

### Training curves

Damage model (YOLOv8s): losses fall and validation scores still rise at epoch 40, so the best epoch is the last one.

![damage training curves](docs/images/damage_training.png)

Parts model (YOLOv8n):

![parts training curves](docs/images/parts_training.png)

## 4. Evaluation

```bash
python -m cardamage evaluate --task damage --weights weights/damage.pt --imgsz 640
python -m cardamage evaluate --task parts --weights weights/parts.pt --imgsz 512
```

This scores the model on the **test** split and writes `outputs/metrics_<task>.json` and `.md`, with per-class
scores and a confusion matrix. Use the same image size the model was trained at.

**How to read the scores.** A prediction counts as correct when it has the right class and overlaps the true outline
enough. *mAP50* is the average precision when "enough" means 50% overlap (IoU 0.5); *mAP50-95* averages over
stricter overlaps from 50% to 95%. *Box* scores compare bounding boxes, *mask* scores compare the pixel outlines.
Precision is the share of predictions that are right, recall the share of true objects that are found. All are 0 to
1, higher is better.

### Parts model (YOLOv8n, 512 px)

| | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Box | 0.870 | 0.646 | 0.874 | 0.808 |
| Mask | 0.854 | 0.534 | 0.870 | 0.801 |

Good on all 21 parts. Best: wheels, windshields, hood, doors (mask AP50 0.91 to 0.97). Weakest: trunk (0.55),
tail light (0.68) and license plate (0.68). 9 ms per photo.

### Damage model (YOLOv8s, 640 px)

| | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Box | 0.143 | 0.079 | 0.253 | 0.167 |
| Mask | 0.128 | 0.066 | 0.248 | 0.152 |

| Class | Box AP50 | Mask AP50 | Training examples |
|---|---|---|---|
| Missing part | 0.419 | 0.417 | 436 |
| Broken part | 0.267 | 0.183 | 1043 |
| Dent | 0.153 | 0.141 | 1142 |
| Cracked | 0.140 | 0.140 | 53 |
| Scratch | 0.068 | 0.043 | 2334 |
| Paint chip | 0.062 | 0.054 | 978 |
| Corrosion | 0.020 | 0.043 | 202 |
| Flaking | 0.013 | 0.001 | 219 |

**This model is weak.** It finds large damage (missing and broken parts, dents) reasonably often, and mostly misses
the small kinds. 25 ms per photo.

## 5. Experiments

All damage-model runs used the same data and split and were scored on the test split:

| Run | Change | Box mAP50 | Mask mAP50 | Mask mAP50-95 | ms/photo |
|---|---|---|---|---|---|
| YOLOv8n, 512 px | smaller model; stopped early at epoch 25 | 0.109 | 0.100 | 0.043 | 10 |
| **YOLOv8s, 640 px** | **used** | **0.143** | **0.128** | **0.066** | **25** |
| YOLOv8s, 960 px | bigger images, batch 4, 4.7 h | 0.148 | 0.127 | 0.067 | 89 |
| YOLOv8s, 640 px, overlap mask off | overlapping masks kept apart (`--no-overlap-mask`) | 0.147 | 0.128 | 0.070 | 26 |

- **YOLOv8s over YOLOv8n:** +28% mask mAP50, worth the extra time per photo.
- **Bigger images (960 px):** the idea was that small damage would show more pixels. It made no real difference and
  is 3.5 times slower, so it was not used.
- **Overlap mask off:** by default YOLO merges overlapping masks of one photo into one label image, and in this
  dataset many damages lie inside others. Keeping them apart gave the same score, so the default was kept.

Commands for these runs:

```bash
python -m cardamage train --task damage --model yolov8n-seg.pt --imgsz 512
python -m cardamage train --task damage --imgsz 960 --batch 4 --patience 15 --name yolov8s_960
python -m cardamage train --task damage --no-overlap-mask --patience 15 --name yolov8s_nooverlap
python -m cardamage evaluate --task damage --weights runs/damage/yolov8s_960/weights/best.pt --imgsz 960 --tag 960
```

## 6. Why the damage model is weak

A check of all 814 damage labels found three main causes:

- **Small objects.** At 640 px, 51% of paint chips, 31% of scratches and 22% of flaking marks are smaller than
  100 pixels, and many scratches are under 3 pixels wide. Those are the classes the model misses most.
- **Damage inside damage.** Many outlines lie almost completely inside another class's outline: 767 scratches inside
  dents, 496 scratches inside broken parts, 263 dents inside broken parts. The same spot often has two correct answers,
  which confuses both training and scoring.
- **Few examples.** "Cracked" has 53 training examples, corrosion 202, flaking 219.

The parts model has none of these problems: parts are large, clearly separated and labelled consistently.

Ideas that were not tried: merging the small classes (scratch, paint chip, flaking) into one "surface damage" class,
cropping photos into tiles so small damage is larger, or more labelled photos.

## 7. Reproducing everything

```bash
pip install -e ".[dev]"
python -m cardamage download
python -m cardamage inspect
python -m cardamage prepare
python -m cardamage train --task damage
python -m cardamage train --task parts
python -m cardamage evaluate --task damage --weights runs/damage/yolov8s/weights/best.pt --imgsz 640
python -m cardamage evaluate --task parts --weights runs/parts/yolov8n/weights/best.pt --imgsz 512
```

Results can differ slightly between GPUs and library versions even with the same seed.
