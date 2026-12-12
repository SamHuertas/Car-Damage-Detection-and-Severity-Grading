"""From a photo to a graded result: run both models, match damage to parts, grade.

`models` is a dict {"damage": fn, "parts": fn}. Each fn takes a BGR image and returns a list of
(label, conf, mask) with boolean masks the size of the image, so analyze() can be tested with
stub functions instead of real models.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from cardamage.config import load_config, resolve
from cardamage.grading import grade_by_rules

log = logging.getLogger(__name__)

Detections = list[tuple[str, float, np.ndarray]]
Models = dict[str, Callable[[np.ndarray], Detections]]
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


# ---- models -------------------------------------------------------------------------------


def norm_name(name: str) -> str:
    """'Front-bumper' -> 'front_bumper', 'Paint chip' -> 'paint_chip'."""
    return name.lower().replace("-", "_").replace(" ", "_")


def _make_runner(weights: Path, conf: float, imgsz: int) -> Callable[[np.ndarray], Detections]:
    from ultralytics import YOLO

    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found; see TRAINING.md to train or copy weights")
    model = YOLO(str(weights))

    def run(image: np.ndarray) -> Detections:
        res = model.predict(image, conf=conf, imgsz=imgsz, retina_masks=True, verbose=False)[0]
        if res.masks is None:
            return []
        masks = res.masks.data.cpu().numpy() > 0.5
        return [
            (norm_name(res.names[int(c)]), float(s), m)
            for c, s, m in zip(res.boxes.cls, res.boxes.conf, masks)
        ]

    return run


def load_models() -> Models:
    """Load both models once, with the weights, image size and confidence from config.yaml."""
    cfg = load_config("models")
    return {task: _make_runner(resolve(c["weights"]), c["conf"], c["imgsz"]) for task, c in cfg.items()}


# ---- matching (pure numpy) ----------------------------------------------------------------


def match_damage_to_parts(
    damage_masks: np.ndarray, part_masks: np.ndarray, part_labels: list[str]
) -> list[tuple[str | None, float]]:
    """For each damage mask (D,H,W): (best part label, part share), or (None, 0.0).

    The best part is the one (P,H,W) with the most overlapping pixels. Part share = overlapping
    pixels / that part's pixels, i.e. how much of the part is damaged.
    """
    n = len(damage_masks)
    if n == 0 or len(part_masks) == 0:
        return [(None, 0.0)] * n
    d = np.asarray(damage_masks).reshape(n, -1).astype(np.float32)
    p = np.asarray(part_masks).reshape(len(part_masks), -1).astype(np.float32)
    overlap = d @ p.T  # (D, P) pixel counts
    part_area = p.sum(axis=1)
    out: list[tuple[str | None, float]] = []
    for i, b in enumerate(overlap.argmax(axis=1)):
        if overlap[i, b] > 0:
            out.append((part_labels[b], float(overlap[i, b] / max(part_area[b], 1.0))))
        else:
            out.append((None, 0.0))
    return out


def car_coverage(damage_masks: np.ndarray, part_masks: np.ndarray) -> float | None:
    """Share of the visible car that is damaged: damage pixels on any part / pixels of all parts.

    None when no part is detected.
    """
    if len(part_masks) == 0:
        return None
    car = np.asarray(part_masks).any(axis=0)
    if not car.any():
        return None
    if len(damage_masks) == 0:
        return 0.0
    return float((np.asarray(damage_masks).any(axis=0) & car).sum() / car.sum())


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    """Outline(s) of a boolean mask as lists of [x, y] points (slightly simplified)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = [cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2).tolist() for c in contours]
    return [p for p in polys if len(p) >= 3]


# ---- analyze one photo --------------------------------------------------------------------


def analyze(
    image: np.ndarray,
    models: Models,
    rules: dict | None = None,
    name: str = "image",
    with_polygons: bool = False,
) -> tuple[dict, np.ndarray]:
    """Run both models on a BGR image and grade it. Returns (result, damage masks).

    result = {image, grade, reasons, car_coverage, damages}; each damage has type, part, conf,
    part_share and area_fraction (+ polygons when with_polygons, for the web app).
    """
    rules = rules or load_config("grading")
    h, w = image.shape[:2]
    damage = models["damage"](image)
    parts = models["parts"](image)
    d_masks = np.stack([m for _, _, m in damage]) if damage else np.zeros((0, h, w), bool)
    p_masks = np.stack([m for _, _, m in parts]) if parts else np.zeros((0, h, w), bool)
    matched = match_damage_to_parts(d_masks, p_masks, [lbl for lbl, _, _ in parts])
    entries = []
    for (label, conf, mask), (part, share) in zip(damage, matched):
        entry = {
            "type": label,
            "part": part,
            "conf": round(conf, 3),
            "part_share": round(share, 4),
            "area_fraction": round(float(mask.sum()) / (h * w), 5),
        }
        if with_polygons:
            entry["polygons"] = mask_to_polygons(mask)
        entries.append(entry)
    confident = [i for i, e in enumerate(entries) if e["conf"] >= rules["min_conf"]]
    coverage = car_coverage(d_masks[confident], p_masks)
    grade, reasons = grade_by_rules(entries, rules, coverage)
    result = {
        "image": name,
        "grade": grade,
        "reasons": reasons,
        "car_coverage": None if coverage is None else round(coverage, 4),
        "damages": entries,
    }
    return result, d_masks


def predict(source: str, limit: int | None = None) -> list[dict]:
    """Analyze an image or a folder; writes outputs/predictions/<name>.jpg and .json."""
    from cardamage.visualize import draw_result

    src = Path(source)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT) if src.is_dir() else [src]
    models, rules = load_models(), load_config("grading")
    out_dir = resolve(load_config("data")["outputs_dir"]) / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for p in paths[:limit]:
        image = cv2.imread(str(p))
        if image is None:
            log.warning("skipping unreadable image %s", p)
            continue
        result, masks = analyze(image, models, rules, name=p.name)
        cv2.imwrite(str(out_dir / f"{p.stem}.jpg"), draw_result(image, masks, result))
        (out_dir / f"{p.stem}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        results.append(result)
        log.info("%s: %s, %d damages", p.name, result["grade"], len(result["damages"]))
    return results
