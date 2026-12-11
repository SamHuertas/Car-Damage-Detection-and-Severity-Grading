"""Dataset: download, inspect, convert to YOLO format, group near-duplicates and split.

Steps (each a CLI command):
  download  fetch the Hugging Face dataset into data/raw/
  inspect   write outputs/inspect_report.md (classes, counts, image sizes)
  prepare   convert -> dedupe -> split, for the damage and the parts subset, into data/processed/
"""

import json
import logging
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from cardamage.config import load_config, resolve

log = logging.getLogger(__name__)


# ---- download -----------------------------------------------------------------------------


def download() -> Path:
    """Fetch the dataset snapshot into data/raw/."""
    from huggingface_hub import snapshot_download

    cfg = load_config("data")
    target = resolve(cfg["raw_dir"])
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=cfg["repo_id"], repo_type="dataset", local_dir=target)
    log.info("dataset downloaded to %s", target)
    return target


# ---- inspect ------------------------------------------------------------------------------


def read_meta(subset_dir: Path) -> list[str]:
    """Class names of a Supervisely project in meta.json order (this is the class-id order)."""
    meta = json.loads((subset_dir / "meta.json").read_text(encoding="utf-8"))
    return [c["title"] for c in meta["classes"]]


def _subset_report(name: str, subset_dir: Path, expected: int) -> list[str]:
    ann_dir, img_dir = subset_dir / "File1" / "ann", subset_dir / "File1" / "img"
    classes = read_meta(subset_dir)
    per_class, images_with, sizes = Counter(), Counter(), Counter()
    holes = tiny = missing_img = 0
    ann_files = sorted(ann_dir.glob("*.json"))
    for f in ann_files:
        ann = json.loads(f.read_text(encoding="utf-8"))
        missing_img += not (img_dir / f.name[: -len(".json")]).exists()
        sizes[(ann["size"]["width"], ann["size"]["height"])] += 1
        seen = set()
        for o in ann["objects"]:
            per_class[o["classTitle"]] += 1
            seen.add(o["classTitle"])
            holes += bool(o["points"].get("interior"))
            tiny += len(o["points"]["exterior"]) < 3
        images_with.update(seen)
    ok = "OK" if len(classes) == expected else "MISMATCH"
    lines = [
        f"## {name}  (`{subset_dir.name}`)",
        "",
        f"- images: {len(ann_files)} (annotation files without an image: {missing_img})",
        f"- classes: {len(classes)} (expected {expected}: {ok})",
        f"- polygons with holes: {holes}; with fewer than 3 points: {tiny}",
        f"- most common image sizes: {sizes.most_common(3)}",
        "",
        "| id | class | instances | images |",
        "|---|---|---|---|",
    ]
    lines += [f"| {i} | {c} | {per_class[c]} | {images_with[c]} |" for i, c in enumerate(classes)]
    return lines + [""]


def inspect_dataset() -> Path:
    """Write outputs/inspect_report.md and return its path."""
    cfg = load_config("data")
    raw = resolve(cfg["raw_dir"])
    out = ["# Dataset inspection report", ""]
    for name, sub in cfg["subsets"].items():
        out += _subset_report(name, raw / sub["folder"], sub["expected_classes"])
    path = resolve(cfg["outputs_dir"]) / "inspect_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path


# ---- convert: Supervisely polygons -> YOLO segmentation labels -----------------------------


def polygon_to_yolo_line(class_id: int, points: list[list[float]], width: int, height: int) -> str | None:
    """'<class> x1 y1 x2 y2 ...' normalized and clipped to [0, 1], or None if < 3 points."""
    if len(points) < 3:
        return None
    coords = []
    for x, y in points:
        coords.append(f"{min(max(x / width, 0.0), 1.0):.6f}")
        coords.append(f"{min(max(y / height, 0.0), 1.0):.6f}")
    return f"{class_id} " + " ".join(coords)


def convert_subset(subset_dir: Path, out_dir: Path) -> dict:
    """Copy images and write YOLO labels into out_dir/{images,labels}. Returns counters."""
    class_id = {c: i for i, c in enumerate(read_meta(subset_dir))}
    img_out, lbl_out = out_dir / "images", out_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    stats = {"images": 0, "polygons": 0, "skipped": 0, "empty": 0}
    for ann_path in sorted((subset_dir / "File1" / "ann").glob("*.json")):
        img_name = ann_path.name[: -len(".json")]
        src_img = subset_dir / "File1" / "img" / img_name
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        with Image.open(src_img) as im:
            width, height = im.size  # trust the real image size over the annotation's
        lines = []
        for obj in ann["objects"]:
            # interior rings (holes) cannot be expressed in YOLO-seg and are ignored
            line = polygon_to_yolo_line(class_id[obj["classTitle"]], obj["points"]["exterior"], width, height)
            stats["skipped" if line is None else "polygons"] += 1
            if line:
                lines.append(line)
        stats["empty"] += not lines
        name = img_name.replace(" ", "_")
        shutil.copyfile(src_img, img_out / name)
        (lbl_out / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        stats["images"] += 1
    log.info("converted %s: %s", subset_dir.name, stats)
    return stats


# ---- dedupe: group near-duplicate photos so they never land in different splits ----------


def compute_hashes(image_paths: list[Path]) -> dict[str, int]:
    """Perceptual hash (phash) of each image as a 64-bit int, keyed by file name."""
    import imagehash

    out = {}
    for p in image_paths:
        with Image.open(p) as im:
            out[p.name] = int(str(imagehash.phash(im)), 16)
    return out


def group_by_hash(hashes: dict[str, int], threshold: int) -> list[list[str]]:
    """Groups of images whose hashes differ by at most `threshold` bits (connected components)."""
    names = sorted(hashes)
    parent = {n: n for n in names}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if (hashes[a] ^ hashes[b]).bit_count() <= threshold:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return sorted(groups.values())


# ---- split --------------------------------------------------------------------------------


def split_groups(groups: list[list[str]], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """Shuffle groups with the seed and fill train, val, test by image count.

    A group is never split, so near-duplicates stay in the same split.
    """
    order = [list(g) for g in sorted(groups)]
    random.Random(seed).shuffle(order)
    total = sum(len(g) for g in order)
    names = ["train", "val", "test"]
    targets = {n: ratios[n] * total for n in names}
    out: dict[str, list[str]] = {n: [] for n in names}
    for g in order:
        best = max(names, key=lambda n: targets[n] - len(out[n]))  # biggest shortfall
        out[best].extend(g)
    return {n: sorted(v) for n, v in out.items()}


def write_split_files(subset_dir: Path, splits: dict[str, list[str]], classes: list[str]) -> Path:
    """Write splits/*.txt (absolute image paths) and the YOLO dataset.yaml. Returns its path."""
    split_dir = subset_dir / "splits"
    split_dir.mkdir(exist_ok=True)
    for name, files in splits.items():
        lines = [str((subset_dir / "images" / f).resolve()) for f in files]
        (split_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = {
        "path": str(subset_dir.resolve()),
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "test": "splits/test.txt",
        "names": dict(enumerate(classes)),
    }
    yaml_path = subset_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return yaml_path


def _split_table(title: str, subset_dir: Path, splits: dict[str, list[str]], classes: list[str]) -> list[str]:
    """Markdown instances/images per class and split; warns about classes missing from a split."""
    inst = {s: Counter() for s in splits}
    imgs = {s: Counter() for s in splits}
    for s, files in splits.items():
        for f in files:
            label = subset_dir / "labels" / f"{Path(f).stem}.txt"
            ids = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
            inst[s].update(ids)
            imgs[s].update(set(ids))
    lines = [
        f"## {title}",
        "",
        "| class | " + " | ".join(f"{s} (inst/img)" for s in splits) + " |",
        "|---|" + "---|" * len(splits),
    ]
    for i, c in enumerate(classes):
        lines.append(f"| {c} | " + " | ".join(f"{inst[s][i]}/{imgs[s][i]}" for s in splits) + " |")
        for s in splits:
            if inst[s][i] == 0:
                log.warning("%s: class '%s' missing from %s", title, c, s)
    lines.append("| **images** | " + " | ".join(str(len(splits[s])) for s in splits) + " |")
    return lines + [""]


# ---- prepare ------------------------------------------------------------------------------


def prepare() -> None:
    """convert -> dedupe -> split for both subsets; writes outputs/split_stats.md."""
    cfg = load_config("data")
    raw, processed = resolve(cfg["raw_dir"]), resolve(cfg["processed_dir"])
    report = [
        "# Split statistics",
        "",
        f"seed={cfg['seed']}, ratios={cfg['split']}, dedupe threshold={cfg['dedupe_threshold']}",
        "",
    ]
    for name, sub in cfg["subsets"].items():
        src, out = raw / sub["folder"], processed / name
        convert_subset(src, out)
        groups = group_by_hash(compute_hashes(sorted((out / "images").iterdir())), cfg["dedupe_threshold"])
        dup = sum(len(g) for g in groups if len(g) > 1)
        (out / "groups.json").write_text(json.dumps(groups, indent=1), encoding="utf-8")
        splits = split_groups(groups, cfg["split"], cfg["seed"])
        classes = read_meta(src)
        write_split_files(out, splits, classes)
        title = f"{name} ({len(groups)} groups, {dup} images in duplicate groups)"
        report += _split_table(title, out, splits, classes)
        log.info("%s: %s", name, {k: len(v) for k, v in splits.items()})
    path = resolve(cfg["outputs_dir"]) / "split_stats.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report), encoding="utf-8")
    log.info("wrote %s", path)
