"""Train a YOLOv8 segmentation model and evaluate it on the test split (Ultralytics)."""

import json
import logging
from pathlib import Path

from cardamage.config import load_config, resolve

log = logging.getLogger(__name__)


def _dataset_yaml(task: str) -> Path:
    path = resolve(load_config("data")["processed_dir"]) / task / "dataset.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m cardamage prepare` first")
    return path


def train_settings(task: str, overrides: dict | None = None) -> dict:
    """Shared train settings + the task's own + non-empty CLI overrides (pure)."""
    cfg = load_config("train")
    settings = {k: v for k, v in cfg.items() if k not in ("damage", "parts")}
    settings.update(cfg[task])
    settings.update({k: v for k, v in (overrides or {}).items() if v is not None})
    settings.setdefault("name", Path(settings["model"]).stem.removesuffix("-seg"))
    return settings


def train(task: str, overrides: dict | None = None, resume: bool = False) -> Path:
    """Train the 'damage' or 'parts' model into runs/<task>/<name>/. Returns best.pt."""
    from ultralytics import YOLO

    settings = train_settings(task, overrides)
    name = settings.pop("name")
    if resume:
        last = resolve("runs") / task / name / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"{last} not found; nothing to resume")
        model = YOLO(str(last))
        model.train(resume=True)
        return Path(model.trainer.best)
    model = YOLO(settings.pop("model"))
    log.info("training %s: %s", task, settings)
    model.train(
        data=str(_dataset_yaml(task)),
        project=str(resolve("runs") / task),
        name=name,
        exist_ok=True,
        deterministic=True,
        **settings,
    )
    best = Path(model.trainer.best)
    log.info("best weights: %s (copy to weights/%s.pt to use it)", best, task)
    return best


def _scores(m, names: dict) -> dict:
    """Ultralytics box or mask metrics -> plain dict (overall + per-class AP)."""
    per_class = {
        names[int(c)]: {"ap50": float(m.ap50[i]), "ap50_95": float(m.all_ap[i].mean())}
        for i, c in enumerate(m.ap_class_index)
    }
    return {
        "map50": float(m.map50),
        "map50_95": float(m.map),
        "precision": float(m.mp),
        "recall": float(m.mr),
        "per_class": per_class,
    }


def evaluate(task: str, weights: str, tag: str | None = None, imgsz: int | None = None) -> dict:
    """Score weights on the test split; writes outputs/metrics_<task>[_tag].json and .md."""
    from ultralytics import YOLO

    imgsz = imgsz or load_config("train")[task]["imgsz"]
    res = YOLO(weights).val(
        data=str(_dataset_yaml(task)), split="test", imgsz=imgsz, plots=True, verbose=False
    )
    out = {
        "task": task,
        "weights": str(weights),
        "imgsz": imgsz,
        "box": _scores(res.box, res.names),
        "mask": _scores(res.seg, res.names),
        "speed_ms": {k: float(v) for k, v in res.speed.items()},
        "confusion_matrix": {
            "labels": list(res.names.values()) + ["background"],
            "matrix": res.confusion_matrix.matrix.tolist(),
        },
    }
    out_dir = resolve(load_config("data")["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"metrics_{task}" + (f"_{tag}" if tag else "")
    (out_dir / f"{stem}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(metrics_markdown(out), encoding="utf-8")
    log.info("box mAP50=%.3f mask mAP50=%.3f", out["box"]["map50"], out["mask"]["map50"])
    return out


def metrics_markdown(m: dict) -> str:
    """Overall and per-class table for one evaluation (pure)."""
    lines = [
        f"# {m['task']} metrics (test split)",
        "",
        f"weights: `{m['weights']}`, image size {m['imgsz']}",
        "",
        "| | mAP50 | mAP50-95 | precision | recall |",
        "|---|---|---|---|---|",
    ]
    for k in ("box", "mask"):
        s = m[k]
        lines.append(
            f"| {k} | {s['map50']:.3f} | {s['map50_95']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} |"
        )
    lines += [
        "",
        "| class | box AP50 | box AP50-95 | mask AP50 | mask AP50-95 |",
        "|---|---|---|---|---|",
    ]
    nan = {"ap50": float("nan"), "ap50_95": float("nan")}
    for c, b in m["box"]["per_class"].items():
        k = m["mask"]["per_class"].get(c, nan)
        lines.append(f"| {c} | {b['ap50']:.3f} | {b['ap50_95']:.3f} | {k['ap50']:.3f} | {k['ap50_95']:.3f} |")
    lines += ["", f"inference: {m['speed_ms']['inference']:.1f} ms/image", ""]
    return "\n".join(lines)
