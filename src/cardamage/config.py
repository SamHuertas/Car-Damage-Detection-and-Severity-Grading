"""Read config.yaml and resolve paths against the repository root."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(section: str | None = None) -> dict:
    """The whole config.yaml, or one section of it (e.g. data, train, models, grading)."""
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg if section is None else cfg[section]


def resolve(path: str | Path) -> Path:
    """A config path made absolute (relative paths start at the repository root)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
