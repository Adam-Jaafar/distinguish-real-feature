"""Load the public Problem 1.10 manifest and individual TEM series."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_manifest(data_dir: str | Path) -> list[dict[str, str]]:
    """Read ``cases.csv`` while preserving its metadata as strings."""
    path = Path(data_dir) / "cases.csv"
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_series(data_dir: str | Path, row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frames, stage_nm)`` for a manifest row, with basic shape checks."""
    root = Path(data_dir).resolve()
    path = (root / row["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Series path escapes data directory: {row['file']}")

    with np.load(path, allow_pickle=False) as archive:
        frames = np.asarray(archive["frames"])
        stage_nm = np.asarray(archive["stage_nm"], dtype=np.float64)

    if frames.ndim != 3 or frames.shape[0] != 5:
        raise ValueError(f"Expected five 2D frames, got {frames.shape} for {path.name}")
    if stage_nm.shape != (frames.shape[0], 2):
        raise ValueError(f"Expected one (x, y) stage position per frame, got {stage_nm.shape}")
    return frames, stage_nm


def load_dev_labels(data_dir: str | Path) -> dict[str, str]:
    """Return development labels keyed by case ID."""
    path = Path(data_dir) / "dev_labels.csv"
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {row["case"]: row["origin"] for row in csv.DictReader(handle)}

