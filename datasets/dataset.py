"""Metadata parsing and leakage-safe train/validation/test splitting."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from datasets.preprocessing import resolve_image_path

NO_FINDING = "No Finding"


def load_metadata(csv_path: str | Path, image_dir: str | Path,
                  labels: Sequence[str]) -> pd.DataFrame:
    """Load metadata and keep only images that exist on disk."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"NIH metadata CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)

    required = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    # Create one binary column per disease
    findings = frame["Finding Labels"].fillna("").map(
        lambda value: set(str(value).split("|"))
    )

    for label in labels:
        frame[label] = findings.map(
            lambda values: int(label in values)
        ).astype("int8")

    image_root = Path(image_dir)

    # Find all available images
    discovered = {path.name: path for path in image_root.rglob("*.png")}

    # Keep only rows whose image exists
    frame = frame[frame["Image Index"].isin(discovered.keys())].copy()

    # Map image paths
    frame["image_path"] = frame["Image Index"].map(
        lambda name: str(discovered[name])
    )

    # Limit dataset to first 5000 images
    frame = frame.head(5000).reset_index(drop=True)

    print(f"Using {len(frame)} images for training.")

    return frame


def split_metadata(frame: pd.DataFrame, train_fraction: float = 0.70,
                   validation_fraction: float = 0.15,
                   seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by patient ID so images from one patient cannot cross partitions."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if test_fraction <= 0:
        raise ValueError("Train and validation fractions must sum to less than one.")
    groups = frame["Patient ID"].astype(str).to_numpy()
    first = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_idx, remainder_idx = next(first.split(frame, groups=groups))
    remainder = frame.iloc[remainder_idx]
    relative_validation = validation_fraction / (validation_fraction + test_fraction)
    second = GroupShuffleSplit(n_splits=1, train_size=relative_validation,
                               random_state=seed + 1)
    val_local, test_local = next(second.split(remainder, groups=groups[remainder_idx]))
    return (frame.iloc[train_idx].reset_index(drop=True),
            remainder.iloc[val_local].reset_index(drop=True),
            remainder.iloc[test_local].reset_index(drop=True))
