"""Image and metadata preprocessing for NIH ChestX-ray14."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


def preprocess_image(image: tf.Tensor, image_size: int = 224) -> tf.Tensor:
    """Resize RGB pixels and apply DenseNet's ImageNet preprocessing."""
    image = tf.image.resize(image, (image_size, image_size), antialias=True)
    image = tf.keras.applications.densenet.preprocess_input(tf.cast(image, tf.float32))
    return image


def load_pil_image(path: str | Path, image_size: int = 224) -> tuple[Image.Image, np.ndarray]:
    """Read an image safely, normalize its orientation, and return RGB and tensor input."""
    try:
        with Image.open(path) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
            resized = original.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32)
            tensor = tf.keras.applications.densenet.preprocess_input(arr)
            return original.copy(), np.expand_dims(tensor, axis=0)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read image '{path}': {exc}") from exc


def resolve_image_path(filename: str, image_dir: str | Path) -> Path:
    """Resolve a dataset image, including the official image shard layout."""
    base = Path(image_dir)
    candidate = base / filename
    if candidate.is_file():
        return candidate
    matches = list(base.glob(f"**/{Path(filename).name}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Image '{filename}' was not found under {base}")


def validate_config(config: dict[str, Any]) -> None:
    """Fail early for invalid dataset split and image settings."""
    data = config["data"]
    fractions = (data["train_fraction"], data["validation_fraction"], data["test_fraction"])
    if any(value <= 0 or value >= 1 for value in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Train, validation, and test fractions must be positive and sum to 1.")
    if data["image_size"] < 32 or data["batch_size"] < 1:
        raise ValueError("image_size must be at least 32 and batch_size must be positive.")
