"""Single-image prediction helpers."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf

from datasets.preprocessing import load_pil_image


def load_predictor(model_path: str | Path) -> tf.keras.Model:
    """Load a saved Keras model with a clear missing-file error."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {path}")
    return tf.keras.models.load_model(path)


def predict_image(model: tf.keras.Model, image_path: str | Path,
                  image_size: int = 224) -> np.ndarray:
    """Return one probability per model output for an image file."""
    _, batch = load_pil_image(image_path, image_size)
    return np.asarray(model(batch, training=False))[0]
