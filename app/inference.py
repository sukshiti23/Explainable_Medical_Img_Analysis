"""Inference and Grad-CAM orchestration for the web application."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from app.gradcam import create_overlay, make_gradcam
from datasets.preprocessing import load_pil_image
from models.predict import load_predictor


def load_model(model_path: str | Path) -> tf.keras.Model:
    """Load a Keras checkpoint for app inference."""
    return load_predictor(model_path)


def predict_pil(model: tf.keras.Model, image: Image.Image, image_size: int = 224,
                class_index: int | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Predict probabilities and optionally return heatmap and RGB overlay."""
    original = ImageOps.exif_transpose(image).convert("RGB")
    resized = original.resize((image_size, image_size), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    batch = tf.keras.applications.densenet.preprocess_input(batch)
    probabilities = np.asarray(model(batch, training=False))[0]
    if class_index is None:
        return probabilities, None, None
    cam = make_gradcam(model, batch, class_index, image_size)
    heatmap, overlay = create_overlay(np.asarray(original), cam)
    return probabilities, heatmap, overlay


def predict_bytes(model: tf.keras.Model, data: bytes, image_size: int = 224,
                  class_index: int | None = None):
    """Decode an uploaded image and run prediction."""
    try:
        image = Image.open(BytesIO(data))
    except (OSError, ValueError) as exc:
        raise ValueError("The uploaded file is not a supported image.") from exc
    return image, predict_pil(model, image, image_size, class_index)
