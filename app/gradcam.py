"""Grad-CAM explanations for the DenseNet121 multi-label classifier."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2


def find_last_convolutional_layer(model: tf.keras.Model) -> str:
    """Find the last convolutional layer inside the DenseNet backbone."""
    backbone = model.get_layer("densenet121")
    candidates = [layer.name for layer in backbone.layers
                  if isinstance(layer, tf.keras.layers.Conv2D)]
    if not candidates:
        raise ValueError("No Conv2D layer was found in the DenseNet backbone.")
    return candidates[-1]


def make_gradcam(model: tf.keras.Model, batch: np.ndarray, class_index: int,
                 image_size: int = 224, layer_name: str | None = None) -> np.ndarray:
    """Create a normalized Grad-CAM heatmap for one output label."""
    if not 0 <= class_index < int(model.output_shape[-1]):
        raise IndexError("class_index is outside the model output range.")
    backbone = model.get_layer("densenet121")
    # The nested backbone output is the final spatial feature map and keeps the
    # gradient graph connected to the outer classifier across Keras versions.
    grad_model = tf.keras.Model(
        model.inputs,
        [backbone.output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(batch, training=False)
        target_score = predictions[:, class_index]
    gradients = tape.gradient(target_score, conv_output)
    if gradients is None:
        raise RuntimeError("Could not compute Grad-CAM gradients for this model graph.")
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv_output, axis=-1)[0]
    cam = tf.nn.relu(cam)
    maximum = tf.reduce_max(cam)
    cam = tf.where(maximum > 0, cam / maximum, cam)
    cam = tf.image.resize(cam[..., tf.newaxis], (image_size, image_size)).numpy()[..., 0]
    return np.clip(cam, 0.0, 1.0)


def create_overlay(original_rgb: np.ndarray, heatmap: np.ndarray,
                   alpha: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    """Return a colored heatmap and its alpha-blended overlay."""
    height, width = original_rgb.shape[:2]
    resized = cv2.resize(heatmap.astype(np.float32), (width, height))
    colored = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_rgb.astype(np.uint8), 1 - alpha, colored, alpha, 0)
    return colored, overlay


def save_gradcam(original_rgb: np.ndarray, heatmap: np.ndarray,
                 output_path: str | Path, alpha: float = 0.40) -> Path:
    """Save a Grad-CAM overlay image and return its path."""
    _, overlay = create_overlay(original_rgb, heatmap, alpha)
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write Grad-CAM image to {path}")
    return path
