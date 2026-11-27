"""Reproducibility and device setup."""
import os
import random
import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and TensorFlow random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def configure_device(mixed_precision: bool = True) -> str:
    """Enable GPU memory growth and optional mixed precision; return device label."""
    devices = tf.config.list_physical_devices("GPU")
    for device in devices:
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass
    if devices and mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")
    return "GPU" if devices else "CPU"
