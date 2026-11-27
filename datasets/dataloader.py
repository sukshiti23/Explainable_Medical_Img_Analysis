"""Efficient tf.data input pipeline."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import pandas as pd

from datasets.augmentation import augment_image
from datasets.preprocessing import preprocess_image


def make_dataset(frame: pd.DataFrame, labels: list[str], image_size: int = 224,
                 batch_size: int = 16, training: bool = False,
                 cache: bool = False, num_parallel_calls: int | None = None,
                 seed: int = 42) -> tf.data.Dataset:
    """Build a batched, prefetched dataset from a split metadata frame."""
    if frame.empty:
        raise ValueError("Cannot build a dataset from an empty split.")
    paths = frame["image_path"].astype(str).to_numpy()
    targets = frame[labels].to_numpy(dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, targets))
    if training:
        dataset = dataset.shuffle(min(len(paths), 8192), seed=seed, reshuffle_each_iteration=True)
    parallel = num_parallel_calls or tf.data.AUTOTUNE

    def read_image(path: tf.Tensor, target: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return preprocess_image(image, image_size), target

    dataset = dataset.map(read_image, num_parallel_calls=parallel)
    if cache:
        dataset = dataset.cache()
    if training:
        dataset = dataset.map(augment_image, num_parallel_calls=parallel)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
