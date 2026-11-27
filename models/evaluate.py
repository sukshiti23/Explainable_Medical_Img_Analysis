"""Evaluation orchestration for a Keras multi-label classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from utils.metrics import evaluate_multilabel


def evaluate_model(model: tf.keras.Model, dataset: tf.data.Dataset,
                   labels: list[str], threshold: float = 0.5,
                   output_dir: str | Path = "reports/evaluation") -> dict[str, Any]:
    """Predict a dataset, save reports and figures, and return aggregate metrics."""
    y_true = np.concatenate([y.numpy() for _, y in dataset], axis=0)
    y_score = model.predict(dataset, verbose=1)
    return evaluate_multilabel(y_true, y_score, labels, threshold, output_dir)
