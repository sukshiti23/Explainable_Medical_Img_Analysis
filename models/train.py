"""Reusable Keras trainer with optional resume and fine-tuning phases."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorflow as tf

from models.callbacks import make_callbacks
from utils.visualization import plot_training_history


class Trainer:
    """Own model compilation, callbacks, and staged training."""

    def __init__(self, model: tf.keras.Model, config: dict[str, Any]) -> None:
        self.model = model
        self.config = config
        self.training = config["training"]

    def compile(self, learning_rate: float) -> None:
        """Compile for independent multi-label binary classification."""
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(optimizer=optimizer,
                           loss=tf.keras.losses.BinaryCrossentropy(),
                           metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                                    tf.keras.metrics.AUC(name="roc_auc", multi_label=True,
                                                        num_labels=self.model.output_shape[-1])])

    def fit(self, train_data: tf.data.Dataset, validation_data: tf.data.Dataset,
            initial_epoch: int = 0, epochs: int | None = None) -> tf.keras.callbacks.History:
        """Fit a model and persist the best checkpoint, CSV history, and plots."""
        t = self.training
        output = Path(t["output_dir"])
        callback_list = make_callbacks(t["checkpoint_dir"], t["log_dir"],
                                       output / "training_history.csv",
                                       t["early_stopping_patience"], t["reduce_lr_patience"])
        history = self.model.fit(train_data, validation_data=validation_data,
                                 initial_epoch=initial_epoch,
                                 epochs=epochs or t["epochs"], callbacks=callback_list)
        Path(t["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
        self.model.save(Path(t["checkpoint_dir"]) / "final_model.keras")
        output.mkdir(parents=True, exist_ok=True)
        plot_training_history(history.history, output / "training_curves.png")
        return history

    def fit_staged(self, train_data: tf.data.Dataset, validation_data: tf.data.Dataset) -> None:
        """Train the frozen feature extractor, then optionally fine-tune it."""
        base = self.model.get_layer("densenet121")
        t = self.training
        self.model.trainable = True
        base.trainable = False
        self.compile(t["learning_rate"])
        first_epochs = max(1, t["epochs"] // 2) if self.config["model"]["fine_tune"] else t["epochs"]
        first = self.fit(train_data, validation_data, epochs=first_epochs)
        if not self.config["model"]["fine_tune"]:
            return
        base.trainable = True
        cutoff = self.config["model"]["fine_tune_at"]
        for layer in base.layers[:cutoff]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        self.compile(t["fine_tune_learning_rate"])
        self.fit(train_data, validation_data, initial_epoch=len(first.epoch), epochs=t["epochs"])
