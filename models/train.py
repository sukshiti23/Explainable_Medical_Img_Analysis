"""Reusable Keras trainer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorflow as tf

from models.callbacks import make_callbacks
from utils.visualization import plot_training_history


class Trainer:
    """Compile and train the model."""

    def __init__(self, model: tf.keras.Model, config: dict[str, Any]) -> None:
        self.model = model
        self.config = config
        self.training = config["training"]

    def compile(self, learning_rate: float) -> None:
        """Compile the model."""
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                tf.keras.metrics.AUC(
                    name="roc_auc",
                    multi_label=True,
                    num_labels=self.model.output_shape[-1]
                )
            ]
        )

    def fit(
        self,
        train_data: tf.data.Dataset,
        validation_data: tf.data.Dataset,
        initial_epoch: int = 0,
        epochs: int | None = None,
    ) -> tf.keras.callbacks.History:
        """Train the model once."""

        t = self.training

        output = Path(t["output_dir"])
        output.mkdir(parents=True, exist_ok=True)

        callback_list = make_callbacks(
            t["checkpoint_dir"],
            t["log_dir"],
            output / "training_history.csv",
            t["early_stopping_patience"],
            t["reduce_lr_patience"],
        )

        # Compile model
        self.compile(t["learning_rate"])

        history = self.model.fit(
            train_data,
            validation_data=validation_data,
            initial_epoch=initial_epoch,
            epochs=epochs or t["epochs"],
            callbacks=callback_list,
        )

        Path(t["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

        self.model.save(
            Path(t["checkpoint_dir"]) / "final_model.keras"
        )

        plot_training_history(
            history.history,
            output / "training_curves.png",
        )

        return history

    def fit_staged(
        self,
        train_data: tf.data.Dataset,
        validation_data: tf.data.Dataset,
    ) -> None:
        """
        Single-stage training.
        """

        self.fit(train_data, validation_data)