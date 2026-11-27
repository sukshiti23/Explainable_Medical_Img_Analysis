"""DenseNet121 transfer-learning classifier for multi-label chest X-rays."""
from __future__ import annotations

import tensorflow as tf


def build_model(num_classes: int = 14, image_size: int = 224,
                dropout: float = 0.30, weights: str | None = "imagenet",
                fine_tune: bool = True, fine_tune_at: int = 300) -> tf.keras.Model:
    """Construct a DenseNet121 model with independent sigmoid label outputs."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    backbone = tf.keras.applications.DenseNet121(
    include_top=False,
    weights=weights,
    input_shape=(image_size, image_size, 3)
)
    backbone.trainable = bool(fine_tune)
    if fine_tune:
        for layer in backbone.layers[:fine_tune_at]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
    inputs = tf.keras.Input((image_size, image_size, 3), name="xray")
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.Dropout(dropout, name="classifier_dropout")(features)
    outputs = tf.keras.layers.Dense(num_classes, activation="sigmoid", dtype="float32",
                                   name="disease_probabilities")(features)
    return tf.keras.Model(inputs, outputs, name="densenet121_chestxray14")
