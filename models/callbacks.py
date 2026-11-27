"""Training callbacks and reproducible checkpoint management."""
from pathlib import Path

import tensorflow as tf


def make_callbacks(checkpoint_dir: str | Path, log_dir: str | Path,
                   csv_path: str | Path, early_stopping_patience: int = 5,
                   reduce_lr_patience: int = 2) -> list[tf.keras.callbacks.Callback]:
    """Return callbacks that save the best model and useful training artifacts."""
    checkpoint_dir, log_dir = Path(checkpoint_dir), Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_dir / "best_model.keras"),
                                           monitor="val_loss", save_best_only=True,
                                           mode="min", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=early_stopping_patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=reduce_lr_patience, min_lr=1e-7,
                                             verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=0),
        tf.keras.callbacks.CSVLogger(str(csv_path), append=Path(csv_path).exists()),
    ]
