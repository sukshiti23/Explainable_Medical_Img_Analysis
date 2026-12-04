"""Train the NIH ChestX-ray14 DenseNet121 model."""
from __future__ import annotations

import argparse
from asyncio.log import logger
import csv
from pathlib import Path
import tensorflow as tf

from datasets.dataset import load_metadata, split_metadata
from datasets.dataloader import make_dataset
from datasets.preprocessing import validate_config
from models.densenet121 import build_model
from models.train_draft import Trainer
from models.predict import load_predictor
from utils.helpers import load_config
from utils.logger import get_logger
from utils.seed import configure_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from final_model.keras if present")
    args = parser.parse_args()
    config = load_config(args.config); validate_config(config)
    logger = get_logger("train", Path(config["training"]["output_dir"]) / "training.log")
    set_seed(config["project"]["seed"])
    device = configure_device(config["training"]["mixed_precision"])
    logger.info("Using %s", device)
    data = config["data"]
    frame = load_metadata(data["metadata_csv"], data["image_dir"], data["labels"])

# Use only the first 5000 available images
    frame = frame.head(5000)

    logger.info(f"Training using {len(frame)} images")
    train_frame, val_frame, _ = split_metadata(
        frame, data["train_fraction"], data["validation_fraction"], config["project"]["seed"])
    train_data = make_dataset(train_frame, data["labels"], data["image_size"], data["batch_size"],
                              training=True, cache=data["cache"], seed=config["project"]["seed"])
    val_data = make_dataset(val_frame, data["labels"], data["image_size"], data["batch_size"],
                            cache=data["cache"])
    checkpoint = Path(config["training"]["checkpoint_dir"])
    resume_path = checkpoint / "final_model.keras"
    resume = bool(args.resume or config["training"]["resume"]) and resume_path.is_file()
    if resume:
        model = load_predictor(resume_path)
        logger.info("Resuming weights from %s", resume_path)
    else:
        model = build_model(len(data["labels"]), data["image_size"], config["model"]["dropout"],
                            config["model"]["weights"], config["model"]["fine_tune"],
                            config["model"]["fine_tune_at"])
    trainer = Trainer(model, config)
    if resume:
        history_file = Path(config["training"]["output_dir"]) / "training_history.csv"
        completed_epochs = 0
        if history_file.is_file():
            with history_file.open("r", encoding="utf-8", newline="") as stream:
                completed_epochs = max(0, sum(1 for _ in csv.DictReader(stream)))
        trainer.fit(train_data, val_data, initial_epoch=completed_epochs,
                    epochs=completed_epochs + config["training"]["epochs"])
    else:
        trainer.fit_staged(train_data, val_data)
    logger.info("Training complete. Checkpoints: %s", checkpoint.resolve())


if __name__ == "__main__":
    main()
