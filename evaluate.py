"""Evaluate a saved model against the patient-level test split."""
import argparse
from pathlib import Path
from datasets.dataset import load_metadata, split_metadata
from datasets.dataloader import make_dataset
from models.predict import load_predictor
from models.evaluate import evaluate_model
from utils.helpers import load_config
from utils.seed import configure_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default="reports/evaluation")
    args = parser.parse_args()
    config = load_config(args.config); configure_device(False)
    data = config["data"]
    frame = load_metadata(data["metadata_csv"], data["image_dir"], data["labels"])
    _, _, test_frame = split_metadata(frame, data["train_fraction"],
                                      data["validation_fraction"], config["project"]["seed"])
    dataset = make_dataset(test_frame, data["labels"], data["image_size"], data["batch_size"])
    model_path = args.model or str(Path(config["training"]["checkpoint_dir"]) / "best_model.keras")
    model = load_predictor(model_path)
    metrics = evaluate_model(model, dataset, data["labels"], config["training"]["threshold"], args.output)
    print(f"Macro metrics: {metrics['macro']}")


if __name__ == "__main__":
    main()
