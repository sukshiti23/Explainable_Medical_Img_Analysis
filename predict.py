"""Predict disease probabilities for one image from the command line."""
import argparse
import json
from pathlib import Path
from models.predict import load_predictor, predict_image
from utils.helpers import load_config
from utils.seed import configure_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to a PNG or JPEG chest X-ray")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None, help="Optional JSON report destination")
    args = parser.parse_args()
    config = load_config(args.config); configure_device(False)
    path = args.model or config["app"]["model_path"]
    model = load_predictor(path)
    values = predict_image(model, args.image, config["data"]["image_size"])
    result = {name: float(score) for name, score in zip(config["data"]["labels"], values)}
    result = dict(sorted(result.items(), key=lambda item: item[1], reverse=True))
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
