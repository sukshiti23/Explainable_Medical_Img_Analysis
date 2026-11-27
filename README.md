# Explainable Deep Learning for Automated Medical Image Abnormality Detection and Classification

A TensorFlow/Keras research prototype for multi-label thoracic abnormality classification from NIH ChestX-ray14. It combines ImageNet-initialized DenseNet121, patient-level data splits, sigmoid probability outputs, Grad-CAM heatmaps, quantitative evaluation, and a Streamlit demonstration.

> **Research prototype only.** This software is not a medical device and is not validated for clinical use. Predictions and Grad-CAM maps must not be used to make diagnosis or treatment decisions. Grad-CAM is an attribution visualization, not lesion segmentation or evidence of clinical reasoning.

## Project layout

```text
app/                 Streamlit interface, inference, Grad-CAM
configs/config.yaml  Dataset, model, training, and app settings
datasets/            NIH metadata parsing, splitting, tf.data, preprocessing
models/              DenseNet121, training, prediction, evaluation, callbacks
utils/               Metrics, plots, logging, seeding, configuration
train.py             Training entry point
evaluate.py          Held-out test evaluation entry point
predict.py            Single-image JSON prediction entry point
reports/              Generated metrics, figures, and TensorBoard event files
checkpoints/          Saved Keras models (created by training)
```

## Requirements and installation

- Python 3.11 (TensorFlow 2.15–2.18 supported by the pinned dependency range)
- A CUDA-compatible TensorFlow GPU setup is optional; CPU execution works but training the complete dataset can take a long time.
- Approximately 45 GB free space for the full NIH image archive, plus space for temporary extraction and checkpoints.

Create an environment and install the package:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

TensorFlow GPU support depends on the host operating system, CUDA/cuDNN, and the TensorFlow build. Follow the official TensorFlow installation instructions for the target machine; the project detects available GPUs and enables memory growth and mixed precision when a GPU is visible.

## NIH ChestX-ray14 dataset setup

The dataset is distributed by the U.S. National Institutes of Health. Obtain it from the [NIH ChestX-ray14 project page](https://nihcc.app.box.com/v/ChestXray-Nihcc) and follow the current access and citation terms. This repository does not redistribute the images.

Download the metadata CSV `Data_Entry_2017.csv` and the image archive(s), extract all image files, and arrange them as follows (a flat image folder or nested extracted folders are both supported):

```text
data/raw/
├── Data_Entry_2017.csv
└── images/
    ├── 00000001_000.png
    └── ...
```

The CSV's `Image Index`, `Finding Labels`, and `Patient ID` columns are required. Labels are parsed from the official pipe-delimited `Finding Labels` values. `No Finding` is represented by all 14 disease targets being zero; it is not an additional output class. All 14 disease labels are modeled as independent binary targets.

Set `data.metadata_csv` and `data.image_dir` in `configs/config.yaml` if your paths differ. The default split is 70% train, 15% validation, and 15% test by patient ID. This prevents images from the same patient crossing partitions. The same deterministic split settings must be used for training and evaluation. Rare labels may be absent from a particular split; the metric writer handles undefined per-label ROC-AUC values.

## Preprocessing and model

Images are decoded as RGB, resized to 224 × 224, and processed with TensorFlow DenseNet's ImageNet preprocessing. Training uses seeded shuffling, horizontal flips, small brightness changes, batches, and prefetching. Caching is off by default to avoid exhausting memory; turn on `data.cache` only if the dataset fits the available memory or local cache capacity.

The model is `tf.keras.applications.DenseNet121(include_top=False, weights="imagenet")` followed by GlobalAveragePooling2D, dropout, and a 14-unit sigmoid layer. It is trained with binary cross-entropy and Adam. Batch normalization remains in inference mode during fine-tuning for more stable small-batch updates. The default training schedule freezes the backbone for the first half of epochs and unfreezes the configured upper layers for the remaining epochs.

## Training

From the repository root:

```bash
python train.py --config configs/config.yaml
```

Outputs include:

- `checkpoints/best_model.keras` — best validation-loss checkpoint for the fine-tuning phase
- `checkpoints/final_model.keras` — final model
- `outputs/training_history.csv` and `outputs/training_curves.png`
- TensorBoard event files under `reports/tensorboard`
- `outputs/training.log`

Training can be expensive. Adjust `training.epochs`, `data.batch_size`, or the image size in YAML for the available hardware. To initialize a run from the saved final model, use `python train.py --resume`; resume starts a new fit schedule from those weights (the optimizer/epoch state is not restored). ImageNet weights are downloaded by Keras on first model construction if not already cached.

View TensorBoard logs with:

```bash
tensorboard --logdir reports/tensorboard
```

## Evaluation

Evaluate the held-out patient-level test partition using the same split configuration:

```bash
python evaluate.py --config configs/config.yaml
```

You can specify a checkpoint and output directory with `--model PATH --output reports/my-evaluation`. Evaluation saves macro and per-label precision, recall, F1, ROC-AUC, and average precision to `metrics.json`, a per-label classification report, ROC curves, precision-recall curves, and an aggregate confusion matrix figure. Labels with no positive examples have undefined average precision; labels with only one target class have undefined ROC-AUC. Threshold is configurable in YAML and defaults to 0.50.

## Command-line inference

```bash
python predict.py path/to/chest_xray.png
python predict.py path/to/chest_xray.png --output reports/prediction.json
```

The output is a probability per disease, sorted from highest to lowest. Probabilities are not calibrated clinical risk estimates.

## Streamlit application

After training has produced `checkpoints/best_model.keras`:

```bash
streamlit run app/streamlit_app.py
```

Upload a PNG or JPEG to inspect all 14 scores, labels above the selected threshold, and a Grad-CAM heatmap/overlay for a chosen disease. Download the JSON prediction report from the page. The app reports a helpful message when the checkpoint has not yet been trained.

## Docker

The Docker image installs this project. Mount the dataset and model directories at runtime; the large dataset and trained weights are intentionally excluded from the image.

```bash
docker compose run --rm train
docker compose up app
```

For GPU training, configure the NVIDIA Container Toolkit and the appropriate Compose GPU reservation for your host before running the training service.

## Configuration reference

Edit `configs/config.yaml` for dataset paths, label names, input size, batch size, split fractions, ImageNet initialization, fine-tuning cutoff, epochs, learning rates, mixed precision, decision threshold, and artifact directories. The canonical 14 labels are fixed in the config, in the NIH label vocabulary.

## Reproducibility and limitations

Seeds are applied to Python, NumPy, and TensorFlow. Patient-level splitting does not guarantee label-stratified partitions. The dataset labels were derived from reports and are weak labels; image-level performance can therefore reflect label noise and dataset-specific artifacts. The project does not claim the example metric figures shown on the supplied poster as achieved results: those values are illustrative until produced by a completed run on the declared split. External validation on another institution or dataset is not implemented.

## License and dataset citation

Project source is provided under the MIT License. NIH ChestX-ray14 images and annotations remain subject to their upstream terms. Cite the dataset and foundational paper when using it: Wang et al., “ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases,” CVPR 2017, [arXiv:1705.02315](https://arxiv.org/abs/1705.02315).
