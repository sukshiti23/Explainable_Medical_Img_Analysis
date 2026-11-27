"""Plots for training history and image explanations."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_history(history: dict[str, list[float]], output_path: str | Path) -> None:
    """Save loss and metric curves from Keras History data."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key, values in history.items():
        axis = axes[0] if "loss" in key else axes[1]
        axis.plot(range(1, len(values) + 1), values, label=key)
    axes[0].set_title("Loss"); axes[1].set_title("Training metrics")
    for axis in axes:
        axis.set_xlabel("Epoch"); axis.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def save_gradcam_figure(original, heatmap, overlay, output_path: str | Path) -> None:
    """Save original image, Grad-CAM heatmap, and blended overlay side by side."""
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original, cmap="gray"); axes[0].set_title("Original X-ray")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay); axes[2].set_title("Overlay")
    for axis in axes: axis.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
