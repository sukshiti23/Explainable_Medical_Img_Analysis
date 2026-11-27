"""Multi-label metrics, reports, and diagnostic plots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def evaluate_multilabel(y_true: np.ndarray, y_score: np.ndarray,
                        labels: list[str], threshold: float = 0.5,
                        output_dir: str | Path = "reports/evaluation") -> dict[str, Any]:
    """Compute per-label and macro metrics and save reports and plots."""
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape or y_true.shape[1] != len(labels):
        raise ValueError("Targets, predictions, and labels must have matching dimensions.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_pred = (y_score >= threshold).astype(np.uint8)
    per_label: dict[str, dict[str, float | None]] = {}
    report: dict[str, Any] = {}
    for index, label in enumerate(labels):
        truth, score, pred = y_true[:, index], y_score[:, index], y_pred[:, index]
        try:
            auc = float(roc_auc_score(truth, score)) if np.unique(truth).size > 1 else None
        except ValueError:
            auc = None
        try:
            ap = float(average_precision_score(truth, score)) if truth.sum() else None
        except ValueError:
            ap = None
        per_label[label] = {
            "precision": float(precision_score(truth, pred, zero_division=0)),
            "recall": float(recall_score(truth, pred, zero_division=0)),
            "f1": float(f1_score(truth, pred, zero_division=0)),
            "roc_auc": auc,
            "average_precision": ap,
        }
        report[label] = classification_report(truth, pred, output_dict=True, zero_division=0)
    macro = {
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": _macro_available(per_label, "roc_auc"),
        "average_precision": _macro_available(per_label, "average_precision"),
    }
    result = {"threshold": float(threshold), "macro": macro, "per_label": per_label}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_figures(y_true, y_score, y_pred, labels, out)
    return result


def _macro_available(values: dict[str, dict[str, float | None]], key: str) -> float | None:
    available = [row[key] for row in values.values() if row[key] is not None]
    return float(np.mean(available)) if available else None


def _save_figures(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray,
                  labels: list[str], out: Path) -> None:
    """Save per-class ROC/PR curves and a per-label confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, label in enumerate(labels):
        if np.unique(y_true[:, i]).size > 1:
            fpr, tpr, _ = roc_curve(y_true[:, i], y_score[:, i])
            auc = roc_auc_score(y_true[:, i], y_score[:, i])
            ax.plot(fpr, tpr, label=f"{label} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(out / "roc_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, label in enumerate(labels):
        if y_true[:, i].sum():
            precision, recall, _ = precision_recall_curve(y_true[:, i], y_score[:, i])
            ax.plot(recall, precision, label=label)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    ax.legend(fontsize=7, loc="best", ncol=2)
    fig.tight_layout(); fig.savefig(out / "precision_recall_curves.png", dpi=160); plt.close(fig)

    matrices = np.stack([confusion_matrix(y_true[:, i], y_pred[:, i], labels=[0, 1])
                         for i in range(len(labels))])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(matrices.sum(axis=0), cmap="Blues")
    for (row, col), value in np.ndenumerate(matrices.sum(axis=0)):
        ax.text(col, row, str(value), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative", "Positive"],
           yticklabels=["Negative", "Positive"], xlabel="Predicted", ylabel="Actual",
           title="Aggregate confusion matrix across labels")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=160); plt.close(fig)
