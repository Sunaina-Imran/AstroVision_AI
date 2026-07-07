"""
AstroVision AI — Visualization
===============================
Generates all professional plots produced during evaluation:

    - Training / validation accuracy curves
    - Training / validation loss curves
    - Confusion matrix (raw + normalized)
    - ROC curves (one-vs-rest, per class)
    - Precision-Recall curves (one-vs-rest, per class)
    - Confidence distribution histogram
    - Misclassified image gallery
"""

from __future__ import annotations

import os
from typing import List

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for Colab / servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

plt.style.use("seaborn-v0_8-darkgrid")


def plot_training_curves(history_df: pd.DataFrame, plots_dir: str) -> None:
    """Plot and save training/validation accuracy and loss curves."""
    epochs = range(1, len(history_df) + 1)

    # Accuracy
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(epochs, history_df["accuracy"], label="Training Accuracy", linewidth=2)
    ax.plot(
        epochs, history_df["val_accuracy"], label="Validation Accuracy", linewidth=2
    )
    ax.set_title("AstroVision AI — Training vs Validation Accuracy", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "accuracy_curve.png"), dpi=150)
    plt.close(fig)

    # Loss
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(epochs, history_df["loss"], label="Training Loss", linewidth=2)
    ax.plot(epochs, history_df["val_loss"], label="Validation Loss", linewidth=2)
    ax.set_title("AstroVision AI — Training vs Validation Loss", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "loss_curve.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], plots_dir: str
) -> None:
    """Plot and save both raw-count and row-normalized confusion matrices."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Confusion Matrix (Counts)")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp_norm = ConfusionMatrixDisplay(
        confusion_matrix=cm_norm, display_labels=class_names
    )
    disp_norm.plot(ax=ax, cmap="Purples", colorbar=True, values_format=".2f")
    ax.set_title("Normalized Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confusion_matrix_normalized.png"), dpi=150)
    plt.close(fig)


def plot_roc_curves(
    y_true_onehot: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: List[str],
    plots_dir: str,
) -> None:
    """Plot one-vs-rest ROC curves for every class on a single figure."""
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{class_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)


def plot_precision_recall_curves(
    y_true_onehot: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: List[str],
    plots_dir: str,
) -> None:
    """Plot one-vs-rest Precision-Recall curves for every class."""
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, class_name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(
            y_true_onehot[:, i], y_pred_proba[:, i]
        )
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, linewidth=2, label=f"{class_name} (AUC = {pr_auc:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (One-vs-Rest)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "precision_recall_curve.png"), dpi=150)
    plt.close(fig)


def plot_confidence_distribution(y_pred_proba: np.ndarray, plots_dir: str) -> None:
    """Plot a histogram of the model's max-softmax confidence per prediction."""
    confidences = np.max(y_pred_proba, axis=1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(confidences, bins=30, color="#3b6ea5", edgecolor="black", alpha=0.85)
    ax.set_title("Prediction Confidence Distribution")
    ax.set_xlabel("Max Softmax Confidence")
    ax.set_ylabel("Number of Predictions")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confidence_distribution.png"), dpi=150)
    plt.close(fig)


def plot_misclassified_gallery(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: List[str],
    plots_dir: str,
    max_images: int = 16,
) -> None:
    """
    Plot a gallery of misclassified test images with true/predicted labels
    and confidence, for qualitative error analysis.

    Args:
        images: Denormalized (0-255 uint8-castable) image array aligned
            with y_true/y_pred, shape (N, H, W, 3).
    """
    mis_idx = np.where(y_true != y_pred)[0]
    if len(mis_idx) == 0:
        return

    n_show = min(max_images, len(mis_idx))
    selected = np.random.choice(mis_idx, size=n_show, replace=False)

    n_cols = 4
    n_rows = int(np.ceil(n_show / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for ax_idx, sample_idx in enumerate(selected):
        ax = axes[ax_idx]
        img = images[sample_idx].astype("uint8")
        ax.imshow(img)
        true_label = class_names[y_true[sample_idx]]
        pred_label = class_names[y_pred[sample_idx]]
        confidence = y_pred_proba[sample_idx][y_pred[sample_idx]]
        ax.set_title(
            f"True: {true_label} | Pred: {pred_label}\nConf: {confidence:.2f}",
            fontsize=10,
            color="red",
        )
        ax.axis("off")

    for ax_idx in range(n_show, len(axes)):
        axes[ax_idx].axis("off")

    fig.suptitle("Misclassified Image Gallery", fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "misclassified_gallery.png"), dpi=150)
    plt.close(fig)
