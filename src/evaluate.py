"""
AstroVision AI — Model Evaluation
==================================
Loads the best trained model, evaluates it on the held-out test set, and
generates the complete evaluation artifact suite:

    - outputs/metrics/model_metrics.json
    - outputs/metrics/evaluation_report.md
    - outputs/metrics/classification_report.csv
    - outputs/plots/*.png  (via src.visualization)

Run with:
    python -m src.evaluate
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.preprocessing import preprocess_dataset
from src.utils import get_logger, get_model_size_mb, save_json, timer
from src.visualization import (
    plot_confidence_distribution,
    plot_confusion_matrices,
    plot_misclassified_gallery,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_training_curves,
)


def load_test_data_raw_and_preprocessed(
    cfg: Config,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Load the test set twice: once with raw pixel values (0-255, for
    visualization/gallery purposes) and once fully preprocessed for
    EfficientNet (for model inference).
    """
    raw_ds = tf.keras.utils.image_dataset_from_directory(
        cfg.test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=cfg.class_names,
        color_mode="rgb",
        batch_size=cfg.batch_size,
        image_size=cfg.image_size,
        shuffle=False,
    )
    preprocessed_ds = preprocess_dataset(raw_ds, cfg)
    return raw_ds, preprocessed_ds


def collect_predictions(
    model: tf.keras.Model, raw_ds: tf.data.Dataset, preprocessed_ds: tf.data.Dataset
) -> Dict[str, np.ndarray]:
    """
    Run inference over the full test set and collect raw images, true
    labels, predicted labels, and predicted probabilities into arrays.
    """
    all_raw_images: List[np.ndarray] = []
    all_true: List[np.ndarray] = []
    all_pred_proba: List[np.ndarray] = []

    for (raw_batch, raw_labels), (proc_batch, _) in zip(raw_ds, preprocessed_ds):
        preds = model.predict(proc_batch, verbose=0)
        all_raw_images.append(raw_batch.numpy())
        all_true.append(raw_labels.numpy())
        all_pred_proba.append(preds)

    images = np.concatenate(all_raw_images, axis=0)
    y_true_onehot = np.concatenate(all_true, axis=0)
    y_pred_proba = np.concatenate(all_pred_proba, axis=0)

    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_pred_proba, axis=1)

    return {
        "images": images,
        "y_true_onehot": y_true_onehot,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
    }


def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict:
    """Compute the complete set of overall and per-class metrics."""
    overall_accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    per_class_precision = precision_score(
        y_true, y_pred, average=None, zero_division=0, labels=range(len(class_names))
    )
    per_class_recall = recall_score(
        y_true, y_pred, average=None, zero_division=0, labels=range(len(class_names))
    )
    per_class_f1 = f1_score(
        y_true, y_pred, average=None, zero_division=0, labels=range(len(class_names))
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)

    return {
        "overall_accuracy": float(overall_accuracy),
        "macro_avg": {
            "precision": float(macro_precision),
            "recall": float(macro_recall),
            "f1_score": float(macro_f1),
        },
        "weighted_avg": {
            "precision": float(weighted_precision),
            "recall": float(weighted_recall),
            "f1_score": float(weighted_f1),
        },
        "per_class": {
            class_name: {
                "accuracy": float(per_class_accuracy[i]),
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1_score": float(per_class_f1[i]),
            }
            for i, class_name in enumerate(class_names)
        },
    }


def write_evaluation_report_md(
    metrics: Dict, training_config: Dict, model_size_mb: float, inference_time_s: float, path: str
) -> None:
    """Write a human-readable Markdown evaluation report."""
    lines = [
        "# AstroVision AI — Evaluation Report",
        "",
        "## Overall Performance",
        f"- **Overall Accuracy:** {metrics['overall_accuracy']:.4f}",
        f"- **Macro Precision:** {metrics['macro_avg']['precision']:.4f}",
        f"- **Macro Recall:** {metrics['macro_avg']['recall']:.4f}",
        f"- **Macro F1 Score:** {metrics['macro_avg']['f1_score']:.4f}",
        f"- **Weighted Precision:** {metrics['weighted_avg']['precision']:.4f}",
        f"- **Weighted Recall:** {metrics['weighted_avg']['recall']:.4f}",
        f"- **Weighted F1 Score:** {metrics['weighted_avg']['f1_score']:.4f}",
        "",
        "## Per-Class Performance",
        "",
        "| Class | Accuracy | Precision | Recall | F1 Score |",
        "|-------|----------|-----------|--------|----------|",
    ]
    for class_name, vals in metrics["per_class"].items():
        lines.append(
            f"| {class_name} | {vals['accuracy']:.4f} | {vals['precision']:.4f} "
            f"| {vals['recall']:.4f} | {vals['f1_score']:.4f} |"
        )

    lines += [
        "",
        "## Model & Runtime Statistics",
        f"- **Trainable Parameters:** {training_config.get('trainable_params', 'N/A'):,}",
        f"- **Non-Trainable Parameters:** {training_config.get('non_trainable_params', 'N/A'):,}",
        f"- **Total Parameters:** {training_config.get('total_params', 'N/A'):,}",
        f"- **Model Size (MB):** {model_size_mb}",
        f"- **Total Training Time (s):** {training_config.get('total_training_time_seconds', 'N/A')}",
        f"- **Inference Time (s per batch, avg):** {inference_time_s:.4f}",
        f"- **Device Used:** {training_config.get('device_used', 'N/A')}",
        "",
        "## Generated Plots",
        "- accuracy_curve.png",
        "- loss_curve.png",
        "- confusion_matrix.png",
        "- confusion_matrix_normalized.png",
        "- roc_curve.png",
        "- precision_recall_curve.png",
        "- confidence_distribution.png",
        "- misclassified_gallery.png",
        "",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    cfg = Config()
    logger = get_logger(__name__, cfg.app_log_path)

    logger.info("=" * 70)
    logger.info("AstroVision AI — Evaluation Pipeline Started")
    logger.info("=" * 70)

    if not os.path.exists(cfg.best_model_path):
        raise FileNotFoundError(
            f"No trained model found at {cfg.best_model_path}. "
            "Run `python -m src.train` first."
        )

    logger.info("Loading best model from %s", cfg.best_model_path)
    model = tf.keras.models.load_model(cfg.best_model_path)

    logger.info("Loading test dataset (raw + preprocessed)...")
    raw_ds, preprocessed_ds = load_test_data_raw_and_preprocessed(cfg)

    logger.info("Running inference on test set...")
    with timer("Test set inference", logger):
        start = time.time()
        predictions = collect_predictions(model, raw_ds, preprocessed_ds)
        n_batches = max(1, len(list(raw_ds)))
        inference_time_s = (time.time() - start) / n_batches

    logger.info("Computing full evaluation metrics...")
    metrics = compute_full_metrics(
        predictions["y_true"], predictions["y_pred"], cfg.class_names
    )

    # classification_report.csv
    report_dict = classification_report(
        predictions["y_true"],
        predictions["y_pred"],
        target_names=cfg.class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = os.path.join(cfg.metrics_dir, "classification_report.csv")
    report_df.to_csv(report_csv_path)
    logger.info("Saved classification_report.csv to %s", report_csv_path)

    # model_metrics.json
    training_config = {}
    if os.path.exists(cfg.training_config_path):
        with open(cfg.training_config_path, "r", encoding="utf-8") as f:
            import json

            training_config = json.load(f)

    model_size_mb = get_model_size_mb(cfg.best_model_path)
    metrics_payload = {
        **metrics,
        "model_size_mb": model_size_mb,
        "inference_time_seconds_per_batch": inference_time_s,
        "trainable_params": training_config.get("trainable_params"),
        "non_trainable_params": training_config.get("non_trainable_params"),
        "total_params": training_config.get("total_params"),
        "total_training_time_seconds": training_config.get(
            "total_training_time_seconds"
        ),
        "device_used": training_config.get("device_used"),
    }
    model_metrics_path = os.path.join(cfg.metrics_dir, "model_metrics.json")
    save_json(metrics_payload, model_metrics_path)
    logger.info("Saved model_metrics.json to %s", model_metrics_path)

    # evaluation_report.md
    evaluation_report_path = os.path.join(cfg.metrics_dir, "evaluation_report.md")
    write_evaluation_report_md(
        metrics, training_config, model_size_mb, inference_time_s, evaluation_report_path
    )
    logger.info("Saved evaluation_report.md to %s", evaluation_report_path)

    # ------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------
    logger.info("Generating visualizations...")

    if os.path.exists(cfg.training_history_path):
        history_df = pd.read_csv(cfg.training_history_path)
        plot_training_curves(history_df, cfg.plots_dir)
    else:
        logger.warning(
            "training_history.csv not found — skipping accuracy/loss curve plots."
        )

    plot_confusion_matrices(
        predictions["y_true"], predictions["y_pred"], cfg.class_names, cfg.plots_dir
    )
    plot_roc_curves(
        predictions["y_true_onehot"],
        predictions["y_pred_proba"],
        cfg.class_names,
        cfg.plots_dir,
    )
    plot_precision_recall_curves(
        predictions["y_true_onehot"],
        predictions["y_pred_proba"],
        cfg.class_names,
        cfg.plots_dir,
    )
    plot_confidence_distribution(predictions["y_pred_proba"], cfg.plots_dir)
    plot_misclassified_gallery(
        predictions["images"],
        predictions["y_true"],
        predictions["y_pred"],
        predictions["y_pred_proba"],
        cfg.class_names,
        cfg.plots_dir,
    )

    logger.info("All plots saved to %s", cfg.plots_dir)
    logger.info("=" * 70)
    logger.info("Evaluation complete. Overall accuracy: %.4f", metrics["overall_accuracy"])
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
