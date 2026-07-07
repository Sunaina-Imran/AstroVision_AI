"""
AstroVision AI — Training Callbacks
====================================
Factory for the standard set of Keras callbacks used during both training
stages: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger, and
TensorBoard.
"""

from __future__ import annotations

import os
from typing import List

import tensorflow as tf

from configs.config import Config


def build_callbacks(
    cfg: Config, stage_name: str, monitor: str = "val_accuracy"
) -> List[tf.keras.callbacks.Callback]:
    """
    Build the full callback list for a training stage.

    Args:
        cfg: Global pipeline configuration.
        stage_name: Human-readable stage identifier (e.g. "stage1_head",
            "stage2_finetune"), used to namespace log files so Stage 1 and
            Stage 2 logs never overwrite each other.
        monitor: Metric to monitor for early stopping / checkpointing /
            LR reduction.

    Returns:
        A list of configured Keras callbacks.
    """
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=cfg.best_model_path,
        monitor=monitor,
        mode="max",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        mode="max",
        patience=cfg.early_stopping_patience,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=cfg.reduce_lr_factor,
        patience=cfg.reduce_lr_patience,
        min_lr=cfg.min_learning_rate,
        verbose=1,
    )

    csv_log_path = os.path.join(cfg.logs_dir, f"{stage_name}_history.csv")
    csv_logger_cb = tf.keras.callbacks.CSVLogger(csv_log_path, append=False)

    tensorboard_dir = os.path.join(cfg.tensorboard_log_dir, stage_name)
    os.makedirs(tensorboard_dir, exist_ok=True)
    tensorboard_cb = tf.keras.callbacks.TensorBoard(
        log_dir=tensorboard_dir, histogram_freq=1, write_graph=True
    )

    return [
        checkpoint_cb,
        early_stopping_cb,
        reduce_lr_cb,
        csv_logger_cb,
        tensorboard_cb,
    ]
