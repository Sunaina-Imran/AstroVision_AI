"""
AstroVision AI — Training Entry Point
======================================
Orchestrates the full two-stage training strategy:

    Stage 1: Freeze EfficientNet-B0 backbone, train classification head.
    Stage 2: Unfreeze upper backbone layers, fine-tune at a low LR.

Produces:
    models/best_model.keras
    models/final_model.keras
    models/labels.json
    models/class_indices.json
    models/training_config.json
    models/training_history.csv

Run with:
    python -m src.train
"""

from __future__ import annotations

import os
import sys
import time

import pandas as pd
import tensorflow as tf

# Allow running as a script from the project root.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.augmentations import augment_dataset
from src.callbacks import build_callbacks
from src.data_loader import prepare_datasets
from src.model import build_model, compile_model, unfreeze_top_layers
from src.utils import (
    configure_device,
    count_trainable_params,
    get_logger,
    get_model_size_mb,
    save_json,
    set_global_seed,
    timer,
)


def merge_histories(cfg: Config) -> pd.DataFrame:
    """Merge Stage 1 and Stage 2 per-epoch CSV logs into one history file."""
    stage1_path = os.path.join(cfg.logs_dir, "stage1_head_history.csv")
    stage2_path = os.path.join(cfg.logs_dir, "stage2_finetune_history.csv")

    frames = []
    if os.path.exists(stage1_path):
        df1 = pd.read_csv(stage1_path)
        df1["stage"] = "stage1_head"
        frames.append(df1)
    if os.path.exists(stage2_path):
        df2 = pd.read_csv(stage2_path)
        df2["epoch"] = df2["epoch"] + (frames[0]["epoch"].max() + 1 if frames else 0)
        df2["stage"] = "stage2_finetune"
        frames.append(df2)

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    merged.to_csv(cfg.training_history_path, index=False)
    return merged


def main() -> None:
    cfg = Config()
    logger = get_logger(__name__, cfg.app_log_path)

    logger.info("=" * 70)
    logger.info("AstroVision AI — Training Pipeline Started")
    logger.info("=" * 70)

    set_global_seed(cfg.random_seed)
    device_str = configure_device(logger)

    logger.info("Loading and preparing datasets...")
    train_ds, val_ds, test_ds, class_indices, class_weights = prepare_datasets(
        cfg, logger
    )

    logger.info("Applying data augmentation to the training split only...")
    train_ds = augment_dataset(train_ds, cfg)

    logger.info("Building EfficientNet-B0 based model...")
    model = build_model(cfg)
    model = compile_model(model, learning_rate=cfg.stage1_learning_rate, cfg=cfg)
    model.summary(print_fn=lambda line: logger.info(line))

    total_start = time.time()

    # ----------------------------------------------------------------
    # Stage 1 — Train classification head, frozen backbone
    # ----------------------------------------------------------------
    logger.info("-" * 70)
    logger.info("STAGE 1: Training classifier head (frozen EfficientNet-B0 backbone)")
    logger.info("-" * 70)

    stage1_callbacks = build_callbacks(cfg, stage_name="stage1_head")

    with timer("Stage 1 training", logger):
        history_stage1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.stage1_epochs,
            class_weight=class_weights,
            callbacks=stage1_callbacks,
            verbose=1,
        )

    # ----------------------------------------------------------------
    # Stage 2 — Fine-tune upper backbone layers
    # ----------------------------------------------------------------
    logger.info("-" * 70)
    logger.info("STAGE 2: Fine-tuning upper EfficientNet-B0 layers")
    logger.info("-" * 70)

    model = unfreeze_top_layers(model, cfg, logger)
    model = compile_model(model, learning_rate=cfg.stage2_learning_rate, cfg=cfg)

    stage2_callbacks = build_callbacks(cfg, stage_name="stage2_finetune")

    with timer("Stage 2 fine-tuning", logger):
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.stage2_epochs,
            class_weight=class_weights,
            callbacks=stage2_callbacks,
            verbose=1,
        )

    total_training_time = time.time() - total_start

    # ----------------------------------------------------------------
    # Persist final artifacts
    # ----------------------------------------------------------------
    logger.info("Saving final model to %s", cfg.final_model_path)
    model.save(cfg.final_model_path)

    if not os.path.exists(cfg.best_model_path):
        logger.warning(
            "best_model.keras was not created by ModelCheckpoint "
            "(no improving epoch found) — saving final model as best_model too."
        )
        model.save(cfg.best_model_path)

    merged_history = merge_histories(cfg)
    logger.info("Merged training history saved to %s", cfg.training_history_path)

    param_counts = count_trainable_params(model)
    training_config_payload = {
        **cfg.to_dict(),
        "device_used": device_str,
        "total_training_time_seconds": round(total_training_time, 2),
        "stage1_epochs_run": len(history_stage1.history.get("loss", [])),
        "stage2_epochs_run": len(history_stage2.history.get("loss", [])),
        "final_model_size_mb": get_model_size_mb(cfg.final_model_path),
        **param_counts,
    }
    save_json(training_config_payload, cfg.training_config_path)
    logger.info("Saved training_config.json to %s", cfg.training_config_path)

    logger.info("=" * 70)
    logger.info(
        "Training complete in %.2f seconds (%.2f minutes).",
        total_training_time,
        total_training_time / 60.0,
    )
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
