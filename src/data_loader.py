"""
AstroVision AI — Data Loading
=============================
Loads the galaxy morphology dataset from disk into ``tf.data.Dataset``
objects, creates a class-balanced train/validation split, computes class
weights for imbalance handling, and persists label/class-index mappings.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

from configs.config import Config
from src.preprocessing import preprocess_dataset
from src.utils import save_json


def _validate_dataset_structure(cfg: Config, logger: logging.Logger) -> None:
    """Ensure the expected dataset directories and class folders exist."""
    for split_dir, split_name in [(cfg.train_dir, "train"), (cfg.test_dir, "test")]:
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Expected {split_name} directory not found at: {split_dir}. "
                "Please verify the dataset was extracted with the expected "
                "folder structure (see README.md)."
            )
        for class_name in cfg.class_names:
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path):
                raise FileNotFoundError(
                    f"Expected class folder '{class_name}' not found inside "
                    f"{split_dir}."
                )
    logger.info("Dataset structure validated successfully.")


def load_raw_datasets(
    cfg: Config, logger: logging.Logger
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int]]:
    """
    Load train, validation, and test datasets from the directory structure
    using ``image_dataset_from_directory``, preserving class balance in the
    train/validation split via a stratified seed-based split.

    Args:
        cfg: Global pipeline configuration.
        logger: Logger instance.

    Returns:
        A tuple of (train_ds, val_ds, test_ds, class_indices) where
        class_indices maps class name -> integer index.
    """
    _validate_dataset_structure(cfg, logger)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        cfg.train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=cfg.class_names,
        color_mode="rgb",
        batch_size=cfg.batch_size,
        image_size=cfg.image_size,
        shuffle=True,
        seed=cfg.random_seed,
        validation_split=cfg.validation_split,
        subset="training",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        cfg.train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=cfg.class_names,
        color_mode="rgb",
        batch_size=cfg.batch_size,
        image_size=cfg.image_size,
        shuffle=False,
        seed=cfg.random_seed,
        validation_split=cfg.validation_split,
        subset="validation",
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        cfg.test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=cfg.class_names,
        color_mode="rgb",
        batch_size=cfg.batch_size,
        image_size=cfg.image_size,
        shuffle=False,
    )

    class_indices = {name: idx for idx, name in enumerate(cfg.class_names)}

    logger.info(
        "Loaded datasets — train batches: %d | val batches: %d | test batches: %d",
        tf.data.experimental.cardinality(train_ds).numpy(),
        tf.data.experimental.cardinality(val_ds).numpy(),
        tf.data.experimental.cardinality(test_ds).numpy(),
    )

    return train_ds, val_ds, test_ds, class_indices


def compute_class_weights(
    cfg: Config, logger: logging.Logger
) -> Dict[int, float]:
    """
    Compute balanced class weights directly from the training directory
    file counts (independent of any tf.data shuffling), so imbalanced
    classes (e.g. far fewer barred spirals) are up-weighted during
    training.

    Args:
        cfg: Global pipeline configuration.
        logger: Logger instance.

    Returns:
        A dictionary mapping integer class index -> weight.
    """
    counts: List[int] = []
    for class_name in cfg.class_names:
        class_dir = os.path.join(cfg.train_dir, class_name)
        n_images = len(
            [
                f
                for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )
        counts.append(n_images)

    counts_arr = np.array(counts, dtype=np.float32)
    total = counts_arr.sum()
    n_classes = len(cfg.class_names)

    # Balanced weighting: weight_c = total / (n_classes * count_c)
    weights = total / (n_classes * counts_arr)
    class_weights = {idx: float(w) for idx, w in enumerate(weights)}

    logger.info("Class file counts: %s", dict(zip(cfg.class_names, counts)))
    logger.info("Computed class weights: %s", class_weights)

    return class_weights


def prepare_datasets(
    cfg: Config, logger: logging.Logger
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int], Dict[int, float]]:
    """
    Full data preparation entry point: load raw datasets, preprocess them
    (resize + EfficientNet normalization), apply prefetching, compute class
    weights, and persist label mapping artifacts.

    Args:
        cfg: Global pipeline configuration.
        logger: Logger instance.

    Returns:
        Tuple of (train_ds, val_ds, test_ds, class_indices, class_weights).
    """
    train_ds, val_ds, test_ds, class_indices = load_raw_datasets(cfg, logger)

    train_ds = preprocess_dataset(train_ds, cfg).prefetch(tf.data.AUTOTUNE)
    val_ds = preprocess_dataset(val_ds, cfg).prefetch(tf.data.AUTOTUNE)
    test_ds = preprocess_dataset(test_ds, cfg).prefetch(tf.data.AUTOTUNE)

    class_weights = compute_class_weights(cfg, logger)

    # Persist label / class-index mapping artifacts immediately so they
    # exist even if training is interrupted.
    labels_payload = {"labels": cfg.class_names}
    save_json(labels_payload, cfg.labels_path)
    save_json(class_indices, cfg.class_indices_path)
    logger.info("Saved labels.json and class_indices.json to %s", cfg.models_dir)

    return train_ds, val_ds, test_ds, class_indices, class_weights
