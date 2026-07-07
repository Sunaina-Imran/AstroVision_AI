"""
AstroVision AI — Shared Utilities
==================================
Common helpers used across the pipeline: structured logging, reproducibility
seeding, GPU detection, timing utilities, and JSON I/O helpers.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator

import numpy as np
import tensorflow as tf


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(name: str, log_file: str) -> logging.Logger:
    """
    Create (or fetch) a logger that writes structured logs to both console
    and a persistent log file.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        log_file: Absolute path to the log file to append to.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.propagate = False

    return logger


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# --------------------------------------------------------------------------
# GPU detection (Colab-friendly)
# --------------------------------------------------------------------------
def configure_device(logger: logging.Logger) -> str:
    """
    Detect available hardware and configure TensorFlow accordingly.

    Enables dynamic GPU memory growth if a GPU is present, otherwise
    falls back to CPU without raising an error. Works transparently on
    Google Colab, local workstations, or servers.

    Returns:
        A human-readable string describing the selected device.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            device_str = f"GPU ({len(gpus)} device(s) detected)"
            logger.info("GPU detected. Memory growth enabled. Using: %s", device_str)
        except RuntimeError as exc:
            logger.warning("Could not set memory growth: %s", exc)
            device_str = f"GPU ({len(gpus)} device(s) detected, default config)"
    else:
        device_str = "CPU (no GPU detected)"
        logger.info("No GPU detected. Falling back to CPU.")

    return device_str


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------
@contextmanager
def timer(name: str, logger: logging.Logger) -> Iterator[None]:
    """Context manager that logs the elapsed wall-clock time of a block."""
    start = time.time()
    yield
    elapsed = time.time() - start
    logger.info("[TIMER] %s completed in %.2f seconds", name, elapsed)


# --------------------------------------------------------------------------
# JSON I/O helpers
# --------------------------------------------------------------------------
def save_json(data: Dict[str, Any], path: str) -> None:
    """Save a dictionary to a JSON file with pretty formatting."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def load_json(path: str) -> Dict[str, Any]:
    """Load a dictionary from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_model_size_mb(model_path: str) -> float:
    """Return the on-disk size of a saved model file, in megabytes."""
    if not os.path.exists(model_path):
        return 0.0
    size_bytes = os.path.getsize(model_path)
    return round(size_bytes / (1024 * 1024), 3)


def count_trainable_params(model: tf.keras.Model) -> Dict[str, int]:
    """Return trainable / non-trainable / total parameter counts for a model."""
    trainable = int(np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]))
    non_trainable = int(
        np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    )
    return {
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
        "total_params": trainable + non_trainable,
    }
