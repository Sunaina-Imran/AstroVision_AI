"""
AstroVision AI — Feature Extractor
===================================
Builds and saves a standalone embedding model (output of the
GlobalAveragePooling2D layer, BEFORE the classification head), and
generates L2-normalized embeddings for the entire test dataset for
downstream use (e.g. anomaly detection in a later stage of the project).

Produces:
    models/feature_extractor.keras
    outputs/embeddings/embeddings.npy
    outputs/embeddings/labels.npy
    outputs/embeddings/image_paths.json

Run with:
    python -m src.feature_extractor
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

import numpy as np
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.model import get_embedding_model
from src.preprocessing import preprocess_image
from src.utils import get_logger, save_json


def collect_test_image_paths(cfg: Config) -> Tuple[List[str], List[int]]:
    """
    Walk the test directory and collect every image path along with its
    integer class label, in a deterministic (sorted) order.

    Returns:
        Tuple of (image_paths, labels) with matching order.
    """
    image_paths: List[str] = []
    labels: List[int] = []

    for class_idx, class_name in enumerate(cfg.class_names):
        class_dir = os.path.join(cfg.test_dir, class_name)
        filenames = sorted(
            f
            for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        for filename in filenames:
            image_paths.append(os.path.join(class_dir, filename))
            labels.append(class_idx)

    return image_paths, labels


def extract_embedding(
    image_path: str, embedding_model: tf.keras.Model, cfg: Config
) -> np.ndarray:
    """
    Extract an L2-normalized embedding vector for a single image on disk.

    Args:
        image_path: Path to a JPG/PNG image file.
        embedding_model: The standalone feature-extractor model.
        cfg: Global pipeline configuration.

    Returns:
        A 1D L2-normalized embedding vector (float32 numpy array).
    """
    raw = tf.io.read_file(image_path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = preprocess_image(image, cfg)
    image = tf.expand_dims(image, axis=0)

    embedding = embedding_model.predict(image, verbose=0)[0]
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding.astype(np.float32)


def extract_embeddings(
    image_paths: List[str], embedding_model: tf.keras.Model, cfg: Config, batch_size: int = 32
) -> np.ndarray:
    """
    Extract L2-normalized embeddings for a batch of images efficiently.

    Args:
        image_paths: List of image file paths.
        embedding_model: The standalone feature-extractor model.
        cfg: Global pipeline configuration.
        batch_size: Number of images to process per forward pass.

    Returns:
        A 2D array of shape (len(image_paths), embedding_dim).
    """

    def _load_and_preprocess(path: str) -> tf.Tensor:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return preprocess_image(image, cfg)

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    image_ds = path_ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    image_ds = image_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    all_embeddings: List[np.ndarray] = []
    for batch in image_ds:
        batch_embeddings = embedding_model.predict(batch, verbose=0)
        norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        batch_embeddings = batch_embeddings / norms
        all_embeddings.append(batch_embeddings)

    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def main() -> None:
    cfg = Config()
    logger = get_logger(__name__, cfg.app_log_path)

    logger.info("=" * 70)
    logger.info("AstroVision AI — Feature Extraction Pipeline Started")
    logger.info("=" * 70)

    if not os.path.exists(cfg.best_model_path):
        raise FileNotFoundError(
            f"No trained model found at {cfg.best_model_path}. "
            "Run `python -m src.train` first."
        )

    logger.info("Loading best model from %s", cfg.best_model_path)
    model = tf.keras.models.load_model(cfg.best_model_path)

    logger.info("Building standalone embedding model (pre-classification-head output)...")
    embedding_model = get_embedding_model(model)
    embedding_model.save(cfg.feature_extractor_path)
    logger.info("Saved feature_extractor.keras to %s", cfg.feature_extractor_path)

    logger.info("Collecting test image paths...")
    image_paths, labels = collect_test_image_paths(cfg)
    logger.info("Found %d test images across %d classes.", len(image_paths), cfg.num_classes)

    logger.info("Extracting L2-normalized embeddings for the test set...")
    embeddings = extract_embeddings(image_paths, embedding_model, cfg, batch_size=cfg.batch_size)
    logger.info("Generated embeddings of shape: %s", embeddings.shape)

    embeddings_path = os.path.join(cfg.embeddings_dir, "embeddings.npy")
    labels_path = os.path.join(cfg.embeddings_dir, "labels.npy")
    image_paths_path = os.path.join(cfg.embeddings_dir, "image_paths.json")

    np.save(embeddings_path, embeddings)
    np.save(labels_path, np.array(labels, dtype=np.int32))
    save_json({"image_paths": image_paths}, image_paths_path)

    logger.info("Saved embeddings.npy to %s", embeddings_path)
    logger.info("Saved labels.npy to %s", labels_path)
    logger.info("Saved image_paths.json to %s", image_paths_path)

    logger.info("=" * 70)
    logger.info("Feature extraction complete.")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
