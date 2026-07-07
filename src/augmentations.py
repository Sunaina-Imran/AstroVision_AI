"""
AstroVision AI — Data Augmentation
==================================
Realistic, astronomically-sensible augmentations for galaxy imagery.

Galaxies have no inherent "up" direction and no canonical orientation in
telescope imagery, so rotation and flipping are physically valid. Extreme
augmentations (shearing, channel shuffling, cutout) are intentionally
avoided since they can destroy morphological cues (spiral arms, bars)
that the model needs to learn.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from configs.config import Config


def build_augmentation_pipeline(cfg: Config) -> tf.keras.Sequential:
    """
    Build a Keras Sequential model of augmentation layers.

    These layers are active only during training (``training=True``) and
    are a no-op during inference/evaluation, so the same model graph can
    be reused everywhere safely.

    Args:
        cfg: Global pipeline configuration.

    Returns:
        A ``tf.keras.Sequential`` of augmentation layers.
    """
    augmentation_layers = [
        layers.RandomRotation(
            factor=cfg.rotation_factor, fill_mode="reflect", seed=cfg.random_seed
        ),
        layers.RandomZoom(
            height_factor=cfg.zoom_factor,
            width_factor=cfg.zoom_factor,
            fill_mode="reflect",
            seed=cfg.random_seed,
        ),
        layers.RandomContrast(factor=cfg.contrast_factor, seed=cfg.random_seed),
    ]

    if cfg.horizontal_flip:
        augmentation_layers.insert(
            1, layers.RandomFlip(mode="horizontal", seed=cfg.random_seed)
        )

    pipeline = tf.keras.Sequential(augmentation_layers, name="augmentation_pipeline")
    return pipeline


def random_brightness_adjustment(image: tf.Tensor, cfg: Config) -> tf.Tensor:
    """
    Apply random brightness adjustment to a single image tensor.

    Kept separate from the Sequential pipeline because
    ``tf.image.random_brightness`` operates directly on tensors and is
    applied inside a ``tf.data`` ``map`` call rather than as a Keras layer.

    Args:
        image: A float32 image tensor, pixel range expected as preprocessed.
        cfg: Global pipeline configuration.

    Returns:
        The brightness-adjusted image tensor.
    """
    return tf.image.random_brightness(
        image, max_delta=cfg.brightness_factor * 255.0
    )


def augment_dataset(dataset: tf.data.Dataset, cfg: Config) -> tf.data.Dataset:
    """
    Apply the full augmentation pipeline to a ``tf.data.Dataset`` of
    (image, label) pairs. Only intended to be used on the TRAINING split.

    Args:
        dataset: A batched dataset yielding (images, labels).
        cfg: Global pipeline configuration.

    Returns:
        The augmented dataset.
    """
    pipeline = build_augmentation_pipeline(cfg)

    def _augment(images: tf.Tensor, labels: tf.Tensor):
        images = pipeline(images, training=True)
        images = random_brightness_adjustment(images, cfg)
        return images, labels

    return dataset.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
