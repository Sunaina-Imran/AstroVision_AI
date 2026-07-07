"""
AstroVision AI — Preprocessing
==============================
Image resizing and EfficientNet-specific normalization utilities, shared
by both training and inference-style code (feature extraction, evaluation).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

from configs.config import Config


def resize_image(image: tf.Tensor, cfg: Config) -> tf.Tensor:
    """
    Resize an image tensor to the target model input size.

    Args:
        image: A decoded image tensor (H, W, C), any dtype.
        cfg: Global pipeline configuration.

    Returns:
        A resized float32 image tensor of shape ``cfg.image_size + (C,)``.
    """
    image = tf.image.resize(image, cfg.image_size, method="bilinear")
    return image


def preprocess_for_efficientnet(image: tf.Tensor) -> tf.Tensor:
    """
    Apply EfficientNet's expected preprocessing (scaling to the range the
    ImageNet-pretrained backbone was trained on).

    Note: EfficientNet's Keras ``preprocess_input`` expects raw pixel
    values in [0, 255] and internally handles scaling/normalization, so
    this must be called on unnormalized float32 pixels.

    Args:
        image: A resized float32 image tensor, pixel range [0, 255].

    Returns:
        The preprocessed image tensor ready for the EfficientNet backbone.
    """
    return preprocess_input(image)


def preprocess_image(image: tf.Tensor, cfg: Config) -> tf.Tensor:
    """
    Full preprocessing chain: resize -> cast to float32 -> EfficientNet
    preprocessing. Use this for any single-image inference-style path
    (e.g. feature extraction).

    Args:
        image: A decoded image tensor, any dtype/size.
        cfg: Global pipeline configuration.

    Returns:
        A fully preprocessed image tensor ready for the model.
    """
    image = tf.cast(image, tf.float32)
    image = resize_image(image, cfg)
    image = preprocess_for_efficientnet(image)
    return image


def preprocess_dataset(dataset: tf.data.Dataset, cfg: Config) -> tf.data.Dataset:
    """
    Apply full preprocessing to every (image, label) pair in a
    ``tf.data.Dataset``.

    Args:
        dataset: A dataset yielding (image, label) pairs, unbatched or
            batched, raw pixel values.
        cfg: Global pipeline configuration.

    Returns:
        The preprocessed dataset.
    """

    def _preprocess(image: tf.Tensor, label: tf.Tensor):
        image = tf.cast(image, tf.float32)
        image = resize_image(image, cfg)
        image = preprocess_for_efficientnet(image)
        return image, label

    return dataset.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
