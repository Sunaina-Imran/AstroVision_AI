"""
AstroVision AI — Model Architecture
====================================
Builds the EfficientNet-B0 based galaxy morphology classifier, and exposes
helpers to freeze/unfreeze the backbone for the two-stage training
strategy (feature extraction -> fine-tuning).
"""

from __future__ import annotations

import logging

import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import EfficientNetB0

from configs.config import Config

# Name of the GlobalAveragePooling layer whose output is used as the
# embedding vector for the standalone feature extractor.
EMBEDDING_LAYER_NAME = "embedding_gap"


def build_model(cfg: Config) -> tf.keras.Model:
    """
    Build the full classification model:

        Input -> EfficientNetB0 (ImageNet weights) -> GlobalAveragePooling2D
        -> Dropout -> Dense -> Softmax(num_classes)

    The backbone is frozen by default (Stage 1 configuration). Call
    ``unfreeze_top_layers`` before Stage 2 fine-tuning.

    Args:
        cfg: Global pipeline configuration.

    Returns:
        A compiled-ready (but not yet compiled) ``tf.keras.Model``.
    """
    inputs = layers.Input(
        shape=cfg.image_size + (cfg.image_channels,), name="input_image"
    )

    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
        pooling=None,
    )
    backbone.trainable = False  # Stage 1: frozen backbone

    x = layers.GlobalAveragePooling2D(name=EMBEDDING_LAYER_NAME)(backbone.output)
    x = layers.Dropout(cfg.dropout_rate, name="head_dropout")(x)
    x = layers.Dense(
        cfg.dense_units,
        activation="relu",
        kernel_regularizer=regularizers.l2(cfg.l2_regularization),
        name="head_dense",
    )(x)
    x = layers.Dropout(cfg.dropout_rate / 2, name="head_dropout_2")(x)
    outputs = layers.Dense(
        cfg.num_classes, activation="softmax", name="predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="AstroVision_EfficientNetB0")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float, cfg: Config) -> tf.keras.Model:
    """
    Compile the model with Adam optimizer, categorical crossentropy loss
    (with light label smoothing), and a standard classification metric
    suite (accuracy, precision, recall).

    Args:
        model: The Keras model to compile.
        learning_rate: Learning rate for this training stage.
        cfg: Global pipeline configuration.

    Returns:
        The compiled model.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=cfg.label_smoothing
    )

    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.TopKCategoricalAccuracy(k=1, name="top1_accuracy"),
    ]

    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model


def unfreeze_top_layers(
    model: tf.keras.Model, cfg: Config, logger: logging.Logger
) -> tf.keras.Model:
    """
    Unfreeze the upper layers of the EfficientNet-B0 backbone for Stage 2
    fine-tuning, keeping lower layers (generic, low-level features) frozen.

    Args:
        model: The full classification model, previously trained with a
            frozen backbone.
        cfg: Global pipeline configuration.
        logger: Logger instance.

    Returns:
        The model with the specified backbone layers set trainable.
    """
    backbone_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "efficientnet" in layer.name.lower():
            backbone_layer = layer
            break

    if backbone_layer is None:
        # Fallback: EfficientNetB0 layers are inlined directly into `model`.
        target_layers = model.layers
    else:
        backbone_layer.trainable = True
        target_layers = backbone_layer.layers

    fine_tune_at = cfg.fine_tune_at_layer
    for i, layer in enumerate(target_layers):
        if isinstance(layer, layers.BatchNormalization):
            # Keep BatchNorm frozen even during fine-tuning to preserve
            # stable running statistics learned on ImageNet.
            layer.trainable = False
        else:
            layer.trainable = i >= fine_tune_at

    trainable_count = sum(int(l.trainable) for l in target_layers)
    logger.info(
        "Unfroze backbone layers from index %d onward (%d/%d layers trainable).",
        fine_tune_at,
        trainable_count,
        len(target_layers),
    )
    return model


def get_embedding_model(model: tf.keras.Model) -> tf.keras.Model:
    """
    Build a standalone feature-extractor model whose output is the
    GlobalAveragePooling embedding vector, taken BEFORE the classification
    head (dropout/dense/softmax layers).

    Args:
        model: The full trained classification model.

    Returns:
        A ``tf.keras.Model`` mapping input images -> embedding vectors.
    """
    embedding_layer = model.get_layer(EMBEDDING_LAYER_NAME)
    embedding_model = tf.keras.Model(
        inputs=model.input,
        outputs=embedding_layer.output,
        name="AstroVision_FeatureExtractor",
    )
    return embedding_model
