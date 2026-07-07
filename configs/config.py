"""
AstroVision AI — Central Configuration Module
================================================
Every configurable parameter used across the training pipeline lives here.
No script in `src/` should ever hardcode a path, hyperparameter, or class
name — everything is imported from this module.

Usage:
    from configs.config import Config
    cfg = Config()
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


# --------------------------------------------------------------------------
# Base directory resolution (works locally AND on Google Colab)
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    """Single source of truth for all pipeline hyperparameters and paths."""

    # ----------------------------------------------------------------
    # Project root & dataset paths
    # ----------------------------------------------------------------
    base_dir: str = BASE_DIR
    dataset_dir: str = os.path.join(BASE_DIR, "dataset", "images_E_S_SB_227x227_a_03")
    train_dir: str = field(init=False)
    test_dir: str = field(init=False)

    # ----------------------------------------------------------------
    # Class information
    # ----------------------------------------------------------------
    class_names: List[str] = field(default_factory=lambda: ["E", "S", "SB"])
    num_classes: int = 3

    # ----------------------------------------------------------------
    # Image / data parameters
    # ----------------------------------------------------------------
    image_size: Tuple[int, int] = (224, 224)
    image_channels: int = 3
    batch_size: int = 32
    validation_split: float = 0.20
    shuffle_buffer_size: int = 1024

    # ----------------------------------------------------------------
    # Reproducibility
    # ----------------------------------------------------------------
    random_seed: int = 42

    # ----------------------------------------------------------------
    # Model architecture
    # ----------------------------------------------------------------
    backbone: str = "EfficientNetB0"
    dropout_rate: float = 0.3
    dense_units: int = 256
    l2_regularization: float = 1e-4

    # ----------------------------------------------------------------
    # Training strategy — Stage 1 (frozen backbone, train head only)
    # ----------------------------------------------------------------
    stage1_epochs: int = 20
    stage1_learning_rate: float = 1e-3

    # ----------------------------------------------------------------
    # Training strategy — Stage 2 (fine-tuning upper backbone layers)
    # ----------------------------------------------------------------
    stage2_epochs: int = 20
    stage2_learning_rate: float = 1e-5
    fine_tune_at_layer: int = 100  # unfreeze layers from this index onward

    # ----------------------------------------------------------------
    # Optimizer / loss
    # ----------------------------------------------------------------
    optimizer_name: str = "adam"
    loss_function: str = "categorical_crossentropy"
    label_smoothing: float = 0.05

    # ----------------------------------------------------------------
    # Callbacks
    # ----------------------------------------------------------------
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 4
    reduce_lr_factor: float = 0.5
    min_learning_rate: float = 1e-8

    # ----------------------------------------------------------------
    # Augmentation parameters
    # ----------------------------------------------------------------
    rotation_factor: float = 0.10        # ~36 degrees max
    zoom_factor: float = 0.15
    horizontal_flip: bool = True
    brightness_factor: float = 0.15
    contrast_factor: float = 0.15

    # ----------------------------------------------------------------
    # Output / artifact paths
    # ----------------------------------------------------------------
    models_dir: str = os.path.join(BASE_DIR, "models")
    outputs_dir: str = os.path.join(BASE_DIR, "outputs")
    embeddings_dir: str = os.path.join(BASE_DIR, "outputs", "embeddings")
    metrics_dir: str = os.path.join(BASE_DIR, "outputs", "metrics")
    plots_dir: str = os.path.join(BASE_DIR, "outputs", "plots")
    logs_dir: str = os.path.join(BASE_DIR, "outputs", "logs")

    best_model_path: str = field(init=False)
    final_model_path: str = field(init=False)
    feature_extractor_path: str = field(init=False)
    labels_path: str = field(init=False)
    class_indices_path: str = field(init=False)
    training_config_path: str = field(init=False)
    training_history_path: str = field(init=False)

    # ----------------------------------------------------------------
    # Misc
    # ----------------------------------------------------------------
    tensorboard_log_dir: str = field(init=False)
    csv_log_path: str = field(init=False)
    app_log_path: str = field(init=False)

    def __post_init__(self) -> None:
        self.train_dir = os.path.join(
            self.dataset_dir, "images_E_S_SB_227x227_a_03_train"
        )
        self.test_dir = os.path.join(
            self.dataset_dir, "images_E_S_SB_227x227_a_03_test"
        )

        self.best_model_path = os.path.join(self.models_dir, "best_model.keras")
        self.final_model_path = os.path.join(self.models_dir, "final_model.keras")
        self.feature_extractor_path = os.path.join(
            self.models_dir, "feature_extractor.keras"
        )
        self.labels_path = os.path.join(self.models_dir, "labels.json")
        self.class_indices_path = os.path.join(self.models_dir, "class_indices.json")
        self.training_config_path = os.path.join(
            self.models_dir, "training_config.json"
        )
        self.training_history_path = os.path.join(
            self.models_dir, "training_history.csv"
        )

        self.tensorboard_log_dir = os.path.join(self.logs_dir, "tensorboard")
        self.csv_log_path = os.path.join(self.logs_dir, "training_log.csv")
        self.app_log_path = os.path.join(self.logs_dir, "pipeline.log")

        # Ensure every output directory exists.
        for directory in [
            self.models_dir,
            self.outputs_dir,
            self.embeddings_dir,
            self.metrics_dir,
            self.plots_dir,
            self.logs_dir,
            self.tensorboard_log_dir,
        ]:
            os.makedirs(directory, exist_ok=True)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary of all config values."""
        return {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in self.__dict__.items()
        }


if __name__ == "__main__":
    cfg = Config()
    for key, value in cfg.to_dict().items():
        print(f"{key}: {value}")
