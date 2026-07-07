# 🌌 AstroVision AI — Galaxy Morphology Classification (Training Pipeline)

A production-ready, modular TensorFlow/Keras training pipeline that classifies
galaxy images into three morphological types:

| Code | Galaxy Type            |
|------|-------------------------|
| `E`  | Elliptical Galaxy       |
| `S`  | Spiral Galaxy           |
| `SB` | Barred Spiral Galaxy    |

The model uses a fine-tuned **EfficientNet-B0** backbone (ImageNet-pretrained)
and is trained with a two-stage strategy: classifier-head warm-up followed by
selective backbone fine-tuning. This repository is scoped **only** to the
training pipeline — it produces a trained model, an embedding extractor, and
a full evaluation report, ready to be consumed by a downstream Streamlit
application (out of scope here).

---

## 📁 Project Structure

```
AstroVision-AI/
│
├── configs/
│   └── config.py                 # Single source of truth for all paths & hyperparameters
│
├── models/                       # Generated after training
│   ├── best_model.keras
│   ├── final_model.keras
│   ├── feature_extractor.keras
│   ├── labels.json
│   ├── class_indices.json
│   └── training_config.json
│
├── outputs/
│   ├── embeddings/                # embeddings.npy, labels.npy, image_paths.json
│   ├── metrics/                   # model_metrics.json, evaluation_report.md, classification_report.csv
│   ├── plots/                     # All PNG visualizations
│   └── logs/                      # Structured logs, CSV histories, TensorBoard logs
│
├── src/
│   ├── data_loader.py             # Dataset loading, stratified split, class weights
│   ├── preprocessing.py           # Resize + EfficientNet preprocessing
│   ├── augmentations.py           # Rotation / flip / zoom / brightness / contrast
│   ├── model.py                   # EfficientNet-B0 architecture + freeze/unfreeze logic
│   ├── callbacks.py                # EarlyStopping, ReduceLROnPlateau, Checkpoint, CSVLogger, TensorBoard
│   ├── train.py                   # Main two-stage training entry point
│   ├── evaluate.py                # Full evaluation + plot generation
│   ├── feature_extractor.py       # Standalone embedding model + embedding generation
│   ├── visualization.py           # All plotting functions
│   └── utils.py                   # Logging, seeding, GPU detection, JSON I/O
│
├── notebooks/                     # (empty — reserved for exploratory analysis)
│
├── dataset/
│   └── images_E_S_SB_227x227_a_03/
│       ├── images_E_S_SB_227x227_a_03_train/{E,S,SB}/
│       └── images_E_S_SB_227x227_a_03_test/{E,S,SB}/
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

Place your dataset under `dataset/images_E_S_SB_227x227_a_03/` following the
exact structure shown above. Each class folder (`E`, `S`, `SB`) should
contain JPG images. All paths are automatically resolved relative to the
project root in `configs/config.py` — no hardcoded absolute paths anywhere
in the codebase.

- Images are resized to **224×224** (EfficientNet-B0's native input size).
- A **20% validation split** is automatically carved out of the training
  set using a fixed random seed, preserving class proportions.
- The test set is held out entirely for final evaluation.

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 Training Instructions

Run each stage from the **project root** (`AstroVision-AI/`):

### 1. Train the model (Stage 1 + Stage 2, fully automated)

```bash
python -m src.train
```

This will:
1. Validate the dataset structure.
2. Load and preprocess train/validation/test datasets.
3. Compute class weights to handle class imbalance.
4. **Stage 1** — train the classification head with a frozen EfficientNet-B0
   backbone (`lr = 1e-3`).
5. **Stage 2** — unfreeze the upper backbone layers and fine-tune at a much
   lower learning rate (`lr = 1e-5`).
6. Save `best_model.keras`, `final_model.keras`, `labels.json`,
   `class_indices.json`, `training_config.json`, and `training_history.csv`.

### 2. Evaluate the trained model

```bash
python -m src.evaluate
```

Generates the complete metrics suite and all visualizations described below.

### 3. Generate the feature extractor + test-set embeddings

```bash
python -m src.feature_extractor
```

Produces `feature_extractor.keras` and the embedding artifacts used by later
stages of the AstroVision AI project (e.g. anomaly detection — out of scope
for this pipeline).

---

## 📈 Evaluation Outputs

### `outputs/plots/`
- `accuracy_curve.png` — training vs validation accuracy
- `loss_curve.png` — training vs validation loss
- `confusion_matrix.png` — raw counts
- `confusion_matrix_normalized.png` — row-normalized
- `roc_curve.png` — one-vs-rest ROC curves per class
- `precision_recall_curve.png` — one-vs-rest PR curves per class
- `confidence_distribution.png` — histogram of prediction confidence
- `misclassified_gallery.png` — qualitative error analysis grid

### `outputs/metrics/`
- `model_metrics.json` — overall accuracy, macro/weighted precision-recall-F1,
  per-class accuracy/precision/recall/F1, model size, parameter counts,
  training/inference time.
- `evaluation_report.md` — human-readable Markdown summary of all metrics.
- `classification_report.csv` — scikit-learn classification report as CSV.

---

## 🧠 Model Architecture

```
Input (224×224×3)
        │
EfficientNet-B0 (ImageNet weights)
        │
GlobalAveragePooling2D   ← embedding vector extracted here
        │
Dropout
        │
Dense (ReLU, L2-regularized)
        │
Dropout
        │
Dense (Softmax, 3 classes)
```

The **feature extractor** (`feature_extractor.keras`) is a separate model
that outputs exactly the `GlobalAveragePooling2D` embedding — i.e. everything
before the classification head — and is L2-normalized for downstream
similarity/anomaly-detection use cases.

---

## 🏋️ Training Strategy Details

| Stage | Backbone State                     | Learning Rate | Optimizer | Loss                                    |
|-------|-------------------------------------|----------------|-----------|------------------------------------------|
| 1     | Fully frozen                        | `1e-3`         | Adam      | Categorical Crossentropy (label smoothing) |
| 2     | Top layers unfrozen (BatchNorm kept frozen) | `1e-5` | Adam | Categorical Crossentropy (label smoothing) |

Callbacks active in both stages:
- `EarlyStopping` (patience configurable, restores best weights)
- `ReduceLROnPlateau`
- `ModelCheckpoint` (saves `best_model.keras` on best `val_accuracy`)
- `CSVLogger` (per-stage epoch history)
- `TensorBoard`

Class imbalance is handled automatically via balanced class weights computed
directly from training-folder file counts.

---

## 🔁 Reproducibility

Random seeds are fixed for Python, NumPy, and TensorFlow via
`src.utils.set_global_seed`, controlled by `Config.random_seed` (default
`42`).

---

## 💻 Google Colab Compatibility

The entire pipeline runs unmodified on Google Colab:

- `src/utils.configure_device` automatically detects a GPU
  (`tf.config.list_physical_devices("GPU")`) and enables memory growth; it
  transparently falls back to CPU if no GPU is available.
- All paths are resolved relative to the project root — simply upload/clone
  the `AstroVision-AI/` folder into your Colab working directory (e.g.
  `/content/AstroVision-AI/`) and run the same commands.

---

## ✅ Requirements

See `requirements.txt`:

```
tensorflow==2.15.0
numpy==1.26.4
pandas==2.1.4
matplotlib==3.8.2
scikit-learn==1.4.0
opencv-python==4.9.0.80
seaborn==0.13.2
```

---

## 🔬 How to Reproduce Results

```bash
git clone <this-repo>
cd AstroVision-AI
pip install -r requirements.txt

# Place dataset under dataset/images_E_S_SB_227x227_a_03/ (see Dataset section)

python -m src.train
python -m src.evaluate
python -m src.feature_extractor
```

All artifacts (models, metrics, plots, embeddings, logs) will be generated
deterministically given the fixed random seed and the same dataset.
