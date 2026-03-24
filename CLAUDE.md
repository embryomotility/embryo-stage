# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

**embryostage** classifies developmental stages of *C. elegans* embryos from time-lapse image sequences. The pipeline has two stages:
1. **ResNet18** — frame-level classifier (3 classes: pre-fold, 1.5-fold, post-fold) used to extract 512-dim burst features
2. **FoldResNet1d** (default) or **FoldLSTM** — temporal model that regresses `t_fold_burst` from the sequence of burst features

## Setup & Installation

```bash
pip install -e .           # basic install
pip install -e ".[dev]"    # include pytest, umap-learn, matplotlib
```

## Commands

```bash
# Run all tests
pytest unittest/ -v

# Run a single test file
pytest unittest/test_dataset.py -v

# Train ResNet18 (two-stage: frozen backbone → full fine-tune)
train-resnet configs/config_full.ini

# Mini config for quick iteration/testing
train-resnet configs/config_mini.ini

# Pre-compute burst features + softmax probs (run after ResNet18 training)
python scripts/precompute_features.py --config configs/config_full.ini \
    --checkpoint checkpoints/resnet18_stage2_best.pth

# Train temporal model (default: resnet1d; or --model lstm)
python scripts/train_lstm.py --config configs/config_full.ini --model resnet1d --loss mse
```

## Architecture

### Data loading

- **`FrameDataset`** (`dataloader/frame.py`): Frame-level. Indexes every `(embryo, burst, frame)` triplet with class labels derived from `t_fold_burst`. Used for ResNet18 training.
- **`LSTMDataset`** (`dataloader/lstm.py`): Embryo-level. Loads pre-computed `features.npy` [n_bursts, 512] or `probs.npy` [n_bursts, 3] and pads to `max_bursts`. Used for temporal model training. Controlled by `use_probs` config key.

Each burst is a stack of 21 z-slices. Class labels are assigned by position relative to `t_fold_burst` in `labels.csv`.

### ResNet18 training

`ResNet18Classifier` supports two-stage training:
1. `freeze_backbone()` — train only the 3-class FC head
2. `unfreeze_backbone()` — fine-tune everything with 10× lower LR for backbone

`make_optimizer()` handles differential learning rates automatically.

### Temporal model (`train_lstm.py`)

Both models share the same `forward(features, lengths) → (t_fold_norm, confidence)` contract:
- **`FoldResNet1d`** (`models/resnet1d/model.py`): Multi-scale 1D residual blocks (k=5,11,21), AdaptiveAvgPool head. Default and recommended.
- **`FoldLSTM`** (`models/lstm/model.py`): Packed LSTM with LayerNorm input. Select with `--model lstm`.

`train_lstm.py` supports `--model {resnet1d,lstm}` and `--loss {mse,gaussian}`. ResNet1d uses `ReduceLROnPlateau` scheduler. Both use `EarlyStopping` and `MetricsLogger` from `utils/training.py`.

### Inference API

```python
from embryostage import EmbryoStageClassifier
clf = EmbryoStageClassifier(
    resnet_checkpoint   = "checkpoints/resnet18_stage2_best.pth",
    resnet1d_checkpoint = "checkpoints/resnet1d_best.pth",
    flag_margin = 5,    # bursts from boundary to flag for QC
    roi_size    = 128,  # auto-resizes inputs that don't match
)
results = clf.predict_batch(bursts_list, masks_list)
```

### Configuration

INI files in `configs/`. `config_loader.py` flattens all sections, casts types, and supports CLI key overrides. All schema keys must be present — `config_mini.ini` includes every section. The `use_probs` bool key uses a lambda cast (`'true'/'1'/'yes'`).

### Expected data layout

```
data/
  labels.csv               # embryo_id, t_fold_burst, t_hatch_burst, hatched_in_window, n_bursts
  embryo_0001/
    mask.npy               # [H, W] uint8 binary mask
    burst_000.npy          # [21, H, W] uint8
    features.npy           # [n_bursts, 512] float32 — from precompute_features.py
    probs.npy              # [n_bursts, 3]   float32 — softmax probs, same script
    ...
```

`data/` is currently a symlink to the actual data directory.

### Shared utilities

- **`utils/training.py`**: `EarlyStopping` and `MetricsLogger` (accepts `columns` list + `row` dict) — used by both ResNet and temporal training loops.

### Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `train_resnet.py` | Two-stage ResNet18 training |
| `precompute_features.py` | Extract `features.npy` + `probs.npy` per embryo |
| `train_lstm.py` | Train FoldResNet1d or FoldLSTM (`--model`, `--loss`) |
| `validate_resnet.py` | Evaluate ResNet18 on test set |
| `evaluate_fold.py` | Fold detection metrics |
| `label_fold.py` | Interactive labeling tool |
| `umap_diagnostic.py` | UMAP of learned embeddings |
| `qc_fold_labels.py` | QC grid; `--predictions` enables outlier mode |
| `check_outliers.py` | Outlier detection in predictions |
