# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

**embryostage** classifies developmental stages of *C. elegans* embryos from time-lapse image sequences using a ResNet18 CNN. Three classes:
- Class 0: pre-fold
- Class 1: 1.5-fold
- Class 2: post-fold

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

# Train model (two-stage: frozen backbone → full fine-tune)
train-resnet configs/config_full.ini

# Mini config for quick iteration/testing
train-resnet configs/config_mini.ini
```

## Architecture

### Two-level data loading

- **`EmbryoDataset`** (`dataloader/embryo.py`): Sequence-level. Returns full burst sequences `[max_bursts, 21, 3, H, W]` with metadata (`t_fold_burst`, `hatched`, `embryo_id`). Used for whole-embryo inference.
- **`FrameDataset`** (`dataloader/frame.py`): Frame-level. Indexes every `(embryo, burst, frame)` triplet with class labels derived from `t_fold_burst`. Used for ResNet training.

Each burst is a stack of 21 z-slices. Bursts are padded/truncated to `max_bursts=180`. Class labels are assigned by position relative to `t_fold_burst` in `labels.csv`.

### Two-stage training

`ResNet18Classifier` supports:
1. `freeze_backbone()` — train only the 3-class FC head
2. `unfreeze_backbone()` — fine-tune everything with 10× lower LR for backbone

`make_optimizer()` handles differential learning rates automatically.

### Configuration

INI files in `configs/`. `config_loader.py` flattens sections, casts types, and supports CLI key overrides. Required keys are validated at load time.

### Expected data layout

```
data/
  labels.csv               # embryo_id, t_fold_burst, t_hatch_burst, hatched_in_window, n_bursts
  embryo_0001/
    mask.npy               # [H, W] uint8 binary mask
    burst_000.npy          # [21, H, W] uint8
    burst_001.npy
    ...
```

`data/` is currently a symlink to the actual data directory.

### Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `train_resnet.py` | Two-stage training loop with metrics logging |
| `validate_resnet.py` | Evaluate on test set |
| `evaluate_fold.py` | Fold detection metrics |
| `label_fold.py` | Interactive labeling tool |
| `umap_diagnostic.py` | UMAP of learned embeddings (512-dim from `get_features()`) |
| `qc_fold_labels.py` | Label quality control |
| `check_outliers.py` | Outlier detection in predictions |
