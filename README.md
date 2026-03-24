# embryostage

Automated developmental stage detection for *C. elegans* embryos. Given time-lapse brightfield image sequences, the pipeline uses a ResNet18 backbone to extract per-burst features and a 1D ResNet temporal model to predict the burst index of the 1.5-fold developmental transition — the landmark event separating pre-fold from post-fold morphology.

## Installation

```bash
pip install git+https://github.com/cabrittin/embryostage.git
```

On systems with an old GCC (e.g. RHEL7), install numpy first to avoid compilation:

```bash
pip install "numpy<2.0" --only-binary :all:
pip install git+https://github.com/cabrittin/embryostage.git
```

## Quick Start

```python
import numpy as np
from embryostage import EmbryoStageClassifier

classifier = EmbryoStageClassifier(
    resnet_checkpoint   = "checkpoints/resnet18_stage2_best.pth",
    resnet1d_checkpoint = "checkpoints/resnet1d_best.pth",
    flag_margin         = 5,   # flag predictions within 5 bursts of sequence boundary
    device              = "auto",
)

# bursts_list: list of [n_bursts, T, H, W] uint8 numpy arrays, one per embryo
# masks_list:  list of [H, W] uint8 binary numpy arrays, one per embryo
results = classifier.predict_batch(bursts_list, masks_list)

for embryo_idx, result in results.items():
    print(
        f"Embryo {embryo_idx}: "
        f"t_fold_burst={result['t_fold_burst']} "
        f"t_fold_minutes={result['t_fold_minutes']:.1f} "
        f"flagged_for_qc={result['flagged_for_qc']}"
    )
```

## Output Dictionary

Each entry in the returned dict has the following keys:

| Key | Type | Description |
|---|---|---|
| `t_fold_burst` | `int` | Predicted burst index of the 1.5-fold transition |
| `t_fold_minutes` | `float` | `t_fold_burst × 5.0` in minutes |
| `confidence` | `float` | Raw model output — uncalibrated, do not use for thresholding |
| `flagged_for_qc` | `bool` | `True` if prediction is within `flag_margin` bursts of a sequence boundary |
| `n_bursts` | `int` | Total number of bursts for this embryo |

## Data Contract

Inputs must conform to the following:

- **`bursts`**: `[n_bursts, T, H, W]` `uint8` or `uint16` numpy array — `T` frames per burst (typically 21), spatial dimensions `H = W = 128`.
- **`mask`**: `[H, W]` `uint8` binary numpy array — `1` inside the embryo ROI, `0` outside.

ndtiff → numpy conversion is the caller's responsibility. 8-bit normalization of `uint16` inputs is handled internally via per-burst 1st–99th percentile contrast stretching.

## Imaging Parameters

| Parameter | Value |
|---|---|
| Burst interval | 5 minutes |
| Frames per burst | 21 (3 seconds/frame over 60 seconds) |
| ROI size | 128 × 128 pixels |
| Modality | Brightfield |

## Model Performance

| Metric | Value |
|---|---|
| Frame-level ResNet18 classification accuracy | ~95% |
| ResNet1d `t_fold` prediction within 10 min on held-out val set | ~88–90% |
| Training data | 1671 embryos across 86 imaging sessions |

## Retraining

Trained checkpoints are not included in this package — you must provide paths to your own trained checkpoints via the `resnet_checkpoint` and `resnet1d_checkpoint` arguments. Training scripts are in `scripts/`: use `train_resnet.py` for the ResNet18 feature extractor (two-stage frozen-then-fine-tune), `precompute_features.py` to cache burst-level features, and `train_lstm.py --model resnet1d` for the temporal regression model. Configuration is driven by INI files in `configs/`.
