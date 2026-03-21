"""
Evaluate burst-level t_fold prediction using ResNet18 majority vote.

For each val embryo:
  1. Pass each frame through ResNet18 → per-frame class prediction
  2. Majority vote across 21 frames → burst-level class
  3. Find first run of >=2 consecutive bursts classified as 1.5-fold
  4. Compare to ground truth t_fold_burst

Usage:
    python scripts/evaluate_fold.py \
        --config configs/config_full.ini \
        --checkpoint checkpoints/resnet18_stage2_best.pth

Outputs:
    logs/fold_predictions.csv
    logs/fold_error_hist.png

Dependencies:
    pip install torch torchvision numpy pandas matplotlib opencv-python
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from embryostage import CLASS_NAMES, N_CLASSES, IMAGENET_MEAN, IMAGENET_STD
from embryostage.config_loader import load_config, parse_overrides
from embryostage.models.classifier.resnet import ResNet18Classifier


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_FOLD         = 1      # index of 1.5-fold class
MIN_CONSECUTIVE    = 2      # min consecutive 1.5-fold bursts to accept prediction
MINUTES_PER_BURST  = 5.0    # imaging interval in minutes


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_frame(frame_np: np.ndarray) -> torch.Tensor:
    """
    Convert [H, W] uint8 frame to normalized [3, H, W] float32 tensor.
    Mirrors preprocessing in FrameDataset.__getitem__.
    """
    frame = torch.from_numpy(frame_np).float() / 255.0      # [H, W]
    frame = frame.unsqueeze(0).expand(3, -1, -1).clone()    # [3, H, W]
    mean  = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std   = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (frame - mean) / std                              # [3, H, W]


# ---------------------------------------------------------------------------
# Burst-level prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_burst_classes(
    model:      ResNet18Classifier,
    data_dir:   Path,
    embryo_id:  str,
    mask:       np.ndarray,
    n_bursts:   int,
    device:     torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Predict burst-level class for all bursts of one embryo via majority vote.

    Args:
        model:      Trained ResNet18Classifier in eval mode
        data_dir:   Root data directory
        embryo_id:  Embryo identifier
        mask:       [H, W] binary uint8 mask
        n_bursts:   Number of bursts for this embryo
        device:     Torch device
        batch_size: Frames per forward pass

    Returns:
        [n_bursts] int array of burst-level class predictions
    """
    embryo_dir   = data_dir / f"embryo_{embryo_id}"
    mask_t       = torch.from_numpy(mask).float()  # [H, W]
    burst_classes = []

    # Collect all frames across all bursts into batches
    all_frames  = []   # list of [3, H, W] tensors
    burst_sizes = []   # number of frames per burst

    for b_idx in range(n_bursts):
        burst_path = embryo_dir / f"burst_{b_idx:03d}.npy"
        if not burst_path.exists():
            burst_sizes.append(0)
            continue
        burst_np = np.load(burst_path)          # [T, H, W] uint8
        n_frames = burst_np.shape[0]
        burst_sizes.append(n_frames)
        for f_idx in range(n_frames):
            frame = burst_np[f_idx] * mask      # apply mask
            all_frames.append(preprocess_frame(frame))

    if not all_frames:
        return np.zeros(n_bursts, dtype=int)

    # Batch forward pass
    frames_tensor = torch.stack(all_frames)     # [N_total, 3, H, W]
    all_preds     = []

    for start in range(0, len(frames_tensor), batch_size):
        batch  = frames_tensor[start:start + batch_size].to(device)
        logits = model(batch)
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)

    all_preds = np.concatenate(all_preds)       # [N_total]

    # Majority vote per burst
    frame_cursor = 0
    for b_idx, n_frames in enumerate(burst_sizes):
        if n_frames == 0:
            burst_classes.append(0)             # default to pre-fold if missing
            continue
        burst_preds   = all_preds[frame_cursor:frame_cursor + n_frames]
        majority_vote = int(np.bincount(burst_preds, minlength=N_CLASSES).argmax())
        burst_classes.append(majority_vote)
        frame_cursor += n_frames

    return np.array(burst_classes)


# ---------------------------------------------------------------------------
# Find t_fold from burst predictions
# ---------------------------------------------------------------------------

def find_t_fold(
    burst_classes:   np.ndarray,
    min_consecutive: int = MIN_CONSECUTIVE,
) -> int | None:
    """
    Find first run of >= min_consecutive bursts classified as 1.5-fold.

    Returns burst index of first 1.5-fold burst in the run, or None if
    no qualifying run is found.
    """
    n          = len(burst_classes)
    run_length = 0
    run_start  = None

    for i, c in enumerate(burst_classes):
        if c == CLASS_FOLD:
            if run_length == 0:
                run_start = i
            run_length += 1
            if run_length >= min_consecutive:
                return run_start
        else:
            run_length = 0
            run_start  = None

    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_summary_metrics(
    errors:      np.ndarray,
    undetected:  int,
    n_embryos:   int,
) -> dict:
    """
    Compute summary metrics from per-embryo burst errors.

    Args:
        errors:     Array of |predicted - actual| in bursts (detected only)
        undetected: Number of embryos with no valid prediction
        n_embryos:  Total number of embryos evaluated

    Returns:
        dict of summary metrics
    """
    n_detected = len(errors)
    return {
        "n_embryos":          n_embryos,
        "n_detected":         n_detected,
        "n_undetected":       undetected,
        "pct_undetected":     100 * undetected / n_embryos,
        "median_error_bursts": float(np.median(errors)) if n_detected else float("nan"),
        "mean_error_bursts":   float(np.mean(errors))   if n_detected else float("nan"),
        "median_error_min":    float(np.median(errors) * MINUTES_PER_BURST) if n_detected else float("nan"),
        "mean_error_min":      float(np.mean(errors)   * MINUTES_PER_BURST) if n_detected else float("nan"),
        "pct_within_1_burst":  100 * (errors <= 1).mean() if n_detected else float("nan"),
        "pct_within_2_bursts": 100 * (errors <= 2).mean() if n_detected else float("nan"),
        "pct_within_4_bursts": 100 * (errors <= 4).mean() if n_detected else float("nan"),
    }


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_error_histogram(
    errors:    np.ndarray,
    log_dir:   Path,
):
    """Histogram of per-embryo burst errors."""
    fig, ax = plt.subplots(figsize=(8, 5))

    max_err = max(int(errors.max()) + 1, 10)
    bins    = np.arange(0, max_err + 1) - 0.5

    ax.hist(errors, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.5)

    # 10-minute tolerance line
    ax.axvline(x=2, color="red", linestyle="--", linewidth=1.5,
               label="10 min tolerance (2 bursts)")

    ax.set_xlabel("Error (bursts)", fontsize=12)
    ax.set_ylabel("Number of embryos", fontsize=12)
    ax.set_title("t_fold Prediction Error — Val Set", fontsize=14)
    ax.legend(fontsize=10)

    # Secondary x-axis in minutes
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    tick_bursts  = np.arange(0, max_err + 1, 2)
    ax2.set_xticks(tick_bursts)
    ax2.set_xticklabels([f"{int(b * MINUTES_PER_BURST)}m" for b in tick_bursts])
    ax2.set_xlabel("Error (minutes)", fontsize=12)

    plt.tight_layout()
    out_path = log_dir / "fold_error_hist.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Histogram saved to: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate_fold(
    cfg:        dict,
    checkpoint: str | Path,
):
    # Device
    device_str = cfg["device"]
    device     = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available())
        else device_str if device_str != "auto"
        else "cpu"
    )
    print(f"Device: {device}")

    data_dir = Path(cfg["data_dir"])
    log_dir  = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load val split
    val_csv = data_dir / ".splits" / "frame_val.csv"
    if not val_csv.exists():
        raise FileNotFoundError(
            f"Val split not found at {val_csv}. "
            "Run training first to generate the split."
        )
    val_labels = pd.read_csv(val_csv, dtype={"embryo_id": str})
    print(f"Evaluating {len(val_labels)} val embryos...")

    # Load model
    print(f"Loading checkpoint: {checkpoint}")
    model = ResNet18Classifier(n_classes=N_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()

    # Evaluate per embryo
    results     = []
    errors      = []
    n_undetected = 0

    for i, row in val_labels.iterrows():
        embryo_id   = str(row["embryo_id"])
        t_fold_true = int(row["t_fold_burst"])
        n_bursts    = int(row["n_bursts"])

        # Load mask
        mask_path = data_dir / embryo_id / "mask.npy"
        mask      = np.load(mask_path) if mask_path.exists() else np.ones(
            (128, 128), dtype=np.uint8
        )

        # Predict burst classes
        burst_classes = predict_burst_classes(
            model, data_dir, embryo_id, mask, n_bursts, device,
            batch_size=cfg["batch_size"],
        )

        # Find t_fold
        t_fold_pred = find_t_fold(burst_classes, min_consecutive=MIN_CONSECUTIVE)

        if t_fold_pred is None:
            n_undetected += 1
            error_bursts = None
            error_min    = None
            print(f"  [{embryo_id}] UNDETECTED (true={t_fold_true})")
        else:
            error_bursts = abs(t_fold_pred - t_fold_true)
            error_min    = error_bursts * MINUTES_PER_BURST
            errors.append(error_bursts)

        results.append({
            "embryo_id":      embryo_id,
            "t_fold_actual":  t_fold_true,
            "t_fold_predicted": t_fold_pred if t_fold_pred is not None else -1,
            "error_bursts":   error_bursts if error_bursts is not None else -1,
            "error_minutes":  error_min    if error_min    is not None else -1,
            "detected":       t_fold_pred is not None,
        })

    # Save predictions CSV
    results_df  = pd.DataFrame(results)
    pred_path   = log_dir / "fold_predictions.csv"
    results_df.to_csv(pred_path, index=False)
    print(f"\nPredictions saved to: {pred_path}")

    # Summary metrics
    errors_arr = np.array(errors)
    metrics    = compute_summary_metrics(errors_arr, n_undetected, len(val_labels))

    print(f"\n{'='*50}")
    print(f"Evaluation Summary ({len(val_labels)} val embryos)")
    print(f"{'='*50}")
    print(f"  Detected:            {metrics['n_detected']} / {metrics['n_embryos']}")
    print(f"  Undetected:          {metrics['n_undetected']} ({metrics['pct_undetected']:.1f}%)")
    print(f"  Median error:        {metrics['median_error_bursts']:.1f} bursts "
          f"({metrics['median_error_min']:.1f} min)")
    print(f"  Mean error:          {metrics['mean_error_bursts']:.1f} bursts "
          f"({metrics['mean_error_min']:.1f} min)")
    print(f"  Within 1 burst  (5 min):  {metrics['pct_within_1_burst']:.1f}%")
    print(f"  Within 2 bursts (10 min): {metrics['pct_within_2_bursts']:.1f}%  ← target")
    print(f"  Within 4 bursts (20 min): {metrics['pct_within_4_bursts']:.1f}%")
    print(f"{'='*50}")

    # Plot
    if len(errors_arr) > 0:
        plot_error_histogram(errors_arr, log_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate burst-level t_fold prediction"
    )
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    args, unknown = parser.parse_known_args()

    overrides = parse_overrides(unknown)
    cfg       = load_config(args.config, overrides=overrides)

    evaluate_fold(cfg=cfg, checkpoint=args.checkpoint)
