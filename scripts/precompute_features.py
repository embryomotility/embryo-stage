"""
Pre-compute ResNet18 burst-level features for all embryos.

For each embryo, for each burst:
  1. Load burst frames [21, H, W]
  2. Apply mask
  3. Preprocess (grayscale → 3ch, ImageNet normalize)
  4. Pass through ResNet18 backbone → [21, 512]
  5. Mean pool → [512]
  6. Stack all bursts → [n_bursts, 512]
  7. Save to data/{embryo_id}/features.npy

Also computes mean-pooled softmax probabilities per burst:
  probs = softmax(logits).mean(dim=0)  # [3] per burst
  Saved as data/{embryo_id}/probs.npy  # [n_bursts, 3] float32

Supports resuming interrupted runs — skips embryos with existing
features.npy and probs.npy unless --force is specified.

Usage:
    python scripts/precompute_features.py \
        --config configs/config_full.ini \
        --checkpoint checkpoints/resnet18_stage2_best.pth

    # Force recompute all embryos
    python scripts/precompute_features.py \
        --config configs/config_full.ini \
        --checkpoint checkpoints/resnet18_stage2_best.pth \
        --force

Output:
    data/{embryo_id}/features.npy   # [n_bursts, 512] float32
    data/{embryo_id}/probs.npy      # [n_bursts, 3]   float32

Dependencies:
    pip install torch torchvision numpy pandas
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from embryostage import IMAGENET_MEAN, IMAGENET_STD, N_CLASSES, PROB_DIM
from embryostage.config_loader import load_config, parse_overrides
from embryostage.models.classifier.resnet import ResNet18Classifier


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FEATURE_DIM    = 512
LOG_INTERVAL   = 100   # print progress every N embryos


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_burst(
    burst_np: np.ndarray,
    mask_np:  np.ndarray,
    device:   torch.device,
) -> torch.Tensor:
    """
    Preprocess a burst for ResNet18 inference.

    Args:
        burst_np: [T, H, W] uint8
        mask_np:  [H, W] uint8 binary

    Returns:
        [T, 3, H, W] float32 tensor on device, ImageNet normalized
    """
    burst = torch.from_numpy(burst_np).float() / 255.0     # [T, H, W]
    mask  = torch.from_numpy(mask_np).float()              # [H, W]

    # Apply mask
    burst = burst * mask.unsqueeze(0)                      # [T, H, W]

    # Expand grayscale → 3 channels
    burst = burst.unsqueeze(1).expand(-1, 3, -1, -1).clone()  # [T, 3, H, W]

    # ImageNet normalization
    mean  = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std   = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    burst = (burst - mean) / std                           # [T, 3, H, W]

    return burst.to(device)


# ---------------------------------------------------------------------------
# Feature extraction for one embryo
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embryo_features(
    model:      ResNet18Classifier,
    data_dir:   Path,
    embryo_id:  str,
    n_bursts:   int,
    device:     torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract mean-pooled burst features and softmax probabilities for one embryo.

    Args:
        model:      Frozen ResNet18Classifier in eval mode
        data_dir:   Root data directory
        embryo_id:  Embryo identifier
        n_bursts:   Number of bursts for this embryo
        device:     Torch device

    Returns:
        features: [n_bursts, 512] float32 numpy array
        probs:    [n_bursts, 3]   float32 numpy array (mean softmax per burst)
    """
    embryo_dir = data_dir / f"embryo_{embryo_id}"

    # Load mask
    mask_path = embryo_dir / "mask.npy"
    mask_np   = np.load(mask_path) if mask_path.exists() else np.ones(
        (128, 128), dtype=np.uint8
    )

    features = np.zeros((n_bursts, FEATURE_DIM), dtype=np.float32)
    probs    = np.zeros((n_bursts, PROB_DIM),    dtype=np.float32)

    for b_idx in range(n_bursts):
        burst_path = embryo_dir / f"burst_{b_idx:03d}.npy"
        if not burst_path.exists():
            # Leave as zeros if burst file missing
            continue

        burst_np = np.load(burst_path)                          # [T, H, W] uint8
        burst_t  = preprocess_burst(burst_np, mask_np, device) # [T, 3, H, W]

        # Extract per-frame features and mean pool
        frame_features   = model.get_features(burst_t)         # [T, 512]
        features[b_idx]  = frame_features.mean(dim=0).cpu().numpy()

        # Compute mean softmax probabilities across frames
        burst_probs      = torch.softmax(model(burst_t), dim=1) # [T, 3]
        probs[b_idx]     = burst_probs.mean(dim=0).cpu().numpy()

    return features, probs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def precompute_features(
    cfg:        dict,
    checkpoint: str | Path,
    force:      bool = False,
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

    # Load labels
    labels = pd.read_csv(cfg["labels_csv"], dtype={"embryo_id": str})
    print(f"Processing {len(labels)} embryos from {cfg['labels_csv']}")

    # Load model — backbone only, frozen
    print(f"Loading checkpoint: {checkpoint}")
    model = ResNet18Classifier(n_classes=N_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()
    model.freeze_backbone()
    print(f"Model loaded and frozen.")

    # Process embryos
    n_skipped   = 0
    n_processed = 0
    n_failed    = 0

    for i, row in labels.iterrows():
        embryo_id    = str(row["embryo_id"])
        n_bursts     = int(row["n_bursts"])
        embryo_dir   = data_dir / f"embryo_{embryo_id}"
        feat_path    = embryo_dir / "features.npy"
        probs_path   = embryo_dir / "probs.npy"

        # Skip if both outputs already exist and not forcing
        if feat_path.exists() and probs_path.exists() and not force:
            n_skipped += 1
            continue

        try:
            features, probs = extract_embryo_features(
                model, data_dir, embryo_id, n_bursts, device
            )
            np.save(feat_path,  features)
            np.save(probs_path, probs)
            n_processed += 1

        except Exception as e:
            print(f"  ERROR [{embryo_id}]: {e}")
            n_failed += 1
            continue

        # Progress logging
        if n_processed % LOG_INTERVAL == 0:
            total_done = n_processed + n_skipped
            print(f"  [{total_done}/{len(labels)}] "
                  f"processed={n_processed} "
                  f"skipped={n_skipped} "
                  f"failed={n_failed}")

    print(f"\nDone.")
    print(f"  Processed: {n_processed}")
    print(f"  Skipped:   {n_skipped} (already existed)")
    print(f"  Failed:    {n_failed}")
    print(f"  Saved: data/{{embryo_id}}/features.npy  [n_bursts, 512]")
    print(f"  Saved: data/{{embryo_id}}/probs.npy     [n_bursts, 3]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-compute ResNet18 burst features for all embryos"
    )
    parser.add_argument("--config",     type=str, required=True,
                        help="Path to .ini config file")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained ResNet18 checkpoint (.pth)")
    parser.add_argument("--force",      action="store_true",
                        help="Recompute features even if features.npy exists")
    args, unknown = parser.parse_known_args()

    overrides = parse_overrides(unknown)
    cfg       = load_config(args.config, overrides=overrides)

    precompute_features(cfg=cfg, checkpoint=args.checkpoint, force=args.force)
