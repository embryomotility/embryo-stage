"""                            
@name: embryostage.dataloader
@description:                  
Module for data loading

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
"""
Dataset class for C. elegans embryo developmental stage classification.

Data contract:
    data/
      embryo_0001/
        mask.npy           # [H, W] uint8 binary mask
        burst_000.npy      # [21, H, W] uint8
        burst_001.npy
        ...
      ...
    labels.csv             # embryo_id, t_fold_burst, t_hatch_burst,
                           #            hatched_in_window, n_bursts

Returns per embryo:
    bursts:             [max_bursts, 21, 3, H, W] float32 tensor
    mask:               [H, W] float32 tensor
    t_fold_burst:       int
    t_hatch_burst:      int or -1 if not hatched in window
    hatched_in_window:  int (0 or 1)
    n_bursts:           int (true sequence length before padding)
    embryo_id:          str
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _normalize_imagenet(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize a [3, H, W] float32 tensor in [0, 1] to ImageNet stats."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _apply_augmentation(frames: torch.Tensor) -> torch.Tensor:
    """
    Apply identical spatial augmentation to all frames in a burst.

    Args:
        frames: [T, 3, H, W] float32 tensor

    Returns:
        Augmented [T, 3, H, W] tensor — same transform applied to every frame.
    """
    # Random horizontal flip
    if random.random() > 0.5:
        frames = TF.hflip(frames)

    # Random vertical flip
    if random.random() > 0.5:
        frames = TF.vflip(frames)

    # Random 90-degree rotation (0, 90, 180, 270)
    k = random.randint(0, 3)
    if k > 0:
        frames = torch.rot90(frames, k=k, dims=[-2, -1])

    return frames


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EmbryoDataset(Dataset):
    """
    Lazy-loading dataset for C. elegans embryo sequences.

    Each __getitem__ loads one embryo: iterates over its bursts on disk,
    applies mask + channel expansion + normalization, and pads to max_bursts.

    Args:
        data_dir:   Root directory containing per-embryo subdirectories.
        labels_csv: Path to labels.csv.
        max_bursts: Pad/truncate all sequences to this length (default 180).
        augment:    If True, apply random flips and rotations (training only).
    """

    def __init__(
        self,
        data_dir:   str | Path,
        labels_csv: str | Path,
        max_bursts: int = 180,
        augment:    bool = False,
    ):
        self.data_dir   = Path(data_dir)
        self.max_bursts = max_bursts
        self.augment    = augment

        # Load and validate labels
        self.labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
        required = {"embryo_id", "t_fold_burst", "t_hatch_burst",
                    "hatched_in_window", "n_bursts"}
        missing = required - set(self.labels.columns)
        if missing:
            raise ValueError(f"labels.csv is missing columns: {missing}")

        self.embryo_ids = self.labels["embryo_id"].tolist()

    def __len__(self) -> int:
        return len(self.embryo_ids)

    def __getitem__(self, idx: int) -> dict:
        row        = self.labels.iloc[idx]
        embryo_id  = str(row["embryo_id"])
        n_bursts   = int(row["n_bursts"])
        embryo_dir = self.data_dir / f'embryo_{embryo_id}'

        # ── Load mask ────────────────────────────────────────────────────────
        mask_np = np.load(embryo_dir / "mask.npy")          # [H, W] uint8
        mask    = torch.from_numpy(mask_np).float() # [H, W] in [0,1]
        H, W    = mask.shape

        # ── Load bursts lazily ───────────────────────────────────────────────
        # Pre-allocate padded output tensor [max_bursts, 21, 3, H, W]
        # Padding frames stay as zeros (black / neutral after normalization)
        burst_files = sorted(embryo_dir.glob("burst_*.npy"))[:n_bursts]
        T_frames    = np.load(burst_files[0]).shape[0]  # frames per burst (e.g. 21)

        bursts = torch.zeros(
            self.max_bursts, T_frames, 3, H, W, dtype=torch.float32
        )

        for b_idx, burst_path in enumerate(burst_files):
            # Load single burst: [T, H, W] uint8
            burst_np = np.load(burst_path)                          # [T, H, W]
            burst_t  = torch.from_numpy(burst_np).float() / 255.0  # [T, H, W]

            # Apply mask: broadcast [H, W] → [T, H, W]
            burst_t = burst_t * mask.unsqueeze(0)                   # [T, H, W]

            # Expand grayscale → 3 channels: [T, H, W] → [T, 3, H, W]
            burst_t = burst_t.unsqueeze(1).expand(-1, 3, -1, -1)   # [T, 3, H, W]

            # ImageNet normalization per frame
            burst_t = torch.stack([
                _normalize_imagenet(burst_t[t]) for t in range(T_frames)
            ])                                                       # [T, 3, H, W]

            # Augmentation (training only) — same transform for all T frames
            if self.augment:
                burst_t = _apply_augmentation(burst_t)

            bursts[b_idx] = burst_t

        # ── Labels ───────────────────────────────────────────────────────────
        t_fold_burst      = int(row["t_fold_burst"])
        hatched_in_window = int(row["hatched_in_window"])

        # t_hatch_burst: use -1 as sentinel when not observed
        t_hatch_raw   = row["t_hatch_burst"]
        t_hatch_burst = -1 if pd.isna(t_hatch_raw) else int(t_hatch_raw)

        return {
            "bursts":            bursts,            # [max_bursts, T, 3, H, W]
            "mask":              mask,               # [H, W]
            "t_fold_burst":      t_fold_burst,       # int
            "t_hatch_burst":     t_hatch_burst,      # int or -1
            "hatched_in_window": hatched_in_window,  # 0 or 1
            "n_bursts":          n_bursts,           # true sequence length
            "embryo_id":         embryo_id,          # str
        }


# ---------------------------------------------------------------------------
# Convenience: train / val split at embryo level
# ---------------------------------------------------------------------------

def make_dataloaders(
    data_dir:   str | Path,
    labels_csv: str | Path,
    val_frac:   float = 0.2,
    max_bursts: int   = 180,
    batch_size: int   = 4,
    num_workers: int  = 2,
    seed:       int   = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Split at the embryo level (not frame level) to avoid data leakage.

    Returns:
        (train_loader, val_loader)
    """
    labels   = pd.read_csv(labels_csv, dtype={"embryo_id": str})
    rng      = np.random.default_rng(seed)
    indices  = rng.permutation(len(labels))
    n_val    = max(1, int(len(labels) * val_frac))
    val_idx  = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()

    # Write temporary split CSVs
    tmp_dir = Path(data_dir) / ".splits"
    tmp_dir.mkdir(exist_ok=True)
    labels.iloc[train_idx].to_csv(tmp_dir / "train.csv", index=False)
    labels.iloc[val_idx].to_csv(tmp_dir  / "val.csv",   index=False)

    train_ds = EmbryoDataset(data_dir, tmp_dir / "train.csv",
                             max_bursts=max_bursts, augment=True)
    val_ds   = EmbryoDataset(data_dir, tmp_dir / "val.csv",
                             max_bursts=max_bursts, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    return train_loader, val_loader


