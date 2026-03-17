"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              

FrameDataset for ResNet18 fine-tuning on burst-level class labels.
 
Each __getitem__ returns one frame [3, H, W] and its burst-level class label.
 
Class assignment:
    burst < t_fold - 1                      → 0: pre-fold
    t_fold - 1 <= burst <= t_fold + 1      → 1: 1.5-fold
    burst > t_fold + 1                      → 2: post-fold
 
Data contract:
    data/
      embryo_0001/
        mask.npy           # [H, W] uint8 binary
        burst_000.npy      # [21, H, W] uint8
        ...
    labels.csv             # embryo_id, t_fold_burst, n_bursts
 
Dependencies:
    pip install torch torchvision numpy pandas
"""
 
import random
from pathlib import Path
 
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms.functional as TF
 
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
 
CLASS_NAMES = {0: "pre-fold", 1: "1.5-fold", 2: "post-fold"}
N_CLASSES   = 3
 
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
 
 
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
 
def _normalize_imagenet(frame: torch.Tensor) -> torch.Tensor:
    """Normalize a [3, H, W] float32 tensor in [0,1] to ImageNet stats."""
    return (frame - IMAGENET_MEAN) / IMAGENET_STD
 
 
def _augment_frame(frame: torch.Tensor) -> torch.Tensor:
    """
    Apply random spatial augmentation to a single frame [3, H, W].
    Frames are augmented independently — no burst consistency requirement.
    """
    if random.random() > 0.5:
        frame = TF.hflip(frame)
    if random.random() > 0.5:
        frame = TF.vflip(frame)
    k = random.randint(0, 3)
    if k > 0:
        frame = torch.rot90(frame, k=k, dims=[-2, -1])
    return frame
 
 
def _assign_class(burst_idx: int, t_fold: int) -> int:
    """
    Assign burst-level class label.
 
    Args:
        burst_idx: Index of the burst (0-indexed)
        t_fold:    t_fold_burst from labels.csv
 
    Returns:
        0 (pre-fold), 1 (1.5-fold), or 2 (post-fold)
    """
    if burst_idx < t_fold - 1:
        return 0  # pre-fold
    elif t_fold - 1 <= burst_idx <= t_fold + 1:
        return 1  # 1.5-fold
    else:
        return 2  # post-fold
 
 
# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
 
class FrameDataset(Dataset):
    """
    Frame-level dataset for ResNet18 fine-tuning.
 
    Indexes over all (embryo, burst, frame) triplets, assigning burst-level
    class labels based on position relative to t_fold_burst. All bursts map
    to one of three classes — no frames are excluded.
 
    Args:
        data_dir:   Root directory containing per-embryo subdirectories.
        labels_csv: Path to labels.csv.
        augment:    If True, apply random flips/rotations per frame independently.
    """
 
    def __init__(
        self,
        data_dir:   str | Path,
        labels_csv: str | Path,
        augment:    bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.augment  = augment
 
        # Load and validate labels
        self.labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
        required    = {"embryo_id", "t_fold_burst", "n_bursts"}
        missing     = required - set(self.labels.columns)
        if missing:
            raise ValueError(f"labels.csv missing columns: {missing}")
 
        # Flat index: list of (embryo_id, burst_path, frame_idx, class_label)
        self._index    = []
        self._masks    = {}        # embryo_id → [H, W] float32 tensor (cached)
        self._n_frames = [0, 0, 0] # frame count per class for weighted sampling
 
        self._build_index()
 
    def _build_index(self):
        for _, row in self.labels.iterrows():
            embryo_id  = str(row["embryo_id"])
            t_fold     = int(row["t_fold_burst"])
            n_bursts   = int(row["n_bursts"])
            embryo_dir = self.data_dir / f'embryo_{embryo_id}'
 
            # Load and cache mask — float, not normalized (already 0/1)
            mask_np = np.load(embryo_dir / "mask.npy")
            self._masks[embryo_id] = torch.from_numpy(mask_np).float()
 
            # Enumerate all bursts for this embryo
            burst_files = sorted(embryo_dir.glob("burst_*.npy"))[:n_bursts]
            n_frames    = np.load(burst_files[0]).shape[0]  # frames per burst
 
            for b_idx, burst_path in enumerate(burst_files):
                label = _assign_class(b_idx, t_fold)
                for f_idx in range(n_frames):
                    self._index.append((embryo_id, burst_path, f_idx, label))
                    self._n_frames[label] += 1
 
    def __len__(self) -> int:
        return len(self._index)
 
    def __getitem__(self, idx: int) -> dict:
        embryo_id, burst_path, f_idx, label = self._index[idx]
 
        # Load single burst, extract one frame
        burst_np = np.load(burst_path)                          # [T, H, W] uint8
        frame_np = burst_np[f_idx]                              # [H, W] uint8
 
        # Convert to float, scale to [0, 1]
        frame = torch.from_numpy(frame_np).float() / 255.0     # [H, W]
 
        # Apply mask
        frame = frame * self._masks[embryo_id]                  # [H, W]
 
        # Expand grayscale → 3 channels
        frame = frame.unsqueeze(0).expand(3, -1, -1).clone()   # [3, H, W]
 
        # ImageNet normalization
        frame = _normalize_imagenet(frame)                      # [3, H, W]
 
        # Augmentation (training only)
        if self.augment:
            frame = _augment_frame(frame)
 
        return {
            "frame":     frame,                                 # [3, H, W] float32
            "label":     torch.tensor(label, dtype=torch.long),
            "embryo_id": embryo_id,
        }
 
    def class_weights(self) -> torch.Tensor:
        """
        Inverse frequency class weights for weighted loss or sampler.
        Returns weight tensor of shape [N_CLASSES].
        """
        counts = torch.tensor(self._n_frames, dtype=torch.float32)
        return counts.sum() / (N_CLASSES * counts)
 
    def sample_weights(self) -> list[float]:
        """
        Per-sample weights for WeightedRandomSampler.
        Each sample receives the weight of its class.
        """
        cw = self.class_weights()
        return [cw[label].item() for _, _, _, label in self._index]
 
 
# ---------------------------------------------------------------------------
# Convenience: train / val DataLoaders
# ---------------------------------------------------------------------------
 
def make_frame_dataloaders(
    data_dir:    str | Path,
    labels_csv:  str | Path,
    val_frac:    float = 0.2,
    batch_size:  int   = 32,
    num_workers: int   = 2,
    seed:        int   = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Split at embryo level, return weighted train loader and standard val loader.
 
    Returns:
        (train_loader, val_loader)
    """
    labels    = pd.read_csv(labels_csv, dtype={"embryo_id": str})
    rng       = np.random.default_rng(seed)
    indices   = rng.permutation(len(labels))
    n_val     = max(1, int(len(labels) * val_frac))
    val_idx   = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()
 
    # Write temporary split CSVs
    tmp_dir = Path(data_dir) / ".splits"
    tmp_dir.mkdir(exist_ok=True)
    labels.iloc[train_idx].to_csv(tmp_dir / "frame_train.csv", index=False)
    labels.iloc[val_idx].to_csv(tmp_dir   / "frame_val.csv",   index=False)
 
    train_ds = FrameDataset(data_dir, tmp_dir / "frame_train.csv", augment=True)
    val_ds   = FrameDataset(data_dir, tmp_dir / "frame_val.csv",   augment=False)
 
    # Weighted sampler for training — balances class frequency per batch
    sampler = WeightedRandomSampler(
        weights     = train_ds.sample_weights(),
        num_samples = len(train_ds),
        replacement = True,
    )
 
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
 
    return train_loader, val_loader
 

