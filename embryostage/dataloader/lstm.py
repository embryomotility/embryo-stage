"""
LSTMDataset for loading pre-computed ResNet18 burst features or softmax probs.

Loads features.npy [n_bursts, 512] or probs.npy [n_bursts, 3] per embryo
and returns padded sequences for LSTM training.

Data contract:
    data/
      embryo_0001/
        features.npy   # [n_bursts, 512] float32
        probs.npy      # [n_bursts, 3]   float32
      ...
    labels.csv         # embryo_id, t_fold_burst, n_bursts

Usage:
    from embryostage.dataloader.lstm import LSTMDataset, make_lstm_dataloaders

    ds = LSTMDataset('data', 'data/labels.csv')               # 512-dim features
    ds = LSTMDataset('data', 'data/labels.csv', use_probs=True)  # 3-dim probs
    train_loader, val_loader = make_lstm_dataloaders('data', 'data/labels.csv')
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LSTMDataset(Dataset):
    """
    Dataset for LSTM training on pre-computed burst features or softmax probs.

    Loads features.npy (512-dim) or probs.npy (3-dim) per embryo, pads to
    max_bursts, and returns normalized t_fold target.

    Args:
        data_dir:   Root directory containing per-embryo subdirectories.
        labels_csv: Path to labels.csv.
        use_probs:  If True, load probs.npy [n_bursts, 3] instead of
                    features.npy [n_bursts, 512].
    """

    def __init__(
        self,
        data_dir:   str | Path,
        labels_csv: str | Path,
        use_probs:  bool = False,
    ):
        self.data_dir  = Path(data_dir)
        self.use_probs = use_probs

        # Load and validate labels
        self.labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
        required    = {"embryo_id", "t_fold_burst", "n_bursts"}
        missing     = required - set(self.labels.columns)
        if missing:
            raise ValueError(f"labels.csv missing columns: {missing}")

        # Compute max_bursts from data — always correct, no config mismatch
        self.max_bursts = int(self.labels["n_bursts"].max())

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        row        = self.labels.iloc[idx]
        embryo_id  = str(row["embryo_id"])
        t_fold     = int(row["t_fold_burst"])
        n_bursts   = int(row["n_bursts"])

        # Load pre-computed features or softmax probabilities
        filename    = "probs.npy" if self.use_probs else "features.npy"
        feat_path   = self.data_dir / f"embryo_{embryo_id}" / filename
        features_np = np.load(feat_path)               # [n_bursts, 512] or [n_bursts, 3]

        # Pad to max_bursts
        feat_dim  = features_np.shape[1]
        padded    = np.zeros((self.max_bursts, feat_dim), dtype=np.float32)
        padded[:n_bursts] = features_np[:n_bursts]

        # Normalize t_fold target to [0, 1]
        t_fold_norm = t_fold / n_bursts

        return {
            "features":     torch.from_numpy(padded),              # [max_bursts, 512]
            "t_fold_norm":  torch.tensor(t_fold_norm, dtype=torch.float32),
            "t_fold_burst": torch.tensor(t_fold,      dtype=torch.int64),
            "n_bursts":     torch.tensor(n_bursts,    dtype=torch.int64),
            "embryo_id":    embryo_id,
        }


# ---------------------------------------------------------------------------
# Convenience: train / val DataLoaders
# ---------------------------------------------------------------------------

def make_lstm_dataloaders(
    data_dir:    str | Path,
    labels_csv:  str | Path,
    val_frac:    float = 0.2,
    batch_size:  int   = 32,
    num_workers: int   = 2,
    seed:        int   = 42,
    use_probs:   bool  = False,
) -> tuple[DataLoader, DataLoader]:
    """
    Split at embryo level and return train/val DataLoaders.

    Uses same seed as ResNet split for consistency.

    Returns:
        (train_loader, val_loader)
    """
    labels    = pd.read_csv(labels_csv, dtype={"embryo_id": str})
    rng       = np.random.default_rng(seed)
    indices   = rng.permutation(len(labels))
    n_val     = max(1, int(len(labels) * val_frac))
    val_idx   = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()

    # Write split CSVs — reuse existing .splits dir
    tmp_dir = Path(data_dir) / ".splits"
    tmp_dir.mkdir(exist_ok=True)
    labels.iloc[train_idx].to_csv(tmp_dir / "lstm_train.csv", index=False)
    labels.iloc[val_idx].to_csv(tmp_dir   / "lstm_val.csv",   index=False)

    train_ds = LSTMDataset(data_dir, tmp_dir / "lstm_train.csv", use_probs=use_probs)
    val_ds   = LSTMDataset(data_dir, tmp_dir / "lstm_val.csv",   use_probs=use_probs)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    data_dir   = sys.argv[1] if len(sys.argv) > 1 else "data"
    labels_csv = sys.argv[2] if len(sys.argv) > 2 else "data/labels.csv"

    for use_probs, feat_dim, label in [(False, 512, "features"), (True, 3, "probs")]:
        print(f"\n{'='*50}")
        print(f"Mode: use_probs={use_probs}  (feat_dim={feat_dim})")
        print(f"{'='*50}")

        ds = LSTMDataset(data_dir, labels_csv, use_probs=use_probs)
        print(f"  Embryos:    {len(ds)}")
        print(f"  max_bursts: {ds.max_bursts}")

        sample = ds[0]
        assert sample['features'].shape == (ds.max_bursts, feat_dim), \
            f"Expected ({ds.max_bursts}, {feat_dim}), got {sample['features'].shape}"
        assert sample['features'].dtype == torch.float32
        print(f"  features shape: {sample['features'].shape}  ✓")

        # Verify padding
        n             = sample['n_bursts'].item()
        padded_region = sample['features'][n:]
        assert (padded_region == 0).all(), "Padded region is not all zeros"
        print(f"  padding:        all-zero beyond n_bursts={n}  ✓")

        # Verify t_fold_norm
        t_fold        = sample['t_fold_burst'].item()
        n_bursts      = sample['n_bursts'].item()
        expected_norm = t_fold / n_bursts
        actual_norm   = sample['t_fold_norm'].item()
        assert abs(actual_norm - expected_norm) < 1e-5, \
            f"t_fold_norm mismatch: expected {expected_norm:.6f}, got {actual_norm:.6f}"
        print(f"  t_fold_norm:    {actual_norm:.4f}  ✓")

        # Verify DataLoader batch shapes
        train_loader, val_loader = make_lstm_dataloaders(
            data_dir, labels_csv, batch_size=4, num_workers=0, use_probs=use_probs
        )
        batch = next(iter(train_loader))
        assert batch['features'].shape == (4, ds.max_bursts, feat_dim), \
            f"Batch features shape wrong: {batch['features'].shape}"
        print(f"  batch shape:    {batch['features'].shape}  ✓")
        print(f"  train batches:  {len(train_loader)}")
        print(f"  val batches:    {len(val_loader)}")

    print("\nSmoke test passed.")
