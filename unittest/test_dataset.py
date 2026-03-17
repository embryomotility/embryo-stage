"""
Unit tests for EmbryoDataset (Module 1).

Run with:
    pytest test/test_dataset.py -v

Requires the mini real dataset at 'data/' with 'data/labels.csv'.
Override paths via environment variables:
    EMBRYO_DATA_DIR=path/to/data
    EMBRYO_LABELS_CSV=path/to/labels.csv
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from embryostage.dataloader import EmbryoDataset, make_dataloaders, _apply_augmentation

# ---------------------------------------------------------------------------
# Config — override via env vars if needed
# ---------------------------------------------------------------------------

DATA_DIR   = Path(os.environ.get("EMBRYO_DATA_DIR",   "data"))
LABELS_CSV = Path(os.environ.get("EMBRYO_LABELS_CSV", "data/labels.csv"))
MAX_BURSTS = 180

IMAGENET_MIN = (0.0   - 0.485) / 0.229  # ≈ -2.118  (black pixel)
IMAGENET_MAX = (1.0   - 0.406) / 0.224  # ≈  2.640  (white pixel)
TOLERANCE    = 1e-3


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dataset_no_aug():
    return EmbryoDataset(DATA_DIR, LABELS_CSV,
                         max_bursts=MAX_BURSTS, augment=False)


@pytest.fixture(scope="module")
def dataset_aug():
    return EmbryoDataset(DATA_DIR, LABELS_CSV,
                         max_bursts=MAX_BURSTS, augment=True)


@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(LABELS_CSV, dtype={"embryo_id": str})


@pytest.fixture(scope="module")
def sample(dataset_no_aug):
    """First embryo, no augmentation."""
    return dataset_no_aug[0]


@pytest.fixture(scope="module")
def all_samples(dataset_no_aug):
    """All embryos loaded — used for dataset-wide assertions."""
    return [dataset_no_aug[i] for i in range(len(dataset_no_aug))]


# ---------------------------------------------------------------------------
# 1. Output shapes
# ---------------------------------------------------------------------------

class TestOutputShapes:

    def test_bursts_shape(self, all_samples):
        for s in all_samples:
            assert s["bursts"].ndim == 5, \
                f"Expected 5D bursts, got {s['bursts'].ndim}D for {s['embryo_id']}"
            B, T, C, H, W = s["bursts"].shape
            assert B == MAX_BURSTS, f"Expected {MAX_BURSTS} bursts, got {B}"
            assert C == 3,          f"Expected 3 channels, got {C}"
            assert H == W == 128,   f"Expected 128x128, got {H}x{W}"

    def test_mask_shape(self, all_samples):
        for s in all_samples:
            assert s["mask"].ndim == 2, \
                f"Expected 2D mask, got {s['mask'].ndim}D for {s['embryo_id']}"
            H, W = s["mask"].shape
            assert H == W == 128, f"Expected 128x128 mask, got {H}x{W}"

    def test_bursts_dtype(self, sample):
        assert sample["bursts"].dtype == torch.float32

    def test_mask_dtype(self, sample):
        assert sample["mask"].dtype == torch.float32


# ---------------------------------------------------------------------------
# 2. Padding
# ---------------------------------------------------------------------------

class TestPadding:

    def test_padding_zero_beyond_n_bursts(self, all_samples):
        """Frames beyond n_bursts must be exactly zero (pre-normalization black)."""
        for s in all_samples:
            n = s["n_bursts"]
            if n < MAX_BURSTS:
                padded_region = s["bursts"][n:]  # [pad_len, T, C, H, W]
                assert padded_region.shape[0] > 0
                assert torch.all(padded_region == 0.0), \
                    f"Non-zero padding found for embryo {s['embryo_id']}"

    def test_real_bursts_not_all_zero(self, all_samples):
        """Real burst frames (within n_bursts) should not be all zero."""
        for s in all_samples:
            n = s["n_bursts"]
            real_region = s["bursts"][:n]
            assert not torch.all(real_region == 0.0), \
                f"Real bursts are all zero for embryo {s['embryo_id']}"

    def test_n_bursts_leq_max_bursts(self, all_samples):
        for s in all_samples:
            assert s["n_bursts"] <= MAX_BURSTS, \
                f"n_bursts {s['n_bursts']} exceeds max_bursts {MAX_BURSTS}"


# ---------------------------------------------------------------------------
# 3. Mask application
# ---------------------------------------------------------------------------

class TestMaskApplication:

    def test_background_pixels_are_normalized_black(self, all_samples):
        """
        Background pixels (mask=0) should be exactly IMAGENET_MIN after
        normalization, since they were zeroed before normalization.
        """
        for s in all_samples:
            mask      = s["mask"]                        # [H, W]
            bg_mask   = (mask == 0.0)                    # [H, W] bool
            n         = s["n_bursts"]
            real      = s["bursts"][:n]                  # [n, T, 3, H, W]

            # Check channel 0 only (all channels identical for grayscale)
            bg_pixels = real[:, :, 0, :, :][:, :, bg_mask]  # [n, T, n_bg]

            assert torch.allclose(
                bg_pixels,
                torch.full_like(bg_pixels, IMAGENET_MIN),
                atol=TOLERANCE
            ), f"Background pixels not at IMAGENET_MIN for {s['embryo_id']}"

    def test_foreground_pixels_vary(self, all_samples):
        """Foreground pixels should span a range, not be constant."""
        for s in all_samples:
            mask    = s["mask"]
            fg_mask = (mask > 0.0)
            n       = s["n_bursts"]
            real    = s["bursts"][:n, :, 0, :, :]  # [n, T, H, W]
            fg_vals = real[:, :, fg_mask]
            assert fg_vals.std() > 0.01, \
                f"Foreground pixels have no variance for {s['embryo_id']}"


# ---------------------------------------------------------------------------
# 4. Normalization range
# ---------------------------------------------------------------------------

class TestNormalizationRange:

    def test_values_within_imagenet_bounds(self, all_samples):
        for s in all_samples:
            n    = s["n_bursts"]
            real = s["bursts"][:n]
            assert real.min().item() >= IMAGENET_MIN - TOLERANCE, \
                f"Values below IMAGENET_MIN for {s['embryo_id']}: {real.min().item()}"
            assert real.max().item() <= IMAGENET_MAX + TOLERANCE, \
                f"Values above IMAGENET_MAX for {s['embryo_id']}: {real.max().item()}"


# ---------------------------------------------------------------------------
# 5. Label integrity
# ---------------------------------------------------------------------------

class TestLabelIntegrity:

    def test_t_fold_within_n_bursts(self, all_samples):
        for s in all_samples:
            assert 0 <= s["t_fold_burst"] < s["n_bursts"], \
                f"t_fold_burst {s['t_fold_burst']} out of range for {s['embryo_id']}"

    def test_t_hatch_after_t_fold_when_observed(self, all_samples):
        for s in all_samples:
            if s["hatched_in_window"] == 1:
                assert s["t_hatch_burst"] > s["t_fold_burst"], \
                    f"t_hatch_burst <= t_fold_burst for {s['embryo_id']}"
                assert s["t_hatch_burst"] < s["n_bursts"], \
                    f"t_hatch_burst out of range for {s['embryo_id']}"

    def test_t_hatch_sentinel_when_not_hatched(self, all_samples):
        for s in all_samples:
            if s["hatched_in_window"] == 0:
                assert s["t_hatch_burst"] == -1, \
                    f"Expected t_hatch_burst=-1 for unhatched {s['embryo_id']}, " \
                    f"got {s['t_hatch_burst']}"

    def test_hatched_in_window_is_binary(self, all_samples):
        for s in all_samples:
            assert s["hatched_in_window"] in (0, 1), \
                f"hatched_in_window is not 0 or 1 for {s['embryo_id']}"

    def test_embryo_id_is_string(self, all_samples):
        for s in all_samples:
            assert isinstance(s["embryo_id"], str), \
                f"embryo_id is not a string: {type(s['embryo_id'])}"


# ---------------------------------------------------------------------------
# 6-7. Augmentation determinism
# ---------------------------------------------------------------------------

class TestAugmentation:

    def test_no_augmentation_is_deterministic(self, dataset_no_aug):
        """Same embryo loaded twice without augmentation must be identical."""
        s1 = dataset_no_aug[0]
        s2 = dataset_no_aug[0]
        assert torch.allclose(s1["bursts"], s2["bursts"]), \
            "Non-augmented loads are not identical"

    def test_augmentation_produces_variation(self, dataset_aug):
        """Same embryo loaded twice with augmentation should differ (probabilistic)."""
        results = [dataset_aug[0]["bursts"] for _ in range(10)]
        n_unique = sum(
            not torch.allclose(results[0], results[i]) for i in range(1, 10)
        )
        assert n_unique >= 5, \
            "Augmentation produced identical results in >50% of loads — likely not working"

    def test_augmentation_preserves_shape(self, dataset_aug):
        """Augmentation must not change tensor shape."""
        s = dataset_aug[0]
        assert s["bursts"].shape == torch.Size([MAX_BURSTS, 21, 3, 128, 128])

    def test_augmentation_consistent_within_burst(self, dataset_aug):
        """
        All frames within a burst must have the same spatial transform applied.
        Direct test: construct a synthetic burst where all T frames are identical,
        apply augmentation, and verify all output frames remain identical.
        """

        # All 21 frames identical — any per-frame difference after aug means
        # different transforms were applied to different frames
        T, C, H, W = 21, 3, 128, 128
        frame      = torch.rand(C, H, W)
        burst      = frame.unsqueeze(0).expand(T, -1, -1, -1).clone()

        # Run 20 times to exercise different random transforms
        for _ in range(20):
            augmented = _apply_augmentation(burst.clone())
            for t in range(1, T):
                assert torch.allclose(augmented[0], augmented[t]), \
                    f"Frame {t} differs from frame 0 — transforms not consistent within burst"


# ---------------------------------------------------------------------------
# 10, 12. Train/val split
# ---------------------------------------------------------------------------

class TestTrainValSplit:

    @pytest.fixture(scope="class")
    def loaders(self):
        return make_dataloaders(
            DATA_DIR, LABELS_CSV,
            val_frac=0.2, batch_size=2, num_workers=0
        )

    def test_no_embryo_in_both_splits(self, loaders):
        train_loader, val_loader = loaders
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        overlap   = train_ids & val_ids
        assert len(overlap) == 0, \
            f"Embryo IDs appear in both train and val: {overlap}"

    def test_union_covers_full_dataset(self, loaders):
        train_loader, val_loader = loaders
        all_labels = pd.read_csv(LABELS_CSV, dtype={"embryo_id": str})
        full_ids  = set(all_labels["embryo_id"].tolist())
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        assert train_ids | val_ids == full_ids, \
            "Train + val does not cover full dataset"

    def test_val_fraction_approximate(self, loaders):
        train_loader, val_loader = loaders
        total   = len(train_loader.dataset) + len(val_loader.dataset)
        val_frac = len(val_loader.dataset) / total
        assert 0.1 <= val_frac <= 0.3, \
            f"Val fraction {val_frac:.2f} is outside expected range [0.1, 0.3]"


# ---------------------------------------------------------------------------
# 11. Batch shapes
# ---------------------------------------------------------------------------

class TestDataLoaderBatch:

    def test_batch_shapes(self):
        train_loader, _ = make_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=2, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["bursts"].shape[0] == 2,         "Batch size mismatch"
        assert batch["bursts"].ndim     == 6,         "Expected 6D batch tensor"
        assert batch["bursts"].shape[2] == 21,        "Expected 21 frames per burst"
        assert batch["bursts"].shape[3] == 3,         "Expected 3 channels"

    def test_batch_size_one(self):
        train_loader, _ = make_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=1, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["bursts"].shape[0] == 1


# ---------------------------------------------------------------------------
# 13. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_non_hatched_embryo_loads(self, dataset_no_aug, labels):
        """Embryos with hatched_in_window=0 must load without error."""
        non_hatched = labels[labels["hatched_in_window"] == 0]
        if non_hatched.empty:
            pytest.skip("No non-hatched embryos in mini dataset")
        idx = labels.index.get_loc(non_hatched.index[0])
        s   = dataset_no_aug[idx]
        assert s["hatched_in_window"] == 0
        assert s["t_hatch_burst"]     == -1
        assert s["bursts"].shape[0]   == MAX_BURSTS

    def test_shortest_sequence_pads_correctly(self, dataset_no_aug, labels):
        """Embryo with minimum n_bursts should pad to max_bursts."""
        min_idx  = labels["n_bursts"].idxmin()
        idx      = labels.index.get_loc(min_idx)
        s        = dataset_no_aug[idx]
        n        = s["n_bursts"]
        assert s["bursts"].shape[0] == MAX_BURSTS
        assert torch.all(s["bursts"][n:] == 0.0), \
            "Padding not zero for shortest sequence embryo"

