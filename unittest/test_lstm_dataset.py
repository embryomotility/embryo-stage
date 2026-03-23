"""
Unit tests for LSTMDataset (Module 3).

Run with:
    pytest unittest/test_lstm_dataset.py -v

Requires the real dataset at 'data/' with 'data/labels.csv'
and pre-computed features.npy files.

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

from embryostage.dataloader.lstm import LSTMDataset, make_lstm_dataloaders

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR   = Path(os.environ.get("EMBRYO_DATA_DIR",   "data"))
LABELS_CSV = Path(os.environ.get("EMBRYO_LABELS_CSV", "data/labels.csv"))
FEATURE_DIM = 512
TOLERANCE   = 1e-5


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(LABELS_CSV, dtype={"embryo_id": str})


@pytest.fixture(scope="module")
def dataset():
    return LSTMDataset(DATA_DIR, LABELS_CSV)


@pytest.fixture(scope="module")
def sample(dataset):
    return dataset[0]


@pytest.fixture(scope="module")
def all_samples(dataset):
    return [dataset[i] for i in range(len(dataset))]


# ---------------------------------------------------------------------------
# 1. Dataset initialization
# ---------------------------------------------------------------------------

class TestInit:

    def test_dataset_length_matches_labels(self, dataset, labels):
        assert len(dataset) == len(labels), \
            f"Dataset length {len(dataset)} != labels length {len(labels)}"

    def test_max_bursts_correct(self, dataset, labels):
        expected = int(labels["n_bursts"].max())
        assert dataset.max_bursts == expected, \
            f"max_bursts {dataset.max_bursts} != expected {expected}"

    def test_max_bursts_positive(self, dataset):
        assert dataset.max_bursts > 0


# ---------------------------------------------------------------------------
# 2. Output shapes and types
# ---------------------------------------------------------------------------

class TestOutputShapes:

    def test_features_shape(self, dataset, sample):
        B, F = sample["features"].shape
        assert B == dataset.max_bursts, \
            f"Expected {dataset.max_bursts} bursts, got {B}"
        assert F == FEATURE_DIM, \
            f"Expected {FEATURE_DIM} features, got {F}"

    def test_features_dtype(self, sample):
        assert sample["features"].dtype == torch.float32

    def test_t_fold_norm_is_scalar(self, sample):
        assert sample["t_fold_norm"].ndim == 0

    def test_t_fold_norm_dtype(self, sample):
        assert sample["t_fold_norm"].dtype == torch.float32

    def test_t_fold_burst_is_scalar(self, sample):
        assert sample["t_fold_burst"].ndim == 0

    def test_t_fold_burst_dtype(self, sample):
        assert sample["t_fold_burst"].dtype == torch.int64

    def test_n_bursts_is_scalar(self, sample):
        assert sample["n_bursts"].ndim == 0

    def test_n_bursts_dtype(self, sample):
        assert sample["n_bursts"].dtype == torch.int64

    def test_embryo_id_is_string(self, sample):
        assert isinstance(sample["embryo_id"], str)


# ---------------------------------------------------------------------------
# 3. Padding
# ---------------------------------------------------------------------------

class TestPadding:

    def test_padded_region_is_zero(self, all_samples):
        for s in all_samples:
            n = s["n_bursts"].item()
            if n < s["features"].shape[0]:
                padded = s["features"][n:]
                assert torch.all(padded == 0.0), \
                    f"Non-zero padding for embryo {s['embryo_id']}"

    def test_real_region_not_all_zero(self, all_samples):
        for s in all_samples:
            n    = s["n_bursts"].item()
            real = s["features"][:n]
            assert not torch.all(real == 0.0), \
                f"Real features are all zero for embryo {s['embryo_id']}"

    def test_n_bursts_leq_max_bursts(self, dataset, all_samples):
        for s in all_samples:
            assert s["n_bursts"].item() <= dataset.max_bursts


# ---------------------------------------------------------------------------
# 4. Label integrity
# ---------------------------------------------------------------------------

class TestLabelIntegrity:

    def test_t_fold_norm_in_range(self, all_samples):
        for s in all_samples:
            norm = s["t_fold_norm"].item()
            assert 0.0 <= norm <= 1.0, \
                f"t_fold_norm {norm} out of [0,1] for {s['embryo_id']}"

    def test_t_fold_norm_matches_burst_over_n(self, all_samples):
        for s in all_samples:
            expected = s["t_fold_burst"].item() / s["n_bursts"].item()
            actual   = s["t_fold_norm"].item()
            assert abs(actual - expected) < TOLERANCE, \
                f"t_fold_norm mismatch for {s['embryo_id']}: " \
                f"expected {expected:.6f}, got {actual:.6f}"

    def test_t_fold_burst_within_n_bursts(self, all_samples):
        for s in all_samples:
            assert 0 <= s["t_fold_burst"].item() < s["n_bursts"].item(), \
                f"t_fold_burst {s['t_fold_burst'].item()} out of range " \
                f"for embryo {s['embryo_id']} (n_bursts={s['n_bursts'].item()})"

    def test_n_bursts_positive(self, all_samples):
        for s in all_samples:
            assert s["n_bursts"].item() > 0, \
                f"n_bursts is 0 for embryo {s['embryo_id']}"


# ---------------------------------------------------------------------------
# 5. Feature values
# ---------------------------------------------------------------------------

class TestFeatureValues:

    def test_features_non_negative(self, all_samples):
        """ResNet18 ReLU output — features should be non-negative."""
        for s in all_samples:
            n    = s["n_bursts"].item()
            real = s["features"][:n]
            assert real.min().item() >= 0.0, \
                f"Negative feature values for {s['embryo_id']}: {real.min().item()}"

    def test_features_finite(self, all_samples):
        for s in all_samples:
            assert torch.all(torch.isfinite(s["features"])), \
                f"Non-finite feature values for {s['embryo_id']}"

    def test_features_vary_across_bursts(self, all_samples):
        """Feature vectors should differ across bursts — not all identical."""
        for s in all_samples[:10]:  # check first 10 for speed
            n    = s["n_bursts"].item()
            real = s["features"][:n]
            if n > 1:
                assert real.std().item() > 1e-6, \
                    f"Features are identical across bursts for {s['embryo_id']}"


# ---------------------------------------------------------------------------
# 6. Train/val split
# ---------------------------------------------------------------------------

class TestTrainValSplit:

    @pytest.fixture(scope="class")
    def loaders(self):
        return make_lstm_dataloaders(
            DATA_DIR, LABELS_CSV,
            val_frac=0.2, batch_size=4, num_workers=0
        )

    def test_no_embryo_in_both_splits(self, loaders):
        train_loader, val_loader = loaders
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        overlap   = train_ids & val_ids
        assert len(overlap) == 0, \
            f"Embryo IDs in both splits: {overlap}"

    def test_union_covers_full_dataset(self, loaders):
        train_loader, val_loader = loaders
        all_ids   = set(pd.read_csv(LABELS_CSV,
                        dtype={"embryo_id": str})["embryo_id"].tolist())
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        assert train_ids | val_ids == all_ids

    def test_val_fraction_approximate(self, loaders):
        train_loader, val_loader = loaders
        total    = len(train_loader.dataset) + len(val_loader.dataset)
        val_frac = len(val_loader.dataset) / total
        assert 0.1 <= val_frac <= 0.3


# ---------------------------------------------------------------------------
# 7. DataLoader batch shapes
# ---------------------------------------------------------------------------

class TestDataLoaderBatch:

    def test_batch_features_shape(self):
        train_loader, _ = make_lstm_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["features"].shape[0] == 4
        assert batch["features"].shape[2] == FEATURE_DIM

    def test_batch_n_bursts_shape(self):
        train_loader, _ = make_lstm_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["n_bursts"].shape == torch.Size([4])

    def test_batch_t_fold_norm_shape(self):
        train_loader, _ = make_lstm_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["t_fold_norm"].shape == torch.Size([4])

    def test_batch_t_fold_norm_in_range(self):
        train_loader, _ = make_lstm_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert torch.all(batch["t_fold_norm"] >= 0.0)
        assert torch.all(batch["t_fold_norm"] <= 1.0)
