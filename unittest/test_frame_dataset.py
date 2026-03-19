"""
Unit tests for FrameDataset (Module 2, Step 1).

Run with:
    pytest unittest/test_frame_dataset.py -v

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
from torch.utils.data import DataLoader

from embryostage import CLASS_NAMES,N_CLASSES
from embryostage.dataloader.frame import (
    FrameDataset,
    make_frame_dataloaders,
    _assign_class,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR   = Path(os.environ.get("EMBRYO_DATA_DIR",   "data"))
LABELS_CSV = Path(os.environ.get("EMBRYO_LABELS_CSV", "data/labels.csv"))

IMAGENET_MIN = (0.0 - 0.485) / 0.229  # ≈ -2.118
IMAGENET_MAX = (1.0 - 0.406) / 0.224  # ≈  2.640
TOLERANCE    = 1e-3


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(LABELS_CSV, dtype={"embryo_id": str})


@pytest.fixture(scope="module")
def dataset_no_aug():
    return FrameDataset(DATA_DIR, LABELS_CSV, augment=False)


@pytest.fixture(scope="module")
def dataset_aug():
    return FrameDataset(DATA_DIR, LABELS_CSV, augment=True)


@pytest.fixture(scope="module")
def sample(dataset_no_aug):
    return dataset_no_aug[0]


# ---------------------------------------------------------------------------
# 1. _assign_class unit tests
# ---------------------------------------------------------------------------

class TestAssignClass:

    def test_pre_fold(self):
        assert _assign_class(0, 10)  == 0
        assert _assign_class(8, 10)  == 0   # burst < t_fold - 1

    def test_fold_window(self):
        assert _assign_class(9,  10) == 1   # t_fold - 1
        assert _assign_class(10, 10) == 1   # t_fold
        assert _assign_class(11, 10) == 1   # t_fold + 1

    def test_post_fold(self):
        assert _assign_class(12, 10) == 2   # burst > t_fold + 1
        assert _assign_class(50, 10) == 2

    def test_fold_at_zero(self):
        """t_fold=0 edge case: no pre-fold bursts possible."""
        assert _assign_class(0, 0) == 1     # t_fold - 1 = -1, so burst 0 is in window
        assert _assign_class(1, 0) == 1
        assert _assign_class(2, 0) == 2

    def test_all_classes_covered(self):
        """Every burst index must map to exactly one of {0, 1, 2}."""
        for t_fold in [5, 10, 50]:
            for b in range(100):
                label = _assign_class(b, t_fold)
                assert label in (0, 1, 2), \
                    f"Unexpected label {label} for burst={b}, t_fold={t_fold}"


# ---------------------------------------------------------------------------
# 2. Output shapes and types
# ---------------------------------------------------------------------------

class TestOutputShapes:

    def test_frame_shape(self, sample):
        assert sample["frame"].shape == torch.Size([3, 128, 128]), \
            f"Unexpected frame shape: {sample['frame'].shape}"

    def test_frame_dtype(self, sample):
        assert sample["frame"].dtype == torch.float32

    def test_label_dtype(self, sample):
        assert sample["label"].dtype == torch.long

    def test_label_is_scalar(self, sample):
        assert sample["label"].ndim == 0

    def test_embryo_id_is_string(self, sample):
        assert isinstance(sample["embryo_id"], str)


# ---------------------------------------------------------------------------
# 3. Normalization range
# ---------------------------------------------------------------------------

class TestNormalizationRange:

    def test_values_within_imagenet_bounds(self, dataset_no_aug):
        # Sample 50 random frames for speed
        indices = np.random.default_rng(0).integers(0, len(dataset_no_aug), 50)
        for idx in indices:
            frame = dataset_no_aug[int(idx)]["frame"]
            assert frame.min().item() >= IMAGENET_MIN - TOLERANCE, \
                f"Frame {idx} below IMAGENET_MIN: {frame.min().item():.4f}"
            assert frame.max().item() <= IMAGENET_MAX + TOLERANCE, \
                f"Frame {idx} above IMAGENET_MAX: {frame.max().item():.4f}"


# ---------------------------------------------------------------------------
# 4. Class label integrity
# ---------------------------------------------------------------------------

class TestClassLabelIntegrity:

    def test_all_labels_valid(self, dataset_no_aug):
        for _, _, _, label in dataset_no_aug._index:
            assert label in (0, 1, 2), f"Invalid label: {label}"

    def test_all_classes_present(self, dataset_no_aug):
        for c in range(N_CLASSES):
            assert dataset_no_aug._n_frames[c] > 0, \
                f"Class {c} ({CLASS_NAMES[c]}) has zero frames"

    def test_n_frames_sums_to_total(self, dataset_no_aug):
        assert sum(dataset_no_aug._n_frames) == len(dataset_no_aug), \
            "Sum of per-class frame counts does not equal total dataset length"

    def test_labels_consistent_with_index(self, dataset_no_aug):
        """Label in __getitem__ matches label stored in _index."""
        for idx in range(min(100, len(dataset_no_aug))):
            _, _, _, expected_label = dataset_no_aug._index[idx]
            sample = dataset_no_aug[idx]
            assert sample["label"].item() == expected_label, \
                f"Label mismatch at index {idx}"


# ---------------------------------------------------------------------------
# 5. Mask application
# ---------------------------------------------------------------------------

class TestMaskApplication:

    def test_background_pixels_are_normalized_black(self, dataset_no_aug):
        """Background pixels (mask=0) must equal IMAGENET_MIN after normalization."""
        embryo_id = dataset_no_aug._index[0][0]
        mask      = dataset_no_aug._masks[embryo_id]   # [H, W]
        bg_mask   = (mask == 0.0)

        # Sample a few frames from this embryo
        embryo_indices = [
            i for i, (eid, _, _, _) in enumerate(dataset_no_aug._index)
            if eid == embryo_id
        ][:10]

        for idx in embryo_indices:
            frame      = dataset_no_aug[idx]["frame"]  # [3, H, W]
            bg_pixels  = frame[0][bg_mask]             # channel 0, background
            assert torch.allclose(
                bg_pixels,
                torch.full_like(bg_pixels, IMAGENET_MIN),
                atol=TOLERANCE,
            ), f"Background pixels not at IMAGENET_MIN at index {idx}"

    def test_foreground_pixels_vary(self, dataset_no_aug):
        """Foreground pixels should have non-trivial variance."""
        embryo_id = dataset_no_aug._index[0][0]
        mask      = dataset_no_aug._masks[embryo_id]
        fg_mask   = (mask > 0.0)

        embryo_indices = [
            i for i, (eid, _, _, _) in enumerate(dataset_no_aug._index)
            if eid == embryo_id
        ][:10]

        for idx in embryo_indices:
            frame     = dataset_no_aug[idx]["frame"]
            fg_pixels = frame[0][fg_mask]
            assert fg_pixels.std().item() > 0.01, \
                f"Foreground pixels have no variance at index {idx}"


# ---------------------------------------------------------------------------
# 6. Class weights
# ---------------------------------------------------------------------------

class TestClassWeights:

    def test_class_weights_shape(self, dataset_no_aug):
        weights = dataset_no_aug.class_weights()
        assert weights.shape == torch.Size([N_CLASSES])

    def test_class_weights_positive(self, dataset_no_aug):
        weights = dataset_no_aug.class_weights()
        assert torch.all(weights > 0), "Class weights must all be positive"

    def test_rare_class_has_higher_weight(self, dataset_no_aug):
        """1.5-fold is the rarest class and must have the highest weight."""
        weights = dataset_no_aug.class_weights()
        assert weights[1] == weights.max(), \
            f"1.5-fold class does not have highest weight: {weights.tolist()}"

    def test_sample_weights_length(self, dataset_no_aug):
        sw = dataset_no_aug.sample_weights()
        assert len(sw) == len(dataset_no_aug), \
            "sample_weights() length does not match dataset length"

    def test_sample_weights_match_class_weights(self, dataset_no_aug):
        """Each sample weight must equal the class weight for its label."""
        cw = dataset_no_aug.class_weights()
        sw = dataset_no_aug.sample_weights()
        for i, (_, _, _, label) in enumerate(dataset_no_aug._index[:100]):
            assert abs(sw[i] - cw[label].item()) < TOLERANCE, \
                f"Sample weight mismatch at index {i}"


# ---------------------------------------------------------------------------
# 7. Augmentation
# ---------------------------------------------------------------------------

class TestAugmentation:

    def test_no_augmentation_is_deterministic(self, dataset_no_aug):
        s1 = dataset_no_aug[0]
        s2 = dataset_no_aug[0]
        assert torch.allclose(s1["frame"], s2["frame"]), \
            "Non-augmented frames are not identical on repeated loads"

    def test_augmentation_produces_variation(self, dataset_aug):
        results  = [dataset_aug[0]["frame"] for _ in range(10)]
        n_unique = sum(
            not torch.allclose(results[0], results[i]) for i in range(1, 10)
        )
        assert n_unique >= 5, \
            "Augmentation produced identical results in >50% of loads"

    def test_augmentation_preserves_shape(self, dataset_aug):
        s = dataset_aug[0]
        assert s["frame"].shape == torch.Size([3, 128, 128])

    def test_augmentation_preserves_label(self, dataset_aug):
        """Augmentation must not change the class label."""
        labels = [dataset_aug[0]["label"].item() for _ in range(10)]
        assert len(set(labels)) == 1, \
            "Label changed across augmented loads of the same sample"


# ---------------------------------------------------------------------------
# 8. Train/val split at embryo level
# ---------------------------------------------------------------------------

class TestTrainValSplit:

    @pytest.fixture(scope="class")
    def loaders(self):
        return make_frame_dataloaders(
            DATA_DIR, LABELS_CSV,
            val_frac=0.2, batch_size=4, num_workers=0
        )

    def test_no_embryo_in_both_splits(self, loaders):
        train_loader, val_loader = loaders
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        overlap   = train_ids & val_ids
        assert len(overlap) == 0, \
            f"Embryo IDs in both train and val: {overlap}"

    def test_union_covers_full_dataset(self, loaders):
        train_loader, val_loader = loaders
        all_ids   = set(pd.read_csv(LABELS_CSV, dtype={"embryo_id": str})["embryo_id"])
        train_ids = set(train_loader.dataset.labels["embryo_id"].tolist())
        val_ids   = set(val_loader.dataset.labels["embryo_id"].tolist())
        assert train_ids | val_ids == all_ids, \
            "Train + val does not cover full dataset"


# ---------------------------------------------------------------------------
# 9. DataLoader batch shapes
# ---------------------------------------------------------------------------

class TestDataLoaderBatch:

    def test_batch_frame_shape(self):
        train_loader, _ = make_frame_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["frame"].shape == torch.Size([4, 3, 128, 128])

    def test_batch_label_shape(self):
        train_loader, _ = make_frame_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        batch = next(iter(train_loader))
        assert batch["label"].shape == torch.Size([4])

    def test_weighted_sampler_balances_classes(self):
        """
        With weighted sampling, all classes should appear across batches.
        Collect labels from 50 batches and verify all 3 classes are present.
        """
        train_loader, _ = make_frame_dataloaders(
            DATA_DIR, LABELS_CSV, batch_size=4, num_workers=0
        )
        seen_labels = set()
        for i, batch in enumerate(train_loader):
            seen_labels.update(batch["label"].tolist())
            if i >= 50:
                break
        assert seen_labels == {0, 1, 2}, \
            f"Not all classes seen in 50 batches: {seen_labels}"

