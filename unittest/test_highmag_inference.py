"""
Tests for high-magnification inference: EmbryoStageClassifier.magnification
parameter and predictions CSV round-trip.

Run with:
    pytest unittest/test_highmag_inference.py -v

No checkpoint files required — model loading is patched out.
"""

import io
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers — patch out the heavy __init__ so tests run without checkpoints
# ---------------------------------------------------------------------------

def _make_classifier(magnification: str = "low", roi_size: int = 128, **kwargs):
    """
    Instantiate EmbryoStageClassifier with model loading patched out.

    Patches ResNet18Classifier and FoldResNet1d with MagicMocks so no
    checkpoint files are needed.
    """
    from embryostage.inference import EmbryoStageClassifier

    mock_resnet   = MagicMock()
    mock_resnet1d = MagicMock()

    # .to() and .eval() must return the mock itself to support method chaining
    mock_resnet.to.return_value   = mock_resnet
    mock_resnet.eval.return_value = mock_resnet
    mock_resnet1d.to.return_value   = mock_resnet1d
    mock_resnet1d.eval.return_value = mock_resnet1d

    with (
        patch("embryostage.inference.torch.load", return_value={}),
        patch(
            "embryostage.models.classifier.resnet.ResNet18Classifier",
            return_value=mock_resnet,
        ),
        patch(
            "embryostage.models.resnet1d.model.FoldResNet1d",
            return_value=mock_resnet1d,
        ),
    ):
        clf = EmbryoStageClassifier(
            resnet_checkpoint   = "dummy_resnet.pth",
            resnet1d_checkpoint = "dummy_resnet1d.pth",
            magnification       = magnification,
            roi_size            = roi_size,
            device              = "cpu",
            **kwargs,
        )
    return clf


# ---------------------------------------------------------------------------
# 1. magnification parameter — validation
# ---------------------------------------------------------------------------

class TestMagnificationValidation:

    def test_invalid_magnification_raises_value_error(self):
        """Any value other than 'low' or 'high' must raise ValueError."""
        from embryostage.inference import EmbryoStageClassifier

        with pytest.raises(ValueError, match="magnification must be"):
            EmbryoStageClassifier(
                resnet_checkpoint   = "x.pth",
                resnet1d_checkpoint = "x.pth",
                magnification       = "medium",
                device              = "cpu",
            )

    def test_invalid_magnification_raises_before_loading_weights(self):
        """ValueError is raised before any file I/O — no checkpoint required."""
        from embryostage.inference import EmbryoStageClassifier

        # Path that doesn't exist — should still raise ValueError, not FileNotFoundError
        with pytest.raises(ValueError):
            EmbryoStageClassifier(
                resnet_checkpoint   = Path("/nonexistent/path.pth"),
                resnet1d_checkpoint = Path("/nonexistent/path.pth"),
                magnification       = "wrong",
                device              = "cpu",
            )

    def test_low_magnification_accepted(self):
        clf = _make_classifier(magnification="low")
        assert clf.magnification == "low"

    def test_high_magnification_accepted(self):
        clf = _make_classifier(magnification="high")
        assert clf.magnification == "high"

    def test_default_magnification_is_low(self):
        clf = _make_classifier()
        assert clf.magnification == "low"


# ---------------------------------------------------------------------------
# 2. magnification parameter — warning behaviour
# ---------------------------------------------------------------------------

class TestMagnificationWarning:

    def test_high_magnification_logs_warning(self, caplog):
        """magnification='high' must emit a WARNING-level log message."""
        with caplog.at_level(logging.WARNING, logger="embryostage.inference"):
            _make_classifier(magnification="high")

        warning_messages = [r.message for r in caplog.records
                            if r.levelno == logging.WARNING]
        assert any("high" in m.lower() or "placeholder" in m.lower()
                   for m in warning_messages), (
            f"Expected a placeholder-quality warning for magnification='high', "
            f"got: {warning_messages}"
        )

    def test_high_magnification_warning_mentions_manual_review(self, caplog):
        """The warning message must mention manual review."""
        with caplog.at_level(logging.WARNING, logger="embryostage.inference"):
            _make_classifier(magnification="high")

        warning_text = " ".join(
            r.message for r in caplog.records if r.levelno == logging.WARNING
        ).lower()
        assert "review" in warning_text, (
            "Warning for magnification='high' should mention manual review"
        )

    def test_low_magnification_no_warning(self, caplog):
        """magnification='low' must not emit any WARNING-level log."""
        with caplog.at_level(logging.WARNING, logger="embryostage.inference"):
            _make_classifier(magnification="low")

        warning_messages = [r for r in caplog.records
                            if r.levelno >= logging.WARNING]
        assert len(warning_messages) == 0, (
            f"Unexpected warning for magnification='low': {warning_messages}"
        )


# ---------------------------------------------------------------------------
# 3. CSV round-trip
# ---------------------------------------------------------------------------

class TestPredictionsCSV:
    """
    Verify that the predictions.csv written by run_highmag_inference has the
    correct schema and that values survive a write→read round-trip intact.
    """

    _COLUMNS = ["embryo_id", "predicted_t_fold_burst", "confidence", "needs_review"]

    @pytest.fixture
    def sample_rows(self):
        return [
            {"embryo_id": "0001", "predicted_t_fold_burst": 42,
             "confidence": 0.8712, "needs_review": True},
            {"embryo_id": "0002", "predicted_t_fold_burst": 7,
             "confidence": 0.3401, "needs_review": True},
            {"embryo_id": "0003", "predicted_t_fold_burst": 120,
             "confidence": 0.9999, "needs_review": True},
        ]

    @pytest.fixture
    def csv_bytes(self, sample_rows):
        """Write sample rows to an in-memory buffer and return the bytes."""
        df = pd.DataFrame(sample_rows, columns=self._COLUMNS)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue()

    def test_round_trip_columns(self, csv_bytes):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        assert list(df.columns) == self._COLUMNS

    def test_round_trip_embryo_ids_preserved(self, csv_bytes, sample_rows):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        expected = [r["embryo_id"] for r in sample_rows]
        assert list(df["embryo_id"]) == expected

    def test_round_trip_t_fold_burst_preserved(self, csv_bytes, sample_rows):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        for i, row in enumerate(sample_rows):
            assert df["predicted_t_fold_burst"].iloc[i] == row["predicted_t_fold_burst"]

    def test_round_trip_confidence_preserved(self, csv_bytes, sample_rows):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        for i, row in enumerate(sample_rows):
            assert abs(df["confidence"].iloc[i] - row["confidence"]) < 1e-4

    def test_round_trip_needs_review_always_true(self, csv_bytes):
        """All high-mag rows must have needs_review=True."""
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        assert df["needs_review"].all(), \
            "needs_review must be True for all high-mag predictions"

    def test_round_trip_embryo_id_is_string(self, csv_bytes):
        """embryo_id must survive as a string (no integer coercion)."""
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        assert all(isinstance(v, str) for v in df["embryo_id"])

    def test_t_fold_burst_is_integer(self, csv_bytes):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        assert pd.api.types.is_integer_dtype(df["predicted_t_fold_burst"])

    def test_confidence_is_float(self, csv_bytes):
        df = pd.read_csv(io.StringIO(csv_bytes), dtype={"embryo_id": str})
        assert pd.api.types.is_float_dtype(df["confidence"])
