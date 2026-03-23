"""
Reusable training utilities: early stopping and CSV metrics logging.
"""

import csv
from pathlib import Path

import torch

from embryostage.models.classifier.resnet import ResNet18Classifier


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when val loss stops improving."""

    def __init__(self, patience: int, checkpoint_path: Path):
        self.patience         = patience
        self.checkpoint_path  = checkpoint_path
        self.best_val_loss    = float("inf")
        self.epochs_no_improve = 0

    def step(self, val_loss: float, model: ResNet18Classifier) -> bool:
        """
        Check for improvement. Save model if improved.

        Returns:
            True if training should stop, False otherwise.
        """
        if val_loss < self.best_val_loss:
            self.best_val_loss     = val_loss
            self.epochs_no_improve = 0
            torch.save(model.state_dict(), self.checkpoint_path)
            return False
        else:
            self.epochs_no_improve += 1
            return self.epochs_no_improve >= self.patience


# ---------------------------------------------------------------------------
# CSV logger
# ---------------------------------------------------------------------------

class MetricsLogger:
    """Append per-epoch metrics to a CSV file.

    Args:
        path:    Output CSV file path. Parent directories are created if needed.
        columns: Ordered list of column names written as the CSV header.

    Example::

        logger = MetricsLogger(
            Path("logs/metrics.csv"),
            columns=["epoch", "train_loss", "val_loss", "val_acc"],
        )
        logger.log({"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "val_acc": 0.9})
    """

    def __init__(self, path: Path, columns: list[str]):
        self.path    = path
        self.columns = columns
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    def log(self, row: dict):
        """
        Append one row to the CSV.

        Args:
            row: Mapping of column name → value. Keys must match the columns
                 passed to __init__; values are written in that order.
        """
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row[col] for col in self.columns])
