"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              

Two-stage training loop for ResNet18Classifier.

Stage 1: frozen backbone, train head only
Stage 2: unfreeze backbone, fine-tune entire network

Usage:
    python train_resnet.py --config config_full.ini

    # With overrides:
    python train_resnet.py --config config_full.ini --device cuda:2 --batch_size 128

Outputs:
    checkpoints/resnet18_stage1_best.pth
    checkpoints/resnet18_stage2_best.pth
    logs/resnet18_stage1_metrics.csv
    logs/resnet18_stage2_metrics.csv

Dependencies:
    pip install torch torchvision numpy pandas
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from embryostage import N_CLASSES
from embryostage.dataloader.frame import make_frame_dataloaders
from embryostage.models.classifier.resnet import ResNet18Classifier, make_optimizer
from embryostage.config_loader import load_config, parse_overrides

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> dict:
    """
    Compute overall and per-class accuracy from logits and labels.

    Args:
        logits: [B, N_CLASSES] float32
        labels: [B] long

    Returns:
        dict with keys: acc, acc_0, acc_1, acc_2
    """
    preds   = logits.argmax(dim=1)
    correct = (preds == labels)

    metrics = {"acc": correct.float().mean().item()}
    for c in range(N_CLASSES):
        mask       = (labels == c)
        class_acc  = correct[mask].float().mean().item() if mask.sum() > 0 else float("nan")
        metrics[f"acc_{c}"] = class_acc

    return metrics


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model:           ResNet18Classifier,
    loader:          DataLoader,
    optimizer:       torch.optim.Optimizer,
    criterion:       nn.Module,
    device:          torch.device,
    steps_per_epoch: int,
) -> float:
    """
    Train for steps_per_epoch batches. Returns mean train loss.
    """
    model.train()
    loader_iter = iter(loader)
    total_loss  = 0.0

    for step in range(steps_per_epoch):
        # Restart iterator if exhausted (can happen with small datasets)
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch       = next(loader_iter)

        frames = batch["frame"].to(device)   # [B, 3, H, W]
        labels = batch["label"].to(device)   # [B]

        optimizer.zero_grad()
        logits = model(frames)               # [B, N_CLASSES]
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / steps_per_epoch


@torch.no_grad()
def validate(
    model:     ResNet18Classifier,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple[float, dict]:
    """
    Validate on full val set. Returns (val_loss, metrics_dict).
    """
    model.eval()
    total_loss   = 0.0
    all_logits   = []
    all_labels   = []

    for batch in loader:
        frames = batch["frame"].to(device)
        labels = batch["label"].to(device)

        logits = model(frames)
        loss   = criterion(logits, labels)

        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    val_loss = total_loss / len(loader)
    metrics  = compute_metrics(
        torch.cat(all_logits),
        torch.cat(all_labels),
    )
    return val_loss, metrics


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
    """Append per-epoch metrics to a CSV file."""

    COLUMNS = [
        "epoch", "train_loss", "val_loss",
        "val_acc",
        "val_acc_prefold", "val_acc_fold", "val_acc_postfold",
    ]

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(self.COLUMNS)

    def log(
        self,
        epoch:      int,
        train_loss: float,
        val_loss:   float,
        metrics:    dict,
    ):
        row = [
            epoch,
            f"{train_loss:.6f}",
            f"{val_loss:.6f}",
            f"{metrics['acc']:.4f}",
            f"{metrics['acc_0']:.4f}",
            f"{metrics['acc_1']:.4f}",
            f"{metrics['acc_2']:.4f}",
        ]
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)


# ---------------------------------------------------------------------------
# Single-stage training run
# ---------------------------------------------------------------------------

def run_stage(
    stage:           int,
    model:           ResNet18Classifier,
    train_loader:    DataLoader,
    val_loader:      DataLoader,
    device:          torch.device,
    max_epochs:      int,
    patience:        int,
    steps_per_epoch: int,
    class_weights:   torch.Tensor,
    checkpoint_dir:  Path,
    log_dir:         Path,
):
    """
    Run one training stage (1 or 2).

    Modifies model in-place. Saves best weights to checkpoint_dir.
    """
    print(f"\n{'='*60}")
    print(f"Stage {stage}: {'frozen backbone' if stage == 1 else 'full fine-tune'}")
    print(f"{'='*60}")

    # Freeze / unfreeze
    if stage == 1:
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")

    optimizer  = make_optimizer(model, stage=stage)
    criterion  = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    checkpoint_path = checkpoint_dir / f"resnet18_stage{stage}_best.pth"
    log_path        = log_dir        / f"resnet18_stage{stage}_metrics.csv"

    stopper = EarlyStopping(patience=patience, checkpoint_path=checkpoint_path)
    logger  = MetricsLogger(log_path)

    for epoch in range(1, max_epochs + 1):
        train_loss          = train_one_epoch(
            model, train_loader, optimizer, criterion, device, steps_per_epoch
        )
        val_loss, metrics   = validate(model, val_loader, criterion, device)
        logger.log(epoch, train_loss, val_loss, metrics)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {train_loss:.4f} | "
            f"val_loss {val_loss:.4f} | "
            f"val_acc {metrics['acc']:.3f} | "
            f"pre {metrics['acc_0']:.3f} | "
            f"fold {metrics['acc_1']:.3f} | "
            f"post {metrics['acc_2']:.3f}"
        )

        if stopper.step(val_loss, model):
            print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    print(f"Best val loss: {stopper.best_val_loss:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    # Load best weights before returning
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))


def train(cfg: dict):
    device_str = cfg["device"]
    device     = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available())
        else device_str if device_str != "auto"
        else "cpu"
    )
    print(f"Device: {device}")

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    log_dir        = Path(cfg["log_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_frame_dataloaders(
        data_dir    = cfg["data_dir"],
        labels_csv  = cfg["labels_csv"],
        val_frac    = cfg["val_frac"],
        batch_size  = cfg["batch_size"],
        num_workers = cfg["num_workers"],
        seed        = cfg["seed"],
    )


    class_weights = train_loader.dataset.class_weights()
    print(f"Class weights: {class_weights.tolist()}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
 
    # Model
    model = ResNet18Classifier(n_classes=N_CLASSES, pretrained=True).to(device)
 
    # Stage 1
    run_stage(
        stage           = 1,
        model           = model,
        train_loader    = train_loader,
        val_loader      = val_loader,
        device          = device,
        max_epochs      = cfg["max_epochs_s1"],
        patience        = cfg["patience"],
        steps_per_epoch = cfg["steps_per_epoch"],
        class_weights   = class_weights,
        checkpoint_dir  = checkpoint_dir,
        log_dir         = log_dir,
    )
 
    # Stage 2
    run_stage(
        stage           = 2,
        model           = model,
        train_loader    = train_loader,
        val_loader      = val_loader,
        device          = device,
        max_epochs      = cfg["max_epochs_s2"],
        patience        = cfg["patience"],
        steps_per_epoch = cfg["steps_per_epoch"],
        class_weights   = class_weights,
        checkpoint_dir  = checkpoint_dir,
        log_dir         = log_dir,
    )
 
    print("\nTraining complete.")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet18 embryo classifier")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to .ini config file")
    args, unknown = parser.parse_known_args()
    overrides     = parse_overrides(unknown)
    cfg           = load_config(args.config, overrides=overrides)
    train(cfg)
