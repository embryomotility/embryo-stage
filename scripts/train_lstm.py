"""
Training loop for FoldLSTM.

Trains on pre-computed ResNet18 burst features [n_bursts, 512]
to predict t_fold_burst with confidence.

Usage:
    python scripts/train_lstm.py --config configs/config_full.ini

Outputs:
    checkpoints/lstm_best.pth
    logs/lstm_metrics.csv

Dependencies:
    pip install torch numpy pandas
"""

import argparse
from pathlib import Path

import torch
import numpy as np

from embryostage import PROB_DIM
from embryostage.config_loader import load_config, parse_overrides
from embryostage.dataloader.lstm import make_lstm_dataloaders
from embryostage.models.lstm.model import FoldLSTM, make_lstm_optimizer, predict_t_fold
from embryostage.models.resnet1d.model import FoldResNet1d, make_resnet1d_optimizer
from embryostage.models.lstm.loss import fold_loss, fold_mse_loss
from embryostage.utils.training import EarlyStopping, MetricsLogger


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

MINUTES_PER_BURST = 5.0
FEATURE_DIM       = 512

METRICS_COLUMNS = [
    "epoch", "train_loss", "val_loss",
    "median_error_bursts", "mean_error_bursts",
    "pct_within_2_bursts", "mean_confidence",
]


def compute_val_metrics(
    t_fold_pred:  torch.Tensor,
    t_fold_true:  torch.Tensor,
    confidence:   torch.Tensor,
) -> dict:
    """
    Compute validation metrics from burst-index predictions.

    Args:
        t_fold_pred: [B] int64 — predicted burst index
        t_fold_true: [B] int64 — ground truth burst index
        confidence:  [B] float32 — predicted confidence

    Returns:
        dict of metrics
    """
    errors = (t_fold_pred - t_fold_true).abs().float()  # [B]

    return {
        "median_error_bursts": errors.median().item(),
        "mean_error_bursts":   errors.mean().item(),
        "pct_within_2_bursts": (errors <= 2).float().mean().item() * 100,
        "mean_confidence":     confidence.mean().item(),
    }


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model:     FoldLSTM,
    loader:    torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device:    torch.device,
    loss_fn:   callable,
) -> float:
    """Train for one full epoch. Returns mean train loss."""
    model.train()
    total_loss = 0.0

    for batch in loader:
        features         = batch["features"].to(device)       # [B, max_bursts, 512]
        t_fold_norm_true = batch["t_fold_norm"].to(device)    # [B]
        n_bursts         = batch["n_bursts"].to(device)       # [B]

        optimizer.zero_grad()
        t_fold_norm_pred, confidence = model(features, n_bursts)
        loss = loss_fn(t_fold_norm_pred, confidence, t_fold_norm_true)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model:   FoldLSTM,
    loader:  torch.utils.data.DataLoader,
    device:  torch.device,
    loss_fn: callable,
) -> tuple[float, dict]:
    """
    Validate on full val set.

    Returns:
        (val_loss, metrics_dict)
    """
    model.eval()
    total_loss       = 0.0
    all_t_pred       = []
    all_t_true       = []
    all_confidence   = []

    for batch in loader:
        features         = batch["features"].to(device)
        t_fold_norm_true = batch["t_fold_norm"].to(device)
        t_fold_true      = batch["t_fold_burst"].to(device)  # [B] int64
        n_bursts         = batch["n_bursts"].to(device)

        t_fold_norm_pred, confidence = model(features, n_bursts)
        loss = loss_fn(t_fold_norm_pred, confidence, t_fold_norm_true)
        total_loss += loss.item()

        # Convert to burst indices for metrics
        t_fold_pred, conf = predict_t_fold(t_fold_norm_pred, confidence, n_bursts)

        all_t_pred.append(t_fold_pred.cpu())
        all_t_true.append(t_fold_true.cpu())
        all_confidence.append(conf.cpu())

    val_loss = total_loss / len(loader)
    metrics  = compute_val_metrics(
        torch.cat(all_t_pred),
        torch.cat(all_t_true),
        torch.cat(all_confidence),
    )
    return val_loss, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(cfg: dict, loss_name: str = "mse", model_name: str = "resnet1d"):
    # Device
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

    # Data — resnet1d always uses 512-dim features, not probs
    use_probs = cfg["use_probs"] if model_name == "lstm" else False
    train_loader, val_loader = make_lstm_dataloaders(
        data_dir    = cfg["data_dir"],
        labels_csv  = cfg["labels_csv"],
        val_frac    = cfg["val_frac"],
        batch_size  = cfg["batch_size"],
        num_workers = cfg["num_workers"],
        seed        = cfg["seed"],
        use_probs   = use_probs,
    )
    print(f"Train embryos: {len(train_loader.dataset)} | "
          f"Val embryos: {len(val_loader.dataset)}")

    # Model
    if model_name == "resnet1d":
        kernel_sizes = [int(k) for k in cfg["kernel_sizes"].split(",")]
        model = FoldResNet1d(
            input_dim     = FEATURE_DIM,
            stem_channels = cfg["stem_channels"],
            kernel_sizes  = kernel_sizes,
            dropout       = cfg["dropout"],
        ).to(device)
        optimizer = make_resnet1d_optimizer(
            model,
            lr           = cfg["resnet1d_lr"],
            weight_decay = cfg["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode     = 'min',
            patience = cfg['lr_patience'],
            factor   = cfg['lr_factor'],
        )
    else:
        model = FoldLSTM(
            input_dim   = PROB_DIM if use_probs else FEATURE_DIM,
            hidden_size = cfg["hidden_size"],
            num_layers  = cfg["num_layers"],
            dropout     = cfg["dropout"],
        ).to(device)
        optimizer = make_lstm_optimizer(
            model,
            lr           = cfg["lstm_lr"],
            weight_decay = cfg["weight_decay"],
        )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    checkpoint_path = checkpoint_dir / f"{model_name}_best.pth"
    log_path        = log_dir        / f"{model_name}_metrics.csv"

    stopper = EarlyStopping(
        patience        = cfg["lstm_patience"],
        checkpoint_path = checkpoint_path,
    )
    logger = MetricsLogger(
        path    = log_path,
        columns = METRICS_COLUMNS,
    )

    # Build loss function — uniform signature (pred, conf, true) for clean loop
    if loss_name == "gaussian":
        loss_fn = fold_loss
    else:
        loss_fn = lambda pred, conf, true: fold_mse_loss(pred, true)

    print(f"\n{'='*60}")
    print(f"Training {model_name}  [loss={loss_name}]")
    print(f"{'='*60}")

    for epoch in range(1, cfg["max_epochs"] + 1):
        train_loss        = train_one_epoch(model, train_loader, optimizer, device, loss_fn)
        val_loss, metrics = validate(model, val_loader, device, loss_fn)

        logger.log({
            "epoch":              epoch,
            "train_loss":         f"{train_loss:.6f}",
            "val_loss":           f"{val_loss:.6f}",
            "median_error_bursts": f"{metrics['median_error_bursts']:.2f}",
            "mean_error_bursts":   f"{metrics['mean_error_bursts']:.2f}",
            "pct_within_2_bursts": f"{metrics['pct_within_2_bursts']:.1f}",
            "mean_confidence":     f"{metrics['mean_confidence']:.3f}",
        })

        current_lr = optimizer.param_groups[0]['lr']
        print(
            f"Epoch {epoch:03d} [{loss_name}] | "
            f"train {train_loss:.4f} | "
            f"val {val_loss:.4f} | "
            f"med_err {metrics['median_error_bursts']:.1f} bursts "
            f"({metrics['median_error_bursts'] * MINUTES_PER_BURST:.0f} min) | "
            f"within_2 {metrics['pct_within_2_bursts']:.1f}% | "
            f"conf {metrics['mean_confidence']:.3f} | "
            f"lr {current_lr:.2e}"
        )

        if model_name == "resnet1d":
            scheduler.step(val_loss)

        if stopper.step(val_loss, model):
            print(f"Early stopping at epoch {epoch} "
                  f"(patience={cfg['lstm_patience']})")
            break

    print(f"\nBest val loss: {stopper.best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Metrics:    {log_path}")

    # Load best weights before returning
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FoldLSTM")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to .ini config file")
    parser.add_argument("--loss", type=str, default="mse",
                        choices=["mse", "gaussian"],
                        help="Loss function: mse (default) or gaussian NLL")
    parser.add_argument("--model", type=str, default="resnet1d",
                        choices=["lstm", "resnet1d"],
                        help="Model architecture: resnet1d (default) or lstm")
    args, unknown = parser.parse_known_args()

    overrides = parse_overrides(unknown)
    cfg       = load_config(args.config, overrides=overrides)

    train(cfg, loss_name=args.loss, model_name=args.model)
