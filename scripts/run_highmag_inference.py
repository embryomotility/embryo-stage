"""
Inference script for high-magnification C. elegans embryo data.

Runs the full two-stage pipeline (ResNet18 → FoldResNet1d) on high-mag embryos.
Input ROIs are automatically downsampled to 128×128 via bilinear interpolation
(same path used by EmbryoStageClassifier for any roi_size mismatch).

Predictions are placeholder-quality — the model was trained on low-mag data
and has not been fine-tuned on high-mag data. All results are marked
needs_review=True for downstream manual correction.

Usage:
    python scripts/run_highmag_inference.py \\
        --data-dir data/highmag \\
        --labels-csv data/highmag/labels.csv \\
        --resnet-checkpoint checkpoints/resnet18_stage2_best.pth \\
        --resnet1d-checkpoint checkpoints/resnet1d_best.pth \\
        --out-dir results/highmag \\
        --roi-size 300

Data contract (same as standard pipeline):
    {data_dir}/
        labels.csv                     — embryo_id, n_bursts (t_fold_burst optional)
        embryo_{id}/
            burst_{idx:03d}.npy        — [21, H, W] uint8
            mask.npy                   — [H, W] uint8  (optional; defaults to all-ones)

Outputs:
    {out_dir}/predictions.csv          — embryo_id, predicted_t_fold_burst,
                                         confidence, needs_review
    {out_dir}/plots/embryo_{id}.png    — per-burst class probs + fold prediction

Dependencies:
    pip install torch torchvision numpy pandas matplotlib
"""

import argparse
import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embryostage import CLASS_NAMES
from embryostage.inference import EmbryoStageClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_embryo(
    embryo_id:    str,
    burst_probs:  np.ndarray,   # [n_bursts, 3] float32
    t_fold_burst: int,
    confidence:   float,
    out_path:     Path,
) -> None:
    """
    Save a per-embryo plot of frame-level class probabilities over time with
    the predicted fold burst marked by a vertical line.

    Args:
        embryo_id:    Embryo identifier (used in title).
        burst_probs:  [n_bursts, 3] mean softmax probabilities per burst.
        t_fold_burst: Predicted 1.5-fold burst index.
        confidence:   Predicted confidence (uncalibrated).
        out_path:     File path to save the PNG.
    """
    n_bursts    = burst_probs.shape[0]
    burst_idx   = np.arange(n_bursts)
    colors      = ["steelblue", "darkorange", "seagreen"]

    fig, ax = plt.subplots(figsize=(10, 4))

    for cls_idx, (name, color) in enumerate(zip(CLASS_NAMES.values(), colors)):
        ax.plot(
            burst_idx,
            burst_probs[:, cls_idx],
            label=name,
            color=color,
            linewidth=1.5,
        )

    ax.axvline(
        t_fold_burst,
        color="crimson",
        linewidth=2.0,
        linestyle="--",
        label=f"predicted fold (burst {t_fold_burst}, conf={confidence:.2f})",
    )

    ax.set_xlabel("Burst index")
    ax.set_ylabel("Mean softmax probability")
    ax.set_title(
        f"embryo {embryo_id}  [HIGH-MAG — PLACEHOLDER, NEEDS REVIEW]",
        fontsize=10,
    )
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_inference(
    data_dir:           Path,
    labels_csv:         Path,
    resnet_checkpoint:  Path,
    resnet1d_checkpoint: Path,
    out_dir:            Path,
    roi_size:           int,
    flag_margin:        int,
    device:             str,
) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
    logger.info(f"Found {len(labels)} embryos in {labels_csv}")

    logger.info("Loading EmbryoStageClassifier (magnification='high') ...")
    # EmbryoStageClassifier will log a warning about placeholder quality.
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        clf = EmbryoStageClassifier(
            resnet_checkpoint   = resnet_checkpoint,
            resnet1d_checkpoint = resnet1d_checkpoint,
            flag_margin         = flag_margin,
            roi_size            = roi_size,
            magnification       = "high",
            device              = device,
        )
    logger.info(f"  device: {clf.device}")

    rows = []

    for i, row in labels.iterrows():
        embryo_id  = str(row["embryo_id"])
        n_bursts   = int(row["n_bursts"])
        embryo_dir = data_dir / f"embryo_{embryo_id}"

        # ---- Load bursts ---------------------------------------------------
        bursts_list = []
        for b_idx in range(n_bursts):
            burst_path = embryo_dir / f"burst_{b_idx:03d}.npy"
            if not burst_path.exists():
                logger.warning(
                    f"  [{embryo_id}] burst_{b_idx:03d}.npy missing — "
                    f"substituting zeros"
                )
                # Placeholder: zeros shape inferred from roi_size (pre-resize)
                T = 21
                bursts_list.append(np.zeros((T, roi_size, roi_size), dtype=np.uint8))
            else:
                bursts_list.append(np.load(burst_path))

        bursts = np.stack(bursts_list, axis=0)   # [n_bursts, T, H, W]

        # ---- Load mask (optional) ------------------------------------------
        mask_path = embryo_dir / "mask.npy"
        if mask_path.exists():
            mask = np.load(mask_path)
        else:
            # Default to all-ones mask at the native ROI size
            h = bursts.shape[2]
            w = bursts.shape[3]
            mask = np.ones((h, w), dtype=np.uint8)

        # ---- Inference + per-burst probs -----------------------------------
        try:
            result, burst_probs = clf.predict_embryo_verbose(bursts, mask)
        except Exception as e:
            logger.error(f"  [{embryo_id}] inference failed: {e}")
            continue

        t_fold  = result["t_fold_burst"]
        conf    = result["confidence"]

        rows.append({
            "embryo_id":            embryo_id,
            "predicted_t_fold_burst": t_fold,
            "confidence":           round(float(conf), 4),
            "needs_review":         True,
        })

        # ---- Plot ----------------------------------------------------------
        plot_path = plots_dir / f"embryo_{embryo_id}.png"
        plot_embryo(
            embryo_id    = embryo_id,
            burst_probs  = burst_probs,
            t_fold_burst = t_fold,
            confidence   = conf,
            out_path     = plot_path,
        )

        if (i + 1) % 10 == 0 or (i + 1) == len(labels):
            logger.info(f"  [{i + 1}/{len(labels)}] {embryo_id}: "
                        f"t_fold={t_fold}  conf={conf:.3f}")

    # ---- Save CSV ----------------------------------------------------------
    results_csv = out_dir / "predictions.csv"
    df = pd.DataFrame(rows, columns=[
        "embryo_id", "predicted_t_fold_burst", "confidence", "needs_review"
    ])
    df.to_csv(results_csv, index=False)

    logger.info(f"\nDone. {len(df)} embryos processed.")
    logger.info(f"  Results CSV : {results_csv}")
    logger.info(f"  Plots dir  : {plots_dir}")
    logger.info(
        "  NOTE: All predictions are placeholder-quality (high-mag, not fine-tuned). "
        "Manual review required."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run embryo stage inference on high-magnification data"
    )
    parser.add_argument(
        "--data-dir",        type=Path, required=True,
        help="Root directory containing embryo_{id}/ subdirectories",
    )
    parser.add_argument(
        "--labels-csv",      type=Path, required=True,
        help="CSV with columns: embryo_id, n_bursts",
    )
    parser.add_argument(
        "--resnet-checkpoint", type=Path, required=True,
        help="Path to trained ResNet18 checkpoint (.pth)",
    )
    parser.add_argument(
        "--resnet1d-checkpoint", type=Path, required=True,
        help="Path to trained FoldResNet1d checkpoint (.pth)",
    )
    parser.add_argument(
        "--out-dir",         type=Path, required=True,
        help="Output directory for predictions.csv and plots/",
    )
    parser.add_argument(
        "--roi-size",        type=int, default=300,
        help="Native spatial size (H=W) of high-mag ROIs (default: 300). "
             "Inputs are downsampled to 128×128 internally.",
    )
    parser.add_argument(
        "--flag-margin",     type=int, default=5,
        help="Bursts from boundary to flag for QC (default: 5)",
    )
    parser.add_argument(
        "--device",          type=str, default="auto",
        help="Device: 'auto', 'cpu', or 'cuda' (default: auto)",
    )
    args = parser.parse_args()

    run_inference(
        data_dir            = args.data_dir,
        labels_csv          = args.labels_csv,
        resnet_checkpoint   = args.resnet_checkpoint,
        resnet1d_checkpoint = args.resnet1d_checkpoint,
        out_dir             = args.out_dir,
        roi_size            = args.roi_size,
        flag_margin         = args.flag_margin,
        device              = args.device,
    )
