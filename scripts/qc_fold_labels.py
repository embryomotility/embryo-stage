"""
Visual QC script for 1.5-fold labels.

For each embryo, plots the first frame of the t_fold_burst burst.
Produces one figure per 400 embryos (20x20 grid).

Usage:
    python scripts/qc_fold_labels.py \
        --data_dir data \
        --labels_csv data/labels.csv \
        --out_dir logs/qc_fold

    # Outlier mode: compare actual vs predicted fold bursts
    python scripts/qc_fold_labels.py \
        --data_dir data \
        --labels_csv data/labels.csv \
        --out_dir logs/qc_fold \
        --predictions logs/fold_predictions.csv \
        --threshold 10

Output (normal mode):
    logs/qc_fold/qc_fold_page_001.png
    ...

Output (outlier mode):
    logs/qc_fold/qc_outliers_page_001.png
    ...
"""

import argparse
from pathlib import Path
from math import ceil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRID_ROWS  = 20
GRID_COLS  = 20
PER_PAGE   = GRID_ROWS * GRID_COLS   # 400 embryos per figure


# ---------------------------------------------------------------------------
# Load one frame
# ---------------------------------------------------------------------------

def load_fold_frame(
    data_dir:  Path,
    embryo_id: str,
    t_fold:    int,
) -> np.ndarray | None:
    """
    Load first frame of t_fold_burst for a given embryo.

    Returns [H, W] uint8 array, or None if file not found.
    """
    burst_path = data_dir / f"embryo_{embryo_id}" / f"burst_{t_fold:03d}.npy"
    if not burst_path.exists():
        print(f"  WARNING: {burst_path} not found")
        return None
    burst = np.load(burst_path)   # [T, H, W]
    return burst[0]               # first frame [H, W]


# ---------------------------------------------------------------------------
# Plot one page
# ---------------------------------------------------------------------------

def plot_page(
    frames:     list[tuple[str, np.ndarray | None]],
    page_num:   int,
    out_dir:    Path,
):
    """
    Plot a 20x20 grid of frames. Each cell labeled with embryo_id.

    Args:
        frames:   List of (embryo_id, frame_array) — up to PER_PAGE items
        page_num: Page number for filename
        out_dir:  Output directory
    """
    fig, axes = plt.subplots(
        GRID_ROWS, GRID_COLS,
        figsize = (GRID_COLS * 1.5, GRID_ROWS * 1.5),
    )
    axes_flat = axes.flatten()

    for ax_idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if ax_idx >= len(frames):
            continue

        embryo_id, frame = frames[ax_idx]

        if frame is None:
            ax.set_title(f"{embryo_id}\nMISSING", fontsize=5, color="red")
            continue

        ax.imshow(frame, cmap="gray", interpolation="nearest")
        ax.set_title(embryo_id, fontsize=5, pad=2)

    plt.suptitle(
        f"1.5-fold QC — page {page_num}  "
        f"(embryos {(page_num-1)*PER_PAGE + 1}–{min(page_num*PER_PAGE, (page_num-1)*PER_PAGE + len(frames))})",
        fontsize=10, y=1.001,
    )
    plt.tight_layout()

    out_path = out_dir / f"qc_fold_page_{page_num:03d}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Outlier mode: plot actual vs predicted side-by-side
# ---------------------------------------------------------------------------

# Outlier grid is smaller — each cell holds two sub-images
OUTLIER_GRID_ROWS = 5
OUTLIER_GRID_COLS = 4
OUTLIER_PER_PAGE  = OUTLIER_GRID_ROWS * OUTLIER_GRID_COLS   # 20 outliers per figure


def plot_outlier_page(
    outliers:  list[dict],
    page_num:  int,
    data_dir:  Path,
    out_dir:   Path,
):
    """
    Plot a grid of outlier embryos. Each cell shows two side-by-side frames:
      left  — first frame of t_fold_actual burst, labeled "actual=N"
      right — first frame of t_fold_predicted burst, labeled "predicted=N"
               (or "UNDETECTED" when detected==False)

    Cell title: embryo_id | error=N bursts

    Args:
        outliers:  List of dicts with keys: embryo_id, t_fold_actual,
                   t_fold_predicted, error_bursts, detected
        page_num:  Page number for filename
        data_dir:  Root data directory
        out_dir:   Output directory
    """
    # Each grid cell = 2 sub-axes side-by-side, so total cols = OUTLIER_GRID_COLS * 2
    n_subcols = OUTLIER_GRID_COLS * 2
    fig, axes = plt.subplots(
        OUTLIER_GRID_ROWS, n_subcols,
        figsize=(n_subcols * 1.8, OUTLIER_GRID_ROWS * 2.2),
        gridspec_kw={"wspace": 0.05, "hspace": 0.5},
    )
    # Ensure axes is always 2D
    if OUTLIER_GRID_ROWS == 1:
        axes = axes[np.newaxis, :]

    for cell_idx, row_data in enumerate(outliers):
        grid_row = cell_idx // OUTLIER_GRID_COLS
        grid_col = cell_idx %  OUTLIER_GRID_COLS
        ax_left  = axes[grid_row, grid_col * 2]
        ax_right = axes[grid_row, grid_col * 2 + 1]

        embryo_id      = str(row_data["embryo_id"])
        t_actual       = int(row_data["t_fold_actual"])
        t_predicted    = int(row_data["t_fold_predicted"])
        error_bursts   = row_data["error_bursts"]
        detected       = bool(row_data["detected"])

        frame_actual    = load_fold_frame(data_dir, embryo_id, t_actual)
        frame_predicted = load_fold_frame(data_dir, embryo_id, t_predicted) if detected else None

        # Left: actual
        ax_left.axis("off")
        if frame_actual is not None:
            ax_left.imshow(frame_actual, cmap="gray", interpolation="nearest")
        else:
            ax_left.set_facecolor("black")
        error_label = "undetected" if not detected else f"error={error_bursts} bursts"
        ax_left.set_title(
            f"{embryo_id} | {error_label}\nactual={t_actual}",
            fontsize=5, pad=2,
        )

        # Right: predicted (or UNDETECTED)
        ax_right.axis("off")
        if not detected:
            ax_right.set_facecolor("black")
            ax_right.set_title("UNDETECTED", fontsize=5, pad=2, color="red")
        elif frame_predicted is not None:
            ax_right.imshow(frame_predicted, cmap="gray", interpolation="nearest")
            ax_right.set_title(f"predicted={t_predicted}", fontsize=5, pad=2)
        else:
            ax_right.set_facecolor("black")
            ax_right.set_title(f"predicted={t_predicted}\nMISSING", fontsize=5, pad=2, color="red")

    # Turn off unused axes
    for cell_idx in range(len(outliers), OUTLIER_PER_PAGE):
        grid_row = cell_idx // OUTLIER_GRID_COLS
        grid_col = cell_idx %  OUTLIER_GRID_COLS
        axes[grid_row, grid_col * 2].axis("off")
        axes[grid_row, grid_col * 2 + 1].axis("off")

    start_idx = (page_num - 1) * OUTLIER_PER_PAGE + 1
    end_idx   = start_idx + len(outliers) - 1
    plt.suptitle(
        f"Fold prediction outliers — page {page_num}  (embryos {start_idx}–{end_idx})",
        fontsize=10, y=1.002,
    )

    out_path = out_dir / f"qc_outliers_page_{page_num:03d}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_qc(
    data_dir:    str | Path,
    labels_csv:  str | Path,
    out_dir:     str | Path,
    predictions: str | Path | None = None,
    threshold:   int = 10,
):
    data_dir   = Path(data_dir)
    labels_csv = Path(labels_csv)
    out_dir    = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Outlier mode
    # ------------------------------------------------------------------
    if predictions is not None:
        predictions = Path(predictions)
        preds = pd.read_csv(predictions, dtype={"embryo_id": str})
        print(f"Loaded {len(preds)} predictions from {predictions}")

        outliers = preds[
            (preds["error_bursts"] >= threshold) | (preds["detected"] == False)
        ].reset_index(drop=True)
        print(f"Found {len(outliers)} outlier(s) "
              f"(error_bursts >= {threshold} or undetected)")

        if len(outliers) == 0:
            print("No outliers to plot.")
            return

        n_pages = ceil(len(outliers) / OUTLIER_PER_PAGE)
        print(f"Generating {n_pages} outlier page(s) "
              f"({OUTLIER_GRID_ROWS}x{OUTLIER_GRID_COLS} grid, 2 images per cell)...")

        for page in range(n_pages):
            start = page * OUTLIER_PER_PAGE
            end   = min(start + OUTLIER_PER_PAGE, len(outliers))
            batch = outliers.iloc[start:end].to_dict("records")
            plot_outlier_page(batch, page_num=page + 1,
                              data_dir=data_dir, out_dir=out_dir)

        print(f"\nDone. {n_pages} outlier QC page(s) saved to '{out_dir}'")
        return

    # ------------------------------------------------------------------
    # Normal mode
    # ------------------------------------------------------------------
    labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
    print(f"Loaded {len(labels)} embryos from {labels_csv}")

    n_pages = ceil(len(labels) / PER_PAGE)
    print(f"Generating {n_pages} page(s) of {GRID_ROWS}x{GRID_COLS} grids...")

    for page in range(n_pages):
        start = page * PER_PAGE
        end   = min(start + PER_PAGE, len(labels))
        batch = labels.iloc[start:end]

        frames = []
        for _, row in batch.iterrows():
            embryo_id = str(row["embryo_id"])
            t_fold    = int(row["t_fold_burst"])
            frame     = load_fold_frame(data_dir, embryo_id, t_fold)
            frames.append((embryo_id, frame))

        plot_page(frames, page_num=page + 1, out_dir=out_dir)

    print(f"\nDone. {n_pages} QC page(s) saved to '{out_dir}'")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visual QC of 1.5-fold labels"
    )
    parser.add_argument("--data_dir",   type=str, required=True,
                        help="Root data directory")
    parser.add_argument("--labels_csv", type=str, required=True,
                        help="Path to labels.csv")
    parser.add_argument("--out_dir",     type=str, default="logs/qc_fold",
                        help="Output directory for QC plots")
    parser.add_argument("--predictions", type=str, default=None,
                        help="Path to fold_predictions.csv; enables outlier mode")
    parser.add_argument("--threshold",   type=int, default=10,
                        help="Minimum error_bursts to count as outlier (default: 10)")
    args = parser.parse_args()

    run_qc(
        data_dir    = args.data_dir,
        labels_csv  = args.labels_csv,
        out_dir     = args.out_dir,
        predictions = args.predictions,
        threshold   = args.threshold,
    )
