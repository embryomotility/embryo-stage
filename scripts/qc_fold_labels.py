"""
Visual QC script for 1.5-fold labels.

For each embryo, plots the first frame of the t_fold_burst burst.
Produces one figure per 400 embryos (20x20 grid).

Usage:
    python scripts/qc_fold_labels.py \
        --data_dir data \
        --labels_csv data/labels.csv \
        --out_dir logs/qc_fold

Output:
    logs/qc_fold/qc_fold_page_001.png
    logs/qc_fold/qc_fold_page_002.png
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
# Main
# ---------------------------------------------------------------------------

def run_qc(
    data_dir:   str | Path,
    labels_csv: str | Path,
    out_dir:    str | Path,
):
    data_dir   = Path(data_dir)
    labels_csv = Path(labels_csv)
    out_dir    = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load labels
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
    parser.add_argument("--out_dir",    type=str, default="logs/qc_fold",
                        help="Output directory for QC plots")
    args = parser.parse_args()

    run_qc(
        data_dir   = args.data_dir,
        labels_csv = args.labels_csv,
        out_dir    = args.out_dir,
    )
