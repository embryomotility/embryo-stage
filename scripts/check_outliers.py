"""
Identify outlier embryos from fold_predictions.csv and display
the burst frames around t_fold_actual and t_fold_predicted
for visual inspection.

Usage:
    python scripts/check_outliers.py \
        --predictions logs/fold_predictions.csv \
        --data_dir data \
        --threshold 10

Output:
    Prints outlier embryo IDs and error details to terminal.
    Displays burst frames in OpenCV window for visual inspection.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DISPLAY_SIZE    = 300     # px per frame
MINUTES_PER_BURST = 5.0


# ---------------------------------------------------------------------------
# Load burst frame
# ---------------------------------------------------------------------------

def load_burst_frame(
    data_dir:  Path,
    embryo_id: str,
    burst_idx: int,
) -> np.ndarray | None:
    """Load first frame of a burst. Returns [H, W] uint8 or None."""
    burst_path = data_dir / embryo_id / f"burst_{burst_idx:03d}.npy"
    if not burst_path.exists():
        return None
    return np.load(burst_path)[0]


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Normalize [H, W] uint8 to display range."""
    f = frame.astype(np.float32)
    f = ((f - f.min()) / (f.max() - f.min() + 1e-6) * 255).astype(np.uint8)
    return cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Display outlier
# ---------------------------------------------------------------------------

def display_outlier(
    data_dir:    Path,
    embryo_id:   str,
    t_actual:    int,
    t_predicted: int,
    error:       int,
):
    """
    Show a side-by-side comparison of actual vs predicted t_fold burst frames.
    Press any key to continue to next outlier, 'q' to quit.
    """
    frame_actual    = load_burst_frame(data_dir, embryo_id, t_actual)
    frame_predicted = load_burst_frame(data_dir, embryo_id, t_predicted)

    h, w = DISPLAY_SIZE, DISPLAY_SIZE
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    left  = cv2.resize(normalize_frame(frame_actual),    (w, h)) if frame_actual    is not None else blank.copy()
    right = cv2.resize(normalize_frame(frame_predicted), (w, h)) if frame_predicted is not None else blank.copy()

    # Labels
    cv2.putText(left,  f"ACTUAL t_fold={t_actual}",
        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(right, f"PREDICTED t_fold={t_predicted}",
        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1)

    # Stack side by side
    panel = np.hstack([left, right])

    # Header bar
    header = np.zeros((50, panel.shape[1], 3), dtype=np.uint8)
    cv2.putText(header,
        f"Embryo: {embryo_id}  |  Error: {error} bursts ({error * MINUTES_PER_BURST:.0f} min)  |  any key: next  q: quit",
        (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    display = np.vstack([header, panel])
    cv2.imshow("Outlier Inspector", display)
    key = cv2.waitKey(0) & 0xFF
    return key != ord('q')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def check_outliers(
    predictions_csv: str | Path,
    data_dir:        str | Path,
    threshold:       int  = 10,
    show_images:     bool = True,
):
    predictions_csv = Path(predictions_csv)
    data_dir        = Path(data_dir)

    df = pd.read_csv(predictions_csv, dtype={"embryo_id": str})

    # Filter to detected embryos with large errors
    outliers = df[
        (df["detected"] == True) &
        (df["error_bursts"] >= threshold)
    ].sort_values("error_bursts", ascending=False)

    undetected = df[df["detected"] == False]

    print(f"\n{'='*60}")
    print(f"Outlier Report (error >= {threshold} bursts / {threshold * MINUTES_PER_BURST:.0f} min)")
    print(f"{'='*60}")
    print(f"Total val embryos:  {len(df)}")
    print(f"Undetected:         {len(undetected)}")
    print(f"Outliers (>={threshold} bursts): {len(outliers)}")

    if len(undetected) > 0:
        print(f"\nUndetected embryos:")
        for _, row in undetected.iterrows():
            print(f"  {row['embryo_id']}  t_fold_actual={row['t_fold_actual']}")

    if len(outliers) > 0:
        print(f"\nOutlier embryos:")
        print(f"  {'embryo_id':<12} {'t_actual':>10} {'t_predicted':>12} {'error_bursts':>13} {'error_min':>10}")
        print(f"  {'-'*12} {'-'*10} {'-'*12} {'-'*13} {'-'*10}")
        for _, row in outliers.iterrows():
            print(f"  {row['embryo_id']:<12} "
                  f"{int(row['t_fold_actual']):>10} "
                  f"{int(row['t_fold_predicted']):>12} "
                  f"{int(row['error_bursts']):>13} "
                  f"{row['error_bursts'] * MINUTES_PER_BURST:>9.0f}m")

    # Visual inspection
    if show_images and len(outliers) > 0:
        print(f"\nOpening visual inspector for {len(outliers)} outliers...")
        print("Press any key to step through, 'q' to quit early.")
        cv2.namedWindow("Outlier Inspector", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Outlier Inspector", DISPLAY_SIZE * 2, DISPLAY_SIZE + 50)

        for _, row in outliers.iterrows():
            should_continue = display_outlier(
                data_dir    = data_dir,
                embryo_id   = str(row["embryo_id"]),
                t_actual    = int(row["t_fold_actual"]),
                t_predicted = int(row["t_fold_predicted"]),
                error       = int(row["error_bursts"]),
            )
            if not should_continue:
                break

        cv2.destroyAllWindows()

    print("\nDone.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect outlier fold predictions")
    parser.add_argument("--predictions", type=str,
                        default="logs/fold_predictions.csv")
    parser.add_argument("--data_dir",    type=str, default="data")
    parser.add_argument("--threshold",   type=int, default=10,
                        help="Error threshold in bursts to flag as outlier")
    parser.add_argument("--no_images",   action="store_true",
                        help="Print only, skip visual inspection")
    args = parser.parse_args()

    check_outliers(
        predictions_csv = args.predictions,
        data_dir        = args.data_dir,
        threshold       = args.threshold,
        show_images     = not args.no_images,
    )
