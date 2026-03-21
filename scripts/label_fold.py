"""
Interactive OpenCV labeling tool for correcting t_fold_burst labels.

Displays first frame of each burst in sequence. Navigate with
configurable keys (default Vim-style). Set t_fold with 'f'.
Saves progress to labels_corrected.csv after each embryo.

Usage:
    python scripts/label_fold.py --config configs/config_full.ini

    # Resume from a previous session:
    python scripts/label_fold.py --config configs/config_full.ini --resume

Keys (configurable in config [labeler] section):
    h / l   : prev / next burst
    f       : set current burst as t_fold
    j       : accept and move to next embryo
    k       : go back to previous embryo
    s       : skip embryo (keep current label)
    q       : quit and save progress

Output:
    data/labels_corrected.csv

Dependencies:
    pip install opencv-python numpy pandas
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from embryostage.config_loader import load_config, parse_overrides


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_NAME  = "t_fold Labeler"
DISPLAY_SIZE = 400       # px — frame is upscaled for visibility
BAR_HEIGHT   = 40        # px — timeline bar height
INFO_HEIGHT  = 100       # px — info panel height
KEY_HEIGHT   = 60        # px — keymap bar height
PANEL_WIDTH  = 800       # px — total window width
BG_COLOR     = (30, 30, 30)      # dark gray background
FG_COLOR     = (220, 220, 220)   # light gray text
FOLD_COLOR   = (0, 200, 255)     # yellow — current t_fold marker
ORIG_COLOR   = (100, 100, 255)   # red — original t_fold marker
CURSOR_COLOR = (0, 255, 0)       # green — current burst cursor


# ---------------------------------------------------------------------------
# Frame loader
# ---------------------------------------------------------------------------

def load_burst_frame(
    data_dir:  Path,
    embryo_id: str,
    burst_idx: int,
) -> np.ndarray | None:
    """Load first frame of a burst. Returns [H, W] uint8 or None."""
    burst_path = data_dir / f"embryo_{embryo_id}" / f"burst_{burst_idx:03d}.npy"
    if not burst_path.exists():
        return None
    burst = np.load(burst_path)
    return burst[0]


# ---------------------------------------------------------------------------
# Render frame
# ---------------------------------------------------------------------------

def render_window(
    frame:          np.ndarray | None,
    embryo_id:      str,
    embryo_num:     int,
    n_embryos:      int,
    burst_idx:      int,
    n_bursts:       int,
    t_fold_current: int,
    t_fold_original: int,
    keymap:         dict,
) -> np.ndarray:
    """
    Compose the full display window as a numpy image.

    Layout (top to bottom):
        - Info bar
        - Frame display
        - Timeline bar
        - Keymap bar
    """
    total_height = INFO_HEIGHT + DISPLAY_SIZE + BAR_HEIGHT + KEY_HEIGHT
    canvas = np.full((total_height, PANEL_WIDTH, 3), BG_COLOR, dtype=np.uint8)

    # ── Info panel ───────────────────────────────────────────────────────────
    cv2.putText(canvas,
        f"Embryo: {embryo_id}  ({embryo_num}/{n_embryos})",
        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, FG_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas,
        f"Burst: {burst_idx}/{n_bursts - 1}",
        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, FG_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas,
        f"t_fold (current): {t_fold_current}   t_fold (original): {t_fold_original}",
        (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        FOLD_COLOR if t_fold_current != t_fold_original else FG_COLOR,
        1, cv2.LINE_AA)

    # ── Frame display ────────────────────────────────────────────────────────
    frame_top = INFO_HEIGHT
    if frame is not None:
        # Normalize to uint8 for display
        f = frame.astype(np.float32)
        f = ((f - f.min()) / (f.max() - f.min() + 1e-6) * 255).astype(np.uint8)
        f_rgb   = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        f_resized = cv2.resize(f_rgb, (DISPLAY_SIZE, DISPLAY_SIZE),
                               interpolation=cv2.INTER_NEAREST)
        # Center horizontally
        x_offset = (PANEL_WIDTH - DISPLAY_SIZE) // 2
        canvas[frame_top:frame_top + DISPLAY_SIZE,
               x_offset:x_offset + DISPLAY_SIZE] = f_resized
    else:
        cv2.putText(canvas, "MISSING BURST FILE",
            (PANEL_WIDTH // 2 - 100, frame_top + DISPLAY_SIZE // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    # ── Timeline bar ─────────────────────────────────────────────────────────
    bar_top  = frame_top + DISPLAY_SIZE + 5
    bar_left = 20
    bar_right = PANEL_WIDTH - 20
    bar_y    = bar_top + BAR_HEIGHT // 2

    # Background line
    cv2.line(canvas, (bar_left, bar_y), (bar_right, bar_y), (80, 80, 80), 2)

    def burst_to_x(b: int) -> int:
        return int(bar_left + (b / max(n_bursts - 1, 1)) * (bar_right - bar_left))

    # Original t_fold marker — filled circle
    ox = burst_to_x(t_fold_original)
    cv2.circle(canvas, (ox, bar_y), 6, ORIG_COLOR, -1)
    cv2.putText(canvas, "orig",
        (ox - 12, bar_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, ORIG_COLOR, 1)

    # Current t_fold marker — filled circle
    fx = burst_to_x(t_fold_current)
    cv2.circle(canvas, (fx, bar_y), 6, FOLD_COLOR, -1)
    cv2.putText(canvas, "fold",
        (fx - 12, bar_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, FOLD_COLOR, 1)

    # Current burst cursor — triangle above line
    cx = burst_to_x(burst_idx)
    pts = np.array([[cx, bar_y - 12], [cx - 6, bar_y - 2], [cx + 6, bar_y - 2]])
    cv2.fillPoly(canvas, [pts], CURSOR_COLOR)

    # ── Keymap bar ───────────────────────────────────────────────────────────
    key_top = bar_top + BAR_HEIGHT + 5
    cv2.rectangle(canvas, (0, key_top), (PANEL_WIDTH, key_top + KEY_HEIGHT),
                  (50, 50, 50), -1)

    km = keymap
    line1 = (f"[{km['key_prev_burst']}] prev burst   "
             f"[{km['key_next_burst']}] next burst   "
             f"[{km['key_set_fold']}] set t_fold   "
             f"[{km['key_skip_embryo']}] skip")
    line2 = (f"[{km['key_prev_embryo']}] prev embryo   "
             f"[{km['key_next_embryo']}] next embryo   "
             f"[{km['key_quit']}] quit & save")

    cv2.putText(canvas, line1,
        (10, key_top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, FG_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, line2,
        (10, key_top + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, FG_COLOR, 1, cv2.LINE_AA)

    return canvas


# ---------------------------------------------------------------------------
# Main labeler
# ---------------------------------------------------------------------------

def run_labeler(
    cfg:    dict,
    resume: bool = False,
):
    data_dir   = Path(cfg["data_dir"])
    labels_csv = Path(cfg["labels_csv"])
    out_csv    = labels_csv.parent / "labels_corrected.csv"
    #out_csv    = labels_csv

    # Keymap from config
    keymap = {
        "key_prev_burst":  cfg["key_prev_burst"],
        "key_next_burst":  cfg["key_next_burst"],
        "key_set_fold":    cfg["key_set_fold"],
        "key_next_embryo": cfg["key_next_embryo"],
        "key_skip_embryo": cfg["key_skip_embryo"],
        "key_prev_embryo": cfg["key_prev_embryo"],
        "key_quit":        cfg["key_quit"],
    }
    # Map key strings to ASCII ord values for cv2.waitKey
    key_codes = {k: ord(v) for k, v in keymap.items()}

    # Load labels — use corrected CSV if resuming
    if resume and out_csv.exists():
        labels = pd.read_csv(out_csv, dtype={"embryo_id": str})
        print(f"Resuming from {out_csv} ({len(labels)} embryos)")
    else:
        labels = pd.read_csv(labels_csv, dtype={"embryo_id": str})
        print(f"Starting fresh from {labels_csv} ({len(labels)} embryos)")

    # Track original labels for display
    original_t_fold = labels["t_fold_burst"].tolist()

    # Resume position — find first embryo not yet reviewed
    # We track reviewed status via a 'reviewed' column if present
    if "reviewed" not in labels.columns:
        labels["reviewed"] = False

    start_idx = 0
    if resume:
        reviewed = labels["reviewed"].tolist()
        start_idx = next((i for i, r in enumerate(reviewed) if not r), 0)
        print(f"Resuming from embryo index {start_idx}")

    n_embryos = len(labels)
    embryo_idx = start_idx

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_WIDTH,
                     INFO_HEIGHT + DISPLAY_SIZE + BAR_HEIGHT + KEY_HEIGHT)

    while 0 <= embryo_idx < n_embryos:
        row        = labels.iloc[embryo_idx]
        embryo_id  = str(row["embryo_id"])
        n_bursts   = int(row["n_bursts"])
        t_fold_orig = original_t_fold[embryo_idx]
        t_fold_cur  = int(row["t_fold_burst"])
        burst_idx   = t_fold_cur   # start browsing at current t_fold

        # Inner loop — browse bursts for this embryo
        while True:
            burst_idx = max(0, min(burst_idx, n_bursts - 1))
            frame     = load_burst_frame(data_dir, embryo_id, burst_idx)

            canvas = render_window(
                frame          = frame,
                embryo_id      = embryo_id,
                embryo_num     = embryo_idx + 1,
                n_embryos      = n_embryos,
                burst_idx      = burst_idx,
                n_bursts       = n_bursts,
                t_fold_current = t_fold_cur,
                t_fold_original = t_fold_orig,
                keymap         = keymap,
            )
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(0) & 0xFF

            if key == key_codes["key_prev_burst"]:
                burst_idx -= 1

            elif key == key_codes["key_next_burst"]:
                burst_idx += 1

            elif key == key_codes["key_set_fold"]:
                t_fold_cur = burst_idx
                print(f"  [{embryo_id}] t_fold set to burst {t_fold_cur}")

            elif key == key_codes["key_next_embryo"]:
                # Save correction and move forward
                labels.at[embryo_idx, "t_fold_burst"] = t_fold_cur
                labels.at[embryo_idx, "reviewed"]     = True
                labels.to_csv(out_csv, index=False)
                print(f"  [{embryo_id}] saved t_fold={t_fold_cur}  "
                      f"({'changed' if t_fold_cur != t_fold_orig else 'unchanged'})")
                embryo_idx += 1
                break

            elif key == key_codes["key_skip_embryo"]:
                # Keep current label, mark reviewed
                labels.at[embryo_idx, "reviewed"] = True
                labels.to_csv(out_csv, index=False)
                print(f"  [{embryo_id}] skipped (t_fold={t_fold_cur})")
                embryo_idx += 1
                break

            elif key == key_codes["key_prev_embryo"]:
                # Go back — mark current as unreviewed
                labels.at[embryo_idx, "reviewed"] = False
                labels.to_csv(out_csv, index=False)
                embryo_idx = max(0, embryo_idx - 1)
                break

            elif key == key_codes["key_quit"]:
                labels.to_csv(out_csv, index=False)
                print(f"\nProgress saved to {out_csv}")
                print(f"Reviewed {labels['reviewed'].sum()}/{n_embryos} embryos")
                cv2.destroyAllWindows()
                return

    # Finished all embryos
    labels.to_csv(out_csv, index=False)
    print(f"\nAll {n_embryos} embryos reviewed.")
    print(f"Corrected labels saved to {out_csv}")
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Interactive t_fold label correction tool"
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to .ini config file")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous session")
    args, unknown = parser.parse_known_args()

    overrides = parse_overrides(unknown)
    cfg       = load_config(args.config, overrides=overrides)

    run_labeler(cfg=cfg, resume=args.resume)
