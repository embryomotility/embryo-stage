#!/usr/bin/env python3
"""
@name: run_fold_prediction.py
@description: Predicts embryo fold stages from pre-computed burst data using
EmbryoStageClassifier (ResNet18 + FoldResNet1d). Writes fold predictions to
a CSV and a validation image grid to disk.

Modes
-----
run      : Run inference and save predictions + validation image.
validate : Regenerate validation image from saved predictions.

Usage
-----
    python run_fold_prediction.py -m run \\
        -d <data_dir> \\
        --burst_data <burst_data.npy> \\
        --masks <masks.npy> \\
        --resnet_checkpoint <resnet18.pth> \\
        --resnet1d_checkpoint <resnet1d.pth>

    python run_fold_prediction.py -m validate \\
        -d <data_dir> \\
        --burst_data <burst_data.npy>

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import csv
import argparse
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging
import time

import numpy as np
import matplotlib.pyplot as plt

from embryostage import EmbryoStageClassifier
from embryostage import aux


def run(
        data_dir: str,
        burst_data: str,
        masks: str,
        resnet_checkpoint: str,
        resnet1d_checkpoint: str,
        magnification: str = 'low',
        roi_size: int = 128,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run fold-stage inference and save results to disk."""

    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-stage')

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_arr = np.load(burst_data, mmap_mode='r')
    mask_arr = np.load(masks)
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')

    bursts_list = [burst_arr[i] for i in range(burst_arr.shape[0])]
    masks_list = [mask_arr[i] for i in range(mask_arr.shape[0])]

    logger.info('Initializing classifier...')
    t0 = time.perf_counter()
    classifier = EmbryoStageClassifier(
        resnet_checkpoint=resnet_checkpoint,
        resnet1d_checkpoint=resnet1d_checkpoint,
        flag_margin=5,
        device='auto',
        magnification=magnification,
        roi_size=roi_size,
    )
    logger.info(f'Classifier initialized in {time.perf_counter() - t0:.4f} seconds')

    logger.info('Predicting embryo stages...')
    t0 = time.perf_counter()
    results = classifier.predict_batch(bursts_list, masks_list)
    logger.info(f'Predictions performed in {time.perf_counter() - t0:.4f} seconds')

    fold_path = aux.path_fold_stage(data_dir)
    with open(fold_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['embryo_idx', 't_fold_burst', 'flagged_for_qc', 'corr_t_fold_burst'])
        for embryo_idx, result in results.items():
            writer.writerow([embryo_idx, result['t_fold_burst'],
                             result['flagged_for_qc'], result['t_fold_burst']])
    logger.info(f'Saved predicted fold classification to {fold_path}')

    plot_path = aux.path_validation_stage(data_dir)
    saved_paths = _plot_stage_validation(burst_arr, fold_path, plot_path)
    for f in saved_paths:
        logger.info(f'Saved validation to {f}')


def validate(
        data_dir: str,
        burst_data: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Regenerate validation image from saved fold predictions."""

    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-stage')

    burst_arr = np.load(burst_data, mmap_mode='r')
    fold_path = aux.path_fold_stage(data_dir)
    plot_path = aux.path_validation_stage(data_dir)
    saved_paths = _plot_stage_validation(burst_arr, fold_path, plot_path)
    for f in saved_paths:
        logger.info(f'Saved validation to {f}')


def _plot_stage_validation(burst_arr: np.ndarray, fold_path, plot_path) -> list:
    with open(fold_path, newline='') as f:
        rows = list(csv.DictReader(f))

    rows_per_page = 25
    plot_path = Path(plot_path)
    multi_page = len(rows) > rows_per_page
    saved_paths = []

    for page_num, page_start in enumerate(range(0, len(rows), rows_per_page)):
        page = rows[page_start:page_start + rows_per_page]
        fig, axes = plt.subplots(5, 5, figsize=(12, 12))
        axes = axes.flatten()

        for ax in axes:
            ax.axis('off')

        for i, row in enumerate(page):
            embryo_idx = int(row['embryo_idx'])
            burst_idx = int(row['corr_t_fold_burst'])
            qc_flag = row['flagged_for_qc'].strip().lower() == 'true'

            ax = axes[i]
            ax.imshow(burst_arr[embryo_idx, burst_idx, 0, :, :], cmap='gray')
            ax.set_title(f'Embryo {embryo_idx} Burst {burst_idx}', fontsize=10)
            ax.axis('on')
            ax.set_xticks([])
            ax.set_yticks([])

            if qc_flag:
                for spine in ax.spines.values():
                    spine.set_edgecolor('red')
                    spine.set_linewidth(3)

        plt.tight_layout()
        save_path = plot_path.with_stem(f'{plot_path.stem}_{page_num + 1}') if multi_page else plot_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths


if __name__ == '__main__':
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction)
             if not name.startswith('_')}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m', '--mode',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function to call')

    parser.add_argument('-d', '--data_dir',
                        dest='data_dir',
                        required=True,
                        help='Data directory (output CSVs and images written here)')

    parser.add_argument('--burst_data',
                        dest='burst_data',
                        required=True,
                        help='Path to burst data .npy array [N, T, Z, H, W]')

    parser.add_argument('--masks',
                        dest='masks',
                        required=False,
                        default=None,
                        help='Path to masks .npy array [N, H, W] (required for run mode)')

    parser.add_argument('--resnet_checkpoint',
                        dest='resnet_checkpoint',
                        required=False,
                        default=None,
                        help='Path to ResNet18 checkpoint (required for run mode)')

    parser.add_argument('--resnet1d_checkpoint',
                        dest='resnet1d_checkpoint',
                        required=False,
                        default=None,
                        help='Path to FoldResNet1d checkpoint (required for run mode)')

    parser.add_argument('--magnification',
                        dest='magnification',
                        choices=['low', 'high'],
                        default='low',
                        help='Microscope magnification: low (default) or high')

    parser.add_argument('--roi_size',
                        dest='roi_size',
                        type=int,
                        default=128,
                        help='Expected spatial size (H=W) of input ROIs (default: 128)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
