"""
UMAP diagnostic for ResNet18 feature visualization.

Stratified subsampling happens BEFORE feature extraction so only
n_per_class frames per class are passed through the model.
This reduces runtime from hours to seconds.

Usage:
    python scripts/umap_diagnostic.py \
        --config configs/config_full.ini \
        --checkpoint checkpoints/resnet18_stage2_best.pth

    # With overrides:
    python scripts/umap_diagnostic.py \
        --config configs/config_full.ini \
        --checkpoint checkpoints/resnet18_stage2_best.pth \
        --device cuda:1 \
        --samples_per_class 2000

Outputs:
    logs/umap_features.png
    logs/umap_embeddings.npz  (embeddings, labels, embryo_ids)

Dependencies:
    pip install torch torchvision umap-learn matplotlib numpy pandas
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import umap
from torch.utils.data import DataLoader, Subset

from embryostage import CLASS_NAMES, N_CLASSES
from embryostage.config_loader import load_config, parse_overrides
from embryostage.dataloader.frame import FrameDataset
from embryostage.models.classifier.resnet import ResNet18Classifier


# ---------------------------------------------------------------------------
# Stratified subsample indices — runs on dataset index, not features
# ---------------------------------------------------------------------------

def stratified_subsample_indices(
    dataset:     FrameDataset,
    n_per_class: int,
    seed:        int = 42,
) -> np.ndarray:
    """
    Return stratified subsample of flat dataset indices before feature extraction.
    Samples up to n_per_class indices per class from the dataset._index.

    Args:
        dataset:     FrameDataset instance
        n_per_class: Max samples per class
        seed:        Random seed

    Returns:
        [N] array of integer indices into the dataset
    """
    rng          = np.random.default_rng(seed)
    all_indices  = np.arange(len(dataset))
    all_labels   = np.array([label for _, _, _, label in dataset._index])
    selected     = []

    for c in range(N_CLASSES):
        class_idx = all_indices[all_labels == c]
        n_sample  = min(n_per_class, len(class_idx))
        sampled   = rng.choice(class_idx, size=n_sample, replace=False)
        selected.append(sampled)

    return np.concatenate(selected)


# ---------------------------------------------------------------------------
# Feature extraction — runs on a Subset, not full dataset
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model:      ResNet18Classifier,
    dataset:    Subset,
    device:     torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract 512-dim features for all frames in dataset (or Subset).

    Returns:
        features:   [N, 512] float32 numpy array
        labels:     [N] int numpy array
        embryo_ids: [N] str numpy array
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    model.eval()
    all_features   = []
    all_labels     = []
    all_embryo_ids = []

    for batch in loader:
        frames = batch["frame"].to(device)
        feats  = model.get_features(frames).cpu().numpy()
        all_features.append(feats)
        all_labels.extend(batch["label"].numpy().tolist())
        all_embryo_ids.extend(batch["embryo_id"])

    return (
        np.concatenate(all_features, axis=0),
        np.array(all_labels),
        np.array(all_embryo_ids),
    )


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_umap(
    embeddings:   np.ndarray,
    labels:       np.ndarray,
    class_colors: list[str],
    save_path:    Path,
):
    """Scatter plot of UMAP embeddings colored by class label."""
    fig, ax = plt.subplots(figsize=(8, 7))

    for c in range(N_CLASSES):
        mask = (labels == c)
        ax.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c          = class_colors[c],
            label      = CLASS_NAMES[c],
            alpha      = 0.5,
            s          = 8,
            rasterized = True,
        )

    patches = [
        mpatches.Patch(color=class_colors[c], label=CLASS_NAMES[c])
        for c in range(N_CLASSES)
    ]
    ax.legend(handles=patches, fontsize=11, markerscale=2)
    ax.set_title("UMAP of ResNet18 Features", fontsize=14)
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_umap_diagnostic(
    cfg:        dict,
    checkpoint: str | Path,
):
    # Device
    device_str = cfg["device"]
    device     = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available())
        else device_str if device_str != "auto"
        else "cpu"
    )
    print(f"Device: {device}")

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Parse class colors
    class_colors = [c.strip() for c in cfg["class_colors"].split(",")]

    # Load model
    print(f"Loading checkpoint: {checkpoint}")
    model = ResNet18Classifier(n_classes=N_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()

    # Load full dataset — no augmentation
    print("Building dataset...")
    dataset = FrameDataset(cfg["data_dir"], cfg["labels_csv"], augment=False)
    print(f"  Total frames: {len(dataset)}")
    for c, name in CLASS_NAMES.items():
        print(f"    [{c}] {name}: {dataset._n_frames[c]}")

    # Stratified subsample BEFORE feature extraction
    n_per_class = cfg["samples_per_class"]
    print(f"Stratified subsampling to {n_per_class} per class...")
    indices = stratified_subsample_indices(dataset, n_per_class=n_per_class, seed=cfg["seed"])
    subset  = Subset(dataset, indices.tolist())
    print(f"  Subset size: {len(subset)} frames")

    # Extract features from subset only
    print("Extracting features...")
    features, labels, embryo_ids = extract_features(
        model, subset, device, batch_size=cfg["batch_size"]
    )
    print(f"  Features shape: {features.shape}")

    # UMAP
    print("Running UMAP...")
    reducer    = umap.UMAP(n_components=2, random_state=cfg["seed"], verbose=True)
    embeddings = reducer.fit_transform(features)
    print(f"  Embeddings shape: {embeddings.shape}")

    # Save embeddings
    npz_path = log_dir / "umap_embeddings.npz"
    np.savez(
        npz_path,
        embeddings  = embeddings,
        labels      = labels,
        embryo_ids  = embryo_ids,
    )
    print(f"Embeddings saved to: {npz_path}")

    # Plot
    plot_umap(
        embeddings,
        labels,
        class_colors = class_colors,
        save_path    = log_dir / "umap_features.png",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UMAP diagnostic for ResNet18 features"
    )
    parser.add_argument(
        "--config",     type=str, required=True,
        help="Path to .ini config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to trained ResNet18 checkpoint (.pth)"
    )
    args, unknown = parser.parse_known_args()

    overrides = parse_overrides(unknown)
    cfg       = load_config(args.config, overrides=overrides)

    run_umap_diagnostic(cfg=cfg, checkpoint=args.checkpoint)
