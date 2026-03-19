"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              

UMAP diagnostic for ResNet18 feature visualization.

Extracts features from trained ResNet18, runs UMAP, and saves
a scatter plot colored by class label.

Usage:
    python umap_diagnostic.py --data_dir data --labels_csv data/labels.csv \
        --checkpoint checkpoints/resnet18_stage2_best.pth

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
 
from embryostage import CLASS_NAMES,N_CLASSES
from embryostage.config_loader import load_config, parse_overrides
from embryostage.dataloader.frame import FrameDataset
from embryostage.models.classifier.resnet import ResNet18Classifier
 
 
# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
 
@torch.no_grad()
def extract_features(
    model:      ResNet18Classifier,
    dataset:    FrameDataset,
    device:     torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract 512-dim features for all frames in dataset.
 
    Returns:
        features:   [N, 512] float32 numpy array
        labels:     [N] int numpy array
        embryo_ids: [N] str numpy array
    """
    from torch.utils.data import DataLoader
 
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
# Stratified subsample
# ---------------------------------------------------------------------------
 
def stratified_subsample(
    features:    np.ndarray,
    labels:      np.ndarray,
    embryo_ids:  np.ndarray,
    n_per_class: int,
    seed:        int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample up to n_per_class samples per class, stratified."""
    rng     = np.random.default_rng(seed)
    indices = []
    for c in range(N_CLASSES):
        class_idx = np.where(labels == c)[0]
        n_sample  = min(n_per_class, len(class_idx))
        sampled   = rng.choice(class_idx, size=n_sample, replace=False)
        indices.append(sampled)
    indices = np.concatenate(indices)
    return features[indices], labels[indices], embryo_ids[indices]
 
 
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
 
    # Load full dataset — no augmentation, all embryos
    print("Building dataset...")
    dataset = FrameDataset(cfg["data_dir"], cfg["labels_csv"], augment=False)
    print(f"  Total frames: {len(dataset)}")
    for c, name in CLASS_NAMES.items():
        print(f"    [{c}] {name}: {dataset._n_frames[c]}")
 
    # Extract features
    print("Extracting features...")
    features, labels, embryo_ids = extract_features(
        model, dataset, device, batch_size=cfg["batch_size"]
    )
    print(f"  Features shape: {features.shape}")
 
    # Stratified subsample
    n_per_class = cfg["samples_per_class"]
    print(f"Subsampling to {n_per_class} per class...")
    features_sub, labels_sub, embryo_ids_sub = stratified_subsample(
        features, labels, embryo_ids,
        n_per_class = n_per_class,
        seed        = cfg["seed"],
    )
    print(f"  Subsampled shape: {features_sub.shape}")
 
    # UMAP
    print("Running UMAP (this may take a minute)...")
    reducer    = umap.UMAP(n_components=2, random_state=cfg["seed"], verbose=True)
    embeddings = reducer.fit_transform(features_sub)
    print(f"  Embeddings shape: {embeddings.shape}")
 
    # Save embeddings
    npz_path = log_dir / "umap_embeddings.npz"
    np.savez(
        npz_path,
        embeddings  = embeddings,
        labels      = labels_sub,
        embryo_ids  = embryo_ids_sub,
    )
    print(f"Embeddings saved to: {npz_path}")
 
    # Plot
    plot_umap(
        embeddings,
        labels_sub,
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

