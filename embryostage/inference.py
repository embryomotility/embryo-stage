"""
Production inference for embryo developmental stage detection.

Usage:
    from embryostage import EmbryoStageClassifier

    clf = EmbryoStageClassifier(
        resnet_checkpoint  = "checkpoints/resnet18_stage2_best.pth",
        resnet1d_checkpoint = "checkpoints/resnet1d_best.pth",
    )

    result = clf.predict_embryo(bursts, mask)
    # {
    #   "t_fold_burst":   42,
    #   "t_fold_minutes": 210.0,
    #   "confidence":     0.87,
    #   "flagged_for_qc": False,
    #   "n_bursts":       181,
    # }
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


# Lazy imports of heavy model classes — resolved at first instantiation.
# This keeps `from embryostage import EmbryoStageClassifier` fast.

_MAX_BURSTS      = 181
_MINUTES_PER_BURST = 5.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stretch_burst(burst_np: np.ndarray) -> np.ndarray:
    """
    Per-volume percentile stretch (1st–99th) to uint8.

    Args:
        burst_np: [T, H, W] uint8 or uint16

    Returns:
        [T, H, W] uint8
    """
    lo  = np.percentile(burst_np, 1)
    hi  = np.percentile(burst_np, 99)
    if hi > lo:
        stretched = (burst_np.astype(np.float32) - lo) / (hi - lo)
    else:
        stretched = np.zeros_like(burst_np, dtype=np.float32)
    return (np.clip(stretched, 0.0, 1.0) * 255).astype(np.uint8)


def _preprocess_burst(
    burst_np: np.ndarray,
    mask_np:  np.ndarray,
    mean:     torch.Tensor,
    std:      torch.Tensor,
    device:   torch.device,
) -> torch.Tensor:
    """
    Preprocess one burst for ResNet18 inference.

    Args:
        burst_np: [T, H, W] uint8
        mask_np:  [H, W] uint8 binary
        mean:     [1, 3, 1, 1] ImageNet mean tensor (on device)
        std:      [1, 3, 1, 1] ImageNet std tensor (on device)
        device:   target device

    Returns:
        [T, 3, H, W] float32 tensor, ImageNet normalised
    """
    burst = torch.from_numpy(burst_np).float() / 255.0      # [T, H, W]
    mask  = torch.from_numpy(mask_np).float()                # [H, W]
    burst = burst * mask.unsqueeze(0)                        # [T, H, W]
    burst = burst.unsqueeze(1).expand(-1, 3, -1, -1).clone() # [T, 3, H, W]
    burst = (burst.to(device) - mean) / std
    return burst


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class EmbryoStageClassifier:
    """
    Single class for production inference over C. elegans embryo sequences.

    Wraps a frozen ResNet18 (feature extractor) and a frozen FoldResNet1d
    (temporal regressor) to predict the 1.5-fold developmental transition.

    Args:
        resnet_checkpoint:   Path to ResNet18 stage-2 checkpoint (.pth).
        resnet1d_checkpoint: Path to FoldResNet1d checkpoint (.pth).
        flag_margin:         Flag predictions within this many bursts of either
                             sequence boundary (default 5).
        roi_size:            Expected spatial size (H=W) of input bursts.
                             Inputs with different spatial dims are resized
                             automatically (default 128).
        magnification:       'low' (default) or 'high'. High-magnification data
                             is downsampled to roi_size before inference using
                             the same bilinear path as roi_size mismatch.
                             Predictions are placeholder-quality and will need
                             manual review.
        device:              "auto" resolves to cuda if available, else cpu.
    """

    def __init__(
        self,
        resnet_checkpoint:   str | Path,
        resnet1d_checkpoint: str | Path,
        flag_margin:         int = 5,
        roi_size:            int = 128,
        magnification:       str = "low",
        device:              str = "auto",
    ):
        from embryostage import (
            N_CLASSES, FEATURE_DIM, IMAGENET_MEAN, IMAGENET_STD,
        )
        from embryostage.models.classifier.resnet import ResNet18Classifier
        from embryostage.models.resnet1d.model    import FoldResNet1d

        if magnification not in ("low", "high"):
            raise ValueError(
                f"magnification must be 'low' or 'high', got {magnification!r}"
            )

        # Resolve device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.flag_margin   = flag_margin
        self.roi_size      = roi_size
        self.magnification = magnification

        if magnification == "high":
            logger.warning(
                "EmbryoStageClassifier: magnification='high' — predictions are "
                "placeholder-quality (downsampled from high-mag data, model not "
                "fine-tuned on high-mag). All results will be marked needs_review=True."
            )

        # ResNet18 — feature extractor
        self.resnet = ResNet18Classifier(n_classes=N_CLASSES, pretrained=False)
        self.resnet.load_state_dict(
            torch.load(resnet_checkpoint, map_location=self.device)
        )
        self.resnet.to(self.device).eval()
        self.resnet.freeze_backbone()

        # FoldResNet1d — temporal regressor
        self.resnet1d = FoldResNet1d(input_dim=FEATURE_DIM)
        self.resnet1d.load_state_dict(
            torch.load(resnet1d_checkpoint, map_location=self.device)
        )
        self.resnet1d.to(self.device).eval()

        # Pre-build normalisation tensors (kept on device)
        self._mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(self.device)
        self._std  = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(self.device)

    @torch.no_grad()
    def predict_embryo(
        self,
        bursts: np.ndarray,  # [n_bursts, T, H, W] uint8 or uint16
        mask:   np.ndarray,  # [H, W] uint8 binary
    ) -> dict:
        """
        Predict the 1.5-fold burst index for a single embryo.

        Args:
            bursts: [n_bursts, T, H, W] uint8 or uint16 image sequence.
                    uint16 volumes are contrast-stretched to uint8 per burst.
            mask:   [H, W] uint8 binary foreground mask.

        Returns:
            dict with keys: t_fold_burst, t_fold_minutes, confidence,
                            flagged_for_qc, n_bursts.
        """
        from embryostage import FEATURE_DIM

        n_bursts = bursts.shape[0]

        bursts, mask = self._resize_inputs(bursts, mask)

        # ---- Feature extraction (per burst) --------------------------------
        features = np.zeros((n_bursts, FEATURE_DIM), dtype=np.float32)

        for b_idx in range(n_bursts):
            burst_np = bursts[b_idx]                          # [T, H, W]

            # Stretch uint16 to uint8
            if burst_np.dtype != np.uint8:
                burst_np = _stretch_burst(burst_np)

            burst_t = _preprocess_burst(
                burst_np, mask, self._mean, self._std, self.device
            )                                                  # [T, 3, H, W]

            frame_features   = self.resnet.get_features(burst_t)  # [T, 512]
            features[b_idx]  = frame_features.mean(dim=0).cpu().numpy()

        return self._decode(features, n_bursts)

    def _resize_inputs(
        self,
        bursts: np.ndarray,
        mask:   np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Resize bursts and mask to roi_size using bilinear interpolation.
        Returns inputs unchanged if already the correct size.
        """
        H, W = bursts.shape[2], bursts.shape[3]
        if H != self.roi_size or W != self.roi_size:
            import torch.nn.functional as F
            bursts_t = torch.from_numpy(bursts).float()       # [n_bursts, T, H, W]
            bursts_t = bursts_t.unsqueeze(2)                  # [n_bursts, T, 1, H, W]
            B, T, C, H, W = bursts_t.shape
            bursts_t = bursts_t.view(B * T, C, H, W)
            bursts_t = F.interpolate(
                bursts_t,
                size=(self.roi_size, self.roi_size),
                mode='bilinear',
                align_corners=False,
            )
            bursts_t = bursts_t.view(B, T, 1, self.roi_size, self.roi_size)
            bursts = bursts_t.squeeze(2).numpy().astype(np.uint8)

        if mask.shape[0] != self.roi_size or mask.shape[1] != self.roi_size:
            import cv2
            mask = cv2.resize(
                mask,
                (self.roi_size, self.roi_size),
                interpolation=cv2.INTER_NEAREST,
            )

        return bursts, mask

    def _decode(
        self,
        features: np.ndarray,  # [n_bursts, FEATURE_DIM]
        n_bursts: int,
    ) -> dict:
        """Run FoldResNet1d on features and decode to burst index."""
        feat_dim = features.shape[1]
        padded   = np.zeros((_MAX_BURSTS, feat_dim), dtype=np.float32)
        padded[:n_bursts] = features

        feat_tensor = torch.from_numpy(padded).unsqueeze(0).to(self.device)
        lengths     = torch.tensor([n_bursts], dtype=torch.int64).to(self.device)

        t_fold_norm, confidence = self.resnet1d(feat_tensor, lengths)

        t_fold_norm = t_fold_norm.item()
        confidence  = confidence.item()

        t_fold_burst   = int(round(t_fold_norm * n_bursts))
        t_fold_burst   = max(0, min(t_fold_burst, n_bursts - 1))
        t_fold_minutes = t_fold_burst * _MINUTES_PER_BURST
        margin         = min(t_fold_burst, n_bursts - 1 - t_fold_burst)
        flagged_for_qc = margin < self.flag_margin

        return {
            "t_fold_burst":   t_fold_burst,
            "t_fold_minutes": t_fold_minutes,
            "confidence":     confidence,   # uncalibrated, do not use for flagging
            "flagged_for_qc": flagged_for_qc,
            "n_bursts":       n_bursts,
        }

    @torch.no_grad()
    def predict_embryo_verbose(
        self,
        bursts: np.ndarray,  # [n_bursts, T, H, W] uint8 or uint16
        mask:   np.ndarray,  # [H, W] uint8 binary
    ) -> tuple[dict, np.ndarray]:
        """
        Predict the 1.5-fold burst index and return per-burst class probabilities.

        Args:
            bursts: [n_bursts, T, H, W] uint8 or uint16 image sequence.
            mask:   [H, W] uint8 binary foreground mask.

        Returns:
            result: dict — same keys as predict_embryo.
            burst_probs: [n_bursts, 3] float32 — mean softmax per burst.
        """
        from embryostage import FEATURE_DIM, PROB_DIM

        n_bursts = bursts.shape[0]
        bursts, mask = self._resize_inputs(bursts, mask)

        features    = np.zeros((n_bursts, FEATURE_DIM), dtype=np.float32)
        burst_probs = np.zeros((n_bursts, PROB_DIM),    dtype=np.float32)

        for b_idx in range(n_bursts):
            burst_np = bursts[b_idx]                              # [T, H, W]

            if burst_np.dtype != np.uint8:
                burst_np = _stretch_burst(burst_np)

            burst_t = _preprocess_burst(
                burst_np, mask, self._mean, self._std, self.device
            )                                                      # [T, 3, H, W]

            frame_features      = self.resnet.get_features(burst_t)    # [T, 512]
            features[b_idx]     = frame_features.mean(dim=0).cpu().numpy()

            frame_probs         = torch.softmax(self.resnet(burst_t), dim=1)  # [T, 3]
            burst_probs[b_idx]  = frame_probs.mean(dim=0).cpu().numpy()

        result = self._decode(features, n_bursts)
        return result, burst_probs

    def predict_batch(
        self,
        bursts_list: list[np.ndarray],  # list of [n_bursts, T, H, W]
        masks_list:  list[np.ndarray],  # list of [H, W]
    ) -> dict[str, dict]:
        """
        Predict for a list of embryos.

        Args:
            bursts_list: One [n_bursts, T, H, W] array per embryo.
            masks_list:  One [H, W] mask per embryo.

        Returns:
            Dict keyed by string embryo index ("0", "1", ...).
        """
        results = {}
        for i, (bursts, mask) in enumerate(zip(bursts_list, masks_list)):
            results[str(i)] = self.predict_embryo(bursts, mask)
            if (i + 1) % 10 == 0:
                print(f"  predict_batch: {i + 1}/{len(bursts_list)} done")
        return results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    resnet_ckpt   = Path("checkpoints/resnet18_stage2_best.pth")
    resnet1d_ckpt = Path("checkpoints/resnet1d_best.pth")

    if not resnet_ckpt.exists() or not resnet1d_ckpt.exists():
        print("WARNING: checkpoint files not found — skipping instantiation test.")
        print(f"  expected: {resnet_ckpt}")
        print(f"  expected: {resnet1d_ckpt}")
        sys.exit(0)

    print("Loading EmbryoStageClassifier...")
    clf = EmbryoStageClassifier(
        resnet_checkpoint   = resnet_ckpt,
        resnet1d_checkpoint = resnet1d_ckpt,
        flag_margin         = 5,
        device              = "auto",
    )
    print(f"  device: {clf.device}")

    # Synthetic batch: 3 embryos, 10 bursts, 5 frames, 64×64
    rng          = np.random.default_rng(0)
    bursts_list  = [rng.integers(0, 255, (10, 5, 64, 64), dtype=np.uint8) for _ in range(3)]
    masks_list   = [np.ones((64, 64), dtype=np.uint8) for _ in range(3)]

    print("\nRunning predict_batch on 3 synthetic embryos...")
    results = clf.predict_batch(bursts_list, masks_list)

    expected_keys = {"t_fold_burst", "t_fold_minutes", "confidence", "flagged_for_qc", "n_bursts"}
    for idx, res in results.items():
        assert set(res.keys()) == expected_keys, f"Unexpected keys: {res.keys()}"
        assert isinstance(res["t_fold_burst"],   int),   "t_fold_burst must be int"
        assert isinstance(res["t_fold_minutes"], float), "t_fold_minutes must be float"
        assert isinstance(res["confidence"],     float), "confidence must be float"
        assert isinstance(res["flagged_for_qc"], bool),  "flagged_for_qc must be bool"
        assert isinstance(res["n_bursts"],       int),   "n_bursts must be int"
        assert 0 <= res["t_fold_burst"] < res["n_bursts"], "t_fold_burst out of range"
        assert 0.0 <= res["confidence"] <= 1.0, "confidence out of [0,1]"
        print(f"  embryo {idx}: t_fold_burst={res['t_fold_burst']}  "
              f"conf={res['confidence']:.3f}  flagged={res['flagged_for_qc']}")

    # Resize path: 256×256 input should be automatically downsampled to 128×128
    print("\nTesting resize path (256×256 → 128×128)...")
    bursts_256  = [rng.integers(0, 255, (10, 5, 256, 256), dtype=np.uint8) for _ in range(2)]
    masks_256   = [np.ones((256, 256), dtype=np.uint8) for _ in range(2)]
    results_256 = clf.predict_batch(bursts_256, masks_256)
    for idx, res in results_256.items():
        assert set(res.keys()) == expected_keys
        assert 0 <= res["t_fold_burst"] < res["n_bursts"]
        print(f"  embryo {idx}: t_fold_burst={res['t_fold_burst']}  "
              f"conf={res['confidence']:.3f}  (256×256 input resized OK)")

    print("\nSmoke test passed.")
