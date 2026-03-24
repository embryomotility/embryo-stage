"""
1D ResNet for temporal sequence regression of t_fold_burst.

Takes pre-computed ResNet18 burst features [n_bursts, 512] and predicts:
  - t_fold_norm:  normalized t_fold_burst in [0, 1]
  - confidence:   prediction confidence in [0, 1]

Same forward contract as FoldLSTM: (features, lengths) → (t_fold_norm, confidence).
lengths is accepted for API consistency but not used (no packing needed for conv).

Architecture:
  Stem: Conv1d(input_dim → stem_channels, k=1) + BN + ReLU
  Block 1: ResidualBlock1d(stem_channels, stem_channels, kernel_sizes[0])
  Block 2: ResidualBlock1d(stem_channels, stem_channels, kernel_sizes[1])
  Block 3: ResidualBlock1d(stem_channels, stem_channels//2, kernel_sizes[2])
  AdaptiveAvgPool1d(1) → flatten → Dropout → Linear(stem_channels//2, 2) → sigmoid

Usage:
    from embryostage.models.resnet1d.model import FoldResNet1d, make_resnet1d_optimizer

    model = FoldResNet1d(
        input_dim     = 512,
        stem_channels = 128,
        kernel_sizes  = [5, 11, 21],
        dropout       = 0.2,
    )
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Residual block
# ---------------------------------------------------------------------------

class ResidualBlock1d(nn.Module):
    """
    1D residual block with two Conv1d layers and optional projection shortcut.

    Args:
        in_channels:  Input channel count.
        out_channels: Output channel count.
        kernel_size:  Kernel size for both conv layers (padding='same').
        dropout:      Dropout probability applied after the second conv.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int,
        dropout:      float = 0.0,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels,
                               kernel_size=kernel_size, padding="same", bias=False)
        self.bn1   = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(out_channels, out_channels,
                               kernel_size=kernel_size, padding="same", bias=False)
        self.bn2   = nn.BatchNorm1d(out_channels)

        self.dropout = nn.Dropout(dropout)
        self.relu    = nn.ReLU(inplace=True)

        # 1×1 projection when channel dims differ
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels,
                                      kernel_size=1, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, T]
        Returns:
            [B, out_channels, T]
        """
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(self.bn2(self.conv2(out)))
        out = self.relu(out + identity)

        return out


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class FoldResNet1d(nn.Module):
    """
    1D ResNet for t_fold_burst regression with confidence output.

    Args:
        input_dim:     Feature dimension per burst (default 512).
        stem_channels: Channel count after the stem conv (default 128).
        kernel_sizes:  Kernel size for each of the three residual blocks
                       (default [5, 11, 21]).
        dropout:       Dropout before the final linear head (default 0.2).
    """

    def __init__(
        self,
        input_dim:     int        = 512,
        stem_channels: int        = 128,
        kernel_sizes:  list[int]  = None,
        dropout:       float      = 0.2,
    ):
        super().__init__()

        if kernel_sizes is None:
            kernel_sizes = [5, 11, 21]

        # Stem: project input features to stem_channels
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, stem_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.ReLU(inplace=True),
        )

        # Three residual blocks — channels halve after block 2
        half = stem_channels // 2
        self.block1 = ResidualBlock1d(stem_channels, stem_channels, kernel_sizes[0], dropout=0.0)
        self.block2 = ResidualBlock1d(stem_channels, stem_channels, kernel_sizes[1], dropout=0.0)
        self.block3 = ResidualBlock1d(stem_channels, half,          kernel_sizes[2], dropout=0.0)

        self.pool    = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(half, 2)

    def forward(
        self,
        features: torch.Tensor,
        lengths:  torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, max_bursts, input_dim] — note B, T, C layout
            lengths:  [B] int64 — true sequence lengths (accepted for API
                      consistency with FoldLSTM; not used by conv)

        Returns:
            t_fold_norm: [B] float32 in [0, 1]
            confidence:  [B] float32 in [0, 1]
        """
        # Conv1d expects [B, C, T]
        x = features.transpose(1, 2)          # [B, input_dim, max_bursts]

        x = self.stem(x)                       # [B, stem_channels, T]
        x = self.block1(x)                     # [B, stem_channels, T]
        x = self.block2(x)                     # [B, stem_channels, T]
        x = self.block3(x)                     # [B, stem_channels//2, T]

        x = self.pool(x).squeeze(-1)           # [B, stem_channels//2]
        x = self.dropout(x)
        x = self.head(x)                       # [B, 2]

        out         = torch.sigmoid(x)
        t_fold_norm = out[:, 0]                # [B]
        confidence  = out[:, 1]                # [B]

        return t_fold_norm, confidence


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

def make_resnet1d_optimizer(
    model:        FoldResNet1d,
    lr:           float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Adam optimizer for FoldResNet1d.

    Args:
        model:        FoldResNet1d instance
        lr:           Learning rate (default 1e-3)
        weight_decay: L2 regularization (default 1e-4)

    Returns:
        torch.optim.Adam optimizer
    """
    return torch.optim.Adam(
        model.parameters(),
        lr           = lr,
        weight_decay = weight_decay,
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    B          = 4
    MAX_BURSTS = 181
    INPUT_DIM  = 512

    model = FoldResNet1d(
        input_dim     = INPUT_DIM,
        stem_channels = 128,
        kernel_sizes  = [5, 11, 21],
        dropout       = 0.2,
    )
    model.eval()

    lengths  = torch.tensor([181, 155, 143, 170], dtype=torch.int64)
    features = torch.randn(B, MAX_BURSTS, INPUT_DIM)

    t_fold_norm, confidence = model(features, lengths)

    # Shape checks
    assert t_fold_norm.shape == (B,), \
        f"t_fold_norm shape should be ({B},), got {t_fold_norm.shape}"
    assert confidence.shape == (B,), \
        f"confidence shape should be ({B},), got {confidence.shape}"
    print(f"t_fold_norm shape:  {t_fold_norm.shape}  ✓")
    print(f"confidence shape:   {confidence.shape}  ✓")

    # Range checks
    assert t_fold_norm.min() >= 0.0 and t_fold_norm.max() <= 1.0, \
        f"t_fold_norm out of [0,1]: {t_fold_norm.tolist()}"
    assert confidence.min() >= 0.0 and confidence.max() <= 1.0, \
        f"confidence out of [0,1]: {confidence.tolist()}"
    print(f"t_fold_norm range:  {t_fold_norm.min():.3f} – {t_fold_norm.max():.3f}  ✓")
    print(f"confidence range:   {confidence.min():.3f} – {confidence.max():.3f}  ✓")

    # Parameter count
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters:   {total:,}")

    # Optimizer
    opt = make_resnet1d_optimizer(model, lr=1e-3, weight_decay=1e-4)
    assert isinstance(opt, torch.optim.Adam)
    print(f"Optimizer:          {type(opt).__name__}  ✓")

    print("\nSmoke test passed.")
