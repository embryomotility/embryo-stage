"""
Sequence-level LSTM for t_fold_burst prediction.

Takes pre-computed ResNet18 burst features [n_bursts, 512] and predicts:
  - t_fold_norm:  normalized t_fold_burst in [0, 1] (divide by n_bursts)
  - confidence:   prediction confidence in [0, 1]

At inference, t_fold_norm is scaled back to burst index:
  t_fold_burst = round(t_fold_norm * n_bursts)

Trained with Gaussian NLL loss — confidence is learned implicitly
as prediction uncertainty, no additional labels required.

Usage:
    from embryostage.models.lstm.model import FoldLSTM, make_lstm_optimizer

    model = FoldLSTM(
        input_dim   = 512,
        hidden_size = 256,
        num_layers  = 1,
        dropout     = 0.2,
    )
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FoldLSTM(nn.Module):
    """
    Single-layer LSTM for t_fold_burst regression with confidence output.

    Args:
        input_dim:   Feature dimension per burst (default 512)
        hidden_size: LSTM hidden state size (default 256)
        num_layers:  Number of stacked LSTM layers (default 1)
        dropout:     Dropout between LSTM output and head (default 0.2)
    """

    def __init__(
        self,
        input_dim:   int   = 512,
        hidden_size: int   = 256,
        num_layers:  int   = 1,
        dropout:     float = 0.2,
    ):
        super().__init__()

        self.input_dim   = input_dim
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.input_norm = nn.LayerNorm(input_dim)

        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        # Two outputs: t_fold_norm and confidence
        self.head = nn.Linear(hidden_size, 2)

    def forward(
        self,
        features:   torch.Tensor,
        lengths:    torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, max_bursts, 512] float32 padded tensor
            lengths:  [B] int64 tensor of true sequence lengths (n_bursts)

        Returns:
            t_fold_norm: [B] float32 in [0, 1] — normalized t_fold prediction
            confidence:  [B] float32 in [0, 1] — prediction confidence
        """
        # Normalize features before packing — applied to all timesteps
        features = self.input_norm(features)

        # Pack padded sequence — LSTM ignores padding
        packed = pack_padded_sequence(
            features, lengths.cpu(),
            batch_first      = True,
            enforce_sorted   = False,
        )

        # LSTM forward pass
        _, (hidden, _) = self.lstm(packed)
        # hidden: [num_layers, B, hidden_size] — take last layer
        h = hidden[-1]                          # [B, hidden_size]

        # Dropout + head
        h      = self.dropout(h)               # [B, hidden_size]
        out    = self.head(h)                  # [B, 2]

        out         = torch.sigmoid(out)   # [B, 2]
        t_fold_norm = out[:, 0]            # [B]
        confidence  = out[:, 1]            # [B]

        return t_fold_norm, confidence


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

def make_lstm_optimizer(
    model:  FoldLSTM,
    lr:     float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Adam optimizer with weight decay for regularization.

    Args:
        model:        FoldLSTM instance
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
# Inference helper
# ---------------------------------------------------------------------------

def predict_t_fold(
    t_fold_norm: torch.Tensor,
    confidence:  torch.Tensor,
    lengths:     torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert normalized predictions back to burst indices.

    Args:
        t_fold_norm: [B] float32 in [0, 1]
        confidence:  [B] float32 in [0, 1]
        lengths:     [B] int64 — n_bursts per embryo

    Returns:
        t_fold_burst: [B] int64 — predicted burst index
        confidence:   [B] float32 — unchanged
    """
    t_fold_burst = torch.round(
        t_fold_norm * lengths.float()
    ).long().clamp(min=0)

    # Clamp to valid range per embryo
    t_fold_burst = torch.min(t_fold_burst, lengths - 1)

    return t_fold_burst, confidence


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    B          = 4      # batch size
    MAX_BURSTS = 181    # max sequence length
    INPUT_DIM  = 512

    model   = FoldLSTM(input_dim=INPUT_DIM, hidden_size=256, num_layers=1, dropout=0.2)
    lengths = torch.tensor([181, 155, 143, 170], dtype=torch.int64)

    # Simulate padded batch
    features = torch.randn(B, MAX_BURSTS, INPUT_DIM)
    # Zero out padding regions
    for i, l in enumerate(lengths):
        features[i, l:] = 0.0

    # Verify LayerNorm is present
    assert isinstance(model.input_norm, nn.LayerNorm), \
        "input_norm should be nn.LayerNorm"
    assert model.input_norm.normalized_shape == (INPUT_DIM,), \
        f"LayerNorm shape should be ({INPUT_DIM},), got {model.input_norm.normalized_shape}"
    print(f"LayerNorm present: normalized_shape={model.input_norm.normalized_shape}")

    t_fold_norm, confidence = model(features, lengths)

    # Verify output shapes
    assert t_fold_norm.shape == (B,), \
        f"t_fold_norm shape should be ({B},), got {t_fold_norm.shape}"
    assert confidence.shape == (B,), \
        f"confidence shape should be ({B},), got {confidence.shape}"

    # Verify output ranges
    assert t_fold_norm.min() >= 0.0 and t_fold_norm.max() <= 1.0, \
        f"t_fold_norm out of [0, 1]: min={t_fold_norm.min():.4f} max={t_fold_norm.max():.4f}"
    assert confidence.min() >= 0.0 and confidence.max() <= 1.0, \
        f"confidence out of [0, 1]: min={confidence.min():.4f} max={confidence.max():.4f}"

    print(f"t_fold_norm shape:  {t_fold_norm.shape}")
    print(f"confidence shape:   {confidence.shape}")
    print(f"t_fold_norm range:  {t_fold_norm.min():.3f} - {t_fold_norm.max():.3f}")
    print(f"confidence range:   {confidence.min():.3f} - {confidence.max():.3f}")

    t_fold_burst, conf = predict_t_fold(t_fold_norm, confidence, lengths)
    print(f"\nt_fold_burst: {t_fold_burst.tolist()}")
    print(f"confidence:   {[f'{c:.3f}' for c in conf.tolist()]}")

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total:,}")

    print("\nSmoke test passed.")
