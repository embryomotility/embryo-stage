"""
Gaussian NLL loss for t_fold_burst prediction with confidence.

The model outputs:
  - t_fold_norm: predicted normalized t_fold in [0, 1]
  - confidence:  prediction confidence in [0, 1]

Confidence is converted to variance:
  σ² = (1 - confidence)² + ε

High confidence → low variance → tight penalty for errors
Low confidence  → high variance → relaxed penalty, but log(σ) term
                                   penalizes overconfidence

Loss per sample:
  L = (t_pred - t_true)² / (2σ²) + log(σ)

Usage:
    from embryostage.models.lstm.loss import fold_loss

    loss = fold_loss(t_fold_norm_pred, confidence, t_fold_norm_true)
"""

import torch


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VARIANCE_EPS = 1e-6   # prevent zero variance


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def fold_loss(
    t_fold_norm_pred: torch.Tensor,
    confidence:       torch.Tensor,
    t_fold_norm_true: torch.Tensor,
) -> torch.Tensor:
    """
    Gaussian negative log-likelihood loss for t_fold prediction.

    Args:
        t_fold_norm_pred: [B] float32 — predicted normalized t_fold in [0, 1]
        confidence:       [B] float32 — predicted confidence in [0, 1]
        t_fold_norm_true: [B] float32 — ground truth normalized t_fold in [0, 1]

    Returns:
        Scalar mean loss over batch.
    """
    # Convert confidence to variance
    # High confidence (→1) gives low variance (→ε)
    # Low confidence  (→0) gives high variance (→1)
    var = (1.0 - confidence) ** 2 + VARIANCE_EPS   # [B]

    # Gaussian NLL: (pred - true)² / (2σ²) + log(σ)
    squared_error = (t_fold_norm_pred - t_fold_norm_true) ** 2  # [B]
    loss          = squared_error / (2.0 * var) + torch.log(var.sqrt())  # [B]

    return loss.mean()


def fold_mse_loss(
    t_fold_norm_pred: torch.Tensor,
    t_fold_norm_true: torch.Tensor,
) -> torch.Tensor:
    """
    Plain MSE loss for t_fold prediction (no confidence).

    Args:
        t_fold_norm_pred: [B] float32 — predicted normalized t_fold in [0, 1]
        t_fold_norm_true: [B] float32 — ground truth normalized t_fold in [0, 1]

    Returns:
        Scalar mean squared error.
    """
    import torch.nn.functional as F
    return F.mse_loss(t_fold_norm_pred, t_fold_norm_true)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    B = 8

    # Simulate confident correct predictions — should give low loss
    t_pred_good  = torch.tensor([0.3, 0.5, 0.7, 0.2, 0.6, 0.4, 0.8, 0.1])
    t_true       = torch.tensor([0.3, 0.5, 0.7, 0.2, 0.6, 0.4, 0.8, 0.1])
    conf_high    = torch.full((B,), 0.95)
    loss_good    = fold_loss(t_pred_good, conf_high, t_true)
    print(f"Confident + correct predictions loss:   {loss_good.item():.4f}")

    # Simulate confident wrong predictions — should give high loss
    t_pred_bad   = torch.tensor([0.9, 0.1, 0.2, 0.8, 0.1, 0.9, 0.2, 0.8])
    loss_bad     = fold_loss(t_pred_bad, conf_high, t_true)
    print(f"Confident + wrong predictions loss:     {loss_bad.item():.4f}")

    # Simulate unconfident predictions — loss penalizes overconfidence
    conf_low     = torch.full((B,), 0.1)
    loss_unconf  = fold_loss(t_pred_bad, conf_low, t_true)
    print(f"Unconfident + wrong predictions loss:   {loss_unconf.item():.4f}")

    # Verify loss ordering: good < unconfident < confident+wrong
    assert loss_good < loss_unconf < loss_bad, \
        f"Loss ordering violated: {loss_good:.4f} < {loss_unconf:.4f} < {loss_bad:.4f}"
    print("\nLoss ordering correct: good < unconfident < confident+wrong ✓")

    # Verify gradient flows
    t_pred = torch.tensor([0.4, 0.6], requires_grad=True)
    conf   = torch.tensor([0.8, 0.7], requires_grad=True)
    t_true_small = torch.tensor([0.5, 0.5])
    loss   = fold_loss(t_pred, conf, t_true_small)
    loss.backward()
    assert t_pred.grad is not None, "No gradient for t_fold_norm_pred"
    assert conf.grad  is not None, "No gradient for confidence"
    print("Gradients flow correctly ✓")

    print("\nSmoke test passed.")
