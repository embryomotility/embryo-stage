"""
Unit tests for ResNet18Classifier (Module 2, Step 1).

Run with:
    pytest unittest/test_resnet_classifier.py -v
"""

import pytest
import torch
import torch.nn as nn

from embryostage import N_CLASSES
from embryostage.models.classifier import ResNet18Classifier, make_optimizer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BATCH_SIZE = 4
H, W       = 128, 128

# ResNet18 total parameters with 3-class head
EXPECTED_TOTAL_PARAMS = 11_178_051
# Head only: 512 * 3 weights + 3 biases
EXPECTED_HEAD_PARAMS  = 512 * N_CLASSES + N_CLASSES  # 1,539


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    return ResNet18Classifier(n_classes=N_CLASSES, pretrained=True)


@pytest.fixture
def fresh_model():
    """New model instance per test — for tests that modify model state."""
    return ResNet18Classifier(n_classes=N_CLASSES, pretrained=True)


@pytest.fixture(scope="module")
def dummy_batch():
    return torch.randn(BATCH_SIZE, 3, H, W)


# ---------------------------------------------------------------------------
# 1. Architecture
# ---------------------------------------------------------------------------

class TestArchitecture:

    def test_total_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total == EXPECTED_TOTAL_PARAMS, \
            f"Expected {EXPECTED_TOTAL_PARAMS:,} params, got {total:,}"

    def test_fc_output_size(self, model):
        assert model.fc.out_features == N_CLASSES, \
            f"fc output size should be {N_CLASSES}, got {model.fc.out_features}"

    def test_fc_input_size(self, model):
        assert model.fc.in_features == 512, \
            f"fc input size should be 512, got {model.fc.in_features}"

    def test_backbone_is_sequential(self, model):
        assert isinstance(model.backbone, nn.Sequential)

    def test_pretrained_weights_loaded(self):
        """Pretrained and random-init models should have different weights."""
        m_pretrained = ResNet18Classifier(pretrained=True)
        m_random     = ResNet18Classifier(pretrained=False)
        w_pretrained = list(m_pretrained.backbone.parameters())[0]
        w_random     = list(m_random.backbone.parameters())[0]
        assert not torch.allclose(w_pretrained, w_random), \
            "Pretrained and random weights are identical — pretrained not loading"


# ---------------------------------------------------------------------------
# 2. freeze_backbone / unfreeze_backbone
# ---------------------------------------------------------------------------

class TestFreezeUnfreeze:

    def test_freeze_backbone_head_trainable(self, fresh_model):
        fresh_model.freeze_backbone()
        for param in fresh_model.fc.parameters():
            assert param.requires_grad, "fc should be trainable after freeze"

    def test_freeze_backbone_backbone_frozen(self, fresh_model):
        fresh_model.freeze_backbone()
        for param in fresh_model.backbone.parameters():
            assert not param.requires_grad, \
                "backbone should be frozen after freeze_backbone()"

    def test_freeze_trainable_count(self, fresh_model):
        fresh_model.freeze_backbone()
        trainable = sum(
            p.numel() for p in fresh_model.parameters() if p.requires_grad
        )
        assert trainable == EXPECTED_HEAD_PARAMS, \
            f"Expected {EXPECTED_HEAD_PARAMS} trainable params after freeze, got {trainable}"

    def test_unfreeze_all_trainable(self, fresh_model):
        fresh_model.freeze_backbone()
        fresh_model.unfreeze_backbone()
        for param in fresh_model.parameters():
            assert param.requires_grad, \
                "All params should be trainable after unfreeze_backbone()"

    def test_unfreeze_trainable_count(self, fresh_model):
        fresh_model.freeze_backbone()
        fresh_model.unfreeze_backbone()
        trainable = sum(
            p.numel() for p in fresh_model.parameters() if p.requires_grad
        )
        assert trainable == EXPECTED_TOTAL_PARAMS, \
            f"Expected {EXPECTED_TOTAL_PARAMS:,} trainable after unfreeze, got {trainable:,}"

    def test_freeze_unfreeze_is_idempotent(self, fresh_model):
        """Calling freeze then unfreeze twice should give same result."""
        fresh_model.freeze_backbone()
        fresh_model.unfreeze_backbone()
        fresh_model.freeze_backbone()
        fresh_model.unfreeze_backbone()
        trainable = sum(
            p.numel() for p in fresh_model.parameters() if p.requires_grad
        )
        assert trainable == EXPECTED_TOTAL_PARAMS


# ---------------------------------------------------------------------------
# 3. forward()
# ---------------------------------------------------------------------------

class TestForward:

    def test_output_shape(self, model, dummy_batch):
        logits = model(dummy_batch)
        assert logits.shape == torch.Size([BATCH_SIZE, N_CLASSES]), \
            f"Expected logits shape [{BATCH_SIZE}, {N_CLASSES}], got {logits.shape}"

    def test_output_dtype(self, model, dummy_batch):
        logits = model(dummy_batch)
        assert logits.dtype == torch.float32

    def test_output_is_logits_not_probs(self, model, dummy_batch):
        """Raw logits — not softmax probabilities — should not all sum to 1."""
        logits = model(dummy_batch)
        row_sums = logits.sum(dim=1)
        # If softmax were applied, all rows would sum to 1.0
        assert not torch.allclose(row_sums, torch.ones(BATCH_SIZE), atol=1e-3), \
            "Output appears to be probabilities, not raw logits"

    def test_batch_size_one(self, model):
        x      = torch.randn(1, 3, H, W)
        logits = model(x)
        assert logits.shape == torch.Size([1, N_CLASSES])

    def test_deterministic_in_eval_mode(self, model, dummy_batch):
        model.eval()
        with torch.no_grad():
            out1 = model(dummy_batch)
            out2 = model(dummy_batch)
        assert torch.allclose(out1, out2), \
            "Model output not deterministic in eval mode"
        model.train()


# ---------------------------------------------------------------------------
# 4. get_features()
# ---------------------------------------------------------------------------

class TestGetFeatures:

    def test_feature_shape(self, model, dummy_batch):
        features = model.get_features(dummy_batch)
        assert features.shape == torch.Size([BATCH_SIZE, 512]), \
            f"Expected features shape [{BATCH_SIZE}, 512], got {features.shape}"

    def test_feature_dtype(self, model, dummy_batch):
        features = model.get_features(dummy_batch)
        assert features.dtype == torch.float32

    def test_features_differ_across_inputs(self, model):
        """Different inputs should produce different feature vectors."""
        x1 = torch.randn(1, 3, H, W)
        x2 = torch.randn(1, 3, H, W)
        f1 = model.get_features(x1)
        f2 = model.get_features(x2)
        assert not torch.allclose(f1, f2), \
            "Different inputs produced identical feature vectors"

    def test_features_consistent_with_forward(self, model, dummy_batch):
        """
        Features from get_features() passed through fc should equal forward().
        Verifies get_features() and forward() share the same backbone.
        """
        model.eval()
        with torch.no_grad():
            logits_direct  = model(dummy_batch)
            features       = model.get_features(dummy_batch)
            logits_via_fc  = model.fc(features)
        assert torch.allclose(logits_direct, logits_via_fc, atol=1e-5), \
            "get_features() + fc does not match forward()"
        model.train()

    def test_batch_size_one(self, model):
        x        = torch.randn(1, 3, H, W)
        features = model.get_features(x)
        assert features.shape == torch.Size([1, 512])


# ---------------------------------------------------------------------------
# 5. make_optimizer
# ---------------------------------------------------------------------------

class TestMakeOptimizer:

    def test_stage1_single_param_group(self, fresh_model):
        fresh_model.freeze_backbone()
        opt = make_optimizer(fresh_model, stage=1)
        assert len(opt.param_groups) == 1, \
            f"Stage 1 should have 1 param group, got {len(opt.param_groups)}"

    def test_stage1_learning_rate(self, fresh_model):
        fresh_model.freeze_backbone()
        opt = make_optimizer(fresh_model, stage=1, lr_head=1e-3)
        assert opt.param_groups[0]["lr"] == 1e-3

    def test_stage2_two_param_groups(self, fresh_model):
        fresh_model.unfreeze_backbone()
        opt = make_optimizer(fresh_model, stage=2)
        assert len(opt.param_groups) == 2, \
            f"Stage 2 should have 2 param groups, got {len(opt.param_groups)}"

    def test_stage2_differential_lrs(self, fresh_model):
        fresh_model.unfreeze_backbone()
        opt = make_optimizer(fresh_model, stage=2, lr_head=1e-3, lr_backbone=1e-4)
        lrs = {g["lr"] for g in opt.param_groups}
        assert 1e-3 in lrs, "Head lr not found in Stage 2 optimizer"
        assert 1e-4 in lrs, "Backbone lr not found in Stage 2 optimizer"

    def test_stage2_backbone_lr_lower_than_head(self, fresh_model):
        fresh_model.unfreeze_backbone()
        opt      = make_optimizer(fresh_model, stage=2, lr_head=1e-3, lr_backbone=1e-4)
        lrs      = sorted([g["lr"] for g in opt.param_groups])
        assert lrs[0] < lrs[1], "Backbone lr should be lower than head lr"

    def test_invalid_stage_raises(self, fresh_model):
        with pytest.raises(ValueError):
            make_optimizer(fresh_model, stage=3)
