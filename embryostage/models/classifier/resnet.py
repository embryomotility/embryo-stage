"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              

ResNet18Classifier for C. elegans embryo stage classification.
 
Three classes: 0=pre-fold, 1=1.5-fold, 2=post-fold
 
The model class is intentionally minimal:
    - forward()           → class logits [B, 3]
    - get_features()      → 512-dim embedding [B, 512] (pre-fc)
    - freeze_backbone()   → Stage 1: train head only
    - unfreeze_backbone() → Stage 2: fine-tune entire network
 
Mean pooling across burst frames and feature pre-computation
live outside this class in precompute_features.py.
 
Dependencies:
    pip install torch torchvision
"""
 
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
 
 
# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
 
class ResNet18Classifier(nn.Module):
    """
    ResNet18 with ImageNet weights, classification head replaced for 3 classes.
 
    Args:
        n_classes: Number of output classes (default 3).
        pretrained: If True, load ImageNet weights (default True).
    """
 
    def __init__(self, n_classes: int = 3, pretrained: bool = True):
        super().__init__()
 
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base = resnet18(weights=weights)
 
        # All layers except fc — treat as backbone
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        # Output of backbone is [B, 512, 1, 1] — flatten to [B, 512]
 
        # Classification head
        self.fc = nn.Linear(512, n_classes)
 
    def freeze_backbone(self):
        """Stage 1: freeze backbone, train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.fc.parameters():
            param.requires_grad = True
 
    def unfreeze_backbone(self):
        """Stage 2: unfreeze all layers for full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
 
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract 512-dim feature vector before classification head.
 
        Args:
            x: [B, 3, H, W] float32 tensor
 
        Returns:
            [B, 512] float32 feature tensor
        """
        features = self.backbone(x)       # [B, 512, 1, 1]
        return features.flatten(1)        # [B, 512]
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] float32 tensor
 
        Returns:
            logits: [B, n_classes]
        """
        features = self.get_features(x)   # [B, 512]
        return self.fc(features)          # [B, n_classes]
 
 
# ---------------------------------------------------------------------------
# Optimizer factory — differential learning rates for Stage 2
# ---------------------------------------------------------------------------
 
def make_optimizer(
    model:       ResNet18Classifier,
    stage:       int,
    lr_head:     float = 1e-3,
    lr_backbone: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Build optimizer with appropriate learning rates per stage.
 
    Stage 1: head only, lr_head
    Stage 2: backbone at lr_backbone (10x lower), head at lr_head
 
    Args:
        model:       ResNet18Classifier instance
        stage:       1 or 2
        lr_head:     Learning rate for classification head
        lr_backbone: Learning rate for backbone (Stage 2 only)
 
    Returns:
        torch.optim.Adam optimizer
    """
    if stage == 1:
        return torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_head,
        )
    elif stage == 2:
        return torch.optim.Adam([
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": model.fc.parameters(),       "lr": lr_head},
        ])
    else:
        raise ValueError(f"stage must be 1 or 2, got {stage}")
 
 

