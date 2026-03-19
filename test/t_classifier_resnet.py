"""                            
@name: test.t_dataloader.py 
@description:                  
Unit tests for the data loader

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
import sys
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
import numpy as np

import torch

from embryostage.models.classifier import ResNet18Classifier,make_optimizer

CLASS_NAMES = {0: "pre-fold", 1: "1.5-fold", 2: "post-fold"}
N_CLASSES   = 3

def smoke(args):
    model = ResNet18Classifier(n_classes=3, pretrained=True)
 
    # Count parameters
    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
 
    # Stage 1 — freeze backbone
    model.freeze_backbone()
    trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nStage 1 (frozen backbone):")
    print(f"  Trainable parameters: {trainable_s1:,}")
 
    opt1 = make_optimizer(model, stage=1)
    print(f"  Optimizer param groups: {len(opt1.param_groups)}")
 
    # Stage 2 — unfreeze all
    model.unfreeze_backbone()
    trainable_s2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nStage 2 (full fine-tune):")
    print(f"  Trainable parameters: {trainable_s2:,}")
 
    opt2 = make_optimizer(model, stage=2)
    print(f"  Optimizer param groups: {len(opt2.param_groups)}")
    for i, g in enumerate(opt2.param_groups):
        print(f"    Group {i}: lr={g['lr']}")
 
    # Forward pass
    x       = torch.randn(4, 3, 128, 128)
    logits  = model(x)
    features = model.get_features(x)
    print(f"\nForward pass (batch_size=4):")
    print(f"  logits shape:   {logits.shape}")
    print(f"  features shape: {features.shape}")
 
    print("\nSmoke test passed.")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    
    parser.add_argument('-m','--mode',
                dest = 'mode',
                action = 'store',
                choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],

                help = 'Specify the test')
    

    args = parser.parse_args()
    eval(args.mode + '(args)')

