"""
embryostage package constants.
 
These values define the model contract. Changing them invalidates
saved checkpoints and requires retraining from scratch.
"""

CLASS_NAMES    = {0: "pre-fold", 1: "1.5-fold", 2: "post-fold"}
N_CLASSES      = 3
PROB_DIM       = 3    # softmax probability vector dimension
FEATURE_DIM    = 512  # ResNet18 backbone feature dimension

IMAGENET_MEAN  = [0.485, 0.456, 0.406]
IMAGENET_STD   = [0.229, 0.224, 0.225]

from embryostage.inference import EmbryoStageClassifier  # noqa: E402
