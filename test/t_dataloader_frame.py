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
import matplotlib.pyplot as plt 


from embryostage.dataloader import FrameDataset,make_frame_dataloaders

CLASS_NAMES = {0: "pre-fold", 1: "1.5-fold", 2: "post-fold"}
N_CLASSES   = 3

def smoke(args):
    print(f"Building FrameDataset from '{args.data_dir}'...")
    ds = FrameDataset(args.data_dir, args.labels, augment=False)
 
    print(f"  Total frames:     {len(ds)}")
    print(f"  Frames per class:")
    for c, name in CLASS_NAMES.items():
        print(f"    [{c}] {name}: {ds._n_frames[c]}")
    print(f"  Class weights:    {ds.class_weights().tolist()}")
 
    sample = ds[0]
    print(f"\nSample frame:")
    print(f"  shape:     {sample['frame'].shape}")
    print(f"  dtype:     {sample['frame'].dtype}")
    print(f"  min/max:   {sample['frame'].min():.3f} / {sample['frame'].max():.3f}")
    print(f"  label:     {sample['label'].item()} ({CLASS_NAMES[sample['label'].item()]})")
    print(f"  embryo_id: {sample['embryo_id']}")
 
    print("\nTesting DataLoaders...")
    train_loader, val_loader = make_frame_dataloaders(
        args.data_dir, args.labels, batch_size=4, num_workers=0
    )
    batch = next(iter(train_loader))
    print(f"  batch frame shape: {batch['frame'].shape}")
    print(f"  batch labels:      {batch['label'].tolist()}")
    print(f"  train batches:     {len(train_loader)}")
    print(f"  val batches:       {len(val_loader)}")
    print("\nSmoke test passed.")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    
    parser.add_argument('-m','--mode',
                dest = 'mode',
                action = 'store',
                choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],

                help = 'Specify the test')
    

    parser.add_argument('-d','--dir',
                dest = 'data_dir',
                action = 'store',
                help = 'Path to data directory')
    
    parser.add_argument('-l','--labels',
                dest = 'labels',
                action = 'store',
                help = 'Path to labels file')
    
    args = parser.parse_args()
    eval(args.mode + '(args)')

