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


from embryostage.dataloader import EmbryoDataset,make_dataloaders

def smoke(args):
    print(f"Loading dataset from '{args.data_dir}' with labels '{args.labels}'...")
    
    ds = EmbryoDataset(args.data_dir, 
                       args.labels, max_bursts=180, augment=False)
    print(f"  {len(ds)} embryos found")
    
    sample = ds[0]
    print(f"\nSample embryo '{sample['embryo_id']}':")
    print(f"  bursts shape:        {sample['bursts'].shape}")
    print(f"  mask shape:          {sample['mask'].shape}")
    print(f"  t_fold_burst:        {sample['t_fold_burst']}")
    print(f"  t_hatch_burst:       {sample['t_hatch_burst']}")
    print(f"  hatched_in_window:   {sample['hatched_in_window']}")
    print(f"  n_bursts:            {sample['n_bursts']}")
    print(f"  bursts dtype:        {sample['bursts'].dtype}")
    print(f"  bursts min/max:      {sample['bursts'].min():.3f} / {sample['bursts'].max():.3f}")

    print("\nTesting DataLoader...")
    train_loader, val_loader = make_dataloaders(
        args.data_dir, args.labels, batch_size=2, num_workers=0
    )
    batch = next(iter(train_loader))
    print(f"  batch bursts shape:  {batch['bursts'].shape}")
    print(f"  batch t_fold_burst:  {batch['t_fold_burst']}")
    print("\nSmoke test passed.")
    
def viz_mask(args):
    mask = np.load("data/embryo_0000/mask.npy")

    print(mask.min(), mask.max())
    print("foreground pixels:", (mask > 0).sum())
    print("background pixels:", (mask == 0).sum())

    fig,ax = plt.subplots(1,1)
    ax.imshow(mask)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.show()

def viz_burst(args):
    burst = np.load("data/embryo_0000/burst_000.npy")
    print("dtype:", burst.dtype)
    print("min:", burst.min(), "max:", burst.max())
    
    fig,ax = plt.subplots(1,1)
    ax.imshow(burst[0,:,:])
    ax.set_xticks([])
    ax.set_yticks([])

    plt.show()

def normalization(args):
    import torch

    burst_np = np.load("data/embryo_0000/burst_000.npy")
    mask_np  = np.load("data/embryo_0000/mask.npy")

    # Step 1: convert to float
    burst_t = torch.from_numpy(burst_np).float() / 255.0
    print("after /255:", burst_t.min().item(), burst_t.max().item())

    # Step 2: apply mask
    mask = torch.from_numpy(mask_np).float() / 255.0
    burst_t = burst_t * mask.unsqueeze(0)
    print("after mask:", burst_t.min().item(), burst_t.max().item())

    # Step 3: expand channels
    burst_t = burst_t.unsqueeze(1).expand(-1, 3, -1, -1)
    print("after expand:", burst_t.shape, burst_t.min().item(), burst_t.max().item())

    # Step 4: normalize one frame
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    frame = burst_t[0]
    frame_norm = (frame - mean) / std
    print("after imagenet norm:", frame_norm.min().item(), frame_norm.max().item())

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

