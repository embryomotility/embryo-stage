"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
import sys
import argparse
from inspect import getmembers,isfunction
 
from pathlib import Path



def smoke(
    config_path:   str | Path,
    **kwargs
    ):

    print(f"Loading config: {config_path}")
    cfg = load_config(config_path)
 
    print("\nParsed config:")
    for key, value in sorted(cfg.items()):
        print(f"  {key:<20} {value!r:<20} ({type(value).__name__})")
 
    # Test override
    print("\nWith override --batch_size 128 --device cuda:0:")
    cfg_override = load_config(
        config_path,
        overrides={"batch_size": "128", "device": "cuda:0"}
    )
    print(f"  batch_size: {cfg_override['batch_size']!r}")
    print(f"  device:     {cfg_override['device']!r}")
 
    # Test parse_overrides
    print("\nTesting parse_overrides:")
    unknown = ["--batch_size", "256", "--num_workers", "8"]
    overrides = parse_overrides(unknown)
    print(f"  parsed: {overrides}")
 
    print("\nSmoke test passed.")
 


if __name__=="__main__":
    parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter
            )
    
    parser.add_argument(
            '-m','--mode',
            dest = 'mode',
            action = 'store',
            choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],
            help = 'Specify the test')
        

    parser.add_argument(
            '-c','--config',
            dest = 'config_path',
            action = 'store',
            help = 'Path to config file')
        
    args = parser.parse_args()
    
    eval(args.mode + '(**vars(args))')

