"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              

Config loader for embryo stage classifier pipeline.
 
Reads INI config files and applies optional CLI overrides.
All type casting is handled here so downstream code receives
correctly typed values.
 
Usage:
    from config_loader import load_config
 
    cfg = load_config("config_mini.ini")
    cfg = load_config("config_full.ini", overrides={"device": "cuda:1"})
 
    # Access as flat dict
    batch_size = cfg["batch_size"]
 
Supported override keys (flat, no section prefix):
    data_dir, labels_csv, device, num_workers, batch_size,
    steps_per_epoch, max_epochs_s1, max_epochs_s2, patience,
    seed, val_frac, checkpoint_dir, log_dir
    samples_per_class, class_colors
"""

import configparser
from pathlib import Path
 
# ---------------------------------------------------------------------------
# Type schema — maps flat key → cast function
# ---------------------------------------------------------------------------
 
_SCHEMA: dict[str, type] = {
    # data
    "data_dir":        str,
    "labels_csv":      str,
    # hardware
    "device":          str,
    "num_workers":     int,
    "batch_size":      int,
    # training
    "steps_per_epoch": int,
    "max_epochs_s1":   int,
    "max_epochs_s2":   int,
    "patience":        int,
    "seed":            int,
    "val_frac":        float,
    # outputs
    "checkpoint_dir":  str,
    "log_dir":         str,
    # umap
    "samples_per_class": int,
    "class_colors":      str,
    # umap
    "samples_per_class": int,
    "class_colors":      str,
    # labeler keymap
    "key_prev_burst":    str,
    "key_next_burst":    str,
    "key_set_fold":      str,
    "key_next_embryo":   str,
    "key_skip_embryo":   str,
    "key_prev_embryo":   str,
    "key_quit":          str,

    # lstm
    "hidden_size":  int,
    "num_layers":   int,
    "dropout":      float,
    "lstm_lr":      float,
    "weight_decay": float,
    "max_epochs":    int,
    "lstm_patience": int,
    "use_probs":     lambda x: x.lower() in ('true', '1', 'yes'),
    
    # resnet1d
    "stem_channels": int,
    "kernel_sizes":  str,   # parse as comma-separated ints at point of use
    "resnet1d_lr":   float,
    "lr_patience":   int,
    "lr_factor":     float,

    }
 
 
# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
 
def load_config(
    config_path: str | Path,
    overrides:   dict[str, str] | None = None,
) -> dict:
    """
    Load an INI config file and return a flat typed dict.
 
    Args:
        config_path: Path to .ini config file.
        overrides:   Optional flat dict of string overrides applied
                     after loading. Keys must exist in the schema.
                     Values are strings — casting is applied automatically.
 
    Returns:
        Flat dict with correctly typed values.
 
    Raises:
        FileNotFoundError: If config_path does not exist.
        KeyError: If an override key is not in the schema.
        ValueError: If a value cannot be cast to its expected type.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
 
    parser = configparser.ConfigParser()
    parser.read(config_path)
 
    # Flatten all sections into a single dict
    raw: dict[str, str] = {}
    for section in parser.sections():
        for key, value in parser[section].items():
            raw[key] = value
 
    # Apply overrides before casting
    if overrides:
        for key, value in overrides.items():
            if key not in _SCHEMA:
                raise KeyError(
                    f"Override key '{key}' not in schema. "
                    f"Valid keys: {sorted(_SCHEMA.keys())}"
                )
            raw[key] = str(value)
 
    # Validate all schema keys are present
    missing = set(_SCHEMA.keys()) - set(raw.keys())
    if missing:
        raise ValueError(
            f"Config file missing required keys: {sorted(missing)}"
        )
 
    # Cast to correct types
    cfg: dict = {}
    for key, cast_fn in _SCHEMA.items():
        try:
            cfg[key] = cast_fn(raw[key])
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Cannot cast config key '{key}' value '{raw[key]}' "
                f"to {cast_fn.__name__}: {e}"
            )
 
    return cfg
 
 
# ---------------------------------------------------------------------------
# CLI override parser — converts argparse unknown args to overrides dict
# ---------------------------------------------------------------------------
 
def parse_overrides(unknown_args: list[str]) -> dict[str, str]:
    """
    Parse argparse unknown args into an overrides dict.
 
    Expects pairs like: --batch_size 128 --device cuda:0
 
    Args:
        unknown_args: List of strings from argparse.parse_known_args()
 
    Returns:
        Dict of {key: value} string pairs.
 
    Example:
        args, unknown = parser.parse_known_args()
        overrides = parse_overrides(unknown)
        cfg = load_config(args.config, overrides=overrides)
    """
    overrides = {}
    i = 0
    while i < len(unknown_args):
        if unknown_args[i].startswith("--"):
            key = unknown_args[i].lstrip("-")
            if i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith("--"):
                overrides[key] = unknown_args[i + 1]
                i += 2
            else:
                raise ValueError(f"Override flag '--{key}' has no value")
        else:
            raise ValueError(f"Unexpected token in overrides: '{unknown_args[i]}'")
    return overrides





