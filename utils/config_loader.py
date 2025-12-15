# utils/config_loader.py

import json
from argparse import ArgumentParser, Namespace
from typing import Any, Dict


def parse_args_with_config(
    parser: ArgumentParser,
    default_config: str = "",
) -> Namespace:
    """
    Extend an existing parser with --config and parse arguments.

    If --config=path/to/xxx.json is provided (or a non-empty default is given),
    we:
      1) load the JSON (expecting keys 'args' and 'param_counts'),
      2) use json['args'] as a baseline config,
      3) override ONLY those fields in 'args' for which the user did NOT
         explicitly pass a different value on the CLI.
    """
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Optional JSON config file (from print_param_table.py --save_json)",
    )

    args = parser.parse_args()

    # If no config specified and no non-empty default, just return
    if not args.config:
        return args

    # Load JSON config
    with open(args.config, "r") as f:
        cfg = json.load(f)

    # We only care about the 'args' section; ignore 'param_counts'
    cfg_args: Dict[str, Any] = cfg.get("args", cfg)

    # For each key from the JSON, only override if:
    #  - parser defines that arg, and
    #  - current value == parser default (i.e. user didn't override on CLI)
    for k, v in cfg_args.items():
        if not hasattr(args, k):
            continue
        default = parser.get_default(k)
        if getattr(args, k) == default:
            setattr(args, k, v)

    return args
