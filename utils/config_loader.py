# utils/config_loader.py

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict, Set, Tuple


def _explicit_dests(parser: ArgumentParser) -> Set[str]:
    """
    Return the set of argparse 'dest' names that the user explicitly set on the CLI.

    We detect this by inspecting sys.argv and mapping option strings to parser actions.
    This is much more reliable than comparing values to defaults (especially when defaults are None).
    """
    explicit: Set[str] = set()
    argv = sys.argv[1:]
    i = 0
    opt_map = parser._option_string_actions  # option_string -> action

    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("-"):
            i += 1
            continue

        # Support --foo=bar
        if tok.startswith("--") and "=" in tok:
            opt, _val = tok.split("=", 1)
            action = opt_map.get(opt)
            if action is not None:
                explicit.add(action.dest)
            i += 1
            continue

        action = opt_map.get(tok)
        if action is None:
            i += 1
            continue

        explicit.add(action.dest)

        # If this option consumes a following value, skip it
        # Most actions use 1 arg; nargs can be 0 (store_true) or many.
        nargs = getattr(action, "nargs", None)
        if nargs in (0, None):
            # nargs None means "one argument" for store actions; but store_true has nargs=0
            # So: if it's store_true/store_false, don't consume next token.
            if action.__class__.__name__ in ("_StoreTrueAction", "_StoreFalseAction"):
                i += 1
            else:
                # consumes 1 value if present and not another option
                if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                    i += 2
                else:
                    i += 1
        elif isinstance(nargs, int):
            i += 1 + nargs
        else:
            # '*', '+', '?'
            i += 1
            while i < len(argv) and not argv[i].startswith("-"):
                i += 1

    return explicit


def _flatten_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten your nested config style into a single dict of args-like keys.

    Supports:
      - {"args": {...}} legacy wrapper
      - {"train": {...}, "model": {...}, "eval": {...}, ...} nested blocks
      - master configs: {"defaults": {...}, "runs": [...]} (we fall back to defaults)
    """
    # Legacy wrapper
    if "args" in cfg and isinstance(cfg["args"], dict):
        cfg = cfg["args"]

    # Master config support (lightweight): if user points at master, use defaults only
    if "defaults" in cfg and isinstance(cfg["defaults"], dict):
        # If there is an explicit run selection mechanism later, handle it in main.py.
        cfg = cfg["defaults"]

    flat: Dict[str, Any] = {}

    # Copy top-level scalars first (experiment, model_name, run_name, etc.)
    for k, v in cfg.items():
        if isinstance(v, dict):
            continue
        flat[k] = v

    # Known nested blocks
    for section in ("train", "eval", "data"):
        sec = cfg.get(section, None)
        if isinstance(sec, dict):
            for k, v in sec.items():
                flat[k] = v

    # model block: avoid keeping it under key "model" (conflicts with args.model selector)
    model_sec = cfg.get("model", None)
    if isinstance(model_sec, dict):
        flat["model_cfg"] = model_sec  # keep original dict for debugging if needed
        for k, v in model_sec.items():
            flat[k] = v

    # Also support "param_counts" pass-through if present (not used by training, but handy)
    if "param_counts" in cfg:
        flat["param_counts"] = cfg["param_counts"]

    return flat


def parse_args_with_config(
    parser: ArgumentParser,
    default_config: str = "",
) -> Namespace:
    """
    Extend parser with --config (if not already present), parse CLI,
    then load JSON config and merge into args.

    Merge rule:
      - CLI explicitly provided options ALWAYS win.
      - Otherwise values come from the JSON.
      - JSON can be:
          * {"args": {...}} (legacy)
          * nested blocks: {"train": {...}, "model": {...}, "eval": {...}}
          * master: {"defaults": {...}, "runs": [...]} (uses defaults only)
    """
    # Add --config only if not already present
    if "--config" not in parser._option_string_actions:
        parser.add_argument(
            "--config",
            type=str,
            default=default_config,
            help="Optional JSON config file",
        )
    else:
        # Respect a non-empty default_config if caller passed it
        if default_config:
            parser.set_defaults(config=default_config)

    explicit = _explicit_dests(parser)
    args = parser.parse_args()

    # If no config specified and no non-empty default, just return
    cfg_path = getattr(args, "config", "") or ""
    if not cfg_path:
        return args

    path = Path(cfg_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with path.open("r") as f:
        cfg = json.load(f)

    cfg_flat = _flatten_cfg(cfg)

    # Merge: CLI explicit wins; otherwise config fills in (even if parser didn't define the arg)
    for k, v in cfg_flat.items():
        if k == "config":
            continue
        if k in explicit:
            continue
        setattr(args, k, v)

    return args

