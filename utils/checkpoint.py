# utils/checkpoint.py

"""

Lightweight checkpoint utilities for LatentTrack + baselines.

Conventions
-----------
- A checkpoint is a dict saved via torch.save().
- Always include: format_version, kind, args (if available).

Supported kinds
---------------
- 'single'   : a single nn.Module (+ optional optimizer)
- 'ensemble' : a list of member state_dicts (+ optional list of optimizers)
- 'lt_bundle': LatentTrack bundle with keys enc/summ/lt (+ optional optimizer)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

FORMAT_VERSION = 1


def _safe_mkdir(p: Union[str, Path]) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_plain(obj: Any) -> Any:
    """Best-effort conversion to JSON-serializable Python types."""
    try:
        json.dumps(obj)
        return obj
    except Exception:
        if hasattr(obj, "__dict__"):
            return {k: _to_plain(v) for k, v in vars(obj).items()}
        if isinstance(obj, Path):
            return str(obj)
        return str(obj)


def save_checkpoint(path: Union[str, Path], payload: Dict[str, Any]) -> Path:
    path = Path(path)
    _safe_mkdir(path.parent)
    torch.save(payload, path)
    return path


def load_checkpoint(path: Union[str, Path], map_location=None) -> Dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)


def save_single(path, model, optimizer=None, *, args=None, metrics=None, epoch=None, extra=None) -> Path:
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": "single",
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "args": _to_plain(args) if args is not None else None,
        "metrics": _to_plain(metrics) if metrics is not None else None,
        "epoch": epoch,
        "extra": _to_plain(extra) if extra is not None else None,
    }
    return save_checkpoint(path, payload)


def load_single(ckpt, model, optimizer=None, *, strict=True) -> Dict[str, Any]:
    model.load_state_dict(ckpt["model_state"], strict=strict)
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def save_ensemble(path, members, optimizers=None, *, args=None, metrics=None, epoch=None, extra=None) -> Path:
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": "ensemble",
        "member_states": [m.state_dict() for m in members],
        "optimizer_states": [o.state_dict() for o in optimizers] if optimizers is not None else None,
        "args": _to_plain(args) if args is not None else None,
        "metrics": _to_plain(metrics) if metrics is not None else None,
        "epoch": epoch,
        "extra": _to_plain(extra) if extra is not None else None,
    }
    return save_checkpoint(path, payload)


def load_ensemble(ckpt, members, optimizers=None, *, strict=True) -> Dict[str, Any]:
    states = ckpt["member_states"]
    if len(states) != len(members):
        raise ValueError(f"Checkpoint has {len(states)} members but model has {len(members)}")
    for m, sd in zip(members, states):
        m.load_state_dict(sd, strict=strict)
    if optimizers is not None and ckpt.get("optimizer_states") is not None:
        opt_states = ckpt["optimizer_states"]
        if len(opt_states) != len(optimizers):
            raise ValueError(f"Checkpoint has {len(opt_states)} opt states but got {len(optimizers)}")
        for o, osd in zip(optimizers, opt_states):
            o.load_state_dict(osd)
    return ckpt


def save_lt_bundle(path, *, lt, enc, summ, optimizer=None, args=None, cfg=None, metrics=None, epoch=None, extra=None) -> Path:
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": "lt_bundle",
        "lt_state": lt.state_dict(),
        "enc_state": enc.state_dict(),
        "summ_state": summ.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "args": _to_plain(args) if args is not None else None,
        "cfg": _to_plain(cfg) if cfg is not None else None,
        "metrics": _to_plain(metrics) if metrics is not None else None,
        "epoch": epoch,
        "extra": _to_plain(extra) if extra is not None else None,
    }
    return save_checkpoint(path, payload)


def load_lt_bundle(ckpt, *, lt, enc, summ, optimizer=None, strict=True) -> Dict[str, Any]:
    lt.load_state_dict(ckpt["lt_state"], strict=strict)
    enc.load_state_dict(ckpt["enc_state"], strict=strict)
    summ.load_state_dict(ckpt["summ_state"], strict=strict)
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt
