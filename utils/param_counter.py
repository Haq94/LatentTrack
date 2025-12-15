# utils/param_counter.py

import torch
from torch import nn

def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def count_test_parameters(
    model: nn.Module,
    exclude_substrings=None,
    trainable_only: bool = True,
) -> int:
    """
    Count parameters that are *used at test time*.

    Args:
        model: nn.Module (can be a composite wrapper).
        exclude_substrings: list of substrings in parameter names to EXCLUDE
                            (e.g. ["posterior", "post_net", "enc"] for q-networks).
        trainable_only: if True, ignore frozen params.

    Example:
        - For LatentTrack: exclude_substrings=["posterior"]
        - For DSSM:        exclude_substrings=["post_net"]
        - For VRNN:        exclude_substrings=["enc"]
    """
    if exclude_substrings is None:
        exclude_substrings = []

    total = 0
    for name, p in model.named_parameters():
        if trainable_only and not p.requires_grad:
            continue
        if any(sub in name for sub in exclude_substrings):
            continue
        total += p.numel()
    return total
