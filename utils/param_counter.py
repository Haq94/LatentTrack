# utils/param_counter.py

import torch

def count_parameters(model: torch.nn.Module, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def count_test_parameters(
    model: torch.nn.Module,
    exclude_substrings=None,
    trainable_only: bool = True,
):
    """
    Count parameters that are used at test time.

    exclude_substrings: list of substrings; any parameter whose name
    contains *any* of these substrings will be excluded. This is where
    we drop q/encoder/posterior networks used only during training.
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
