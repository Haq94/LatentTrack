# utils/param_table.py

from __future__ import annotations
from typing import Dict, Any
import torch.nn as nn

from utils.param_counter import count_parameters, count_test_parameters


def compute_param_counts(models: Dict[str, nn.Module]) -> Dict[str, Dict[str, int]]:
    results: Dict[str, Dict[str, int]] = {}

    for name, m in models.items():
        total = int(count_parameters(m))

        if name == "LT":
            test_only = int(count_test_parameters(m, exclude_substrings=["posterior"]))
        elif name == "DSSM":
            test_only = int(count_test_parameters(m, exclude_substrings=["post_net"]))
        elif name == "VRNN":
            test_only = int(count_test_parameters(m, exclude_substrings=["enc"]))
        else:
            test_only = total

        results[name] = {"total_params": total, "test_params": test_only}

    return results
