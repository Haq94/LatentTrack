# utils/trainer_return.py

from dataclasses import dataclass
from typing import Any, Dict, Optional
from pathlib import Path

@dataclass
class TrainReturn:
    """Lightweight return object for scripts/tests."""
    model: Any
    optimizer: Optional[Any]
    logs: Dict[str, float]
    test_metrics: Dict[str, float]
    ckpt_path: Optional[Path] = None


@dataclass
class MultiSeedTrainReturn:
    """
    TrainReturn for multiple seeds.
    Keeps per-seed TrainReturn objects (each includes its own ckpt_path, logs, metrics).
    """
    runs: Dict[int, TrainReturn]
