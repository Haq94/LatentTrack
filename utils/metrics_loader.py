# utils/metrics_loader.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass
class RunRecord:
    run_dir: Path
    meta: Dict[str, Any]
    test: Dict[str, Any]          # scalars + series__ arrays
    trace: Dict[str, np.ndarray]  # step/loss/nll/kl/elbo if present


def _load_npz_dict(p: Path) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    with np.load(p, allow_pickle=True) as z:
        for k in z.files:
            v = z[k]
            # convert 0-d arrays to python scalars for convenience
            if isinstance(v, np.ndarray) and v.shape == ():
                data[k] = v.item()
            else:
                data[k] = v
    return data


def _safe_read_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _infer_meta_from_path(run_dir: Path) -> Dict[str, Any]:
    """
    Fallback if run_meta.json doesn't exist.
    Assumes something like: .../<experiment>/seed_<seed>/<model_name...>/
    """
    parts = list(run_dir.parts)
    meta: Dict[str, Any] = {}
    # seed
    for s in parts:
        if s.startswith("seed_"):
            try:
                meta["seed"] = int(s.replace("seed_", ""))
            except Exception:
                pass
    # experiment: parent of seed_* if present
    if "seed" in meta:
        try:
            seed_idx = [i for i, s in enumerate(parts) if s.startswith("seed_")][-1]
            if seed_idx - 1 >= 0:
                meta["experiment"] = parts[seed_idx - 1]
        except Exception:
            pass
    # model_name: leaf folder name
    meta["model_name"] = run_dir.name
    meta["structured"] = ("structured" in run_dir.name.lower())
    return meta


class MetricsLoader:
    def __init__(self, results_root: str | Path):
        self.root = Path(results_root)

    def iter_test_npz(self) -> Iterable[Path]:
        yield from self.root.rglob("test_metrics.npz")

    def load_run(self, test_npz_path: Path) -> RunRecord:
        run_dir = test_npz_path.parent

        test = _load_npz_dict(test_npz_path)

        trace_path = run_dir / "loss_curve_updates.npz"
        trace = _load_npz_dict(trace_path) if trace_path.exists() else {}

        meta = _safe_read_json(run_dir / "run_meta.json")
        if meta is None:
            meta = _infer_meta_from_path(run_dir)

        # convenience: promote headline scalars into meta if missing
        for k in ["mse", "rmse", "nll_pt", "nll_set", "var_tot", "var_ale", "var_epi", "cov1", "cov2"]:
            if k in test and k not in meta:
                meta[k] = float(test[k]) if np.isscalar(test[k]) else test[k]

        return RunRecord(run_dir=run_dir, meta=meta, test=test, trace=trace)

    def load_all(self) -> List[RunRecord]:
        runs: List[RunRecord] = []
        for p in self.iter_test_npz():
            try:
                runs.append(self.load_run(p))
            except Exception as e:
                print(f"[MetricsLoader] skip {p}: {e}")
        return runs

    @staticmethod
    def filter_runs(runs: List[RunRecord], **meta_equals: Any) -> List[RunRecord]:
        out: List[RunRecord] = []
        for r in runs:
            ok = True
            for k, v in meta_equals.items():
                if r.meta.get(k) != v:
                    ok = False
                    break
            if ok:
                out.append(r)
        return out

    @staticmethod
    def group_key(r: RunRecord, keys: Tuple[str, ...]) -> Tuple[Any, ...]:
        return tuple(r.meta.get(k) for k in keys)
