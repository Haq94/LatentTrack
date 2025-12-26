# data/jena_climate.py
from __future__ import annotations

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple, Optional
from collections import deque

import numpy as np
import torch
from torch.utils.data import IterableDataset

try:
    from urllib.request import urlretrieve
except Exception:  # pragma: no cover
    urlretrieve = None


JENA_DEFAULT_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
JENA_ZIP_NAME = "jena_climate_2009_2016.csv.zip"
JENA_CSV_NAME = "jena_climate_2009_2016.csv"


@dataclass
class JenaStats:
    mean: np.ndarray  # (D_x,)
    std: np.ndarray   # (D_x,)


def _download_if_needed(root: Path, url: str = JENA_DEFAULT_URL) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / JENA_ZIP_NAME
    if zip_path.exists():
        return zip_path
    if urlretrieve is None:
        raise RuntimeError("urllib.request.urlretrieve not available in this environment.")
    print(f"[JenaClimate] Downloading: {url}")
    urlretrieve(url, str(zip_path))
    return zip_path


def _extract_if_needed(root: Path) -> Path:
    csv_path = root / JENA_CSV_NAME
    if csv_path.exists():
        return csv_path

    zip_path = root / JENA_ZIP_NAME
    if not zip_path.exists():
        raise FileNotFoundError(f"Expected zip at {zip_path}. Download first.")

    print(f"[JenaClimate] Extracting: {zip_path.name}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(path=str(root))

    if not csv_path.exists():
        candidates = list(root.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No CSV found after extraction in {root}")
        csv_path = candidates[0]
    return csv_path


def _count_rows(csv_path: Path) -> int:
    with csv_path.open("rb") as f:
        n = 0
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            n += chunk.count(b"\n")
    return max(n - 1, 0)  # exclude header


def _read_header(csv_path: Path) -> List[str]:
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    return header


def _feature_indices(header: Sequence[str], target_col: str, drop_cols: Sequence[str]) -> Tuple[List[int], int]:
    name_to_idx = {h: i for i, h in enumerate(header)}
    if target_col not in name_to_idx:
        raise ValueError(f"target_col='{target_col}' not found.")
    y_idx = name_to_idx[target_col]

    drop_set = set(drop_cols)
    drop_set.add(target_col)

    x_cols = []
    for i, h in enumerate(header):
        if h in drop_set:
            continue
        x_cols.append(i)

    if len(x_cols) == 0:
        raise ValueError("No feature columns left after dropping.")
    return x_cols, y_idx


def _compute_or_load_stats(
    csv_path: Path,
    cache_path: Path,
    *,
    x_cols: Sequence[int],
    row_start: int,
    row_end: int,
    downsample: int,
    double: Optional[bool] = True,
) -> JenaStats:
    # choose dtype first (so cached loads can be cast consistently)
    data_dtype = np.float64 if double else np.float32

    if cache_path.exists():
        arr = np.load(cache_path)
        # IMPORTANT: cast to requested dtype in case cache was created with different precision
        mean = arr["mean"].astype(data_dtype, copy=False)
        std = arr["std"].astype(data_dtype, copy=False)
        return JenaStats(mean=mean, std=std)

    mean = np.zeros(len(x_cols), dtype=data_dtype)
    m2 = np.zeros(len(x_cols), dtype=data_dtype)
    count = 0

    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        _ = next(reader)  # header
        for i, row in enumerate(reader):
            if i < row_start:
                continue
            if i >= row_end:
                break
            if downsample > 1 and ((i - row_start) % downsample != 0):
                continue

            x = np.array([float(row[j]) for j in x_cols], dtype=data_dtype)

            count += 1
            delta = x - mean
            mean += delta / count
            delta2 = x - mean
            m2 += delta * delta2

    if count < 2:
        raise RuntimeError(f"Not enough rows to compute stats: count={count}")

    var = m2 / (count - 1)
    std = np.sqrt(np.maximum(var, 1e-12))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, mean=mean.astype(data_dtype), std=std.astype(data_dtype))
    return JenaStats(mean=mean.astype(data_dtype), std=std.astype(data_dtype))


class JenaClimate(IterableDataset):
    """
    Streaming Jena Climate dataset with a simple time split.

    - First int(N * train_frac) rows (time-ordered) are TRAIN.
    - Remaining rows are EVAL.
    - Standardization stats are computed on TRAIN prefix only (and reused for eval).
    - Each yielded item is a "set" of size N_t, so output matches your pipeline.

    Yields: (X, Y, t)
      X: (N_t, D_x) float64/float32 (double=True/False)
      Y: (N_t, 1)   float64/float32 (double=True/False)
      t: (1,)       int64 (set counter starting at 1)
    """

    def __init__(
        self,
        *,
        root: str = "data/jena_climate",
        url: str = JENA_DEFAULT_URL,
        mode: str = "train",                 # "train" or "eval"
        train_frac: float = 0.7,
        target_col: str = "T (degC)",
        drop_cols: Sequence[str] = ("Date Time",),
        horizon: int = 1,
        N_t: int = 1,
        downsample: int = 1,
        standardize: bool = True,
        double: Optional[bool] = True,
    ):
        super().__init__()
        self.double = bool(double)
        self.root = Path(root)
        self.url = url
        self.mode = str(mode).lower().strip()
        if self.mode not in ("train", "eval"):
            raise ValueError("mode must be 'train' or 'eval'")

        self.train_frac = float(train_frac)
        if not (0.0 < self.train_frac < 1.0):
            raise ValueError("train_frac must be in (0,1)")

        self.target_col = target_col
        self.drop_cols = tuple(drop_cols)

        self.horizon = int(horizon)
        if self.horizon < 0:
            raise ValueError("horizon must be >= 0")

        self.N_t = int(N_t)
        if self.N_t <= 0:
            raise ValueError("N_t must be positive")

        self.downsample = int(downsample)
        if self.downsample <= 0:
            raise ValueError("downsample must be >= 1")

        self.standardize = bool(standardize)

        _download_if_needed(self.root, url=self.url)
        self.csv_path = _extract_if_needed(self.root)

        self.header = _read_header(self.csv_path)
        self.x_cols, self.y_col = _feature_indices(self.header, self.target_col, self.drop_cols)
        self.D_x = len(self.x_cols)

        n_rows = _count_rows(self.csv_path)
        n_train = int(n_rows * self.train_frac)

        if self.mode == "train":
            self.row_start = 0
            self.row_end = n_train
        else:
            self.row_start = n_train
            self.row_end = n_rows

        self.usable_end = max(self.row_start, self.row_end - self.horizon)
        if self.usable_end <= self.row_start:
            raise RuntimeError(f"Split too small after horizon={self.horizon} (mode={self.mode})")

        # IMPORTANT: stats cache must include precision to avoid accidental reuse
        prec_tag = "f64" if self.double else "f32"
        self.stats_cache = self.root / "stats" / f"stats_train_ds{self.downsample}_x{self.D_x}_{prec_tag}.npz"

        self.train_stats = _compute_or_load_stats(
            self.csv_path,
            self.stats_cache,
            x_cols=self.x_cols,
            row_start=0,
            row_end=n_train,
            downsample=self.downsample,
            double=self.double,  # IMPORTANT
        )

    def __len__(self) -> int:
        n = self.usable_end - self.row_start
        return max(n // self.N_t, 0)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        data_dtype = np.float64 if self.double else np.float32
        look = deque(maxlen=self.horizon + 1)

        x_buf: List[np.ndarray] = []
        y_buf: List[float] = []
        t_counter = 1

        gi = -1  # global data row index (excluding header)

        with self.csv_path.open("r", newline="") as f:
            reader = csv.reader(f)
            _ = next(reader)  # header

            for row in reader:
                gi += 1

                if gi < self.row_start:
                    continue
                if gi >= self.row_end + self.horizon:
                    break

                look.append(row)
                if len(look) < (self.horizon + 1):
                    continue

                base_gi = gi - self.horizon
                if base_gi < self.row_start:
                    continue
                if base_gi >= self.usable_end:
                    break

                if self.downsample > 1 and ((base_gi - self.row_start) % self.downsample != 0):
                    continue

                x_row = look[0]
                y_row = look[self.horizon]

                x = np.array([float(x_row[j]) for j in self.x_cols], dtype=data_dtype)
                y = float(y_row[self.y_col])

                if self.standardize:
                    # train_stats is already cast to the requested dtype
                    x = (x - self.train_stats.mean) / self.train_stats.std

                x_buf.append(x)
                y_buf.append(y)

                if len(x_buf) == self.N_t:
                    X = torch.from_numpy(np.stack(x_buf, axis=0))  # (N_t, D_x)
                    Y = torch.from_numpy(np.asarray(y_buf, dtype=data_dtype)[:, None])  # (N_t, 1)
                    t = torch.tensor([t_counter], dtype=torch.long)

                    yield X, Y, t

                    x_buf.clear()
                    y_buf.clear()
                    t_counter += 1


if __name__ == "__main__":
    """
    Smoke test for JenaClimate.

    Checks:
      - dataset construction works (train + eval)
      - iteration yields (X, Y, t)
      - shapes are consistent
      - values are finite
    """
    from torch.utils.data import DataLoader
    import torch

    root = "data/jena_climate"
    train_frac = 0.7
    double = True

    print(f"\n=== Smoke test (double={double}) ===")
    common = dict(
        root=root,
        train_frac=train_frac,
        N_t=1,
        horizon=1,
        downsample=1,
        standardize=True,
        double=double,
    )

    ds_train = JenaClimate(mode="train", **common)
    ds_eval = JenaClimate(mode="eval", **common)

    print(f"[JenaClimate] D_x={ds_train.D_x} len(train)={len(ds_train)} len(eval)={len(ds_eval)}")

    for name, ds in [("train", ds_train), ("eval", ds_eval)]:
        loader = DataLoader(ds, batch_size=1, num_workers=0)
        for i, (x, y, t) in enumerate(loader):
            if i < 5:
                print(f"[{name} {i}] x={tuple(x.shape)} y={tuple(y.shape)} t={t.item()} dtype={x.dtype}")
            assert torch.isfinite(x).all(), f"Non-finite x encountered ({name})"
            assert torch.isfinite(y).all(), f"Non-finite y encountered ({name})"
            if i + 1 >= 20:
                break

    assert len(ds_train) > 0, "Train split produced 0 items (unexpected)."
    assert len(ds_eval) > 0, "Eval split produced 0 items (unexpected)."

    print("\n[JenaClimate] smoke test passed.")

