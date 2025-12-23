# data/jena_climate.py
from __future__ import annotations

import csv
import io
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import IterableDataset

try:
    # py3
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
    """
    Ensures the Jena zip exists at root/JENA_ZIP_NAME and returns its path.
    """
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
    """
    Ensures the CSV exists at root/JENA_CSV_NAME by extracting the zip if needed.
    Returns the CSV path.
    """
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
        # Some zips might contain a slightly different internal name — search for csv.
        candidates = list(root.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No CSV found after extraction in {root}")
        csv_path = candidates[0]
    return csv_path


def _count_rows(csv_path: Path) -> int:
    """
    Counts data rows (excluding header). The file is large; we do a fast line count.
    """
    # universal newline reading
    with csv_path.open("rb") as f:
        # count '\n'
        n = 0
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            n += chunk.count(b"\n")
    # first line is header
    return max(n - 1, 0)


def _read_header(csv_path: Path) -> List[str]:
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    return header


def _feature_indices(header: Sequence[str], target_col: str, drop_cols: Sequence[str]) -> Tuple[List[int], int]:
    """
    Returns (x_cols, y_col) indices into the CSV row array (by header position).
    """
    name_to_idx = {h: i for i, h in enumerate(header)}
    if target_col not in name_to_idx:
        raise ValueError(f"target_col='{target_col}' not found. Available: {list(header)[:10]} ...")
    y_idx = name_to_idx[target_col]

    drop_set = set(drop_cols)
    drop_set.add(target_col)  # do not include target in x by default

    x_cols = []
    for i, h in enumerate(header):
        if h in drop_set:
            continue
        x_cols.append(i)

    if len(x_cols) == 0:
        raise ValueError("No feature columns left after dropping. Check drop_cols/target_col.")
    return x_cols, y_idx


def _compute_or_load_stats(
    csv_path: Path,
    cache_path: Path,
    *,
    x_cols: Sequence[int],
    row_start: int,
    row_end: int,
    downsample: int,
) -> JenaStats:
    """
    Computes mean/std over [row_start, row_end) for selected feature columns
    (after downsampling), or loads from cache_path if it exists.
    """
    if cache_path.exists():
        arr = np.load(cache_path)
        return JenaStats(mean=arr["mean"], std=arr["std"])

    # streaming mean/std (Welford)
    mean = np.zeros(len(x_cols), dtype=np.float64)
    m2 = np.zeros(len(x_cols), dtype=np.float64)
    count = 0

    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header
        for i, row in enumerate(reader):
            idx = i  # data row index starting at 0
            if idx < row_start:
                continue
            if idx >= row_end:
                break
            if downsample > 1 and (idx - row_start) % downsample != 0:
                continue

            # parse features
            x = np.array([float(row[j]) for j in x_cols], dtype=np.float64)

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
    np.savez(cache_path, mean=mean.astype(np.float32), std=std.astype(np.float32))
    return JenaStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


class JenaClimate(IterableDataset):
    """
    Jena Climate streaming dataset.

    Yields (X_t, Y_t, t) compatible with your SyntheticE1:
      X_t: (N_t, D_x) float32
      Y_t: (N_t, 1)   float32
      t  : (1,)       long   (1-indexed time step counter)

    Notes on "N_t":
      - The raw dataset has one observation per timestamp.
      - To keep your pipeline unchanged, we group consecutive rows into sets of size N_t.
        So each yielded item corresponds to a small *set* of consecutive timepoints.

    Target definition:
      - y_t is the target_col at (current_row + horizon) predicted from x at current_row.
      - horizon=1 is "next-step prediction" (next 10-min sample if downsample=1).

    Splits:
      - default: train=0.7, val=0.1, test=0.2 using time-order (no shuffle).
    """

    def __init__(
        self,
        root: str = "data_cache/jena",
        *,
        split: str = "train",
        url: str = JENA_DEFAULT_URL,
        target_col: str = "T (degC)",
        drop_cols: Sequence[str] = ("Date Time",),
        horizon: int = 1,
        N_t: int = 1,
        downsample: int = 1,
        standardize: bool = True,
        split_fracs: Tuple[float, float, float] = (0.7, 0.1, 0.2),
        seed: int = 0,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split.lower()
        self.url = url

        self.target_col = target_col
        self.drop_cols = tuple(drop_cols)
        self.horizon = int(horizon)
        if self.horizon < 0:
            raise ValueError("horizon must be >= 0")

        self.N_t = int(N_t)
        if self.N_t <= 0:
            raise ValueError(f"N_t must be positive. Got {self.N_t}")

        self.downsample = int(downsample)
        if self.downsample <= 0:
            raise ValueError("downsample must be >= 1")

        self.standardize = bool(standardize)
        self.split_fracs = split_fracs
        self.seed = int(seed)

        # Ensure data is present
        _download_if_needed(self.root, url=self.url)
        self.csv_path = _extract_if_needed(self.root)

        # Metadata
        self.header = _read_header(self.csv_path)
        self.x_cols, self.y_col = _feature_indices(self.header, self.target_col, self.drop_cols)
        self.D_x = len(self.x_cols)

        # Determine split row ranges (time-ordered)
        n_rows = _count_rows(self.csv_path)

        a, b, c = split_fracs
        if not math.isclose(a + b + c, 1.0, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(f"split_fracs must sum to 1. Got {split_fracs}")

        n_train = int(n_rows * a)
        n_val = int(n_rows * b)
        # remainder goes to test
        n_test = n_rows - n_train - n_val

        if self.split == "train":
            self.row_start, self.row_end = 0, n_train
        elif self.split == "val":
            self.row_start, self.row_end = n_train, n_train + n_val
        elif self.split == "test":
            self.row_start, self.row_end = n_train + n_val, n_train + n_val + n_test
        else:
            raise ValueError("split must be one of: 'train', 'val', 'test'")

        # We need room for horizon: x at i, y at i+horizon
        # So the last usable x row is row_end - horizon - 1
        self.usable_end = max(self.row_start, self.row_end - self.horizon)
        if self.usable_end <= self.row_start:
            raise RuntimeError(f"Split '{self.split}' too small after horizon={self.horizon}")

        # Stats computed on TRAIN split only (standard practice)
        self.stats_cache = self.root / "stats" / f"stats_train_ds{self.downsample}_x{self.D_x}.npz"
        self.train_stats = _compute_or_load_stats(
            self.csv_path,
            self.stats_cache,
            x_cols=self.x_cols,
            row_start=0,
            row_end=n_train,
            downsample=self.downsample,
        )

    def __len__(self) -> int:
        # Number of *sets* we can produce in this split (grouped by N_t)
        n = self.usable_end - self.row_start
        return max(n // self.N_t, 0)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Streaming iteration without loading entire CSV into RAM.
        """
        # We will maintain a small rolling buffer to handle horizon and grouping.
        # Strategy:
        #   - Read rows in the split range into a queue of parsed floats
        #   - For each base index i, form x from row i and y from row i+horizon
        #   - Group consecutive (x,y) into sets of N_t
        x_buf: List[np.ndarray] = []
        y_buf: List[float] = []

        # We'll parse only within [row_start, row_end) plus horizon tail needed for labels.
        # But for simplicity, we read until row_end (and read horizon rows beyond) to form y.
        read_stop = min(self.row_end + self.horizon, _count_rows(self.csv_path))

        # read csv
        with self.csv_path.open("r", newline="") as f:
            reader = csv.reader(f)
            _ = next(reader)  # header

            rows: List[List[str]] = []
            for i, row in enumerate(reader):
                if i < self.row_start:
                    continue
                if i >= read_stop:
                    break
                # downsample applies to x rows (base index). We still need y at i+horizon,
                # but easiest is to keep all rows and apply downsample when selecting base indices.
                rows.append(row)

        # rows are now indexed from self.row_start
        # Build (x_i, y_{i+horizon}) pairs
        n_local = len(rows)
        # local base indices that correspond to global indices in [row_start, usable_end)
        local_usable_end = self.usable_end - self.row_start

        t_counter = 1
        base_indices = range(0, local_usable_end)

        for bi in base_indices:
            gi = self.row_start + bi  # global row index (data rows, 0-based)
            if self.downsample > 1 and (gi - self.row_start) % self.downsample != 0:
                continue

            xi_row = rows[bi]
            yi_row = rows[bi + self.horizon] if (bi + self.horizon) < n_local else None
            if yi_row is None:
                break

            x = np.array([float(xi_row[j]) for j in self.x_cols], dtype=np.float32)
            y = float(yi_row[self.y_col])

            if self.standardize:
                x = (x - self.train_stats.mean) / self.train_stats.std

            x_buf.append(x)
            y_buf.append(y)

            if len(x_buf) == self.N_t:
                X = torch.from_numpy(np.stack(x_buf, axis=0))               # (N_t, D_x)
                Y = torch.from_numpy(np.array(y_buf, dtype=np.float32)[:, None])  # (N_t, 1)
                t = torch.tensor([t_counter], dtype=torch.long)

                yield X, Y, t

                x_buf.clear()
                y_buf.clear()
                t_counter += 1
