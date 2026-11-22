"""Standalone Yahoo LTR Set 1 data loader; reuses ltr/data/cache when present.

No runtime imports from the original LTR project.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_svmlight_file
from torch.utils.data import DataLoader, Dataset

# ltr/dasalc-extensions/dasalc-residual-yahoo/data.py -> ltr/data
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
N_FEATURES = 700
SPLITS = ("train", "vali", "test")


def _count_lines(path: Path) -> int:
    n, last = 0, b"\n"
    with path.open("rb") as f:
        while block := f.read(2**24):
            n += block.count(b"\n")
            last = block[-1:]
    return n + (last != b"\n")


def _group_starts(qid: np.ndarray) -> np.ndarray:
    if len(qid) == 0:
        raise ValueError("empty query IDs")
    starts = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1]
    if len(starts) != len(np.unique(qid)):
        raise ValueError("query IDs are not contiguous")
    return starts


def _parse_svmlight(path: Path, n_features: int = N_FEATURES,
                    chunk_bytes: int = 256 * 2**20):
    """Matches original chunked LETOR parsing (one-based feature indexing)."""
    n_rows = _count_lines(path)
    X = np.zeros((n_rows, n_features), dtype=np.float32)
    y = np.zeros(n_rows, dtype=np.float64)
    qid = np.zeros(n_rows, dtype=np.int64)
    row = 0
    for offset in range(0, path.stat().st_size, chunk_bytes):
        Xc, yc, qc = load_svmlight_file(
            str(path), query_id=True, zero_based=False,
            n_features=n_features, dtype=np.float32,
            offset=offset, length=chunk_bytes
        )
        n = Xc.shape[0]
        if row + n <= n_rows:
            X[row:row+n] = Xc.toarray()
            y[row:row+n] = yc
            qid[row:row+n] = qc
        row += n
    if row != n_rows:
        raise ValueError(f"{path}: parsed {row} rows, expected {n_rows}")
    _group_starts(qid)
    return X, y, qid


def cache_path(data_dir: Path, split: str) -> Path:
    return data_dir / "cache" / f"yahoo_{split}.npz"


def load_split(data_dir: Path, split: str):
    """Use existing cached arrays; otherwise parse raw Yahoo Set 1 text."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    data_dir = Path(data_dir).expanduser().resolve()
    cached = cache_path(data_dir, split)
    if not cached.exists():
        raw = data_dir / "yahoo" / {"train": "set1.train.txt", "vali": "set1.valid.txt", "test": "set1.test.txt"}[split]
        if not raw.exists():
            raise FileNotFoundError(f"missing cache {cached} AND raw dataset {raw}")
        print(f"[data] parsing {raw}", flush=True)
        X, y, qid = _parse_svmlight(raw)
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cached, X=X, y=y, qid=qid)
    print(f"[data] loading {cached}", flush=True)
    with np.load(cached, allow_pickle=False) as f:
        X, y, qid = f["X"], f["y"], f["qid"]
    if X.shape[1] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} Yahoo Set 1 features; got {X.shape[1]}")
    _group_starts(qid)
    return X, y, qid


class QueryDataset(Dataset):
    """One item per query; training truncates to first 200 docs (no shuffle)."""

    def __init__(self, X, y, qid, max_list_size: int = 0):
        if len(X) != len(y) or len(y) != len(qid):
            raise ValueError("mismatched data lengths")
        self.X, self.y = X, y
        self.max_list_size = int(max_list_size)
        self.starts = _group_starts(np.asarray(qid))
        self.ends = np.r_[self.starts[1:], len(qid)]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start, end = int(self.starts[idx]), int(self.ends[idx])
        if self.max_list_size > 0:
            end = min(end, start + self.max_list_size)
        x = torch.from_numpy(np.asarray(self.X[start:end], dtype=np.float32))
        y = torch.from_numpy(np.asarray(self.y[start:end], dtype=np.float32))
        return x, y


def collate_queries(batch):
    b = len(batch)
    n = max(x.shape[0] for x, _ in batch)
    d = batch[0][0].shape[1]
    X = torch.zeros(b, n, d, dtype=torch.float32)
    y = torch.zeros(b, n, dtype=torch.float32)
    mask = torch.zeros(b, n, dtype=torch.bool)
    for i, (xi, yi) in enumerate(batch):
        l = xi.shape[0]
        X[i, :l] = xi
        y[i, :l] = yi
        mask[i, :l] = True
    return X, y, mask


def make_loader(dataset: Dataset, *, batch_size: int, shuffle: bool,
                num_workers: int = 0, pin_memory: bool = True):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_queries,
        pin_memory=pin_memory, persistent_workers=num_workers > 0,
        drop_last=False,
    )
