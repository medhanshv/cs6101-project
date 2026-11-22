"""Split-specific Web30K loading and document-aligned query batches."""
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from sklearn.datasets import load_svmlight_file
from torch.utils.data import Dataset, DataLoader


def read_svmlight(path, n_features, chunk_bytes=256 * 2**20):
    """Reads a LETOR (svmlight) file into dense arrays.

    Istella train is several GB, so we read it in pieces using the offset/length arguments
    of load_svmlight_file and copy each piece into one preallocated array.
    Careful: sklearn reads at least one line per piece, so pieces shorter than a line give
    duplicate rows. The row count check at the end catches that.
    """
    n_rows = count_lines(path)
    X = np.zeros((n_rows, n_features), dtype=np.float32)
    y = np.zeros(n_rows)
    qid = np.zeros(n_rows, dtype=np.int64)
    row = 0
    for offset in range(0, path.stat().st_size, chunk_bytes):
        Xc, yc, qc = load_svmlight_file(str(path), query_id=True, zero_based=False,
                                        n_features=n_features, dtype=np.float32,
                                        offset=offset, length=chunk_bytes)
        n = Xc.shape[0]
        if row + n <= n_rows:
            X[row:row + n] = Xc.toarray()
            y[row:row + n] = yc
            qid[row:row + n] = qc
        row += n
    if row != n_rows:
        raise ValueError(f"{path}: parsed {row} rows but the file has {n_rows} lines")
    return X, y, qid


def count_lines(path):
    n, last = 0, b"\n"
    with open(path, "rb") as f:
        while block := f.read(2**24):
            n += block.count(b"\n")
            last = block[-1:]
    return n + (last != b"\n")


class QueryDataset(Dataset):
    """One query per item, in original LETOR row order.

    If teacher_scores is supplied it is the concatenation of teacher scores over
    the *same truncated query lists* as this dataset; offsets are checked.
    """
    def __init__(self, X, y, qid, max_list_size=0, teacher_scores=None):
        if not (len(X) == len(y) == len(qid)) or len(qid) == 0:
            raise ValueError("invalid query-wise dataset")
        if X.shape[1] != 136:
            raise ValueError(f"Expected raw 136-D Web30K input; got {X.shape[1]}")
        self.X, self.y, self.qid = X, y, np.asarray(qid)
        self.max_list_size = int(max_list_size)
        self.starts = np.r_[0, np.flatnonzero(self.qid[1:] != self.qid[:-1]) + 1]
        self.ends = np.r_[self.starts[1:], len(self.qid)]
        if len(self.starts) != len(np.unique(self.qid)):
            raise ValueError("query ids are not contiguous")
        self.sizes = self.ends - self.starts
        if self.max_list_size > 0:
            self.sizes = np.minimum(self.sizes, self.max_list_size)
        self.offsets = np.r_[0, np.cumsum(self.sizes)]
        self.teacher_scores = teacher_scores
        if teacher_scores is not None and len(teacher_scores) != self.offsets[-1]:
            raise ValueError("Teacher prediction count does not match truncated lists")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        a = int(self.starts[idx]); b = a + int(self.sizes[idx])
        x = torch.from_numpy(np.array(self.X[a:b], dtype=np.float32, copy=True))
        y = torch.from_numpy(np.array(self.y[a:b], dtype=np.float32, copy=True))
        if self.teacher_scores is None:
            scores = None
        else:
            c, d = int(self.offsets[idx]), int(self.offsets[idx+1])
            scores = torch.from_numpy(np.asarray(self.teacher_scores[c:d], dtype=np.float32).copy())
        return idx, x, y, scores


def collate_queries(batch):
    B = len(batch); N = max(item[1].shape[0] for item in batch)
    d = batch[0][1].shape[1]
    X = torch.zeros((B, N, d), dtype=torch.float32)
    y = torch.zeros((B, N), dtype=torch.float32)
    mask = torch.zeros((B, N), dtype=torch.bool)
    teacher = torch.zeros((B, N), dtype=torch.float32) if batch[0][3] is not None else None
    ids = []
    for i, (qid_idx, xi, yi, ti) in enumerate(batch):
        n = len(yi); ids.append(qid_idx)
        X[i, :n] = xi; y[i, :n] = yi; mask[i, :n] = True
        if teacher is not None:
            if ti is None or len(ti) != n:
                raise ValueError("teacher/student documents are misaligned")
            teacher[i, :n] = ti
    return torch.tensor(ids, dtype=torch.int64), X, y, mask, teacher


def make_loader(ds, batch_size, shuffle=False, num_workers=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate_queries,
                      pin_memory=True, persistent_workers=(num_workers > 0), drop_last=False)


def prepare_split(data_dir, cache_dir, split):
    """Create an immutable mmap cache for just the requested split.

    Call under the launcher lock. The raw dataset and existing caches stay read-only.
    """
    from config import digest, file_sha256

    if split not in ("train", "vali", "test"):
        raise ValueError(f"Unknown split {split}")
    data_dir = Path(data_dir)
    raw = data_dir / "web30k" / "Fold1" / f"{split}.txt"
    legacy = data_dir / "cache" / f"web30k_{split}.npz"
    source = raw if raw.is_file() else legacy
    if not source.is_file():
        raise FileNotFoundError(f"Web30K Fold 1 {split} missing. Tried {raw} and {legacy}")
    fingerprint = digest({"source_sha256": file_sha256(source), "format": source.suffix,
                          "parser_version": 1})
    dest = Path(cache_dir) / "data" / split / fingerprint
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            arrays = load_split(dest)
            validate_split(arrays)
            return dest
        except (ValueError, OSError, EOFError):
            shutil.rmtree(dest)

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "arrays"
        folder.mkdir()
        if source == raw:
            arrays = read_svmlight(source, 136)
        else:
            with np.load(source, allow_pickle=False) as cache:
                arrays = tuple(cache[key] for key in ("X", "y", "qid"))
        validate_split(arrays)
        for key, array in zip(("X", "y", "qid"), arrays):
            np.save(folder / f"{key}.npy", array, allow_pickle=False)
        folder.replace(dest)
    return dest


def load_split(path):
    return tuple(np.load(Path(path) / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                 for key in ("X", "y", "qid"))


def validate_split(arrays):
    X, y, qid = arrays
    if (X.ndim != 2 or X.shape != (len(y), 136) or not len(y)
            or y.shape != qid.shape or y.ndim != 1 or X.dtype != np.float32):
        raise ValueError("Invalid Web30K split shapes or feature dtype")
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 4)):
        raise ValueError("Invalid Web30K relevance labels")
