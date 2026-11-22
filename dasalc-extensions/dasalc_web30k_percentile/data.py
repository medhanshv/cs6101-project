"""Read Fold 1 in LETOR file order and cache disk-backed transformed arrays."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.datasets import load_svmlight_file
import torch
from torch.utils.data import DataLoader, Dataset

from common import CACHE
from features import RAW_FEATURES, fit_global, write_features

CACHE_VERSION = 1
FIT_SPLITS = ("train", "vali")


def source_id(path):
    path = path.resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def data_sources(fold):
    return {split: source_id(fold / f"{split}.txt") for split in FIT_SPLITS}


def key(metadata):
    return sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def count_lines(path):
    count, last = 0, b"\n"
    with path.open("rb") as handle:
        while block := handle.read(16 * 2**20):
            count += block.count(b"\n")
            last = block[-1:]
    return count + (last != b"\n")


def parse_split(source, work):
    path = Path(source["path"])
    count = count_lines(path)
    if not count:
        raise ValueError(f"Empty split: {path}")
    raw = np.lib.format.open_memmap(
        work / "raw.npy", mode="w+", dtype=np.float32, shape=(count, RAW_FEATURES)
    )
    labels = np.empty(count, dtype=np.float32)
    qids = np.empty(count, dtype=np.int64)
    row = 0
    print(f"[cache] Parsing {path}", flush=True)
    # Pass complete lines to the parser and bound the sparse working set.
    with path.open("rb") as handle:
        while block := handle.read(32 * 2**20):
            if not block.endswith(b"\n"):
                block += handle.readline()
            matrix, y, qid = load_svmlight_file(
                io.BytesIO(block), query_id=True, zero_based=False,
                n_features=RAW_FEATURES, dtype=np.float32,
            )
            end = row + matrix.shape[0]
            if end > count or len(qid) != len(y):
                raise ValueError(f"Invalid qids or row count in {path}")
            if not np.isfinite(matrix.data).all() or not np.isfinite(y).all() or (y < 0).any():
                raise ValueError(f"Invalid features or relevance labels in {path}")
            raw[row:end] = matrix.toarray()
            labels[row:end] = y
            qids[row:end] = qid
            row = end
    if row != count or source_id(path) != source:
        raise ValueError(f"Row count mismatch or source changed during parsing: {path}")
    offsets = np.r_[0, np.flatnonzero(qids[1:] != qids[:-1]) + 1, count]
    ids = qids[offsets[:-1]]
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Noncontiguous queries in {path}")
    return raw, labels, offsets, ids


def global_fit(train_source, raw=None):
    metadata = {"version": CACHE_VERSION, "train": train_source}
    directory = CACHE / "global_fit"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{key(metadata)}.npy"
    if not destination.is_file():
        if raw is None:
            raise FileNotFoundError("Global percentile fit missing. Prepare training features first.")
        print("[cache] Fitting global percentiles on the complete training split", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            path = Path(temporary) / destination.name
            fitted = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=raw.shape, fortran_order=True
            )
            fit_global(raw, fitted)
            fitted.flush()
            del fitted
            path.replace(destination)
    return np.load(destination, mmap_mode="r")


def prepare_split(split, source, train_source, modes):
    """Build missing caches jointly, parsing a source at most once per call."""
    directories = {}
    for mode in modes:
        metadata = {"version": CACHE_VERSION, "source": source, "mode": mode}
        if mode == "global":
            metadata["fit"] = train_source
        directories[mode] = CACHE / mode / split / key(metadata)
    missing = [mode for mode, path in directories.items() if not path.is_dir()]
    if missing:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
            work = Path(temporary)
            raw, labels, offsets, ids = parse_split(source, work)
            for mode in missing:
                print(f"[cache] Transforming {split} with {mode} percentiles", flush=True)
                staged = work / mode
                staged.mkdir()
                output = np.lib.format.open_memmap(
                    staged / "features.npy", mode="w+", dtype=np.float32,
                    shape=(len(raw), 2 * RAW_FEATURES),
                )
                fitted = None
                if mode == "global":
                    fitted = global_fit(train_source, raw if split == "train" else None)
                write_features(raw, offsets, output, fitted)
                output.flush()
                del output, fitted
                np.save(staged / "labels.npy", labels)
                np.save(staged / "offsets.npy", offsets)
                np.save(staged / "qids.npy", ids)
                destination = directories[mode]
                destination.parent.mkdir(parents=True, exist_ok=True)
                staged.rename(destination)
            del raw
    return directories


def verify_disjoint(left, right):
    if np.intersect1d(left, right).size:
        raise ValueError("Fold 1 splits contain overlapping qids")


class QueryDataset(Dataset):
    def __init__(self, directory, limit=None):
        self.directory = directory
        self.features = self.labels = None
        self.offsets = np.load(directory / "offsets.npy")
        self.limit = limit

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        if self.features is None:
            # Each DataLoader worker opens the arrays locally.
            self.features = np.load(self.directory / "features.npy", mmap_mode="c")
            self.labels = np.load(self.directory / "labels.npy", mmap_mode="c")
        start, end = self.offsets[index:index + 2]
        if self.limit is not None:
            end = min(end, start + self.limit)
        return torch.from_numpy(self.features[start:end]), torch.from_numpy(self.labels[start:end])


def collate_queries(batch):
    size = len(batch)
    max_docs = max(len(y) for _, y in batch)
    features = torch.zeros(size, max_docs, batch[0][0].shape[1], dtype=torch.float32)
    labels = torch.zeros(size, max_docs, dtype=torch.float32)
    mask = torch.zeros(size, max_docs, dtype=torch.bool)
    for i, (x, y) in enumerate(batch):
        length = len(y)
        features[i, :length] = x
        labels[i, :length] = y
        mask[i, :length] = True
    return features, labels, mask


def make_loader(dataset, batch_size, device, *, shuffle=False, workers=0):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        collate_fn=collate_queries, pin_memory=device.type == "cuda",
        persistent_workers=workers > 0, drop_last=False,
    )
