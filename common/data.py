"""Loads the LETOR datasets (Web30K, Yahoo, Istella) into dense numpy arrays.

Every split is (X, y, qid). X has the raw features as float32 (no scaling here, each model
does its own), y the relevance labels, qid the query ids. Rows of one query are always next
to each other. Parsed files are saved in data/cache/ so we only parse once.
"""
from pathlib import Path

import numpy as np
from sklearn.datasets import dump_svmlight_file, load_svmlight_file

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"
SPLITS = ("train", "vali", "test")

# paths are relative to the repo root; change them if your unzipped folders look different
DATASETS = {
    "web30k": {
        "n_features": 136,
        "files": {"train": "data/web30k/Fold1/train.txt",
                  "vali": "data/web30k/Fold1/vali.txt",
                  "test": "data/web30k/Fold1/test.txt"},
    },
    "yahoo": {
        "n_features": 700,
        "files": {"train": "data/yahoo/set1.train.txt",
                  "vali": "data/yahoo/set1.valid.txt",
                  "test": "data/yahoo/set1.test.txt"},
    },
    "istella": {
        "n_features": 220,
        "files": {"train": "data/istella/full/train.txt",
                  "test": "data/istella/full/test.txt"},
        # istella has no vali file, so we take 2318 random train queries (table 1 of the paper)
        "vali_from_train": {"n_queries": 2318, "seed": 42},
    },
    "tiny": {  # fake data for quick testing, see make_tiny()
        "n_features": 20,
        "files": {"train": "data/tiny/train.txt",
                  "vali": "data/tiny/vali.txt",
                  "test": "data/tiny/test.txt"},
    },
}

# (#queries, #docs) per split from table 1 of the paper, only used for the printout
TABLE1 = {
    "web30k": {"train": (18_919, 2_270_296), "vali": (6_306, 747_218), "test": (6_306, 753_611)},
    "yahoo": {"train": (19_944, 473_134), "vali": (2_994, 71_083), "test": (6_983, 165_660)},
    "istella": {"train": (20_901, 6_587_822), "vali": (2_318, 737_803), "test": (9_799, 3_129_004)},
}


def cache_path(name, split):
    return CACHE_DIR / f"{name}_{split}.npz"


def is_available(name):
    """already cached, or all the raw files are there"""
    cached = all(cache_path(name, s).exists() for s in SPLITS)
    return cached or all((ROOT / p).exists() for p in DATASETS[name]["files"].values())


def load_dataset(name):
    """returns {split: (X, y, qid)}, parses and caches the raw files the first time"""
    if not all(cache_path(name, s).exists() for s in SPLITS):
        build_cache(name)
    splits = {}
    for split in SPLITS:
        with np.load(cache_path(name, split)) as f:
            splits[split] = (f["X"], f["y"], f["qid"])
    return splits


def build_cache(name):
    cfg = DATASETS[name]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for split, rel_path in cfg["files"].items():
        print(f"parsing {rel_path} ...")
        X, y, qid = read_svmlight(ROOT / rel_path, cfg["n_features"])
        if split == "train" and "vali" not in cfg["files"]:
            vali = holdout_queries(qid, **cfg["vali_from_train"])
            np.savez(cache_path(name, "vali"), X=X[vali], y=y[vali], qid=qid[vali])
            X, y, qid = X[~vali], y[~vali], qid[~vali]
        group_sizes(qid)  # crash now rather than later if qids are not grouped
        np.savez(cache_path(name, split), X=X, y=y, qid=qid)
        del X, y, qid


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


def holdout_queries(qid, n_queries, seed):
    """mask of the rows belonging to n_queries randomly picked queries"""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.unique(qid), size=n_queries, replace=False)
    return np.isin(qid, chosen)


def group_sizes(qid):
    """rows per query in file order (what lightgbm wants as `group`).
    raises if the rows of some qid are not all next to each other"""
    qid = np.asarray(qid)
    starts = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(qid)])
    if len(sizes) != len(np.unique(qid)):
        raise ValueError("rows of some qid are not contiguous")
    return sizes


def print_summary(name, splits):
    """prints #queries, #docs and % of queries with only 0 labels, next to table 1"""
    paper = TABLE1.get(name, {})
    print(f"\n{name}: ours (paper Table 1)")
    print(f"{'split':<6} {'#queries':>20} {'#docs':>26} {'all-zero queries':>17}")
    for split, (X, y, qid) in splits.items():
        sizes = group_sizes(qid)
        n_q, n_d = len(sizes), len(y)
        max_label = np.maximum.reduceat(y, np.r_[0, np.cumsum(sizes)[:-1]])
        paper_q, paper_d = paper.get(split, (None, None))
        q = f"{n_q:,}" + (f" ({paper_q:,})" if paper_q else "")
        d = f"{n_d:,}" + (f" ({paper_d:,})" if paper_d else "")
        flag = "  <-- differs" if paper_q and (paper_q, paper_d) != (n_q, n_d) else ""
        print(f"{split:<6} {q:>20} {d:>26} {np.mean(max_label == 0):>16.1%}{flag}")
    if name == "istella":
        print("note: Istella vali is a random query split of train, so only #queries must match "
              "Table 1; #docs in train/vali depend on which queries were drawn.")
    print()


def make_tiny(out_dir=ROOT / "data" / "tiny", n_features=20, seed=0):
    """writes a small fake dataset in LETOR format, to test the pipeline without real data"""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n_features)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_qid = 1
    for split, n_queries in (("train", 200), ("vali", 50), ("test", 50)):
        sizes = rng.integers(5, 40, size=n_queries)
        qid = np.repeat(np.arange(first_qid, first_qid + n_queries), sizes)
        first_qid += n_queries
        X = rng.random((len(qid), n_features)).astype(np.float32)
        relevance = X @ w + rng.normal(scale=0.5, size=len(qid))
        y = np.digitize(relevance, np.quantile(relevance, [0.5, 0.75, 0.9, 0.97]))
        y[np.isin(qid, rng.choice(np.unique(qid), n_queries // 10, replace=False))] = 0  # real data has these too
        dump_svmlight_file(X, y, str(out_dir / f"{split}.txt"), query_id=qid, zero_based=False)
    for split in SPLITS:
        cache_path("tiny", split).unlink(missing_ok=True)
    print(f"wrote tiny dataset to {out_dir}")
