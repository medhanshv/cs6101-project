"""Percentile transforms on real documents in raw feature space."""
import numpy as np
from scipy.stats import rankdata

RAW_FEATURES = 700
LOG_CLIP = 30.0


def signed_log1p(raw):
    return np.clip(np.sign(raw) * np.log1p(np.abs(raw)), -LOG_CLIP, LOG_CLIP)


def fit_global(raw, sorted_train):
    """Sort each training column in a preallocated array or memory map."""
    for j in range(raw.shape[1]):
        sorted_train[:, j] = np.sort(raw[:, j])


def global_percentiles(raw, sorted_train):
    """Right-continuous empirical CDF, including the entire mass of each tie."""
    result = np.empty_like(raw)
    for j in range(raw.shape[1]):
        counts = np.searchsorted(sorted_train[:, j], raw[:, j], side="right")
        result[:, j] = counts / len(sorted_train)
    return result


def query_percentiles(raw):
    """Ascending average ranks across the rows of one complete query."""
    return ((rankdata(raw, method="average", axis=0) - 0.5) / len(raw)).astype(np.float32)


def write_features(raw, offsets, output, mode, sorted_train=None):
    """Write signed log1p and, for either extension, its percentile features."""
    width = raw.shape[1]
    if mode in ("baseline", "global"):
        for start in range(0, len(raw), 32768):
            end = min(start + 32768, len(raw))
            chunk = raw[start:end]
            output[start:end, :width] = signed_log1p(chunk)
            if mode == "global":
                output[start:end, width:] = global_percentiles(chunk, sorted_train)
    else:
        for start, end in zip(offsets[:-1], offsets[1:]):
            query = raw[start:end]
            output[start:end, :width] = signed_log1p(query)
            output[start:end, width:] = query_percentiles(query)
