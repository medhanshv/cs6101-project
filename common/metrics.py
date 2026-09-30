"""NDCG@k like in the paper (eq. 2 and 3) and a paired t-test.

Not using sklearn's ndcg_score on purpose, it uses gain y instead of 2^y - 1.
"""
import numpy as np
from scipy import stats

from .data import group_sizes

ZERO_QUERY_VALUES = {"one": 1.0, "zero": 0.0, "skip": np.nan}


def dcg_at_k(labels_in_rank_order, k):
    """gain 2^y - 1, discount 1/log2(1 + rank), rank starts at 1"""
    gains = 2.0 ** np.asarray(labels_in_rank_order[:k], dtype=np.float64) - 1.0
    ranks = np.arange(1, len(gains) + 1)
    return float(np.sum(gains / np.log2(1 + ranks)))


def ndcg_at_k(scores, labels, qid, k, zero_query="one"):
    """NDCG@k of every query, and the mean.

    The whole list of a query is sorted by score (stable sort, so ties stay in input order)
    and then DCG and ideal DCG are both cut at k.

    If all labels of a query are 0 the ideal DCG is 0 and NDCG is undefined. zero_query
    decides what we do: "one" counts it as 1 (same as LightGBM), "zero" as 0, and "skip"
    puts NaN and leaves it out of the mean.
    """
    if zero_query not in ZERO_QUERY_VALUES:
        raise ValueError(f"zero_query must be one of {list(ZERO_QUERY_VALUES)}")
    scores, labels = np.asarray(scores), np.asarray(labels)
    sizes = group_sizes(qid)
    per_query = np.empty(len(sizes))
    start = 0
    for i, n in enumerate(sizes):
        s, y = scores[start:start + n], labels[start:start + n]
        start += n
        ideal = dcg_at_k(np.sort(y)[::-1], k)
        if ideal == 0:
            per_query[i] = ZERO_QUERY_VALUES[zero_query]
        else:
            order = np.argsort(-s, kind="stable")
            per_query[i] = dcg_at_k(y[order], k) / ideal
    return per_query, float(np.nanmean(per_query))


def paired_ttest(per_query_a, per_query_b):
    """two sided paired t-test, returns (t, p). NaNs from skipped queries are ignored"""
    result = stats.ttest_rel(per_query_a, per_query_b, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)
