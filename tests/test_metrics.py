import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so pytest finds common/

import lightgbm as lgb
import numpy as np
import pytest

from common.metrics import ndcg_at_k

# Labels [3, 2, 0, 1] in predicted order:
#   DCG@4  = 7/log2(2) + 3/log2(3) + 0/log2(4) + 1/log2(5)
#   IDCG@4 = 7/log2(2) + 3/log2(3) + 1/log2(4) + 0/log2(5)   -> NDCG@4 = 0.99262
HAND_NDCG4 = (7 + 3 / np.log2(3) + 1 / np.log2(5)) / (7 + 3 / np.log2(3) + 1 / np.log2(4))
LABELS = np.array([3, 2, 0, 1])
SCORES = np.array([4.0, 3.0, 2.0, 1.0])


def test_hand_computed_example():
    qid = np.zeros(4)
    per_query, mean = ndcg_at_k(SCORES, LABELS, qid, k=4)
    assert mean == pytest.approx(0.99262, abs=5e-6)
    assert mean == pytest.approx(HAND_NDCG4, abs=1e-12)
    assert ndcg_at_k(SCORES, LABELS, qid, k=2)[1] == pytest.approx(1.0)


def test_ties_keep_input_order():
    # all scores equal, stable sort keeps input order, so same answer as above
    per_query, mean = ndcg_at_k(np.zeros(4), LABELS, np.zeros(4), k=4)
    assert mean == pytest.approx(HAND_NDCG4, abs=1e-12)


@pytest.mark.parametrize("zero_query, expected", [("one", 1.0), ("zero", 0.0), ("skip", np.nan)])
def test_all_zero_query(zero_query, expected):
    scores = np.r_[SCORES, [0.3, 0.2, 0.1]]
    labels = np.r_[LABELS, [0, 0, 0]]  # 2nd query has only 0 labels
    qid = np.r_[[1, 1, 1, 1], [2, 2, 2]]
    per_query, mean = ndcg_at_k(scores, labels, qid, k=10, zero_query=zero_query)
    assert per_query[0] == pytest.approx(HAND_NDCG4)
    if zero_query == "skip":
        assert np.isnan(per_query[1])
        assert mean == pytest.approx(HAND_NDCG4)  # skipped query not in the mean
    else:
        assert per_query[1] == expected
        assert mean == pytest.approx((HAND_NDCG4 + expected) / 2)


def random_ltr(rng, n_queries, n_features=10):
    sizes = rng.integers(1, 30, size=n_queries)  # some lists shorter than k
    qid = np.repeat(np.arange(n_queries), sizes)
    X = rng.normal(size=(len(qid), n_features))
    y = rng.integers(0, 5, size=len(qid)).astype(float)
    return X, y, qid, sizes


def test_matches_lightgbm_validation_ndcg():
    rng = np.random.default_rng(0)
    X_tr, y_tr, qid_tr, sizes_tr = random_ltr(rng, 100)
    X_va, y_va, qid_va, sizes_va = random_ltr(rng, 40)
    y_va[np.isin(qid_va, [0, 1, 2])] = 0  # a few queries with only 0 labels
    for q in range(3, 10):  # force ties: copy doc 0's features onto doc 1, give them different labels
        rows = np.flatnonzero(qid_va == q)
        if len(rows) >= 2:
            X_va[rows[1]] = X_va[rows[0]]
            y_va[rows[:2]] = [0, 4]

    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [1, 5, 10],
              "deterministic": True, "force_row_wise": True, "seed": 42, "verbosity": -1}
    train_set = lgb.Dataset(X_tr, y_tr, group=sizes_tr)
    vali_set = lgb.Dataset(X_va, y_va, group=sizes_va, reference=train_set)
    evals = {}
    booster = lgb.train(params, train_set, num_boost_round=20, valid_sets=[vali_set],
                        valid_names=["vali"], callbacks=[lgb.record_evaluation(evals)])

    scores = booster.predict(X_va)
    for k in (1, 5, 10):
        ours = ndcg_at_k(scores, y_va, qid_va, k, zero_query="one")[1]
        theirs = evals["vali"][f"ndcg@{k}"][-1]
        assert abs(ours - theirs) < 1e-6, f"NDCG@{k}: ours {ours:.8f} vs LightGBM {theirs:.8f}"
