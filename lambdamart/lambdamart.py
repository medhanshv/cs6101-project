"""LambdaMART baseline using LightGBM's lambdarank objective.

Grid search from Appendix A of the paper. For every (num_leaves, learning_rate) pair we train
1000 rounds once and get the 300/500 round models with predict(num_iteration=...). Boosting
adds trees one by one, so the first 300 trees of the 1000 round model are exactly the 300
round model. That makes it 12 trainings instead of 36.

Model selection uses vali NDCG@5 only. Test numbers are just logged.

Saves to results/{dataset}/lambdamart/: grid.csv, best_scores_test.npy, best_metrics.json, model.txt

If a run dies halfway, running it again continues from grid.csv (use fresh=True / --fresh
to start over).

    python -m lambdamart.lambdamart --dataset web30k
    python -m lambdamart.lambdamart --dataset tiny --make-tiny
"""
import argparse
import itertools
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import data
from common.metrics import ZERO_QUERY_VALUES, ndcg_at_k

# everything not listed here is left at the LightGBM default
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [1, 5, 10],
    "deterministic": True,
    "force_row_wise": True,
    "seed": 42,
    "verbosity": -1,
}
GRID = {
    "num_leaves": [200, 500, 1000],
    "learning_rate": [0.01, 0.05, 0.1, 0.5],
    "num_iterations": [300, 500, 1000],
}
KS = (1, 5, 10)


def run(dataset, fresh=False):
    splits = data.load_dataset(dataset)
    data.print_summary(dataset, splits)
    out_dir = data.ROOT / "results" / dataset / "lambdamart"
    best = grid_search(splits, out_dir, fresh=fresh)
    print(f"saved results to {out_dir}")
    return best


def evaluate(scores, y, qid, zero_query="one"):
    return {f"ndcg@{k}": ndcg_at_k(scores, y, qid, k, zero_query)[1] for k in KS}


def grid_search(splits, out_dir, fresh=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "grid.csv"
    if fresh:
        csv_path.unlink(missing_ok=True)
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(int(r["num_leaves"]), float(r["learning_rate"])) for r in rows}

    # bin the training data once, then drop our dense copy (saves ~5.8 GB on Istella)
    X_train, y_train, qid_train = splits.pop("train")
    train_set = lgb.Dataset(X_train, y_train, group=data.group_sizes(qid_train), params=PARAMS)
    train_set.construct()
    del X_train

    n_rounds = max(GRID["num_iterations"])
    best = None
    for num_leaves, lr in itertools.product(GRID["num_leaves"], GRID["learning_rate"]):
        if (num_leaves, lr) in done:
            print(f"num_leaves={num_leaves} learning_rate={lr}: already in grid.csv, skipping")
            continue
        t0 = time.time()
        booster = lgb.train({**PARAMS, "num_leaves": num_leaves, "learning_rate": lr},
                            train_set, num_boost_round=n_rounds)
        print(f"num_leaves={num_leaves} learning_rate={lr}: trained {n_rounds} rounds "
              f"in {time.time() - t0:.0f}s")

        for n_iter in GRID["num_iterations"]:
            row = {"num_leaves": num_leaves, "learning_rate": lr, "num_iterations": n_iter}
            scores = {}
            for split in ("vali", "test"):
                X, y, qid = splits[split]
                scores[split] = booster.predict(X, num_iteration=n_iter)
                for metric, value in evaluate(scores[split], y, qid).items():
                    row[f"{split}_{metric}"] = value
            rows.append(row)
            print(f"  num_iterations={n_iter}: vali NDCG@5 = {row['vali_ndcg@5']:.4f}")
            if best is None or row["vali_ndcg@5"] > best["row"]["vali_ndcg@5"]:
                best = {"row": row, "booster": booster, "scores": scores}

        pd.DataFrame(rows).to_csv(csv_path, index=False)  # after every pair, so we can resume

    # max() keeps the first row on ties, i.e. grid order, same as a run that never crashed.
    # if that config was trained in an earlier (interrupted) run, retrain just that one.
    best_row = max(rows, key=lambda r: r["vali_ndcg@5"])
    config_of = lambda r: (int(r["num_leaves"]), float(r["learning_rate"]), int(r["num_iterations"]))
    if best is None or config_of(best["row"]) != config_of(best_row):
        config = {"num_leaves": int(best_row["num_leaves"]),
                  "learning_rate": float(best_row["learning_rate"])}
        n_iter = int(best_row["num_iterations"])  # plain int, json can't dump np.int64
        print(f"retraining best config from grid.csv: {config}, {n_iter} rounds")
        booster = lgb.train({**PARAMS, **config}, train_set, num_boost_round=n_iter)
        scores = {s: booster.predict(splits[s][0]) for s in ("vali", "test")}
        # training is deterministic, so this should give back the logged score exactly
        vali_ndcg5 = evaluate(scores["vali"], *splits["vali"][1:])["ndcg@5"]
        if abs(vali_ndcg5 - best_row["vali_ndcg@5"]) > 1e-9:
            raise RuntimeError(f"retrained vali NDCG@5 {vali_ndcg5} != {best_row['vali_ndcg@5']} "
                               "in grid.csv (data or params changed?). Rerun with fresh=True.")
        best = {"row": {**config, "num_iterations": n_iter}, "booster": booster, "scores": scores}

    return save_best(best, splits, out_dir)


def save_best(best, splits, out_dir):
    row = best["row"]
    config = {k: row[k] for k in ("num_leaves", "learning_rate", "num_iterations")}
    metrics = {
        split: {conv: evaluate(best["scores"][split], *splits[split][1:], zero_query=conv)
                for conv in ZERO_QUERY_VALUES}
        for split in ("vali", "test")
    }
    summary = {
        "best_config": config,
        "selected_by": "vali ndcg@5, zero_query='one'",
        "metrics": metrics,
        "params": PARAMS,
        "lightgbm_version": lgb.__version__,
    }
    with open(out_dir / "best_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.save(out_dir / "best_scores_test.npy", best["scores"]["test"])
    best["booster"].save_model(str(out_dir / "model.txt"), num_iteration=config["num_iterations"])

    print(f"\nbest config (by vali NDCG@5): {config}")
    for conv, m in metrics["test"].items():
        print(f"  test, zero_query={conv:<4}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LambdaMART grid search on one dataset.")
    parser.add_argument("--dataset", required=True, choices=list(data.DATASETS))
    parser.add_argument("--make-tiny", action="store_true", help="regenerate data/tiny first")
    parser.add_argument("--fresh", action="store_true", help="ignore an existing grid.csv")
    args = parser.parse_args()
    if args.make_tiny:
        data.make_tiny()
    # new tiny data means the old grid.csv is useless
    run(args.dataset, fresh=args.fresh or args.make_tiny)
