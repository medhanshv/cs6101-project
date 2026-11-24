# DASALC percentile features — Yahoo Set 1

Appends either training-set ECDF (`global`) or within-query average-rank (`query`) percentiles to clipped `signed_log1p` features on Yahoo! LTR Challenge Set 1 (`700 -> 1,400` inputs). An optional log-only `baseline` mode is included for matched comparisons.

## Usage

```bash
cd dasalc-extensions/dasalc_yahoo_percentile
pip install -r requirements.txt

python run_experiments.py --data-dir ../../data/yahoo --experiment both --parallel
# single GPU:
python run_experiments.py --data-dir ../../data/yahoo --device cuda:0
# optional matched log-only baseline:
python run_experiments.py --data-dir ../../data/yahoo --experiment baseline --device cuda:0
python analyze_results.py
```

`--data-dir` defaults to `../../data/yahoo` (or `$YAHOO_SET1`), expecting `set1.train.txt`, `set1.valid.txt`, and `set1.test.txt`. `run_yahoo_percentiles.ipynb` wraps the same launcher for notebook use.

## Recorded runs

See `logs/dasalc_yahoo_percentiles_408650.out` and `logs/dasalc_yahoo_percentiles_409133.out`:

- Validation (`ndcg@5_excl_invalid`): `global` `0.729066` (NDCG@1 `0.701649`, NDCG@10 `0.775799`) vs `query` `0.724988` (NDCG@1 `0.694947`, NDCG@10 `0.772228`).
- Held-out test (`global`, selected on validation): NDCG@1 `0.704744`, NDCG@5 `0.733783`, NDCG@10 `0.778800`.
