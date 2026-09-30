# LTR baselines: LambdaMART vs DASALC

Course project reproducing Qin et al., *Are Neural Rankers still Outperformed by Gradient
Boosted Decision Trees?* (ICLR 2021) on Web30K, Yahoo set1 and Istella.

## Layout

```
ltr-project/
├── main.ipynb              runs everything: data check → LambdaMART → DASALC → comparison table
├── common/                 shared by all models
│   ├── data.py             dataset paths, loading + caching, Istella validation split, summary, tiny data
│   ├── metrics.py          NDCG@k (paper Eq. 2–3) + paired t-test
│   └── compare.py          paper numbers (Table 3) + our results table
├── lambdamart/
│   └── lambdamart.py       LightGBM LambdaMART + the paper's grid search (settings at the top)
├── dasalc/
│   └── dasalc.py           empty, for the teammate
├── tests/test_metrics.py   NDCG checks, incl. a match against LightGBM's own NDCG
├── data/                   raw LETOR files (you place them) + data/cache/*.npz
└── results/{dataset}/{model}/   outputs of each model, plus results/table.md
```

## Setup

```bash
pip install -r requirements.txt
pytest
```

## Raw data

Download the datasets and place them as below. If your extracted folders differ, edit the
paths in `DATASETS` at the top of `common/data.py`.

```
data/
├── web30k/Fold1/{train,vali,test}.txt     # MSLR-WEB30K (Microsoft Research), Fold1 only
├── yahoo/set1.{train,valid,test}.txt      # Yahoo! LTR Challenge set 1 (Yahoo Webscope, needs approval)
└── istella/full/{train,test}.txt          # Istella LETOR (istella.ai, licence form)
```

On first use each dataset is parsed once and cached as `data/cache/{dataset}_{split}.npz`
(dense float32, raw feature values, no normalisation). Delete the cache files to re-parse.

Istella has no validation file: 2,318 training **queries** are held out at random (seed 42)
to match the paper's Table 1 (20,901 train + 2,318 vali). Only the query counts can match
the paper; the document counts depend on the random draw.

Memory: building the Istella cache peaks at roughly 13 GB of RAM.

## Running

Open `main.ipynb` and run all cells. Choose datasets with `DATASETS` in the first code cell;
datasets whose raw files are missing are skipped, and finished ones are skipped unless `RERUN = True`.

The real LambdaMART runs take hours, so they may be easier from a terminal (then re-run the notebook's
last cell for the table):

```bash
python -m lambdamart.lambdamart --dataset web30k      # or yahoo, istella
python -m lambdamart.lambdamart --dataset tiny --make-tiny   # ~1 min smoke test
python -m common.compare                              # results/table.md
```

## LambdaMART

- Fixed params: `objective=lambdarank, metric=ndcg, eval_at=[1,5,10], deterministic=True,
  force_row_wise=True, seed=42`; everything else is a LightGBM default.
- Grid (Appendix A): `num_leaves ∈ {200,500,1000}` × `learning_rate ∈ {0.01,0.05,0.1,0.5}` ×
  `num_iterations ∈ {300,500,1000}` = 36 configs, no early stopping.
- Each (leaves, lr) pair is trained once for 1000 rounds; the 300/500-round models are read off
  with `predict(num_iteration=300/500)`. This is exact (boosting is sequential and deterministic),
  so only 12 trainings are needed.
- Best config = highest **validation** NDCG@5. Test metrics are never used for selection.
- If a run crashes, just start it again: it skips the pairs already in `grid.csv`. Use `--fresh`
  (or `RERUN = True` in the notebook) to start over.
- The raw training matrix is freed once LightGBM has binned it (saves ~5.8 GB on Istella).

Outputs in `results/{dataset}/lambdamart/`:

| file | contents |
|---|---|
| `grid.csv` | all 36 configs with vali and test NDCG@1/5/10 (written after every training) |
| `best_scores_test.npy` | test scores of the best config, same row order as the cached test split |
| `best_metrics.json` | best config, vali/test NDCG under all three zero-query conventions, LightGBM version |
| `model.txt` | best LightGBM model (reload with `lightgbm.Booster(model_file=...)`) |

## Metric

`common/metrics.py`: gain `2^y − 1`, discount `1/log2(1 + rank)`, the full list of every query
ranked by score (stable sort, so ties keep file order), DCG and ideal DCG both truncated at k.
Not `sklearn.metrics.ndcg_score`, which uses linear gain.

Queries whose labels are all 0 have no defined NDCG. `zero_query` chooses how to count them:
`"one"` (default, LightGBM's convention), `"zero"`, or `"skip"`. This choice alone shifts the
averages, so `best_metrics.json` and `results/table.md` report all three.

