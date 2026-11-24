# DASALC percentile features — Web30K Fold 1

Compares two 272-feature input representations on MSLR-WEB30K Fold 1 against the archived `noise_sigma=0.5` baseline (`baseline.json`, run `24a1f1126bae`, test NDCG@5 `0.501359` excluding all-zero queries).

## Feature variants

Each model receives 272 FP32 inputs (internal `log1p` disabled):

- Columns `0..135`: `clip(sign(x) * log1p(|x|), -30, 30)`
- Columns `136..271`:
  - `global`: training-set empirical CDF `count(x_train <= x) / N_train` (upper end of ties; constant columns map `< c -> 0`, `>= c -> 1`).
  - `query`: within-query ascending average rank `(r - 0.5) / n` computed on raw full queries before truncation or padding.

## Usage

```bash
cd dasalc-extensions/dasalc_web30k_percentile
pip install -r requirements.txt

python run_experiments.py --data-dir ../../data/web30k/Fold1
python run_experiments.py --experiment global --device cuda:0
python run_experiments.py --experiment query --device cuda:0
python analyze_results.py
```

`--data-dir` defaults to `../../data/web30k/Fold1` (or `$WEB30K_FOLD1`). Pass `--parallel` to run `global` on `cuda:0` and `query` on `cuda:1`. Test scoring runs only once on the validation winner (`ndcg@5_excl_invalid`).

## Recorded runs

Outputs from cluster runs are logged in `logs/`:

| Run log | Schedule | Global val@5 | Query val@5 | Winner test NDCG@1 / @5 / @10 (`excl_invalid`) |
|---|---|---:|---:|---|
| `logs/dasalc_percentiles_408534.out` | 15k steps | 0.504589 | 0.503613 | Global: `0.503505 / 0.504267 / 0.525510` |
| `logs/dasalc_percentiles_409081.out` | 20k steps | 0.506448 | 0.505275 | Global: `0.508365 / 0.505921 / 0.527148` |

Archived baseline (`baseline.json`): val@5 `0.501338`, test NDCG@1 / @5 / @10 `0.498705 / 0.501359 / 0.523234`.
