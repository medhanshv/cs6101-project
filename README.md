# LambdaMART vs DASALC (CS6101 Project)

Reproduction of Qin et al., *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* (ICLR 2021) on MSLR-WEB30K (Fold 1) and Yahoo! LTR Challenge Set 1, along with three extensions to DASALC. Istella is supported in the data loader and baseline runner, but was not run because the dataset was unavailable.

## Layout

```text
cs6101-project/
├── common/                        dataset loading/caching, NDCG@k + paired t-test, table generator
├── lambdamart/                    LightGBM LambdaMART baseline + Appendix A grid search
├── dasalc/                        PyTorch DASALC model (matching TF-Ranking research/dasalc.py)
├── run_dasalc.py                  single-run DASALC trainer and evaluator
├── run_web30k.py                  Web30K Fold 1 official reference + one-factor sweeps
├── run_yahoo.py                   Yahoo Set 1 official reference + one-factor sweeps
├── run_ablation.py                Web30K cumulative component ablation (DNN -> +log1p -> +SA -> +LC -> +DA -> +ens)
├── train_ensemble.py              multi-seed DASALC ensemble trainer/evaluator
├── main.ipynb                     LambdaMART notebook pipeline + Table 3 comparison
├── tests/test_metrics.py          NDCG checks against hand calculation and LightGBM
├── results/                       saved LambdaMART and DASALC reproduction results + logs
└── dasalc-extensions/
    ├── dasalc_web30k_percentile/      signed log1p + global/query percentile features (Web30K)
    ├── dasalc_yahoo_percentile/       signed log1p + global/query percentile features (Yahoo)
    ├── dasalc-residual-web30k/        residual pointwise tower search + 4-seed ablation (Web30K)
    ├── dasalc-residual-yahoo/         residual pointwise tower search + 4-seed ablation (Yahoo)
    └── dasalc-cross-feature-kd-grid/  cross-feature teacher-student distillation grid (Web30K)
```

## Setup

```bash
pip install -r requirements.txt
pytest tests/
```

## Raw data

Place the raw LETOR files under `data/` (gitignored; paths are configured in `DATASETS` inside `common/data.py`):

```text
data/
├── web30k/Fold1/{train,vali,test}.txt     # MSLR-WEB30K, Fold 1
└── yahoo/set1.{train,valid,test}.txt      # Yahoo! LTR Challenge Set 1
```

On first use, splits are parsed and cached as dense `float32` arrays in `data/cache/{dataset}_{split}.npz` without normalization.

## Running

### LambdaMART baseline

```bash
python -m lambdamart.lambdamart --dataset web30k      # or yahoo, istella
python -m lambdamart.lambdamart --dataset tiny --make-tiny
python -m common.compare                              # writes results/table.md
```

Or run `main.ipynb` (finished datasets are skipped unless `RERUN = True`).

### DASALC reproduction, ablation, and ensembles

```bash
python run_web30k.py --dry-run
python run_web30k.py                                  # Web30K reference + sweeps
python run_yahoo.py                                   # Yahoo reference + sweeps
python run_ablation.py                                # Web30K component ablation
python train_ensemble.py --label "noise_sigma=0.5"    # 5-seed ensemble
```

### Extensions

Each extension directory under `dasalc-extensions/` is standalone and has its own `README.md` with exact commands and output paths.

## Results summary

### Main reproduction (test NDCG x 100)

Paper numbers are from Qin et al. (ICLR 2021, Table 3). Our DASALC runs follow TF-Ranking's reported convention (`excl_invalid`, excluding all-zero-relevance queries). Our LambdaMART baseline was run with `lightgbm==4.6.0` (the paper does not publish an exact LightGBM release or commit); both LightGBM's default all-zero-query=1 convention (`one`) and `skip` (`excl_invalid`) are shown below.

| Dataset | Model | NDCG@1 | NDCG@5 | NDCG@10 | Notes |
|---|---|---:|---:|---:|---|
| Web30K | Paper λMART_GBM | 50.73 | 49.66 | 51.48 | Table 3 |
| Web30K | Ours λMART_GBM (`one` / `skip`) | 52.69 / 51.22 | 51.50 / 50.00 | 53.18 / 51.73 | `leaves=1000, lr=0.01, iter=1000` |
| Web30K | Paper DASALC | 50.95 | 50.92 | 52.88 | Table 3 |
| Web30K | Ours DASALC (`noise_sigma=0.5`, seed 0) | 49.87 | 50.14 | 52.32 | 5-seed mean NDCG@5: `49.86 ± 0.22` |
| Web30K | Paper DASALC-ens | 51.89 | 51.72 | 53.73 | Table 3 |
| Web30K | Ours DASALC-ens (`k=5`) | 50.73 | 50.68 | 52.81 | mean logits across 5 seeds |
| Yahoo | Paper λMART_GBM | 71.88 | 74.21 | 78.02 | Table 3 |
| Yahoo | Ours λMART_GBM (`one` / `skip`) | 73.67 / 72.70 | 76.06 / 75.17 | 80.09 / 79.35 | `leaves=1000, lr=0.01, iter=1000` |
| Yahoo | Paper DASALC | 70.98 | 73.76 | 77.66 | Table 3 |
| Yahoo | Ours DASALC (`lr=0.003`, seed 0) | 69.55 | 72.50 | 77.25 | 5-seed mean NDCG@5: `72.64 ± 0.10` |
| Yahoo | Paper DASALC-ens | 71.24 | 74.07 | 77.97 | Table 3 |
| Yahoo | Ours DASALC-ens (`k=4` / `k=5`) | 70.04 / 69.88 | 72.82 / 72.79 | 77.53 / 77.51 | `k=4` best on validation |

### Web30K cumulative ablation (test NDCG@5 x 100, `excl_invalid`)

From `results/web30k/dasalc/ablation/ablation_table.md` and `ablation_summary.json`:

| Variant | Paper | Ours |
|---|---:|---:|
| DNN (no log1p, input BN on) | 44.99 | 44.36 |
| +log1p | 48.22 | 47.42 |
| +SA (concat, no latent cross) | 50.15 | 49.35 |
| +LC (latent cross) | 50.49 | 49.67 |
| +DA (`sigma=1.5`, seed 0 / 5-seed mean) | 50.92 | 49.73 / 49.27 |
| +ens (`k=5`) | 51.72 | 49.94 |

### Extensions

1. **Percentile input features** (`dasalc_web30k_percentile/`, `dasalc_yahoo_percentile/`): appends either training-set empirical CDF percentiles (`global`) or within-query average-rank percentiles (`query`) to clipped `signed_log1p` features (`2x` input width, internal `log1p` disabled).
   - Web30K (`logs/dasalc_percentiles_408534.out` at 15k steps; `409081.out` at 20k steps): `global` beat `query` on validation in both runs (`0.504589` vs `0.503613` at 15k; `0.506448` vs `0.505275` at 20k), reaching `0.504267` (15k) and `0.505921` (20k) test NDCG@5 (`excl_invalid`) vs `0.501359` for the archived log-only baseline.
   - Yahoo (`logs/dasalc_yahoo_percentiles_408650.out`, `409133.out`): `global` reached `0.729066` validation and `0.733783` test NDCG@5 (`excl_invalid`), vs `0.724988` validation for `query`.
2. **Residual pointwise tower** (`dasalc-residual-web30k/`, `dasalc-residual-yahoo/`): adds skip connections to the pointwise `Dense -> ReLU -> BN -> Dropout` stack (projected shortcut on block 1, identity shortcuts afterwards) across `L in {2..6}`, `H in {512, 1024}`, `sigma in {0.5, 1.0}`.
   - Web30K 4-seed matched ablation (`L4_H512_sigma0.5`, `lr=0.001`, 20k steps): validation NDCG@5 `0.502451 ± 0.000744` vs `0.496223 ± 0.002093` without shortcuts (`+0.006229`, `+1.255%`).
   - Yahoo 4-seed matched ablation (`L6_H512_sigma1.0`, 4 heads x 128, dropout 0.7, batch 256): validation `0.718707 ± 0.000938` vs `0.711967 ± 0.001203` (`+0.006740`), held-out test `0.725578 ± 0.001160` vs `0.718738 ± 0.002509` (`+0.006840`, `+0.952%`).
3. **Cross-feature knowledge distillation** (`dasalc-cross-feature-kd-grid/`): distills the frozen 272-feature global-percentile Web30K teacher (`0.504589` val NDCG@5) into a 136-feature residual student (`L4_H512_sigma0.5`) over `alpha in {0.10, 0.20}`, `T in {1.0, 2.0}`, seeds `{0, 1}`. Includes full training/evaluation scripts and 13 CPU unit tests (`checkpoints/`, `cache/`, and cluster `results/` are gitignored).

## Metric and zero-query conventions

- `common/metrics.py` implements exponential gain `2^y - 1` and discount `1 / log2(1 + rank)` with stable sorting over the full query list (unlike `sklearn.metrics.ndcg_score`, which uses linear gain).
- Queries with all-zero labels have zero ideal DCG. `common/metrics.py` reports all three conventions: `"one"` (LightGBM default), `"zero"` (TF-Ranking inclusive), and `"skip"` (`excl_invalid`, paper Table 3 convention).
