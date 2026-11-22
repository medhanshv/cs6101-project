# DASALC residual ablation on Yahoo Set 1

**Selection:** 20 residual configs with seed 0, top five with seeds 0–3; winner by mean validation NDCG@5 excluding all-zero-relevance queries. The matched non-residual model uses the same four seeds.

**Selected configuration:** `L6_H512_sigma1.0`

Adam LR=0.001, max_steps=20000, patience=20, other hyperparameters unchanged.

## Validation (NDCG@5, invalid queries excluded)

| Seed | Residual | Non-residual | Delta (res − nonres) |
|---:|---:|---:|---:|
| 0 | 0.718259 | 0.711237 | +0.007022 |
| 1 | 0.720057 | 0.711643 | +0.008414 |
| 2 | 0.718580 | 0.713749 | +0.004831 |
| 3 | 0.717933 | 0.711241 | +0.006692 |

**Residual:** 0.718707 ± 0.000938 (sample SD)
**Non-residual:** 0.711967 ± 0.001203 (sample SD)
**Paired gain:** +0.006740 ± 0.001475 (sample SD)
**Relative gain:** +0.947%

## Held-out test (NDCG@5, invalid queries excluded)

| Seed | Residual | Non-residual | Delta (res − nonres) |
|---:|---:|---:|---:|
| 0 | 0.726001 | 0.720128 | +0.005873 |
| 1 | 0.726366 | 0.716704 | +0.009662 |
| 2 | 0.726091 | 0.721570 | +0.004521 |
| 3 | 0.723854 | 0.716550 | +0.007304 |

**Residual:** 0.725578 ± 0.001160 (sample SD)
**Non-residual:** 0.718738 ± 0.002509 (sample SD)
**Paired gain:** +0.006840 ± 0.002198 (sample SD)
**Relative gain:** +0.952%

## Interpretation

This is a *matched-seed architecture ablation*, not a claim of statistical significance from only four seeds. The residual model includes a learned input-projection shortcut and thus has a different parameter count from the non-residual model. Selection uses validation data only; the test set is opened after selection and training are complete.
