# Matched DASALC pointwise residual ablation

Configuration: L=4, H=512, sigma=0.5; identical training settings and seed.

Primary metric: validation `ndcg@5_excl_invalid` (all-zero queries excluded).

| Variant | Validation NDCG@5 | Parameters | Best step |
|---|---:|---:|---:|
| No residual | 0.495950 | 1,514,861 | 11248 |
| Residual | 0.499995 | 1,585,005 | 14504 |

**Residual − non-residual = +0.004044 NDCG@5**.

The residual variant has a learned first-block projection and therefore additional parameters. A single-seed comparison is not a significance test.
