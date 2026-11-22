# Matched-seed residual connection ablation

Winner of five residual configurations: **residual_L4_H512_sigma0.5**

Metric: best-checkpoint validation NDCG@5 excluding all-zero queries.
Training: Adam LR 0.001, max_steps 20000, patience 20; same seeds [0, 1, 2, 3].

| Seed | Residual | Non-residual | Residual − non-residual |
|---:|---:|---:|---:|
| 0 | 0.502521 | 0.495950 | +0.006571 |
| 1 | 0.502391 | 0.495769 | +0.006621 |
| 2 | 0.501538 | 0.499096 | +0.002442 |
| 3 | 0.503356 | 0.494076 | +0.009280 |

**Residual:** 0.502451 ± 0.000744 (sample SD)
**Non-residual:** 0.496223 ± 0.002093 (sample SD)
**Mean paired improvement:** +0.006229
**Relative improvement:** +1.255%

**Caution:** The winning config was selected on validation data; this validation gap is not an unbiased held-out test estimate.
The student architectures differ in parameter count because the first residual shortcut includes a learned projection.
