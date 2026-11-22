# Residual DASALC — Web30K Fold 1

Ranked by **validation NDCG@5 excluding all-zero-relevance queries**.
Training and validation use full query lists for evaluation; training optimization truncates lists to 200 documents.

| Rank | Layers | Hidden | σ | Parameters | Best val NDCG@5 | Best step | Best epoch | Time (min) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 512 | 0.5 | 1,585,005 | 0.499995 | 14504 | 98 | 22.8 |
| 2 | 6 | 512 | 1.0 | 2,112,365 | 0.499424 | 15000 | 102 | 22.9 |
| 3 | 5 | 1024 | 1.0 | 5,981,037 | 0.499412 | 14504 | 98 | 26.1 |
| 4 | 4 | 1024 | 0.5 | 4,929,389 | 0.499361 | 12876 | 87 | 23.3 |
| 5 | 6 | 512 | 0.5 | 2,112,365 | 0.498845 | 14356 | 97 | 23.9 |
| 6 | 3 | 1024 | 1.0 | 3,877,741 | 0.498664 | 15000 | 102 | 24.0 |
| 7 | 3 | 512 | 1.0 | 1,321,325 | 0.498425 | 14060 | 95 | 21.3 |
| 8 | 6 | 1024 | 0.5 | 7,032,685 | 0.498272 | 12876 | 87 | 25.0 |
| 9 | 2 | 1024 | 1.0 | 2,826,093 | 0.497776 | 13468 | 91 | 22.8 |
| 10 | 5 | 1024 | 0.5 | 5,981,037 | 0.497675 | 11544 | 78 | 21.9 |
| 11 | 6 | 1024 | 1.0 | 7,032,685 | 0.497584 | 14504 | 98 | 25.9 |
| 12 | 5 | 512 | 0.5 | 1,848,685 | 0.497375 | 13468 | 91 | 22.2 |
| 13 | 4 | 512 | 1.0 | 1,585,005 | 0.496366 | 14652 | 99 | 22.2 |
| 14 | 5 | 512 | 1.0 | 1,848,685 | 0.496321 | 14208 | 96 | 23.4 |
| 15 | 2 | 512 | 0.5 | 1,057,645 | 0.496186 | 10656 | 72 | 16.0 |
| 16 | 3 | 1024 | 0.5 | 3,877,741 | 0.495861 | 10360 | 70 | 18.9 |
| 17 | 2 | 1024 | 0.5 | 2,826,093 | 0.495282 | 9620 | 65 | 16.9 |
| 18 | 2 | 512 | 1.0 | 1,057,645 | 0.494786 | 10656 | 72 | 17.5 |
| 19 | 4 | 1024 | 1.0 | 4,929,389 | 0.493072 | 9028 | 61 | 17.8 |
| 20 | 3 | 512 | 0.5 | 1,321,325 | 0.487403 | 7252 | 49 | 13.2 |

Completed configurations: **20/20**. Recorded failure files: **0**.

## Non-residual reference

Source: baseline values supplied with the experiment instructions

- Layers = 2, H = 512, σ = 0.5
- Parameters = 987,501
- Validation NDCG@5 (excl. invalid) = 0.501338
- Test NDCG@5 (excl. invalid) = 0.501359

## Best residual configuration

**residual_L4_H512_sigma0.5** — best validation NDCG@5 = **0.499995**.

Validation improvement vs original baseline: **-0.001343** absolute, **-0.27%** relative.

Validation metrics (including all-zero queries as zero / excluding them):

- NDCG@1: 0.486264 / 0.501452
- NDCG@5: 0.484850 / 0.499995
- NDCG@10: 0.506305 / 0.522120

### Held-out test: selected checkpoint ONLY

Test NDCG@5 (excl. invalid): **0.500271**; delta **-0.001088**, relative **-0.22%**.

- NDCG@1: with all-zero queries = 0.484264; excluding = 0.499227
- NDCG@5: with all-zero queries = 0.485277; excluding = 0.500271
- NDCG@10: with all-zero queries = 0.506173; excluding = 0.521812

## Interpretation

Compare the curves to assess depth, width and noise. These are single-seed observations, **not** evidence of statistical significance. Do not use test metrics to select a configuration.

Plots: `plots/ndcg_vs_layers.png`, `plots/ndcg_vs_parameters.png`, `plots/convergence.png`, `plots/train_vs_validation.png`.
