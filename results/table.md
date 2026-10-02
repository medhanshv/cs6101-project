# Results vs paper (Qin et al., ICLR 2021, Table 3)

NDCG ×100 on the test set. *Ours* counts all-zero-label queries as 1 (LightGBM's convention); *zero* counts them as 0; *skip* leaves them out. p: two-sided paired t-test over per-query NDCG (convention *one*).

### tiny (test: 50 queries)

| Model | Metric | Paper | Ours | Ours - Paper | Ours (zero) | Ours (skip) | p vs our λMART |
|---|---|---|---|---|---|---|---|
| λMART_GBM | NDCG@1 | - | 87.70 | - | 77.70 | 86.33 | - |
| λMART_GBM | NDCG@5 | - | 90.43 | - | 80.43 | 89.37 | - |
| λMART_GBM | NDCG@10 | - | 92.05 | - | 82.05 | 91.16 | - |

### web30k (test: 6,306 queries)

| Model | Metric | Paper | Ours | Ours - Paper | Ours (zero) | Ours (skip) | p vs our λMART |
|---|---|---|---|---|---|---|---|
| λMART_GBM | NDCG@1 | 50.73 | 52.69 | +1.96 | 49.69 | 51.22 | - |
| λMART_GBM | NDCG@5 | 49.66 | 51.50 | +1.84 | 48.50 | 50.00 | - |
| λMART_GBM | NDCG@10 | 51.48 | 53.18 | +1.70 | 50.18 | 51.73 | - |

### yahoo (test: 6,983 queries)

| Model | Metric | Paper | Ours | Ours - Paper | Ours (zero) | Ours (skip) | p vs our λMART |
|---|---|---|---|---|---|---|---|
| λMART_GBM | NDCG@1 | 71.88 | 73.67 | +1.79 | 70.11 | 72.70 | - |
| λMART_GBM | NDCG@5 | 74.21 | 76.06 | +1.85 | 72.50 | 75.17 | - |
| λMART_GBM | NDCG@10 | 78.02 | 80.09 | +2.07 | 76.53 | 79.35 | - |

