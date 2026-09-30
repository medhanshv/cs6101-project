# Results vs paper (Qin et al., ICLR 2021, Table 3)

NDCG ×100 on the test set. *Ours* counts all-zero-label queries as 1 (LightGBM's convention); *zero* counts them as 0; *skip* leaves them out. p: two-sided paired t-test over per-query NDCG (convention *one*).

### tiny (test: 50 queries)

| Model | Metric | Paper | Ours | Ours - Paper | Ours (zero) | Ours (skip) | p vs our λMART |
|---|---|---|---|---|---|---|---|
| λMART_GBM | NDCG@1 | - | 87.70 | - | 77.70 | 86.33 | - |
| λMART_GBM | NDCG@5 | - | 90.43 | - | 80.43 | 89.37 | - |
| λMART_GBM | NDCG@10 | - | 92.05 | - | 82.05 | 91.16 | - |

