# DASALC cumulative ablation on Web30K (Fold 1)

NDCG@5 × 100 on the test set, queries without relevant documents excluded (paper convention). Each row adds one component to the row above; everything else is the official TF-Ranking Web30K configuration. Paper numbers are from Tables 3, 5, 7, 8 of Qin et al. (ICLR 2021). Rows marked *extra* are not part of the cumulative ladder.

| Row | Paper (Web30K) | Ours test NDCG@5 (mean ± std, n) | Δ vs prev | Vali NDCG@5 | Train-subset NDCG@5 |
|---|---|---|---|---|---|
| DNN | 44.99 | 44.36 (n=1) |  | 44.22 | 44.95 |
| +log1p | 48.22 | 47.42 (n=1) | +3.06 | 47.28 | 48.42 |
| +SA | 50.15 | 49.35 (n=1) | +1.94 | 49.23 | 51.65 |
| +LC | 50.49 | 49.67 (n=1) | +0.32 | 49.41 | 53.21 |
| +DA | 50.92 | 49.73 (n=1) | -0.40 | 49.40 | 51.87 |
| +ens | 51.72 | 49.94 (k=5, mean) | | 49.92 | |
