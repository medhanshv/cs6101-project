# Residual pointwise DASALC — Yahoo Set 1

20-config residual grid search and matched 4-seed ablation on Yahoo! LTR Challenge Set 1 (`700` features), using the Yahoo attention settings (`4` attention layers, `4` heads x `128`, dropout `0.7`, batch size `256`, Adam `lr=0.001`, up to `20,000` steps, patience `20`).

## Pipeline

`run_pipeline.py` runs 39 training jobs total and only evaluates the test split after validation selection:

1. Screen all 20 residual configs (`L in {2..6}`, `H in {512, 1024}`, `sigma in {0.5, 1.0}`) at seed 0.
2. Train the top 5 validation configs on seeds `1..3` and pick the 4-seed mean validation winner (`ndcg@5_excl_invalid`).
3. Train the matched non-residual architecture on seeds `0..3`.
4. Evaluate all 8 selected checkpoints (4 residual + 4 non-residual) on held-out test.

## Usage

```bash
cd dasalc-extensions/dasalc-residual-yahoo
python verify.py
python run_pipeline.py --dry-run
python run_pipeline.py --data-dir ../../data
```

## Recorded results

Outputs are under `outputs/yahoo_heads4_dim128_dropout07_batch256_v2/results/` (`comparison.md`, `final_summary.json`):

- Selected configuration: `L6_H512_sigma1.0`
- Validation NDCG@5 (`excl_invalid`, seeds `0..3`): residual `0.718707 ± 0.000938` vs non-residual `0.711967 ± 0.001203` (paired gain `+0.006740 ± 0.001475`, `+0.947%`)
- Held-out test NDCG@5 (`excl_invalid`, seeds `0..3`): residual `0.725578 ± 0.001160` vs non-residual `0.718738 ± 0.002509` (paired gain `+0.006840 ± 0.002198`, `+0.952%`)
