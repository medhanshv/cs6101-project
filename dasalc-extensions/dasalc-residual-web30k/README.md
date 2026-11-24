# Residual pointwise DASALC — Web30K Fold 1

Tests residual skip connections on the pointwise tower (`shortcut(x) + Dropout(BN(ReLU(Dense(x))))`, with a learned linear shortcut on block 1 and identity shortcuts afterwards) on MSLR-WEB30K Fold 1. The listwise attention branch, latent cross, masking, and loss follow `dasalc/dasalc.py`.

## Layout

- `model.py`, `data.py`, `train.py`, `evaluate.py`, `io_utils.py`: standalone model and trainer (`pointwise_residual` toggle)
- `run_search.py`, `run_multi_gpu.py`: 20-config seed-0 grid (`L in {2..6}`, `H in {512, 1024}`, `sigma in {0.5, 1.0}`)
- `run_nonresidual_one.py`: single-seed matched non-residual check (`L4_H512_sigma0.5`)
- `run_four_seed_ablation.py`: 4-seed comparison across the top 5 residual configs + matched non-residual winner
- `analyze_results.py`: generates summary tables and plots (`results/plots/`)
- `verify.py`: synthetic CPU forward/backward and parameter-count smoke checks

## Usage

```bash
cd dasalc-extensions/dasalc-residual-web30k
python verify.py
python run_search.py --data-dir ../../data --device cuda:0
python run_four_seed_ablation.py --data-dir ../../data --dry-run
python analyze_results.py
```

`--data-dir` defaults to `../../data` (reusing `data/cache/web30k_*.npz` when present).

## Recorded results

- **20-config seed-0 search** (`results/summary.md`, `results/best_test.json`): top validation config `residual_L4_H512_sigma0.5` scored `0.499995` val NDCG@5 (`excl_invalid`) and `0.500271` test NDCG@5 (single-seed non-residual matched check in `results/ablations/nonresidual_L4_H512_sigma0.5/comparison.md` scored `0.495950` val).
- **4-seed matched ablation** (`results/four_seed_ablation_lr0.001_steps20000_pat20/comparison.md`, `lr=0.001`, 20k steps, patience 20, seeds `0..3`):
  - Winner: `residual_L4_H512_sigma0.5`
  - Residual mean ± SD (val NDCG@5 `excl_invalid`): `0.502451 ± 0.000744`
  - Non-residual mean ± SD: `0.496223 ± 0.002093`
  - Mean paired gain: `+0.006229` (`+1.255%` relative)

Note: the 4-seed winner was chosen on validation, and the first residual block adds a learned input projection (1,585,005 vs 1,514,861 parameters).
