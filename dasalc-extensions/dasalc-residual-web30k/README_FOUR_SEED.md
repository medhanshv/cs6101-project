# Four-seed DASALC residual ablation

This is **v2**, compatible with the `run_search.py` and `train.py` that you supplied on Nov 22. It **does not** invoke `run_search.py` via CLI and does not require changes to either existing file. It imports `TrainConfig`, `build_model`, `run_id`, and `train_one_config` directly from the current `train.py`.

## Install

Copy these files into:

```
ltr/dasalc-extensions/dasalc-residual/
  run_four_seed_ablation.py
  submit_four_seed.pbs
  submit_four_seed.slurm
  README_FOUR_SEED.md
```

Keep your existing `train.py`, `model.py`, `data.py`, `evaluate.py`, `io_utils.py`, and `run_multi_gpu.py` there. The student model must support `pointwise_residual` as assumed by your supplied `train.py`.

Your dataset is expected at `ltr/data/`; your Python interpreter is expected at `ltr/.venv/bin/python` (falls back to `ltr/.venv-prajna/bin/python` when needed).

## Submit

From `ltr/dasalc-extensions/dasalc-residual/`:

```bash
qsub submit_four_seed.pbs
# or
sbatch submit_four_seed.slurm
```

The included scheduler scripts request **2 GPUs** and launch one *independent* model run per allocated GPU. Adjust scheduler resources before submission as needed. The launcher relies on existing `run_multi_gpu.visible_gpu_tokens` to respect allocated devices.

## Work done

1. Train **five residual models**, each with seeds **0, 1, 2, 3** (20 runs):
   - L4 H512 sigma0.5
   - L6 H512 sigma1.0
   - L5 H1024 sigma1.0
   - L4 H1024 sigma0.5
   - L6 H512 sigma0.5
2. Rank by **mean validation NDCG@5 excluding invalid queries**, using each run's *best* checkpoint.
3. Run the winner **without residual shortcuts**, same seeds (4 runs).
4. Report residual/non-residual mean, sample SD, and paired seed differences.

All runs use `learning_rate=0.002`, `max_steps=20000`, `patience=20`, original model/trainer defaults otherwise. Evaluation uses **only** the train and validation splits. No test split is accessed.

The code checks that the residual architecture reproduces the five parameter counts you gave before consuming GPU time. If it fails, inspect `model.py` to ensure it is the same model used for your top-five results.

## Reports and resume

Reports are saved under:

```
results/four_seed_ablation_lr0.002_steps20000_pat20/
  experiment_settings.json
  ranking.csv
  ranking.json
  comparison.json
  comparison.md
  per_seed_comparison.csv
  trials/<architecture>_seed<seed>/
    launcher.log
    logs/<model>.log
    results/runs/<model>/config.json
    results/runs/<model>/result.json
    checkpoints/<model>/best.pt
```

Resubmit the same job to resume: runs with complete results **and checkpoints** are skipped. Interrupted trials are retrained from scratch. Results remain separate from your original `results/runs/` and `search_results.json`.

## Check command-line setup without training

```bash
../../.venv/bin/python run_four_seed_ablation.py --dry-run
```

## Scientific caveat

The best of five configurations is selected on validation and then compared against a non-residual model on that **same validation set**. The paired difference therefore is not a fresh test-set estimate. Report that clearly. The first residual block introduces a learned shortcut projection so parameter counts differ slightly between arms, unless your implementation explicitly matches them.

If an older launcher is already submitted, cancel it and use this v2 package. The old launcher cannot recognize your trainer's actual CLI and stops on its preflight check.
