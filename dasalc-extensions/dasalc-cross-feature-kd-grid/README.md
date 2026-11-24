# Cross-feature knowledge distillation — Web30K Fold 1

Distills a frozen 272-feature global-percentile DASALC teacher (`teacher.pt`, validation NDCG@5 `0.504589`) into a 136-feature residual student (`student_config.json`: `L=4`, `H=512`, `sigma=0.5`, `pointwise_residual=true`) on MSLR-WEB30K Fold 1.

## Setup and checks

Place the teacher checkpoint at `teacher.pt` (gitignored) and run:

```bash
cd dasalc-extensions/dasalc-cross-feature-kd-grid
pytest -q tests/
python run_experiments.py --dry-run
python run_experiments.py --inspect-teacher
```

On a GPU node, validate the teacher before launching the grid:

```bash
python run_experiments.py --validate-only
python run_experiments.py --data-dir ../../data
python analyze_results.py --baseline-results ../dasalc-residual-web30k/results/four_seed_ablation_lr0.001_steps20000_pat20
```

`--data-dir` defaults to `../../data` and reads either `data/web30k/Fold1/{train,vali,test}.txt` or `data/cache/web30k_*.npz`.

## Grid and loss

- **Grid:** `alpha in {0.10, 0.20}`, `temperature in {1.0, 2.0}`, `seeds in {0, 1}` (8 runs).
- **Targets:** teacher logits are precomputed with gradients disabled in the same candidate order and `train_list_size=200` truncation used to train the student.
- **Loss:** `(1 - alpha) * L_rank + alpha * T^2 * mean_q KL(p_teacher,T || p_student,T)` over valid documents, keeping the checkpoint with highest validation `ndcg@5_excl_invalid`. Test scoring runs only on the selected `(alpha, T)` setting.

Note: `cache/`, `logs/`, `checkpoints/`, `results/`, and `teacher.pt` are gitignored.
