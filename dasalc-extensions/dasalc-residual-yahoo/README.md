# Yahoo Set 1 — DASALC residual search + matched ablation

Standalone, self-contained experiment under:

`ltr/dasalc-extensions/dasalc-residual-yahoo/`

The Python virtual environment and data live in `ltr/.venv/` (fallback `ltr/.venv-prajna/`) and `ltr/data/`. The loader expects Yahoo Set 1 files at `ltr/data/yahoo/set1.train.txt`, `set1.valid.txt`, and `set1.test.txt`, or the corresponding existing `ltr/data/cache/yahoo_{train,vali,test}.npz` files.

## Yahoo baseline configuration

This package uses your supplied Yahoo hyperparameters rather than the earlier Web30K-inspired ones. Only depth, hidden size, and noise are swept.

| Setting | Value |
|---|---|
| Dataset | Yahoo Set 1, 700 features |
| Input signed log1p / input BN / attention | On |
| Attention layers | 4 |
| Attention heads | **4** |
| Attention head size (per head, Keras-style) | **128** |
| Attention dropout | **0.7** |
| Pointwise DNN dropout / head dropout | **0.7** |
| BatchNorm momentum (PyTorch convention) | 0.1 |
| Ranking fusion | Latent cross |
| Adam learning rate | **0.001** |
| Training batch size | **256** queries |
| Evaluation batch size | 64 queries |
| Maximum epochs | **400** |
| Maximum optimizer steps | **20,000** |
| Early stopping patience | **20** epochs |
| Minimum improvement | 1e-5 |
| Train query list size | 200 documents (first 200, no document shuffle) |
| Training evaluation subset | 2,000 queries |
| Loss | TF-Ranking-style listwise softmax (`tfr` reduction) |
| Precision | FP32 |
| Seeds | 0, 1, 2, 3 |

### Swept parameters: exactly 20 configurations

- `num_dnn_layers`: 2, 3, 4, 5, 6
- `hidden_layer_size`: 512, 1024
- `noise_sigma`: 0.5, 1.0 (noise in both branches)

The last pointwise `h_out` linear projection is **not counted** in the DNN depth. Residual connections are added only to the pointwise tower. The first block has a learned projected skip, and subsequent blocks have identity skips. Attention residuals stay unchanged in both architectures.

## Experimental pipeline — 39 training runs

1. Train all 20 residual configurations at **seed 0** and select the **top five by validation NDCG@5 excluding all-zero-relevance queries**.
2. Train the five finalists at **seeds 1, 2, 3** (15 more residual training runs); select the best **four-seed mean validation NDCG@5**.
3. Train the corresponding **non-residual** model at seeds **0, 1, 2, 3** (four training runs); same hyperparameters apart from the pointwise shortcuts.
4. Evaluate the eight selected best checkpoints (four residual + four non-residual) on the **held-out Yahoo test set** and report four-seed means, sample SD, seed-paired NDCG@5 gains, and relative gain. The test set is never used for selecting the five finalists or the winner.

### Submit with PBS

The default PBS script requests **2 GPUs**. It uses whichever GPUs PBS exposes as *allocated* to the job, runs one configuration per GPU, and stops safely if it cannot establish GPU ownership.

```bash
cd ~/ltr/dasalc-extensions/dasalc-residual-yahoo
qsub submit.pbs
```

On the previously discussed PBS cluster, allocation information may be absent. **Only for an allocation that actually owns GPU IDs `0,2,3,4,5`,** use the manual script, which requests five GPUs and passes those device IDs explicitly:

```bash
qsub submit_manual_5gpus.pbs
```

**Important:** Seeing a GPU in `nvidia-smi` does not mean it is assigned to your job. If the cluster allocates different GPU indices, edit the manual script to use your allocation's real IDs. Use a single scheduler script, not both simultaneously. You can also use `sbatch submit.slurm` on a Slurm cluster.

All scripts prefer `ltr/.venv/bin/python`, falling back to `ltr/.venv-prajna/bin/python`.

### Result isolation and resume

For this changed Yahoo baseline, output is automatically saved under a **fresh separate path**:

`outputs/yahoo_heads4_dim128_dropout07_batch256_v2/`

This prevents accidentally reusing the previous Yahoo experiment's checkpoints, which had different attention widths/dropouts/batch size. Do not combine the old and new results. To use another destination, pass `--output-root` when calling `run_pipeline.py` directly or edit the `--output-root` flag in the scheduler script.

A trial is considered complete only if its `result.json` config matches the requested settings and its `best.pt` checkpoint exists. Completed trials are skipped on resubmission. An interrupted trial starts from the beginning, while a failed trial needs `RETRY_FAILED=1` (for PBS) or `--retry-failed` for direct invocation. The pipeline locks stage selections and experiment settings to avoid silently mixing incompatible runs.

## Important output files

All paths below are relative to `outputs/yahoo_heads4_dim128_dropout07_batch256_v2/`:

```
results/experiment_settings.json
results/progress.json
results/stage1_all20.csv
results/selected_top5.json
results/top5_four_seed.csv
results/selected_winner.json
results/validation_comparison.json
results/test_comparison.json
results/comparison.md            # main report
results/final_summary.json
results/trials/<run-id>/result.json
results/trials/<run-id>/history.jsonl
results/test_runs/<run-id>.json
checkpoints/<run-id>/best.pt
logs/<run-id>.log
```

`comparison.md` reports each seed's residual and non-residual NDCG@5, mean ± sample SD, mean paired gain (residual minus non-residual), and relative gain, separately for validation and held-out test data. The first residual skip includes a learned projection, so parameter counts are not equal between the two architectures.

## Optional manual checks

```bash
# Print the experimental stage counts without training
../../.venv/bin/python run_pipeline.py --dry-run

# Optional synthetic CPU forward/backward checks; never launched automatically
../../.venv/bin/python verify.py
```

The package was edited and statically checked but **no training or experiment code was executed** while preparing it.
