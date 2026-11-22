# DASALC percentile experiments

This standalone PyTorch project compares two feature representations on MSLR-WEB30K Fold 1. The archived baseline is the `noise_sigma=0.5` run `24a1f1126bae` from `search_results.json`. Its metrics and configuration are included in `baseline.json`.

## Install and run

Use Linux or WSL with Python 3.10 or newer and a CUDA-capable PyTorch installation for the full run. Install in the project directory.

```bash
cd dasalc_percentile
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

If using a cluster environment that already provides CUDA-enabled PyTorch, activate it before installing the requirements. Point the launcher at the directory containing `train.txt`, `vali.txt`, and `test.txt`.

```bash
export WEB30K_FOLD1=/path/to/MSLR-WEB30K/Fold1
python run_experiments.py
```

The default path is `../data/web30k/Fold1`, relative to this project. The equivalent explicit command is `python run_experiments.py --data-dir /path/to/MSLR-WEB30K/Fold1`.

```bash
python run_experiments.py --experiment global
python run_experiments.py --experiment query
python analyze_results.py
```

A single-experiment invocation trains just that representation. The launcher scores the test split when both validation results exist, using only the checkpoint with higher validation NDCG@5 excluding all-zero queries. An exact tie selects the global run. A completed invocation can be restarted and reuses saved results and test metrics. An interrupted training run that has yet to write its final result restarts from seed 0. If the dataset path or input files change, archive the existing `results/` before running against the new inputs.

The launcher runs sequentially on the first visible CUDA device by default. Pass `--parallel` to train the global variant on `cuda:0` and the query variant on `cuda:1` in separate processes. Feature caches are prepared before training starts. The launcher selects and evaluates the validation winner after both runs finish.

On the cluster, submit from this directory with `qsub dasalc_percentile.pbs`. The job requests two GPUs on one node and uses `.venv` here or in the parent directory. To override the data path when submitting, use `qsub -v WEB30K_FOLD1=/absolute/path/to/Fold1 dasalc_percentile.pbs`.

For sequential runs, use `--device cuda:1` to select a specific visible GPU or `--device cpu` for local debugging. Each GPU needs enough memory for the original DASALC attention and doubled input width. Leave at least 12 GB of free disk space for the feature cache and scratch space. Training uses two DataLoader workers per run, so container runs should provide sufficient shared memory.

## Feature definitions

Each model receives 272 FP32 features. The first 136 columns are signed log1p of the raw FP32 inputs, clipped to ±30 as in the original model. The model consumes the already transformed inputs directly.

- **Global:** For column \(j\), the percentile at \(x\) is the number of training documents with raw value \(\le x\), divided by the number of training documents. Ties share the same value at the upper end of the empirical CDF jump. For a constant training column, values below the constant map to 0 and values at or above it map to 1.
- **Query:** For each feature and query, use ascending average ranks and compute `(rank - 0.5) / n` over all \(n\) candidate documents. Constant columns and singleton queries map to 0.5. Ranking takes place before training truncation and before batch padding.

The cache uses disk-backed arrays. It retains the sorted training columns for the global transform and the completed feature arrays for each experiment. The raw LETOR files stay in place. A temporary dense split is shared by both modes when building their caches in the same invocation. The test features are built only for the winner, after validation selection. Caches are keyed by source path, size, modification time, and transform version.

## Training and reporting

Both runs share the archived hyperparameters, seed, pointwise and listwise branches, latent cross, masked BatchNorm, key masking and loss. Training keeps the first 200 documents of each query in file order and shuffles queries. Validation, test and the fixed 2,000-query training diagnostic score full lists. All-zero queries carry zero loss weight. Metrics report them both as zero and excluded. A training batch with a single real document uses running BatchNorm statistics because its batch variance is undefined.

Checkpointing and early stopping use the baseline rule. An improvement greater than `1e-5` in validation NDCG@5 including all queries saves a checkpoint and resets patience. The baseline's FP32 mode uses FP32 tensors with TF32 enabled for eligible CUDA operations. Reuse the same GPU and PyTorch version for the closest reproducibility.

Each run writes `config.json`, `train.log`, `history.json`, `best.pt`, and `result.json` under `results/global/` or `results/query/`. The validation winner's result includes test NDCG@1, @5 and @10. The comparison in `results/comparison.md` and `results/comparison.json` gives the validation metrics, absolute and relative NDCG@5 changes versus the original DASALC, parameter counts, and training times. Training time excludes feature preparation and the winner's one-time test scoring. The archived baseline time includes its final scoring passes.
