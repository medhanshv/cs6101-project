# DASALC cross-feature distillation grid

Extract this folder to `ltr/dasalc-extensions/dasalc-cross-feature-kd-grid/`.
Use the existing `ltr/.venv/` and Web30K Fold 1 under `ltr/data/`.
The expected raw files are `data/web30k/Fold1/{train,vali,test}.txt`. Existing
`data/cache/web30k_{train,vali,test}.npz` files also work if the raw files are absent.
The experiment writes memory-mapped parser caches inside this folder so concurrent
workers can share pages. The original dataset and existing caches are read-only.

## Configure and verify

Place your supplied checkpoint at `teacher.pt` and edit `student_config.json`.
The default student has four 512-wide pointwise blocks with σ = 0.5. The first
block projects its residual shortcut from 136 to 512 dimensions. Later shortcuts
are identities. Set `pointwise_residual` to `false` for a non-residual student.
The student can score raw 136-feature lists on its own using the best checkpoint's
`spec.student` configuration, `config.make_student`, and `model_state_dict`.

From the experiment directory:

```bash
../../.venv/bin/python run_experiments.py --dry-run
../../.venv/bin/python run_experiments.py --inspect-teacher
```

On a GPU allocation, run `../../.venv/bin/python run_experiments.py --validate-only`
to check the teacher before submitting the full grid. The same check runs before
every grid. The launcher loads weights strictly into the reference teacher,
disables gradients, and scores full validation queries in evaluation mode. The
known target is **0.504589** with absolute tolerance 0.0005. The default
right-continuous ECDF gives each raw value the fraction of training values less
than or equal to it. Percentiles are recomputed from raw training rows. The
teacher receives clipped signed-log features followed by the percentile features.
The teacher model's internal log transform is disabled. To reproduce a different
checkpoint use `--teacher-checkpoint`, `--teacher-config` for constructor metadata,
and `--expected-teacher-val-ndcg5` or `--teacher-results` for its recorded score.
The teacher result JSON can use `{"validation":{"ndcg@5_excl_invalid":0.504589}}`.

## Run on the cluster

Submit from this directory. The scripts request one GPU by default. These examples
also show how to override the allocation and pass the original baseline results.

```bash
qsub run.pbs
qsub -l select=1:ncpus=8:ngpus=4:mem=32gb -v KD_BASELINE_RESULTS=/absolute/four_seed_results run.pbs

sbatch run.slurm
sbatch --gres=gpu:4 run.slurm --baseline-results /absolute/four_seed_results
```

PBS queue is selectable with `qsub -q QUEUE`. Slurm defaults to `l40`. Edit the
directives or pass scheduler overrides for CPU, memory and walltime. Set
`KD_VALIDATE_ONLY=1` in the submitted environment for a validation-only job.
The launcher uses a scheduler-provided `CUDA_VISIBLE_DEVICES` mask when available,
or explicit Slurm GPU IDs or local-host `PBS_GPUFILE` assignments. It fails if it
only finds a GPU count. The job must run on one node. For a manually allocated GPU
session, preserve the authorized CUDA mask and invoke the launcher directly:

```bash
../../.venv/bin/python run_experiments.py --baseline-results /absolute/four_seed_results
```

The default queue is α = {0.10, 0.20}, T = {1.0, 2.0}, seeds {0, 1}.
Each available GPU runs one student and takes the next pending run as soon as it
finishes. For a custom positive-weight grid pass `--alpha`, `--temperature`, and
`--seeds` as space-separated lists. Each run initializes from scratch.
Training uses FP32 tensors with TF32 CUDA matmul/cuDNN enabled, matching the
reference trainer. At most the first `train_list_size` documents per query enter
training. Teacher scores are cached in that same document order. Evaluation
uses full queries. The train subset is fixed across runs with sampling seed 12345.

Rerun the same command after cancellation. Verified completed runs are skipped.
An incomplete run restarts from its seed. Failed runs get one automatic retry by
default, adjustable with `--retries`. Logs, per-epoch metrics and checkpoints are
keyed by α, T, seed, student config and teacher/data identity. See
`results/progress.json` for incremental status and `logs/` for job and worker logs.

## Loss and selection

The supervised term sums relevance-weighted negative log probabilities across
the batch and divides by total batch relevance. It is the reference
TF-Ranking-style mean, with labels as weights. KD gives each query with positive
relevance equal weight. It uses the KL from the detached teacher to the student
after temperature scaling, over unpadded documents. The total is
`(1 - alpha) * ranking + alpha * T**2 * KD`. The logged raw KD is measured
before multiplication by `T**2`. Epoch losses are means of the optimizer-batch
losses. Non-finite losses and gradients fail the run.

NDCG uses exponential gain `2**label - 1` and logarithmic discount. All-zero
queries score zero in the inclusive metric and are omitted in the exclusion
metric. Each run keeps its best validation NDCG@5 excluding all-zero queries.
`min_delta` controls the patience counter. The grid ranks α–T settings by the
mean across seeds. The launcher writes the validation selection before it opens
the test split, then scores only the winning setting's checkpoints. Results give
sample SD across seeds.

## Import the baseline and read the results

Pass the original four-seed output directory with its
`trials/*/results/runs/*/result.json` files. Passing the standard
`comparison.json` or `per_seed_comparison.csv` inside that directory also resolves
the trial files. The aggregate alone lacks full configuration evidence.

For a compact JSON, copy the **actual** undistilled run configuration into
`config`, set `selection_metric` to `ndcg@5_excl_invalid`, and supply the per-seed
values as `per_seed`, a list of objects with fields `seed` and
`ndcg@5_excl_invalid`. For CSV, use those two columns and put the same
`config` and `selection_metric` into the adjacent `<stem>.config.json`. The
importer compares all student configuration fields and explicitly matches seeds.
Missing or incompatible baselines are marked unavailable.

The final report is `results/comparison.md`, with `ranking.csv`, `summary.json`
and four PNG plots beside it. To add a baseline after training and refresh the
report, run:

```bash
../../.venv/bin/python analyze_results.py --baseline-results /absolute/four_seed_results
```

## Tests

The project uses PyTorch, NumPy, scikit-learn and Matplotlib from the existing
environment. Run CPU tests with `../../.venv/bin/python -m pytest -q` if pytest
is installed there. The tests include synthetic checkpoints, masked losses,
allocation and queue simulation, resume checks, and a tiny CPU training and
selection flow. The real checkpoint and validation preflight require your
checkpoint, Fold 1 data and an allocated CUDA device.
