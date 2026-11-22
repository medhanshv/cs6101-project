# DASALC — residual pointwise tower (MSLR-WEB30K, Fold 1)

A fully standalone implementation of the **20-configuration** residual-pointwise
DASALC search, based on the supplied `dasalc.py`, `run_dasalc.py`, `data.py`, and
`metrics.py`. No imports from the original project. **This package has not been
executed or tested by the assistant.**

## Directory layout

Place this folder at:

```text
ltr/
├── .venv-prajna/
├── data/
│   ├── cache/web30k_{train,vali,test}.npz  # if previously generated
│   └── web30k/Fold1/{train,vali,test}.txt  # needed only if no cache
└── dasalc-extensions/
    └── dasalc-residual/
        ├── model.py               # attention/latent cross unchanged
        ├── data.py                # self-contained Fold 1 loader
        ├── train.py               # one config, NO TEST evaluation
        ├── evaluate.py            # NDCG@1/5/10 with/without invalid queries
        ├── run_search.py          # 20-config sequential search, resume/finalize
        ├── analyze_results.py     # table, deltas, four plots
        ├── io_utils.py
        ├── verify.py              # optional synthetic tests YOU can run
        ├── requirements.txt
        ├── submit.slurm
        ├── README.md
        ├── logs/
        ├── checkpoints/
        └── results/runs/
```

The default dataset directory is resolved automatically to `../../data`
relative to this folder, i.e. `ltr/data`. The submission script always uses
`ltr/.venv-prajna/bin/python`.

## Architecture: only pointwise residuals are new

For each `num_dnn_layers` nonlinear block, use

```text
residual(x) = shortcut(x) + Dropout(BN(ReLU(Dense(x))))
```

The first block takes 136 features and projects its **shortcut** to hidden
width H via a learned linear layer. All later shortcuts are identities. The
original final `h_out: Dense(H,H)` is retained **after** these nonlinear blocks
and does not count toward `num_dnn_layers`.

Unchanged from the uploaded PyTorch reproduction: signed log1p and clipping;
masked input BatchNorm; input noise on pointwise inputs; clean signed-log input
to context tower with separate noise after its ReLU projection; four
self-attention layers; two Keras-style 100-dim-per-head attention heads;
attention residual/dropout/LayerNorm; masked context BN and context projection;
`h + h*c` latent cross; ranking head; Xavier initialization; masked padding;
listwise softmax loss. Masked BN over valid rows, rather than padded rows, is
an **existing** behavior of your provided reproduction, not a new extension.

No other architecture experiments or modified losses are involved.

## Search grid

| Variable | Values |
|---|---|
| Pointwise nonlinear residual blocks | 2, 3, 4, 5, 6 |
| Hidden width | 512, 1024 |
| Gaussian noise σ, both branches | 0.5, 1.0 |

20 total; four attention layers, two heads, head size 100, dropout 0.4, Adam
learning rate 0.001, batch size 128, evaluation batch 64, 15,000 step max,
200-epoch max, early stopping patience 10, 1e-5 min improvement, FP32,
seed 0, and first 200 documents per training list are **fixed**.

## Run locally / interactively on an assigned GPU

```bash
cd ~/ltr/dasalc-extensions/dasalc-residual
../../.venv-prajna/bin/python -u run_search.py --device cuda:0
```

Alternatively, activate your LTR virtual environment first, then run
`python run_search.py`. For CPU-only smoke/training, `--device cpu` is accepted,
although actual Web30K training is meant for a GPU.

Choose a single configuration (held-out test is **not** evaluated):

```bash
../../.venv-prajna/bin/python -u run_search.py \
  --layers 4 --hidden 1024 --sigma 0.5 --device cuda:0
```

The full grid can be run afterward and will automatically skip that successful
single configuration. By default, one configuration runs at a time and only
**one GPU** is used; there is no DataParallel/DDP.

To supply a different data folder:

```bash
../../.venv-prajna/bin/python -u run_search.py \
  --data-dir /absolute/path/to/ltr/data --device cuda:0
```

## Run with SLURM

From the project folder:

```bash
sbatch submit.slurm
```

The script allocates **one GPU**, eight CPU cores, 64 GB RAM and almost six
days. Change the `#SBATCH` resource limits or add a partition line as required
by your cluster (`#SBATCH --partition=dgx`, for example). It does not expose
extra GPU devices or allocate one GPU per configuration.

```bash
squeue -u "$USER"
tail -f slurm-dasalc_residual-<jobid>.out
```

`slurm-%x-%j.out` and `.err` appear in the directory where `sbatch` is called;
submit from this directory for easy access. In `submit.slurm`, `cuda:0` refers
to the first **Slurm-visible** GPU, regardless of its physical index.

## Resume/retry

```bash
# Same exact command after an interruption: skips completed configurations
sbatch submit.slurm

# Retry configs explicitly marked FAILED (e.g. after environment fixes)
../../.venv-prajna/bin/python -u run_search.py --device cuda:0 --retry-failed
```

Every finished config has `results/runs/<run-id>/result.json`, a checkpoint in
`checkpoints/<run-id>/best.pt`, a separate `logs/<run-id>.log`, and
`results/runs/<run-id>/history.jsonl`. The aggregated
`results/search_results.json` is atomically updated after each **attempt**.

A run interrupted halfway through an epoch is **restarted from seed 0 for that
configuration**; already completed configurations are never rerun. Optimizer-
state resumption inside an unfinished configuration is not implemented.
`failure.json` captures a traceback when a configuration fails. Failed configs
are skipped on the next launch unless `--retry-failed` is supplied.

## Validation selection and testing

Each epoch, full-query-list validation is scored. The best checkpoint per run
is selected with **validation NDCG@5 excluding all-zero-relevance queries**, and
its training step and epoch are recorded. The same NDCG evaluation also reports
NDCG@1, @5 and @10 with invalid queries counted as zero.

**Test data is not even loaded before model selection.** When the complete
20-configuration grid has been attempted, `run_search.py` selects the best
successful run using validation NDCG@5 only and evaluates **only that one**
checkpoint on the test set, saving `results/best_test.json`. If the grid is
partially complete, no test evaluation takes place. Failed configurations are
reported, not silently modified. Use `--no-finalize` to defer testing even
when the full grid has been attempted.

## Analysis

The search automatically calls analysis; to regenerate it independently:

```bash
../../.venv-prajna/bin/python analyze_results.py
```

Output:

```text
results/search_results.json
results/best_test.json              # created only after model selection
results/summary.csv
results/summary.md
results/plots/ndcg_vs_layers.png
results/plots/ndcg_vs_parameters.png
results/plots/convergence.png
results/plots/train_vs_validation.png
```

### Original non-residual baseline

The reference numbers supplied with the request are:

- L=2, H=512, σ=0.5; 987,501 parameters
- Val NDCG@5 excluding invalid: **0.501338**
- Test NDCG@5 excluding invalid: **0.501359**

The original `search_results.json` was **not among the uploaded source files**.
These values are used by default, and the original baseline is **never
retrained**. If you have that file on the cluster, use:

```bash
../../.venv-prajna/bin/python analyze_results.py \
  --baseline-json /path/to/original/search_results.json
```

or pass `--baseline-json` to `run_search.py`. The analyzer tries to locate the
L=2/H=512/σ=0.5 non-residual entry and import its full source entry. If the
legacy JSON schema cannot be identified, it explicitly reports this and
continues with the supplied baseline numbers.

Single-seed comparisons are descriptive only; they do not establish statistical
significance.

## Optional checks (not executed by the assistant)

```bash
../../.venv-prajna/bin/python verify.py
```

This tests 2–6 layers, 512/1024 hidden units, σ 0.5/1.0, first-block learned
shortcut, other identity shortcuts, parameter counts across depth, masked score
shape, forward/backward gradients, and finite tensors on synthetic data.

Dependencies: `torch`, `numpy`, `scikit-learn`, `matplotlib` (the provided
`.venv-prajna` may already contain them).

## Use all GPUs allocated by Slurm (parallel independent runs)

The **recommended** way to train the grid using two or more GPUs is:

```bash
cd ~/ltr/dasalc-extensions/dasalc-residual
sbatch submit_multi_gpu.slurm
```

`submit_multi_gpu.slurm` requests 2 GPUs by default. To request a different
number, edit only `#SBATCH --gres=gpu:2`; `run_multi_gpu.py` automatically
uses the assigned GPUs exposed by Slurm (it respects `CUDA_VISIBLE_DEVICES` and
`SLURM_JOB_GPUS`), and schedules one independent run per GPU. No DDP or
DataParallel is used. With two allocated GPUs, two of the 20 configurations
train simultaneously, and each GPU picks up another run as soon as it finishes.

Each worker restricts `CUDA_VISIBLE_DEVICES` to its own assigned GPU and sees
that GPU as `cuda:0`. The coordinator is the *only* process that updates the
aggregate results manifest and performs final held-out test evaluation. The
individual training jobs write `logs/residual_*.log`; launcher stdout/stderr
also lives in `logs/residual_*.worker.log`.

Existing completed runs are skipped, and crashed/interrupted configurations
can be retried on a new submission. To retry records explicitly marked failed:

```bash
../../.venv-prajna/bin/python -u run_multi_gpu.py --retry-failed
```

The data caches in `ltr/data/cache/` are initialized once before workers start,
so separate workers do not race to create cache files.

**Do not run `run_search.py` or another copy of `run_multi_gpu.py` concurrently
against the same results directory.** Cancel the old one-GPU job first if it is
still running. Previously completed configurations will still be reused.

## PBS cluster: use all allocated GPUs (recommended)

Submit **from the project directory** so `PBS_O_WORKDIR` resolves correctly:

```bash
cd ~/ltr/dasalc-extensions/dasalc-residual
qsub submit.pbs
```

The `submit.pbs` header requests **one node, two GPUs, eight CPUs, 64 GB
RAM**, and 72 hours. Change `ngpus=2` to another number if you receive a
different allocation; `run_multi_gpu.py` automatically dispatches one
independent experiment per allocated visible GPU. This trains two different
configurations concurrently with two GPUs, not a single model across two GPUs.
If your site requires a named GPU queue, add the appropriate `#PBS -q ...`
directive in the script. PBS sites differ in their maximum walltimes.

Paths resolve to `ltr/.venv-prajna/bin/python` and `ltr/data`, relative to
`PBS_O_WORKDIR` (= `ltr/dasalc-extensions/dasalc-residual` when submitted as
shown), not to the scheduler's spool directory. The Python launcher honors
PBS-provided `CUDA_VISIBLE_DEVICES`, and can also identify assigned devices
from common `PBS_GPUFILE` formats. If PBS does not expose which GPUs are
allocated on an unmasked shared node, it stops with an explanatory error
instead of launching experiments on other users' GPUs.

See the job log at `dasalc_residual.pbs.log`, and individual worker logs under
`logs/`. The launcher saves per-run checkpoints and results, skips completed
runs, and evaluates held-out test data only after the grid is attempted. Avoid
launching multiple copies of the search against the same output directory.

```bash
qstat -u "$USER"
# On some PBS installations:
qstat -f <job-id>
```
