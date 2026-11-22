# DASALC percentile experiments on Yahoo Set 1

Run signed log1p plus either global or query-wise percentiles on Yahoo Learning to Rank Challenge Set 1. Yahoo's 700 raw columns become 1,400 model inputs. Global percentiles use the training split's feature distributions. Query percentiles use average ranks over each full query before truncation or padding.

The default job runs the two percentile variants using the fixed training settings from the Web30K sweep winner, with Yahoo input dimensions and splits. It selects the winner by validation NDCG@5 excluding all-zero queries and scores that variant on test. To measure lift over the same architecture with signed log1p alone, run the optional Yahoo baseline. Comparisons use Yahoo scores throughout.

## Slurm

Extract this directory next to `dasalc_percentile/` under `ltr/dasalc-extensions/`. The script uses `ltr/.venv-prajna/bin/python` and `ltr/data/yahoo/` by default. The data directory must contain `set1.train.txt`, `set1.valid.txt`, and `set1.test.txt`.

```bash
cd ltr/dasalc-extensions/dasalc_yahoo_percentile
mkdir -p logs
sbatch dasalc_yahoo_percentile.slurm
```

The Slurm script requests two GPUs from partition and QoS `l40`. It launches global on `cuda:0` and query on `cuda:1` after building the caches. If your dataset lives elsewhere, override the path when submitting.

```bash
sbatch --export=ALL,YAHOO_SET1=/absolute/path/to/yahoo dasalc_yahoo_percentile.slurm
```

If you want to measure lift against a matched log-only run, submit the optional baseline after the two-variant job releases its results lock:

```bash
sbatch --gres=gpu:1 --export=ALL,YAHOO_EXPERIMENT=baseline dasalc_yahoo_percentile.slurm
```

For a single GPU without Slurm, run `python -u run_experiments.py --data-dir /absolute/path/to/yahoo --device cuda:0`. Open `run_yahoo_percentiles.ipynb` next to the launcher to run from a GPU-enabled Jupyter kernel.

Read `results/comparison.md` for validation and test NDCG. Per-run logs and checkpoints are in `results/global/`, `results/query/`, and `results/baseline/`. The launcher reuses finished runs for the same configuration and data sources. Keep at least 15 GB free for cached features and temporary arrays.
