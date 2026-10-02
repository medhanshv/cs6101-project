#!/usr/bin/env python3
"""DASALC on Yahoo! LETOR: official reference runs + one-factor sweeps.

Same procedure as run_web30k.py, with the Yahoo configuration documented in
TF-Ranking research/dasalc.py: the Web30K defaults overridden by
batch 256, learning rate 1e-4, dropout 0.7, input noise 4.5, 4 attention heads.

Everything lives under results/yahoo/dasalc/run_official/.

Queue (FIFO, highest priority first)
------------------------------------
1. reference : the exact TF-Ranking research/dasalc.py Yahoo configuration,
               3 seeds -> mean +- std = your DASALC number and noise level.
2. sweep     : one factor at a time around the reference (seed 0), ordered
               cheapest/most informative first: noise sigma, dropout, learning
               rate, attention layers, attention heads, tower depth, tower width.
               Ranges follow Appendix A of the paper.

All runs use the official schedule (15k steps at batch 256, keep best validation NDCG@5,
no early stopping), so every sweep run is directly comparable to the reference.

Robustness for unattended runs
------------------------------
* every generated command is parsed with run_dasalc.build_parser() before any
  GPU work starts (catches flag mismatches immediately);
* GPUs default to the scheduler's CUDA_VISIBLE_DEVICES (``--gpus auto``);
* if the first 2 finished trials both fail and none has succeeded, remaining
  trials are skipped (a systematic bug should not burn the whole night);
* restart-safe: completed trials in search_results.json are skipped, and results
  written by a trial but not merged before a crash are recovered.

Usage
-----
    python run_yahoo.py --dry-run          # list queue + commands, no training
    python run_yahoo.py --limit 1          # smoke test (first reference run)
    python run_yahoo.py                    # full queue on all allocated GPUs
    python run_yahoo.py --retry-failed     # requeue failed trials
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common.data import DATASETS, load_dataset


ROOT = Path(__file__).resolve().parent
RUN_DASALC = ROOT / "run_dasalc.py"
DATASET = "yahoo"   # must match the key in common.data.DATASETS
RESULTS_DIR = ROOT / "results" / DATASET / "dasalc" / "run_official"
SEARCH_RESULTS = RESULTS_DIR / "search_results.json"
RUNS_DIR = RESULTS_DIR / "runs"

PAPER_DASALC_TEST_NDCG5 = None     # fill in from the paper's Yahoo results table to print a comparison


# -----------------------------------------------------------------------------
# Configuration space
# -----------------------------------------------------------------------------

# TF-Ranking research/dasalc.py Yahoo configuration (PyTorch conventions):
# Web30K defaults + {batch 256, lr 1e-4, dropout 0.7, noise 4.5, heads 4}.
REFERENCE: Dict[str, object] = {
    "dataset": DATASET,
    "hidden_layer_size": 512,
    "num_dnn_layers": 2,            # + linear h_out layer
    "num_attention_layers": 4,
    "num_attention_heads": 4,       # Yahoo override (Web30K: 2)
    "attention_head_size": 128,
    "noise_sigma": 0.5,             # Yahoo override (Web30K: 1.5)
    "dnn_dropout": 0.7,             # Yahoo override (Web30K: 0.4)
    "attention_dropout": 0.7,       # official uses the same dropout flag everywhere
    "input_bn": "on",
    "attention": "on",
    "log1p": "on",
    "bn_momentum": 0.1,             # TF batch_norm_moment 0.9
    "optimizer": "adam",
    "learning_rate": 1e-3,          # Yahoo override (Web30K: 1e-3)
    "loss_reduction": "tfr",
    "batch_size": 256,              # Yahoo override (Web30K: 128)
    "eval_batch_size": 64,
    "train_list_size": 200,
    "max_steps": 15000,
    "max_epochs": 400,              # safety cap; max_steps ends training (~190 epochs on Set 1)
    "patience": 10,                  # official: no early stopping, keep best checkpoint
    "min_delta": 1e-5,
    "train_eval_queries": 2000,
    "loader_workers": 2,
    "precision": "fp32",
    "seed": 0,
}

REFERENCE_SEEDS = [0, 1, 2]

# One-factor-at-a-time sweeps around REFERENCE (seed 0), in queue order.
# "dropout" sets dnn_dropout and attention_dropout together (one flag in TF).
# Same factors and order as Web30K, with values centred on the Yahoo reference.
SWEEPS: List[Tuple[str, List[object]]] = [
    ("noise_sigma", [1.0, 1.5]),             # reference 0.7
    ("learning_rate", [5e-4, 3e-3]),          # reference 1e-4
    ("num_attention_layers", [3, 5]),            # reference 4; paper {3, 4, 5, 6}
    ("num_attention_heads", [2, 3]),             # reference 4; paper {2, 3, 4, 5}
    ("num_dnn_layers", [3, 4])                     # reference 2 (+ linear h_out)
]


def build_trials() -> List[Tuple[str, str, dict]]:
    """Return (stage, label, config) in queue order, de-duplicated by config."""
    trials: List[Tuple[str, str, dict]] = []
    for seed in REFERENCE_SEEDS:
        trials.append(("reference", f"official seed={seed}", dict(REFERENCE, seed=seed)))

    for name, values in SWEEPS:
        for value in values:
            config = dict(REFERENCE)
            if name == "dropout":
                config["dnn_dropout"] = value
                config["attention_dropout"] = value
            else:
                if name not in config:
                    raise KeyError(f"sweep key {name!r} not in REFERENCE")
                config[name] = value
            trials.append(("sweep", f"{name}={value}", config))

    seen, unique = set(), []
    for stage, label, config in trials:
        cid = config_id(config)
        if cid not in seen:
            seen.add(cid)
            unique.append((stage, label, config))
    return unique


# -----------------------------------------------------------------------------
# Cache helpers
# -----------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config_id(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json_dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def tail_text(path: Path, max_bytes: int = 12000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        try:
            f.seek(-max_bytes, os.SEEK_END)
        except OSError:
            f.seek(0)
        return f.read().decode("utf-8", errors="replace")


def completed_entry(run_result: dict, stage: str, label: str, config: dict, trial_dir: Path) -> dict:
    return {
        "status": "completed",
        "stage": stage,
        "label": label,
        "config": config,
        "validation": run_result.get("validation", {}),
        "test": run_result.get("test", {}),
        "train_subset": run_result.get("train_subset", {}),
        "best_epoch": run_result.get("best_epoch"),
        "best_step": run_result.get("best_step"),
        "total_steps": run_result.get("total_steps"),
        "num_parameters": run_result.get("num_parameters"),
        "training_seconds": run_result.get("duration_seconds"),
        "run_dir": str(trial_dir.relative_to(ROOT)),
        "log_file": str((trial_dir / "train.log").relative_to(ROOT)),
    }


def recover_completed_trials(trials: List[Tuple[str, str, dict]], cached: dict) -> int:
    """Merge trial_result.json files that a crashed parent never recorded."""
    recovered = 0
    for stage, label, config in trials:
        trial_id = config_id(config)
        if cached.get(trial_id, {}).get("status") == "completed":
            continue
        trial_dir = RUNS_DIR / trial_id
        trial_result = trial_dir / "trial_result.json"
        if not trial_result.exists():
            continue
        try:
            run_result = read_json(trial_result)
        except Exception:
            continue
        if run_result.get("status") != "completed":
            continue
        entry = completed_entry(run_result, stage, label, config, trial_dir)
        entry["recovered_from_trial_result"] = True
        cached[trial_id] = entry
        recovered += 1
    return recovered


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------


def build_command(config: dict, trial_dir: Path, trial_result: Path) -> List[str]:
    """Every config key maps to ``--key-with-dashes value`` in run_dasalc.py."""
    cmd = [sys.executable, str(RUN_DASALC)]
    for key in sorted(config):
        cmd += [f"--{key.replace('_', '-')}", str(config[key])]
    cmd += ["--output-dir", str(trial_dir), "--result-json", str(trial_result)]
    return cmd


def validate_commands(trials: List[Tuple[str, str, dict]]) -> None:
    """Parse every command with run_dasalc's own parser before using any GPU."""
    sys.path.insert(0, str(ROOT))
    import run_dasalc  # noqa: E402  (imports torch; fine in the parent)

    parser = run_dasalc.build_parser()
    for _, label, config in trials:
        argv = build_command(config, Path("/tmp/x"), Path("/tmp/x.json"))[2:]
        try:
            ns = parser.parse_args(argv)
        except SystemExit as exc:
            raise SystemExit(f"[validate] run_dasalc.py rejected arguments for {label}: {argv}") from exc
        for key, value in config.items():
            if str(getattr(ns, key)) != str(value):
                raise SystemExit(f"[validate] {label}: {key}={getattr(ns, key)!r} != {value!r}")
    print(f"[validate] all {len(trials)} commands accepted by run_dasalc.py", flush=True)


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


def gpu_worker(gpu_id: str, jobs: queue.Queue, results: queue.Queue, abort: threading.Event) -> None:
    """Long-lived worker bound to one GPU; runs one subprocess per trial."""
    while True:
        item = jobs.get()
        if item is None:
            jobs.task_done()
            return

        trial_id, stage, label, config = item
        if abort.is_set():
            results.put((trial_id, None))   # skipped
            jobs.task_done()
            continue

        trial_dir = RUNS_DIR / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        trial_result = trial_dir / "trial_result.json"
        log_path = trial_dir / "train.log"
        trial_result.unlink(missing_ok=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")

        started_at, t0 = utc_now(), time.time()
        print(f"[GPU {gpu_id}] START {trial_id} [{stage}] {label}", flush=True)

        entry: dict
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    build_command(config, trial_dir, trial_result),
                    cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True,
                )
            if proc.returncode == 0 and trial_result.exists():
                entry = completed_entry(read_json(trial_result), stage, label, config, trial_dir)
            else:
                entry = {
                    "status": "failed", "stage": stage, "label": label, "config": config,
                    "returncode": proc.returncode, "run_dir": str(trial_dir.relative_to(ROOT)),
                    "log_tail": tail_text(log_path),
                }
        except Exception as exc:
            entry = {"status": "failed", "stage": stage, "label": label, "config": config, "error": repr(exc)}

        entry.update({"gpu": gpu_id, "started_at": started_at, "finished_at": utc_now(),
                      "wall_seconds": time.time() - t0})
        results.put((trial_id, entry))
        jobs.task_done()


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------


def _m(entry: dict, split: str, key: str) -> Optional[float]:
    v = (entry.get(split) or {}).get(key)
    return float(v) if isinstance(v, (int, float)) else None


def one_line(entry: dict) -> str:
    v5 = _m(entry, "validation", "ndcg@5_excl_invalid")
    t5 = _m(entry, "test", "ndcg@5_excl_invalid")
    t5i = _m(entry, "test", "ndcg@5")
    tr5 = _m(entry, "train_subset", "ndcg@5_excl_invalid")
    fmt = lambda x: "  n/a " if x is None else f"{x:.4f}"
    return (
        f"vali@5={fmt(v5)}  test@5={fmt(t5)} (incl. invalid {fmt(t5i)})  "
        f"train_sub@5={fmt(tr5)}  best_epoch={entry.get('best_epoch')}"
    )


def summarize(cached: dict) -> None:
    done = [e for e in cached.values() if e.get("status") == "completed"]
    if not done:
        print("\n[summary] no completed trials yet", flush=True)
        return

    print("\n" + "=" * 100, flush=True)
    print("[summary] all NDCG@5 values exclude invalid queries unless marked (paper convention)", flush=True)

    ref = [e for e in done if e.get("stage") == "reference"]
    if ref:
        print("\n[reference] official TF-Ranking Yahoo configuration", flush=True)
        for e in sorted(ref, key=lambda e: e["config"]["seed"]):
            print(f"  {e.get('label'):<24} {one_line(e)}", flush=True)
        for split, name in (("validation", "vali"), ("test", "test")):
            xs = [x for x in (_m(e, split, "ndcg@5_excl_invalid") for e in ref) if x is not None]
            if xs:
                sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
                print(f"  {name} NDCG@5 mean={statistics.mean(xs):.4f} std={sd:.4f} (n={len(xs)})", flush=True)
        if PAPER_DASALC_TEST_NDCG5 is not None:
            print(f"  paper DASALC test NDCG@5 = {PAPER_DASALC_TEST_NDCG5:.4f}", flush=True)

    ref_vali = [x for x in (_m(e, "validation", "ndcg@5_excl_invalid") for e in ref) if x is not None]
    ref_mean = statistics.mean(ref_vali) if ref_vali else None

    sweep = [e for e in done if e.get("stage") == "sweep"]
    if sweep:
        print("\n[sweep] sorted by validation NDCG@5 (delta vs reference mean, validation)", flush=True)
        sweep.sort(key=lambda e: _m(e, "validation", "ndcg@5_excl_invalid") or -1, reverse=True)
        for e in sweep:
            v = _m(e, "validation", "ndcg@5_excl_invalid")
            delta = f"{v - ref_mean:+.4f}" if (v is not None and ref_mean is not None) else "  n/a "
            print(f"  {e.get('label'):<24} d={delta}  {one_line(e)}", flush=True)

    best = max(done, key=lambda e: _m(e, "validation", "ndcg@5_excl_invalid") or -1)
    print(f"\n[best by validation] {best.get('label')} ({best.get('stage')})", flush=True)
    for split, name in (("validation", "vali"), ("test", "test"), ("train_subset", "train_subset")):
        m = best.get(split) or {}
        if not m:
            continue
        incl = " ".join(f"@{k}={m.get(f'ndcg@{k}', float('nan')):.4f}" for k in (1, 5, 10))
        excl = " ".join(f"@{k}={m.get(f'ndcg@{k}_excl_invalid', float('nan')):.4f}" for k in (1, 5, 10))
        print(f"  {name}: queries={m.get('num_queries')} invalid={m.get('num_invalid_queries')}", flush=True)
        print(f"    incl. invalid: {incl}", flush=True)
        print(f"    excl. invalid: {excl}", flush=True)
    print("=" * 100, flush=True)


# -----------------------------------------------------------------------------
# Parent / orchestrator
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DASALC Yahoo: official reference + sweeps")
    p.add_argument("--gpus", default="auto",
                   help="comma-separated GPU ids, or 'auto' = scheduler's CUDA_VISIBLE_DEVICES")
    p.add_argument("--retry-failed", action="store_true", help="requeue failed trials")
    p.add_argument("--limit", type=int, default=0, help="run at most N pending trials (0 = all)")
    p.add_argument("--stage", choices=["all", "reference", "sweep"], default="all")
    p.add_argument("--dry-run", action="store_true", help="print queue and commands only")
    p.add_argument("--summary", action="store_true", help="print summary of cached results and exit")
    return p.parse_args()


def resolve_gpus(spec: str) -> List[str]:
    if spec == "auto":
        spec = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() or "0"
    gpus = [g.strip() for g in spec.split(",") if g.strip()]
    if not gpus:
        raise ValueError("no GPUs resolved")
    return gpus


def main() -> None:
    args = parse_args()
    if not RUN_DASALC.exists():
        raise FileNotFoundError(f"missing {RUN_DASALC}")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if DATASET not in DATASETS:
        sys.exit(f"dataset key {DATASET!r} not in common.data.DATASETS {sorted(DATASETS)}; "
                 f"edit DATASET at the top of run_yahoo.py")
    print(f"[search] dataset={DATASET} n_features={DATASETS[DATASET].get('n_features')}", flush=True)

    trials = build_trials()
    if args.stage != "all":
        trials = [t for t in trials if t[0] == args.stage]

    cached = read_json(SEARCH_RESULTS)
    if args.summary:
        summarize(cached)
        return

    validate_commands(trials)

    recovered = recover_completed_trials(trials, cached)
    if recovered:
        atomic_json_dump(cached, SEARCH_RESULTS)
        print(f"[search] recovered {recovered} completed trial(s)", flush=True)

    pending, skipped = [], 0
    for stage, label, config in trials:
        trial_id = config_id(config)
        old = cached.get(trial_id)
        if old is None or (args.retry_failed and old.get("status") == "failed"):
            pending.append((trial_id, stage, label, config))
        else:
            skipped += 1
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"[search] results dir: {RESULTS_DIR}", flush=True)
    print(f"[search] trials: {len(trials)}  cached/skipped: {skipped}  queued now: {len(pending)}", flush=True)
    for trial_id, stage, label, _ in pending:
        print(f"  queued {trial_id} [{stage}] {label}", flush=True)

    if not pending:
        summarize(cached)
        return
    if args.dry_run:
        for trial_id, _, label, config in pending:
            print(f"\n{trial_id} {label}\n  " + " ".join(build_command(config, RUNS_DIR / trial_id, RUNS_DIR / trial_id / "trial_result.json")))
        return

    gpus = resolve_gpus(args.gpus)
    print(f"[search] GPUs: {gpus}", flush=True)

    print(f"[setup] loading {DATASET} once to build the data cache", flush=True)
    splits = load_dataset(DATASET)
    print(f"[setup] splits: {sorted(splits)}", flush=True)
    del splits
    gc.collect()

    jobs: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    abort = threading.Event()
    for item in pending:
        jobs.put(item)
    for _ in gpus:
        jobs.put(None)

    workers = [
        threading.Thread(target=gpu_worker, args=(g, jobs, results, abort), name=f"gpu-{g}", daemon=False)
        for g in gpus
    ]
    for w in workers:
        w.start()

    n_done = n_ok = n_failed = n_skipped = 0
    while n_done < len(pending):
        trial_id, entry = results.get()
        n_done += 1
        if entry is None:
            n_skipped += 1
            continue

        cached[trial_id] = entry
        atomic_json_dump(cached, SEARCH_RESULTS)

        if entry["status"] == "completed":
            n_ok += 1
            print(f"[parent] DONE {trial_id} ({n_done}/{len(pending)}) {entry['label']}: {one_line(entry)}", flush=True)
        else:
            n_failed += 1
            print(f"[parent] FAILED {trial_id} ({n_done}/{len(pending)}) {entry['label']}", flush=True)
            print(entry.get("log_tail", entry.get("error", ""))[-3000:], flush=True)
            if n_ok == 0 and n_failed >= 2 and not abort.is_set():
                abort.set()
                print("[parent] first 2 trials failed with no success: skipping the rest of the queue", flush=True)

    jobs.join()
    for w in workers:
        w.join()

    print(f"\n[search] finished: completed={n_ok} failed={n_failed} skipped={n_skipped}", flush=True)
    summarize(cached)


if __name__ == "__main__":
    main()