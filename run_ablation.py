#!/usr/bin/env python3
"""Cumulative component ablation of DASALC on Web30K (paper Table 4 style).

Table 4 of Qin et al. (ICLR 2021) is on Istella. The same ladder on Web30K can be
assembled from the paper's appendix, so every row here has a paper number:

    row       components                      paper Web30K NDCG@5   source
    DNN       DNN, no log1p                   44.99                 Table 5
    +log1p    + signed log1p                  48.22                 Tables 5, 7
    +SA       + self-attention (concat)       50.15                 Table 7
    +LC       + latent cross                  50.49                 Table 7
    +DA       + Gaussian noise (sigma)        50.92 (sigma = 1.5)   Table 8
    +ens      + average of the +DA seeds      51.72                 Table 3

Everything not being ablated is held fixed at the official TF-Ranking
research/dasalc.py Web30K configuration (run_web30k.REFERENCE): 512 x 2 tower +
linear h_out, input BN, dropout 0.4, 4 attention layers x 2 heads x 100, Adam 1e-3,
batch 128, train lists of 200, 15k steps, best validation checkpoint.

Notes on the rows
-----------------
* "+SA" = attention WITHOUT latent cross: the paper's Appendix B.3 then
  concatenates item and context features (cross_mode="concat").
* Before "+DA", sigma = 0 for BOTH noise draws. "+DA" uses DA_SIGMAS[0] (paper
  1.5); extra rows run any other sigma in DA_SIGMAS (e.g. the value you tuned).
* Input BN stays ON in every row (it is part of the official tower). In the
  "DNN" row it therefore acts as Gaussian normalisation of the raw features; the
  extra row "DNN raw" (no log1p, no input BN) is the fully untransformed input.
* The paper's Web30K numbers come from separately tuned models, not one
  controlled ladder; ours change exactly one thing per row. Compare TRENDS
  (signs and rough sizes of the steps), not only absolute values.

Each row is trained with several seeds (mean +- std); the "+DA" rows use more
seeds because their runs double as the "+ens" ensemble members.

Results: results/web30k/dasalc/ablation/
    search_results.json    per-run results (restart-safe, like run_web30k.py)
    ablation_summary.json  the table below in machine-readable form
    ablation_table.md      markdown table for the write-up

Usage:
    python run_ablation.py --dry-run          # list queue, validate commands
    python run_ablation.py                    # train everything, then summarise
    python run_ablation.py --summary          # rebuild the table (no training)
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import run_web30k as rw

# All run_web30k helpers read these module globals at call time, so redirecting
# them here keeps the ablation in its own results tree.
rw.RESULTS_DIR = rw.ROOT / "results" / "web30k" / "dasalc" / "ablation"
rw.RUNS_DIR = rw.RESULTS_DIR / "runs"
rw.SEARCH_RESULTS = rw.RESULTS_DIR / "search_results.json"

import train_ensemble as te  # noqa: E402  (uses rw.RUNS_DIR, now redirected)


# -----------------------------------------------------------------------------
# Ablation ladder
# -----------------------------------------------------------------------------

ROW_SEEDS = [0]              # seeds for every row
ENS_SEEDS = [0, 1, 2, 3, 4]        # seeds for "+DA" rows (= ensemble members)
DA_SIGMAS = [1.5]             # first = main "+DA" row (paper); rest = extra rows

BASE = dict(rw.REFERENCE)          # official Web30K configuration

# (key, display name, overrides, paper Web30K NDCG@5 or None, is_extra)
ROWS: List[Tuple[str, str, dict, Optional[float], bool]] = [
    ("dnn", "DNN", dict(log1p="off", attention="off", noise_sigma=0.0), 44.99, False),
    ("log1p", "+log1p", dict(log1p="on", attention="off", noise_sigma=0.0), 48.22, False),
    ("sa", "+SA", dict(attention="on", cross_mode="concat", noise_sigma=0.0), 50.15, False),
    ("lc", "+LC", dict(attention="on", cross_mode="latent_cross", noise_sigma=0.0), 50.49, False),
]
for i, sigma in enumerate(DA_SIGMAS):
    ROWS.append((
        f"da_{sigma}",
        "+DA" if i == 0 else f"+DA (sigma={sigma})",
        dict(attention="on", cross_mode="latent_cross", noise_sigma=sigma),
        50.92 if sigma == 1.5 else None,
        i > 0,
    ))
ROWS.append(("dnn_raw", "DNN raw (no log1p, no input BN)",
             dict(log1p="off", input_bn="off", attention="off", noise_sigma=0.0), None, True))

PAPER_ENS = 51.72


def row_config(overrides: dict, seed: int) -> dict:
    config = dict(BASE, **overrides, seed=seed)
    config.setdefault("cross_mode", "latent_cross")
    return config


def build_trials() -> List[Tuple[str, str, dict]]:
    """(stage=row key, label, config); seed 0 of every main row first, extras last."""
    per_row: Dict[str, List[Tuple[str, str, dict]]] = {}
    for key, name, overrides, _, _ in ROWS:
        seeds = ENS_SEEDS if key.startswith("da_") else ROW_SEEDS
        per_row[key] = [(key, f"{name} seed={s}", row_config(overrides, s)) for s in seeds]

    main_keys = [r[0] for r in ROWS if not r[4]]
    extra_keys = [r[0] for r in ROWS if r[4]]
    ordered: List[Tuple[str, str, dict]] = []
    max_len = max(len(v) for v in per_row.values())
    for idx in range(max_len):            # round-robin over seeds -> early full table
        for key in main_keys:
            if idx < len(per_row[key]):
                ordered.append(per_row[key][idx])
    for key in extra_keys:
        ordered.extend(per_row[key])
    return ordered


# -----------------------------------------------------------------------------
# Training (same worker / caching machinery as run_web30k.py)
# -----------------------------------------------------------------------------


def train(trials: List[Tuple[str, str, dict]], gpus: List[str], retry_failed: bool) -> None:
    cached = rw.read_json(rw.SEARCH_RESULTS)
    if rw.recover_completed_trials(trials, cached):
        rw.atomic_json_dump(cached, rw.SEARCH_RESULTS)

    pending = []
    for stage, label, config in trials:
        tid = rw.config_id(config)
        old = cached.get(tid)
        if old is None or (retry_failed and old.get("status") == "failed"):
            pending.append((tid, stage, label, config))
    print(f"[ablation] trials={len(trials)} queued={len(pending)} GPUs={gpus}", flush=True)
    if not pending:
        return

    print("[setup] loading web30k once to build the data cache", flush=True)
    rw.load_dataset("web30k")

    jobs: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    abort = threading.Event()
    for item in pending:
        jobs.put(item)
    for _ in gpus:
        jobs.put(None)
    workers = [threading.Thread(target=rw.gpu_worker, args=(g, jobs, results, abort)) for g in gpus]
    for w in workers:
        w.start()

    n_ok = n_failed = 0
    for i in range(len(pending)):
        tid, entry = results.get()
        if entry is None:
            continue
        cached[tid] = entry
        rw.atomic_json_dump(cached, rw.SEARCH_RESULTS)
        if entry["status"] == "completed":
            n_ok += 1
            print(f"[parent] DONE ({i + 1}/{len(pending)}) {entry['label']}: {rw.one_line(entry)}", flush=True)
        else:
            n_failed += 1
            print(f"[parent] FAILED ({i + 1}/{len(pending)}) {entry['label']}", flush=True)
            print(entry.get("log_tail", entry.get("error", ""))[-3000:], flush=True)
            if n_ok == 0 and n_failed >= 2 and not abort.is_set():
                abort.set()
                print("[parent] first 2 trials failed with no success: skipping the rest", flush=True)

    jobs.join()
    for w in workers:
        w.join()


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------


def mean_std(xs: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(xs) if xs else float("nan"),
        "std": statistics.stdev(xs) if len(xs) > 1 else float("nan"),
        "n": len(xs),
    }


def summarize(trials: List[Tuple[str, str, dict]], combine: str, with_ensemble: bool) -> None:
    cached = rw.read_json(rw.SEARCH_RESULTS)
    by_row: Dict[str, List[Tuple[str, dict, dict]]] = {}
    for stage, _, config in trials:
        tid = rw.config_id(config)
        entry = cached.get(tid)
        if entry and entry.get("status") == "completed":
            by_row.setdefault(stage, []).append((tid, config, entry))

    def metric(e: dict, split: str, key: str = "ndcg@5_excl_invalid") -> float:
        return float((e.get(split) or {}).get(key, float("nan")))

    rows_out = []
    prev_test: Optional[float] = None
    for key, name, _, paper, is_extra in ROWS:
        done = by_row.get(key, [])
        test = mean_std([metric(e, "test") for _, _, e in done])
        vali = mean_std([metric(e, "validation") for _, _, e in done])
        train_sub = mean_std([metric(e, "train_subset") for _, _, e in done])
        delta = (test["mean"] - prev_test) if (prev_test is not None and done and not is_extra) else None
        rows_out.append({"row": name, "key": key, "extra": is_extra, "paper_ndcg5": paper,
                         "test": test, "vali": vali, "train_subset": train_sub, "delta_test": delta})
        if done and not is_extra:
            prev_test = test["mean"]

    # "+ens": ensemble of the main "+DA" row's seeds (and of each extra DA row).
    ens_rows = []
    if with_ensemble:
        for key, name, _, _, is_extra in ROWS:
            if not key.startswith("da_"):
                continue
            members = [(tid, cfg["seed"], cfg) for tid, cfg, _ in by_row.get(key, [])]
            if len(members) < 2:
                print(f"[summary] {name}: fewer than 2 finished seeds, ensemble skipped", flush=True)
                continue
            report = te.evaluate_ensemble(members, combine)
            final = report["ensemble_by_k"][-1]
            ens_rows.append({
                "row": "+ens" if not is_extra else f"+ens ({name})",
                "key": f"ens_{key}", "extra": is_extra,
                "paper_ndcg5": PAPER_ENS if not is_extra else None,
                "k": final["k"],
                "test": final["test"]["ndcg@5_excl_invalid"],
                "vali": final["vali"]["ndcg@5_excl_invalid"],
                "test_full": final["test"], "combine": combine,
            })

    summary = {"rows": rows_out, "ensemble": ens_rows,
               "note": "NDCG@5 on Web30K Fold1, invalid (all-zero-label) queries excluded"}
    rw.atomic_json_dump(summary, rw.RESULTS_DIR / "ablation_summary.json")

    # ---- console + markdown -----------------------------------------------------
    def pct(x: float) -> str:
        return "n/a" if x != x else f"{100 * x:.2f}"

    lines = [
        "| Row | Paper (Web30K) | Ours test NDCG@5 (mean ± std, n) | Δ vs prev | Vali NDCG@5 | Train-subset NDCG@5 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows_out:
        t = r["test"]
        sd = "" if t["std"] != t["std"] else f" ± {100 * t['std']:.2f}"
        delta = "" if r["delta_test"] is None else f"{100 * r['delta_test']:+.2f}"
        paper = "–" if r["paper_ndcg5"] is None else f"{r['paper_ndcg5']:.2f}"
        name = f"*{r['row']}* (extra)" if r["extra"] else r["row"]
        lines.append(f"| {name} | {paper} | {pct(t['mean'])}{sd} (n={t['n']}) | {delta} | "
                     f"{pct(r['vali']['mean'])} | {pct(r['train_subset']['mean'])} |")
    for e in ens_rows:
        paper = "–" if e["paper_ndcg5"] is None else f"{e['paper_ndcg5']:.2f}"
        name = f"*{e['row']}* (extra)" if e["extra"] else e["row"]
        lines.append(f"| {name} | {paper} | {pct(e['test'])} (k={e['k']}, {e['combine']}) | | {pct(e['vali'])} | |")

    table = "\n".join(lines)
    md = (
        "# DASALC cumulative ablation on Web30K (Fold 1)\n\n"
        "NDCG@5 × 100 on the test set, queries without relevant documents excluded "
        "(paper convention). Each row adds one component to the row above; everything "
        "else is the official TF-Ranking Web30K configuration. Paper numbers are from "
        "Tables 3, 5, 7, 8 of Qin et al. (ICLR 2021). Rows marked *extra* are not part "
        "of the cumulative ladder.\n\n" + table + "\n"
    )
    (rw.RESULTS_DIR / "ablation_table.md").write_text(md, encoding="utf-8")
    print("\n" + table, flush=True)
    print(f"\n[summary] saved {rw.RESULTS_DIR / 'ablation_summary.json'}", flush=True)
    print(f"[summary] saved {rw.RESULTS_DIR / 'ablation_table.md'}", flush=True)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DASALC cumulative ablation on Web30K")
    p.add_argument("--gpus", default="auto", help="GPU ids or 'auto' (scheduler's CUDA_VISIBLE_DEVICES)")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="list the queue and validate commands only")
    p.add_argument("--summary", action="store_true", help="skip training; rebuild the table")
    p.add_argument("--no-ensemble", action="store_true", help="skip the +ens evaluation (needs a GPU)")
    p.add_argument("--combine", choices=["mean", "zmean"], default="mean")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rw.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    trials = build_trials()
    rw.validate_commands(trials)

    if args.dry_run:
        cached = rw.read_json(rw.SEARCH_RESULTS)
        print(f"[ablation] results dir: {rw.RESULTS_DIR}")
        for stage, label, config in trials:
            tid = rw.config_id(config)
            state = (cached.get(tid) or {}).get("status", "queued")
            print(f"  {tid} [{state:9}] {label}")
        return

    if not args.summary:
        train(trials, rw.resolve_gpus(args.gpus), args.retry_failed)
    summarize(trials, args.combine, with_ensemble=not args.no_ensemble)


if __name__ == "__main__":
    main()