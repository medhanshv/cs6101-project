#!/usr/bin/env python3
"""Train several seeds of one DASALC config and evaluate their ensemble.

1. Pick a base config from run_official/search_results.json (by --label,
   --trial, or --best = best validation NDCG@5 excluding invalid queries).
2. Train that config for every seed in --seeds, in parallel on the allocated GPUs.
   Runs land in run_official/runs/<trial_id>/ (same ids as run_web30k.py), so
   seeds that are already trained are reused, never retrained.
3. Load every member's best.pt, score validation and test (fp32, full lists),
   average the scores per document, and report NDCG@{1,5,10} both with invalid
   queries counted as 0 and excluded, for:
     * each member,
     * members' mean +- std (= "DASALC" with an error bar),
     * the ensemble of the first k members, k = 2..N ("DASALC-ens" at k = N).

Score combination: ``mean`` (default) averages raw scores; ``zmean`` standardises
each member's scores within a query first (guards against scale differences).

Results: run_official/ensembles/<name>/ensemble_result.json

Usage:
    python train_ensemble.py --label "noise_sigma=0.5"          # seeds 0-4
    python train_ensemble.py --best --seeds 0,1,2
    python train_ensemble.py --trial ccdb4481ff40 --skip-training   # only re-evaluate
    python train_ensemble.py --label "noise_sigma=0.5" --dry-run
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import statistics
import sys
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import run_web30k as rw  # ROOT, RUNS_DIR, config_id, gpu_worker, ... (no torch import)


ENSEMBLE_DIR = rw.RESULTS_DIR / "ensembles"
NDCG_KS = (1, 5, 10)


# -----------------------------------------------------------------------------
# Base config selection
# -----------------------------------------------------------------------------


def select_base(args: argparse.Namespace) -> Tuple[str, dict]:
    cached = rw.read_json(rw.SEARCH_RESULTS)
    done = {tid: e for tid, e in cached.items() if e.get("status") == "completed"}
    if not done:
        sys.exit(f"no completed trials in {rw.SEARCH_RESULTS}")

    if args.trial:
        if args.trial not in cached:
            sys.exit(f"trial {args.trial} not found in {rw.SEARCH_RESULTS}")
        entry = cached[args.trial]
    elif args.label:
        matches = [e for e in cached.values() if e.get("label") == args.label]
        if len(matches) != 1:
            labels = sorted({str(e.get("label")) for e in cached.values()})
            sys.exit(f"label {args.label!r} matched {len(matches)} trials; available: {labels}")
        entry = matches[0]
    else:  # --best
        def vali(e: dict) -> float:
            return float((e.get("validation") or {}).get("ndcg@5_excl_invalid", -1.0))
        entry = max(done.values(), key=vali)
        print(f"[base] best by validation NDCG@5: {entry.get('label')} ({vali(entry):.4f})", flush=True)

    return str(entry.get("label", "custom")), dict(entry["config"])


# -----------------------------------------------------------------------------
# Training the members
# -----------------------------------------------------------------------------


def member_completed(trial_id: str) -> bool:
    result = rw.RUNS_DIR / trial_id / "trial_result.json"
    ckpt = rw.RUNS_DIR / trial_id / "best.pt"
    return result.exists() and ckpt.exists() and rw.read_json(result).get("status") == "completed"


def train_members(members: List[Tuple[str, int, dict]], label: str, gpus: List[str]) -> Dict[str, dict]:
    pending = [(tid, seed, cfg) for tid, seed, cfg in members if not member_completed(tid)]
    for tid, seed, _ in members:
        state = "queued" if any(p[0] == tid for p in pending) else "reused (already trained)"
        print(f"  seed={seed} {tid}: {state}", flush=True)
    if not pending:
        return {}

    jobs: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    abort = threading.Event()  # never set: every seed is attempted
    for tid, seed, cfg in pending:
        jobs.put((tid, "ensemble", f"{label} seed={seed}", cfg))
    for _ in gpus:
        jobs.put(None)

    workers = [
        threading.Thread(target=rw.gpu_worker, args=(g, jobs, results, abort), daemon=False)
        for g in gpus
    ]
    for w in workers:
        w.start()

    entries: Dict[str, dict] = {}
    for _ in pending:
        tid, entry = results.get()
        entries[tid] = entry
        status = entry["status"] if entry else "skipped"
        print(f"[train] {tid} {status}" + (f": {rw.one_line(entry)}" if status == "completed" else ""), flush=True)
        if status == "failed":
            print(entry.get("log_tail", entry.get("error", ""))[-2000:], flush=True)

    jobs.join()
    for w in workers:
        w.join()
    return entries


# -----------------------------------------------------------------------------
# Ensemble evaluation (needs torch)
# -----------------------------------------------------------------------------


def evaluate_ensemble(members: List[Tuple[str, int, dict]], combine: str) -> dict:
    import torch
    from common.data import load_dataset
    from dasalc.dasalc import DASALC
    import run_dasalc as rd

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    usable = [(tid, seed) for tid, seed, _ in members if member_completed(tid)]
    missing = [seed for tid, seed, _ in members if not member_completed(tid)]
    if missing:
        print(f"[ensemble] WARNING: seeds without a finished checkpoint are excluded: {missing}", flush=True)
    if not usable:
        sys.exit("[ensemble] no trained members to evaluate")

    dataset = members[0][2]["dataset"]
    splits = load_dataset(dataset)
    loaders = {
        name: rd.make_loader(rd.QueryDataset(*splits[split]), batch_size=64, shuffle=False, num_workers=0)
        for name, split in (("vali", "vali"), ("test", "test"))
    }

    def load_member(trial_id: str) -> "torch.nn.Module":
        ck = torch.load(rw.RUNS_DIR / trial_id / "best.pt", map_location=device, weights_only=False)
        c = ck["config"]
        model = DASALC(
            num_features=c["num_features"],
            hidden_layer_size=c["hidden_layer_size"],
            num_dnn_layers=c["num_dnn_layers"],
            num_attention_layers=c["num_attention_layers"],
            num_attention_heads=c["num_attention_heads"],
            attention_head_size=c["attention_head_size"],
            noise_sigma=c["noise_sigma"],
            dnn_dropout=c["dnn_dropout"],
            attention_dropout=c["attention_dropout"],
            use_input_bn=c["use_input_bn"],
            use_attention=c["use_attention"],
            use_log1p=c["use_log1p"],
            bn_momentum=c["bn_momentum"],
            cross_mode=c.get("cross_mode", "latent_cross"),
        )
        model.load_state_dict(ck["model_state_dict"])
        return model.to(device).eval()

    @torch.no_grad()
    def collect(model, loader) -> Tuple[List["torch.Tensor"], List["torch.Tensor"]]:
        scores, labels = [], []
        for X, y, mask in loader:
            s = model(X.to(device), mask.to(device)).float().cpu()
            for b in range(s.shape[0]):
                n = int(mask[b].sum())          # valid docs are a prefix (see collate)
                scores.append(s[b, :n].clone())
                labels.append(y[b, :n].clone())
        return scores, labels

    def metrics(scores: List["torch.Tensor"], labels: List["torch.Tensor"]) -> Dict[str, float]:
        totals = {k: 0.0 for k in NDCG_KS}
        n_invalid = 0
        for s, y in zip(scores, labels):
            if float(y.max()) <= 0.0:
                n_invalid += 1
            for k in NDCG_KS:
                totals[k] += rd.ndcg_for_query(s, y, k)
        n = len(scores)
        out: Dict[str, float] = {}
        for k in NDCG_KS:
            out[f"ndcg@{k}"] = totals[k] / max(n, 1)
            out[f"ndcg@{k}_excl_invalid"] = totals[k] / max(n - n_invalid, 1)
        out["num_queries"] = n
        out["num_invalid_queries"] = n_invalid
        return out

    def combine_scores(per_member: List[List["torch.Tensor"]]) -> List["torch.Tensor"]:
        combined = []
        for q in range(len(per_member[0])):
            stack = torch.stack([m[q] for m in per_member])          # [M, n_docs]
            if combine == "zmean":
                mu = stack.mean(dim=1, keepdim=True)
                sd = stack.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-12)
                stack = (stack - mu) / sd
            combined.append(stack.mean(dim=0))
        return combined

    # Score every member once; keep scores in CPU memory (small: ~2 x 240k floats each).
    member_scores: Dict[str, Dict[str, List["torch.Tensor"]]] = {"vali": {}, "test": {}}
    labels: Dict[str, List["torch.Tensor"]] = {}
    for tid, seed in usable:
        model = load_member(tid)
        for split, loader in loaders.items():
            s, y = collect(model, loader)
            if split in labels:
                assert all(torch.equal(a, b) for a, b in zip(labels[split], y)), "query order differs"
            else:
                labels[split] = y
            member_scores[split][tid] = s
        print(f"[ensemble] scored seed={seed} {tid}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report: dict = {"members": [], "ensemble_by_k": [], "combine": combine}
    for tid, seed in usable:
        report["members"].append({
            "trial_id": tid, "seed": seed,
            **{split: metrics(member_scores[split][tid], labels[split]) for split in ("vali", "test")},
        })

    for split in ("vali", "test"):
        for key in ("ndcg@5_excl_invalid", "ndcg@5"):
            xs = [m[split][key] for m in report["members"]]
            report.setdefault("member_mean_std", {}).setdefault(split, {})[key] = {
                "mean": statistics.mean(xs),
                "std": statistics.stdev(xs) if len(xs) > 1 else float("nan"),
                "n": len(xs),
            }

    order = [tid for tid, _ in usable]
    for k in range(2, len(order) + 1):
        entry = {"k": k, "trial_ids": order[:k]}
        for split in ("vali", "test"):
            combined = combine_scores([member_scores[split][tid] for tid in order[:k]])
            entry[split] = metrics(combined, labels[split])
        report["ensemble_by_k"].append(entry)

    return report


def print_report(label: str, report: dict) -> None:
    def fmt(m: dict) -> str:
        return (f"@1={m['ndcg@1_excl_invalid']:.4f} @5={m['ndcg@5_excl_invalid']:.4f} "
                f"@10={m['ndcg@10_excl_invalid']:.4f}  (@5 incl. invalid {m['ndcg@5']:.4f})")

    print("\n" + "=" * 100, flush=True)
    print(f"[ensemble] base config: {label}   combine={report['combine']}   "
          f"(NDCG excludes invalid queries unless marked)", flush=True)
    print("\n  members (test):", flush=True)
    for m in report["members"]:
        print(f"    seed={m['seed']:<3} vali@5={m['vali']['ndcg@5_excl_invalid']:.4f}  test {fmt(m['test'])}", flush=True)
    for split in ("vali", "test"):
        s = report["member_mean_std"][split]["ndcg@5_excl_invalid"]
        print(f"  single-model {split} NDCG@5: {s['mean']:.4f} +- {s['std']:.4f} (n={s['n']})", flush=True)
    if report["ensemble_by_k"]:
        print("\n  ensemble of first k members:", flush=True)
        for e in report["ensemble_by_k"]:
            print(f"    k={e['k']}  vali@5={e['vali']['ndcg@5_excl_invalid']:.4f}  test {fmt(e['test'])}", flush=True)
    print("\n  paper (Table 3, Web30K test NDCG@5): DASALC 0.5092, DASALC-ens 0.5172", flush=True)
    print("=" * 100, flush=True)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train seeds of one DASALC config and evaluate the ensemble")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--label", help='trial label in search_results.json, e.g. "noise_sigma=0.5"')
    which.add_argument("--trial", help="trial id in search_results.json")
    which.add_argument("--best", action="store_true", help="best trial by validation NDCG@5")
    p.add_argument("--seeds", default="0,1,2,3,4", help="comma-separated seeds")
    p.add_argument("--gpus", default="auto", help="GPU ids or 'auto' (scheduler's CUDA_VISIBLE_DEVICES)")
    p.add_argument("--combine", choices=["mean", "zmean"], default="mean")
    p.add_argument("--skip-training", action="store_true", help="only evaluate already-trained seeds")
    p.add_argument("--dry-run", action="store_true", help="show members and commands, do nothing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    label, base = select_base(args)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        sys.exit("--seeds needs at least 2 distinct seeds")

    members = []
    for seed in seeds:
        cfg = dict(base, seed=seed)
        members.append((rw.config_id(cfg), seed, cfg))

    name = re.sub(r"[^A-Za-z0-9_.=-]+", "_", label) + f"__{rw.config_id(dict(base, seed=-1))}"
    out_dir = ENSEMBLE_DIR / name
    print(f"[ensemble] base: {label}", flush=True)
    print(f"[ensemble] base config: {json.dumps(base, sort_keys=True)}", flush=True)
    print(f"[ensemble] seeds: {seeds}  output: {out_dir}", flush=True)

    rw.validate_commands([("ensemble", f"{label} seed={s}", c) for _, s, c in members])

    if args.dry_run:
        for tid, seed, cfg in members:
            state = "trained" if member_completed(tid) else "to train"
            print(f"\nseed={seed} {tid} ({state})\n  " + " ".join(
                rw.build_command(cfg, rw.RUNS_DIR / tid, rw.RUNS_DIR / tid / "trial_result.json")))
        return

    if not args.skip_training:
        gpus = rw.resolve_gpus(args.gpus)
        print(f"[ensemble] GPUs: {gpus}", flush=True)
        trained = train_members(members, label, gpus)
        rw.atomic_json_dump(trained, out_dir / "training_entries.json")

    report = evaluate_ensemble(members, args.combine)
    report["base_label"] = label
    report["base_config"] = base
    rw.atomic_json_dump(report, out_dir / "ensemble_result.json")
    print_report(label, report)
    print(f"[ensemble] saved {out_dir / 'ensemble_result.json'}", flush=True)


if __name__ == "__main__":
    main()