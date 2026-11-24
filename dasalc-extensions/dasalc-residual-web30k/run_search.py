#!/usr/bin/env python3
"""20-run residual DASALC search on Web30K Fold 1.

Default: sequential, one visible GPU, resume completed runs, test ONLY the
validation-selected best checkpoint after ALL 20 configurations are attempted.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from data import DEFAULT_DATA_DIR, QueryDataset, load_split, make_loader
from evaluate import evaluate, format_metrics
from io_utils import atomic_json_dump, read_json
from train import (PRIMARY_METRIC, TrainConfig, build_model, count_parameters,
                   run_id, train_one_config)

ROOT = Path(__file__).resolve().parent
LAYERS = (2, 3, 4, 5, 6)
HIDDEN = (512, 1024)
SIGMAS = (0.5, 1.0)
BASELINE = {
    "source": "archived baseline reference; optionally override using original search_results.json",
    "num_dnn_layers": 2,
    "hidden_layer_size": 512,
    "noise_sigma": 0.5,
    "num_parameters": 987501,
    "validation_ndcg5_excl_invalid": 0.501338,
    "test_ndcg5_excl_invalid": 0.501359,
}


def all_configs():
    return [TrainConfig(num_dnn_layers=l, hidden_layer_size=h, noise_sigma=s)
            for l, h, s in itertools.product(LAYERS, HIDDEN, SIGMAS)]


def select_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA device but PyTorch cannot access CUDA")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested {spec} but only {torch.cuda.device_count()} devices visible"
            )
    return device


def _completed_result(root: Path, rid: str):
    path = root / "results" / "runs" / rid / "result.json"
    if not path.exists():
        return None
    result = read_json(path)
    if result.get("status") == "completed" and Path(result.get("checkpoint", "")).is_file():
        return result
    return None


def _attempt(root: Path, rid: str):
    good = _completed_result(root, rid)
    if good is not None:
        return good
    failed = root / "results" / "runs" / rid / "failure.json"
    if failed.exists():
        return read_json(failed)
    return None


def build_manifest(root: Path) -> dict:
    entries = {}
    for cfg in all_configs():
        rid = run_id(cfg)
        result = _attempt(root, rid)
        if result is None:
            entries[rid] = {"status": "pending", "config": asdict(cfg)}
        elif result.get("status") == "completed":
            entries[rid] = {
                "status": "completed", "config": result["config"],
                "num_parameters": result["num_parameters"],
                "best_step": result["best_step"],
                "best_epoch": result["best_epoch"],
                "duration_seconds": result["duration_seconds"],
                "validation": result["validation"],
                "train_subset": result.get("train_subset", {}),
                "checkpoint": result["checkpoint"],
                "result_json": str((root / "results" / "runs" / rid / "result.json").resolve()),
            }
        else:
            entries[rid] = {
                "status": "failed", "config": asdict(cfg),
                "error": result.get("error", "unknown failure"),
                "traceback": result.get("traceback", ""),
            }

    candidates = [(rid, item["validation"][PRIMARY_METRIC])
                  for rid, item in entries.items() if item["status"] == "completed"]
    best_rid = (max(candidates, key=lambda pair: pair[1])[0]
                if candidates else None)
    manifest = {
        "experiment": "residual_pointwise_tower_web30k_fold1",
        "grid": {"num_dnn_layers": LAYERS, "hidden_layer_size": HIDDEN,
                 "noise_sigma": SIGMAS},
        "selection_metric": PRIMARY_METRIC,
        "baseline": BASELINE,
        "configurations": entries,
        "best_run_id": best_rid,
        "num_completed": sum(x["status"] == "completed" for x in entries.values()),
        "num_failed": sum(x["status"] == "failed" for x in entries.values()),
        "num_pending": sum(x["status"] == "pending" for x in entries.values()),
    }
    best_test_path = root / "results" / "best_test.json"
    if best_test_path.exists():
        test = read_json(best_test_path)
        if test.get("run_id") == best_rid:
            manifest["best_test"] = test
    atomic_json_dump(manifest, root / "results" / "search_results.json")
    return manifest


def evaluate_selected_best(root: Path, data_dir: Path, device: torch.device,
                           manifest: dict):
    rid = manifest["best_run_id"]
    if not rid:
        print("[test] no successful configuration available", flush=True)
        return
    previous_path = root / "results" / "best_test.json"
    if previous_path.exists():
        previous = read_json(previous_path)
        if previous.get("run_id") == rid:
            print(f"[test] already evaluated selected best: {rid}", flush=True)
            return

    best = _completed_result(root, rid)
    cfg = TrainConfig(**best["config"])
    model = build_model(cfg).to(device)
    if count_parameters(model) != best["num_parameters"]:
        raise RuntimeError("checkpoint and current model parameter counts differ")
    checkpoint = torch.load(best["checkpoint"], map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # This is the FIRST and ONLY point where test data is accessed.
    test_X, test_y, test_qid = load_split(data_dir, "test")
    test_ds = QueryDataset(test_X, test_y, test_qid)  # full lists
    test_loader = make_loader(test_ds, batch_size=cfg.eval_batch_size,
                              shuffle=False, num_workers=0,
                              pin_memory=device.type == "cuda")
    metrics = evaluate(model, test_loader, device)
    result = {
        "run_id": rid,
        "config": asdict(cfg),
        "best_step": best["best_step"],
        "best_epoch": best["best_epoch"],
        "num_parameters": best["num_parameters"],
        "validation": best["validation"],
        "test": metrics,
        "checkpoint": best["checkpoint"],
        "selection_metric": PRIMARY_METRIC,
    }
    atomic_json_dump(result, previous_path)
    print(f"[test] selected by validation: {rid}", flush=True)
    print(format_metrics("test_best", metrics), flush=True)
    del model, test_loader, test_ds, test_X, test_y, test_qid
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="LTR data root containing cache/ and web30k/Fold1/")
    parser.add_argument("--output-root", type=Path, default=ROOT,
                        help="where logs/, checkpoints/ and results/ live")
    parser.add_argument("--device", type=str, default="auto",
                        help="auto, cpu, cuda:0, ... (cuda:0 is first SLURM-visible GPU)")
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--layers", type=int, choices=LAYERS)
    parser.add_argument("--hidden", type=int, choices=HIDDEN)
    parser.add_argument("--sigma", type=float, choices=SIGMAS)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--no-finalize", action="store_true",
                        help="do not evaluate best configuration on test")
    parser.add_argument("--worker-only", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--baseline-json", type=Path,
                        help="original baseline search_results.json for analysis")
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    device = select_device(args.device)
    for part in (root / "logs", root / "checkpoints", root / "results" / "runs"):
        part.mkdir(parents=True, exist_ok=True)

    choices = (args.layers, args.hidden, args.sigma)
    if any(x is not None for x in choices) and not all(x is not None for x in choices):
        parser.error("specify --layers, --hidden and --sigma together")
    is_single = all(x is not None for x in choices)
    if args.worker_only and not is_single:
        parser.error("--worker-only requires --layers, --hidden and --sigma")
    configs = ([TrainConfig(num_dnn_layers=args.layers,
                            hidden_layer_size=args.hidden, noise_sigma=args.sigma)]
               if is_single else all_configs())
    print(f"[search] device={device}, data={data_dir}, output={root}, "
          f"configs={len(configs)}", flush=True)

    # Importantly, load only train and validation before model selection.
    splits = None
    for index, cfg in enumerate(configs, 1):
        rid = run_id(cfg)
        run_dir = root / "results" / "runs" / rid
        checkpoint_dir = root / "checkpoints" / rid
        failure_path = run_dir / "failure.json"
        complete = _completed_result(root, rid)
        if complete is not None:
            print(f"[{index}/{len(configs)}] SKIP completed: {rid}", flush=True)
            continue
        if failure_path.exists() and not args.retry_failed:
            print(f"[{index}/{len(configs)}] SKIP failed (use --retry-failed): {rid}",
                  flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        failure_path.unlink(missing_ok=True)
        print(f"[{index}/{len(configs)}] START: {rid}", flush=True)
        try:
            if splits is None:
                splits = {name: load_split(data_dir, name)
                          for name in ("train", "vali")}
            train_one_config(
                cfg, splits, device, run_dir, checkpoint_dir,
                root / "logs" / f"{rid}.log",
                loader_workers=args.loader_workers,
            )
        except Exception as exc:
            info = {
                "status": "failed", "run_id": rid,
                "config": asdict(cfg),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            atomic_json_dump(info, failure_path)
            print(f"[{rid}] FAILED: {info['error']}\n{info['traceback']}", flush=True)
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not args.worker_only:
                build_manifest(root)  # atomic update after EACH attempt

    # Parallel workers only own their individual run files.  The multi-GPU
    # coordinator aggregates results and evaluates test after all workers exit.
    if args.worker_only:
        return

    manifest = build_manifest(root)
    print(f"[search] completed={manifest['num_completed']}/20 "
          f"failed={manifest['num_failed']} pending={manifest['num_pending']} "
          f"best={manifest['best_run_id']}", flush=True)
    if not is_single and not args.no_finalize and manifest["num_pending"] == 0:
        # Failed runs stay explicitly failed; select best among COMPLETED only.
        evaluate_selected_best(root, data_dir, device, manifest)
        manifest = build_manifest(root)
    elif not is_single and manifest["num_pending"] > 0:
        print("[test] skipped: grid incomplete", flush=True)
    elif is_single:
        print("[test] single-config mode: test held out; run full grid to finalize",
              flush=True)

    from analyze_results import analyze
    analyze(root=root, baseline_json=args.baseline_json, generate_plots=True)
    print(f"[search] summary: {root / 'results' / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
