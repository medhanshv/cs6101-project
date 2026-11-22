#!/usr/bin/env python3
"""Validate a frozen teacher, dispatch the KD grid and test the validation winner."""
import argparse
import fcntl
import itertools
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from config import (HERE, LTR_ROOT, PRIMARY, VERSION, atomic_json, digest,
                    file_sha256, load_config, read_json)
from gpu_utils import assigned_gpus, dispatch

ALPHAS = (0.10, 0.20)
TEMPERATURES = (1.0, 2.0)
SEEDS = (0, 1)


def make_specs(cfg, alphas, temperatures, seeds, experiment_key):
    for name, values in (("alpha", alphas), ("temperature", temperatures), ("seed", seeds)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"Provide distinct, nonempty {name} values")
    if any(not math.isfinite(a) or not 0 < a <= 1 for a in alphas):
        raise ValueError("All alphas must be in (0, 1]")
    if any(not math.isfinite(t) or t <= 0 or not math.isfinite(t*t) for t in temperatures):
        raise ValueError("All temperatures must be finite, positive and have a finite square")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("All seeds must be unsigned 32-bit integers")
    cfg_hash = digest(cfg)
    specs = []
    for alpha, temperature, seed in itertools.product(alphas, temperatures, seeds):
        grid_hash = digest([alpha, temperature, seed])[:12]
        rid = (f"a{alpha:.6g}_T{temperature:.6g}_seed{seed}_cfg{cfg_hash[:12]}"
               f"_{experiment_key[:12]}_{grid_hash}")
        specs.append({"id": rid, "student": cfg, "student_fingerprint": cfg_hash,
                      "experiment_fingerprint": experiment_key, "alpha": alpha,
                      "temperature": temperature, "seed": seed})
    return specs


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-config", type=Path, default=HERE / "student_config.json")
    parser.add_argument("--teacher-checkpoint", type=Path, default=HERE / "teacher.pt")
    parser.add_argument("--teacher-config", type=Path)
    expected = parser.add_mutually_exclusive_group()
    expected.add_argument("--expected-teacher-val-ndcg5", type=float, default=0.504589)
    expected.add_argument("--teacher-results", type=Path)
    parser.add_argument("--percentile-ties", choices=("right", "midrank"), default="right")
    parser.add_argument("--verify-tol", type=float, default=0.0005)
    parser.add_argument("--baseline-results", type=Path)
    parser.add_argument("--data-dir", type=Path, default=LTR_ROOT / "data")
    parser.add_argument("--alpha", "--alphas", nargs="+", type=float, default=ALPHAS)
    parser.add_argument("--temperature", "--temperatures", nargs="+", type=float, default=TEMPERATURES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers per active GPU")
    parser.add_argument("--retries", type=int, default=1, help="Automatic retries per failed run")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--inspect-teacher", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    return parser


def preflight(args, cfg, cache, train_path, vali_path, identity):
    from data import QueryDataset, load_split
    from evaluate import evaluate
    from teacher import GlobalPercentiles, get_or_make_train_cache, load_teacher
    from train import isolated_device, use_reference_precision, valid_metrics

    device = isolated_device()
    use_reference_precision()
    teacher, teacher_cfg = load_teacher(args.teacher_checkpoint, device, args.teacher_config)
    train_arrays = load_split(train_path)
    transform = GlobalPercentiles(train_arrays[0], tie_rule=args.percentile_ties)
    validation = evaluate(teacher, QueryDataset(*load_split(vali_path)), device, 64,
                          teacher_transform=transform)
    expected = identity["expected"]
    observed = validation[PRIMARY]
    difference = abs(observed - expected)
    print(f"[preflight] teacher observed val NDCG@5={observed:.6f}, "
          f"expected={expected:.6f}, |difference|={difference:.6g}", flush=True)
    if not valid_metrics(validation) or difference > args.verify_tol:
        raise RuntimeError("Teacher validation mismatch. Check checkpoint, Fold 1 validation "
                           "data, constructor metadata, feature order and percentile convention.")
    preflight_result = {"status": "verified", "identity": identity, "validation": validation,
                        "recorded_ndcg5": expected, "difference": difference,
                        "teacher_config": teacher_cfg,
                        "num_parameters": sum(p.numel() for p in teacher.parameters())}
    atomic_json(HERE / "results" / "teacher_preflight.json", preflight_result)
    if args.validate_only:
        return preflight_result, None
    dataset = QueryDataset(*train_arrays, cfg["train_list_size"])
    scores = get_or_make_train_cache(teacher, transform, dataset, device, cache,
                                     identity, batch_size=64)
    return preflight_result, scores


def read_expected(args):
    expected = args.expected_teacher_val_ndcg5
    if args.teacher_results:
        obj = read_json(args.teacher_results)
        for candidate in (obj, obj.get("global", {}), obj.get("results", {}).get("global", {})):
            if PRIMARY in candidate.get("validation", {}):
                expected = candidate["validation"][PRIMARY]
                break
        else:
            raise ValueError(f"Teacher results need validation.{PRIMARY}")
    if type(expected) not in (int, float) or not math.isfinite(expected) or not 0 < expected <= 1:
        raise ValueError("Teacher validation NDCG@5 must be in (0, 1]")
    return expected


def run_queue(specs, gpus, train_path, vali_path, scores, args, lock_fd, selection_key):
    from train import completed

    succeeded = {spec["id"] for spec in specs if completed(spec) is not None}
    pending = [spec for spec in specs if spec["id"] not in succeeded]
    attempts = {}
    failures = set()

    def progress():
        atomic_json(HERE / "results" / "progress.json",
                    {"grid_fingerprint": selection_key, "planned": [s["id"] for s in specs],
                     "completed": sorted(succeeded), "last_attempt_failed": sorted(failures)})

    def start(spec, gpu):
        rid = spec["id"]
        attempts[rid] = attempts.get(rid, 0) + 1
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        spec_path = HERE / "results" / "runs" / rid / "config.json"
        atomic_json(spec_path, spec)
        log = HERE / "logs" / f"{rid}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n--- attempt {attempts[rid]}, GPU {gpu} ---\n")
            stream.flush()
            child = subprocess.Popen(
                [sys.executable, "-u", str(HERE / "train.py"), str(spec_path),
                 str(train_path), str(vali_path), str(scores), "--workers", str(args.workers)],
                env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(lock_fd,),
            )
        print(f"[start] {rid} GPU={gpu} pid={child.pid} log={log.name}", flush=True)
        return child

    def finish(spec, status):
        rid = spec["id"]
        obj = completed(spec)
        if obj is not None:
            succeeded.add(rid)
            failures.discard(rid)
            print(f"[done] {rid} validation NDCG@5={obj['validation'][PRIMARY]:.6f}", flush=True)
        else:
            failures.add(rid)
            print(f"[failed] {rid} exit={status}, see logs/{rid}.log", flush=True)
        progress()
        return obj is not None

    progress()
    print(f"[queue] verified completed={len(succeeded)} pending={len(pending)}", flush=True)
    failed = dispatch(pending, gpus, start, finish, args.retries)
    if failed:
        raise RuntimeError(f"{len(failed)} training run(s) failed. See logs/ and rerun this command.")
    return [completed(spec) for spec in specs]


def run_locked(args, cfg, gpus, lock_fd):
    import torch
    from data import prepare_split
    from train import isolated_device
    from analyze_results import rank_runs, evaluate_selected, write_reports

    torch.set_num_threads(1)
    cache_root = HERE / "cache"
    train_path = prepare_split(args.data_dir, cache_root, "train")
    vali_path = prepare_split(args.data_dir, cache_root, "vali")
    identity = {"version": VERSION, "teacher": file_sha256(args.teacher_checkpoint),
                "teacher_config_sha256": file_sha256(args.teacher_config) if args.teacher_config else None,
                "train": train_path.name, "validation": vali_path.name,
                "percentile_ties": args.percentile_ties, "train_list_size": cfg["train_list_size"],
                "expected": read_expected(args), "verify_tol": args.verify_tol}
    experiment_key = digest(identity)
    teacher_result, scores = preflight(args, cfg, cache_root / "teacher" / experiment_key,
                                       train_path, vali_path, identity)
    if args.validate_only:
        return
    torch.cuda.empty_cache()

    specs = make_specs(cfg, args.alpha, args.temperature, args.seeds, experiment_key)
    selection_key = digest(sorted(s["id"] for s in specs))
    results = run_queue(specs, gpus, train_path, vali_path, scores, args, lock_fd, selection_key)
    ranked = rank_runs(results)
    winner = ranked[0]
    atomic_json(HERE / "results" / "selection.json",
                {"grid_fingerprint": selection_key, "selection_metric": PRIMARY,
                 "ranking": ranked})
    print(f"[selection] alpha={winner['alpha']} T={winner['temperature']} "
          f"mean validation NDCG@5={winner['mean']:.6f}. Opening the test split.", flush=True)
    test_path = prepare_split(args.data_dir, cache_root, "test")
    test = evaluate_selected(winner, results, test_path, isolated_device())
    write_reports(cfg, args.baseline_results, teacher_result, results, ranked, test, selection_key)


def handle_stop(signum, frame):
    # A repeated termination signal should not interrupt worker cleanup.
    signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    args = build_parser().parse_args()
    if args.inspect_teacher:
        from teacher import inspect_checkpoint
        inspect_checkpoint(args.teacher_checkpoint)
        return
    cfg = load_config(args.student_config)
    preview = make_specs(cfg, args.alpha, args.temperature, args.seeds, "pending")
    if args.dry_run:
        for spec in preview:
            print(f"alpha={spec['alpha']:.2g} T={spec['temperature']:.2g} seed={spec['seed']}")
        print(f"{len(preview)} student training runs")
        return
    if (args.workers < 0 or args.retries < 0 or not math.isfinite(args.verify_tol)
            or args.verify_tol < 0):
        raise ValueError("Worker count, retry count and teacher validation tolerance must be nonnegative")
    if not args.teacher_checkpoint.is_file():
        raise FileNotFoundError(f"Place the teacher checkpoint at {args.teacher_checkpoint} "
                                "or pass --teacher-checkpoint")
    gpus, explicit_indices = assigned_gpus()
    if explicit_indices:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # Parent CUDA work uses one GPU. Child masks are set before each exec.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    print(f"[job] id={os.getenv('SLURM_JOB_ID') or os.getenv('PBS_JOBID', 'local')} "
          f"host={socket.gethostname()} allocation={','.join(gpus)}", flush=True)
    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    lock_path = HERE / "results" / "launcher.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another launcher or its workers still own this experiment folder") from exc
        run_locked(args, cfg, gpus, lock.fileno())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[interrupted] Completed runs are kept. Rerun to retry unfinished runs.", file=sys.stderr)
        sys.exit(130)
