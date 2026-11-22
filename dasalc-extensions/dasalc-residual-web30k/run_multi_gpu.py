#!/usr/bin/env python3
"""PBS/Slurm-compatible search: one independent run per allocated GPU.

Only the coordinator writes the combined search manifest and performs final
held-out test evaluation.  Workers run the unchanged run_search.py training
path and write their own per-run checkpoints, results and logs.
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from analyze_results import analyze
from data import DEFAULT_DATA_DIR, cache_path, load_split
from io_utils import atomic_json_dump
from run_search import (ROOT, _completed_result, all_configs, build_manifest,
                        evaluate_selected_best)
from train import run_id


def _expand_gpu_list(text: str) -> list[str]:
    """Handle '0,2', '0-3', and CUDA GPU UUID tokens."""
    output: list[str] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and part[0].isdigit():
            a, b = part.split("-", 1)
            if a.isdecimal() and b.isdecimal() and int(a) <= int(b):
                output.extend(str(i) for i in range(int(a), int(b) + 1))
                continue
        output.append(part)
    return output


def _pbs_requested_gpus() -> int | None:
    """Infer the GPU allocation size when PBS exports its resource request."""
    for name in ("PBS_RESOURCE_LIST_ngpus", "PBS_NGPUS"):
        value = os.environ.get(name, "").strip()
        if value.isdecimal():
            return int(value)

    # PBS Pro typically exposes select=1:ncpus=8:ngpus=2:... as a single string.
    select = os.environ.get("PBS_RESOURCE_LIST_select", "")
    if select:
        total = 0
        for chunk in select.split("+"):
            match = re.search(r"(?:^|:)ngpus=(\d+)(?:$|:)", chunk)
            if match:
                multiplier = re.match(r"\s*(\d+):", chunk)
                total += int(match.group(1)) * (int(multiplier.group(1)) if multiplier else 1)
        if total:
            return total
    return None


def _pbs_gpufile_tokens() -> list[str]:
    """Read PBS_GPUFILE if present; support device ordinals and GPU UUIDs.

    Common PBS formats include '/dev/nvidia2', 'hostname-gpu2', and 'GPU-...'.
    Unrecognised formats are ignored rather than guessed.
    """
    path = os.environ.get("PBS_GPUFILE", "")
    if not path or not Path(path).is_file():
        return []
    tokens = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry:
            continue
        if entry.isdecimal() or entry.startswith(("GPU-", "MIG-")):
            token = entry
        else:
            match = re.search(r"(?:gpu|nvidia)(\d+)$", entry, re.IGNORECASE)
            if not match:
                return []
            token = match.group(1)
        if token not in tokens:
            tokens.append(token)
    return tokens


def visible_gpu_tokens() -> list[str]:
    """Respect PBS/Slurm allocations, never blindly claim unallocated node GPUs."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to this GPU job")
    count = torch.cuda.device_count()
    if count < 1:
        raise RuntimeError("No CUDA GPUs visible to this job")

    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    assigned = (os.environ.get("SLURM_STEP_GPUS", "").strip()
                or os.environ.get("SLURM_JOB_GPUS", "").strip())
    mask_tokens = _expand_gpu_list(mask) if mask and mask != "-1" else []
    assigned_tokens = _expand_gpu_list(assigned) if assigned else []
    pbs_tokens = _pbs_gpufile_tokens() if os.environ.get("PBS_JOBID") else []
    pbs_requested = _pbs_requested_gpus() if os.environ.get("PBS_JOBID") else None

    if mask_tokens and assigned_tokens and len(mask_tokens) > len(assigned_tokens):
        # Some Slurm installations do not enforce device cgroups; avoid
        # scheduling configurations on GPUs outside the assigned allocation.
        print("[GPUs] CUDA_VISIBLE_DEVICES includes more GPUs than Slurm assigned; "
              "using SLURM_JOB_GPUS/SLURM_STEP_GPUS instead", flush=True)
        tokens = assigned_tokens
    elif mask_tokens and pbs_requested is not None and len(mask_tokens) > pbs_requested:
        # Some PBS installations expose all node GPUs, not just the assigned ones.
        if len(pbs_tokens) == pbs_requested:
            print("[GPUs] CUDA mask exceeds PBS allocation; using PBS_GPUFILE", flush=True)
            tokens = pbs_tokens
        else:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES exposes {len(mask_tokens)} GPUs but PBS "
                f"allocated {pbs_requested}; PBS_GPUFILE does not identify the "
                "allocated devices. Ask your cluster admins about GPU isolation."
            )
    elif mask_tokens:
        tokens = mask_tokens
    elif assigned_tokens:
        tokens = assigned_tokens
    elif pbs_tokens:
        tokens = pbs_tokens
    elif pbs_requested is not None and count > pbs_requested:
        raise RuntimeError(
            f"PyTorch sees {count} node GPUs but PBS allocated {pbs_requested}, "
            "and neither CUDA_VISIBLE_DEVICES nor a readable PBS_GPUFILE identifies "
            "which devices belong to this job. Refusing to use unallocated GPUs."
        )
    else:
        # Interactive or scheduler-enforced device namespace: all visible GPUs.
        tokens = [str(i) for i in range(count)]

    if pbs_requested is not None and len(tokens) > pbs_requested:
        # In particular, PBS_GPUFILE may include more entries than selected.
        raise RuntimeError(
            f"Identified {len(tokens)} devices but PBS allocation is only "
            f"{pbs_requested}. Refusing to use GPUs beyond the allocation."
        )
    if len(tokens) > count:
        print(f"[GPUs] Device mask lists {len(tokens)} GPUs, but PyTorch sees "
              f"{count}; restricting concurrency to {count}", flush=True)
        tokens = tokens[:count]
    if not tokens:
        raise RuntimeError("Could not identify any usable CUDA devices")
    return tokens


def run_on_gpu(gpu_slot: int, gpu_token: str, tasks: queue.Queue,
               root: Path, data_dir: Path, workers: int, retry_failed: bool,
               update_lock: threading.Lock) -> None:
    """Keep a single GPU busy until the queue of configurations is empty."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_token
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = str(max(1, int(env.get("OMP_NUM_THREADS", "1"))))
    script = Path(__file__).resolve().with_name("run_search.py")

    while True:
        try:
            cfg = tasks.get_nowait()
        except queue.Empty:
            return
        rid = run_id(cfg)
        run_dir = root / "results" / "runs" / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        launcher_log = root / "logs" / f"{rid}.worker.log"
        cmd = [
            sys.executable, "-u", str(script),
            "--layers", str(cfg.num_dnn_layers),
            "--hidden", str(cfg.hidden_layer_size),
            "--sigma", str(cfg.noise_sigma),
            "--device", "cuda:0",  # only THIS GPU is visible inside the child
            "--data-dir", str(data_dir),
            "--output-root", str(root),
            "--loader-workers", str(workers),
            "--no-finalize", "--worker-only",
        ]
        if retry_failed:
            cmd.append("--retry-failed")
        print(f"[GPU {gpu_slot} | physical token {gpu_token}] START {rid}", flush=True)
        try:
            with launcher_log.open("w", encoding="utf-8") as log:
                log.write(f"GPU token: {gpu_token}\nCommand: {' '.join(cmd)}\n\n")
                log.flush()
                completed = subprocess.run(cmd, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            good = _completed_result(root, rid)
            failure_path = run_dir / "failure.json"
            if good is not None:
                status = "completed"
            elif failure_path.exists():
                status = "failed"
            elif completed.returncode in (-15, -9, 143, 137):
                # An interrupted run has no result and should be retried later.
                status = "interrupted"
            else:
                status = "failed"
                atomic_json_dump({
                    "status": "failed", "run_id": rid,
                    "error": f"worker exited with status {completed.returncode} "
                             f"without producing a valid result/checkpoint; "
                             f"see {launcher_log}",
                }, failure_path)
            print(f"[GPU {gpu_slot}] {status.upper()} {rid} "
                  f"(worker exit={completed.returncode})", flush=True)
        except Exception as exc:
            print(f"[GPU {gpu_slot}] launcher error for {rid}: {exc}", flush=True)
            atomic_json_dump({
                "status": "failed", "run_id": rid,
                "error": f"launcher error: {type(exc).__name__}: {exc}",
            }, run_dir / "failure.json")
        finally:
            # Never have multiple processes race to write search_results.json.
            with update_lock:
                manifest = build_manifest(root)
                print(f"[progress] completed={manifest['num_completed']}/20 "
                      f"failed={manifest['num_failed']} "
                      f"pending={manifest['num_pending']}", flush=True)
            tasks.task_done()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--loader-workers", type=int, default=2,
                        help="DataLoader workers PER GPU training process")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--no-finalize", action="store_true")
    parser.add_argument("--baseline-json", type=Path)
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    for part in (root / "logs", root / "checkpoints", root / "results" / "runs"):
        part.mkdir(parents=True, exist_ok=True)

    tokens = visible_gpu_tokens()
    print(f"[GPUs] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
          f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS', '<unset>')} "
          f"PBS_JOBID={os.environ.get('PBS_JOBID', '<unset>')} "
          f"PBS requested GPUs={_pbs_requested_gpus()} "
          f"PBS_GPUFILE={os.environ.get('PBS_GPUFILE', '<unset>')} "
          f"torch.cuda.device_count={torch.cuda.device_count()}", flush=True)
    print(f"[GPUs] scheduling one training process per GPU: {tokens}", flush=True)

    # Initialize missing shared data caches ONCE before launching parallel
    # workers.  This prevents concurrent workers from racing to create .npz.
    for split in ("train", "vali"):
        if not cache_path(data_dir, split).exists():
            print(f"[data] caching missing {split} split before parallel launch", flush=True)
            _cached = load_split(data_dir, split)
            del _cached

    tasks: queue.Queue = queue.Queue()
    for cfg in all_configs():
        rid = run_id(cfg)
        failure_path = root / "results" / "runs" / rid / "failure.json"
        if _completed_result(root, rid) is not None:
            print(f"[resume] skip completed {rid}", flush=True)
        elif failure_path.exists() and not args.retry_failed:
            print(f"[resume] skip failed {rid} (pass --retry-failed to retry)", flush=True)
        else:
            tasks.put(cfg)

    initial = tasks.qsize()
    print(f"[search] {initial} configurations queued, "
          f"{min(len(tokens), initial)} concurrent GPU workers", flush=True)
    build_manifest(root)
    lock = threading.Lock()
    if initial:
        with ThreadPoolExecutor(max_workers=min(len(tokens), initial)) as executor:
            futures = [executor.submit(run_on_gpu, gpu_slot, token, tasks,
                                       root, data_dir, args.loader_workers,
                                       args.retry_failed, lock)
                       for gpu_slot, token in enumerate(tokens[:initial])]
            for future in futures:
                future.result()

    manifest = build_manifest(root)
    print(f"[search] completed={manifest['num_completed']}/20 "
          f"failed={manifest['num_failed']} pending={manifest['num_pending']} "
          f"best={manifest['best_run_id']}", flush=True)
    if not args.no_finalize and manifest["num_pending"] == 0:
        evaluate_selected_best(root, data_dir, torch.device("cuda:0"), manifest)
        manifest = build_manifest(root)
    else:
        print("[test] skipped (requested --no-finalize or pending configurations)",
              flush=True)
    analyze(root=root, baseline_json=args.baseline_json, generate_plots=True)
    print(f"[search] summary: {root / 'results' / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
