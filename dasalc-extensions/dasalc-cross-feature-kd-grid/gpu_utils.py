"""Resolve scheduler GPU masks and dispatch isolated one-GPU workers."""
from collections import deque
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time


def gpu_tokens(value):
    tokens = [token.strip() for token in value.split(",")]
    tokens = [str(int(t)) if t.isdecimal() else t for t in tokens]
    if (len(tokens) != len(set(tokens))
            or any(not re.fullmatch(r"\d+|(?:GPU|MIG)-[\w./-]+", t) for t in tokens)):
        raise ValueError(f"Invalid or empty CUDA allocation {value!r}")
    return tokens


def pbs_tokens(gpu_file, hostname=None):
    host = (hostname or socket.gethostname()).split(".")[0]
    tokens = []
    for line in Path(gpu_file).read_text().splitlines():
        entry = line.strip()
        match = re.fullmatch(r"(.+?)[-/:]gpu[:=]?(\d+)", entry, re.IGNORECASE)
        if match and match[1].split(".")[0] == host:
            tokens.append(match[2])
        elif re.fullmatch(r"(?:GPU|MIG)-[\w./-]+|\d+", entry):
            tokens.append(entry)
        elif not match and entry:
            raise ValueError(f"Unrecognized PBS_GPUFILE line {entry!r}")
    return gpu_tokens(",".join(tokens))


def assigned_gpus(env=None, hostname=None):
    env = os.environ if env is None else env
    visible = env.get("CUDA_VISIBLE_DEVICES")
    masked = gpu_tokens(visible) if visible is not None else None
    declared = None
    if env.get("SLURM_JOB_ID"):
        if env.get("SLURM_JOB_NUM_NODES", "1") != "1":
            raise ValueError("Submit this launcher as a single-node Slurm job")
        ids = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS")
        if ids:
            declared = gpu_tokens(ids)
        count = env.get("SLURM_GPUS_ON_NODE")
        if count and count.isdecimal() and masked and len(masked) > int(count):
            raise ValueError("CUDA_VISIBLE_DEVICES exceeds the Slurm GPU allocation")
        if count and count.isdecimal() and declared and len(declared) > int(count):
            raise ValueError("Slurm GPU IDs exceed the on-node allocation count")
    elif env.get("PBS_JOBID"):
        if env.get("PBS_NUM_NODES", "1") != "1":
            raise ValueError("Submit this launcher as a single-node PBS job")
        if env.get("PBS_GPUFILE"):
            try:
                declared = pbs_tokens(env["PBS_GPUFILE"], hostname)
            except (OSError, ValueError):
                if masked is None:
                    raise
    if masked is not None:
        if declared is not None and len(masked) > len(declared):
            raise ValueError("CUDA_VISIBLE_DEVICES exceeds the scheduler GPU assignment")
        if declared is not None and all(t.isdecimal() for t in masked + declared):
            # Slurm may express the scheduler mask in job-local CUDA ordinals.
            local = {str(i) for i in range(len(declared))}
            if not (set(masked) <= set(declared) or set(masked) <= local):
                raise ValueError("CUDA_VISIBLE_DEVICES conflicts with scheduler GPU IDs")
        return masked, False
    if declared:
        return declared, True
    raise RuntimeError("GPU allocation could not be established. Supply a scheduler-generated "
                       "CUDA_VISIBLE_DEVICES mask or explicit Slurm/PBS GPU IDs.")


def dispatch(tasks, gpus, start, finished, retries=0, poll_interval=0.5):
    """Run queued tasks with at most one child per GPU."""
    pending = deque((task, 0) for task in tasks)
    active = {}
    failures = []
    try:
        while active or pending:
            for gpu in gpus:
                if gpu not in active and pending:
                    task, attempt = pending.popleft()
                    active[gpu] = (task, attempt, start(task, gpu))
            for gpu, (task, attempt, child) in list(active.items()):
                status = child.poll()
                if status is None:
                    continue
                del active[gpu]
                if not finished(task, status):
                    if attempt < retries:
                        pending.append((task, attempt + 1))
                    else:
                        failures.append(task)
            if active:
                time.sleep(poll_interval)
    finally:
        children = [child for _, _, child in active.values()]
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 5
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    return failures
