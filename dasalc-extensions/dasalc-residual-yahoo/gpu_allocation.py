"""Identify GPU devices owned by a PBS or Slurm job.

Never silently use all physical GPUs merely because a cluster node exposes them.
"""
from __future__ import annotations

import os
import re
from pathlib import Path


def _expand(spec: str) -> list[str]:
    result = []
    for section in spec.split(','):
        section = section.strip()
        if not section:
            continue
        match = re.fullmatch(r'(\d+)-(\d+)', section)
        if match:
            low, high = map(int, match.groups())
            if high < low or high - low > 100:
                raise ValueError(f'Invalid GPU range: {section}')
            result.extend(str(n) for n in range(low, high + 1))
        else:
            result.append(section)
    return list(dict.fromkeys(result))


def _pbs_requested() -> int | None:
    for var in ('PBS_RESOURCE_LIST_ngpus', 'PBS_NGPUS'):
        v = os.environ.get(var, '').strip()
        if v.isdecimal():
            return int(v)
    spec = os.environ.get('PBS_RESOURCE_LIST_select', '')
    total = 0
    for group in spec.split('+'):
        match = re.search(r'(?:^|:)ngpus=(\d+)(?::|$)', group)
        if match:
            multiplier = re.match(r'^\s*(\d+):', group)
            total += int(match.group(1)) * (int(multiplier.group(1)) if multiplier else 1)
    return total if total else None


def _pbs_gpufile() -> list[str]:
    filename = os.environ.get('PBS_GPUFILE')
    if not filename or not Path(filename).is_file():
        return []
    output = []
    for row in Path(filename).read_text(encoding='utf-8').splitlines():
        item = row.strip()
        if not item:
            continue
        if item.isdecimal() or item.startswith(('GPU-', 'MIG-')):
            token = item
        else:
            match = re.search(r'(?:gpu|nvidia)(\d+)$', item, re.IGNORECASE)
            if not match:
                return []  # cannot safely interpret this cluster's format
            token = match.group(1)
        if token not in output:
            output.append(token)
    return output


def allocated_gpu_tokens(explicit: str = '') -> list[str]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not accessible from this job')
    visible_count = torch.cuda.device_count()
    if visible_count <= 0:
        raise RuntimeError('No CUDA devices exposed to this job')

    pbs = bool(os.environ.get('PBS_JOBID'))
    allocated = _pbs_requested() if pbs else None
    cuda_env = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    cuda_tokens = _expand(cuda_env) if cuda_env and cuda_env != '-1' else []
    slurm = os.environ.get('SLURM_STEP_GPUS') or os.environ.get('SLURM_JOB_GPUS') or ''
    slurm_tokens = _expand(slurm)
    gpufile_tokens = _pbs_gpufile() if pbs else []

    if explicit:
        tokens = _expand(explicit)
        if pbs and allocated is not None and len(tokens) > allocated:
            raise RuntimeError('Explicit GPU IDs exceed your PBS GPU allocation')
    elif pbs:
        if cuda_tokens and (allocated is None or len(cuda_tokens) <= allocated):
            tokens = cuda_tokens
        elif not cuda_tokens and allocated is not None and visible_count == allocated:
            # The cluster likely isolates each job's CUDA device namespace.
            # Prefer this to physical IDs in PBS_GPUFILE (which may be remapped).
            tokens = [str(i) for i in range(visible_count)]
        elif gpufile_tokens and (allocated is None or len(gpufile_tokens) <= allocated):
            tokens = gpufile_tokens
        else:
            raise RuntimeError(
                f'Unable to identify allocated PBS GPUs safely. Visible to Torch: '
                f'{visible_count}, PBS requested: {allocated}, CUDA_VISIBLE_DEVICES: '
                f'{cuda_env!r}, PBS_GPUFILE: {os.environ.get("PBS_GPUFILE")!r}. '
                'Pass --gpu-ids with allocation-owned indices or check PBS isolation.'
            )
    elif slurm_tokens and cuda_tokens and len(cuda_tokens) > len(slurm_tokens):
        tokens = slurm_tokens
    elif cuda_tokens:
        tokens = cuda_tokens
    elif slurm_tokens:
        tokens = slurm_tokens
    else:
        tokens = [str(i) for i in range(visible_count)]

    if not tokens:
        raise RuntimeError('No assigned GPU tokens could be determined')
    if allocated is not None and len(tokens) > allocated:
        raise RuntimeError(f'Would schedule {len(tokens)} GPUs, but PBS allocated {allocated}')
    # A process inherits the parent's CUDA mask. Replacing the mask with one
    # token is safe for physical IDs/UUIDs, but should be validated by each worker.
    if len(tokens) > visible_count:
        raise RuntimeError(
            f'GPU token count {len(tokens)} exceeds torch-visible devices {visible_count}'
        )
    print(f'[GPU allocation] PBS={pbs} requested={allocated} '
          f'CUDA_VISIBLE_DEVICES={cuda_env!r} torch_count={visible_count} '
          f'worker_tokens={tokens}', flush=True)
    return tokens
