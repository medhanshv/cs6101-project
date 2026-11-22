"""Frozen teacher, exact training-only global ECDF, and aligned score caching.

The reference teacher passed validation with right-continuous percentiles.
"""
from __future__ import annotations

import inspect
import pickle
import json
from pathlib import Path

import numpy as np
import torch

from model import DASALC, LOG1P_CLIP
from data import make_loader
from config import file_sha256, atomic_json, read_json


TEACHER_EXPECTED_VAL_NDCG5 = 0.504589


class GlobalPercentiles:
    """Feature-wise ECDF over *raw training features*, not the validation split.

    tie_rule=midrank yields (#less + #less_or_equal)/(2N), so constants map
    to 0.5; tie_rule=right yields (#less_or_equal)/N. These are compatibility
    switches to match the original teacher preprocessing, not experiments.
    """
    def __init__(self, train_X, tie_rule='midrank'):
        if tie_rule not in ('midrank', 'right'):
            raise ValueError('Unsupported ECDF tie convention')
        if train_X.ndim != 2 or train_X.shape[1] != 136:
            raise ValueError('Global ECDF requires raw Web30K train X [N,136]')
        if not np.isfinite(train_X).all():
            raise ValueError('Non-finite values in training features')
        self.rule = tie_rule
        self.n = len(train_X)
        # Exact sorted training distribution; only in RAM (no dataset duplication).
        self.sorted = np.sort(np.asfortranarray(train_X), axis=0)

    def transform(self, raw_x, mask):
        """Input [B,N,136], output [B,N,272], valid documents only."""
        if raw_x.ndim != 3 or raw_x.shape[-1] != 136:
            raise ValueError('Teacher expects raw [B,N,136] before augmentation')
        if mask.shape != raw_x.shape[:2] or not mask.any(axis=1).all():
            raise ValueError('Invalid query padding mask')
        out = np.zeros((*raw_x.shape[:2], 272), dtype=np.float32)
        flat = raw_x[mask].astype(np.float32, copy=False)
        if not np.isfinite(flat).all():
            raise ValueError('Non-finite input data')
        # Exactly once: log1p from raw X, then raw-feature ECDF percentile.
        signed_log = np.sign(flat) * np.log1p(np.abs(flat))
        out[mask, :136] = np.clip(signed_log, -LOG1P_CLIP, LOG1P_CLIP)
        g = np.empty_like(flat)
        for j in range(136):
            sorted_j = self.sorted[:,j]
            right = np.searchsorted(sorted_j, flat[:,j], side='right')
            if self.rule == 'right':
                g[:,j] = right / self.n
            else:
                left = np.searchsorted(sorted_j, flat[:,j], side='left')
                g[:,j] = (left.astype(np.float64) + right) / (2*self.n)
        out[mask, 136:] = g
        return out


def _load_checkpoint(path):
    # 'weights_only' supported by recent PyTorch. Trusted-user checkpoint only.
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except (TypeError, RuntimeError, ValueError, pickle.UnpicklingError) as e:
        raise RuntimeError(
            'Cannot safely load checkpoint via torch.load(weights_only=True). '
            'Please re-export a state_dict/config checkpoint; do not load untrusted pickles.'
        ) from e


def inspect_checkpoint(path):
    cp = _load_checkpoint(path)
    if not isinstance(cp, dict):
        raise ValueError('Teacher must be a state_dict or a dict containing one')
    print('[teacher checkpoint] top-level keys:', list(cp)[:30], flush=True)
    for key in ('config', 'model_config', 'model_kwargs', 'hparams', 'args'):
        if key in cp: print(f'[teacher checkpoint] {key}: {cp[key]}', flush=True)
    return cp


def load_teacher(path, device, config_json=None):
    cp = inspect_checkpoint(path)
    state = None
    for key in ('model_state_dict','state_dict','model_state','net_state_dict','model','net','best_model_state'):
        if key in cp and isinstance(cp[key], dict) and all(isinstance(v, torch.Tensor) for v in cp[key].values()):
            state = cp[key]; break
    if state is None and all(isinstance(v, torch.Tensor) for v in cp.values()):
        state = cp
    if state is None:
        raise ValueError('No model state dictionary in teacher checkpoint')
    if state and all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]:v for k,v in state.items()}
    # Constructor defaults are the known baseline, not a claim about this file.
    cfg = dict(num_features=272, hidden_layer_size=512, num_dnn_layers=2,
               num_attention_layers=4, num_attention_heads=2,
               attention_head_size=100, noise_sigma=0.5, dnn_dropout=0.4,
               attention_dropout=0.4, use_input_bn=True, use_attention=True,
               use_log1p=False, bn_momentum=0.1, cross_mode='latent_cross')
    for key in ('config', 'model_config', 'model_kwargs', 'hparams', 'args'):
        obj = cp.get(key)
        if isinstance(obj, dict):
            cfg.update({k:v for k,v in obj.items() if k in cfg})
    if config_json:
        cfg.update(json.loads(Path(config_json).read_text()))
    if int(cfg['num_features']) != 272:
        raise ValueError(f"Teacher checkpoint configuration has {cfg['num_features']} features, expected 272")
    if cfg['use_log1p'] not in (False, 0, 'off'):
        raise ValueError(
            'Teacher model has use_log1p=True but its supplied 272-D input already '
            'contains signed-log1p features. Need original teacher preprocessing/model '
            'code to resolve this mismatch; refusing to double-transform.')
    if cfg['use_input_bn'] in ('on','off'):
        cfg['use_input_bn'] = cfg['use_input_bn'] == 'on'
    if cfg['use_attention'] in ('on','off'):
        cfg['use_attention'] = cfg['use_attention'] == 'on'
    cfg['use_log1p'] = False
    allowed = set(inspect.signature(DASALC).parameters)
    unknown = cfg.keys() - allowed
    if unknown:
        raise ValueError(f'Unknown teacher configuration keys: {sorted(unknown)}')
    model = DASALC(**cfg)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise ValueError('Teacher state does not match provided DASALC architecture; '
                         'supply its exact config/model code.') from e
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, cfg


@torch.inference_mode()
def compute_train_teacher_scores(model, teacher_transform, dataset, device, batch_size=64):
    """Teacher scores the exact same truncated lists as the student."""
    model.eval()
    flat = np.empty(int(dataset.offsets[-1]), dtype=np.float32)
    visited = np.zeros(len(dataset), dtype=bool)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for ids, x, _, mask, _ in loader:
        tx = torch.from_numpy(teacher_transform.transform(x.numpy(), mask.numpy()))
        scores = model(tx.to(device), mask.to(device)).detach().cpu().numpy()
        for b, i in enumerate(ids.tolist()):
            if visited[i]: raise ValueError('Duplicate cached query')
            n = int(dataset.sizes[i]); a = int(dataset.offsets[i]); e = a + n
            flat[a:e] = scores[b,:n]
            visited[i] = True
    if not visited.all() or not np.isfinite(flat).all():
        raise RuntimeError('Incomplete or non-finite teacher score cache')
    return flat


def get_or_make_train_cache(model, transform, dataset, device, cache_dir, identity,
                            batch_size=64):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "teacher_scores.npy"
    meta_path = cache_dir / "teacher_scores.json"
    try:
        if read_json(meta_path) == {"identity": identity, "sha256": file_sha256(path)}:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape == (int(dataset.offsets[-1]),) and array.dtype == np.float32:
                if np.isfinite(array).all():
                    return path
    except (ValueError, OSError, EOFError):
        pass
    array = compute_train_teacher_scores(model, transform, dataset, device, batch_size)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array, allow_pickle=False)
    tmp.replace(path)
    atomic_json(meta_path, {"identity": identity, "sha256": file_sha256(path)})
    return path
