"""Train ONE Yahoo Set 1 DASALC config, leaving TEST completely untouched.

Matches the root run_dasalc.py training recipe except:
* residual pointwise blocks;
* configured patience (default 20);
* checkpoint selected explicitly by validation NDCG@5 excl. invalid;
* test is evaluated only by run_pipeline.py after the winner is selected.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from data import QueryDataset, make_loader
from evaluate import evaluate, format_metrics
from io_utils import atomic_json_dump
from model import ResidualDASALC

TRAIN_EVAL_SUBSET_SEED = 12345
PRIMARY_METRIC = "ndcg@5_excl_invalid"


@dataclass(frozen=True)
class TrainConfig:
    # These three are searched; seed and residual flag set per run.
    num_dnn_layers: int
    hidden_layer_size: int
    noise_sigma: float

    # Architecture ablation, default True so existing residual jobs are unchanged.
    pointwise_residual: bool = True

    # Fixed architecture.
    dataset: str = "yahoo"
    split_id: str = "set1"
    num_features: int = 700
    num_attention_layers: int = 4
    num_attention_heads: int = 4
    attention_head_size: int = 128
    dnn_dropout: float = 0.7
    attention_dropout: float = 0.7
    use_input_bn: bool = True
    use_attention: bool = True
    use_log1p: bool = True
    bn_momentum: float = 0.1
    cross_mode: str = "latent_cross"

    # Fixed training.
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    loss_reduction: str = "tfr"
    batch_size: int = 256
    eval_batch_size: int = 64
    train_list_size: int = 200
    max_steps: int = 20000
    max_epochs: int = 400
    patience: int = 20
    min_delta: float = 1e-5
    train_eval_queries: int = 2000
    precision: str = "fp32"
    seed: int = 0


def run_id(cfg: TrainConfig) -> str:
    prefix = "residual" if cfg.pointwise_residual else "nonresidual"
    return (f"{prefix}_L{cfg.num_dnn_layers}_H{cfg.hidden_layer_size}"
            f"_sigma{cfg.noise_sigma:.1f}_seed{cfg.seed}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: TrainConfig) -> ResidualDASALC:
    return ResidualDASALC(
        num_features=cfg.num_features,
        hidden_layer_size=cfg.hidden_layer_size,
        num_dnn_layers=cfg.num_dnn_layers,
        noise_sigma=cfg.noise_sigma,
        num_attention_layers=cfg.num_attention_layers,
        num_attention_heads=cfg.num_attention_heads,
        attention_head_size=cfg.attention_head_size,
        dnn_dropout=cfg.dnn_dropout,
        attention_dropout=cfg.attention_dropout,
        bn_momentum=cfg.bn_momentum,
        pointwise_residual=cfg.pointwise_residual,
    )


def softmax_ranking_loss(scores: torch.Tensor, labels: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
    """TF-Ranking SoftmaxLoss / Reduction.MEAN, matching the baseline DASALC trainer."""
    logits = scores.float().masked_fill(~mask, -1e9)
    labels = labels.float() * mask
    per_list = -(labels * F.log_softmax(logits, dim=1)).sum(dim=1)
    return per_list.sum() / labels.sum().clamp_min(1e-12)


def _logger_for_run(rid: str, path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"dasalc_residual.{rid}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(h)
    return logger


def _close_logger(logger: logging.Logger):
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def train_one_config(cfg: TrainConfig, splits: dict, device: torch.device,
                     run_dir: Path, checkpoint_dir: Path, log_path: Path,
                     loader_workers: int = 2) -> dict:
    """Return result including history; train + validation ONLY.

    `splits` must contain 'train' and 'vali'. Test is intentionally inaccessible.
    """
    rid = run_id(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = _logger_for_run(rid, log_path)
    try:
        set_seed(cfg.seed)
        if device.type == "cuda":
            # Match baseline DASALC FP32 trainer (TF32 matmul enabled).
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        atomic_json_dump(asdict(cfg), run_dir / "config.json")
        train_X, train_y, train_qid = splits["train"]
        vali_X, vali_y, vali_qid = splits["vali"]

        train_ds = QueryDataset(train_X, train_y, train_qid,
                                max_list_size=cfg.train_list_size)
        vali_ds = QueryDataset(vali_X, vali_y, vali_qid)  # FULL LISTS
        train_loader = make_loader(train_ds, batch_size=cfg.batch_size,
                                   shuffle=True, num_workers=loader_workers,
                                   pin_memory=device.type == "cuda")
        vali_loader = make_loader(vali_ds, batch_size=cfg.eval_batch_size,
                                  shuffle=False, num_workers=0,
                                  pin_memory=device.type == "cuda")
        train_eval_loader = None
        if cfg.train_eval_queries > 0:
            full_train_ds = QueryDataset(train_X, train_y, train_qid)
            rng = np.random.default_rng(TRAIN_EVAL_SUBSET_SEED)
            n = min(cfg.train_eval_queries, len(full_train_ds))
            indices = np.sort(rng.choice(len(full_train_ds), size=n,
                                         replace=False)).tolist()
            train_eval_loader = make_loader(
                Subset(full_train_ds, indices), batch_size=cfg.eval_batch_size,
                shuffle=False, num_workers=0, pin_memory=device.type == "cuda"
            )

        model = build_model(cfg).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        num_params = count_parameters(model)
        checkpoint_path = checkpoint_dir / "best.pt"
        logger.info("run=%s device=%s params=%s", rid, device, f"{num_params:,}")
        logger.info("config=%s", json.dumps(asdict(cfg), sort_keys=True))
        logger.info("train_queries=%s vali_queries=%s steps/epoch=%s",
                    len(train_ds), len(vali_ds), len(train_loader))

        global_step = 0
        best_epoch = best_step = -1
        best_val = -float("inf")
        stale_epochs = 0
        history = []
        t0 = time.perf_counter()

        # Progress survives failed or interrupted runs; only a complete run
        # creates result.json (run_search.py retries unfinished runs).
        with (run_dir / "history.jsonl").open("w", encoding="utf-8") as hf:
            for epoch in range(1, cfg.max_epochs + 1):
                model.train()
                loss_sum = 0.0
                n_batches = 0
                reached_step_limit = False
                epoch_t0 = time.perf_counter()
                for X, y, mask in train_loader:
                    X = X.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    # FP32, no autocast or GradScaler.
                    scores = model(X, mask)
                    loss = softmax_ranking_loss(scores, y, mask)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"non-finite training loss at step {global_step}: {loss.item()}"
                        )
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.detach().item())
                    n_batches += 1
                    global_step += 1
                    if global_step >= cfg.max_steps:
                        reached_step_limit = True
                        break

                val_m = evaluate(model, vali_loader, device)
                train_m = (evaluate(model, train_eval_loader, device)
                           if train_eval_loader is not None else {})
                mean_loss = loss_sum / max(n_batches, 1)
                row = {
                    "epoch": epoch, "step": global_step,
                    "train_loss": mean_loss,
                    "seconds": time.perf_counter() - epoch_t0,
                    **{f"vali_{k}": v for k, v in val_m.items()
                       if k.startswith("ndcg")},
                    **{f"train_subset_{k}": v for k, v in train_m.items()
                       if k.startswith("ndcg")},
                }
                history.append(row)
                hf.write(json.dumps(row, allow_nan=False) + "\n")
                hf.flush()
                logger.info(
                    "epoch=%03d step=%06d loss=%.6f val_ndcg5=%.6f "
                    "val_ndcg5_excl=%.6f train_sub_ndcg5_excl=%s epoch_sec=%.1f",
                    epoch, global_step, mean_loss, val_m["ndcg@5"],
                    val_m[PRIMARY_METRIC],
                    f"{train_m[PRIMARY_METRIC]:.6f}" if train_m else "n/a",
                    row["seconds"],
                )
                selection_score = float(val_m[PRIMARY_METRIC])
                if not np.isfinite(selection_score):
                    raise FloatingPointError("non-finite validation NDCG@5")
                if selection_score > best_val + cfg.min_delta:
                    best_val = selection_score
                    best_epoch, best_step = epoch, global_step
                    stale_epochs = 0
                    payload = {
                        "epoch": epoch, "step": global_step,
                        "config": asdict(cfg), "validation": val_m,
                        "model_state_dict": model.state_dict(),
                    }
                    tmp = checkpoint_path.with_name("best.pt.tmp")
                    torch.save(payload, tmp)
                    os.replace(tmp, checkpoint_path)
                else:
                    stale_epochs += 1
                if reached_step_limit:
                    logger.info("reached max_steps=%d", cfg.max_steps)
                    break
                if stale_epochs >= cfg.patience:
                    logger.info("early stopping after epoch %d (best %d)",
                                epoch, best_epoch)
                    break

        if best_epoch < 0:
            raise RuntimeError("no checkpoint was selected")

        # Validation and train-subset results correspond to the BEST checkpoint,
        # not the model at the final training step. No test dataset is used.
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        final_val = evaluate(model, vali_loader, device)
        final_train = (evaluate(model, train_eval_loader, device)
                       if train_eval_loader is not None else {})
        duration = time.perf_counter() - t0
        logger.info(format_metrics("validation_best", final_val))
        if final_train:
            logger.info(format_metrics("train_subset_best", final_train))
        result = {
            "status": "completed", "run_id": rid,
            "config": asdict(cfg), "num_parameters": num_params,
            "best_epoch": best_epoch, "best_step": best_step,
            "total_steps": global_step,
            "validation": final_val, "train_subset": final_train,
            "duration_seconds": duration, "history": history,
            "checkpoint": str(checkpoint_path.resolve()),
            "selection_metric": PRIMARY_METRIC,
        }
        atomic_json_dump(result, run_dir / "result.json")
        logger.info("COMPLETED %s best_val_ndcg5_excl=%.6f", rid,
                    final_val[PRIMARY_METRIC])
        return result
    finally:
        _close_logger(logger)
