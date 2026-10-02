#!/usr/bin/env python3
"""Train one DASALC configuration on one LETOR dataset.

Training follows TF-Ranking ``research/dasalc.py`` (documented Web30K defaults):
Adam lr 1e-3, batch 128 lists, training lists truncated to the first 200 documents
(TF-Ranking ``build_ranking_dataset(list_size=200)`` with ``shuffle_examples`` off),
15,000 optimizer steps, softmax loss with TF-Ranking's reduction, and the
checkpoint with the best validation NDCG@5 kept as the final model.

Loss reduction ``tfr`` (default) = TF-Ranking SoftmaxLoss + Reduction.MEAN:
labels are normalised per list, each list is weighted by its label sum, and the
weighted mean is taken, i.e.

    loss = sum_q sum_i -y_qi * log softmax(s_q)_i  /  sum_q sum_i y_qi

Lists whose labels are all zero get zero weight. ``mean`` = plain mean over lists.

Evaluation
----------
* Always fp32 (no autocast), always on FULL query lists.
* Reports NDCG@{1,5,10} two ways: ``ndcg@k`` (all-zero-label "invalid" queries
  count as 0, TF-Ranking convention) and ``ndcg@k_excl_invalid`` (invalid queries
  dropped; the convention of the paper's reported numbers), plus query counts.
* Selection uses validation ``ndcg@5``; the two conventions differ by a constant
  factor on a fixed set, so they select the same checkpoint.
* Test is evaluated once, on the selected checkpoint, never used for selection.
* ``--train-eval-queries N`` also scores a fixed random subset of N training
  queries (eval mode, full lists) every epoch: a train-vs-validation gap check.

Early stopping: ``--patience 0`` disables it (official behaviour: train the full
step budget, keep the best validation checkpoint).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from dasalc.dasalc import DASALC
from common.data import DATASETS, load_dataset


NDCG_KS = (1, 5, 10)
TRAIN_EVAL_SUBSET_SEED = 12345  # same training subset for every run


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_json_dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------
# Query-wise dataset / batching
# -----------------------------------------------------------------------------


class QueryDataset(Dataset):
    """Contiguous LETOR rows exposed as one sample per query.

    ``max_list_size > 0`` keeps the first ``max_list_size`` documents of each query
    (file order), matching TF-Ranking's list truncation without example shuffling.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, qid: np.ndarray, max_list_size: int = 0) -> None:
        if not (len(X) == len(y) == len(qid)):
            raise ValueError("X, y and qid lengths differ")
        if len(qid) == 0:
            raise ValueError("empty dataset split")

        self.X, self.y = X, y
        self.qid = np.asarray(qid)
        self.max_list_size = int(max_list_size)

        self.starts = np.r_[0, np.flatnonzero(self.qid[1:] != self.qid[:-1]) + 1]
        self.ends = np.r_[self.starts[1:], len(self.qid)]
        if len(self.starts) != len(np.unique(self.qid)):
            raise ValueError("rows of some qid are not contiguous")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        start, end = int(self.starts[index]), int(self.ends[index])
        if self.max_list_size > 0:
            end = min(end, start + self.max_list_size)
        x = torch.from_numpy(np.asarray(self.X[start:end], dtype=np.float32))
        y = torch.from_numpy(np.asarray(self.y[start:end], dtype=np.float32))
        return x, y


def collate_queries(batch):
    """Pad a batch of variable-length query lists."""
    batch_size = len(batch)
    max_docs = max(x.shape[0] for x, _ in batch)
    num_features = batch[0][0].shape[1]

    X = torch.zeros(batch_size, max_docs, num_features, dtype=torch.float32)
    y = torch.zeros(batch_size, max_docs, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_docs, dtype=torch.bool)
    for i, (x_i, y_i) in enumerate(batch):
        n = x_i.shape[0]
        X[i, :n] = x_i
        y[i, :n] = y_i
        mask[i, :n] = True
    return X, y, mask


def make_loader(dataset: Dataset, *, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_queries,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


# -----------------------------------------------------------------------------
# Loss / evaluation
# -----------------------------------------------------------------------------


def softmax_ranking_loss(
    scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, reduction: str = "tfr"
) -> torch.Tensor:
    """Listwise softmax cross entropy, -sum_i y_i log softmax(s)_i per list."""
    logits = scores.float().masked_fill(~mask, -1e9)
    labels = labels.float() * mask
    log_probs = F.log_softmax(logits, dim=1)
    per_list = -(labels * log_probs).sum(dim=1)  # = label_sum * CE(normalised labels)

    if reduction == "tfr":
        # TF-Ranking SoftmaxLoss weights each list by its label sum; MEAN
        # reduction divides by the sum of weights. All-zero lists weigh 0.
        return per_list.sum() / labels.sum().clamp_min(1e-12)
    if reduction == "mean":
        return per_list.mean()
    raise ValueError(f"unknown loss reduction {reduction!r}")


@torch.no_grad()
def ndcg_for_query(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """NDCG@k for one query; 0.0 when IDCG = 0 (no relevant document)."""
    n = int(scores.numel())
    if n == 0:
        return 0.0
    k = min(k, n)

    predicted = torch.argsort(scores, descending=True)[:k]
    ideal = torch.argsort(labels, descending=True)[:k]
    discounts = 1.0 / torch.log2(torch.arange(2, k + 2, device=labels.device, dtype=torch.float32))
    gains = torch.pow(2.0, labels.float()) - 1.0

    dcg = (gains[predicted] * discounts).sum()
    idcg = (gains[ideal] * discounts).sum()
    if idcg.item() <= 0:
        return 0.0
    return float((dcg / idcg).item())


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Union[float, int]]:
    """fp32 NDCG@{1,5,10} under both normalisations, plus query counts."""
    model.eval()
    totals = {k: 0.0 for k in NDCG_KS}
    n_queries = n_invalid = 0

    for X, y, mask in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        scores = model(X, mask).float()

        for b in range(scores.shape[0]):
            valid = mask[b]
            sb, yb = scores[b, valid], y[b, valid]
            if float(yb.max().item()) <= 0.0:
                n_invalid += 1  # contributes 0 to every total
            for k in NDCG_KS:
                totals[k] += ndcg_for_query(sb, yb, k)
            n_queries += 1

    n_valid = n_queries - n_invalid
    out: Dict[str, Union[float, int]] = {}
    for k in NDCG_KS:
        out[f"ndcg@{k}"] = totals[k] / max(n_queries, 1)
        out[f"ndcg@{k}_excl_invalid"] = totals[k] / max(n_valid, 1)
    out["num_queries"] = n_queries
    out["num_invalid_queries"] = n_invalid
    return out


def format_metrics(tag: str, m: Dict[str, Union[float, int]]) -> str:
    incl = " ".join(f"@{k}={m[f'ndcg@{k}']:.4f}" for k in NDCG_KS)
    excl = " ".join(f"@{k}={m[f'ndcg@{k}_excl_invalid']:.4f}" for k in NDCG_KS)
    return (
        f"[{tag}] queries={m['num_queries']} invalid={m['num_invalid_queries']}\n"
        f"[{tag}]   incl. invalid: {incl}\n"
        f"[{tag}]   excl. invalid: {excl}"
    )


# -----------------------------------------------------------------------------
# One training run
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    dataset: str
    num_features: int
    hidden_layer_size: int
    num_dnn_layers: int
    num_attention_layers: int
    num_attention_heads: int
    attention_head_size: int
    noise_sigma: float
    dnn_dropout: float
    attention_dropout: float
    use_input_bn: bool
    use_attention: bool
    use_log1p: bool
    bn_momentum: float
    cross_mode: str
    optimizer: str
    learning_rate: float
    loss_reduction: str
    batch_size: int
    eval_batch_size: int
    train_list_size: int
    max_steps: int
    max_epochs: int
    patience: int
    min_delta: float
    train_eval_queries: int
    loader_workers: int
    precision: str
    seed: int


def train_one_config(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("run_dasalc.py expects a CUDA GPU")

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")  # the launcher exposes exactly one GPU

    if args.dataset not in DATASETS:
        raise KeyError(f"unknown dataset {args.dataset!r}; available={sorted(DATASETS)}")
    n_features = int(DATASETS[args.dataset]["n_features"])

    splits = load_dataset(args.dataset)
    for split in ("train", "vali", "test"):
        if split not in splits:
            raise KeyError(f"load_dataset({args.dataset!r}) has no {split!r} split; got {sorted(splits)}")
    train_X, train_y, train_qid = splits["train"]
    vali_X, vali_y, vali_qid = splits["vali"]
    test_X, test_y, test_qid = splits["test"]

    train_ds = QueryDataset(train_X, train_y, train_qid, max_list_size=args.train_list_size)
    vali_ds = QueryDataset(vali_X, vali_y, vali_qid)   # full lists
    test_ds = QueryDataset(test_X, test_y, test_qid)   # full lists

    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.loader_workers)
    vali_loader = make_loader(vali_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)

    train_eval_loader: Optional[DataLoader] = None
    if args.train_eval_queries > 0:
        full_train_ds = QueryDataset(train_X, train_y, train_qid)  # full lists
        rng = np.random.default_rng(TRAIN_EVAL_SUBSET_SEED)
        n_sub = min(args.train_eval_queries, len(full_train_ds))
        idx = np.sort(rng.choice(len(full_train_ds), size=n_sub, replace=False)).tolist()
        train_eval_loader = make_loader(
            Subset(full_train_ds, idx), batch_size=args.eval_batch_size, shuffle=False, num_workers=0
        )

    cfg = TrainConfig(
        dataset=args.dataset,
        num_features=n_features,
        hidden_layer_size=args.hidden_layer_size,
        num_dnn_layers=args.num_dnn_layers,
        num_attention_layers=args.num_attention_layers,
        num_attention_heads=args.num_attention_heads,
        attention_head_size=args.attention_head_size,
        noise_sigma=args.noise_sigma,
        dnn_dropout=args.dnn_dropout,
        attention_dropout=args.attention_dropout,
        use_input_bn=args.input_bn == "on",
        use_attention=args.attention == "on",
        use_log1p=args.log1p == "on",
        bn_momentum=args.bn_momentum,
        cross_mode=args.cross_mode,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        loss_reduction=args.loss_reduction,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        train_list_size=args.train_list_size,
        max_steps=args.max_steps,
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        train_eval_queries=args.train_eval_queries,
        loader_workers=args.loader_workers,
        precision=args.precision,
        seed=args.seed,
    )

    model = DASALC(
        num_features=n_features,
        hidden_layer_size=cfg.hidden_layer_size,
        num_dnn_layers=cfg.num_dnn_layers,
        num_attention_layers=cfg.num_attention_layers,
        num_attention_heads=cfg.num_attention_heads,
        attention_head_size=cfg.attention_head_size,
        noise_sigma=cfg.noise_sigma,
        dnn_dropout=cfg.dnn_dropout,
        attention_dropout=cfg.attention_dropout,
        use_input_bn=cfg.use_input_bn,
        use_attention=cfg.use_attention,
        use_log1p=cfg.use_log1p,
        bn_momentum=cfg.bn_momentum,
        cross_mode=cfg.cross_mode,
    ).to(device)

    if cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    elif cfg.optimizer == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=cfg.learning_rate)
    else:
        raise ValueError(f"unsupported optimizer: {cfg.optimizer}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.pt"
    atomic_json_dump(asdict(cfg), output_dir / "config.json")

    use_amp = cfg.precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.precision == "fp16")

    steps_per_epoch = len(train_loader)
    print(
        f"[train] dataset={cfg.dataset} train_queries={len(train_ds):,} "
        f"vali_queries={len(vali_ds):,} test_queries={len(test_ds):,} "
        f"steps/epoch={steps_per_epoch} max_steps={cfg.max_steps} max_epochs={cfg.max_epochs}",
        flush=True,
    )
    print(f"[train] parameters={count_parameters(model):,}", flush=True)
    print(f"[train] config={json.dumps(asdict(cfg), sort_keys=True)}", flush=True)

    best_val_ndcg5 = -float("inf")
    best_epoch = best_step = -1
    stale_epochs = 0
    global_step = 0
    history = []
    start_time = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        reached_max_steps = False
        epoch_t0 = time.time()

        for X, y, mask in train_loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                scores = model(X, mask)
            loss = softmax_ranking_loss(scores, y, mask, cfg.loss_reduction)

            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {global_step}: {loss.item()}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.detach())
            n_batches += 1
            global_step += 1
            if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                reached_max_steps = True
                break

        vali_m = evaluate(model, vali_loader, device)
        train_m = evaluate(model, train_eval_loader, device) if train_eval_loader is not None else {}
        mean_loss = total_loss / max(n_batches, 1)

        history.append(
            {
                "epoch": epoch,
                "step": global_step,
                "train_loss": mean_loss,
                "seconds": time.time() - epoch_t0,
                **{f"vali_{k}": v for k, v in vali_m.items() if k.startswith("ndcg")},
                **{f"train_subset_{k}": v for k, v in train_m.items() if k.startswith("ndcg")},
            }
        )
        train_txt = f" train_sub_ndcg@5={train_m['ndcg@5_excl_invalid']:.4f}" if train_m else ""
        print(
            f"[epoch {epoch:03d} step {global_step:6d}] loss={mean_loss:.5f} "
            f"vali_ndcg@5={vali_m['ndcg@5']:.4f} (excl {vali_m['ndcg@5_excl_invalid']:.4f})"
            f"{train_txt} [{time.time() - epoch_t0:.0f}s]",
            flush=True,
        )

        if vali_m["ndcg@5"] > best_val_ndcg5 + cfg.min_delta:
            best_val_ndcg5 = vali_m["ndcg@5"]
            best_epoch, best_step = epoch, global_step
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "config": asdict(cfg),
                    "validation": vali_m,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        if reached_max_steps:
            print(f"[train] reached max_steps={cfg.max_steps} at epoch {epoch}", flush=True)
            break
        if cfg.patience > 0 and stale_epochs >= cfg.patience:
            print(f"[train] early stopping after epoch {epoch} (best epoch {best_epoch})", flush=True)
            break

    if best_epoch < 0:
        raise RuntimeError("training finished without creating a checkpoint")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loader = make_loader(test_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0)
    final_vali = evaluate(model, vali_loader, device)
    final_test = evaluate(model, test_loader, device)
    final_train = evaluate(model, train_eval_loader, device) if train_eval_loader is not None else {}

    print(format_metrics("vali", final_vali), flush=True)
    print(format_metrics("test", final_test), flush=True)
    if final_train:
        print(format_metrics("train_subset", final_train), flush=True)

    result = {
        "status": "completed",
        "config": asdict(cfg),
        "num_parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "total_steps": global_step,
        "validation": final_vali,
        "test": final_test,
        "train_subset": final_train,
        "duration_seconds": time.time() - start_time,
        "history": history,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    atomic_json_dump(result, output_dir / "result.json")
    if args.result_json:
        atomic_json_dump(result, Path(args.result_json))
    print("[result] " + json.dumps({k: v for k, v in result.items() if k != "history"}, sort_keys=True), flush=True)
    return result


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Defaults = TF-Ranking research/dasalc.py Web30K configuration."""
    p = argparse.ArgumentParser(description="Train one DASALC configuration")
    p.add_argument("--dataset", required=True)

    # Model (official defaults)
    p.add_argument("--hidden-layer-size", type=int, default=512)
    p.add_argument("--num-dnn-layers", type=int, default=2,
                   help="Dense-ReLU-BN-Dropout blocks before the linear h_out layer")
    p.add_argument("--num-attention-layers", type=int, default=4)
    p.add_argument("--num-attention-heads", type=int, default=2)
    p.add_argument("--attention-head-size", type=int, default=100)
    p.add_argument("--noise-sigma", type=float, default=1.5)
    p.add_argument("--dnn-dropout", type=float, default=0.4)
    p.add_argument("--attention-dropout", type=float, default=0.4)
    p.add_argument("--input-bn", choices=["on", "off"], default="on")
    p.add_argument("--attention", choices=["on", "off"], default="on",
                   help="off = ablation without the listwise branch")
    p.add_argument("--log1p", choices=["on", "off"], default="on")
    p.add_argument("--bn-momentum", type=float, default=0.1,
                   help="PyTorch convention; 0.1 == TF batch_norm_moment 0.9")
    p.add_argument("--cross-mode", choices=["latent_cross", "concat"], default="latent_cross",
                   help="concat = ablation: context concatenated to tower input, no latent cross")

    # Optimisation / schedule (official defaults)
    p.add_argument("--optimizer", choices=["adam", "adagrad"], default="adam")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--loss-reduction", choices=["tfr", "mean"], default="tfr")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--train-list-size", type=int, default=200,
                   help="keep the first N docs of each TRAINING list (0 = full); eval always full")
    p.add_argument("--max-steps", type=int, default=15000, help="0 = limited by --max-epochs only")
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument("--min-delta", type=float, default=1e-5)

    # Diagnostics / runtime
    p.add_argument("--train-eval-queries", type=int, default=2000,
                   help="fixed training-query subset scored each epoch (0 = off)")
    p.add_argument("--loader-workers", type=int, default=2)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32",
                   help="training precision; evaluation is always fp32")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--output-dir", required=True)
    p.add_argument("--result-json", default="")
    return p


def main() -> None:
    train_one_config(build_parser().parse_args())


if __name__ == "__main__":
    main()