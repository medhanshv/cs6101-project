"""FP32, FULL-query-list NDCG@1/5/10, matching the baseline DASALC trainer.

All-zero-relevance queries are 0 in 'ndcg@k' and excluded in
'ndcg@k_excl_invalid' (the primary selection metric).
"""
from __future__ import annotations

from typing import Dict
import torch

KS = (1, 5, 10)


@torch.no_grad()
def ndcg_for_query(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    if scores.numel() == 0:
        return 0.0
    k = min(k, int(scores.numel()))
    predicted = torch.argsort(scores, descending=True)[:k]
    ideal = torch.argsort(labels, descending=True)[:k]
    discounts = 1.0 / torch.log2(
        torch.arange(2, k + 2, device=labels.device, dtype=torch.float32)
    )
    gains = torch.pow(2.0, labels.float()) - 1.0
    dcg = (gains[predicted] * discounts).sum()
    idcg = (gains[ideal] * discounts).sum()
    if idcg.item() <= 0:
        return 0.0
    return float((dcg / idcg).item())


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, float | int]:
    model.eval()
    totals = {k: 0.0 for k in KS}
    n_queries = n_invalid = 0
    for X, y, mask in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        scores = model(X, mask).float()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite evaluation scores")
        for b in range(scores.shape[0]):
            valid = mask[b]
            sb, yb = scores[b, valid], y[b, valid]
            if float(yb.max().item()) <= 0.0:
                n_invalid += 1
            for k in KS:
                totals[k] += ndcg_for_query(sb, yb, k)
            n_queries += 1
    n_valid = n_queries - n_invalid
    out: Dict[str, float | int] = {}
    for k in KS:
        out[f"ndcg@{k}"] = totals[k] / max(n_queries, 1)
        out[f"ndcg@{k}_excl_invalid"] = totals[k] / max(n_valid, 1)
    out["num_queries"] = n_queries
    out["num_invalid_queries"] = n_invalid
    return out


def format_metrics(tag: str, metrics: dict) -> str:
    incl = " ".join(f"@{k}={metrics[f'ndcg@{k}']:.5f}" for k in KS)
    excl = " ".join(f"@{k}={metrics[f'ndcg@{k}_excl_invalid']:.5f}" for k in KS)
    return (f"[{tag}] queries={metrics['num_queries']} "
            f"invalid={metrics['num_invalid_queries']} | "
            f"including invalid(=0): {incl} | excluding invalid: {excl}")
