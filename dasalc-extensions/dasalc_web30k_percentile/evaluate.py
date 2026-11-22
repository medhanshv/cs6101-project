"""TF-Ranking loss and full-list NDCG under both all-zero conventions."""
import torch
from torch.nn import functional as F

KS = (1, 5, 10)


def softmax_ranking_loss(scores, labels, mask):
    logits = scores.float().masked_fill(~mask, -1e9)
    weights = labels.float() * mask
    per_list = -(weights * F.log_softmax(logits, dim=1)).sum(dim=1)
    return per_list.sum() / weights.sum().clamp_min(1e-12)


def query_ndcg(scores, labels, discounts):
    cutoff = min(len(labels), max(KS))
    predicted = torch.argsort(scores, descending=True)[:cutoff]
    ideal = torch.argsort(labels, descending=True)[:cutoff]
    gains = torch.pow(2.0, labels.float()) - 1.0
    ranked = gains[predicted] * discounts[:cutoff]
    best = gains[ideal] * discounts[:cutoff]
    values = []
    for k in KS:
        dcg = ranked[:k].sum()
        idcg = best[:k].sum()
        values.append(torch.where(idcg > 0, dcg / torch.where(idcg > 0, idcg, 1.0), 0.0))
    return torch.stack([*values, (best[0] > 0).float()])


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = [0.0] * len(KS)
    count = valid = 0
    discounts = 1.0 / torch.log2(torch.arange(2, max(KS) + 2, device=device, dtype=torch.float32))
    for features, labels, mask in loader:
        lengths = mask.sum(dim=1).tolist()
        scores = model(features.to(device, non_blocking=True), mask.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        batch = [query_ndcg(scores[i, :n], labels[i, :n], discounts) for i, n in enumerate(lengths)]
        for *values, is_valid in torch.stack(batch).cpu().tolist():
            for i, value in enumerate(values):
                totals[i] += value
            valid += int(is_valid)
        count += len(lengths)
    metrics = {"num_queries": count, "num_invalid_queries": count - valid}
    for k, total in zip(KS, totals):
        metrics[f"ndcg@{k}"] = total / max(count, 1)
        metrics[f"ndcg@{k}_excl_invalid"] = total / max(valid, 1)
    return metrics
