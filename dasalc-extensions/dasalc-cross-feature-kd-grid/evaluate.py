"""Full-query NDCG; same gain/masking and zero-query conventions as baseline."""
import torch
import numpy as np
from data import make_loader, collate_queries
from torch.utils.data import DataLoader, Subset

KS = (1, 5, 10)


def ndcg_query(scores, labels, k):
    n = int(scores.numel())
    if n == 0: return 0.0
    k = min(k, n)
    selected = torch.argsort(scores, descending=True)[:k]
    ideal = torch.argsort(labels, descending=True)[:k]
    discount = 1.0 / torch.log2(torch.arange(2, k+2, device=labels.device, dtype=torch.float32))
    gain = torch.pow(2.0, labels.float()) - 1.0
    idcg = (gain[ideal] * discount).sum()
    if idcg <= 0: return 0.0
    return float(((gain[selected] * discount).sum() / idcg).item())


@torch.inference_mode()
def evaluate(model, dataset, device, batch_size=64, teacher_transform=None):
    """Student sees raw 136-D; teacher sees precomputed dual 272-D features."""
    model.eval()
    totals = {k: 0.0 for k in KS}
    count = invalid = 0
    # Keep full lists, but shrink batches containing very long queries to avoid
    # quadratic attention-memory blowups from padding 64 lists to the max length.
    # Batch size remains capped at the requested 64, and query order is unchanged.
    if isinstance(dataset, Subset):
        sizes = dataset.dataset.sizes[np.asarray(dataset.indices, dtype=np.int64)]
    else:
        sizes = dataset.sizes
    batches = []
    current = []; largest = 0
    max_attention_cells = 8_000_000  # B * max_list_len^2 (per attention head)
    for i, size in enumerate(sizes):
        new_max = max(largest, int(size))
        if current and (len(current) >= batch_size or
                        (len(current)+1) * new_max**2 > max_attention_cells):
            batches.append(current); current=[]; largest=0
        current.append(i); largest = max(largest, int(size))
    if current: batches.append(current)
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collate_queries,
                        pin_memory=True, num_workers=0)
    for _, x, y, mask, _ in loader:
        if teacher_transform is not None:
            x = torch.from_numpy(teacher_transform.transform(x.numpy(), mask.numpy()))
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        scores = model(x, mask).float()
        if not bool(torch.isfinite(scores[mask]).all()):
            raise FloatingPointError("Non-finite evaluation score")
        for b in range(len(x)):
            s, yy = scores[b, mask[b]], y[b, mask[b]]
            if yy.max() <= 0: invalid += 1
            for k in KS: totals[k] += ndcg_query(s, yy, k)
            count += 1
    valid_count = count - invalid
    result = {f"ndcg@{k}": totals[k] / max(1,count) for k in KS}
    result.update({f"ndcg@{k}_excl_invalid": totals[k]/max(1,valid_count) for k in KS})
    result.update(num_queries=count, num_invalid_queries=invalid)
    return result
