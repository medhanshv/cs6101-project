"""TF-Ranking global label-weighted mean and query-averaged listwise KD."""
import math

import torch
import torch.nn.functional as F


def _masked_log_softmax(scores, mask, temperature=1.0):
    logits = (scores.float() / temperature).masked_fill(~mask, -torch.inf)
    # Permit entirely padded rows in the loss API without producing NaNs.
    logits = logits.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)
    return F.log_softmax(logits, dim=-1).masked_fill(~mask, 0.0)


def ranking_loss(scores, labels, mask):
    weight = labels.float().masked_fill(~mask, 0.0)
    return -(weight * _masked_log_softmax(scores, mask)).sum() / weight.sum().clamp_min(1e-12)


def kd_loss(student_scores, teacher_scores, labels, mask, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if not student_scores.shape == teacher_scores.shape == labels.shape == mask.shape:
        raise ValueError("Scores, labels and mask must have identical shapes")
    valid = ((labels > 0) & mask).any(dim=-1)
    log_s = _masked_log_softmax(student_scores, mask, temperature)
    log_t = _masked_log_softmax(teacher_scores.detach(), mask, temperature)
    per_query = (log_t.exp() * (log_t - log_s)).sum(dim=-1)
    return per_query.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


def combined_loss(student_scores, teacher_scores, labels, mask, alpha, temperature):
    rank = ranking_loss(student_scores, labels, mask)
    kd = kd_loss(student_scores, teacher_scores, labels, mask, temperature)
    scaled_kd = temperature**2 * kd
    return (1 - alpha) * rank + alpha * scaled_kd, rank, kd, scaled_kd
