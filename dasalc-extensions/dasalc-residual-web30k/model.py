"""DASALC with residual connections ONLY in its pointwise DNN tower.

Adapted from the provided PyTorch DASALC reproduction. Unchanged components:
input transform/BN/noise, listwise attention, context BN/projection, latent cross,
ranking head, masking, parameter initialization, and normalization constants.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

LOG1P_CLIP = 30.0
BN_EPS = 1e-3
BN_MOMENTUM = 0.1            # TF batch_norm_moment=0.9
LN_EPS = 1e-12


def signed_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def _dense(in_dim: int, out_dim: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class MaskedBatchNorm(nn.Module):
    """BatchNorm over valid documents, as in the provided reproduction."""

    def __init__(self, dim: int, momentum: float = BN_MOMENTUM):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, eps=BN_EPS, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        flat_mask = mask.reshape(b * n)
        valid = self.bn(x.reshape(b * n, d)[flat_mask])
        out = valid.new_zeros((b * n, d))
        out[flat_mask] = valid
        return out.reshape(b, n, d)


class MaskedDenseReLUBN(nn.Module):
    """Original pointwise block up to BN: Dense -> ReLU -> masked BN."""

    def __init__(self, in_dim: int, out_dim: int, momentum: float = BN_MOMENTUM):
        super().__init__()
        self.linear = _dense(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim, eps=BN_EPS, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        flat_mask = mask.reshape(b * n)
        valid = self.bn(F.relu(self.linear(x.reshape(b * n, -1)[flat_mask])))
        out = valid.new_zeros((b * n, valid.shape[-1]))
        out[flat_mask] = valid
        return out.reshape(b, n, -1)


class ResidualPointwiseBlock(nn.Module):
    """skip(x) + Dropout(BN(ReLU(Dense(x)))).

    The first block maps 136 -> H and has a LEARNED linear shortcut.
    Remaining blocks map H -> H and have identity shortcuts.
    No extra activation, normalization or scaling after addition.
    With use_residual=False, exactly the original pointwise block is used,
    including dropout, but with no shortcut parameters.
    """

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float,
                 momentum: float = BN_MOMENTUM, use_residual: bool = True):
        super().__init__()
        self.main = MaskedDenseReLUBN(in_dim, hidden_dim, momentum)
        self.dropout = nn.Dropout(dropout)
        self.use_residual = bool(use_residual)
        # In the non-residual ablation there is NO shortcut module/parameter.
        self.shortcut = (
            (_dense(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity())
            if self.use_residual else None
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        update = self.dropout(self.main(x, mask))
        if self.use_residual:
            update = self.shortcut(x) + update
        return update * mask.unsqueeze(-1)


class TFStyleMultiHeadSelfAttention(nn.Module):
    """Keras MHA semantics: key_dim=head_size for EACH head."""

    def __init__(self, head_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.head_size = head_size
        self.num_heads = num_heads
        total = head_size * num_heads
        self.q_proj = _dense(head_size, total)
        self.k_proj = _dense(head_size, total)
        self.v_proj = _dense(head_size, total)
        self.out_proj = _dense(total, head_size)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h, d = self.num_heads, self.head_size

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(b, n, h, d).transpose(1, 2)

        q, k, v = (split_heads(self.q_proj(x)),
                   split_heads(self.k_proj(x)),
                   split_heads(self.v_proj(x)))
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
        logits = logits.masked_fill(~mask[:, None, None, :],
                                    torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        weights = self.attention_dropout(weights)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().reshape(b, n, h * d)
        return self.out_proj(context)


class DocumentInteractionAttention(nn.Module):
    def __init__(self, input_dim: int, head_size: int, num_heads: int,
                 num_layers: int, dropout: float, noise_sigma: float):
        super().__init__()
        self.noise_sigma = float(noise_sigma)
        self.input_projection = _dense(input_dim, head_size)
        self.attention_layers = nn.ModuleList([
            TFStyleMultiHeadSelfAttention(head_size, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.output_dropouts = nn.ModuleList([
            nn.Dropout(dropout) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(head_size, eps=LN_EPS) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        x = F.relu(self.input_projection(x))
        if self.training and self.noise_sigma > 0:
            x = x + self.noise_sigma * torch.randn_like(x)
        x = x * m
        for attention, dropout, layer_norm in zip(
                self.attention_layers, self.output_dropouts, self.layer_norms):
            x = layer_norm(x + dropout(attention(x, mask)))
        return x * m


class ResidualDASALC(nn.Module):
    """DASALC: only F_l blocks in the pointwise tower have new shortcuts."""

    def __init__(self, *, num_features: int = 136,
                 hidden_layer_size: int = 512, num_dnn_layers: int = 2,
                 noise_sigma: float = 0.5,
                 num_attention_layers: int = 4, num_attention_heads: int = 2,
                 attention_head_size: int = 100, dnn_dropout: float = 0.4,
                 attention_dropout: float = 0.4,
                 bn_momentum: float = BN_MOMENTUM,
                 pointwise_residual: bool = True):
        super().__init__()
        if min(num_features, hidden_layer_size, num_dnn_layers,
               num_attention_layers, num_attention_heads, attention_head_size) <= 0:
            raise ValueError("all dimensions/layer counts must be positive")
        if noise_sigma < 0:
            raise ValueError("noise_sigma must be nonnegative")
        if not (0 <= dnn_dropout < 1 and 0 <= attention_dropout < 1):
            raise ValueError("dropout values must lie in [0, 1)")

        self.num_features = num_features
        self.noise_sigma = float(noise_sigma)
        self.input_bn = MaskedBatchNorm(num_features, bn_momentum)

        self.dnn_blocks = nn.ModuleList([
            ResidualPointwiseBlock(
                num_features if i == 0 else hidden_layer_size,
                hidden_layer_size, dnn_dropout, bn_momentum,
                use_residual=pointwise_residual
            ) for i in range(num_dnn_layers)
        ])
        # FINAL LINEAR POINTWISE PROJECTION: does not count toward num_dnn_layers.
        self.h_out = _dense(hidden_layer_size, hidden_layer_size)

        self.document_interaction = DocumentInteractionAttention(
            num_features, attention_head_size, num_attention_heads,
            num_attention_layers, attention_dropout, noise_sigma
        )
        self.context_bn = MaskedBatchNorm(attention_head_size, bn_momentum)
        self.context_projection = _dense(attention_head_size, hidden_layer_size)
        self.head_dropout = nn.Dropout(dnn_dropout)
        self.ranking_head = _dense(hidden_layer_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(f"expected x of shape [B,N,{self.num_features}]")
        if mask.shape != x.shape[:2]:
            raise ValueError("mask must match x's first two dimensions")
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if not torch.all(mask.any(dim=1)):
            raise ValueError("each query must have at least one valid document")

        m = mask.unsqueeze(-1)
        x_log = (signed_log1p(x).clamp(-LOG1P_CLIP, LOG1P_CLIP)) * m

        # Unchanged context tower takes CLEAN signed-log features.
        a = self.document_interaction(x_log, mask)

        # Pointwise input BN and noise exactly as in the original model.
        f = self.input_bn(x_log, mask)
        if self.training and self.noise_sigma > 0:
            f = f + self.noise_sigma * torch.randn_like(f)
        h = f * m
        for block in self.dnn_blocks:
            h = block(h, mask)
        h = self.h_out(h) * m

        c = self.context_projection(self.context_bn(a, mask)) * m
        h_cross = h + h * c
        h_cross = self.head_dropout(F.relu(h_cross)) * m
        scores = self.ranking_head(h_cross).squeeze(-1)
        return scores.masked_fill(~mask, 0.0)
