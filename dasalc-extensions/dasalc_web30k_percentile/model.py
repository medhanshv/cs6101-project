"""DASALC with masked normalization and precomputed input features."""
import math

import torch
from torch import nn
from torch.nn import functional as F

BN_EPS = 1e-3
BN_MOMENTUM = 0.1
LN_EPS = 1e-12


def valid_batch_norm(batch_norm, documents):
    # BatchNorm cannot estimate variance from a single document in training.
    if batch_norm.training and len(documents) == 1:
        return F.batch_norm(documents, batch_norm.running_mean, batch_norm.running_var,
                            batch_norm.weight, batch_norm.bias, eps=batch_norm.eps)
    return batch_norm(documents)


def _dense(in_dim: int, out_dim: int, bias: bool = True) -> nn.Linear:
    """TF/Keras Dense defaults: Glorot-uniform kernel, zero bias."""
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


# -----------------------------------------------------------------------------
# Masked BatchNorm building blocks
# -----------------------------------------------------------------------------


class MaskedBatchNorm(nn.Module):
    """BatchNorm over valid documents only; padded positions returned as zeros."""

    def __init__(self, dim: int, momentum: float = BN_MOMENTUM) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, eps=BN_EPS, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, list_size, dim = x.shape
        flat_x = x.reshape(batch_size * list_size, dim)
        flat_mask = mask.reshape(batch_size * list_size)

        valid = valid_batch_norm(self.bn, flat_x[flat_mask])
        out = valid.new_zeros((batch_size * list_size, dim))
        out[flat_mask] = valid
        return out.reshape(batch_size, list_size, dim)


class MaskedDenseReLUBN(nn.Module):
    """Dense -> ReLU -> BatchNorm over valid documents only (one tower block)."""

    def __init__(self, in_dim: int, out_dim: int, momentum: float = BN_MOMENTUM) -> None:
        super().__init__()
        self.linear = _dense(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim, eps=BN_EPS, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, list_size, _ = x.shape
        flat_x = x.reshape(batch_size * list_size, -1)
        flat_mask = mask.reshape(batch_size * list_size)

        valid = valid_batch_norm(self.bn, F.relu(self.linear(flat_x[flat_mask])))
        out = valid.new_zeros((batch_size * list_size, valid.shape[-1]))
        out[flat_mask] = valid
        return out.reshape(batch_size, list_size, -1)


# -----------------------------------------------------------------------------
# Listwise branch: TF-Ranking DocumentInteractionAttention
# -----------------------------------------------------------------------------


class TFStyleMultiHeadSelfAttention(nn.Module):
    """Keras ``MultiHeadAttention(num_heads, key_dim=head_size, output_shape=head_size)``.

    * each of the ``num_heads`` heads has query/key/value dimension ``head_size``
      (Keras semantics, NOT PyTorch's embed_dim / num_heads);
    * concatenated heads are projected back to ``head_size``;
    * dropout is applied to the attention probabilities.
    """

    def __init__(self, head_size: int, num_heads: int, dropout: float) -> None:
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
        batch_size, list_size, _ = x.shape
        h, z = self.num_heads, self.head_size

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(batch_size, list_size, h, z).transpose(1, 2)  # [B,H,N,z]

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(z)

        # SelfAttentionMask: mask the "to" positions (keys/values).
        key_mask = mask[:, None, None, :]
        logits = logits.masked_fill(~key_mask, torch.finfo(logits.dtype).min)

        weights = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        weights = self.attention_dropout(weights)

        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().reshape(batch_size, list_size, h * z)
        return self.out_proj(context)


class DocumentInteractionAttention(nn.Module):
    """TF-Ranking ``DocumentInteractionAttention`` with ``input_noise_stddev``.

        Dense(head_size, ReLU) -> GaussianNoise(sigma) [training]
          -> [MHA -> Dropout -> residual add -> LayerNorm(1e-12)] x num_layers
    """

    def __init__(
        self,
        input_dim: int,
        head_size: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        noise_sigma: float,
    ) -> None:
        super().__init__()
        self.noise_sigma = float(noise_sigma)
        self.input_projection = _dense(input_dim, head_size)
        self.attention_layers = nn.ModuleList(
            [TFStyleMultiHeadSelfAttention(head_size, num_heads, dropout) for _ in range(num_layers)]
        )
        self.output_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)])
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(head_size, eps=LN_EPS) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        x = F.relu(self.input_projection(x))
        if self.training and self.noise_sigma > 0:
            x = x + self.noise_sigma * torch.randn_like(x)
        x = x * m

        for attention, output_dropout, layer_norm in zip(
            self.attention_layers, self.output_dropouts, self.layer_norms
        ):
            x = layer_norm(x + output_dropout(attention(x, mask)))

        return x * m


class DASALC(nn.Module):
    """Pointwise and listwise towers fused by latent cross."""

    def __init__(
        self, *, num_features=272, hidden_layer_size=512, num_dnn_layers=2,
        num_attention_layers=4, num_attention_heads=2, attention_head_size=100,
        noise_sigma=0.5, dnn_dropout=0.4, attention_dropout=0.4,
        bn_momentum=BN_MOMENTUM,
    ):
        super().__init__()
        self.noise_sigma = noise_sigma
        self.input_bn = MaskedBatchNorm(num_features, bn_momentum)
        widths = [num_features] + [hidden_layer_size] * num_dnn_layers
        self.dnn_blocks = nn.ModuleList(
            MaskedDenseReLUBN(in_dim, out_dim, bn_momentum)
            for in_dim, out_dim in zip(widths, widths[1:])
        )
        self.dnn_dropouts = nn.ModuleList(nn.Dropout(dnn_dropout) for _ in self.dnn_blocks)
        self.h_out = _dense(hidden_layer_size, hidden_layer_size)

        self.document_interaction = DocumentInteractionAttention(
            num_features, attention_head_size, num_attention_heads, num_attention_layers,
            attention_dropout, noise_sigma,
        )
        self.context_bn = MaskedBatchNorm(attention_head_size, bn_momentum)
        self.context_projection = _dense(attention_head_size, hidden_layer_size)
        self.head_dropout = nn.Dropout(dnn_dropout)
        self.ranking_head = _dense(hidden_layer_size, 1)

    def forward(self, features, mask):
        """Score preprocessed [batch, documents, features] with a boolean mask."""
        valid = mask.unsqueeze(-1)
        features = features * valid
        context = self.document_interaction(features, mask)
        h = self.input_bn(features, mask)
        if self.training and self.noise_sigma > 0:
            h = h + self.noise_sigma * torch.randn_like(h)
        h = h * valid
        for block, dropout in zip(self.dnn_blocks, self.dnn_dropouts):
            h = dropout(block(h, mask))
        h = self.h_out(h) * valid
        c = self.context_projection(self.context_bn(context, mask)) * valid
        crossed = self.head_dropout(F.relu(h * c + h)) * valid
        return self.ranking_head(crossed).squeeze(-1).masked_fill(~mask, 0.0)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
