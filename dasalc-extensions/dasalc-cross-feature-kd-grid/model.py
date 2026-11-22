"""DASALC model definition, matching TF-Ranking ``research/dasalc.py``.

Reference: Qin et al., "Are Neural Rankers still Outperformed by Gradient Boosted
Decision Trees?", ICLR 2021, and the authors' released implementation
``tensorflow_ranking/research/dasalc.py`` (whose defaults are documented as the
Web30K configuration).

Architecture (all BatchNorms: eps=1e-3, TF momentum 0.9 == PyTorch momentum 0.1)

    x_log = clip(sign(x) * log1p(|x|), -30, 30)

    pointwise tower:
        x_log -> BN -> GaussianNoise(sigma)                         [training only]
              -> [Dense(hidden) -> ReLU -> BN -> Dropout(p)] x num_dnn_layers
              -> Dense(hidden)                       (linear, no activation) = h

    listwise branch (TF-Ranking DocumentInteractionAttention, on CLEAN x_log):
        x_log -> Dense(head_size, ReLU) -> GaussianNoise(sigma)     [training only]
              -> [MHA(heads, key_dim=head_size, dropout=p_att)
                  -> Dropout(p_att) -> residual add -> LayerNorm(eps=1e-12)] x L
              -> BN -> Dense(hidden)                                     = c

    latent cross + head:
        h * c + h -> ReLU -> Dropout(p) -> Dense(1)                      = score

Ablation option ``cross_mode="concat"`` (paper Appendix B.3, "self-attention
without latent cross"): the context embedding a is concatenated to the tower
input, [noised BN'd features, a], as in TF-Ranking's document interaction network
(Pasumarthi et al., 2020), and there is no latent cross (h goes straight to the head).

The two noise draws are independent and share sigma (one flag in the official
code). Official code uses one dropout rate (0.4) for both p and p_att; they are
separate arguments here so they can be swept, with the same defaults.

Known, deliberate deviations from the TF code
---------------------------------------------
* BatchNorm statistics are computed over VALID documents only. The TF estimator
  pads every list to list_size=200 and (as far as we can tell) normalises over the
  padded rows too. Masking is the cleaner choice and is kept.
* Padded positions are zeroed after each stage; they never affect valid scores.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


LOG1P_CLIP = 30.0     # official: tf.clip_by_value(log1p(|t|) * sign(t), -30, 30)
BN_EPS = 1e-3         # tf.compat.v1.layers.batch_normalization default
BN_MOMENTUM = 0.1     # official batch_norm_moment=0.9 in TF convention
LN_EPS = 1e-12        # TF-Ranking DocumentInteractionAttention LayerNormalization


def signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """Element-wise sign(x) * log(1 + |x|), Eq. (6) in the paper."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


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


def _apply_bn(bn, valid):
    if bn.training and len(valid) == 1:
        return F.batch_norm(valid, bn.running_mean, bn.running_var, bn.weight,
                            bn.bias, training=False, eps=bn.eps)
    return bn(valid)


class MaskedBatchNorm(nn.Module):
    """BatchNorm over valid documents only; padded positions returned as zeros."""

    def __init__(self, dim: int, momentum: float = BN_MOMENTUM) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, eps=BN_EPS, momentum=momentum)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, list_size, dim = x.shape
        flat_x = x.reshape(batch_size * list_size, dim)
        flat_mask = mask.reshape(batch_size * list_size)

        valid = _apply_bn(self.bn, flat_x[flat_mask])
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

        valid = _apply_bn(self.bn, F.relu(self.linear(flat_x[flat_mask])))
        out = valid.new_zeros((batch_size * list_size, valid.shape[-1]))
        out[flat_mask] = valid
        return out.reshape(batch_size, list_size, -1)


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


# -----------------------------------------------------------------------------
# DASALC
# -----------------------------------------------------------------------------


class DASALC(nn.Module):
    """Data Augmented Self-Attentive Latent Cross network (official structure).

    Parameters
    ----------
    num_features:          raw LETOR feature count (136 for Web30K).
    hidden_layer_size:     tower width; also width of h and c (official 512).
    num_dnn_layers:        number of Dense-ReLU-BN-Dropout blocks before the
                           linear h_out layer (official 2).
    num_attention_layers:  attention blocks (official 4).
    num_attention_heads:   heads per block (official 2).
    attention_head_size:   per-head dim and attention-stack width (official 100).
    noise_sigma:           Gaussian augmentation std, both branches (official 1.5).
    dnn_dropout:           tower + pre-score dropout (official 0.4).
    attention_dropout:     attention dropout (official 0.4, same flag in TF).
    use_input_bn:          BN on log1p features before tower noise (official on).
    use_attention:         False = ablation without the listwise branch (h only).
    use_log1p:             signed log1p + clip (official on).
    bn_momentum:           PyTorch-convention BN momentum (official 0.1).
    cross_mode:            "latent_cross" (DASALC) or "concat" (ablation: context
                           concatenated to the tower input, no latent cross).
    """

    def __init__(
        self,
        *,
        num_features: int,
        hidden_layer_size: int = 512,
        num_dnn_layers: int = 2,
        num_attention_layers: int = 4,
        num_attention_heads: int = 2,
        attention_head_size: int = 100,
        noise_sigma: float = 1.5,
        dnn_dropout: float = 0.4,
        attention_dropout: float = 0.4,
        use_input_bn: bool = True,
        use_attention: bool = True,
        use_log1p: bool = True,
        bn_momentum: float = BN_MOMENTUM,
        cross_mode: str = "latent_cross",
        pointwise_residual: bool = False,
    ) -> None:
        super().__init__()

        if num_features <= 0 or hidden_layer_size <= 0 or attention_head_size <= 0:
            raise ValueError("feature / hidden / head sizes must be > 0")
        if num_dnn_layers < 1 or num_attention_layers < 1 or num_attention_heads < 1:
            raise ValueError("layer and head counts must be >= 1")
        if noise_sigma < 0:
            raise ValueError("noise_sigma must be >= 0")
        for name, p in (("dnn_dropout", dnn_dropout), ("attention_dropout", attention_dropout)):
            if not 0.0 <= p < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if not 0.0 < bn_momentum <= 1.0:
            raise ValueError("bn_momentum must be in (0, 1]")
        if cross_mode not in ("latent_cross", "concat"):
            raise ValueError(f"cross_mode must be 'latent_cross' or 'concat', got {cross_mode!r}")

        self.num_features = num_features
        self.noise_sigma = float(noise_sigma)
        self.use_log1p = bool(use_log1p)
        self.use_attention = bool(use_attention)
        self.concat_context = self.use_attention and cross_mode == "concat"
        self.latent_cross = self.use_attention and cross_mode == "latent_cross"

        # Pointwise tower (input widened by the context embedding in concat mode).
        self.input_bn = MaskedBatchNorm(num_features, bn_momentum) if use_input_bn else None
        self.pointwise_residual = pointwise_residual
        blocks = []
        in_dim = num_features + (attention_head_size if self.concat_context else 0)
        for _ in range(num_dnn_layers):
            if self.pointwise_residual:
                block = ResidualPointwiseBlock(in_dim, hidden_layer_size, dnn_dropout, bn_momentum)
            else:
                block = MaskedDenseReLUBN(in_dim, hidden_layer_size, bn_momentum)
            blocks.append(block)
            in_dim = hidden_layer_size
        self.dnn_blocks = nn.ModuleList(blocks)
        self.dnn_dropouts = nn.ModuleList([nn.Dropout(dnn_dropout) for _ in range(num_dnn_layers)])
        self.h_out = _dense(hidden_layer_size, hidden_layer_size)  # linear, no activation

        # Listwise branch.
        if self.use_attention:
            self.document_interaction = DocumentInteractionAttention(
                input_dim=num_features,
                head_size=attention_head_size,
                num_heads=num_attention_heads,
                num_layers=num_attention_layers,
                dropout=attention_dropout,
                noise_sigma=noise_sigma,
            )
        else:
            self.document_interaction = None

        if self.latent_cross:
            self.context_bn = MaskedBatchNorm(attention_head_size, bn_momentum)
            self.context_projection = _dense(attention_head_size, hidden_layer_size)
        else:
            self.context_bn = None
            self.context_projection = None

        # Head.
        self.head_dropout = nn.Dropout(dnn_dropout)
        self.ranking_head = _dense(hidden_layer_size, 1)

    def log1p_features(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Clean transformed features (no BN, no noise); padding zeroed."""
        if self.use_log1p:
            x = signed_log1p(x).clamp(-LOG1P_CLIP, LOG1P_CLIP)
        return x * mask.unsqueeze(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return one ranking score per padded document, shape ``[B, N]``."""
        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(f"x must be [B, N, {self.num_features}], got {tuple(x.shape)}")
        if mask.shape != x.shape[:2]:
            raise ValueError(f"mask must be {tuple(x.shape[:2])}, got {tuple(mask.shape)}")
        if mask.dtype is not torch.bool:
            mask = mask.bool()
        if not torch.all(mask.any(dim=1)):
            raise ValueError("every query must contain at least one valid document")

        m = mask.unsqueeze(-1)
        x_log = self.log1p_features(x, mask)

        # ---- listwise branch (clean log1p input, own noise draw) --------------
        a = self.document_interaction(x_log, mask) if self.use_attention else None

        # ---- pointwise tower -------------------------------------------------
        f = self.input_bn(x_log, mask) if self.input_bn is not None else x_log
        if self.training and self.noise_sigma > 0:
            f = f + self.noise_sigma * torch.randn_like(f)
        h = f * m
        if self.concat_context:
            h = torch.cat([h, a], dim=-1)                         # ablation: no latent cross
        for block, dropout in zip(self.dnn_blocks, self.dnn_dropouts):
            h = block(h, mask) if self.pointwise_residual else dropout(block(h, mask))
        h = self.h_out(h) * m

        # ---- latent cross ----------------------------------------------------
        if self.latent_cross:
            c = self.context_projection(self.context_bn(a, mask)) * m
            h_cross = h * c + h                                   # = (1 + c) * h
        else:
            h_cross = h

        # ---- head ------------------------------------------------------------
        h_cross = self.head_dropout(F.relu(h_cross)) * m
        scores = self.ranking_head(h_cross).squeeze(-1)
        return scores.masked_fill(~mask, 0.0)