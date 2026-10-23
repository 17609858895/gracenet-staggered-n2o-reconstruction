"""Small, attributed SAITS/BRITS implementations for the frozen v9 benchmark.

Architecture sources (frozen copies, hashes, and MIT notice accompany results):
  SAITS: Du, Cote & Liu (2023), doi:10.1016/j.eswa.2023.119619,
         https://github.com/WenjieDu/SAITS/modeling/{saits,layers}.py
  BRITS: Cao et al. (2018), NeurIPS 31, sections 4.1--4.3, and
         https://github.com/WenjieDu/SAITS/modeling/brits.py (MIT).

Copyright 2022 Wenjie Du. Adapted with attribution under the MIT license;
full notice is in results/v9_deep_baselines_20261019/model_sources/SAITS_LICENSE.
The original caow13/BRITS files are retained for comparison, not imported.

Task adaptations are external HGB residual channels, padded variable-size
site-year sequences, and genuinely irregular calendar deltas in BRITS.
SAITS retains ordinary record-rank sinusoidal positions, not calendar encoding.
No covariate augmentation or new architecture is introduced. A BRITS_MIT run
can set mit_weight=1; this is an explicitly named objective sensitivity, not
the original BRITS training objective. Default BRITS uses ORT+consistency only.

Masks: 1 means visible/observed; valid_mask is structural existence, NOT the
observation mask. Held-out truth may be supplied for loss only; it cannot enter
the imputation graph. x at every unobserved/invalid position is forcibly zeroed.
Padding is excluded from outputs, attention keys, recurrent updates and losses.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def masked_mae(estimate: Tensor, truth: Tensor, mask: Tensor) -> Tensor:
    """Finite masked MAE, with differentiable zero for an empty mask."""
    selected = mask.to(dtype=torch.bool)
    # Sanitize before subtraction/abs, so NaN placeholders outside the mask do
    # not create 0 * NaN in backward through an unselected branch.
    clean_estimate = torch.where(selected, estimate, 0.0)
    clean_truth = torch.where(selected, truth, 0.0)
    error = (clean_estimate - clean_truth).abs()
    return error.sum() / selected.sum().clamp_min(1)


def _inputs(x: Tensor, mask: Tensor, valid_mask: Optional[Tensor]):
    if x.ndim != 3 or mask.shape != x.shape:
        raise ValueError("x and mask must have matching [batch, time, channel] shapes")
    valid = torch.ones_like(x, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
    if valid.shape != x.shape:
        raise ValueError("valid_mask must have the same shape as x")
    observed = mask.bool() & valid
    # Crucial: callers cannot accidentally leak a query by leaving its value in x.
    clean = torch.where(observed, x, 0.0)
    if not torch.isfinite(clean).all():
        raise ValueError("visible inputs must be finite")
    return clean, observed.to(x.dtype), valid


def _holdout_loss(estimate, truth, holdout_mask, valid, observed):
    if truth is None and holdout_mask is None:
        return estimate.sum() * 0.0
    if truth is None or holdout_mask is None:
        raise ValueError("truth and holdout_mask must be supplied together")
    if truth.shape != estimate.shape or holdout_mask.shape != estimate.shape:
        raise ValueError("truth/holdout_mask shape mismatch")
    held = holdout_mask.bool() & valid
    if torch.any(held & observed.bool()):
        raise ValueError("artificially held-out targets must be invisible in input mask")
    if not torch.isfinite(truth[held]).all():
        raise ValueError("held-out targets must be finite")
    return masked_mae(estimate, truth, held)


class _DMSALayer(nn.Module):
    """Official SAITS pre-LN attention/FFN layer with diagonal and pad masks."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.layer_norm = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor, real_time: Tensor):
        b, t, d = x.shape
        z = self.layer_norm(x)
        def split(proj):
            return proj(z).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = split(self.w_q), split(self.w_k), split(self.w_v)
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        forbidden = torch.eye(t, dtype=torch.bool, device=x.device)[None, None]
        forbidden = forbidden | (~real_time[:, None, None, :])
        # Finite masked scores and explicit renormalization handle padded queries
        # and the degenerate single-real-row case without softmax NaNs.
        weights = logits.masked_fill(forbidden, -1e9).softmax(dim=-1)
        weights = weights.masked_fill(forbidden, 0.0)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        attended = (weights @ v).transpose(1, 2).contiguous().view(b, t, d)
        out = x + self.dropout(self.output(attended))
        out = out + self.dropout(self.ff2(F.relu(self.ff1(self.ff_norm(out)))))
        return out, weights.mean(dim=1)


class SAITS(nn.Module):
    """Two DMSA blocks + attention/mask combination + canonical ORT/MIT."""

    def __init__(self, n_steps: int, n_features: int, d_model: int = 32,
                 n_heads: int = 2, n_layers: int = 1, d_ff: int = 64,
                 dropout: float = 0.1, mit_weight: float = 1.0):
        super().__init__()
        self.n_steps, self.n_features = n_steps, n_features
        self.mit_weight = float(mit_weight)
        self.embedding_1 = nn.Linear(2 * n_features, d_model)
        self.embedding_2 = nn.Linear(2 * n_features, d_model)
        self.first = nn.ModuleList([_DMSALayer(d_model, n_heads, d_ff, dropout)
                                    for _ in range(n_layers)])
        self.second = nn.ModuleList([_DMSALayer(d_model, n_heads, d_ff, dropout)
                                     for _ in range(n_layers)])
        self.reduce_z = nn.Linear(d_model, n_features)
        self.reduce_beta = nn.Linear(d_model, n_features)
        self.reduce_gamma = nn.Linear(n_features, n_features)
        self.combine = nn.Linear(n_features + n_steps, n_features)
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(n_steps, dtype=torch.float32)[:, None]
        angle = position / torch.pow(10000.0, 2 * (torch.arange(d_model) // 2) / d_model)
        position_code = torch.empty_like(angle)
        position_code[:, 0::2] = torch.sin(angle[:, 0::2])
        position_code[:, 1::2] = torch.cos(angle[:, 1::2])
        self.register_buffer("position_code", position_code[None])

    def forward(self, x: Tensor, mask: Tensor, valid_mask: Optional[Tensor] = None,
                truth: Optional[Tensor] = None, holdout_mask: Optional[Tensor] = None,
                times: Optional[Tensor] = None):
        # times is accepted for a shared interface, intentionally not used by SAITS.
        x, m, valid = _inputs(x, mask, valid_mask)
        b, t, d = x.shape
        if d != self.n_features or t > self.n_steps:
            raise ValueError("input exceeds configured features or maximum sequence length")
        real_time = valid.any(dim=-1)
        if torch.any(~real_time.any(dim=-1)):
            raise ValueError("every sequence must contain at least one real time row")
        z = self.dropout(self.embedding_1(torch.cat([x, m], -1)) + self.position_code[:, :t])
        for layer in self.first:
            z, _ = layer(z, real_time)
        x1 = self.reduce_z(z) * valid
        prime = (m * x + (1 - m) * x1) * valid
        z = self.embedding_2(torch.cat([prime, m], -1)) + self.position_code[:, :t]
        for layer in self.second:
            z, attention = layer(z, real_time)
        x2 = self.reduce_gamma(F.relu(self.reduce_beta(z))) * valid
        if t < self.n_steps:
            attention = F.pad(attention, (0, self.n_steps - t))
        eta = torch.sigmoid(self.combine(torch.cat([m, attention], -1)))
        # Follow official released code orientation; eta is freely learned.
        x3 = ((1 - eta) * x2 + eta * x1) * valid
        imputed = (m * x + (1 - m) * x3) * valid
        ort = sum(masked_mae(v, x, m) for v in [x1, x2, x3]) / 3
        mit = _holdout_loss(x3, truth, holdout_mask, valid, m)
        return {"imputed": imputed, "imputed_data": imputed,
                "reconstruction": x3, "loss": ort + self.mit_weight * mit,
                "ort_loss": ort, "mit_loss": mit,
                "consistency_loss": ort * 0.0, "attention": attention[:, :, :t],
                "combining_weights": eta}


class _FeatureRegression(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, size))
        self.bias = nn.Parameter(torch.empty(size))
        self.register_buffer("off_diagonal", 1 - torch.eye(size))
        bound = 1 / math.sqrt(size)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return F.linear(x, self.weight * self.off_diagonal, self.bias)


class _TemporalDecay(nn.Module):
    def __init__(self, n_features: int, output_size: int, diagonal: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, n_features))
        self.bias = nn.Parameter(torch.empty(output_size))
        self.diagonal = diagonal
        self.register_buffer("diagonal_mask", torch.eye(n_features) if diagonal
                             else torch.ones(output_size, n_features))
        bound = 1 / math.sqrt(output_size)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, delta):
        return torch.exp(-F.relu(F.linear(delta, self.weight * self.diagonal_mask,
                                         self.bias)))


def calendar_deltas(mask: Tensor, valid_mask: Tensor,
                    times: Optional[Tensor] = None) -> Tensor:
    """BRITS delta recurrence using actual calendar gaps, including missing runs.

    delta[t] = gap[t] + (1-mask[t-1])*delta[t-1]; first real row has zero.
    Structural padding is skipped, and structural channels have zero deltas.
    Reverse direction callers pass -times.flip(1), not the forward deltas flipped.
    """
    b, t, d = mask.shape
    if times is None:
        times = torch.arange(t, dtype=mask.dtype, device=mask.device)[None].expand(b, -1)
    elif times.ndim == 1:
        times = times[None].expand(b, -1)
    if times.shape != (b, t):
        raise ValueError("times must be [T] or [B,T]")
    times = times.to(dtype=mask.dtype, device=mask.device)
    real_time = valid_mask.any(-1)
    last_time = torch.zeros(b, device=mask.device, dtype=mask.dtype)
    seen = torch.zeros(b, dtype=torch.bool, device=mask.device)
    previous_delta = torch.zeros(b, d, device=mask.device, dtype=mask.dtype)
    previous_mask = torch.zeros_like(previous_delta)
    values = []
    for i in range(t):
        active = real_time[:, i]
        gap = torch.where(seen & active, times[:, i] - last_time, 0.0)
        if torch.any(gap < -1e-5):
            raise ValueError("real calendar times must be nondecreasing in traversal direction")
        delta = (gap[:, None].clamp_min(0) + (1 - previous_mask) * previous_delta)
        delta = delta * valid_mask[:, i]
        values.append(delta)
        previous_delta = torch.where(active[:, None], delta, previous_delta)
        previous_mask = torch.where(active[:, None], mask[:, i], previous_mask)
        last_time = torch.where(active, times[:, i], last_time)
        seen = seen | active
    return torch.stack(values, 1)


class _RITS(nn.Module):
    def __init__(self, n_features: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.LSTMCell(2 * n_features, hidden_size)
        self.decay_h = _TemporalDecay(n_features, hidden_size)
        self.decay_x = _TemporalDecay(n_features, n_features, diagonal=True)
        self.history = nn.Linear(hidden_size, n_features)
        self.feature = _FeatureRegression(n_features)
        self.combine = nn.Linear(2 * n_features, n_features)

    def forward(self, x: Tensor, m: Tensor, valid: Tensor, deltas: Tensor):
        b, t, _ = x.shape
        h = x.new_zeros(b, self.hidden_size)
        c = torch.zeros_like(h)
        estimates, complements, losses = [], [], []
        real_time = valid.any(-1)
        for i in range(t):
            xi, mi, vi = x[:, i], m[:, i], valid[:, i]
            gamma_h, gamma_x = self.decay_h(deltas[:, i]), self.decay_x(deltas[:, i])
            decayed_h = h * gamma_h
            history = self.history(decayed_h) * vi
            completed_history = (mi * xi + (1 - mi) * history) * vi
            feature = self.feature(completed_history) * vi
            # Sigmoid is BRITS paper equation (8) and the maintained MIT code.
            alpha = torch.sigmoid(self.combine(torch.cat([gamma_x, mi], -1)))
            combined = (alpha * feature + (1 - alpha) * history) * vi
            completed = (mi * xi + (1 - mi) * combined) * vi
            new_h, new_c = self.rnn(torch.cat([completed, mi], -1), (decayed_h, c))
            active = real_time[:, i, None]
            h, c = torch.where(active, new_h, h), torch.where(active, new_c, c)
            # Per-sequence real-time MAE normalizes the fixed-length original
            # objective to unequal sequence lengths without supervising padding.
            denominator = mi.sum(-1).clamp_min(1)
            loss_i = (((history - xi).abs() * mi).sum(-1) / denominator +
                      ((feature - xi).abs() * mi).sum(-1) / denominator +
                      ((combined - xi).abs() * mi).sum(-1) / denominator)
            losses.append(loss_i)
            estimates.append(combined)
            complements.append(completed)
        losses = torch.stack(losses, 1)
        per_sequence_loss = (losses * real_time).sum(1) / real_time.sum(1).clamp_min(1)
        return torch.stack(complements, 1), torch.stack(estimates, 1), per_sequence_loss.mean()


class BRITS(nn.Module):
    """Bidirectional correlated RITS; default original ORT/consistency training.

    mit_weight=1 is the separately reported BRITS_MIT objective sensitivity.
    Irrespective of weight, mit_loss is returned when held-out truth is supplied.
    """

    def __init__(self, n_features: int, hidden_size: int = 32,
                 consistency_weight: float = 0.1, mit_weight: float = 0.0):
        super().__init__()
        self.n_features = n_features
        self.consistency_weight = float(consistency_weight)
        self.mit_weight = float(mit_weight)
        self.forward_rits = _RITS(n_features, hidden_size)
        self.backward_rits = _RITS(n_features, hidden_size)

    def forward(self, x: Tensor, mask: Tensor, valid_mask: Optional[Tensor] = None,
                truth: Optional[Tensor] = None, holdout_mask: Optional[Tensor] = None,
                times: Optional[Tensor] = None):
        x, m, valid = _inputs(x, mask, valid_mask)
        if x.shape[-1] != self.n_features:
            raise ValueError("input channel count differs from model configuration")
        if torch.any(~valid.any(-1).any(-1)):
            raise ValueError("each sequence must contain a real time row")
        forward_delta = calendar_deltas(m, valid, times)
        if times is None:
            times = torch.arange(x.shape[1], dtype=x.dtype, device=x.device)
        if times.ndim == 1:
            backward_times = -times.flip(0)
        else:
            backward_times = -times.flip(1)
        reverse_delta = calendar_deltas(m.flip(1), valid.flip(1), backward_times)
        completed_f, estimate_f, loss_f = self.forward_rits(x, m, valid, forward_delta)
        completed_b, estimate_b, loss_b = self.backward_rits(
            x.flip(1), m.flip(1), valid.flip(1), reverse_delta)
        completed_b, estimate_b = completed_b.flip(1), estimate_b.flip(1)
        imputed = (completed_f + completed_b) / 2
        reconstruction = (estimate_f + estimate_b) / 2
        # The published BRITS objective SUMS the three estimator losses and
        # SUMS the two directional losses. Do not independently average these
        # terms: that would change consistency/MIT weights by a factor of six.
        ort = loss_f + loss_b
        consistency = self.consistency_weight * masked_mae(completed_f, completed_b, valid)
        mit = _holdout_loss(reconstruction, truth, holdout_mask, valid, m)
        return {"imputed": imputed, "imputed_data": imputed,
                "reconstruction": reconstruction,
                "loss": ort + consistency + self.mit_weight * mit,
                "ort_loss": ort, "mit_loss": mit, "consistency_loss": consistency,
                "forward_estimate": estimate_f, "backward_estimate": estimate_b}


def model_config(name: str, n_steps: int = 94, n_features: int = 36) -> dict:
    if name == "SAITS":
        return dict(n_steps=n_steps, n_features=n_features, d_model=32, n_heads=2,
                    n_layers=1, d_ff=64, dropout=0.1, mit_weight=1.0)
    if name in {"BRITS", "BRITS_MIT"}:
        return dict(n_features=n_features, hidden_size=32, consistency_weight=0.1,
                    mit_weight=float(name == "BRITS_MIT"))
    raise ValueError(f"Unknown deep baseline: {name}")


def build_model(name: str, n_steps: int = 94, n_features: int = 36) -> nn.Module:
    return (SAITS if name == "SAITS" else BRITS)(**model_config(name, n_steps, n_features))

