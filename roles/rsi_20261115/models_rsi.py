"""Heterogeneous RSI model architectures & strictly causal self-improving meta algorithms."""
from __future__ import annotations

import copy
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from roles.rsi_20261115 import REFITS, SEEDS
from roles.rsi_20261115.causal_data import atomic_json_write, refit_split_rows
from tft_ablation_models import BATCH_DAYS, COST_RATE, GRAD_CLIP, PATIENCE, _blocks, _daily_adjacency, _horizon_weights
from xs_models import daily_rank_ic, ensemble_scores, listnet_loss, portfolio_weights, xs_bins
from xs_seq import HORIZON, sequences
import xs_seq_models as seq_models

NEG = -1e9


# ---------------------------------------------------------------- Helpers
def _select_device(preferred: str = 'auto') -> torch.device:
    pref = (preferred or 'auto').lower()
    if pref in ('auto', 'cuda') and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes >= 400 * 1024 * 1024:
                a = torch.zeros((4, 4), device='cuda')
                b = torch.ones((4, 4), device='cuda')
                _ = float((a @ b).sum().item())
                return torch.device('cuda')
        except Exception:
            pass
    if pref in ('auto', 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _attn_pad_mask(mask: torch.Tensor) -> torch.Tensor:
    """Ensure at least 1 valid slot per row so masked softmax never yields NaN."""
    m = mask.clone()
    all_false = ~m.any(dim=1)
    if all_false.any():
        m[all_false, 0] = True
    return m


# ---------------------------------------------------------------- Architecture 1: CausalDualScaleITransformer
class CrossCoinAttnBlock(nn.Module):
    """MPS-safe Pre-Norm multi-head self-attention + GELU FFN across coins."""

    def __init__(self, d_model: int, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.heads = heads
        self.dk = d_model // heads
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], valid_mask: [B, N]
        b, n, d = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(b, n, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        key_ok = _attn_pad_mask(valid_mask)[:, None, None, :]
        logits = logits.masked_fill(~key_ok, NEG)
        attn = self.drop(torch.softmax(logits, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.n2(x))
        return x


class CausalDualScaleITransformer(nn.Module):
    """Multi-scale causal temporal summarization -> Cross-Asset Attention -> 7d path predictions.

    Solves the ``1512 -> 32`` over-parameterized linear projection of naive ITransformer by
    extracting causal summary tokens over [1d, 5d, 21d, 63d] + depthwise 7d causal kernel,
    then performing 2-layer cross-sectional self-attention across all valid coins on each day.
    """

    def __init__(self, n_channels: int, d_model: int = 32, heads: int = 4, layers: int = 2,
                 dropout: float = 0.25, horizon: int = HORIZON):
        super().__init__()
        self.n_channels = n_channels
        self.causal_conv = nn.Conv1d(n_channels, n_channels, kernel_size=7, groups=n_channels)
        # Summary channels: last, mean5, std5, mean21, std21, mean63, trend63, conv7 = 8 * C
        in_dim = 8 * n_channels
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout) for _ in range(layers)])
        self.gate = nn.Linear(2 * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C], mask: [B, N]
        b, n, seq_l, c = x.shape
        x_last = x[:, :, -1, :]
        w5 = x[:, :, -5:, :]
        w21 = x[:, :, -21:, :]
        m5 = w5.mean(dim=2)
        s5 = torch.sqrt(w5.var(dim=2, unbiased=False) + 1e-6)
        m21 = w21.mean(dim=2)
        s21 = torch.sqrt(w21.var(dim=2, unbiased=False) + 1e-6)
        m63 = x.mean(dim=2)
        trend63 = m5 - x[:, :, :15, :].mean(dim=2)
        conv_in = x[:, :, -7:, :].reshape(b * n, 7, c).transpose(1, 2)
        conv_feat = self.causal_conv(conv_in).squeeze(-1).reshape(b, n, c)

        summary = torch.cat([x_last, m5, s5, m21, s21, m63, trend63, conv_feat], dim=-1)
        h0 = self.in_proj(self.in_norm(summary))
        h = h0
        for blk in self.blocks:
            h = blk(h, mask)
        g = torch.sigmoid(self.gate(torch.cat([h0, h], dim=-1)))
        z = self.out_norm(g * h + (1.0 - g) * h0)
        return self.head(z)


class CausalSmoothITransformer(nn.Module):
    """Low-turnover cross-asset iTransformer driven by strictly causal EWMA filters.

    Replaces jittery single-day ``x_last`` raw emphasis with multi-halflife causal
    exponential moving averages (hl=3, 10, 25 days), EWMA momentum spreads, EWMA volatility,
    and depthwise 7d causal conv, eliminating high-turnover boundary whipsaws.
    """

    def __init__(self, n_channels: int, seq_len: int = 63, d_model: int = 32, heads: int = 4,
                 layers: int = 2, dropout: float = 0.30, horizon: int = HORIZON):
        super().__init__()
        self.n_channels = n_channels
        self.causal_conv = nn.Conv1d(n_channels, n_channels, kernel_size=7, groups=n_channels)
        kernels = []
        for hl in (3.0, 10.0, 25.0):
            lam = math.exp(-math.log(2.0) / hl)
            w = np.array([lam ** (seq_len - 1 - t) for t in range(seq_len)], dtype=np.float32)
            w /= w.sum()
            kernels.append(w)
        self.register_buffer('ew_k', torch.as_tensor(np.stack(kernels, axis=0)))  # [3, L]
        # 7 summaries: ew3, ew10, ew25, ew3-ew10, ew10-ew25, ew_vol10, conv7
        in_dim = 7 * n_channels
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout) for _ in range(layers)])
        self.gate = nn.Linear(2 * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C]
        b, n, _, c = x.shape
        k = self.ew_k.to(dtype=x.dtype)  # [3, L]
        ew = torch.einsum('kl,bnlc->kbnc', k, x)
        ew3, ew10, ew25 = ew[0], ew[1], ew[2]
        diff_fast = ew3 - ew10
        diff_slow = ew10 - ew25
        var10 = torch.einsum('l,bnlc->bnc', k[1], (x - ew10.unsqueeze(2)) ** 2)
        sd10 = torch.sqrt(var10 + 1e-6)
        conv_in = x[:, :, -7:, :].reshape(b * n, 7, c).transpose(1, 2)
        conv_feat = self.causal_conv(conv_in).squeeze(-1).reshape(b, n, c)

        summary = torch.cat([ew3, ew10, ew25, diff_fast, diff_slow, sd10, conv_feat], dim=-1)
        h0 = self.in_proj(self.in_norm(summary))
        h = h0
        for blk in self.blocks:
            h = blk(h, mask)
        g = torch.sigmoid(self.gate(torch.cat([h0, h], dim=-1)))
        z = self.out_norm(g * h + (1.0 - g) * h0)
        return self.head(z)


# ---------------------------------------------------------------- Architecture 2: CrossSectionalGatedMLP
class CrossSectionalGatedMLP(nn.Module):
    """Fast regularized cross-sectional gated MLP with market-moment feature modulation."""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.30, horizon: int = HORIZON):
        super().__init__()
        self.ctx_gate = nn.Linear(2 * n_features, n_features)
        self.fc_in = nn.Sequential(
            nn.LayerNorm(n_features),
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F], mask: [B, N]
        mf = mask.float().unsqueeze(-1)
        denom = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (x * mf).sum(dim=1, keepdim=True) / denom
        var = (((x - mu) ** 2) * mf).sum(dim=1, keepdim=True) / denom
        sd = torch.sqrt(var.clamp(min=1e-8))
        ctx = torch.cat([mu.squeeze(1), sd.squeeze(1)], dim=-1)  # [B, 2F]
        scale = 2.0 * torch.sigmoid(self.ctx_gate(ctx)).unsqueeze(1)
        h = self.fc_in(x * scale)
        h = h + self.res(h)
        return self.head(h)


class CausalCrossTFT(nn.Module):
    """Bottleneck TFT backbone + zero-initialized residual cross-coin attention.

    Preserves TFT's low-turnover causal temporal inductive bias (BottleneckVSN + LSTM +
    TemporalDecoder) while allowing bounded cross-sectional interaction across valid assets.
    """

    def __init__(self, n_channels: int, d_model: int = 16, d_var: int = 8, heads: int = 4,
                 dropout: float = 0.25, horizon: int = HORIZON):
        super().__init__()
        self.d_model = d_model
        self.vsn = seq_models.BottleneckVariableSelection(n_channels, d_var, d_model, dropout)
        self.enc_lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.post_lstm = seq_models.GateAddNorm(d_model, d_model, dropout)
        self.cross_attn = CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout)
        self.cross_alpha = nn.Parameter(torch.zeros(1))
        self.enrich = seq_models.GRN(d_model, d_model, d_model, dropout)
        self.dec_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.05)
        self.decoder = seq_models.TemporalDecoder(d_model, heads, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C], mask: [B, N]
        b, n, seq_l, c = x.shape
        flat_x = x.reshape(b * n, seq_l, c)
        v, _ = self.vsn(flat_x)
        enc_seq, (hn, cn) = self.enc_lstm(v)
        enc = self.post_lstm(enc_seq, v)  # [B*N, L, D]

        last_h = enc[:, -1, :].reshape(b, n, self.d_model)
        cross_h = self.cross_attn(last_h, mask) - last_h
        ctx_h = (last_h + self.cross_alpha * cross_h).reshape(b * n, 1, self.d_model)

        enc_rich = self.enrich(enc + 0.5 * ctx_h)
        dec_in = self.dec_pos.expand(b * n, -1, -1)
        out = self.decoder(enc_rich, dec_in, (hn, cn))  # [B*N, H]
        return out.reshape(b, n, -1)


# ---------------------------------------------------------------- SOTA 2024-2026 Architectures (Gen 12 Benchmark)
class _BatchEnsembleLinear(nn.Module):
    """Parameter-efficient BatchEnsemble linear layer (Gorishniy et al., TabM, ICLR 2025)."""

    def __init__(self, d_in: int, d_out: int, k: int = 8):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, d_in) + 0.1 * torch.randn(k, d_in))
        self.s = nn.Parameter(torch.ones(k, d_out) + 0.1 * torch.randn(k, d_out))
        self.bias = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, K, d_in]
        h = x * self.r[None, None, :, :]
        y = F_.linear(h, self.weight)
        return y * self.s[None, None, :, :] + self.bias[None, None, :, :]


class CrossSectionalTabM(nn.Module):
    """TabM (ICLR 2025): Parameter-Efficient Multi-Head BatchEnsemble Tabular MLP.

    Runs K=8 parallel rank-1 adapted sub-models inside one shared MLP backbone and averages
    their predictions to slash seed variance & overfitting on low-SNR financial cross-sections.
    """

    def __init__(self, n_features: int, hidden: int = 48, k: int = 8, dropout: float = 0.25, horizon: int = HORIZON):
        super().__init__()
        self.k = k
        self.in_norm = nn.LayerNorm(n_features)
        self.fc1 = _BatchEnsembleLinear(n_features, hidden, k=k)
        self.n1 = nn.LayerNorm(hidden)
        self.fc2 = _BatchEnsembleLinear(hidden, hidden, k=k)
        self.n2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = _BatchEnsembleLinear(hidden, horizon, k=k)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F], mask: [B, N]
        x0 = self.in_norm(x).unsqueeze(2).expand(-1, -1, self.k, -1)  # [B, N, K, F]
        h = self.drop(F_.gelu(self.n1(self.fc1(x0))))
        h = h + self.drop(F_.gelu(self.n2(self.fc2(h))))
        preds_k = self.head(h)  # [B, N, K, H]
        return preds_k.mean(dim=2)


class MarketGuidedMASTER(nn.Module):
    """MASTER-Lite (Li et al., AAAI 2024): Market-Guided Stock Transformer.

    1) Strictly causal Market-Guided Feature Gating: global cross-sectional mean & dispersion
       vector m_t dynamically rescales input channels via temperature softmax gate g(m_t).
    2) Intra-Asset Causal Temporal Attention Pooling over recent lookback steps.
    3) Inter-Asset Cross-Sectional Multi-Head Attention capturing momentary cross-coin lead-lag.
    """

    def __init__(self, n_channels: int, d_model: int = 24, heads: int = 4, dropout: float = 0.25,
                 gate_temp: float = 2.0, horizon: int = HORIZON):
        super().__init__()
        self.n_channels = n_channels
        self.gate_temp = float(gate_temp)
        self.mkt_gate = nn.Sequential(
            nn.Linear(2 * n_channels, n_channels),
            nn.GELU(),
            nn.Linear(n_channels, n_channels),
        )
        self.in_proj = nn.Sequential(
            nn.LayerNorm(n_channels),
            nn.Linear(n_channels, d_model),
            nn.GELU(),
        )
        # Intra-asset causal temporal attention (last step queries past window)
        self.t_norm = nn.LayerNorm(d_model)
        self.t_q = nn.Linear(d_model, d_model)
        self.t_kv = nn.Linear(d_model, 2 * d_model)
        self.t_proj = nn.Linear(d_model, d_model)
        self.t_drop = nn.Dropout(dropout)
        # Inter-asset cross-sectional attention
        self.inter_attn = CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C], mask: [B, N]
        b, n, seq_l, c = x.shape
        x_last = x[:, :, -1, :]
        mf = mask.float().unsqueeze(-1)  # [B, N, 1]
        denom = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (x_last * mf).sum(dim=1, keepdim=True) / denom
        var = (((x_last - mu) ** 2) * mf).sum(dim=1, keepdim=True) / denom
        sd = torch.sqrt(var.clamp(min=1e-8))
        m_vec = torch.cat([mu.squeeze(1), sd.squeeze(1)], dim=-1)  # [B, 2C]
        # MASTER Market-Guided Feature Gate: sum(g) == C, mean(g) == 1.0
        g = c * torch.softmax(self.mkt_gate(m_vec) / self.gate_temp, dim=-1)  # [B, C]
        xg = x * g[:, None, None, :]

        # Intra-asset temporal encoding
        h_seq = self.in_proj(xg)  # [B, N, L, D]
        h_n = self.t_norm(h_seq)
        q = self.t_q(h_n[:, :, -1:, :])  # [B, N, 1, D]
        kv = self.t_kv(h_n).chunk(2, dim=-1)
        k_t, v_t = kv[0], kv[1]
        logits = (q @ k_t.transpose(-1, -2)) / math.sqrt(h_seq.shape[-1])  # [B, N, 1, L]
        w_t = self.t_drop(torch.softmax(logits, dim=-1))
        h_intra = h_seq[:, :, -1, :] + self.t_drop(self.t_proj((w_t @ v_t).squeeze(2)))  # [B, N, D]

        # Inter-asset cross-sectional attention
        h_inter = self.inter_attn(h_intra, mask)
        return self.head(self.out_norm(h_inter))


class CausalTimeMixer(nn.Module):
    """TimeMixer-Lite (Wang et al., ICLR 2024): Past-Decomposable Multi-Scale Mixing (PDM + FMM).

    Pure O(L) MLP/Linear multi-scale trend/seasonal decomposition across 3 causal temporal scales
    (fine 21d, medium 21d/3=7, coarse 63d/9=7) with bottom-up seasonal & top-down trend mixing.
    """

    def __init__(self, n_channels: int, seq_len: int = 63, d_model: int = 32, dropout: float = 0.25,
                 horizon: int = HORIZON):
        super().__init__()
        self.seq_len = seq_len
        self.n_channels = n_channels
        # Scale lengths: s0 (last 21d), s1 (63d pooled by 3 -> 21), s2 (63d pooled by 9 -> 7)
        self.l0 = min(21, seq_len)
        self.l1 = max(1, seq_len // 3)
        self.l2 = max(1, seq_len // 9)
        self.in_norm = nn.LayerNorm(n_channels)
        # Channel projections per scale
        self.proj0 = nn.Linear(n_channels, d_model)
        self.proj1 = nn.Linear(n_channels, d_model)
        self.proj2 = nn.Linear(n_channels, d_model)
        # Bottom-up seasonal mixing (s0->s1, s1->s2) & Top-down trend mixing (s2->s1, s1->s0)
        self.s0_to_s1 = nn.Linear(self.l0, self.l1)
        self.s1_to_s2 = nn.Linear(self.l1, self.l2)
        self.t2_to_t1 = nn.Linear(self.l2, self.l1)
        self.t1_to_t0 = nn.Linear(self.l1, self.l0)
        # Future-Multipredictor-Mixing (FMM) heads per scale
        self.fmm0 = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, horizon))
        self.fmm1 = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, horizon))
        self.fmm2 = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, horizon))
        self.tpool0 = nn.Linear(self.l0, 1)
        self.tpool1 = nn.Linear(self.l1, 1)
        self.tpool2 = nn.Linear(self.l2, 1)

    @staticmethod
    def _causal_decomp(z: torch.Tensor, k: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
        # z: [BN, D, L] -> strictly left-padded causal moving average (zero future leakage!)
        if z.shape[-1] < 2:
            return z, torch.zeros_like(z)
        k_eff = min(k, z.shape[-1])
        z_pad = F_.pad(z, (k_eff - 1, 0), mode='replicate')
        trend = F_.avg_pool1d(z_pad, kernel_size=k_eff, stride=1)
        return trend, z - trend

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C]
        b, n, seq_l, c = x.shape
        xn = self.in_norm(x).reshape(b * n, seq_l, c)
        # Build 3 causal scales aligned at the right end (most recent bar)
        x0 = xn[:, -self.l0:, :]  # [BN, L0, C]
        x_t = xn.transpose(1, 2)  # [BN, C, L]
        x1 = F_.avg_pool1d(x_t[:, :, -self.l1 * 3:], kernel_size=3, stride=3).transpose(1, 2)
        x2 = F_.avg_pool1d(x_t[:, :, -self.l2 * 9:], kernel_size=9, stride=9).transpose(1, 2)

        h0 = self.proj0(x0).transpose(1, 2)  # [BN, D, L0]
        h1 = self.proj1(x1).transpose(1, 2)  # [BN, D, L1]
        h2 = self.proj2(x2).transpose(1, 2)  # [BN, D, L2]

        t0, s0 = self._causal_decomp(h0, k=5)
        t1, s1 = self._causal_decomp(h1, k=5)
        t2, s2 = self._causal_decomp(h2, k=3)

        # Bottom-up seasonal mixing
        s1_m = s1 + F_.gelu(self.s0_to_s1(s0))
        s2_m = s2 + F_.gelu(self.s1_to_s2(s1_m))
        # Top-down trend mixing
        t1_m = t1 + F_.gelu(self.t2_to_t1(t2))
        t0_m = t0 + F_.gelu(self.t1_to_t0(t1_m))

        y0 = self.fmm0(self.tpool0(t0_m + s0).squeeze(-1))
        y1 = self.fmm1(self.tpool1(t1_m + s1_m).squeeze(-1))
        y2 = self.fmm2(self.tpool2(t2 + s2_m).squeeze(-1))
        return ((y0 + y1 + y2) / 3.0).reshape(b, n, -1)


class CausalCrossTimeMixer(nn.Module):
    """Gen 19 GPU Architecture: Multi-Scale Causal TimeMixer + Zero-Init Cross-Asset Attention.

    Combines TimeMixer's low-turnover 3-scale PDM decomposition (21d / 63d:3 / 63d:9) with a
    zero-initialized residual CrossCoinAttnBlock so optimization starts strictly from the strong
    TimeMixer anchor and adds cross-sectional relative-value interactions only when justified.
    Strictly causal along time (left-padded avg_pool1d) and permutation-equivariant across assets.
    """

    def __init__(self, n_channels: int, seq_len: int = 63, d_model: int = 32, heads: int = 4,
                 dropout: float = 0.25, horizon: int = HORIZON):
        super().__init__()
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.d_model = d_model
        self.l0 = min(21, seq_len)
        self.l1 = max(1, seq_len // 3)
        self.l2 = max(1, seq_len // 9)
        self.in_norm = nn.LayerNorm(n_channels)
        self.proj0 = nn.Linear(n_channels, d_model)
        self.proj1 = nn.Linear(n_channels, d_model)
        self.proj2 = nn.Linear(n_channels, d_model)
        self.s0_to_s1 = nn.Linear(self.l0, self.l1)
        self.s1_to_s2 = nn.Linear(self.l1, self.l2)
        self.t2_to_t1 = nn.Linear(self.l2, self.l1)
        self.t1_to_t0 = nn.Linear(self.l1, self.l0)
        self.tpool0 = nn.Linear(self.l0, 1)
        self.tpool1 = nn.Linear(self.l1, 1)
        self.tpool2 = nn.Linear(self.l2, 1)
        self.scale_gate = nn.Linear(d_model * 3, 3)
        self.cross_attn = CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout)
        self.cross_alpha = nn.Parameter(torch.zeros(1))
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, horizon))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C], mask: [B, N]
        b, n, seq_l, c = x.shape
        xn = self.in_norm(x).reshape(b * n, seq_l, c)
        x0 = xn[:, -self.l0:, :]
        x_t = xn.transpose(1, 2)
        x1 = F_.avg_pool1d(x_t[:, :, -self.l1 * 3:], kernel_size=3, stride=3).transpose(1, 2)
        x2 = F_.avg_pool1d(x_t[:, :, -self.l2 * 9:], kernel_size=9, stride=9).transpose(1, 2)

        h0 = self.proj0(x0).transpose(1, 2)
        h1 = self.proj1(x1).transpose(1, 2)
        h2 = self.proj2(x2).transpose(1, 2)

        t0, s0 = CausalTimeMixer._causal_decomp(h0, k=5)
        t1, s1 = CausalTimeMixer._causal_decomp(h1, k=5)
        t2, s2 = CausalTimeMixer._causal_decomp(h2, k=3)

        s1_m = s1 + F_.gelu(self.s0_to_s1(s0))
        s2_m = s2 + F_.gelu(self.s1_to_s2(s1_m))
        t1_m = t1 + F_.gelu(self.t2_to_t1(t2))
        t0_m = t0 + F_.gelu(self.t1_to_t0(t1_m))

        p0 = self.tpool0(t0_m + s0).squeeze(-1)  # [BN, D]
        p1 = self.tpool1(t1_m + s1_m).squeeze(-1)
        p2 = self.tpool2(t2 + s2_m).squeeze(-1)

        w = torch.softmax(self.scale_gate(torch.cat([p0, p1, p2], dim=-1)), dim=-1)
        h_asset = (w[:, 0:1] * p0 + w[:, 1:2] * p1 + w[:, 2:3] * p2).reshape(b, n, self.d_model)
        cross_delta = self.cross_attn(h_asset, mask) - h_asset
        h_final = self.final_norm(h_asset + torch.tanh(self.cross_alpha) * cross_delta)
        return self.head(h_final)


class CausalMambaStock(nn.Module):
    """MambaStock / StockMamba-Lite (2024-2026 SOTA): Selective State-Space Model (S6) for Crypto Ranking.

    Pure-PyTorch strictly causal input-dependent selective SSM scan:
      Delta_t = softplus(W_dt u_t),  A = -exp(A_log)
      h_t = exp(Delta_t * A) * h_{t-1} + Delta_t * B_t * u_t
      y_t = sum_s(C_t * h_t) + D * u_t
    Combined with depthwise causal Conv1d (k=4) and SiLU gating branch.
    """

    def __init__(self, n_channels: int, d_model: int = 24, d_state: int = 8, dropout: float = 0.25,
                 horizon: int = HORIZON):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_norm = nn.LayerNorm(n_channels)
        self.in_proj = nn.Linear(n_channels, 2 * d_model)  # (u, z) gated branches
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        # HiPPO-inspired log-spaced decay rates
        a_init = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).expand(d_model, -1).clone()
        self.A_log = nn.Parameter(a_init)
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C]
        b, n, seq_l, c = x.shape
        bn = b * n
        xn = self.in_norm(x).reshape(bn, seq_l, c)
        uz = self.in_proj(xn)
        u, z = uz.chunk(2, dim=-1)  # [BN, L, D]
        # Strictly causal left-padded Conv1d
        u_c = self.conv1d(F_.pad(u.transpose(1, 2), (3, 0))).transpose(1, 2)
        u_c = F_.silu(u_c)

        dt = F_.softplus(self.dt_proj(u_c)).clamp(min=1e-4, max=2.0)  # [BN, L, D]
        B_t = self.B_proj(u_c)  # [BN, L, S]
        C_t = self.C_proj(u_c)  # [BN, L, S]
        A = -torch.exp(self.A_log).clamp(max=20.0)  # [D, S]

        # Exact vectorized parallel S6 scan (mathematically identical to sequential recurrence, ~10x faster on CPU):
        # h_{L-1} = sum_{t=0}^{L-1} exp(sum_{s=t+1}^{L-1} dt_s * A) * (dt_t * u_t * B_t)
        log_a = dt.unsqueeze(-1) * A[None, None, :, :]  # [BN, L, D, S] <= 0
        # Suffix cumulative sum strictly after t: suffix[t] = sum_{s=t+1}^{L-1} log_a[s]
        rev_cs = torch.cumsum(torch.flip(log_a, dims=[1]), dim=1)
        suffix_incl = torch.flip(rev_cs, dims=[1])
        suffix_excl = suffix_incl - log_a  # [BN, L, D, S], strictly <= 0
        decay_to_end = torch.exp(suffix_excl.clamp(min=-30.0))
        inp = (dt * u_c).unsqueeze(-1) * B_t.unsqueeze(2)  # [BN, L, D, S]
        h = (decay_to_end * inp).sum(dim=1)  # [BN, D, S]
        # Read out final causal hidden state gated by SiLU(z_last)
        y_last = (h * C_t[:, -1, :].unsqueeze(1)).sum(dim=-1) + self.D_skip * u_c[:, -1, :]
        y_gated = y_last * F_.silu(z[:, -1, :])
        out = self.out_proj(y_gated)
        return self.head(out).reshape(b, n, -1)


class CausalSmoothCrossMamba(nn.Module):
    """Gen 13: Low-turnover Selective SSM (S6) + zero-initialized residual cross-asset attention.

    Extends CausalMambaStock with multi-halflife causal EWMA channels (F24_sm72) and a
    zero-initialized residual CrossCoinAttnBlock gated by tanh(cross_alpha), preserving
    orthogonal SSM temporal dynamics while injecting cross-sectional ranking context.
    """

    def __init__(self, n_channels: int, d_model: int = 24, d_state: int = 8, heads: int = 4,
                 dropout: float = 0.25, horizon: int = HORIZON):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_norm = nn.LayerNorm(n_channels)
        self.in_proj = nn.Linear(n_channels, 2 * d_model)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        a_init = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).expand(d_model, -1).clone()
        self.A_log = nn.Parameter(a_init)
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.cross_attn = CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout)
        self.cross_alpha = nn.Parameter(torch.zeros(1))
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, C], mask: [B, N]
        b, n, seq_l, c = x.shape
        bn = b * n
        xn = self.in_norm(x).reshape(bn, seq_l, c)
        uz = self.in_proj(xn)
        u, z = uz.chunk(2, dim=-1)
        u_c = F_.silu(self.conv1d(F_.pad(u.transpose(1, 2), (3, 0))).transpose(1, 2))

        dt = F_.softplus(self.dt_proj(u_c)).clamp(min=1e-4, max=2.0)
        B_t = self.B_proj(u_c)
        C_t = self.C_proj(u_c)
        A = -torch.exp(self.A_log).clamp(max=20.0)

        log_a = dt.unsqueeze(-1) * A[None, None, :, :]
        rev_cs = torch.cumsum(torch.flip(log_a, dims=[1]), dim=1)
        suffix_incl = torch.flip(rev_cs, dims=[1])
        suffix_excl = suffix_incl - log_a
        decay_to_end = torch.exp(suffix_excl.clamp(min=-30.0))
        inp = (dt * u_c).unsqueeze(-1) * B_t.unsqueeze(2)
        h = (decay_to_end * inp).sum(dim=1)

        y_last = (h * C_t[:, -1, :].unsqueeze(1)).sum(dim=-1) + self.D_skip * u_c[:, -1, :]
        y_gated = y_last * F_.silu(z[:, -1, :])
        h_coin = self.out_proj(y_gated).reshape(b, n, self.d_model)

        cross_delta = self.cross_attn(h_coin, mask) - h_coin
        h_final = self.final_norm(h_coin + torch.tanh(self.cross_alpha) * cross_delta)
        return self.head(h_final)


# ---------------------------------------------------------------- Shared Chronological Grid Trainer
def _prepare_grid_block(raw_grid_x: np.ndarray | None, seq_source_f: np.ndarray | None, seq_len: int,
                        mask: np.ndarray, yz: np.ndarray, targets: np.ndarray, context: int | None,
                        *, horizon_gamma: float, device: torch.device,
                        exec_mask: np.ndarray | None = None) -> dict:
    rows = np.r_[context, targets] if context is not None else targets
    offset = int(context is not None)
    if seq_source_f is not None:
        x_np = sequences(seq_source_f, rows, seq_len)
    else:
        x_np = raw_grid_x[rows]
    x_t = torch.as_tensor(np.ascontiguousarray(x_np), dtype=torch.float32, device=device)
    m_rows = torch.as_tensor(np.ascontiguousarray(mask[rows]), dtype=torch.bool, device=device)

    y_np = np.asarray(yz[targets], dtype=np.float32)
    y_t = torch.as_tensor(np.nan_to_num(y_np), dtype=torch.float32, device=device)
    ok_t = torch.as_tensor(np.isfinite(y_np) & mask[targets, :, None], dtype=torch.bool, device=device)

    hw = _horizon_weights(horizon_gamma, device=device, dtype=torch.float32)
    valid_7 = mask[targets] & np.isfinite(y_np).all(axis=2)
    clean_y = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)
    if hw is not None:
        hw_np = hw.detach().cpu().numpy()
        raw_sums = (clean_y * hw_np[None, None, :]).sum(axis=2)
    else:
        raw_sums = clean_y.sum(axis=2)
    sums = np.where(valid_7, raw_sums, 0.0)
    bins = np.nan_to_num(xs_bins(sums, valid_7))

    blk = {
        'x': x_t,
        'm': m_rows,
        'y': y_t,
        'ok': ok_t,
        'offset': offset,
        'h_weights': hw,
        'bins': torch.as_tensor(bins, dtype=torch.float32, device=device),
        'valid': torch.as_tensor(valid_7, dtype=torch.bool, device=device),
    }
    if exec_mask is not None:
        joint_e = mask & np.asarray(exec_mask, dtype=bool)
        ev_7 = joint_e[targets] & np.isfinite(y_np).all(axis=2)
        ebins = np.nan_to_num(xs_bins(np.where(ev_7, raw_sums, 0.0), ev_7))
        blk['em'] = torch.as_tensor(np.ascontiguousarray(joint_e[rows]), dtype=torch.bool, device=device)
        blk['ebins'] = torch.as_tensor(ebins, dtype=torch.float32, device=device)
        blk['evalid'] = torch.as_tensor(ev_7, dtype=torch.bool, device=device)
    return blk


def _grid_block_loss(model: nn.Module, blk: dict, *, rank_weight: float = 0.2,
                     cost_weight: float = 100.0, exec_loss_weight: float = 0.0,
                     smooth_weight: float = 0.0) -> tuple[torch.Tensor, ...]:
    pred = model(blk['x'], blk['m'])  # [R, N, H]
    off = blk['offset']
    p_tgt = pred[off:]
    diff = torch.where(blk['ok'], p_tgt - blk['y'], torch.zeros_like(p_tgt))
    mse = (diff * diff).sum() / blk['ok'].float().sum().clamp(min=1.0)
    hw = blk['h_weights']
    score = (pred * hw.to(dtype=pred.dtype)).sum(dim=-1) if hw is not None else pred.sum(dim=-1)
    weights = portfolio_weights(score, blk['m'])
    prev = weights[:-1] if off else torch.cat([torch.zeros_like(weights[:1]), weights[:-1]], dim=0)
    dw = weights[off:] - prev
    cost = COST_RATE * dw.abs().sum(dim=1).mean()
    rank = listnet_loss(score[off:], blk['bins'], blk['valid'])
    if 'em' in blk and exec_loss_weight > 0.0:
        ew = portfolio_weights(score, blk['em'])
        eprev = ew[:-1] if off else torch.cat([torch.zeros_like(ew[:1]), ew[:-1]], dim=0)
        edw = ew[off:] - eprev
        ecost = COST_RATE * edw.abs().sum(dim=1).mean()
        erank = listnet_loss(score[off:], blk['ebins'], blk['evalid'])
        we = float(exec_loss_weight)
        cost = (1.0 - we) * cost + we * ecost
        rank = (1.0 - we) * rank + we * erank
    l2_smooth = (dw * dw).sum(dim=1).mean() if smooth_weight > 0.0 else score.sum() * 0.0
    loss = mse + rank_weight * rank + cost_weight * cost + float(smooth_weight) * l2_smooth
    return loss, mse, rank, cost


def causal_ewma_3d(arr: np.ndarray, halflife: float) -> np.ndarray:
    """Strictly causal temporal EWMA along axis 0 of [T, N, F] array (prefix-invariant)."""
    a = np.asarray(arr, dtype=np.float32)
    lam = float(math.exp(-math.log(2.0) / float(halflife)))
    out = np.empty_like(a, dtype=np.float32)
    out[0] = a[0]
    for t in range(1, a.shape[0]):
        out[t] = (1.0 - lam) * a[t] + lam * out[t - 1]
    return out


def _build_grid_inputs(cache: dict, is_sequence: bool, feature_key: str) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    if is_sequence:
        if feature_key == 'F24_sm72':
            f24 = np.nan_to_num(np.asarray(cache['F24_v2'], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            seq_f = np.clip(
                np.concatenate([f24, causal_ewma_3d(f24, 3.0), causal_ewma_3d(f24, 10.0)], axis=2),
                -4.0, 4.0,
            ).astype(np.float32)
            return None, seq_f, seq_f.shape[2]
        seq_f = np.asarray(cache[feature_key], dtype=np.float32)
        return None, seq_f, seq_f.shape[2]
    if feature_key == 'X48':
        x38 = np.asarray(cache['X38'], dtype=np.float32)
        x10 = np.asarray(cache['F24_v2'][:, :, 14:24], dtype=np.float32)
        grid_x = np.nan_to_num(np.concatenate([x38, x10], axis=2), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    elif feature_key == 'X_sm72':
        x38 = np.asarray(cache['X38'], dtype=np.float32)
        x10 = np.asarray(cache['F24_v2'][:, :, 14:24], dtype=np.float32)
        x48 = np.nan_to_num(np.concatenate([x38, x10], axis=2), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        f24 = np.nan_to_num(np.asarray(cache['F24_v2'], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        grid_x = np.clip(np.concatenate([causal_ewma_3d(x48, 3.0), causal_ewma_3d(f24, 14.0)], axis=2), -3.0, 3.0).astype(np.float32)
    else:
        grid_x = np.nan_to_num(np.asarray(cache[feature_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return grid_x, None, grid_x.shape[2]


def train_grid_walkforward(model_factory, cache: dict, *, is_sequence: bool, feature_key: str = 'F24_v2',
                           seq_len: int = 63, lr: float = 1e-3, weight_decay: float = 1e-3,
                           max_epochs: int = 35, rank_weight: float = 0.2, cost_weight: float = 100.0,
                           horizon_gamma: float = 0.80, preferred_device: str = 'auto',
                           early_stop: str = 'loss', exec_loss_weight: float = 0.0,
                           smooth_weight: float = 0.0, save_dir: Path | None = None,
                           force_retrain: bool = False, verbose: bool = True) -> dict:
    """Train all 18 (6 refits x 3 seeds) walk-forward jobs with atomic per-job resume support."""
    device = _select_device(preferred_device)
    ts = cache['timestamps']
    mask = np.asarray(cache['mask'], dtype=bool)
    exec_mask = np.asarray(cache['exec_mask'], dtype=bool) if exec_loss_weight > 0.0 else None
    yz = np.asarray(cache['Yz'], dtype=np.float32)
    grid_x, seq_f, n_feat = _build_grid_inputs(cache, is_sequence, feature_key)

    adjacent = _daily_adjacency(len(ts), ts)
    t_days, n_coins = mask.shape
    seed_paths = np.full((len(SEEDS), t_days, n_coins, HORIZON), np.nan, dtype=np.float32)
    seed_scores_eq = np.full((len(SEEDS), t_days, n_coins), np.nan, dtype=float)
    seed_scores_gam = np.full((len(SEEDS), t_days, n_coins), np.nan, dtype=float)
    meta_jobs = []
    t0 = time.perf_counter()

    w_gam = np.power(float(horizon_gamma), np.arange(HORIZON, dtype=np.float64))
    w_gam = w_gam * (HORIZON / w_gam.sum())
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for refit in REFITS:
        tr, va, pred = refit_split_rows(cache, refit)
        tr_blks = None
        va_blks = None
        resumed_cnt = 0
        for s_idx, seed in enumerate(SEEDS):
            ckpt_dir = (save_dir / refit / f'seed_{seed}') if save_dir is not None else None
            ckpt_pt = (ckpt_dir / 'state_dict.pt') if ckpt_dir is not None else None
            ckpt_done = (ckpt_dir / 'done.json') if ckpt_dir is not None else None

            if (not force_retrain) and (ckpt_done is not None) and ckpt_done.is_file() and ckpt_pt.is_file():
                model = model_factory(n_feat)
                model.load_state_dict(torch.load(ckpt_pt, map_location='cpu', weights_only=True), strict=True)
                model.eval()
                job_meta = json.loads(ckpt_done.read_text(encoding='utf-8'))
                resumed_cnt += 1
            else:
                if tr_blks is None:
                    tr_blks = [_prepare_grid_block(grid_x, seq_f, seq_len, mask, yz, t, c,
                                                   horizon_gamma=horizon_gamma, device=device, exec_mask=exec_mask)
                               for t, c in _blocks(tr, adjacent, BATCH_DAYS)]
                    va_blks = [_prepare_grid_block(grid_x, seq_f, seq_len, mask, yz, t, c,
                                                   horizon_gamma=horizon_gamma, device=device, exec_mask=exec_mask)
                               for t, c in _blocks(va, adjacent, BATCH_DAYS)]
                torch.manual_seed(seed)
                if device.type == 'cuda':
                    torch.cuda.manual_seed_all(seed)
                elif device.type == 'mps':
                    torch.mps.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = model_factory(n_feat).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)
                best, best_score, best_ep, bad = copy.deepcopy(model.state_dict()), np.inf, 0, 0
                epochs_ran = 0
                for ep in range(1, max_epochs + 1):
                    epochs_ran = ep
                    model.train()
                    for idx_b in rng.permutation(len(tr_blks)):
                        blk = tr_blks[idx_b]
                        opt.zero_grad()
                        loss, _, _, _ = _grid_block_loss(
                            model, blk, rank_weight=rank_weight, cost_weight=cost_weight,
                            exec_loss_weight=exec_loss_weight, smooth_weight=smooth_weight,
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                        opt.step()
                    sched.step()
                    model.eval()
                    tot_t = torch.zeros(4, dtype=torch.float64, device=device)
                    days = 0
                    with torch.no_grad():
                        for blk in va_blks:
                            ls = _grid_block_loss(
                                model, blk, rank_weight=rank_weight, cost_weight=cost_weight,
                                exec_loss_weight=exec_loss_weight, smooth_weight=smooth_weight,
                            )
                            n_d = int(blk['valid'].shape[0])
                            tot_t += torch.stack([v.detach().to(dtype=torch.float64) for v in ls]) * n_d
                            days += n_d
                    vm = (tot_t / max(days, 1)).cpu().numpy()
                    es = (rank_weight * vm[2] + cost_weight * vm[3]) if early_stop == 'rank_cost' else vm[0]
                    if es < best_score - 1e-6:
                        best, best_score, best_ep, bad = copy.deepcopy(model.state_dict()), float(es), ep, 0
                    else:
                        bad += 1
                        if bad >= PATIENCE:
                            break
                model.load_state_dict(best)
                model.to('cpu')
                model.eval()
                job_meta = {
                    'refit': refit, 'seed': seed, 'best_epoch': best_ep,
                    'epochs_ran': epochs_ran, 'best_val': round(float(best_score), 6),
                    'device': device.type,
                }
                if ckpt_dir is not None:
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    tmp_pt = ckpt_dir / '.state_dict.pt.tmp'
                    torch.save(model.state_dict(), tmp_pt)
                    os.replace(tmp_pt, ckpt_pt)
                    atomic_json_write(ckpt_done, job_meta)

            with torch.no_grad():
                for i in range(0, len(pred), 64):
                    pr_rows = pred[i:i + 64]
                    if is_sequence:
                        px = torch.as_tensor(np.ascontiguousarray(sequences(seq_f, pr_rows, seq_len)), dtype=torch.float32)
                    else:
                        px = torch.as_tensor(np.ascontiguousarray(grid_x[pr_rows]), dtype=torch.float32)
                    pm = torch.as_tensor(np.ascontiguousarray(mask[pr_rows]), dtype=torch.bool)
                    out_p = model(px, pm).numpy().astype(np.float32)
                    valid_m = mask[pr_rows]
                    out_p = np.where(valid_m[:, :, None], out_p, np.nan)
                    seed_paths[s_idx, pr_rows] = out_p
                    seed_scores_eq[s_idx, pr_rows] = np.where(valid_m, out_p.sum(axis=-1), np.nan)
                    seed_scores_gam[s_idx, pr_rows] = np.where(valid_m, np.tensordot(out_p, w_gam, axes=([2], [0])), np.nan)
            meta_jobs.append(job_meta)
        if verbose:
            elapsed = time.perf_counter() - t0
            tag = f'resumed={resumed_cnt}/3' if resumed_cnt else device.type
            print(f'  finished refit={refit} elapsed={elapsed:.1f}s ({tag})', flush=True)

    ens_eq = ensemble_scores([seed_scores_eq[s] for s in range(len(SEEDS))])
    ens_gam = ensemble_scores([seed_scores_gam[s] for s in range(len(SEEDS))])
    res = {
        'seed_paths': seed_paths,
        'scores_eq': ens_eq,
        'scores_gamma': ens_gam,
        'jobs': meta_jobs,
        'seconds': round(time.perf_counter() - t0, 2),
        'device': device.type,
    }
    if save_dir is not None:
        np.savez_compressed(save_dir / 'seed_paths.npz', seed_paths=seed_paths)
        (save_dir / 'jobs_meta.json').write_text(json.dumps(meta_jobs, indent=2), encoding='utf-8')
    return res


def causal_walkforward_ridge_panel(cache: dict, *, feature_key: str = 'X_sm72',
                                   alpha: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic zero-seed causal walk-forward ridge regression over 7d path targets."""
    import institutional_execution as ie

    mask = np.asarray(cache['mask'], dtype=bool)
    yz = np.asarray(cache['Yz'], dtype=np.float64)
    grid_x, _, n_feat = _build_grid_inputs(cache, is_sequence=False, feature_key=feature_key)
    t_days, n_coins = mask.shape
    paths = np.full((t_days, n_coins, HORIZON), np.nan, dtype=np.float32)

    reg = float(alpha) * np.eye(n_feat + 1, dtype=np.float64)
    reg[-1, -1] = 0.0  # Do not shrink intercept

    for refit in REFITS:
        tr, va, pred = refit_split_rows(cache, refit)
        train_rows = np.r_[tr, va]
        tr_valid = mask[train_rows] & np.isfinite(yz[train_rows]).all(axis=2)
        x_tr = np.asarray(grid_x[train_rows][tr_valid], dtype=np.float64)
        y_tr = np.asarray(yz[train_rows][tr_valid], dtype=np.float64)
        if len(x_tr) < n_feat + 5:
            continue
        x_aug = np.column_stack([x_tr, np.ones(len(x_tr), dtype=np.float64)])
        coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_tr)  # [P+1, 7]

        p_valid = mask[pred]
        x_pr = np.asarray(grid_x[pred], dtype=np.float64)
        pred_7 = x_pr @ coef[:-1] + coef[-1]
        paths[pred] = np.where(p_valid[:, :, None], pred_7.astype(np.float32), np.nan)

    s_g10 = _zscore_2d(ie.horizon_weighted_scores(paths, gamma=1.0), mask)
    s_g08 = _zscore_2d(ie.horizon_weighted_scores(paths, gamma=0.80), mask)
    return s_g10, s_g08


def causal_settled_invvol_weights(
    score_panels: dict[str, np.ndarray],
    cache: dict,
    *,
    prior_weights: dict[str, float],
    halflife: float = 60.0,
    prior_mix: float = 0.35,
    min_settled: int = 60,
    top_k: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """Causal settled portfolio-space inverse-vol + positive-skill weighting (Gen 16 Branch 2).

    At each decision day ``t`` (``ts[t]``), updates EWMA realized net 1d L/S returns and
    second moments of each architecture strictly from settled days ``u`` where
    ``label_end1[u] <= ts[t]`` on Tier-1 ``exec_mask``. Assigns dynamic share proportional
    to ``max(sharpe_k, 0) / vol_k`` blended with ``prior_weights`` via ``prior_mix``.
    """
    names = list(score_panels.keys())
    k_cnt = len(names)
    mask = np.asarray(cache['mask'], dtype=bool)
    exec_mask = np.asarray(cache['exec_mask'], dtype=bool)
    ts_ns = np.asarray(cache['timestamps_ns'], dtype=np.int64)
    end1_ns = np.asarray(cache['label_end1_ns'], dtype=np.int64)
    fwd1 = np.asarray(cache['fwd1'], dtype=float)
    cost = np.asarray(cache['cost'], dtype=float)
    T, N = mask.shape

    prior = np.array([max(float(prior_weights.get(nm, 0.0)), 0.0) for nm in names], dtype=float)
    prior = prior / prior.sum() if prior.sum() > 0 else np.full(k_cnt, 1.0 / k_cnt)

    # Precompute daily realized 1d L/S net returns per candidate (consumed ONLY after label_end1 <= ts[t]).
    z_mats = np.stack([_zscore_2d(np.asarray(score_panels[nm], dtype=float), mask) for nm in names], axis=0)
    ls_ret1 = np.full((k_cnt, T), np.nan, dtype=float)
    for m_i in range(k_cnt):
        prev_w = np.zeros(N, dtype=float)
        for u in range(T):
            ok = exec_mask[u] & np.isfinite(z_mats[m_i, u])
            if ok.sum() >= max(6, 2 * top_k):
                vals = z_mats[m_i, u, ok]
                c = vals - vals.mean()
                denom = float(np.abs(c).sum())
                w = np.zeros(N, dtype=float)
                if denom > 1e-12:
                    w[ok] = c / denom
                if np.isfinite(fwd1[u, ok]).any():
                    r_vec = np.nan_to_num(fwd1[u, ok], nan=0.0)
                    c_vec = np.nan_to_num(cost[u], nan=0.0009)
                    ls_ret1[m_i, u] = float(np.nansum(w[ok] * r_vec)) - float(np.sum(np.abs(w - prev_w) * c_vec))
                prev_w = w

    decay = math.exp(-math.log(2.0) / float(halflife))
    ew_ret = np.zeros(k_cnt, dtype=float)
    ew_ret2 = np.full(k_cnt, 1e-4, dtype=float)
    ew_cnt = np.zeros(k_cnt, dtype=float)
    weights_hist = np.broadcast_to(prior, (T, k_cnt)).copy()

    ptr = 0
    for t in range(T):
        cur_ns = int(ts_ns[t])
        while ptr < t and end1_ns[ptr] > 0 and end1_ns[ptr] <= cur_ns:
            for m_i in range(k_cnt):
                r = ls_ret1[m_i, ptr]
                if np.isfinite(r):
                    ew_ret[m_i] = decay * ew_ret[m_i] + (1.0 - decay) * r
                    ew_ret2[m_i] = decay * ew_ret2[m_i] + (1.0 - decay) * (r * r)
                    ew_cnt[m_i] += 1.0
            ptr += 1

        if np.min(ew_cnt) >= min_settled:
            var = np.maximum(ew_ret2 - ew_ret * ew_ret, 1e-8)
            vol = np.sqrt(var)
            sr_pos = np.maximum(ew_ret / np.maximum(vol, 1e-4), 0.0)
            raw = sr_pos / np.maximum(vol, 1e-4)
            if float(raw.sum()) > 1e-12:
                dyn = raw / float(raw.sum())
            else:
                # Fallback to pure inverse-vol if all trailing sharpes are <= 0
                iv = 1.0 / np.maximum(vol, 1e-4)
                dyn = iv / float(iv.sum())
            weights_hist[t] = (1.0 - float(prior_mix)) * dyn + float(prior_mix) * prior
        else:
            weights_hist[t] = prior
    return weights_hist, names


def predict_grid_from_checkpoints(save_dir: Path, model_factory, cache: dict, *, is_sequence: bool,
                                  feature_key: str = 'F24_v2', seq_len: int = 63,
                                  rows_subset: np.ndarray | None = None,
                                  refit: str = REFITS[-1]) -> np.ndarray:
    """Zero-training forward inference from saved refit checkpoints on causal cache arrays."""
    grid_x, seq_f, n_feat = _build_grid_inputs(cache, is_sequence, feature_key)
    mask = np.asarray(cache['mask'], dtype=bool)
    rows = np.arange(mask.shape[0]) if rows_subset is None else np.asarray(rows_subset, dtype=int)
    seed_paths = np.full((len(SEEDS), len(rows), mask.shape[1], HORIZON), np.nan, dtype=np.float32)
    for s_idx, seed in enumerate(SEEDS):
        ckpt = Path(save_dir) / refit / f'seed_{seed}/state_dict.pt'
        model = model_factory(n_feat)
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        model.eval()
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                pr_rows = rows[i:i + 64]
                if is_sequence:
                    px = torch.as_tensor(np.ascontiguousarray(sequences(seq_f, pr_rows, seq_len)), dtype=torch.float32)
                else:
                    px = torch.as_tensor(np.ascontiguousarray(grid_x[pr_rows]), dtype=torch.float32)
                pm = torch.as_tensor(np.ascontiguousarray(mask[pr_rows]), dtype=torch.bool)
                out_p = model(px, pm).numpy().astype(np.float32)
                seed_paths[s_idx, i:i + 64] = np.where(mask[pr_rows][:, :, None], out_p, np.nan)
    return seed_paths


# ---------------------------------------------------------------- Algorithmic RSI #1: CausalOnlineMetaEnsembler
def _zscore_2d(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(scores, np.nan, dtype=float)
    for t in range(scores.shape[0]):
        ok = mask[t] & np.isfinite(scores[t])
        if ok.sum() < 2:
            continue
        v = scores[t, ok].astype(float)
        sd = float(v.std())
        out[t, ok] = np.clip((v - v.mean()) / sd, -3.0, 3.0) if sd > 1e-12 else 0.0
    return out


def causal_daily_score_ema(scores: np.ndarray, mask: np.ndarray, timestamps, alpha: float) -> np.ndarray:
    """Strictly causal daily exponential smoothing across cross-sectionally z-scored predictions."""
    z = _zscore_2d(np.asarray(scores, dtype=float), mask)
    if float(alpha) >= 0.9999:
        return z
    T, N = z.shape
    out = np.full_like(z, np.nan, dtype=float)
    st = np.zeros(N, dtype=float)
    has = np.zeros(N, dtype=bool)
    last_bar = None
    for t in range(T):
        if str(timestamps[t])[11:13] == '00' or last_bar is None:
            ok = mask[t] & np.isfinite(z[t])
            new_ok = ok & (~has)
            cont_ok = ok & has
            st[new_ok] = z[t, new_ok]
            st[cont_ok] = float(alpha) * z[t, cont_ok] + (1.0 - float(alpha)) * st[cont_ok]
            has |= ok
            last_bar = st.copy()
        out[t] = np.where(mask[t] & has, last_bar, np.nan)
    return _zscore_2d(out, mask)


def causal_online_meta_ensemble(
    score_dict: dict[str, np.ndarray],
    cache: dict,
    *,
    halflife: float = 45.0,
    temperature: float = 3.0,
    prior_mix: float = 0.25,
    min_settled: int = 90,
    cost_penalty: float = 1.0,
    use_exec_mask_eval: bool = True,
    eval_mode: str = 'zscore',
    top_k: int = 3,
    anchor_name: str | None = None,
    anchor_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Strictly causal online skill-weighted meta-ensembler across diverse base models.

    At decision day ``t`` (timestamp ``ts[t]``), updates EWMA realized skill ONLY from past
    observations ``u`` whose realized label timestamp strictly settled before or at ``ts[t]``:
      - 1d L/S net return: ``label_end1[u] <= ts[t]`` (supporting 'zscore', 'topk', or 'hybrid')
      - 7d Rank-IC:        ``label_end7[u] <= ts[t]``
    Thus modifying any future price/return after ``ts[t]`` leaves ``weights[t]`` and
    ``blended[t]`` bit-exact.
    """
    names = list(score_dict.keys())
    k = len(names)
    mask = np.asarray(cache['mask'], dtype=bool)
    eval_mask = np.asarray(cache['exec_mask'] if use_exec_mask_eval else cache['mask'], dtype=bool)
    ts_ns = np.asarray(cache['timestamps_ns'], dtype=np.int64)
    end1_ns = np.asarray(cache['label_end1_ns'], dtype=np.int64)
    end7_ns = np.asarray(cache['label_end7_ns'], dtype=np.int64)
    fwd1 = np.asarray(cache['fwd1'], dtype=float)
    fwd7 = np.asarray(cache['fwd7'], dtype=float)
    cost = np.asarray(cache['cost'], dtype=float)

    T, N = mask.shape
    z_mats = np.stack([_zscore_2d(np.asarray(score_dict[nm], dtype=float), mask) for nm in names], axis=0)  # [K, T, N]

    def _day_weights(s_row: np.ndarray, ok_row: np.ndarray, mode: str) -> np.ndarray:
        w = np.zeros(N, dtype=float)
        idx = np.flatnonzero(ok_row)
        if len(idx) < max(6, 2 * top_k):
            return w
        vals = s_row[idx]
        if mode == 'topk':
            order = np.argsort(vals, kind='stable')
            w[idx[order[-top_k:]]] = 0.5 / top_k
            w[idx[order[:top_k]]] = -0.5 / top_k
        elif mode == 'zscore':
            c = vals - vals.mean()
            denom = float(np.abs(c).sum())
            if denom > 1e-12:
                w[idx] = c / denom
        else:
            raise ValueError(f'Unknown eval_mode: {mode}')
        return w

    # Precompute daily realized 1d L/S returns & 7d rank ICs per model (used ONLY after their end timestamp passes!).
    ls_ret1 = np.full((k, T), np.nan, dtype=float)
    ic7_arr = np.full((k, T), np.nan, dtype=float)
    for m_i in range(k):
        prev_z = np.zeros(N, dtype=float)
        prev_t = np.zeros(N, dtype=float)
        for u in range(T):
            ok = eval_mask[u] & np.isfinite(z_mats[m_i, u])
            if ok.sum() >= max(6, 2 * top_k):
                wz = _day_weights(z_mats[m_i, u], ok, 'zscore')
                wt = _day_weights(z_mats[m_i, u], ok, 'topk')
                if np.isfinite(fwd1[u, ok]).any():
                    r_vec = np.nan_to_num(fwd1[u, ok], nan=0.0)
                    c_vec = np.nan_to_num(cost[u], nan=0.0009)
                    rz = float(np.nansum(wz[ok] * r_vec)) - float(np.sum(np.abs(wz - prev_z) * c_vec) * cost_penalty)
                    rt = float(np.nansum(wt[ok] * r_vec)) - float(np.sum(np.abs(wt - prev_t) * c_vec) * cost_penalty)
                    if eval_mode == 'zscore':
                        ls_ret1[m_i, u] = rz
                    elif eval_mode == 'topk':
                        ls_ret1[m_i, u] = rt
                    elif eval_mode == 'hybrid':
                        ls_ret1[m_i, u] = 0.5 * rz + 0.5 * rt
                    else:
                        raise ValueError(f'Unknown eval_mode: {eval_mode}')
                prev_z, prev_t = wz, wt
        ic7_arr[m_i] = daily_rank_ic(z_mats[m_i], fwd7, eval_mask)

    decay = math.exp(-math.log(2.0) / float(halflife))
    ew_ret = np.zeros(k, dtype=float)
    ew_ret2 = np.full(k, 1e-4, dtype=float)
    ew_ic7 = np.zeros(k, dtype=float)
    ew_cnt1 = np.zeros(k, dtype=float)
    ew_cnt7 = np.zeros(k, dtype=float)

    weights_hist = np.full((T, k), 1.0 / k, dtype=float)
    blended = np.full((T, N), np.nan, dtype=float)
    anchor_idx = names.index(anchor_name) if (anchor_name in names) else None

    ptr1, ptr7 = 0, 0
    for t in range(T):
        cur_ns = int(ts_ns[t])
        while ptr1 < t and end1_ns[ptr1] > 0 and end1_ns[ptr1] <= cur_ns:
            for m_i in range(k):
                r = ls_ret1[m_i, ptr1]
                if np.isfinite(r):
                    ew_ret[m_i] = decay * ew_ret[m_i] + (1.0 - decay) * r
                    ew_ret2[m_i] = decay * ew_ret2[m_i] + (1.0 - decay) * (r * r)
                    ew_cnt1[m_i] += 1.0
            ptr1 += 1
        while ptr7 < t and end7_ns[ptr7] > 0 and end7_ns[ptr7] <= cur_ns:
            for m_i in range(k):
                ic = ic7_arr[m_i, ptr7]
                if np.isfinite(ic):
                    ew_ic7[m_i] = decay * ew_ic7[m_i] + (1.0 - decay) * ic
                    ew_cnt7[m_i] += 1.0
            ptr7 += 1

        if np.min(ew_cnt1) >= min_settled:
            # Standardized trailing 1d net Sharpe proxy + trailing 7d IC signal, temperature softmax + optional anchor floor.
            sr = ew_ret / np.sqrt(np.maximum(ew_ret2, 1e-8))
            skill = 0.65 * (sr / max(float(np.std(sr)), 1e-4)) + 0.35 * (ew_ic7 / max(float(np.std(ew_ic7)), 1e-4))
            logits = np.clip(float(temperature) * (skill - np.max(skill)), -12.0, 12.0)
            p = np.exp(logits)
            p /= p.sum()
            w = (1.0 - float(prior_mix)) * p + float(prior_mix) / k
            if anchor_idx is not None and anchor_floor > 0.0:
                w_anc = np.zeros(k, dtype=float)
                w_anc[anchor_idx] = 1.0
                w = float(anchor_floor) * w_anc + (1.0 - float(anchor_floor)) * w
        else:
            if anchor_idx is not None and anchor_floor > 0.0:
                w = np.full(k, (1.0 - float(anchor_floor)) / max(k - 1, 1), dtype=float)
                w[anchor_idx] = float(anchor_floor)
            else:
                w = np.full(k, 1.0 / k, dtype=float)
        weights_hist[t] = w

        ok_t = mask[t]
        if ok_t.sum() < 2:
            continue
        cur_z = z_mats[:, t, :]  # [K, N]
        avail = np.isfinite(cur_z).any(axis=1)
        if not avail.any():
            continue
        w_eff = np.where(avail, w, 0.0)
        if w_eff.sum() <= 0:
            continue
        w_eff /= w_eff.sum()
        combined = np.nansum(w_eff[:, None] * np.nan_to_num(cur_z, nan=0.0), axis=0)
        any_fin = np.isfinite(cur_z).any(axis=0) & ok_t
        blended[t, any_fin] = combined[any_fin]
    return blended, weights_hist, names


# ---------------------------------------------------------------- Algorithmic RSI #2: RecursiveResidualCorrector
def causal_recursive_residual_corrector(
    base_score: np.ndarray,
    auxiliary_scores: list[np.ndarray],
    cache: dict,
    *,
    halflife: float = 90.0,
    ridge_alpha: float = 200.0,
    eta: float = 0.25,
    min_settled: int = 120,
    self_gate: bool = False,
    ic_threshold: float = 0.005,
    ic_scale: float = 0.025,
) -> np.ndarray:
    """Online recursive error-corrector trained strictly on closed historical 7d prediction residuals.

    On each settled historical day ``u`` where ``label_end7[u] <= ts[t]``, accumulates discounted
    sufficient statistics of residual error ``e_u = y_z7[u] - z_base[u]`` regressed onto causal
    state interactions. When ``self_gate=True``, tracks trailing out-of-sample error-prediction IC
    ``corr(e_hat_past[u], e_u)`` strictly from previously stored causal predictions and dials
    correction magnitude to 0 unless positive out-of-sample residual skill is observed.
    """
    mask = np.asarray(cache['mask'], dtype=bool)
    f24 = np.asarray(cache['F24_v2'], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        yz7 = np.nanmean(np.asarray(cache['Yz'], dtype=float), axis=-1)
    ts_ns = np.asarray(cache['timestamps_ns'], dtype=np.int64)
    end7_ns = np.asarray(cache['label_end7_ns'], dtype=np.int64)
    T, N = mask.shape

    z_base = _zscore_2d(np.asarray(base_score, dtype=float), mask)
    aux_zs = [_zscore_2d(np.asarray(a, dtype=float), mask) for a in auxiliary_scores]
    if aux_zs:
        stack = np.stack([z_base, *aux_zs], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            disagree = np.nanstd(stack, axis=0)
    else:
        disagree = np.zeros((T, N), dtype=float)

    mkt_vol = np.nan_to_num(f24[:, :, 19], nan=0.0)
    r_fund28 = np.nan_to_num(f24[:, :, 14], nan=0.0)
    r_fund7 = np.nan_to_num(f24[:, :, 15], nan=0.0)
    r_idio = np.nan_to_num(f24[:, :, 22], nan=0.0)
    r_amihud = np.nan_to_num(f24[:, :, 23], nan=0.0)
    zb_clean = np.nan_to_num(z_base, nan=0.0)
    dis_clean = np.nan_to_num(disagree, nan=0.0)

    X_state = np.stack([
        zb_clean * (mkt_vol - 0.8),
        zb_clean * dis_clean,
        r_fund28,
        r_fund7,
        r_idio,
        r_amihud,
    ], axis=-1)  # [T, N, 6]
    P = X_state.shape[2]

    decay = math.exp(-math.log(2.0) / float(halflife))
    A = np.zeros((P, P), dtype=float)
    b_vec = np.zeros(P, dtype=float)
    settled_days = 0
    corrected = z_base.copy()
    eye = float(ridge_alpha) * np.eye(P)

    e_hat_cache = np.full((T, N), np.nan, dtype=float)
    ew_resid_ic = 0.0
    ew_resid_cnt = 0

    ptr7 = 0
    for t in range(T):
        cur_ns = int(ts_ns[t])
        while ptr7 < t and end7_ns[ptr7] > 0 and end7_ns[ptr7] <= cur_ns:
            ok_u = mask[ptr7] & np.isfinite(z_base[ptr7]) & np.isfinite(yz7[ptr7])
            if ok_u.sum() >= 6:
                Xu = X_state[ptr7, ok_u]
                yt = yz7[ptr7, ok_u]
                ysd = float(yt.std())
                yzu = (yt - yt.mean()) / ysd if ysd > 1e-12 else yt * 0.0
                err_u = yzu - z_base[ptr7, ok_u]
                if self_gate and np.isfinite(e_hat_cache[ptr7, ok_u]).all():
                    pred_u = e_hat_cache[ptr7, ok_u]
                    if pred_u.std() > 1e-12 and err_u.std() > 1e-12:
                        c_ic = float(np.corrcoef(pred_u, err_u)[0, 1])
                        if np.isfinite(c_ic):
                            ew_resid_ic = decay * ew_resid_ic + (1.0 - decay) * c_ic
                            ew_resid_cnt += 1
                A = decay * A + (Xu.T @ Xu) / len(err_u)
                b_vec = decay * b_vec + (Xu.T @ err_u) / len(err_u)
                settled_days += 1
            ptr7 += 1

        ok_t = mask[t] & np.isfinite(z_base[t])
        if settled_days >= min_settled and ok_t.sum() >= 6:
            beta = np.linalg.solve(A + eye, b_vec)
            e_hat = X_state[t, ok_t] @ beta
            e_hat_cache[t, ok_t] = e_hat
            esd = float(e_hat.std())
            if esd > 1e-12:
                if self_gate:
                    gate = float(np.clip((ew_resid_ic - ic_threshold) / ic_scale, 0.0, 1.0)) if ew_resid_cnt >= 20 else 0.0
                else:
                    gate = 1.0
                if gate > 0.0:
                    ez = np.clip((e_hat - e_hat.mean()) / esd, -2.0, 2.0)
                    raw_comb = z_base[t, ok_t] + float(eta) * gate * ez
                    rsd = float(raw_comb.std())
                    corrected[t, ok_t] = (raw_comb - raw_comb.mean()) / rsd if rsd > 1e-12 else raw_comb
    return corrected
