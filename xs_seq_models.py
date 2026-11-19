"""STEC + TFT 横截面序列模型（设计见 results/xs_seq2seq/PREREGISTRATION.md，超参数事先固定）

- lstm_s2s  普通 LSTM 编码-解码（Sutskever 式 seq2seq），对照
- tft       Temporal Fusion Transformer（Lim 等 2021）：变量选择网络、门控残差网络、LSTM 编码-解码、可解释多头注意力
- stec_tft  TFT + Stecformer（Sun 等 2023）的时空编码层（时间自注意力 ‖ 半自适应图卷积，各 0.5）与两级级联解码
- stecformer 原版 Stecformer（建立在 Autoformer 上，不含 TFT 部件）：序列分解、Auto-Correlation ‖ 半自适应图卷积的编码层、
           Autoformer 式解码器的两级级联（设计见 results/xs_seq2seq/PREREGISTRATION_combo.md）

输入：一批决策日里所有可交易币的序列，压平成 [n, L, C]，并附 day_idx / coin_idx（第几个决策日、币在 60 币列表里的下标），
图卷积需要按日把同一天的币重新聚到一起。输出 [n, H]：未来 H 天逐日收益的横截面 z 分数预测。
"""
import copy
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from xs_seq import HORIZON, SEQ_LEN, sequences

D_MODEL, HEADS, DROPOUT = 16, 4, 0.2
LR, BATCH_DAYS, MAX_EPOCHS, PATIENCE, GRAD_CLIP = 1e-3, 16, 40, 5, 1.0
GRAPH_MID, GRAPH_RANK, GRAPH_WEIGHT = 8, 4, 0.5
CASCADE_SPLIT = 2                    # 级联解码的区间：第 1..2 天由 D1 给出，第 3..H 天由 D2 给出
CASCADE_LAMBDA = (0.9, 1.0)          # 从最远区间起每级降 0.1（Stecformer），最远区间为 1
MODELS = ('lstm_s2s', 'tft', 'stec_tft', 'stecformer')
CASCADED = ('stec_tft', 'stecformer')
MA_KERNEL, D_FF, LABEL_LEN = 7, 32, SEQ_LEN // 2          # 纯 Stecformer：序列分解的移动平均核、前馈宽度、起始标记长度
NEG = -1e9                           # 掩码用的大负数（不用 -inf：整行被屏蔽时 softmax 仍有限，反传不会出 NaN）


# ---------------------------------------------------------------- TFT 部件
class GateAddNorm(nn.Module):
    """dropout → GLU → 加残差 → LayerNorm（TFT 的门控跳连）"""

    def __init__(self, d_in: int, d_out: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.glu = nn.Linear(d_in, 2 * d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, residual):
        a, b = self.glu(self.drop(x)).chunk(2, dim=-1)
        return self.norm(residual + a * torch.sigmoid(b))


class GRN(nn.Module):
    """门控残差网络：LayerNorm(skip(a) + GLU(W1·ELU(W2·a + b2) + b1))"""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc2 = nn.Linear(d_in, d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.gate = GateAddNorm(d_hidden, d_out, dropout)

    def forward(self, a):
        return self.gate(self.fc1(F_.elu(self.fc2(a))), self.skip(a))


class VariableSelection(nn.Module):
    """逐步变量选择网络：每个输入通道先线性嵌入到 d 维、各自过一个 GRN；
    权重 = softmax(GRN(全部嵌入拼接))，输出为加权和。返回 (输出 [..., d], 权重 [..., m])"""

    def __init__(self, m: int, d: int, dropout: float):
        super().__init__()
        self.emb_w = nn.Parameter(torch.randn(m, d) * 0.1)
        self.emb_b = nn.Parameter(torch.zeros(m, d))
        self.grns = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(m)])
        self.weights = GRN(m * d, d, m, dropout)

    def forward(self, x):
        e = x.unsqueeze(-1) * self.emb_w + self.emb_b                      # [..., m, d]
        w = torch.softmax(self.weights(e.flatten(-2)), dim=-1)              # [..., m]
        h = torch.stack([g(e[..., j, :]) for j, g in enumerate(self.grns)], dim=-2)
        return (w.unsqueeze(-1) * h).sum(dim=-2), w


class BottleneckVariableSelection(nn.Module):
    """瓶颈式变量选择网络：将每个输入通道先嵌入到低维瓶颈 d_var（d_var <= d_out），
    避免宽度提升时 VSN 参数量按 m * d_out^2 爆炸导致小样本过拟合；
    可选接收外部宏观状态上下文 context [..., d_context] 共同决定变量选择权重。"""

    def __init__(self, m: int, d_var: int, d_out: int, dropout: float, d_context: int = 0):
        super().__init__()
        self.d_context = d_context
        self.emb_w = nn.Parameter(torch.randn(m, d_var) * 0.1)
        self.emb_b = nn.Parameter(torch.zeros(m, d_var))
        self.grns = nn.ModuleList([GRN(d_var, d_var, d_out, dropout) for _ in range(m)])
        self.weights = GRN(m * d_var + d_context, d_var, m, dropout)

    def forward(self, x, context=None):
        e = x.unsqueeze(-1) * self.emb_w + self.emb_b                      # [..., m, d_var]
        flat = e.flatten(-2)
        if self.d_context > 0 and context is not None:
            flat = torch.cat([flat, context], dim=-1)
        w = torch.softmax(self.weights(flat), dim=-1)                      # [..., m]
        h = torch.stack([g(e[..., j, :]) for j, g in enumerate(self.grns)], dim=-2)
        return (w.unsqueeze(-1) * h).sum(dim=-2), w


class InterpretableMHA(nn.Module):
    """TFT 的可解释多头注意力：各头的 query/key 独立、value 共享，各头输出取平均后再线性映射"""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, heads * self.dk)
        self.k = nn.Linear(d, heads * self.dk)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, key, allowed=None):
        """query [n, Tq, d]，key/value [n, Tk, d]；allowed [Tq, Tk] 为 True 的位置可以被看"""
        n, tq, _ = query.shape
        q = self.q(query).view(n, tq, self.h, self.dk).transpose(1, 2)        # [n, h, Tq, dk]
        k = self.k(key).view(n, key.shape[1], self.h, self.dk).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if allowed is not None:
            s = s.masked_fill(~allowed, NEG)
        a = self.drop(torch.softmax(s, dim=-1))
        return self.out((a @ self.v(key).unsqueeze(1)).mean(dim=1))           # [n, Tq, d]


class TemporalDecoder(nn.Module):
    """TFT 的解码端：LSTM 解码器（由编码器末状态初始化）→ 门控跳连 → 可解释注意力
    （解码位置看全部编码位置和已过的解码位置）→ 门控跳连 → 逐位置 GRN → 门控跳连 → 线性输出"""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.post_lstm = GateAddNorm(d, d, dropout)
        self.attn = InterpretableMHA(d, heads, dropout)
        self.post_attn = GateAddNorm(d, d, dropout)
        self.pos_grn = GRN(d, d, d, dropout)
        self.final = GateAddNorm(d, d, dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, enc, dec_in, state):
        """enc [n, L, d]（已处理好的编码输出，作为注意力的 key/value），dec_in [n, H, d]，state 为编码器 LSTM 末状态"""
        L, H = enc.shape[1], dec_in.shape[1]
        h, _ = self.lstm(dec_in, state)
        h = self.post_lstm(h, dec_in)
        kv = torch.cat([enc, h], dim=1)
        allowed = torch.ones(H, L + H, dtype=torch.bool, device=enc.device)
        allowed[:, L:] = torch.tril(torch.ones(H, H, dtype=torch.bool, device=enc.device))
        b = self.post_attn(self.attn(h, kv, allowed), h)
        return self.head(self.final(self.pos_grn(b), h)).squeeze(-1)          # [n, H]


# ---------------------------------------------------------------- STEC 时空编码层
class STECLayer(nn.Module):
    """Stecformer 的时空编码层：两个并行分支作用在同一输入上，各占 0.5，再门控残差
    - 时间分支：每个币自己的 L 步之间做自注意力（编码段全部是过去的数据，不需要因果掩码）
    - 图分支：z = W_h x + W_g (G_sa x)，G_sa = Gc + Gl，按当天可交易的币做行 softmax
      Gc(i, j) = softmax_j(φ(s_i)·ϕ(s_j) / √d_mid)，s_i 为币 i 编码序列在时间上的均值
      Gl = softmax_j(E1[i]·E2[j])，E1、E2 为 60 个币各自的低秩节点嵌入（学习图）"""

    def __init__(self, d: int, heads: int, dropout: float, n_nodes: int):
        super().__init__()
        self.attn = InterpretableMHA(d, heads, dropout)
        self.phi = nn.Linear(d, GRAPH_MID)
        self.psi = nn.Linear(d, GRAPH_MID)
        self.e1 = nn.Parameter(torch.randn(n_nodes, GRAPH_RANK) * 0.1)
        self.e2 = nn.Parameter(torch.randn(n_nodes, GRAPH_RANK) * 0.1)
        self.w_h = nn.Linear(d, d)
        self.w_g = nn.Linear(d, d, bias=False)
        self.gate = GateAddNorm(d, d, dropout)
        self.last_graph = None                                               # 最近一次前向的 G_sa（诊断用）

    @staticmethod
    def _masked_softmax(logits, mask):
        return torch.softmax(logits.masked_fill(~mask[:, None, :], NEG), dim=-1) * mask[:, :, None]

    def forward(self, x, day_idx, coin_idx, n_days: int, n_nodes: int):
        n, L, d = x.shape
        temporal = self.attn(x, x)
        grid = x.new_zeros(n_days, n_nodes, L, d)
        grid[day_idx, coin_idx] = x
        mask = torch.zeros(n_days, n_nodes, dtype=torch.bool, device=x.device)
        mask[day_idx, coin_idx] = True
        s = grid.mean(dim=2)                                                 # [days, N, d]
        gc = self._masked_softmax(self.phi(s) @ self.psi(s).transpose(1, 2) / math.sqrt(GRAPH_MID), mask)
        gl = self._masked_softmax((self.e1 @ self.e2.T).expand(n_days, -1, -1), mask)
        g = gc + gl
        self.last_graph = g.detach()
        mixed = torch.einsum('bij,bjtd->bitd', g, grid)[day_idx, coin_idx]   # [n, L, d]
        spatial = self.w_h(x) + self.w_g(mixed)
        return self.gate(GRAPH_WEIGHT * spatial + (1 - GRAPH_WEIGHT) * temporal, x)


# ---------------------------------------------------------------- 三个模型
class LSTMSeq2Seq(nn.Module):
    def __init__(self, n_in: int, H: int = HORIZON, d: int = D_MODEL, dropout: float = DROPOUT, **_):
        super().__init__()
        self.emb = nn.Linear(n_in, d)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.h_emb = nn.Parameter(torch.randn(H, d) * 0.1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        _, state = self.enc(self.drop(F_.relu(self.emb(x))))
        out, _ = self.dec(self.h_emb.expand(x.shape[0], -1, -1), state)
        return {'pred': self.head(self.drop(out)).squeeze(-1)}


class TFT(nn.Module):
    """stec=True 时在 LSTM 编码之后加 STEC 时空编码层，并改为两级级联解码"""

    def __init__(self, n_in: int, H: int = HORIZON, d: int = D_MODEL, heads: int = HEADS, dropout: float = DROPOUT,
                 stec: bool = False, n_nodes: int = 60):
        super().__init__()
        self.stec, self.n_nodes = stec, n_nodes
        self.vsn = VariableSelection(n_in, d, dropout)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.post_enc = GateAddNorm(d, d, dropout)
        self.h_emb = nn.Parameter(torch.randn(H, d) * 0.1)                  # 已知的未来输入：只有预测期的位置
        self.dec1 = TemporalDecoder(d, heads, dropout)
        if stec:
            self.st = STECLayer(d, heads, dropout, n_nodes)
            self.pred_emb = nn.Linear(1, d)
            self.dec2 = TemporalDecoder(d, heads, dropout)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        xi, w = self.vsn(x)
        e, state = self.enc(xi)
        e = self.post_enc(e, xi)
        q = self.h_emb.expand(x.shape[0], -1, -1)
        if not self.stec:
            return {'pred': self.dec1(e, q, state), 'vsn_weights': w}
        e = self.st(e, day_idx, coin_idx, n_days, self.n_nodes)
        q1 = self.dec1(e, q, state)
        # 级联：D2 的查询 = 预测期嵌入 + D1 对该期预测值的嵌入（前两天作起始标记，其余作预填的查询）
        q2 = self.dec2(e, q + self.pred_emb(q1.unsqueeze(-1)), state)
        k = CASCADE_SPLIT
        return {'pred': torch.cat([q1[:, :k], q2[:, k:]], dim=1), 'q1': q1, 'q2': q2, 'vsn_weights': w}


class ContextConditionedTFT(nn.Module):
    """宏观上下文条件化 + 瓶颈变量选择 TFT（Lim et al. 2021 标准 Static/Regime Conditioning 形式）：
    将横截面广播的 4 个全市场宏观特征（默认下标 18..21）从单币通道中分离，
    经 ctx_grn 编码后：
    1) 作为 BottleneckVariableSelection 的外部上下文调控因子权重；
    2) 用决策步宏观状态初始化编码器 LSTM 隐状态 (h0, c0) 并偏置解码查询。"""

    def __init__(self, n_in: int, H: int = HORIZON, d: int = D_MODEL, heads: int = HEADS,
                 dropout: float = DROPOUT, d_var: int = 8, context_indices=None, n_nodes: int = 60):
        super().__init__()
        self.n_in, self.n_nodes = n_in, n_nodes
        if context_indices is None:
            if n_in < 22:
                raise ValueError(
                    f'ContextConditionedTFT requires n_in >= 22 for default context_indices (18..21), got n_in={n_in}; '
                    'pass explicit context_indices=() to disable context conditioning'
                )
            context_indices = (18, 19, 20, 21)
        ctx_set = set(context_indices)
        self.context_indices = tuple(context_indices)
        self.coin_indices = tuple(i for i in range(n_in) if i not in ctx_set)
        n_ctx = len(self.context_indices)
        n_coin = len(self.coin_indices)
        self.has_context = n_ctx > 0
        if self.has_context:
            self.ctx_grn = GRN(n_ctx, d, d, dropout)
            self.init_h = GRN(d, d, d, dropout)
            self.init_c = GRN(d, d, d, dropout)
            self.ctx_dec = nn.Linear(d, d)
        self.vsn = BottleneckVariableSelection(
            n_coin, d_var, d, dropout, d_context=d if self.has_context else 0
        )
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.post_enc = GateAddNorm(d, d, dropout)
        self.h_emb = nn.Parameter(torch.randn(H, d) * 0.1)
        self.dec1 = TemporalDecoder(d, heads, dropout)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        if self.has_context:
            x_coin = x[..., self.coin_indices]
            x_ctx = x[..., self.context_indices]
            ctx_step = self.ctx_grn(x_ctx)
            xi, w = self.vsn(x_coin, context=ctx_step)
            c_static = ctx_step[:, -1, :]
            init_state = (self.init_h(c_static).unsqueeze(0), self.init_c(c_static).unsqueeze(0))
            e, state = self.enc(xi, init_state)
            e = self.post_enc(e, xi)
            q = self.h_emb.expand(x.shape[0], -1, -1) + self.ctx_dec(c_static).unsqueeze(1)
        else:
            xi, w = self.vsn(x)
            e, state = self.enc(xi)
            e = self.post_enc(e, xi)
            q = self.h_emb.expand(x.shape[0], -1, -1)
        return {'pred': self.dec1(e, q, state), 'vsn_weights': w}


# ---------------------------------------------------------------- 原版 Stecformer（Autoformer 部件）
class SeriesDecomp(nn.Module):
    """Autoformer 的序列分解：趋势 = 两端复制填充后的移动平均，季节项 = 原序列 − 趋势。x [n, T, c]"""

    def __init__(self, kernel: int = MA_KERNEL):
        super().__init__()
        self.k = kernel

    def forward(self, x):
        pad = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, pad, -1)], dim=1)
        trend = F_.avg_pool1d(xp.transpose(1, 2), self.k, stride=1).transpose(1, 2)
        return x - trend, trend


class SeasonalLayerNorm(nn.Module):
    """Autoformer 的 my_Layernorm：LayerNorm 之后减去时间上的均值（季节项不含水平）"""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.norm(x)
        return x - x.mean(dim=1, keepdim=True)


class AutoCorrelation(nn.Module):
    """Autoformer 的 Auto-Correlation：Q、K 的互相关用 FFT 求（R(τ) = IFFT(F(Q)·conj(F(K)))），各头各维平均后取前
    k = ⌊ln T⌋ 个时滞，softmax 权重聚合循环移位后的 V（第 t 步取 V[(t+τ) mod T]）。每个样本各选时滞。
    K、V 比 Q 长时取最近的 T_q 步，短时补 0"""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.e = heads, d // heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.last_delays = None

    def forward(self, query, key, value):
        n, T, _ = query.shape
        S = key.shape[1]
        if S >= T:
            key, value = key[:, S - T:], value[:, S - T:]
        else:
            pad = query.new_zeros(n, T - S, key.shape[2])
            key, value = torch.cat([key, pad], 1), torch.cat([value, pad], 1)
        shape = lambda x: x.view(n, T, self.h, self.e).permute(0, 2, 3, 1)      # [n, h, e, T]
        q, k, v = shape(self.q(query)), shape(self.k(key)), shape(self.v(value))
        corr = torch.fft.irfft(torch.fft.rfft(q, dim=-1) * torch.conj(torch.fft.rfft(k, dim=-1)), n=T, dim=-1)
        top = max(1, int(math.log(T)))
        w, delay = torch.topk(corr.mean(dim=(1, 2)), top, dim=-1)             # [n, top]
        self.last_delays = delay.detach()
        w = torch.softmax(w, dim=-1)
        t = torch.arange(T, device=query.device)
        agg = 0.0
        for i in range(top):
            idx = (t[None, :] + delay[:, i:i + 1]) % T                          # [n, T]
            agg = agg + torch.gather(v, -1, idx[:, None, None, :].expand(-1, self.h, self.e, -1)) * w[:, i, None, None, None]
        return self.out(agg.permute(0, 3, 1, 2).reshape(n, T, self.h * self.e))


class SemiAdaptiveGraph(nn.Module):
    """Stecformer 的图卷积模块：z = W_h x + W_g (G_sa x)，G_sa = Gc + Gl（按当天可交易的币做行 softmax）
    Gc(i, j) = softmax_j(<φ(x_i), ϕ(x_j)> / √(T·d_mid))，φ、ϕ 把通道降到 d_mid 后在整段时间上压平（论文式 (1)）
    Gl = softmax_j(E1[i]·E2[j])：60 个币的低秩学习图"""

    def __init__(self, d: int, n_nodes: int):
        super().__init__()
        self.phi, self.psi = nn.Linear(d, GRAPH_MID), nn.Linear(d, GRAPH_MID)
        self.e1 = nn.Parameter(torch.randn(n_nodes, GRAPH_RANK) * 0.1)
        self.e2 = nn.Parameter(torch.randn(n_nodes, GRAPH_RANK) * 0.1)
        self.w_h, self.w_g = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.last_graph = None

    def forward(self, x, day_idx, coin_idx, n_days: int, n_nodes: int):
        n, T, d = x.shape
        grid = x.new_zeros(n_days, n_nodes, T, d)
        grid[day_idx, coin_idx] = x
        mask = torch.zeros(n_days, n_nodes, dtype=torch.bool, device=x.device)
        mask[day_idx, coin_idx] = True
        a, b = self.phi(grid).flatten(2), self.psi(grid).flatten(2)          # [days, N, T·d_mid]
        gc = STECLayer._masked_softmax(a @ b.transpose(1, 2) / math.sqrt(a.shape[-1]), mask)
        gl = STECLayer._masked_softmax((self.e1 @ self.e2.T).expand(n_days, -1, -1), mask)
        g = gc + gl
        self.last_graph = g.detach()
        mixed = torch.einsum('bij,bjtd->bitd', g, grid)[day_idx, coin_idx]
        return self.w_h(x) + self.w_g(mixed)


class FeedForward(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1, self.fc2, self.drop = nn.Linear(d, d_ff), nn.Linear(d_ff, d), nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F_.relu(self.fc1(x)))))


class StecEncoderLayer(nn.Module):
    """自相关分支 ‖ 图卷积分支（各 0.5）→ 残差 → 分解 → 前馈 → 残差 → 分解，输出季节项"""

    def __init__(self, d: int, heads: int, dropout: float, n_nodes: int):
        super().__init__()
        self.ac = AutoCorrelation(d, heads)
        self.graph = SemiAdaptiveGraph(d, n_nodes)
        self.ff = FeedForward(d, D_FF, dropout)
        self.decomp1, self.decomp2 = SeriesDecomp(), SeriesDecomp()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, day_idx, coin_idx, n_days, n_nodes):
        mixed = (1 - GRAPH_WEIGHT) * self.ac(x, x, x) + GRAPH_WEIGHT * self.graph(x, day_idx, coin_idx, n_days, n_nodes)
        x, _ = self.decomp1(x + self.drop(mixed))
        x, _ = self.decomp2(x + self.ff(x))
        return x


class StecDecoder(nn.Module):
    """Autoformer 式解码器（1 层）：自相关 → 分解 → 对编码输出的交叉自相关 → 分解 → 前馈 → 分解；
    三处趋势累加后投影到收益通道，与趋势初值、季节项投影相加。返回未来 H 步 [n, H]"""

    def __init__(self, n_in: int, d: int, heads: int, dropout: float, H: int):
        super().__init__()
        self.H = H
        self.emb = nn.Conv1d(n_in, d, 3, padding=1, padding_mode='replicate')
        self.self_ac, self.cross_ac = AutoCorrelation(d, heads), AutoCorrelation(d, heads)
        self.ff = FeedForward(d, D_FF, dropout)
        self.decomp = nn.ModuleList([SeriesDecomp() for _ in range(3)])
        self.trend_proj = nn.Conv1d(d, 1, 3, padding=1, padding_mode='replicate', bias=False)
        self.norm = SeasonalLayerNorm(d)
        self.out = nn.Linear(d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, seasonal_init, trend_init, enc):
        x = self.emb(seasonal_init.transpose(1, 2)).transpose(1, 2)
        x, t1 = self.decomp[0](x + self.drop(self.self_ac(x, x, x)))
        x, t2 = self.decomp[1](x + self.drop(self.cross_ac(x, enc, enc)))
        x, t3 = self.decomp[2](x + self.ff(x))
        trend = trend_init + self.trend_proj((t1 + t2 + t3).transpose(1, 2)).transpose(1, 2)
        return (trend + self.out(self.norm(x)))[:, -self.H:, 0]


class Stecformer(nn.Module):
    """原版 Stecformer 用于横截面：每个币的序列做值嵌入 → 时空编码层（自相关 ‖ 图卷积）→ 季节项 LayerNorm；
    两级级联解码：D1 的未来步补 0，D2 的未来步收益通道放 D1 的预测（论文的 forward start-token）"""

    def __init__(self, n_in: int, H: int = HORIZON, d: int = D_MODEL, heads: int = HEADS, dropout: float = DROPOUT,
                 n_nodes: int = 60):
        super().__init__()
        self.H, self.n_nodes = H, n_nodes
        self.emb = nn.Conv1d(n_in, d, 3, padding=1, padding_mode='replicate')
        self.enc = StecEncoderLayer(d, heads, dropout, n_nodes)
        self.enc_norm = SeasonalLayerNorm(d)
        self.decomp = SeriesDecomp()
        self.dec1 = StecDecoder(n_in, d, heads, dropout, H)
        self.dec2 = StecDecoder(n_in, d, heads, dropout, H)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        n, L, C = x.shape
        enc = self.enc_norm(self.enc(self.emb(x.transpose(1, 2)).transpose(1, 2), day_idx, coin_idx, n_days,
                                     self.n_nodes))
        seasonal, trend = self.decomp(x)
        lab = min(LABEL_LEN, L)
        zeros = x.new_zeros(n, self.H, C)
        t_init = torch.cat([trend[:, -lab:, :1], x[:, :, :1].mean(dim=1, keepdim=True).expand(-1, self.H, -1)], dim=1)
        q1 = self.dec1(torch.cat([seasonal[:, -lab:], zeros], dim=1), t_init, enc)
        fut = torch.cat([q1.unsqueeze(-1), zeros[:, :, 1:]], dim=2)
        q2 = self.dec2(torch.cat([seasonal[:, -lab:], fut], dim=1), t_init, enc)
        k = CASCADE_SPLIT
        return {'pred': torch.cat([q1[:, :k], q2[:, k:]], dim=1), 'q1': q1, 'q2': q2}


def build(kind: str, n_in: int, n_nodes: int, *, d: int = D_MODEL, heads: int = HEADS,
          dropout: float = DROPOUT, d_var: int = 8) -> nn.Module:
    if kind == 'lstm_s2s':
        return LSTMSeq2Seq(n_in, d=d, dropout=dropout)
    if kind == 'tft':
        return TFT(n_in, d=d, heads=heads, dropout=dropout, n_nodes=n_nodes)
    if kind == 'tft_ctx_bn':
        return ContextConditionedTFT(n_in, d=d, heads=heads, dropout=dropout, d_var=d_var, n_nodes=n_nodes)
    if kind == 'stec_tft':
        return TFT(n_in, d=d, heads=heads, dropout=dropout, stec=True, n_nodes=n_nodes)
    if kind == 'stecformer':
        return Stecformer(n_in, d=d, heads=heads, dropout=dropout, n_nodes=n_nodes)
    raise ValueError(kind)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- 损失与训练
def masked_mse(pred, y, ok):
    okf = ok.float()
    diff = torch.where(ok, pred - torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(pred))
    return (diff * diff).sum() / okf.sum().clamp(min=1.0)


def loss_fn(kind: str, out: dict, y, ok):
    """lstm_s2s / tft：全部 H 期的 MSE；stec_tft / stecformer：级联的区间监督 λ1·MSE(D1 第 1..k 天) + λ2·MSE(D2 第 k+1..H 天)"""
    if kind not in CASCADED:
        return masked_mse(out['pred'], y, ok)
    k = CASCADE_SPLIT
    return (CASCADE_LAMBDA[0] * masked_mse(out['q1'][:, :k], y[:, :k], ok[:, :k])
            + CASCADE_LAMBDA[1] * masked_mse(out['q2'][:, k:], y[:, k:], ok[:, k:]))


def make_batch(F: np.ndarray, mask: np.ndarray, rows: np.ndarray, Yz: np.ndarray = None):
    """一批决策日 -> 压平后的可交易币序列。训练时（给了 Yz）只保留至少有一期有效标签的币"""
    keep = mask[rows] if Yz is None else mask[rows] & np.isfinite(Yz[rows]).any(axis=2)
    day, coin = np.nonzero(keep)
    seq = sequences(F, rows)[day, coin]                                         # [n, L, C]
    out = {'x': torch.as_tensor(seq), 'day': torch.as_tensor(day), 'coin': torch.as_tensor(coin),
           'n_days': len(rows), 'rows': rows}
    if Yz is not None:
        y = Yz[rows][day, coin]
        out['y'] = torch.as_tensor(y, dtype=torch.float32)
        out['ok'] = torch.as_tensor(np.isfinite(y))
    return out


def _forward(model, b):
    return model(b['x'], b['day'], b['coin'], b['n_days'])


def fit(kind: str, F: np.ndarray, mask: np.ndarray, Yz: np.ndarray, tr_rows: np.ndarray, va_rows: np.ndarray,
        seed: int = 0, max_epochs: int = MAX_EPOCHS) -> Callable:
    """在 tr_rows 上训练、va_rows 上早停；返回 predict(rows) -> [len(rows), N] 打分（7 期预测之和，mask 外为 NaN）"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(kind, F.shape[2], mask.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    va_batches = [make_batch(F, mask, va_rows[i:i + 64], Yz) for i in range(0, len(va_rows), 64)]
    best, best_loss, bad, epochs = copy.deepcopy(model.state_dict()), np.inf, 0, 0
    for _ in range(max_epochs):
        epochs += 1
        model.train()
        perm = rng.permutation(tr_rows)
        for i in range(0, len(perm), BATCH_DAYS):
            b = make_batch(F, mask, np.sort(perm[i:i + BATCH_DAYS]), Yz)
            if not b['ok'].any():
                continue
            loss = loss_fn(kind, _forward(model, b), b['y'], b['ok'])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            tot = sum(float(loss_fn(kind, _forward(model, b), b['y'], b['ok'])) * float(b['ok'].sum())
                      for b in va_batches)
            vl = tot / max(sum(float(b['ok'].sum()) for b in va_batches), 1.0)
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best)
    model.eval()

    def predict(rows: np.ndarray, return_path: bool = False):
        return predict_with(model, F, mask, rows, return_path)

    predict.model, predict.epochs = model, epochs
    return predict


def predict_with(model, F: np.ndarray, mask: np.ndarray, rows: np.ndarray, return_path: bool = False):
    """训练好的模型在 rows 上的打分（fit 返回的 predict 就是它；成品 nn_ew_live 载入存盘的模型后直接调用）"""
    model.eval()
    scores = np.full((len(rows), mask.shape[1]), np.nan)
    path = np.full((len(rows), mask.shape[1], HORIZON), np.nan)
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            b = make_batch(F, mask, rows[i:i + 64])
            if len(b['day']) == 0:
                continue
            pr = _forward(model, b)['pred'].numpy().astype(float)
            d, c = b['day'].numpy() + i, b['coin'].numpy()
            path[d, c] = pr
            scores[d, c] = pr.sum(axis=1)
    return (scores, path) if return_path else scores

