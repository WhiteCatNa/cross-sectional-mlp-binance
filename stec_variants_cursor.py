"""STEC+TFT 的两个结构变体（由 stec_opt.py 按 kind=v_* 查找；说明见 VARIANTS_cursor.md）

- v_stec_xattn     STEC 层的图卷积分支 → 同一决策日内跨币的掩码多头注意力（token = 编码序列的时间均值），
                   结果广播回每个时间步，与时间分支各占 graph_weight / 1−graph_weight（默认各 0.5），门控残差
- v_stec_rankloss  结构同 stec_tft；损失 = 原级联 MSE + 0.5 × ListNet（按决策日对 7 天累计预测做 softmax 交叉熵）

两者的损失都显式写出级联监督：stec_opt 对 v_* 的默认损失会退化成全期 MSE。
级联常量在调用时从 xs_seq_models 读取（stec_opt.apply_cfg 会改写它们）。
"""
import math

import torch
import torch.nn as nn

import xs_seq_models as M

LISTNET_WEIGHT = 0.5
LISTNET_MIN_COINS = 5


class CrossCoinAttention(nn.Module):
    """同一决策日内跨币的多头注意力。tokens [days, N, d]，mask [days, N]（当天可交易的币为 True）；
    key 只取当天可交易的币，被屏蔽的 query 行输出不会被取用"""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v = nn.Linear(d, heads * self.dk), nn.Linear(d, heads * self.dk), nn.Linear(d, heads * self.dk)
        self.out = nn.Linear(heads * self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, mask):
        b, n, _ = tokens.shape
        split = lambda t: t.view(b, n, self.h, self.dk).transpose(1, 2)        # [days, h, N, dk]
        q, k, v = split(self.q(tokens)), split(self.k(tokens)), split(self.v(tokens))
        s = (q @ k.transpose(-1, -2) / math.sqrt(self.dk)).masked_fill(~mask[:, None, None, :], M.NEG)
        a = self.drop(torch.softmax(s, dim=-1))
        return self.out((a @ v).transpose(1, 2).reshape(b, n, self.h * self.dk))


class STECXAttnLayer(nn.Module):
    """STECLayer 的图分支换成跨币注意力：spatial = W_h x + W_c·broadcast_t(CrossAttn(mean_t x))"""

    def __init__(self, d: int, heads: int, dropout: float, graph_weight: float):
        super().__init__()
        self.attn = M.InterpretableMHA(d, heads, dropout)
        self.xattn = CrossCoinAttention(d, heads, dropout)
        self.w_h = nn.Linear(d, d)
        self.w_c = nn.Linear(d, d, bias=False)
        self.gate = M.GateAddNorm(d, d, dropout)
        self.graph_weight = graph_weight

    def forward(self, x, day_idx, coin_idx, n_days: int, n_nodes: int):
        n, L, d = x.shape
        temporal = self.attn(x, x)
        tokens = x.new_zeros(n_days, n_nodes, d)
        tokens[day_idx, coin_idx] = x.mean(dim=1)
        mask = torch.zeros(n_days, n_nodes, dtype=torch.bool, device=x.device)
        mask[day_idx, coin_idx] = True
        cross = self.xattn(tokens, mask)[day_idx, coin_idx]                   # [n, d]
        spatial = self.w_h(x) + self.w_c(cross).unsqueeze(1)                 # 广播到 L 个时间步
        w = self.graph_weight
        return self.gate(w * spatial + (1 - w) * temporal, x)


class StecTFTXAttn(M.TFT):
    def __init__(self, n_in, n_nodes, cfg):
        super().__init__(n_in, d=cfg['d'], heads=cfg['heads'], dropout=cfg['dropout'], stec=True, n_nodes=n_nodes)
        self.st = STECXAttnLayer(cfg['d'], cfg['heads'], cfg['dropout'], cfg['graph_weight'])


class StecTFTDay(M.TFT):
    """stec_tft 原结构，输出里附带 day_idx（排序损失按决策日分组用；只是输入的索引，不含标签）"""

    def __init__(self, n_in, n_nodes, cfg):
        super().__init__(n_in, d=cfg['d'], heads=cfg['heads'], dropout=cfg['dropout'], stec=True, n_nodes=n_nodes)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        out = super().forward(x, day_idx, coin_idx, n_days)
        out['day'] = day_idx
        return out


def cascade_mse(kind, out, y, ok):
    """与 xs_seq_models.loss_fn 对 stec_tft 的级联监督相同"""
    k, lam = M.CASCADE_SPLIT, M.CASCADE_LAMBDA
    return (lam[0] * M.masked_mse(out['q1'][:, :k], y[:, :k], ok[:, :k])
            + lam[1] * M.masked_mse(out['q2'][:, k:], y[:, k:], ok[:, k:]))


def listnet(score, target, day):
    """ListNet top-1 交叉熵：每个决策日内 −Σ softmax(target)·log_softmax(score)，按日平均。
    target 先在当天做 z 分数（使 softmax 温度不随日波动）；少于 LISTNET_MIN_COINS 个币的日子跳过"""
    tot, n = score.new_zeros(()), 0
    for d in torch.unique(day):
        sel = day == d
        if int(sel.sum()) < LISTNET_MIN_COINS:
            continue
        t = target[sel]
        t = (t - t.mean()) / (t.std() + 1e-8)
        tot = tot - (torch.softmax(t, 0) * torch.log_softmax(score[sel], 0)).sum()
        n += 1
    return tot / max(n, 1)


def rank_loss(kind, out, y, ok):
    full = ok.all(dim=1)                                                     # 7 天标签齐全的币才参与排序
    target = torch.nan_to_num(y).sum(dim=1)
    rank = listnet(out['pred'].sum(dim=1)[full], target[full], out['day'][full])
    return cascade_mse(kind, out, y, ok) + LISTNET_WEIGHT * rank


VARIANTS = {
    'v_stec_xattn': {'build': lambda n_in, n_nodes, cfg: StecTFTXAttn(n_in, n_nodes, cfg), 'loss': cascade_mse},
    'v_stec_rankloss': {'build': lambda n_in, n_nodes, cfg: StecTFTDay(n_in, n_nodes, cfg), 'loss': rank_loss},
}
