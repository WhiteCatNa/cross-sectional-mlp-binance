"""部署一致的夏普损失（预注册设计见 results/xs_sharpe/PREREGISTRATION.md）

上次的 sharpe_net（xs_models.fit_sharpe_net）训练时优化线性去均值权重、每日全额调仓，部署时却只用打分排序（前后 30%、×1/vol30）
再经过族缩放、平滑、不调仓区间。这里让两边一致：

- 部署：LinearSignalEnsemble 只把 Ensemble.xs_score 换成线性映射（当期可交易且打分有限的币上去均值、按 |w| 之和归一），
  其余（族单位波动缩放、组合缩放、净敞口上限、0.5 平滑、不调仓区间、记账）照旧。
- 训练：deploy_sharpe_loss 在损失里模拟同一条链：线性权重 ->（可选）按当期协方差缩放到 10% 事前波动 -> 0.5 指数平滑
  （不可交易的币当期清仓）-> 净收益 = exec·r1 − cost_mult·Σ 成本率·|Δexec|。
  combo 变体模拟部署的四族组合（round5 三族 + 该族，budget={**ROUND5, 'xs': 1}）：该族缩放到 10% 后加上 round5 三族在
  单位波动下的目标权重之和 R5（预先算好、不求导），再缩放到组合目标波动 0.20、净敞口上限，之后平滑、按总仓位扣成本
  （预注册变更记录 1：原先的 net/std + base/std 等风险目标与部署约 1:2 的风险配比不一致）。

已知近似：忽略不调仓区间、持有期漂移与总杠杆上限（见预注册）。"""
import copy
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch

from ensemble_strategy import DEFAULT_CONFIG, RESEARCH_TARGET_VOL, ROUND5, Ensemble
import xs_models
import xs_nn_study

UNIT_VOL = 0.10          # 与 Ensemble 的族单位波动缩放（DEFAULT_CONFIG['unit_vol']）相同
SMOOTH = 0.5             # 与 Ensemble 的目标仓位平滑（DEFAULT_CONFIG['smooth']）相同
MIN_INNER_DAYS = 90      # 早停用的内部验证段至少这么多个决策日
MAX_NET = DEFAULT_CONFIG['max_net']     # 组合净敞口上限（研究评估用的 Ensemble 默认值 0.5）

# 4 个候选变体（事先固定，不做超参搜索）
VARIANTS: Dict[str, dict] = {
    'sharpe_lin': dict(vol_scale=False, cost_mult=1.0, combo=False),
    'sharpe_lin_vs': dict(vol_scale=True, cost_mult=1.0, combo=False),
    'sharpe_lin_vs_c2': dict(vol_scale=True, cost_mult=2.0, combo=False),
    'sharpe_combo': dict(vol_scale=True, cost_mult=1.0, combo=True),
}


# ---------------------------------------------------------------- 部署
def linear_weights(scores: np.ndarray) -> np.ndarray:
    """一个时点的打分 -> 线性多空中性权重：打分有限的币上去均值、按 |w| 之和归一；其余为 0"""
    w = np.zeros(len(scores))
    ok = np.isfinite(scores)
    if ok.sum() < 2:
        return w
    x = scores[ok] - scores[ok].mean()
    a = np.abs(x).sum()
    if a > 0:
        w[ok] = x / a
    return w


class LinearSignalEnsemble(Ensemble):
    """外部打分族改用线性映射（不乘 1/vol30），其余组合机制与 Ensemble 完全相同"""

    def xs_score(self, scores, frac=None):
        def fn(t, c):
            return linear_weights(scores[t, c['idx']])
        return fn


# ---------------------------------------------------------------- 面板行上的部署上下文
def deploy_context(m, p, **ensemble_kwargs):
    """按面板行 b（决策 K 线 p.bars[b]）取 Ensemble.context：
    返回 (trade [B, N] 可交易集合 = 面板 mask ∩ E_t, cov [B, N, N] float32 年化协方差，E_t 之外为 0)"""
    e = Ensemble(m, **ensemble_kwargs)
    B, N = p.mask.shape
    trade = np.zeros((B, N), dtype=bool)
    cov = np.zeros((B, N, N), dtype=np.float32)
    for b, t in enumerate(p.bars):
        c = e.context(t)
        idx = c['idx']
        trade[b, idx] = True
        if len(idx):
            cov[b][np.ix_(idx, idx)] = np.atleast_2d(c['cov'])
    return trade & p.mask, cov


def round5_unit_weights(m, p, trade=None, **ensemble_kwargs) -> np.ndarray:
    """按面板行 b 算 round5 三族在部署组合里的目标权重之和 R5 [B, N]（float32）：
    与 Ensemble.target_weights 的族循环相同（每族成员各缩放到 unit_vol 后平均、再缩放到 unit_vol，乘预算后相加），
    只是不做组合层面的缩放。只用 <= bars[b] 的数据。给了 trade 时检查 R5 只落在可交易集合里"""
    e = Ensemble(m, budget=ROUND5, **ensemble_kwargs)
    out = np.zeros(p.mask.shape, dtype=np.float32)
    for b, t in enumerate(p.bars):
        c = e.context(t)
        if len(c['idx']) < 2:
            continue
        unit = lambda x: e.scale(x, c['cov'], e.unit_vol, max_gross=10.0)
        total = np.zeros(len(c['idx']))
        for name, members in e.families.items():
            k = e.budget.get(name, 0.0)
            if k:
                total += k * unit(sum(unit(fn(t, c)) for fn in members) / len(members))
        out[b, c['idx']] = total
    if trade is not None and (out[~trade] != 0).any():
        raise ValueError("round5 的目标权重落在了面板可交易集合之外（E_t 应是面板 mask 的子集）")
    return out


def round5_returns(m, p, end, target_vol: float = RESEARCH_TARGET_VOL) -> np.ndarray:
    """round5 在每个面板决策日的已实现净收益（一条从数据起点到 end 的连续回测）；没有决策的日期为 NaN。
    只用于 --check-consistency 里对照原先的等风险 combo 目标"""
    df = Ensemble(m, target_vol=target_vol).run((None, end))
    s = pd.Series(df['net'].values, index=pd.DatetimeIndex(df['timestamp']))
    return s.reindex(p.timestamps).values


# ---------------------------------------------------------------- 可微的部署模拟
def vol_scale(w: torch.Tensor, cov: torch.Tensor, target: float = UNIT_VOL) -> torch.Tensor:
    """w_t ← w_t × target / sqrt(w_tᵀ Σ_t w_t)（与 Ensemble.scale 相同的下限 1e-12，不含总杠杆上限）"""
    var = torch.einsum('bn,bnm,bm->b', w, cov, w)
    return w * (target / var.clamp(min=1e-12).sqrt()).unsqueeze(1)


def cap_net(w: torch.Tensor, max_net: Optional[float] = MAX_NET) -> torch.Tensor:
    """与 Ensemble.cap_net 相同：净敞口超过 ±max_net 时按比例缩小多头（或空头）一侧"""
    if max_net is None:
        return w
    net = w.sum(dim=1, keepdim=True)
    longs = w.clamp(min=0).sum(dim=1, keepdim=True)
    shorts = (-w).clamp(min=0).sum(dim=1, keepdim=True)
    fl = torch.where(net > max_net, (longs - (net - max_net)).clamp(min=0) / longs.clamp(min=1e-12),
                     torch.ones_like(net))
    fs = torch.where(net < -max_net, (shorts - (-net - max_net)).clamp(min=0) / shorts.clamp(min=1e-12),
                     torch.ones_like(net))
    return torch.where(w > 0, w * fl, w * fs)


def smooth_exec(w: torch.Tensor, trade: torch.Tensor, smooth: float = SMOOTH) -> torch.Tensor:
    """exec_t = smooth·w_t + (1−smooth)·1[可交易]·exec_{t−1}，exec_0 = w_0（不可交易的币当期清仓，与 Ensemble._decide 一致）。
    线性递推用并行前缀扫描精确计算（log2(T) 步），可微"""
    T = w.shape[0]
    a = (1 - smooth) * trade.to(w.dtype)
    a = torch.cat([torch.zeros_like(a[:1]), a[1:]])
    x = torch.cat([w[:1], smooth * w[1:]])
    d = 1
    while d < T:
        x = torch.cat([x[:d], x[d:] + a[d:] * x[:-d]])
        a = torch.cat([a[:d], a[d:] * a[:-d]])
        d *= 2
    return x


def target_weights(scores, trade, cov=None, vol_target: Optional[float] = None, r5=None,
                   combo_vol: float = RESEARCH_TARGET_VOL, max_net: Optional[float] = MAX_NET) -> torch.Tensor:
    """部署的目标权重（平滑之前）。scores 的 NaN 视为不持仓（部署里打分缺失的币目标为 0，但仍可交易）。
    r5 为 None：该族线性权重（可选缩放到 vol_target）；
    r5 [T, N]：部署的四族组合 cap_net(scale(scale(线性, vol_target) + R5, combo_vol), max_net)"""
    finite = torch.isfinite(scores)
    s = torch.where(finite, scores, torch.zeros_like(scores))
    w = xs_models.portfolio_weights(s, trade & finite)
    if vol_target is not None:
        w = vol_scale(w, cov, vol_target)
    if r5 is not None:
        if vol_target is None:
            raise ValueError("combo 模拟需要先把该族缩放到单位波动（vol_target）")
        w = cap_net(vol_scale(w + r5, cov, combo_vol), max_net)
    return w


def simulate_net(scores, trade, r1, cost, cov=None, vol_target: Optional[float] = None,
                 cost_mult: float = 1.0, smooth: float = SMOOTH, parts: bool = False, r5=None,
                 combo_vol: float = RESEARCH_TARGET_VOL, max_net: Optional[float] = MAX_NET):
    """连续决策日上的部署模拟：返回逐日净收益 [T]（parts=True 时返回 (净收益, 毛收益, 成本, 换手)）。
    scores [T, N] 可含 NaN（该币目标为 0）；trade [T, N] 可交易集合（之外的币当期清仓）；r1 [T, N] 未来 1 天总收益（NaN 视为 0）；
    cost [T, N] 单边成本率；cov [T, N, N] 只在 vol_target 不为 None 时使用；r5 见 target_weights（combo）"""
    w = target_weights(scores, trade, cov, vol_target, r5, combo_vol, max_net)
    ex = smooth_exec(w, trade, smooth)
    dw = torch.cat([ex[:1], ex[1:] - ex[:-1]]).abs()
    r1 = torch.where(torch.isfinite(r1), r1, torch.zeros_like(r1))
    gross = (ex * r1).sum(dim=1)
    c = (dw * cost).sum(dim=1)
    net = gross - cost_mult * c
    return (net, gross, c, dw.sum(dim=1)) if parts else net


def sharpe_loss(x: torch.Tensor) -> torch.Tensor:
    return -(x.mean() / x.std().clamp(min=1e-8))


def deploy_sharpe_loss(scores, trade, r1, cost, cov=None, vol_target: Optional[float] = None,
                       cost_mult: float = 1.0, r5: Optional[torch.Tensor] = None) -> torch.Tensor:
    """部署一致的夏普损失（负值）。r5 不为 None 时为部署的四族组合（round5 + 该族）净收益的夏普"""
    return sharpe_loss(simulate_net(scores, trade, r1, cost, cov, vol_target, cost_mult, r5=r5))


# ---------------------------------------------------------------- 训练
def split_rows_min(p, refit: pd.Timestamp, h: int = 1, inner: float = xs_nn_study.INNER_VAL,
                   min_days: int = MIN_INNER_DAYS):
    """xs_nn_study.split_rows 的口径（标签在 refit 之前完全可知、当期至少 MIN_LIST 个有效币、清除重叠标签），
    但内部验证段取最后 max(inner 比例, min_days) 个日期"""
    known = np.asarray(p.label_end[h] <= refit)
    n_valid = (p.mask & np.isfinite(p.fwd[h])).sum(axis=1)
    n = int((known & (n_valid >= xs_models.MIN_LIST)).sum())
    k = max(n - int(n * (1 - inner)), min_days)
    if n - k < 20:
        raise ValueError(f"{refit:%Y-%m-%d} 之前可用的日期 {n} 个，留出 {k} 个内部验证日后训练段不足 20 个")
    # split_rows 取 cut = rows[int(n·(1−inner'))]；inner' = (k − 0.5)/n 使 int(n − k + 0.5) = n − k，即最后 k 个日期
    tr, va = xs_nn_study.split_rows(p, refit, h, inner=(k - 0.5) / n)
    assert len(va) == k, (len(va), k)
    return tr, va


def block(p, trade, cov, rows, r5=None) -> dict:
    """训练块：在 xs_nn_study.block 之上加可交易集合、协方差与（可选）round5 三族的单位波动目标权重之和"""
    blk = xs_nn_study.block(p, rows, 1)
    blk.update(trade=trade[rows], cov=cov[rows])
    if r5 is not None:
        blk['r5'] = r5[rows]
    return blk


def _tensors(blk, combo: bool):
    r1 = blk['r1']
    out = dict(X=xs_models._t(blk['X']), trade=xs_models._t(blk['trade'], torch.bool),
               r1=xs_models._t(np.where(np.isfinite(r1), r1, 0.0)), cost=xs_models._t(blk['cost']),
               cov=xs_models._t(blk['cov']))
    if combo:
        out['r5'] = xs_models._t(blk['r5'])
    return out


def fit_deploy_sharpe(tr, va, seed=0, vol_scale: bool = True, cost_mult: float = 1.0, combo: bool = False,
                      lr=1e-3, weight_decay=1e-4, steps=500, patience=50) -> Callable:
    """逐币 MLP 38→32→16→1（ReLU、无 dropout），全批 Adam，按内部验证段上的同一损失早停。
    返回 predict(X, mask) -> [B, N] 打分（mask 外为 NaN），附 predict.info = {best_step, best_val, steps}"""
    torch.manual_seed(seed)
    model = xs_models.PerCoin(xs_models._mlp([tr['X'].shape[2], 32, 16], dropout=0.0))
    T, V = _tensors(tr, combo), _tensors(va, combo)
    vt = UNIT_VOL if vol_scale else None

    def loss(d):
        return deploy_sharpe_loss(model(d['X']), d['trade'], d['r1'], d['cost'], d['cov'], vt, cost_mult,
                                  d.get('r5'))

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_loss, best_step, bad, step = copy.deepcopy(model.state_dict()), np.inf, 0, 0, 0
    for step in range(1, steps + 1):
        model.train()
        l = loss(T)
        opt.zero_grad()
        l.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss(V))
        if vl < best_loss - 1e-6:
            best, best_loss, best_step, bad = copy.deepcopy(model.state_dict()), vl, step, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)

    def predict(X, mask):
        return xs_models._predict_list(model, X, mask)
    predict.info = {'best_step': best_step, 'best_val': best_loss, 'steps': step}
    return predict


def fit_variant(name: str, tr, va, seed=0) -> Callable:
    return fit_deploy_sharpe(tr, va, seed=seed, **VARIANTS[name])
