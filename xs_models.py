"""横截面预测模型（每个模型对应一篇文献，超参数事先固定，见 results/xs_nn/PREREGISTRATION.md）

- ridge        Gu-Kelly-Xiu (2020) 的惩罚线性基准：排名特征上的岭回归
- nn3          Gu-Kelly-Xiu (2020) 的 NN3：32-16-8、ReLU、BatchNorm、L1 惩罚、Adam、早停；MSE 于横截面标准化收益
- listnet      Poh-Lim-Zohren-Roberts (2021) 排序学习：两层 MLP 打分，按时点的 ListNet 列表损失，标签为五分位组
- attn_listnet Poh 等 (2022) / FEN (2022) 的跨资产自注意力打分 + ListNet 损失
- sharpe_net   Zhang-Zohren-Roberts (2020) 直接最大化组合夏普；按 Jensen-Kelly-Malamud-Pedersen 的思路把换手成本放进目标

数据约定：一个"块"是 dict(X [B,N,F], mask [B,N], y [B,N] 标签, r1 [B,N] 未来 1 天总收益, cost [B,N] 单边成本率)，
mask 为 False 或标签缺失的 (时点, 币) 不参与训练。所有模型输出 [B, N] 打分，mask 外为 NaN。
"""
import copy
import warnings
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn

from model import CrossSectionalAttention

MODELS = ('ridge', 'nn3', 'listnet', 'attn_listnet', 'sharpe_net')
RIDGE_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)   # 相对 X'X/n（排名特征的方差约 1/3）
N_BINS = 5            # ListNet 标签：横截面五分位组
MIN_LIST = 5          # 一个时点至少这么多个有效币才参与列表损失 / 秩相关


# ---------------------------------------------------------------- 工具
def xs_zscore(y: np.ndarray, valid: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """逐时点在有效币上做 z 分数（截断在 ±clip）；无效处为 NaN"""
    out = np.full(y.shape, np.nan)
    for b in range(y.shape[0]):
        v = valid[b]
        if v.sum() < 2:
            continue
        x = y[b, v]
        s = x.std()
        out[b, v] = np.clip((x - x.mean()) / s, -clip, clip) if s > 0 else 0.0
    return out


def xs_bins(y: np.ndarray, valid: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """逐时点把标签按横截面排名分成 0..n_bins-1 组；无效处为 NaN"""
    out = np.full(y.shape, np.nan)
    for b in range(y.shape[0]):
        v = np.flatnonzero(valid[b])
        if len(v) < 2:
            continue
        r = np.argsort(np.argsort(y[b, v], kind='stable'), kind='stable')
        out[b, v] = np.floor(n_bins * r / len(v))
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    order = np.argsort(x, kind='stable')
    r[order] = np.arange(len(x))
    # 并列取平均秩
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return sums[inv] / cnt[inv]


def daily_rank_ic(score: np.ndarray, y: np.ndarray, mask: np.ndarray, min_n: int = MIN_LIST) -> np.ndarray:
    """逐时点的 Spearman 秩相关（先排名再算 Pearson）；有效币不足 min_n 的时点为 NaN"""
    out = np.full(score.shape[0], np.nan)
    for b in range(score.shape[0]):
        ok = mask[b] & np.isfinite(score[b]) & np.isfinite(y[b])
        if ok.sum() < min_n:
            continue
        a, c = _rank(score[b, ok]), _rank(y[b, ok])
        if a.std() > 0 and c.std() > 0:
            out[b] = np.corrcoef(a, c)[0, 1]
    return out


def ensemble_scores(preds) -> np.ndarray:
    """多种子集成：每个种子逐时点 z 分数后取平均（打分尺度因种子而异，直接平均会被尺度大的种子主导）"""
    zs = [xs_zscore(p, np.isfinite(p), clip=np.inf) for p in preds]
    stack = np.stack(zs)
    with warnings.catch_warnings():                     # mask 外全为 NaN，均值为空
        warnings.simplefilter('ignore', RuntimeWarning)
        out = np.nanmean(stack, axis=0) if len(zs) > 1 else stack[0]
    return np.where(np.isfinite(preds[0]), out, np.nan)


def _valid(blk) -> np.ndarray:
    return blk['mask'] & np.isfinite(blk['y'])


def _mlp(dims, batchnorm=False, dropout=0.0) -> nn.Sequential:
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(a, b))
        if batchnorm:
            layers.append(nn.BatchNorm1d(b))
        layers.append(nn.ReLU())
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], 1))
    return nn.Sequential(*layers)


class PerCoin(nn.Module):
    """把逐币打分网络套到 [B, N, F] 上：输出 [B, N]"""

    def __init__(self, body: nn.Module):
        super().__init__()
        self.body = body

    def forward(self, x, mask=None):
        b, n, f = x.shape
        return self.body(x.reshape(b * n, f)).reshape(b, n)


def _t(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)


def _predict_list(model, X, mask) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        s = model(_t(X), _t(mask, torch.bool)).numpy().astype(float)
    return np.where(mask, s, np.nan)


def _predictor(model) -> Callable:
    """predict(X, mask)；带 .model，成品（nn_ew_live）把训练好的网络存盘，之后每天只做预测"""
    fn = lambda X, mask: _predict_list(model, X, mask)
    fn.model = model
    return fn


# ---------------------------------------------------------------- ridge
def fit_ridge(tr, va, seed=0) -> Callable:
    v_tr, v_va = _valid(tr), _valid(va)
    Xr, yr = tr['X'][v_tr], xs_zscore(tr['y'], v_tr)[v_tr]
    XtX, Xty = Xr.T @ Xr, Xr.T @ yr
    best, best_ic = None, -np.inf
    for lam in RIDGE_LAMBDAS:
        beta = np.linalg.solve(XtX / len(yr) + lam * np.eye(Xr.shape[1]), Xty / len(yr))
        ic = np.nanmean(daily_rank_ic(va['X'] @ beta, va['y'], v_va))
        if ic > best_ic:
            best, best_ic = beta, ic
    return lambda X, mask: np.where(mask, X @ best, np.nan)


# ---------------------------------------------------------------- nn3（Gu-Kelly-Xiu）
def fit_nn3(tr, va, seed=0, l1=1e-4, lr=1e-3, batch=1024, epochs=100, patience=5) -> Callable:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    v_tr, v_va = _valid(tr), _valid(va)
    Xr, yr = _t(tr['X'][v_tr]), _t(xs_zscore(tr['y'], v_tr)[v_tr])
    Xv, yv = _t(va['X'][v_va]), _t(xs_zscore(va['y'], v_va)[v_va])
    net = _mlp([Xr.shape[1], 32, 16, 8], batchnorm=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    weights = [p for n, p in net.named_parameters() if n.endswith('weight') and p.dim() == 2]
    best, best_loss, bad = None, np.inf, 0
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(yr))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            if len(j) < 2:
                continue
            loss = ((net(Xr[j]).squeeze(-1) - yr[j]) ** 2).mean() + l1 * sum(w.abs().sum() for w in weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(Xv).squeeze(-1) - yv) ** 2).mean())
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(net.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best)
    model = PerCoin(net)
    return _predictor(model)


# ---------------------------------------------------------------- ListNet（Poh 等）
def listnet_loss(scores: torch.Tensor, bins: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """ListNet 的 top-one 交叉熵：−Σ softmax(标签)·log softmax(打分)，只在有效币上；有效币少于 MIN_LIST 的时点不计"""
    keep = valid.sum(dim=1) >= MIN_LIST
    if not keep.any():
        return scores.sum() * 0.0
    s, y, v = scores[keep], bins[keep], valid[keep]
    neg = torch.finfo(s.dtype).min / 2
    p_true = torch.softmax(torch.where(v, y, torch.full_like(y, neg)), dim=1)
    log_p = torch.log_softmax(torch.where(v, s, torch.full_like(s, neg)), dim=1)
    return -(p_true * torch.where(v, log_p, torch.zeros_like(log_p))).sum(dim=1).mean()


def _fit_list(model, tr, va, seed, lr=1e-3, batch=32, epochs=100, patience=10) -> Callable:
    rng = np.random.default_rng(seed)
    blocks = []
    for blk in (tr, va):
        v = _valid(blk)
        rows = np.flatnonzero(v.sum(axis=1) >= MIN_LIST)
        blocks.append((_t(blk['X'][rows]), _t(blk['mask'][rows], torch.bool),
                       _t(np.nan_to_num(xs_bins(blk['y'], v)[rows])), _t(v[rows], torch.bool)))
    (Xr, Mr, Yr, Vr), (Xv, Mv, Yv, Vv) = blocks
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_loss, bad = copy.deepcopy(model.state_dict()), np.inf, 0
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xr))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            loss = listnet_loss(model(Xr[j], Mr[j]), Yr[j], Vr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(listnet_loss(model(Xv, Mv), Yv, Vv))
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return _predictor(model)


def fit_listnet(tr, va, seed=0) -> Callable:
    torch.manual_seed(seed)
    return _fit_list(PerCoin(_mlp([tr['X'].shape[2], 32, 16], dropout=0.2)), tr, va, seed)


def fit_attn_listnet(tr, va, seed=0) -> Callable:
    torch.manual_seed(seed)
    model = CrossSectionalAttention(tr['X'].shape[2], d_model=32, n_heads=4, n_layers=1, dropout=0.1)
    return _fit_list(model, tr, va, seed)


# ---------------------------------------------------------------- 直接最大化夏普（Zhang-Zohren-Roberts / JKMP）
def portfolio_weights(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """打分 -> 多空中性、总杠杆为 1 的权重（可交易币上去均值后按绝对值之和归一）"""
    m = mask.float()
    n = m.sum(dim=1, keepdim=True).clamp(min=1)
    s = (scores - (scores * m).sum(dim=1, keepdim=True) / n) * m
    return s / s.abs().sum(dim=1, keepdim=True).clamp(min=1e-8)


def sharpe_objective(scores, mask, r1, cost) -> torch.Tensor:
    """连续时点序列上的组合夏普（负值作为损失）：收益 = w·r1 − Σ 成本率·|w_t − w_{t−1}|"""
    w = portfolio_weights(scores, mask)
    ret = (w * r1).sum(dim=1)
    dw = torch.cat([w[:1], w[1:] - w[:-1]], dim=0).abs()
    net = ret - (dw * cost).sum(dim=1)
    return -(net.mean() / net.std().clamp(min=1e-8))


def fit_sharpe_net(tr, va, seed=0, lr=1e-3, weight_decay=1e-4, steps=500, patience=50) -> Callable:
    torch.manual_seed(seed)
    model = PerCoin(_mlp([tr['X'].shape[2], 32, 16], dropout=0.1))
    blocks = []
    for blk in (tr, va):
        ok = blk['mask'] & np.isfinite(blk['r1'])
        blocks.append((_t(blk['X']), _t(ok, torch.bool), _t(np.where(ok, blk['r1'], 0.0)), _t(blk['cost'])))
    (Xr, Mr, Rr, Cr), (Xv, Mv, Rv, Cv) = blocks
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_loss, bad = copy.deepcopy(model.state_dict()), np.inf, 0
    for _ in range(steps):
        model.train()
        loss = sharpe_objective(model(Xr), Mr, Rr, Cr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(sharpe_objective(model(Xv), Mv, Rv, Cv))
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return _predictor(model)


FIT: Dict[str, Callable] = {'ridge': fit_ridge, 'nn3': fit_nn3, 'listnet': fit_listnet,
                            'attn_listnet': fit_attn_listnet, 'sharpe_net': fit_sharpe_net}
