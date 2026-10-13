"""第二批横截面模型（2026-10 新算法调研，超参数事先固定，不在验证期上调）

- master      MASTER（Li 等 AAAI 2024，Market-Guided Stock Transformer）：市场信息门控的特征缩放 → 币内时间自注意力 →
              每个时间步的跨币注意力 → 以最后一步为查询的时间聚合 → 线性打分
- itrans      iTransformer（Liu 等 ICLR 2024）用于横截面：每个币的整段回看序列嵌入成一个 token，Transformer 在币之间做注意力，
              输出未来 7 天逐日收益（同 TFT 的路径标签），打分 = 7 期之和
- lgbm_rank   梯度提升树的 LambdaRank 排序（Ke 等 2017；横截面排序的强基准），标签为未来 7 天收益的横截面五分位组
- cae         条件自编码器（Gu-Kelly-Xiu 2021，CA2）：β 网络（特征 → K 个暴露）× 因子网络（特征加权的管理组合收益 → K 个因子）；
              预测 = β·λ，λ 为训练期因子均值

序列模型（master / itrans）的输入与标签沿用 xs_seq（14 个通道、路径标签的横截面 z 分数）；
lgbm_rank / cae 用 xs_features.Panel 的 38 个横截面排名特征。全部输出 [行, 币] 打分，mask 外为 NaN。
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn

from xs_seq import HORIZON, sequences
import xs_models

D, HEADS, DROPOUT = 32, 4, 0.2
LR, BATCH_DAYS, MAX_EPOCHS, PATIENCE, GRAD_CLIP = 1e-3, 16, 40, 5, 1.0
MASTER_LEN = 21                     # MASTER 原文的回看很短（8 步），这里取 21 个决策日
ITRANS_LEN = 63
NEG = -1e9


def _grid(F, mask, rows, L, Yz=None):
    """一批决策日 -> 规整网格：x [R, N, L, C]，m [R, N] 可交易；训练时附 y [R, N, H]、ok [R, N, H]"""
    x = sequences(F, rows, L)
    out = {'x': torch.as_tensor(x), 'm': torch.as_tensor(mask[rows])}
    if Yz is not None:
        y = Yz[rows]
        ok = np.isfinite(y) & mask[rows][:, :, None]
        out['y'] = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32)
        out['ok'] = torch.as_tensor(ok)
    return out


def _attn_mask(m):
    """[B, N] 可交易 -> key_padding_mask（True 为屏蔽）；全屏蔽的行放开第 0 个，避免 softmax 全 -inf"""
    pad = ~m
    allpad = pad.all(dim=1)
    if allpad.any():
        pad = pad.clone()
        pad[allpad, 0] = False
    return pad


# ---------------------------------------------------------------- MASTER
class MASTER(nn.Module):
    """market 向量 = 当天全部可交易币在最后一步上各通道的横截面均值与标准差（2C 维）"""

    def __init__(self, C, L, d=D, heads=HEADS, dropout=DROPOUT, beta=5.0):
        super().__init__()
        self.beta = beta
        self.gate = nn.Linear(2 * C, C)
        self.feat = nn.Linear(C, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.intra = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.inter = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.q = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, 1)

    def forward(self, x, m):
        B, N, L, C = x.shape
        mf = m.float()[:, :, None]
        last = x[:, :, -1, :]
        cnt = mf.sum(1).clamp(min=1)
        mu = (last * mf).sum(1) / cnt
        sd = (((last - mu[:, None]) ** 2 * mf).sum(1) / cnt).sqrt()
        alpha = C * torch.softmax(self.gate(torch.cat([mu, sd], -1)) / self.beta, dim=-1)       # [B, C]
        h = self.feat(x * alpha[:, None, None, :]) + self.pos                                 # [B, N, L, d]
        h = self.intra(h.reshape(B * N, L, -1)).reshape(B, N, L, -1)
        hs = h.permute(0, 2, 1, 3).reshape(B * L, N, -1)                                      # 每个时间步跨币
        pad = _attn_mask(m).repeat_interleave(L, dim=0)
        hs = self.inter(hs, src_key_padding_mask=pad).reshape(B, L, N, -1).permute(0, 2, 1, 3)
        q = self.q(hs[:, :, -1:, :])                                                          # [B, N, 1, d]
        a = torch.softmax((q * hs).sum(-1) / math.sqrt(hs.shape[-1]), dim=-1)                 # [B, N, L]
        z = (a[..., None] * hs).sum(2)
        return self.head(z)                                                                   # [B, N, 1]


# ---------------------------------------------------------------- iTransformer
class ITransformer(nn.Module):
    def __init__(self, C, L, d=D, heads=HEADS, dropout=DROPOUT, layers=2, H=HORIZON):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(L * C, d), nn.Dropout(dropout))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, H)

    def forward(self, x, m):
        B, N, L, C = x.shape
        h = self.emb(x.reshape(B, N, L * C))
        h = self.enc(h, src_key_padding_mask=_attn_mask(m))
        return self.head(self.norm(h))                                                        # [B, N, H]


def _seq_loss(pred, y, ok):
    if pred.shape[-1] == 1:                       # 单输出：标签 = 有效各期 z 分数的均值
        okf = ok.float()
        n = okf.sum(-1)
        tgt = (y * okf).sum(-1) / n.clamp(min=1)
        keep = (n > 0).float()
        return ((pred[..., 0] - tgt) ** 2 * keep).sum() / keep.sum().clamp(min=1)
    okf = ok.float()
    return ((pred - y) ** 2 * okf).sum() / okf.sum().clamp(min=1)


def fit_seq(kind, F, mask, Yz, tr_rows, va_rows, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = F.shape[2]
    L = MASTER_LEN if kind == 'master' else ITRANS_LEN
    model = MASTER(C, L) if kind == 'master' else ITransformer(C, L)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    va = [_grid(F, mask, va_rows[i:i + 32], L, Yz) for i in range(0, len(va_rows), 32)]
    best, best_loss, bad, epochs = copy.deepcopy(model.state_dict()), np.inf, 0, 0
    for _ in range(MAX_EPOCHS):
        epochs += 1
        model.train()
        perm = rng.permutation(tr_rows)
        for i in range(0, len(perm), BATCH_DAYS):
            b = _grid(F, mask, np.sort(perm[i:i + BATCH_DAYS]), L, Yz)
            if not b['ok'].any():
                continue
            loss = _seq_loss(model(b['x'], b['m']), b['y'], b['ok'])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            num = den = 0.0
            for b in va:
                w = float(b['ok'].sum())
                num += float(_seq_loss(model(b['x'], b['m']), b['y'], b['ok'])) * w
                den += w
            vl = num / max(den, 1.0)
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best)
    model.eval()

    def predict(rows):
        out = np.full((len(rows), mask.shape[1]), np.nan)
        with torch.no_grad():
            for i in range(0, len(rows), 32):
                b = _grid(F, mask, rows[i:i + 32], L)
                s = model(b['x'], b['m']).sum(-1).numpy().astype(float)
                out[i:i + 32] = np.where(mask[rows[i:i + 32]], s, np.nan)
        return out

    predict.epochs = epochs
    return predict


# ---------------------------------------------------------------- LightGBM LambdaRank
def fit_lgbm_rank(tr, va, seed=0):
    import lightgbm as lgb

    def ds(blk):
        v = xs_models._valid(blk)
        rows = np.flatnonzero(v.sum(axis=1) >= xs_models.MIN_LIST)
        bins = xs_models.xs_bins(blk['y'], v)
        X, y, g = [], [], []
        for r in rows:
            c = np.flatnonzero(v[r])
            X.append(blk['X'][r, c])
            y.append(bins[r, c].astype(int))
            g.append(len(c))
        return np.vstack(X), np.concatenate(y), g

    Xr, yr, gr = ds(tr)
    Xv, yv, gv = ds(va)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[10], learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                  seed=seed, num_threads=1, verbose=-1, label_gain=list(range(xs_models.N_BINS)))
    dtr = lgb.Dataset(Xr, yr, group=gr)
    dva = lgb.Dataset(Xv, yv, group=gv, reference=dtr)
    booster = lgb.train(params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])

    def predict(X, mask):
        B, N, Fd = X.shape
        s = booster.predict(X.reshape(B * N, Fd), num_iteration=booster.best_iteration).reshape(B, N)
        return np.where(mask, s, np.nan)
    return predict


# ---------------------------------------------------------------- 条件自编码器（CA2）
class CAE(nn.Module):
    def __init__(self, P, K=5, dropout=0.1):
        super().__init__()
        self.beta = nn.Sequential(nn.Linear(P, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(32, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, K))
        self.factor = nn.Linear(P, K)

    def betas(self, X):
        B, N, P = X.shape
        return self.beta(X.reshape(B * N, P)).reshape(B, N, -1)

    def forward(self, X, valid, r):
        """管理组合收益 x_t = X_t' r_t / n_t（只用有效币）→ 因子 f_t；重构 r̂ = β f"""
        vf = valid.float()
        man = torch.einsum('bnp,bn->bp', X, r * vf) / vf.sum(1, keepdim=True).clamp(min=1)
        f = self.factor(man)
        return (self.betas(X) * f[:, None, :]).sum(-1), f


def fit_cae(tr, va, seed=0, lr=1e-3, batch=32, epochs=100, patience=10, l1=1e-5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    blocks = []
    for blk in (tr, va):
        v = xs_models._valid(blk)
        rows = np.flatnonzero(v.sum(axis=1) >= xs_models.MIN_LIST)
        y = np.nan_to_num(xs_models.xs_zscore(blk['y'], v))
        blocks.append((xs_models._t(blk['X'][rows]), xs_models._t(v[rows], torch.bool), xs_models._t(y[rows])))
    (Xr, Vr, Yr), (Xv, Vv, Yv) = blocks
    model = CAE(Xr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def loss_of(X, V, Y):
        pred, _ = model(X, V, Y)
        vf = V.float()
        return ((pred - Y) ** 2 * vf).sum() / vf.sum().clamp(min=1)

    best, best_loss, bad = copy.deepcopy(model.state_dict()), np.inf, 0
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xr))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            if len(j) < 2:
                continue
            loss = loss_of(Xr[j], Vr[j], Yr[j]) + l1 * sum(p.abs().sum() for n, p in model.named_parameters()
                                                           if n.endswith('weight') and p.dim() == 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_of(Xv, Vv, Yv))
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        _, f = model(Xr, Vr, Yr)
        lam = f.mean(0)                                    # 因子风险溢价 = 训练期因子均值

    def predict(X, mask):
        with torch.no_grad():
            s = (model.betas(xs_models._t(X)) * lam).sum(-1).numpy().astype(float)
        return np.where(mask, s, np.nan)
    return predict


PANEL_FIT = {'lgbm_rank': fit_lgbm_rank, 'cae': fit_cae}
SEQ_KINDS = ('master', 'itrans')


# ---------------------------------------------------------------- 第二轮：TFT 结构不变，换训练目标
# tft_ic       按日的横截面 Pearson 相关（IC）作为损失：打分 = 7 期预测之和，标签 = 有效各期 z 分数之和
# tft_listnet  按日的 ListNet 列表损失，标签为 7 期 z 分数之和的横截面五分位组
# tft_sharpe   端到端：打分 → 多空中性、总杠杆 1 的权重 → 次日净收益（扣换手成本）→ 最大化一段连续日期上的夏普
TFT_OBJ = ('tft_ic', 'tft_listnet', 'tft_sharpe')
SHARPE_BLOCK = 32                    # tft_sharpe 每批取连续 32 个决策日（换手要用到前一天的权重）


def _day_grid(v, day, coin, n_days, N, fill=0.0):
    g = v.new_full((n_days, N), fill)
    g[day, coin] = v
    return g


def _ic_loss(score, tgt, ok_day):
    """score/tgt [days, N]，ok_day [days, N]：逐日加权 Pearson 相关的负均值（有效币少于 MIN_LIST 的日子不计）"""
    m = ok_day.float()
    n = m.sum(1)
    keep = n >= xs_models.MIN_LIST
    if not keep.any():
        return score.sum() * 0.0
    s, t, m, n = score[keep], tgt[keep], m[keep], n[keep]
    sc = (s - (s * m).sum(1, keepdim=True) / n[:, None]) * m
    tc = (t - (t * m).sum(1, keepdim=True) / n[:, None]) * m
    corr = (sc * tc).sum(1) / ((sc ** 2).sum(1).sqrt() * (tc ** 2).sum(1).sqrt()).clamp(min=1e-8)
    return -corr.mean()


def fit_tft_obj(kind, F, mask, Yz, Y1, cost, tr_rows, va_rows, seed=0):
    """Y1 [B, N] 次日做多总收益（tft_sharpe 用），cost [B, N] 单边成本率"""
    import xs_seq_models as S
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = S.build('tft', F.shape[2], mask.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=S.LR)
    N = mask.shape[1]

    def batch(rows, train=True):
        b = S.make_batch(F, mask, rows, Yz if kind != 'tft_sharpe' else None)
        if kind == 'tft_sharpe':
            b['r1'] = torch.as_tensor(np.nan_to_num(Y1[rows]), dtype=torch.float32)
            b['okr'] = torch.as_tensor(mask[rows] & np.isfinite(Y1[rows]))
            b['cost'] = torch.as_tensor(cost[rows], dtype=torch.float32)
        return b

    def loss_of(b):
        pred = S._forward(model, b)['pred']                                      # [n, H]
        nd = b['n_days']
        if kind == 'tft_sharpe':
            s = _day_grid(pred.sum(1), b['day'], b['coin'], nd, N)
            w = xs_models.portfolio_weights(s, b['okr'])
            ret = (w * b['r1']).sum(1)
            dw = torch.cat([w[:1] * 0, w[1:] - w[:-1]], 0).abs()                 # 批内第一天不计换手
            net = ret - (dw * b['cost']).sum(1)
            return -(net.mean() / net.std().clamp(min=1e-8))
        okf = b['ok'].float()
        tgt = (torch.nan_to_num(b['y']) * okf).sum(1)
        has = b['ok'].any(1)
        s = _day_grid(pred.sum(1), b['day'], b['coin'], nd, N)
        t = _day_grid(tgt, b['day'], b['coin'], nd, N)
        okd = _day_grid(has, b['day'], b['coin'], nd, N, False)
        if kind == 'tft_ic':
            return _ic_loss(s, t, okd)
        t_np = np.where(okd.numpy(), t.numpy(), np.nan)
        bins = torch.as_tensor(np.nan_to_num(xs_models.xs_bins(t_np, okd.numpy())), dtype=torch.float32)
        return xs_models.listnet_loss(s, bins, okd)

    if kind == 'tft_sharpe':
        va_batches = [batch(va_rows[i:i + 64]) for i in range(0, len(va_rows), 64)]
    else:
        va_batches = [batch(va_rows[i:i + 64]) for i in range(0, len(va_rows), 64)]
    best, best_loss, bad, epochs = copy.deepcopy(model.state_dict()), np.inf, 0, 0
    for _ in range(S.MAX_EPOCHS):
        epochs += 1
        model.train()
        if kind == 'tft_sharpe':                         # 连续日期块，块的起点随机错开
            off = rng.integers(SHARPE_BLOCK)
            starts = np.arange(-off, len(tr_rows), SHARPE_BLOCK)
            chunks = [tr_rows[max(a, 0):a + SHARPE_BLOCK] for a in rng.permutation(starts)]
        else:
            perm = rng.permutation(tr_rows)
            chunks = [np.sort(perm[i:i + S.BATCH_DAYS]) for i in range(0, len(perm), S.BATCH_DAYS)]
        for rows in chunks:
            if len(rows) < 4:
                continue
            b = batch(rows)
            if len(b['day']) == 0:
                continue
            loss = loss_of(b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), S.GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(loss_of(b)) for b in va_batches]))
        if vl < best_loss - 1e-6:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), vl, 0
        else:
            bad += 1
            if bad >= S.PATIENCE:
                break
    model.load_state_dict(best)
    model.eval()

    def predict(rows):
        out = np.full((len(rows), N), np.nan)
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                b = S.make_batch(F, mask, rows[i:i + 64])
                if len(b['day']) == 0:
                    continue
                pr = S._forward(model, b)['pred'].numpy().astype(float)
                out[b['day'].numpy() + i, b['coin'].numpy()] = pr.sum(1)
        return out

    predict.epochs = epochs
    return predict
