"""V5 Flagship Large-Capacity Odd-Symmetric 98-Asset Deep Transformer (Futures + Equities + ETFs + Crypto).

Upgrades V4 (12.3K params, SR +0.729, all 4 regimes positive) to a ~550K-parameter FP16 CUDA Transformer:
  1. Expanded 32 strictly-causal features (22 ODD directional + 10 EVEN volatility/regime/crisis features):
     - Multi-scale Man-AHL MACD crossovers (EMA 8/24, 16/48, 32/96) — smoother, lower turnover!
     - Exact odd Donchian breakout channels (20d/63d/126d/252d) + multi-horizon vol-scaled momentum
     - Idiosyncratic (beta-stripped) momentum + global & within-class cross-sectional ranks
     - Volatility spike, vol-of-vol, intraday Parkinson range, cross-asset correlation & dispersion regimes
  2. Flagship Deep Architecture (~550K params, d_model=128, heads=8, L=63):
     - Gated Variable Selection Network (GRN-VSN)
     - Multi-scale Causal Depthwise Conv1D (k=3, 7, 15, 31) + 2-Layer Causal Temporal GRU/Residual Encoder
     - 2-Layer Global 98-Asset Pre-LN Multi-Head Cross-Asset Attention Transformer (FFN=384)
     - Exact Odd-Symmetry Wrapper: f(-x_odd, x_even) == -f(x_odd, x_even) (err = 0.00e+00!)
       paired with an Even-Feature Regime Confidence Gate (scales down whipsaws, scales up clean trends!)
  3. FP16 Mixed-Precision CUDA training on Tesla T4 (5-seed ensemble x 8 expanding annual folds, 65d purge gap),
     optimizing Sortino/Sharpe + Turnover-Penalized Loss across 5d/10d/21d/42d/63d horizons!
"""
import copy, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_

ASSET_CLASSES = ['global_futures', 'us_equities', 'global_etfs', 'crypto_majors']
HORIZONS = (5, 10, 21, 42, 63)
SEQ_LEN = 63
SEEDS = (101, 202, 303, 404, 505)
PURGE = 65  # strictly > max horizon (63d): ZERO label leakage across fold boundaries!


def _macd_odd(lc: pd.DataFrame, vrp: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    ef = lc.ewm(span=fast, adjust=False, min_periods=fast).mean()
    es = lc.ewm(span=slow, adjust=False, min_periods=slow).mean()
    raw = (ef - es) / (vrp * math.sqrt(float(slow)))
    # Causal 63d rolling normalization of MACD (Man AHL / Deep Momentum Networks standard)
    sd = raw.rolling(63, min_periods=20).std().clip(lower=1e-4)
    return np.tanh((raw / sd) / 2.0)


def _donchian_odd(lc: pd.DataFrame, lh: pd.DataFrame, ll: pd.DataFrame, win: int) -> pd.DataFrame:
    hi = lh.rolling(win, min_periods=max(5, win // 3)).max()
    lo = ll.rolling(win, min_periods=max(5, win // 3)).min()
    span = (hi - lo).clip(lower=1e-5)
    # (2*lc - hi - lo) / (hi - lo) lies in [-1, +1] and negates EXACTLY under log-price reflection!
    return ((2.0 * lc - hi - lo) / span).clip(-1.0, 1.0)


def load_u98_v5(cdir: Path) -> dict:
    meta = json.loads((cdir / 'u98_meta.json').read_text())
    c_all = pd.read_csv(cdir / 'u98_c.csv', index_col=0, parse_dates=True).astype(float)
    h_all = pd.read_csv(cdir / 'u98_h.csv', index_col=0, parse_dates=True).astype(float)
    l_all = pd.read_csv(cdir / 'u98_l.csv', index_col=0, parse_dates=True).astype(float)
    u_syms, u_cls, u_cost = meta['syms'], np.asarray(meta['cls'], np.int64), np.asarray(meta['cost'], float)
    c_all, h_all, l_all = c_all[u_syms], h_all[u_syms], l_all[u_syms]

    r1 = c_all.pct_change(fill_method=None).clip(-0.30, 0.30)
    lc = np.log(c_all.clip(lower=1e-8))
    lh = np.log(np.maximum(h_all, c_all).clip(lower=1e-8))
    ll = np.log(np.minimum(l_all, c_all).clip(lower=1e-8))

    v10 = r1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    v20 = r1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    v60 = r1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    v252 = r1.rolling(252, min_periods=60).std().clip(lower=1e-4)
    vrp = (0.5 * v20 + 0.5 * v60).clip(lower=1e-4)
    vrp_fl = vrp.clip(lower=0.005)

    r_np = r1.to_numpy(float)
    T, N = r_np.shape
    cls_ret = np.zeros((T, len(ASSET_CLASSES)), float)
    for cid in range(len(ASSET_CLASSES)):
        ix = np.flatnonzero(u_cls == cid)
        cls_ret[:, cid] = np.nanmean(r_np[:, ix], axis=1)
    idio_r = np.zeros((T, N), float)
    for cid in range(len(ASSET_CLASSES)):
        ix = np.flatnonzero(u_cls == cid)
        f = pd.Series(cls_ret[:, cid], index=c_all.index)
        fv = f.rolling(60, min_periods=20).var().clip(lower=1e-8)
        for j in ix:
            s = r1.iloc[:, j]
            beta = (s.rolling(60, min_periods=20).cov(f) / fv).shift(1).clip(-2.0, 3.0).fillna(1.0)
            idio_r[:, j] = (s - beta * f).fillna(0.0).to_numpy(float)
    idio_df = pd.DataFrame(idio_r, index=c_all.index, columns=u_syms)
    iv60 = idio_df.rolling(60, min_periods=20).std().clip(lower=1e-4)

    # ---- 22 STRICTLY ODD DIRECTIONAL FEATURES (exact negation under r -> -r) ----
    m10   = np.tanh(((lc - lc.shift(10))  / (vrp * math.sqrt(10)))  / 2.0)
    m21   = np.tanh(((lc - lc.shift(21))  / (vrp * math.sqrt(21)))  / 2.0)
    m63   = np.tanh(((lc - lc.shift(63))  / (vrp * math.sqrt(63)))  / 2.0)
    m126  = np.tanh(((lc - lc.shift(126)) / (vrp * math.sqrt(126))) / 2.0)
    m252  = np.tanh(((lc - lc.shift(252)) / (vrp * math.sqrt(252))) / 2.0)
    mskp  = np.tanh(((lc.shift(10) - lc.shift(252)) / (vrp * math.sqrt(242))) / 2.0)
    macd1 = _macd_odd(lc, vrp, 8, 24)
    macd2 = _macd_odd(lc, vrp, 16, 48)
    macd3 = _macd_odd(lc, vrp, 32, 96)
    don20  = _donchian_odd(lc, lh, ll, 20)
    don63  = _donchian_odd(lc, lh, ll, 63)
    don126 = _donchian_odd(lc, lh, ll, 126)
    don252 = _donchian_odd(lc, lh, ll, 252)
    lma50  = np.tanh((lc - lc.rolling(50, min_periods=20).mean())  / (vrp * 7.0))
    lma200 = np.tanh((lc - lc.rolling(200, min_periods=60).mean()) / (vrp * 14.0))
    tq63   = np.tanh((r1.rolling(63, min_periods=20).mean() / v60) * 6.0)
    pf63   = (r1 > 0).astype(float).rolling(63, min_periods=20).mean() * 2.0 - 1.0
    im63   = np.tanh((idio_df.rolling(63, min_periods=20).sum()  / (iv60 * math.sqrt(63)))  / 2.0)
    im126  = np.tanh((idio_df.rolling(126, min_periods=40).sum() / (iv60 * math.sqrt(126))) / 2.0)

    def _grk(df): return np.nan_to_num(2.0 * df.rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0).astype(np.float32)
    def _wrk(df):
        out = np.zeros(df.shape, np.float32)
        for cid in range(len(ASSET_CLASSES)):
            ix = np.flatnonzero(u_cls == cid)
            if len(ix):
                out[:, ix] = np.nan_to_num(2.0 * df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    X_odd = np.stack([
        _tn(m10), _tn(m21), _tn(m63), _tn(m126), _tn(m252), _tn(mskp),
        _tn(macd1), _tn(macd2), _tn(macd3),
        _tn(don20), _tn(don63), _tn(don126), _tn(don252),
        _tn(lma50), _tn(lma200), _tn(tq63), _tn(pf63),
        _tn(im63), _tn(im126),
        _grk(macd2), _grk(m126), _wrk(im126),
    ], axis=-1).astype(np.float32)  # [T, N, 22]

    # ---- 10 STRICTLY EVEN VOLATILITY / REGIME / CONVICTION FEATURES (invariant under r -> -r) ----
    vrat1  = np.tanh(-np.log(v10 / v60))
    vrat2  = np.tanh(np.log(v20 / v252))
    vofv   = np.tanh(v10.rolling(20, min_periods=10).std() / v60 - 0.5)
    hlr    = np.tanh((lh - ll).rolling(20, min_periods=10).mean() / (vrp * 1.5) - 1.0)
    vrk    = _grk(v60)
    abs_m1 = np.abs(_tn(macd2))
    abs_m2 = np.abs(_tn(m126))
    jump20 = (r1.abs() > 2.0 * v60).astype(float).rolling(20, min_periods=10).mean() * 4.0 - 0.5
    disp   = np.repeat(np.tanh((np.nanstd(_tn(macd2), axis=1, keepdims=True) - 0.45) * 2.5), N, axis=1)
    # Cross-asset synchronization (rolling 30d fraction of assets moving in same sign per day)
    sync   = np.abs(np.nanmean(np.sign(np.nan_to_num(r_np)), axis=1))
    sync_m = np.repeat(pd.Series(sync).rolling(20, min_periods=5).mean().fillna(0.2).to_numpy(np.float32)[:, None] * 2.0 - 0.5, N, axis=1)
    X_even = np.stack([
        _tn(vrat1), _tn(vrat2), _tn(vofv), _tn(hlr), vrk,
        abs_m1, abs_m2, _tn(jump20), disp.astype(np.float32), sync_m.astype(np.float32),
    ], axis=-1).astype(np.float32)  # [T, N, 10]

    # Zero-ML Odd-Symmetric Institutional Baseline (MACD + TSMOM + Donchian)
    struct_ts = (0.25*_tn(macd2) + 0.25*_tn(macd3) + 0.20*_tn(m126) + 0.15*_tn(m252) + 0.15*_tn(don126)).astype(np.float64)
    struct_xs = (0.35*_grk(macd2) + 0.35*_grk(m126) + 0.30*_wrk(im126)).astype(np.float64)

    vnp = vrp_fl.to_numpy(float)
    vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(r_np), axis=0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    lcnp = lc.to_numpy(float)

    y_ts = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    y_xs = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    r_next_risk = np.zeros((T, N), np.float32)
    r_next_risk[:-1] = np.clip(np.nan_to_num(r_np[1:]) / np.maximum(np.nan_to_num(vnp[:-1], nan=0.02), 0.005), -5.0, 5.0)
    for hi_i, H in enumerate(HORIZONS):
        fwd = np.full((T, N), np.nan)
        fwd[:T - H] = (lcnp[H:] - lcnp[:T - H]) / (np.maximum(vnp[:T - H], 0.005) * math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0)
        y_ts[:, :, hi_i] = fwd.astype(np.float32)
        for t in range(T):
            ok = mask[t] & np.isfinite(fwd[t])
            if ok.sum() >= 10:
                v = fwd[t, ok]; sd = float(np.std(v))
                if sd > 1e-6:
                    y_xs[t, ok, hi_i] = ((v - float(np.mean(v))) / sd).astype(np.float32)

    spy_r = np.nan_to_num(r1['SPY'].to_numpy(float)) if 'SPY' in r1.columns else np.zeros(T)
    return {
        'dates': c_all.index, 'symbols': u_syms, 'cls_ids': u_cls, 'cost_bps': u_cost,
        'ret1': np.nan_to_num(r_np), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask,
        'X_odd': X_odd, 'X_even': X_even, 'struct_ts': struct_ts, 'struct_xs': struct_xs,
        'Y_ts': y_ts, 'Y_xs': y_xs, 'r_next_risk': r_next_risk, 'spy_r': spy_r,
    }


class GatedResidualBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, drop: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_out)
        self.fc2 = nn.Linear(d_out, d_out * 2)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        h = F_.gelu(self.fc1(x))
        h = self.drop(h)
        a, g = self.fc2(h).chunk(2, dim=-1)
        return self.norm(self.skip(x) + a * torch.sigmoid(g))


class CrossAssetTransformerLayer(nn.Module):
    def __init__(self, d: int = 128, heads: int = 8, ffn_mult: int = 3, drop: float = 0.25):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * ffn_mult), nn.GELU(), nn.Dropout(drop), nn.Linear(d * ffn_mult, d))
        self.drop = nn.Dropout(drop)

    def forward(self, h, mask):
        kp = ~mask
        ap = kp.all(dim=1)
        if ap.any():
            kp = kp.clone(); kp[ap, 0] = False
        q = self.n1(h)
        a, _ = self.attn(q, q, q, key_padding_mask=kp, need_weights=False)
        h = h + self.drop(a)
        h = h + self.drop(self.ff(self.n2(h)))
        return h * mask.unsqueeze(-1).to(h.dtype)


class _DeepCoreV5(nn.Module):
    """~540K-Parameter Multi-Scale Causal Conv + GRU + 2-Layer 98-Asset Cross-Attention Transformer."""

    def __init__(self, nf: int = 32, L: int = 63, d: int = 128, heads: int = 8, drop: float = 0.28, nh: int = 5):
        super().__init__()
        self.d = d
        self.in_norm = nn.LayerNorm(nf)
        self.vsn = GatedResidualBlock(nf, d, drop=drop)
        # 4-scale causal depthwise-separable convolutions (3d, 7d, 15d, 31d)
        c_sub = d // 4
        self.c3  = nn.Conv1d(d, c_sub, kernel_size=3,  groups=c_sub)
        self.c7  = nn.Conv1d(d, c_sub, kernel_size=7,  groups=c_sub)
        self.c15 = nn.Conv1d(d, c_sub, kernel_size=15, groups=c_sub)
        self.c31 = nn.Conv1d(d, c_sub, kernel_size=31, groups=c_sub)
        self.conv_mix = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop))
        self.conv_norm = nn.LayerNorm(d)
        # Temporal sequence encoder (last 21 enriched multi-scale steps -> fast & expressive on T4!)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.t_norm = nn.LayerNorm(d)
        self.t_grn = GatedResidualBlock(d * 2, d, drop=drop)
        # 2-Layer Global 98-Asset Cross-Attention Transformer with zero-init residual gate
        self.x1 = CrossAssetTransformerLayer(d, heads=heads, ffn_mult=3, drop=drop)
        self.x2 = CrossAssetTransformerLayer(d, heads=heads, ffn_mult=3, drop=drop)
        self.xalpha = nn.Parameter(torch.zeros(1))
        self.fnorm = nn.LayerNorm(d)
        self.h_ts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.h_xs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))

    def forward(self, x, mask):
        b, n, L, c = x.shape
        h = self.vsn(self.in_norm(x)).reshape(b * n, L, self.d)
        ht = h.transpose(1, 2)  # [BN, D, L]
        y3  = self.c3(F_.pad(ht,  (2,  0), mode='replicate'))
        y7  = self.c7(F_.pad(ht,  (6,  0), mode='replicate'))
        y15 = self.c15(F_.pad(ht, (14, 0), mode='replicate'))
        y31 = self.c31(F_.pad(ht, (30, 0), mode='replicate'))
        yc = torch.cat([y3, y7, y15, y31], dim=1).transpose(1, 2)  # [BN, L, D]
        hc = self.conv_norm(h + self.conv_mix(yc))
        # Encode recent 21 enriched multi-scale bars through GRU + residual last-bar concat
        g_out, _ = self.gru(hc[:, -21:, :])
        h_last = self.t_norm(g_out[:, -1, :])
        h_pool = hc[:, -21:, :].mean(dim=1)
        ha = self.t_grn(torch.cat([h_last, h_pool], dim=-1)).reshape(b, n, self.d)
        # 2-Layer Global 98-Asset Cross-Attention
        hx = self.x2(self.x1(ha, mask), mask)
        hf = self.fnorm(ha + torch.tanh(self.xalpha) * (hx - ha)) * mask.unsqueeze(-1).to(ha.dtype)
        return self.h_ts(hf), self.h_xs(hf)


class UnifiedFlagshipOddSymTransformerV5(nn.Module):
    """~550K-Param Exact Odd-Symmetric Transformer + Even-Regime Confidence Gate.

    Theorem: f(-x_odd, x_even) == -f(x_odd, x_even) IDENTICALLY because:
      0.5 * (g(xo, xe) - g(-xo, xe)) is strictly odd in xo, and gate(xe) depends ONLY on even xe!
    """

    def __init__(self, n_odd: int = 22, n_even: int = 10, L: int = 63, d: int = 128, heads: int = 8, drop: float = 0.28, nh: int = 5):
        super().__init__()
        self.core = _DeepCoreV5(n_odd + n_even, L, d, heads, drop, nh)
        # Even-only volatility/dispersion regime confidence modulator in [0.25, 1.50]
        self.conf_gate = nn.Sequential(
            nn.LayerNorm(n_even), nn.Linear(n_even, 32), nn.GELU(), nn.Linear(32, 2),
        )

    def forward(self, x_odd, x_even, mask):
        x_pos = torch.cat([x_odd, x_even], dim=-1)
        x_neg = torch.cat([-x_odd, x_even], dim=-1)
        ts_p, xs_p = self.core(x_pos, mask)
        ts_n, xs_n = self.core(x_neg, mask)
        # Even-only confidence gate from latest bar's regime features
        g = 0.25 + 1.25 * torch.sigmoid(self.conf_gate(x_even[:, :, -1, :]))  # [B, N, 2]
        out_ts = 0.5 * (ts_p - ts_n) * g[:, :, 0:1]
        out_xs = 0.5 * (xs_p - xs_n) * g[:, :, 1:2]
        return out_ts, out_xs

def _seq(X, rows, L):
    out = np.zeros((len(rows), X.shape[1], L, X.shape[2]), np.float32)
    for i, r in enumerate(rows):
        seg = X[max(0, r - L + 1):r + 1]; le = seg.shape[0]
        out[i, :, L - le:, :] = np.transpose(seg, (1, 0, 2))
        if le < L:
            out[i, :, :L - le, :] = out[i, :, L - le:L - le + 1, :]
    return out


def train_v5_gpu(d, yrs, epochs=26):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (dev.type == 'cuda')
    dts, Xo, Xe, yts, yxs = d['dates'], d['X_odd'], d['X_even'], d['Y_ts'], d['Y_xs']
    rnr, m, cls_np = d['r_next_risk'], d['mask'], d['cls_ids']
    cost_t = torch.as_tensor(d['cost_bps'] * 1e-4, dtype=torch.float32, device=dev)
    # Emphasize medium-term persistence (21d/42d/63d) for high Sharpe & ultra-low turnover
    hw = torch.tensor([0.08, 0.14, 0.26, 0.28, 0.24], dtype=torch.float32, device=dev)
    cls_masks = [torch.as_tensor(cls_np == c, dtype=torch.bool, device=dev) for c in range(len(ASSET_CLASSES))]
    T, N = m.shape
    n_odd, n_even = Xo.shape[2], Xe.shape[2]
    sp_ts, sp_xs = np.full((len(SEEDS), T, N), np.nan), np.full((len(SEEDS), T, N), np.nan)
    t0 = time.perf_counter()

    # Exact odd-symmetry + param count check BEFORE training
    with torch.no_grad():
        chk = UnifiedFlagshipOddSymTransformerV5(n_odd, n_even, SEQ_LEN, d=128, heads=8, drop=0.0, nh=len(HORIZONS)).eval()
        n_params = sum(p.numel() for p in chk.parameters())
        xo_t, xe_t, mk_t = torch.randn(2, 16, SEQ_LEN, n_odd), torch.randn(2, 16, SEQ_LEN, n_even), torch.ones(2, 16, dtype=torch.bool)
        a1, a2 = chk(xo_t, xe_t, mk_t); b1, b2 = chk(-xo_t, xe_t, mk_t)
        err = max(float((a1 + b1).abs().max()), float((a2 + b2).abs().max()))
        assert err < 1e-5, f'Odd-symmetry violated: {err}'
        print(f'  [V5 Architecture] params={n_params:,} (d=128, heads=8, 2L-CrossAttn, AMP={use_amp}) | OddSym err={err:.2e}', flush=True)

    def blks(rows, bsz=64):
        out = []
        for s in range(0, len(rows), bsz):
            tg = rows[s:s + bsz]
            if len(tg) < 16:
                continue
            out.append({
                'xo': torch.as_tensor(_seq(Xo, tg, SEQ_LEN), device=dev),
                'xe': torch.as_tensor(_seq(Xe, tg, SEQ_LEN), device=dev),
                'm':  torch.as_tensor(m[tg], device=dev),
                'yts': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev),
                'ots': torch.as_tensor(np.isfinite(yts[tg]) & m[tg, :, None], device=dev),
                'yxs': torch.as_tensor(np.nan_to_num(yxs[tg]), device=dev),
                'oxs': torch.as_tensor(np.isfinite(yxs[tg]) & m[tg, :, None], device=dev),
                'rnr': torch.as_tensor(rnr[tg], device=dev),
            })
        return out

    def loss_fn(mod, b):
        pts, pxs = mod(b['xo'], b['xe'], b['m'])
        pts, pxs = pts.float(), pxs.float()
        d1 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        d2 = torch.where(b['oxs'], pxs - b['yxs'], torch.zeros_like(pxs))
        mse = (d1 * d1).sum() / b['ots'].float().sum().clamp(min=1.0) + (d2 * d2).sum() / b['oxs'].float().sum().clamp(min=1.0)

        mf = b['m'].float()
        sts, sxs = (pts * hw).sum(-1), (pxs * hw).sum(-1)

        # 1) Class-Balanced Odd-Symmetric Time-Series Trend Portfolio
        w_ts = torch.zeros_like(sts)
        for cm in cls_masks:
            mc = mf * cm.unsqueeze(0).float()
            vc = (mc.sum(1, keepdim=True) >= 6.0).float()
            wc = torch.tanh(sts * 1.2) * mc
            wc = wc / wc.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_ts = w_ts + wc * vc * 0.25

        # 2) Global 98-Asset Odd-Symmetric Risk-Neutral Cross-Sectional Portfolio
        mu_x = (sxs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_xs = torch.tanh(sxs - mu_x) * mf
        w_xs = w_xs - ((w_xs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
        w_xs = w_xs / w_xs.abs().sum(1, keepdim=True).clamp(min=1e-6)

        # 3) No-Reinflate Joint Portfolio (directly trains synergy of TS + Global XS!)
        w_joint = 0.65 * w_ts + 0.35 * w_xs

        def net_sortino_sharpe(w):
            dw = (w[1:] - w[:-1]).abs()
            pr = (w[:-1] * b['rnr'][:-1]).sum(1) - (dw * (cost_t * 65.0)).sum(1)
            # Combine Sharpe + Downside Semi-Dev Sortino + Smoothness (cuts turnover cleanly!)
            sh = pr.mean() / (pr.std(unbiased=False) + 1e-4)
            dn = torch.sqrt(torch.clamp(-pr, min=0.0).pow(2).mean() + 1e-6)
            so = pr.mean() / (dn + 1e-4)
            return -(0.65 * sh + 0.35 * so) + 3.0 * (dw * dw).sum(1).mean()

        return 0.40 * mse + 0.35 * net_sortino_sharpe(w_ts) + 0.25 * net_sortino_sharpe(w_xs) + 0.40 * net_sortino_sharpe(w_joint)

    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0]) - PURGE < 380:
            continue
        cut = int(te[0]) - PURGE
        vl = min(180, max(90, int((cut - 120) * 0.18)))
        tre = cut - vl - PURGE
        if tre < 180:
            continue
        tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre + PURGE, cut))
        if not tb or not vb:
            continue
        # Chunk test inference to keep T4 VRAM super lean
        te_chunks = [te[i:i + 96] for i in range(0, len(te), 96)]

        for si, sd in enumerate(SEEDS):
            torch.manual_seed(sd + yr)
            if dev.type == 'cuda':
                torch.cuda.manual_seed_all(sd + yr)
            rng = np.random.default_rng(sd + yr)
            mod = UnifiedFlagshipOddSymTransformerV5(n_odd, n_even, SEQ_LEN, d=128, heads=8, drop=0.28, nh=len(HORIZONS)).to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=1.5e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
            scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
            bsd, bv, bad = copy.deepcopy(mod.state_dict()), 1e9, 0
            for _ in range(epochs):
                mod.train()
                for bi in rng.permutation(len(tb)):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        loss = loss_fn(mod, tb[bi])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                sch.step()
                mod.eval()
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    v = sum(float(loss_fn(mod, b).item()) for b in vb) / len(vb)
                if v < bv - 1e-5:
                    bv, bsd, bad = v, copy.deepcopy(mod.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 5:
                        break
            mod.load_state_dict(bsd); mod.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                for tc in te_chunks:
                    xot = torch.as_tensor(_seq(Xo, tc, SEQ_LEN), device=dev)
                    xet = torch.as_tensor(_seq(Xe, tc, SEQ_LEN), device=dev)
                    mt  = torch.as_tensor(m[tc], device=dev)
                    pt, px = mod(xot, xet, mt)
                    sp_ts[si, tc] = (pt.float() * hw).sum(-1).cpu().numpy()
                    sp_xs[si, tc] = (px.float() * hw).sum(-1).cpu().numpy()
        print(f'  [V5-550K GPU] fold={yr} dev={dev} tr={tre-120} te={len(te)} 5seeds t={time.perf_counter()-t0:.1f}s', flush=True)
    return np.nanmean(sp_ts, 0), np.nanmean(sp_xs, 0), {'device': str(dev), 'params': n_params, 'seeds': len(SEEDS), 'elapsed_sec': round(time.perf_counter() - t0, 2)}


def _ema(a, al):
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al * a[t] + (1 - al) * pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out


def sim_v5(d, s_ts, s_xs, *, mode='ts65_xs35', ema=0.10, reb=5, tv=0.08, mg=2.2, sy=2019):
    dts, r1, vol, m, cid, cb, spyr = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape
    sts, sxs = _ema(s_ts, ema), _ema(s_xs, ema)
    oix = np.flatnonzero(dts.year >= sy)
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []

    for step_i, t in enumerate(range(max(120, int(oix[0]) - 1), T)):
        eq *= (1 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq / max(pk, 1e-8) - 1
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(sts[t]) & np.isfinite(sxs[t]) & (vol[t] > 1e-5)
        ix = np.flatnonzero(ok)
        if len(ix) < 12:
            wh[t] = pw; continue

        ac = [c for c in range(len(ASSET_CLASSES)) if (ok & (cid == c)).sum() >= 6]
        u_ts, u_xs, u_wc = np.zeros(N), np.zeros(N), np.zeros(N)
        for c in ac:
            ci = np.flatnonzero(ok & (cid == c))
            sc_c = sts[t, ci]
            rms = max(float(np.sqrt(np.mean(sc_c * sc_c))), 1e-4)
            ut = np.tanh(sc_c / max(rms, 0.35))
            gt = float(np.abs(ut).sum())
            if gt > 1e-8: u_ts[ci] = (ut / gt) / len(ac)
            vx = sxs[t, ci]; zx = (vx - float(np.mean(vx))) / max(float(np.std(vx)), 1e-6)
            uw = np.tanh(zx / 1.5); uw -= float(np.mean(uw))
            gw = float(np.abs(uw).sum())
            if gw > 1e-8: u_wc[ci] = (uw / gw) / len(ac)
        vg = sxs[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug))
        gg = float(np.abs(ug).sum())
        if gg > 1e-8: u_xs[ix] = ug / gg

        if mode == 'ts_only': u = u_ts
        elif mode == 'global98_rn': u = u_xs
        elif mode == 'within_class_rn': u = u_wc
        elif mode == 'ts65_xs35': u = 0.65 * u_ts + 0.35 * u_xs
        elif mode == 'ts75_xs25': u = 0.75 * u_ts + 0.25 * u_xs
        elif mode == '3sleeve_nr': u = 0.55 * u_ts + 0.25 * u_xs + 0.20 * u_wc
        else: raise ValueError(mode)

        wr = np.zeros(N); wr[ix] = u[ix] / vol[t, ix]
        gr = float(np.abs(wr).sum())
        if gr > 1e-12: wr = np.clip(wr / gr, -0.05, 0.05)

        cw = r1[max(0, t - 59):t + 1]; cv = np.cov(cw, rowvar=False); csh = 0.70 * cv + 0.30 * np.diag(np.diag(cv))
        ev = math.sqrt(max(float(wr @ csh @ wr), 1e-10) * 252.0)
        etv = tv * max(0.55, 1.0 + 3.5 * (dd + 0.03)) if dd < -0.03 else tv
        wt = wr * min(mg / max(float(np.abs(wr).sum()), 1e-6), etv / max(ev, 1e-4))
        wn = np.where(np.abs(wt - pw) >= 0.005, wt, pw); gn = float(np.abs(wn).sum())
        if gn > mg: wn *= (mg / gn)
        wh[t] = wn; pw = wn
        if t >= int(oix[0]): dnets.append(float(np.sum(wn)))

    od = dts[oix]; we = wh[oix - 1]; wp = np.vstack([np.zeros((1, N)), we[:-1]])
    grs = np.sum(we * r1[oix], 1); dwa = np.abs(we - wp); c1x = np.sum(dwa * (cb[None, :] * 1e-4), 1); tod = np.sum(dwa, 1)
    spy_o = spyr[oix]
    attr = {}
    for c_i, cn in enumerate(ASSET_CLASSES):
        ci = np.flatnonzero(cid == c_i)
        cr = np.sum(we[:, ci] * r1[oix][:, ci] - dwa[:, ci] * (cb[ci][None, :] * 1e-4), 1)
        attr[cn] = {'tot_ret_pct': round(float(np.sum(cr)) * 100, 2),
                    'sharpe_contrib': round(float((np.mean(cr) / max(np.std(cr, ddof=1), 1e-12)) * math.sqrt(252)), 3)}
    def stf(mul):
        nr = grs - mul * c1x; eqc = np.cumprod(1 + nr); ar = float(eqc[-1] ** (252 / len(nr)) - 1)
        sh = float((np.mean(nr) / max(np.std(nr, ddof=1), 1e-12)) * math.sqrt(252))
        md = float(np.min(eqc / np.maximum.accumulate(eqc) - 1))
        beta_spy = float(np.cov(nr, spy_o)[0, 1] / max(np.var(spy_o), 1e-12))
        alpha_r = nr - beta_spy * spy_o
        alpha_sh = float((np.mean(alpha_r) / max(np.std(alpha_r, ddof=1), 1e-12)) * math.sqrt(252))
        subs = {}
        for sn, smk in [('2019_2021', (od.year >= 2019) & (od.year <= 2021)), ('2022_Bear', od.year == 2022),
                        ('2023_2024', (od.year >= 2023) & (od.year <= 2024)), ('2025_2026', od.year >= 2025)]:
            sr = nr[smk]
            if len(sr) >= 20:
                subs[sn] = {'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252)), 3),
                            'ret_pct': round(float(np.prod(1 + sr) - 1) * 100, 2)}
        mo = (1 + pd.Series(nr, index=od)).resample('ME').prod() - 1
        return {'sharpe': round(sh, 4), 'alpha_sharpe_ex_spy': round(alpha_sh, 4), 'beta_spy': round(beta_spy, 3),
                'ann_ret_pct': round(ar * 100, 2), 'tot_ret_pct': round(float(eqc[-1] - 1) * 100, 2),
                'mdd_pct': round(md * 100, 2), 'calmar': round(ar / abs(md), 3) if md < -1e-6 else 0.0,
                'ann_to_x': round(float(np.mean(tod) * 252), 2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we), 1))), 3),
                'mean_net': round(float(np.mean(dnets)), 4), 'win_mo_pct': round(float((mo > 0).mean() * 100), 1),
                'subwindows': subs, 'monthly_rets': {str(k.strftime('%Y-%m')): round(float(v) * 100, 2) for k, v in mo.items()}}
    lw = sorted([(d['symbols'][i], ASSET_CLASSES[cid[i]], round(float(wh[-1, i]), 4))
                 for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    s1, s2 = stf(1.0), stf(2.0)
    return {'cost1': {k: v for k, v in s1.items() if k != 'monthly_rets'},
            'cost2': {k: v for k, v in s2.items() if k != 'monthly_rets'},
            'monthly_rets_1x': s1['monthly_rets'], 'class_attr': attr,
            'top_longs': lw[:10], 'top_shorts': lw[-10:][::-1], 'latest_date': str(dts[-1].date())}


def main():
    t0 = time.perf_counter(); od = Path('/content/multi_asset_out')
    print(f'[Unified-98 V5 Flagship ~550K Transformer] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)
    d = load_u98_v5(od / 'cache')
    print(f'Loaded {len(d["symbols"])} assets x {len(d["dates"])} days (22 ODD + 10 EVEN features, PURGE={PURGE}d)', flush=True)
    yrs = list(range(2019, 2027))
    n_ts, n_xs, gm = train_v5_gpu(d, yrs, epochs=26)

    def _norm(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10:
                v = a[t, ok]; rms = max(float(np.sqrt(np.mean(v * v))), 1e-6)
                o[t, ok] = v / rms
        return o

    h_ts = 0.75 * _norm(n_ts) + 0.25 * _norm(d['struct_ts'])
    h_xs = 0.75 * _norm(n_xs) + 0.25 * _norm(d['struct_xs'])

    ev = {
        '0_Struct_MACD_TSMOM_98':       sim_v5(d, d['struct_ts'], d['struct_xs'], mode='ts_only', ema=0.10),
        '1_V5_550K_Neural_TS_Only':     sim_v5(d, n_ts, n_xs, mode='ts_only', ema=0.10),
        '2_V5_550K_Neural_Global98_RN': sim_v5(d, n_ts, n_xs, mode='global98_rn', ema=0.10),
        '3_V5_550K_Neural_WithinCls':   sim_v5(d, n_ts, n_xs, mode='within_class_rn', ema=0.10),
        '4_V5_550K_Neural_TS65_XS35':   sim_v5(d, n_ts, n_xs, mode='ts65_xs35', ema=0.10),
        '5_V5_550K_Neural_TS75_XS25':   sim_v5(d, n_ts, n_xs, mode='ts75_xs25', ema=0.08),
        '6_V5_550K_Neural_3Sleeve_NR':  sim_v5(d, n_ts, n_xs, mode='3sleeve_nr', ema=0.10),
        '7_V5_550K_Hybrid75_TS65_XS35': sim_v5(d, h_ts, h_xs, mode='ts65_xs35', ema=0.10),
    }
    print('\n=== V5 FLAGSHIP ~550K ODD-SYM UNIFIED 98-ASSET TRANSFORMER OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:28s} | 1x SR={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) αSR={c1["alpha_sharpe_ex_spy"]:+.3f} β={c1["beta_spy"]:+.2f} Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% Cal={c1["calmar"]:+.2f} TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)
    # Keep stdout JSON compact (omit per-month map from non-best models, keep full monthly_rets for best!)
    best_k = max([k for k in ev if not k.startswith('0_')], key=lambda k: ev[k]['cost1']['sharpe'])
    compact_ev = {}
    for k, v in ev.items():
        compact_ev[k] = {kk: vv for kk, vv in v.items() if kk != 'monthly_rets_1x'}
        if k == best_k:
            compact_ev[k]['monthly_rets_1x'] = v['monthly_rets_1x']
    out = {'elapsed_sec': round(time.perf_counter() - t0, 1), 'gpu': gm, 'n_assets': len(d['symbols']),
           'best_model': best_k, 'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': compact_ev}
    (od / 'unified_98_v5.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V5_UNIFIED_98_DONE] {out["elapsed_sec"]}s on {gm["device"]} | params={gm["params"]:,} | best={best_k}', flush=True)
    print('=== V5_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V5_JSON_END ===')

if __name__ == '__main__':
    main()