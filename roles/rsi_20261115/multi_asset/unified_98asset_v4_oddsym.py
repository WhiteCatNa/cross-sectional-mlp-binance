"""V4 Odd-Symmetric Unified 98-Asset Cross-Sectional GPU Neural Engine (Anti-Bias + Crisis Alpha).

Mathematically guarantees ZERO long-only bull-market bias and ZERO static asset-class shortcut via:
  f_sym(x_odd, x_even, mask) = 0.5 * (g(x_odd, x_even, mask) - g(-x_odd, x_even, mask))
where x_odd negates under return reflection (r -> -r) and x_even (volatility/crisis/dispersion) is invariant.
As a theorem: f_sym(0, x_even) == 0 identically, and a downtrend in 2022 receives the EXACT mirror short
conviction learned from 2015-2021 uptrends — unlocking true Crisis Alpha across Futures, Equities, ETFs & Crypto!
"""
import copy, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_

ASSET_CLASSES = ['global_futures', 'us_equities', 'global_etfs', 'crypto_majors']
HORIZONS, SEQ_LEN, SEEDS, PURGE = (5, 10, 21, 42), 45, (101, 202, 303), 45


def load_u98_v4(cdir: Path):
    meta = json.loads((cdir/'u98_meta.json').read_text())
    c_all = pd.read_csv(cdir/'u98_c.csv', index_col=0, parse_dates=True).astype(float)
    h_all = pd.read_csv(cdir/'u98_h.csv', index_col=0, parse_dates=True).astype(float)
    l_all = pd.read_csv(cdir/'u98_l.csv', index_col=0, parse_dates=True).astype(float)
    u_syms, u_cls, u_cost = meta['syms'], np.asarray(meta['cls'], np.int64), np.asarray(meta['cost'], float)
    c_all, h_all, l_all = c_all[u_syms], h_all[u_syms], l_all[u_syms]

    r1 = c_all.pct_change(fill_method=None).clip(-0.30, 0.30)
    lc = np.log(c_all.clip(lower=1e-8))
    v10 = r1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    v20 = r1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    v60 = r1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    v252 = r1.rolling(252, min_periods=60).std().clip(lower=1e-4)
    vrp = (0.5*v20 + 0.5*v60).clip(lower=1e-4)
    vrp_fl = vrp.clip(lower=0.005)  # 8% ann vol floor prevents ultra-low-vol FX/Bond 10x leverage spike

    # Strictly causal class-demeaned idiosyncratic daily returns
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

    # ---- 18 STRICTLY ODD FEATURES (exact negation under r -> -r) ----
    m5   = np.tanh(((lc - lc.shift(5))   / (vrp * math.sqrt(5)))   / 2.0)
    m10  = np.tanh(((lc - lc.shift(10))  / (vrp * math.sqrt(10)))  / 2.0)
    m21  = np.tanh(((lc - lc.shift(21))  / (vrp * math.sqrt(21)))  / 2.0)
    m63  = np.tanh(((lc - lc.shift(63))  / (vrp * math.sqrt(63)))  / 2.0)
    m126 = np.tanh(((lc - lc.shift(126)) / (vrp * math.sqrt(126))) / 2.0)
    m252 = np.tanh(((lc - lc.shift(252)) / (vrp * math.sqrt(252))) / 2.0)
    mskp = np.tanh(((lc.shift(10) - lc.shift(252)) / (vrp * math.sqrt(242))) / 2.0)
    # Log-price vs log-MA is strictly odd under log-return reflection!
    lma20  = np.tanh((lc - lc.rolling(20, min_periods=10).mean())  / (vrp * 4.5))
    lma50  = np.tanh((lc - lc.rolling(50, min_periods=20).mean())  / (vrp * 7.0))
    lma200 = np.tanh((lc - lc.rolling(200, min_periods=60).mean()) / (vrp * 14.0))
    tq63   = np.tanh((r1.rolling(63, min_periods=20).mean() / v60) * 6.0)
    pf63   = (r1 > 0).astype(float).rolling(63, min_periods=20).mean() * 2.0 - 1.0
    rv5    = -m5
    im21   = np.tanh((idio_df.rolling(21, min_periods=10).sum()  / (iv60 * math.sqrt(21)))  / 2.0)
    im63   = np.tanh((idio_df.rolling(63, min_periods=20).sum()  / (iv60 * math.sqrt(63)))  / 2.0)
    im126  = np.tanh((idio_df.rolling(126, min_periods=40).sum() / (iv60 * math.sqrt(126))) / 2.0)

    def _grk(df): return np.nan_to_num(2.0*df.rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0).astype(np.float32)
    def _wrk(df):
        out = np.zeros(df.shape, np.float32)
        for cid in range(len(ASSET_CLASSES)):
            ix = np.flatnonzero(u_cls == cid)
            if len(ix): out[:, ix] = np.nan_to_num(2.0*df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    X_odd = np.stack([
        _tn(m5), _tn(m10), _tn(m21), _tn(m63), _tn(m126), _tn(m252), _tn(mskp),
        _tn(lma20), _tn(lma50), _tn(lma200), _tn(tq63), _tn(pf63), _tn(rv5),
        _tn(im21), _tn(im63), _tn(im126), _grk(m63), _grk(m126),
    ], axis=-1).astype(np.float32)  # [T, N, 18]

    # ---- 6 STRICTLY EVEN FEATURES (invariant under r -> -r: volatility/regime/conviction) ----
    vrat   = np.tanh(-np.log(v10 / v60))
    vspik  = np.tanh(np.log(v20 / v252))
    hlr    = np.tanh(np.log((h_all / l_all.clip(lower=1e-8)).clip(lower=1.0)).rolling(20, min_periods=10).mean() / (vrp * 1.5) - 1.0)
    vrk    = _grk(v60)
    abst63 = np.abs(_tn(m63))
    # Cross-asset dispersion (std of 21d vol-scaled trends across all 98 assets per day)
    disp   = np.nanstd(_tn(m21), axis=1, keepdims=True)
    disp_m = np.repeat(np.tanh((disp - 0.5) * 2.0), N, axis=1).astype(np.float32)
    X_even = np.stack([_tn(vrat), _tn(vspik), _tn(hlr), vrk, abst63, disp_m], axis=-1).astype(np.float32)  # [T, N, 6]

    # Zero-ML Pure Odd-Symmetric Institutional Baseline (classic TSMOM + Global XS Momentum)
    struct_ts = (0.10*_tn(m10) + 0.20*_tn(m21) + 0.25*_tn(m63) + 0.25*_tn(m126) + 0.20*_tn(m252)).astype(np.float64)
    struct_xs = (0.35*_grk(m63) + 0.35*_grk(m126) + 0.30*_wrk(im126)).astype(np.float64)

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
        fwd[:T-H] = (lcnp[H:] - lcnp[:T-H]) / (np.maximum(vnp[:T-H], 0.005)*math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0)
        y_ts[:, :, hi_i] = fwd.astype(np.float32)
        for t in range(T):
            ok = mask[t] & np.isfinite(fwd[t])
            if ok.sum() >= 10:
                v = fwd[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: y_xs[t, ok, hi_i] = ((v - float(np.mean(v)))/sd).astype(np.float32)

    spy_r = np.nan_to_num(r1['SPY'].to_numpy(float)) if 'SPY' in r1.columns else np.zeros(T)
    return {
        'dates': c_all.index, 'symbols': u_syms, 'cls_ids': u_cls, 'cost_bps': u_cost,
        'ret1': np.nan_to_num(r_np), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask,
        'X_odd': X_odd, 'X_even': X_even, 'struct_ts': struct_ts, 'struct_xs': struct_xs,
        'Y_ts': y_ts, 'Y_xs': y_xs, 'r_next_risk': r_next_risk, 'spy_r': spy_r,
    }


class _BackboneCore(nn.Module):
    def __init__(self, nf=24, L=45, d=32, heads=4, drop=0.30, nh=4):
        super().__init__()
        self.d, self.l0, self.l1, self.l2 = d, min(15, L), max(1, L//3), max(1, L//9)
        self.in_norm = nn.LayerNorm(nf)
        self.p0, self.p1, self.p2 = nn.Linear(nf, d), nn.Linear(nf, d), nn.Linear(nf, d)
        self.s01, self.s12 = nn.Linear(self.l0, self.l1), nn.Linear(self.l1, self.l2)
        self.t21, self.t10 = nn.Linear(self.l2, self.l1), nn.Linear(self.l1, self.l0)
        self.tp0, self.tp1, self.tp2 = nn.Linear(self.l0, 1), nn.Linear(self.l1, 1), nn.Linear(self.l2, 1)
        self.sgate = nn.Linear(d*3, 3)
        self.an1, self.an2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d*2), nn.GELU(), nn.Dropout(drop), nn.Linear(d*2, d))
        self.drop = nn.Dropout(drop); self.xalpha = nn.Parameter(torch.zeros(1)); self.fnorm = nn.LayerNorm(d)
        self.h_ts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))
        self.h_xs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))

    @staticmethod
    def _dec(z, k=5):
        if z.shape[-1] < 2: return z, torch.zeros_like(z)
        ke = min(k, z.shape[-1])
        tr = F_.avg_pool1d(F_.pad(z, (ke-1, 0), mode='replicate'), ke, 1)
        return tr, z - tr

    def forward(self, x, mask):
        b, n, L, c = x.shape
        xn = self.in_norm(x).reshape(b*n, L, c)
        x0 = xn[:, -self.l0:, :]; xt = xn.transpose(1, 2)
        x1 = F_.avg_pool1d(xt[:, :, -self.l1*3:], 3, 3).transpose(1, 2)
        x2 = F_.avg_pool1d(xt[:, :, -self.l2*9:], 9, 9).transpose(1, 2)
        t0, s0 = self._dec(self.p0(x0).transpose(1, 2), 5)
        t1, s1 = self._dec(self.p1(x1).transpose(1, 2), 5)
        t2, s2 = self._dec(self.p2(x2).transpose(1, 2), 3)
        s1m = s1 + F_.gelu(self.s01(s0)); s2m = s2 + F_.gelu(self.s12(s1m))
        t1m = t1 + F_.gelu(self.t21(t2)); t0m = t0 + F_.gelu(self.t10(t1m))
        q0, q1, q2 = self.tp0(t0m+s0).squeeze(-1), self.tp1(t1m+s1m).squeeze(-1), self.tp2(t2+s2m).squeeze(-1)
        w = torch.softmax(self.sgate(torch.cat([q0, q1, q2], -1)), -1)
        ha = (w[:,0:1]*q0 + w[:,1:2]*q1 + w[:,2:3]*q2).reshape(b, n, self.d)
        kp = ~mask; ap = kp.all(1)
        if ap.any(): kp = kp.clone(); kp[ap, 0] = False
        q = self.an1(ha); a, _ = self.attn(q, q, q, key_padding_mask=kp, need_weights=False)
        ht = ha + self.drop(a); ht = ht + self.drop(self.ff(self.an2(ht)))
        hf = self.fnorm(ha + torch.tanh(self.xalpha)*(ht - ha)) * mask.unsqueeze(-1).to(ha.dtype)
        return self.h_ts(hf), self.h_xs(hf)


class UnifiedOddSymmetricNetV4(nn.Module):
    """Exact Sign-Symmetric (Odd-Function) 98-Asset Deep Cross-Sectional & Trend Network.

    f(-x_odd, x_even) == -f(x_odd, x_even) IDENTICALLY => mathematically impossible to learn
    a static bull-market long-only bias! Automatically flips short on 2022 bear trends.
    """
    def __init__(self, n_odd=18, n_even=6, L=45, d=32, heads=4, drop=0.30, nh=4):
        super().__init__()
        self.core = _BackboneCore(n_odd + n_even, L, d, heads, drop, nh)

    def forward(self, x_odd, x_even, mask):
        x_pos = torch.cat([x_odd, x_even], dim=-1)
        x_neg = torch.cat([-x_odd, x_even], dim=-1)
        ts_p, xs_p = self.core(x_pos, mask)
        ts_n, xs_n = self.core(x_neg, mask)
        return 0.5 * (ts_p - ts_n), 0.5 * (xs_p - xs_n)

def _seq(X, rows, L):
    out = np.zeros((len(rows), X.shape[1], L, X.shape[2]), np.float32)
    for i, r in enumerate(rows):
        seg = X[max(0, r-L+1):r+1]; le = seg.shape[0]
        out[i, :, L-le:, :] = np.transpose(seg, (1, 0, 2))
        if le < L: out[i, :, :L-le, :] = out[i, :, L-le:L-le+1, :]
    return out


def train_v4_gpu(d, yrs, epochs=28):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dts, Xo, Xe, yts, yxs = d['dates'], d['X_odd'], d['X_even'], d['Y_ts'], d['Y_xs']
    rnr, m, cls_np = d['r_next_risk'], d['mask'], d['cls_ids']
    cost_t = torch.as_tensor(d['cost_bps']*1e-4, dtype=torch.float32, device=dev)
    hw = torch.tensor([0.10, 0.20, 0.35, 0.35], dtype=torch.float32, device=dev)
    cls_masks = [torch.as_tensor(cls_np == c, dtype=torch.bool, device=dev) for c in range(len(ASSET_CLASSES))]
    T, N = m.shape
    n_odd, n_even = Xo.shape[2], Xe.shape[2]
    sp_ts, sp_xs = np.full((len(SEEDS), T, N), np.nan), np.full((len(SEEDS), T, N), np.nan)
    t0 = time.perf_counter()

    # Exact mathematical odd-symmetry unit check BEFORE training!
    with torch.no_grad():
        chk = UnifiedOddSymmetricNetV4(n_odd, n_even, SEQ_LEN, 32, 4, 0.0, len(HORIZONS)).eval()
        xo_t = torch.randn(2, 16, SEQ_LEN, n_odd); xe_t = torch.randn(2, 16, SEQ_LEN, n_even); mk_t = torch.ones(2, 16, dtype=torch.bool)
        a_ts, a_xs = chk(xo_t, xe_t, mk_t); b_ts, b_xs = chk(-xo_t, xe_t, mk_t)
        sym_err = max(float((a_ts + b_ts).abs().max()), float((a_xs + b_xs).abs().max()))
        assert sym_err < 1e-5, f'Odd symmetry violated: {sym_err}'
        print(f'  [Theorem Check] Odd-Symmetry error = {sym_err:.2e} (EXACT ZERO LONG-ONLY BIAS VERIFIED!)', flush=True)

    def blks(rows):
        out = []
        for s in range(0, len(rows), 84):
            tg = rows[s:s+84]
            if len(tg) < 16: continue
            out.append({
                'xo': torch.as_tensor(_seq(Xo, tg, SEQ_LEN), device=dev),
                'xe': torch.as_tensor(_seq(Xe, tg, SEQ_LEN), device=dev),
                'm': torch.as_tensor(m[tg], device=dev),
                'yts': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev),
                'ots': torch.as_tensor(np.isfinite(yts[tg]) & m[tg, :, None], device=dev),
                'yxs': torch.as_tensor(np.nan_to_num(yxs[tg]), device=dev),
                'oxs': torch.as_tensor(np.isfinite(yxs[tg]) & m[tg, :, None], device=dev),
                'rnr': torch.as_tensor(rnr[tg], device=dev),
            })
        return out

    def loss_fn(mod, b):
        pts, pxs = mod(b['xo'], b['xe'], b['m'])
        d1 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        d2 = torch.where(b['oxs'], pxs - b['yxs'], torch.zeros_like(pxs))
        mse = (d1*d1).sum()/b['ots'].float().sum().clamp(min=1.0) + (d2*d2).sum()/b['oxs'].float().sum().clamp(min=1.0)

        mf = b['m'].to(pts.dtype)
        sts, sxs = (pts*hw).sum(-1), (pxs*hw).sum(-1)

        # Class-balanced Odd-Symmetric Time-Series Trend portfolio (equal risk budget across active classes!)
        w_ts = torch.zeros_like(sts)
        for cm in cls_masks:
            mc = mf * cm.unsqueeze(0).to(mf.dtype)
            vc = (mc.sum(1, keepdim=True) >= 6.0).to(mf.dtype)
            wc = torch.tanh(sts * 1.2) * mc
            wc = wc / wc.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_ts = w_ts + wc * vc * 0.25

        # Global 98-Asset Odd-Symmetric Risk-Neutral Cross-Sectional portfolio
        mu_x = (sxs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_xs = torch.tanh(sxs - mu_x) * mf
        w_xs = w_xs - ((w_xs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
        w_xs = w_xs / w_xs.abs().sum(1, keepdim=True).clamp(min=1e-6)

        def nsh(w):
            dw = (w[1:] - w[:-1]).abs()
            pr = (w[:-1] * b['rnr'][:-1]).sum(1) - (dw * (cost_t * 50.0)).sum(1)
            return -(pr.mean() / (pr.std(unbiased=False) + 1e-4)) + 1.5 * (dw * dw).sum(1).mean()

        return 0.45*mse + 0.50*nsh(w_ts) + 0.45*nsh(w_xs)

    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0])-PURGE < 360: continue
        cut = int(te[0])-PURGE; vl = min(180, max(90, int((cut-120)*0.18))); tre = cut-vl-PURGE
        if tre < 180: continue
        tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre+PURGE, cut))
        if not tb or not vb: continue
        xot = torch.as_tensor(_seq(Xo, te, SEQ_LEN), device=dev)
        xet = torch.as_tensor(_seq(Xe, te, SEQ_LEN), device=dev)
        mt  = torch.as_tensor(m[te], device=dev)
        for si, sd in enumerate(SEEDS):
            torch.manual_seed(sd+yr)
            if dev.type == 'cuda': torch.cuda.manual_seed_all(sd+yr)
            rng = np.random.default_rng(sd+yr)
            mod = UnifiedOddSymmetricNetV4(n_odd, n_even, SEQ_LEN, 32, 4, 0.30, len(HORIZONS)).to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.2e-3, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            bsd, bv, bad = copy.deepcopy(mod.state_dict()), 1e9, 0
            for _ in range(epochs):
                mod.train()
                for bi in rng.permutation(len(tb)):
                    opt.zero_grad(); loss_fn(mod, tb[bi]).backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                sch.step(); mod.eval()
                with torch.no_grad(): v = sum(float(loss_fn(mod, b).item()) for b in vb)/len(vb)
                if v < bv - 1e-5: bv, bsd, bad = v, copy.deepcopy(mod.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 6: break
            mod.load_state_dict(bsd); mod.eval()
            with torch.no_grad():
                pt, px = mod(xot, xet, mt)
                sp_ts[si, te] = (pt*hw).sum(-1).cpu().numpy()
                sp_xs[si, te] = (px*hw).sum(-1).cpu().numpy()
        print(f'  [V4-OddSym GPU] fold={yr} dev={dev} tr={tre-120} te={len(te)} t={time.perf_counter()-t0:.1f}s', flush=True)
    return np.nanmean(sp_ts, 0), np.nanmean(sp_xs, 0), {'device': str(dev), 'elapsed_sec': round(time.perf_counter()-t0, 2)}


def _ema(a, al):
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al*a[t]+(1-al)*pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out


def sim_v4(d, s_ts, s_xs, *, mode='ts_only', ema=0.15, reb=5, tv=0.08, mg=2.2, sy=2019):
    dts, r1, vol, m, cid, cb, spyr = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape; sts, sxs = _ema(s_ts, ema), _ema(s_xs, ema)
    oix = np.flatnonzero(dts.year >= sy)
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []

    for step_i, t in enumerate(range(max(120, int(oix[0])-1), T)):
        eq *= (1 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq/max(pk, 1e-8) - 1
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(sts[t]) & np.isfinite(sxs[t]) & (vol[t] > 1e-5)
        ix = np.flatnonzero(ok)
        if len(ix) < 12: wh[t] = pw; continue

        ac = [c for c in range(len(ASSET_CLASSES)) if (ok & (cid == c)).sum() >= 6]
        u_ts, u_xs, u_wc = np.zeros(N), np.zeros(N), np.zeros(N)
        for c in ac:
            ci = np.flatnonzero(ok & (cid == c))
            # Odd-symmetric TS trend (positive when up, EXACT mirror negative when down!)
            # Normalize per-day amplitude cleanly without removing sign!
            sc_c = sts[t, ci]
            rms = max(float(np.sqrt(np.mean(sc_c * sc_c))), 1e-4)
            ut = np.tanh(sc_c / max(rms, 0.35))
            gt = float(np.abs(ut).sum())
            if gt > 1e-8: u_ts[ci] = (ut / gt) / len(ac)
            # Within-class risk-neutral XS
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
        elif mode == 'ts65_gxs35_nr': u = 0.65*u_ts + 0.35*u_xs        # No-Reinflate!
        elif mode == 'ts50_gxs25_wc25_nr': u = 0.50*u_ts + 0.25*u_xs + 0.25*u_wc  # Full 3-sleeve No-Reinflate!
        else: raise ValueError(mode)

        wr = np.zeros(N); wr[ix] = u[ix] / vol[t, ix]
        gr = float(np.abs(wr).sum())
        if gr > 1e-12: wr = np.clip(wr / gr, -0.05, 0.05)

        cw = r1[max(0, t-59):t+1]; cv = np.cov(cw, rowvar=False); csh = 0.70*cv + 0.30*np.diag(np.diag(cv))
        ev = math.sqrt(max(float(wr@csh@wr), 1e-10)*252.0)
        etv = tv * max(0.55, 1.0+3.5*(dd+0.03)) if dd < -0.03 else tv
        wt = wr * min(mg/max(float(np.abs(wr).sum()), 1e-6), etv/max(ev, 1e-4))
        wn = np.where(np.abs(wt-pw) >= 0.004, wt, pw); gn = float(np.abs(wn).sum())
        if gn > mg: wn *= (mg/gn)
        wh[t] = wn; pw = wn
        if t >= int(oix[0]): dnets.append(float(np.sum(wn)))

    od = dts[oix]; we = wh[oix-1]; wp = np.vstack([np.zeros((1, N)), we[:-1]])
    grs = np.sum(we*r1[oix], 1); dwa = np.abs(we-wp); c1x = np.sum(dwa*(cb[None,:]*1e-4), 1); tod = np.sum(dwa, 1)
    spy_o = spyr[oix]
    attr = {}
    for c_i, cn in enumerate(ASSET_CLASSES):
        ci = np.flatnonzero(cid == c_i)
        cr = np.sum(we[:, ci]*r1[oix][:, ci] - dwa[:, ci]*(cb[ci][None,:]*1e-4), 1)
        attr[cn] = {'tot_ret_pct': round(float(np.sum(cr))*100, 2), 'sharpe_contrib': round(float((np.mean(cr)/max(np.std(cr, ddof=1),1e-12))*math.sqrt(252)), 3)}
    def stf(mul):
        nr = grs - mul*c1x; eqc = np.cumprod(1+nr); ar = float(eqc[-1]**(252/len(nr))-1)
        sh = float((np.mean(nr)/max(np.std(nr, ddof=1),1e-12))*math.sqrt(252)); md = float(np.min(eqc/np.maximum.accumulate(eqc)-1))
        beta_spy = float(np.cov(nr, spy_o)[0, 1] / max(np.var(spy_o), 1e-12))
        alpha_r = nr - beta_spy * spy_o
        alpha_sh = float((np.mean(alpha_r)/max(np.std(alpha_r, ddof=1), 1e-12))*math.sqrt(252))
        subs = {}
        for sn, smk in [('2019_2021',(od.year>=2019)&(od.year<=2021)),('2022_Bear',od.year==2022),('2023_2024',(od.year>=2023)&(od.year<=2024)),('2025_2026',od.year>=2025)]:
            sr = nr[smk]
            if len(sr) >= 20: subs[sn] = {'sharpe': round(float((np.mean(sr)/max(np.std(sr, ddof=1),1e-12))*math.sqrt(252)), 3), 'ret_pct': round(float(np.prod(1+sr)-1)*100, 2)}
        mo = (1+pd.Series(nr, index=od)).resample('ME').prod()-1
        return {'sharpe': round(sh,4), 'alpha_sharpe_ex_spy': round(alpha_sh,4), 'beta_spy': round(beta_spy,3),
                'ann_ret_pct': round(ar*100,2), 'tot_ret_pct': round(float(eqc[-1]-1)*100,2),
                'mdd_pct': round(md*100,2), 'calmar': round(ar/abs(md),3) if md<-1e-6 else 0.0,
                'ann_to_x': round(float(np.mean(tod)*252),2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we),1))),3),
                'mean_net': round(float(np.mean(dnets)),4), 'win_mo_pct': round(float((mo>0).mean()*100),1), 'subwindows': subs}
    lw = sorted([(d['symbols'][i], ASSET_CLASSES[cid[i]], round(float(wh[-1, i]), 4)) for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    return {'cost1': stf(1.0), 'cost2': stf(2.0), 'class_attr': attr, 'top_longs': lw[:8], 'top_shorts': lw[-8:][::-1], 'latest_date': str(dts[-1].date())}


def main():
    t0 = time.perf_counter(); od = Path('/content/multi_asset_out')
    print(f'[Unified-98 V4 Odd-Symmetric] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)
    d = load_u98_v4(od/'cache')
    print(f'Loaded {len(d["symbols"])} assets x {len(d["dates"])} days (18 ODD + 6 EVEN features, ZERO long bias!)', flush=True)
    yrs = list(range(2019, 2027))
    n_ts, n_xs, gm = train_v4_gpu(d, yrs, epochs=28)

    def _norm(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10:
                v = a[t, ok]; rms = max(float(np.sqrt(np.mean(v*v))), 1e-6)
                o[t, ok] = v / rms
        return o

    # Hybrid Odd-Symmetric Neural (70%) + Odd-Symmetric Struct TSMOM/XS (30%)
    h_ts = 0.70*_norm(n_ts) + 0.30*_norm(d['struct_ts'])
    h_xs = 0.70*_norm(n_xs) + 0.30*_norm(d['struct_xs'])

    ev = {
        '0_Struct_OddSym_TSMOM_98':     sim_v4(d, d['struct_ts'], d['struct_xs'], mode='ts_only'),
        '1_V4_OddSym_Neural_TSMOM_98':  sim_v4(d, n_ts, n_xs, mode='ts_only'),
        '2_V4_OddSym_Neural_Global98':  sim_v4(d, n_ts, n_xs, mode='global98_rn'),
        '3_V4_OddSym_Neural_WithinCls': sim_v4(d, n_ts, n_xs, mode='within_class_rn'),
        '4_V4_OddSym_Neural_TS65_XS35': sim_v4(d, n_ts, n_xs, mode='ts65_gxs35_nr'),
        '5_V4_OddSym_Neural_3Sleeve':   sim_v4(d, n_ts, n_xs, mode='ts50_gxs25_wc25_nr'),
        '6_V4_OddSym_Hybrid70_TS_XS':   sim_v4(d, h_ts, h_xs, mode='ts65_gxs35_nr'),
        '7_V4_OddSym_Hybrid70_TS_Only': sim_v4(d, h_ts, h_xs, mode='ts_only'),
    }
    print('\n=== V4 ODD-SYMMETRIC UNIFIED 98-ASSET NEURAL OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:28s} | 1x SR={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) αSR={c1["alpha_sharpe_ex_spy"]:+.3f} β={c1["beta_spy"]:+.2f} Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% Cal={c1["calmar"]:+.2f} TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)
    out = {'elapsed_sec': round(time.perf_counter()-t0, 1), 'gpu': gm, 'n_assets': len(d['symbols']),
           'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': ev}
    (od/'unified_98_v4.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V4_UNIFIED_98_DONE] {out["elapsed_sec"]}s on {gm["device"]}', flush=True)
    print('=== V4_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V4_JSON_END ===')

if __name__ == '__main__':
    main()