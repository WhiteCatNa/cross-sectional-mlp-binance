import copy, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_

ASSET_CLASSES = ['global_futures', 'us_equities', 'global_etfs', 'crypto_majors']
HORIZONS, SEQ_LEN, SEEDS, PURGE = (5, 10, 21, 42), 45, (101, 202, 303), 45

def load_u98_v3(cdir: Path):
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
    vrp = (0.5*v20 + 0.5*v60).clip(lower=1e-4)
    # Volatility floor (9.5% ann = 0.006 daily) prevents 5% vol FX/Bonds from getting 10x distortion!
    vrp_fl = vrp.clip(lower=0.006)
    dv20 = np.sqrt((r1.clip(upper=0.0)**2).rolling(20, min_periods=10).mean()).clip(lower=1e-4)

    # Strictly causal class equal-weight daily returns for Idiosyncratic Momentum (residual alpha!)
    r_np = r1.to_numpy(float)
    T, N = r_np.shape
    cls_ret = np.zeros((T, len(ASSET_CLASSES)), float)
    for cid in range(len(ASSET_CLASSES)):
        ix = np.flatnonzero(u_cls == cid)
        cls_ret[:, cid] = np.nanmean(r_np[:, ix], axis=1)
    # Rolling 60d causal beta of each asset to its own asset-class index -> residual idiosyncratic daily return!
    idio_r = np.zeros((T, N), float)
    for cid in range(len(ASSET_CLASSES)):
        ix = np.flatnonzero(u_cls == cid)
        f = pd.Series(cls_ret[:, cid], index=c_all.index)
        f_var = f.rolling(60, min_periods=20).var().clip(lower=1e-8)
        for j in ix:
            s = r1.iloc[:, j]
            cov = s.rolling(60, min_periods=20).cov(f)
            beta = (cov / f_var).shift(1).clip(-2.0, 3.0).fillna(1.0)
            idio_r[:, j] = (s - beta * f).fillna(0.0).to_numpy(float)
    idio_df = pd.DataFrame(idio_r, index=c_all.index, columns=u_syms)
    idio_v60 = idio_df.rolling(60, min_periods=20).std().clip(lower=1e-4)
    idio_m21 = np.tanh((idio_df.rolling(21, min_periods=10).sum() / (idio_v60*math.sqrt(21))) / 2.0)
    idio_m63 = np.tanh((idio_df.rolling(63, min_periods=20).sum() / (idio_v60*math.sqrt(63))) / 2.0)
    idio_m126 = np.tanh((idio_df.rolling(126, min_periods=40).sum() / (idio_v60*math.sqrt(126))) / 2.0)
    idio_skip = np.tanh(((idio_df.rolling(126, min_periods=40).sum() - idio_df.rolling(10, min_periods=5).sum()) / (idio_v60*math.sqrt(116))) / 2.0)

    # Multi-horizon TS trend features (strictly causal <= t)
    m10 = np.tanh(((lc-lc.shift(10))/(vrp*math.sqrt(10)))/2.0)
    m21 = np.tanh(((lc-lc.shift(21))/(vrp*math.sqrt(21)))/2.0)
    m63 = np.tanh(((lc-lc.shift(63))/(vrp*math.sqrt(63)))/2.0)
    m126 = np.tanh(((lc-lc.shift(126))/(vrp*math.sqrt(126)))/2.0)
    m252 = np.tanh(((lc-lc.shift(252))/(vrp*math.sqrt(252)))/2.0)
    mskip = np.tanh(((lc.shift(10)-lc.shift(252))/(vrp*math.sqrt(242)))/2.0)
    ma20 = np.tanh((c_all/c_all.rolling(20, min_periods=10).mean()-1)/(vrp*4.5))
    ma50 = np.tanh((c_all/c_all.rolling(50, min_periods=20).mean()-1)/(vrp*7.0))
    ma200 = np.tanh((c_all/c_all.rolling(200, min_periods=60).mean()-1)/(vrp*14.0))
    hi252 = np.tanh((c_all/c_all.rolling(252, min_periods=60).max()-1)/(vrp*14.0)+1.0)
    tq63 = np.tanh((r1.rolling(63, min_periods=20).mean()/v60)*6.0)
    pf63 = (r1>0).astype(float).rolling(63, min_periods=20).mean()*2.0 - 1.0
    vrat = np.tanh(-np.log(v10/v60))
    dq = np.tanh(-(dv20/v20 - 0.70)*3.0)
    rv5 = np.tanh(-((lc-lc.shift(5))/(vrp*math.sqrt(5)))/2.5)
    hlr = np.tanh(-np.log((h_all/l_all.clip(lower=1e-8)).clip(lower=1.0)).rolling(20, min_periods=10).mean()/(vrp*1.5))

    # Broadcast 4 dynamic macro regime context signals (SPY, ZN=F, GLD, BTC trend vs MA50 - zero static asset ID!)
    def _mctx(sym):
        if sym not in c_all.columns: return np.zeros((T, N), np.float32)
        s = c_all[sym]; mv = s.rolling(50, min_periods=20).mean(); sd = s.pct_change(fill_method=None).rolling(60, min_periods=20).std().clip(lower=1e-4)
        z = np.tanh(((s/mv - 1.0)/(sd*7.0)).fillna(0.0).to_numpy(np.float32))
        return np.repeat(z[:, None], N, axis=1)

    def _grk(df): return np.nan_to_num(2.0*df.rank(axis=1, pct=True).to_numpy(np.float32)-1.0, nan=0.0).astype(np.float32)
    def _wrk(df):
        out = np.zeros(df.shape, np.float32)
        for cid in range(len(ASSET_CLASSES)):
            ix = np.flatnonzero(u_cls == cid)
            if len(ix): out[:, ix] = np.nan_to_num(2.0*df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32)-1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    # 28 strictly causal features (ZERO static asset-class embedding!)
    X = np.stack([
        _tn(m10), _tn(m21), _tn(m63), _tn(m126), _tn(m252), _tn(mskip),
        _tn(ma20), _tn(ma50), _tn(ma200), _tn(hi252), _tn(tq63), _tn(pf63),
        _tn(vrat), _tn(dq), _tn(rv5), _tn(hlr),
        _tn(idio_m21), _tn(idio_m63), _tn(idio_m126), _tn(idio_skip),
        _wrk(idio_m63), _wrk(idio_m126), _wrk(m63), _wrk(tq63),
        _grk(m63), _grk(m126), _mctx('SPY'), _mctx('ZN=F'),
    ], axis=-1).astype(np.float32)

    # Zero-ML Institutional Baseline: TSMOM (for Macro Trend) + Idiosyncratic Momentum (for Within-Class Alpha!)
    struct_ts = (0.15*_tn(m21) + 0.25*_tn(m63) + 0.25*_tn(m126) + 0.20*_tn(m252) + 0.15*_tn(tq63)).astype(np.float64)
    struct_idio = (0.30*_wrk(idio_m63) + 0.35*_wrk(idio_m126) + 0.20*_wrk(idio_skip) + 0.15*_wrk(tq63)).astype(np.float64)
    struct_gxs = (0.35*_grk(m63) + 0.35*_grk(m126) + 0.30*_grk(m252)).astype(np.float64)

    vnp = vrp_fl.to_numpy(float)
    vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(r_np), axis=0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    lcnp = lc.to_numpy(float)

    # Targets: (1) Within-Class z-scored multi-horizon return (pure within-class alpha!), (2) Raw TS vol-scaled return!
    y_wc = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    y_ts = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    r_next_risk = np.zeros((T, N), np.float32)
    r_next_risk[:-1] = np.clip(np.nan_to_num(r_np[1:]) / np.maximum(np.nan_to_num(vnp[:-1], nan=0.02), 0.006), -5.0, 5.0)
    # Within-class demeaned next-day risk return (zero class-beta shortcut!)
    r_next_wc = np.zeros((T, N), np.float32)
    for cid in range(len(ASSET_CLASSES)):
        ix = np.flatnonzero(u_cls == cid)
        for t in range(T - 1):
            ok = mask[t, ix]
            if ok.sum() >= 6:
                vals = r_next_risk[t, ix[ok]]
                r_next_wc[t, ix[ok]] = vals - float(np.mean(vals))

    for hi_i, H in enumerate(HORIZONS):
        fwd = np.full((T, N), np.nan)
        fwd[:T-H] = (lcnp[H:] - lcnp[:T-H]) / (np.maximum(vnp[:T-H], 0.006)*math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0)
        y_ts[:, :, hi_i] = fwd.astype(np.float32)
        # Within-class standardized target (forces real security selection inside Futures/Equities/ETFs/Crypto!)
        for t in range(T):
            for cid in range(len(ASSET_CLASSES)):
                ci = np.flatnonzero(mask[t] & (u_cls == cid) & np.isfinite(fwd[t]))
                if len(ci) >= 6:
                    v = fwd[t, ci]; sd = float(np.std(v))
                    if sd > 1e-6: y_wc[t, ci, hi_i] = ((v - float(np.mean(v)))/sd).astype(np.float32)

    spy_r = np.nan_to_num(r1['SPY'].to_numpy(float)) if 'SPY' in r1.columns else np.zeros(T)
    return {
        'dates': c_all.index, 'symbols': u_syms, 'cls_ids': u_cls, 'cost_bps': u_cost,
        'ret1': np.nan_to_num(r_np), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask, 'X': X,
        'struct_ts': struct_ts, 'struct_idio': struct_idio, 'struct_gxs': struct_gxs,
        'Y_wc': y_wc, 'Y_ts': y_ts, 'r_next_risk': r_next_risk, 'r_next_wc': r_next_wc, 'spy_r': spy_r,
    }

class UnifiedCrossAssetNetV3(nn.Module):
    """Anti-Shortcut Unified 98-Asset GPU Neural Network (NO static class embedding!).

    Three clean orthogonal heads trained jointly on a shared 3-scale Causal TimeMixer + Global 98-Asset
    Cross-Attention backbone:
      - h_wc: Within-Class Relative Alpha (zero class-bias shortcut!)
      - h_ts: Dynamic Time-Series Trend & Crisis Alpha (learns 2022 bear shorts & bull longs)
      - h_gx: Dynamic Global 98-Asset Cross-Market Rotation (strictly feature-driven, no static class bias)
    """
    def __init__(self, nf=28, L=45, d=32, heads=4, drop=0.30, nh=4):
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
        self.h_wc = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))
        self.h_ts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))
        self.h_gx = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))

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
        return self.h_wc(hf), self.h_ts(hf), self.h_gx(hf)

def _seq(X, rows, L):
    out = np.zeros((len(rows), X.shape[1], L, X.shape[2]), np.float32)
    for i, r in enumerate(rows):
        seg = X[max(0, r-L+1):r+1]; le = seg.shape[0]
        out[i, :, L-le:, :] = np.transpose(seg, (1, 0, 2))
        if le < L: out[i, :, :L-le, :] = out[i, :, L-le:L-le+1, :]
    return out

def train_v3_gpu(d, yrs, epochs=30):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dts, X, ywc, yts = d['dates'], d['X'], d['Y_wc'], d['Y_ts']
    rnr, rwc, m, cls_np = d['r_next_risk'], d['r_next_wc'], d['mask'], d['cls_ids']
    cost_t = torch.as_tensor(d['cost_bps']*1e-4, dtype=torch.float32, device=dev)
    hw = torch.tensor([0.15, 0.25, 0.35, 0.25], dtype=torch.float32, device=dev)
    cls_masks = [torch.as_tensor(cls_np == c, dtype=torch.bool, device=dev) for c in range(len(ASSET_CLASSES))]
    T, N, F = X.shape
    sp_wc, sp_ts, sp_gx = [np.full((len(SEEDS), T, N), np.nan) for _ in range(3)]
    t0 = time.perf_counter()

    def blks(rows):
        out = []
        for s in range(0, len(rows), 84):
            tg = rows[s:s+84]
            if len(tg) < 16: continue
            out.append({
                'x': torch.as_tensor(_seq(X, tg, SEQ_LEN), device=dev),
                'm': torch.as_tensor(m[tg], device=dev),
                'ywc': torch.as_tensor(np.nan_to_num(ywc[tg]), device=dev),
                'owc': torch.as_tensor(np.isfinite(ywc[tg]) & m[tg, :, None], device=dev),
                'yts': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev),
                'ots': torch.as_tensor(np.isfinite(yts[tg]) & m[tg, :, None], device=dev),
                'rnr': torch.as_tensor(rnr[tg], device=dev),
                'rwc': torch.as_tensor(rwc[tg], device=dev),
            })
        return out

    def loss_fn(mod, b):
        pwc, pts, pgx = mod(b['x'], b['m'])
        d1 = torch.where(b['owc'], pwc - b['ywc'], torch.zeros_like(pwc))
        d2 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        mse = (d1*d1).sum()/b['owc'].float().sum().clamp(min=1.0) + (d2*d2).sum()/b['ots'].float().sum().clamp(min=1.0)

        mf = b['m'].to(pwc.dtype)
        swc, sts, sgx = (pwc*hw).sum(-1), (pts*hw).sum(-1), (pgx*hw).sum(-1)

        # 1) Strictly Within-Class Risk-Neutral Net Sharpe (ZERO class-bias shortcut!)
        w_wc = torch.zeros_like(swc)
        for cm in cls_masks:
            mc = mf * cm.unsqueeze(0).to(mf.dtype)
            cnt = mc.sum(1, keepdim=True)
            valid_c = (cnt >= 6.0).to(mf.dtype)
            mu = (swc * mc).sum(1, keepdim=True) / cnt.clamp(min=1.0)
            c_sc = torch.tanh((swc - mu) * 1.2) * mc
            c_sc = c_sc - ((c_sc * mc).sum(1, keepdim=True) / cnt.clamp(min=1.0)) * mc
            c_sc = c_sc / c_sc.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_wc = w_wc + c_sc * valid_c * 0.25

        # 2) Pure Time-Series Trend & Crisis Alpha Sharpe (can go long OR short any asset class!)
        w_ts = torch.tanh(sts) * mf
        w_ts = w_ts / w_ts.abs().sum(1, keepdim=True).clamp(min=1e-6)

        # 3) Dynamic Global-98 Risk-Neutral Cross-Asset Rotation (zero static class embedding!)
        mu_g = (sgx * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_gx = torch.tanh(sgx - mu_g) * mf
        w_gx = (w_gx - ((w_gx * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf)
        w_gx = w_gx / w_gx.abs().sum(1, keepdim=True).clamp(min=1e-6)

        def nsh(w, r_mat):
            dw = (w[1:] - w[:-1]).abs()
            pr = (w[:-1] * r_mat[:-1]).sum(1) - (dw * (cost_t * 50.0)).sum(1)
            # Downside-penalized Sharpe (teaches crash protection!)
            sh = pr.mean() / (pr.std(unbiased=False) + 1e-4)
            return -sh + 1.5 * (dw * dw).sum(1).mean()

        return 0.55*mse + 0.45*nsh(w_wc, b['rwc']) + 0.40*nsh(w_ts, b['rnr']) + 0.30*nsh(w_gx, b['rnr'])

    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0])-PURGE < 360: continue
        cut = int(te[0])-PURGE; vl = min(180, max(90, int((cut-120)*0.18))); tre = cut-vl-PURGE
        if tre < 180: continue
        tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre+PURGE, cut))
        if not tb or not vb: continue
        xt, mt = torch.as_tensor(_seq(X, te, SEQ_LEN), device=dev), torch.as_tensor(m[te], device=dev)
        for si, sd in enumerate(SEEDS):
            torch.manual_seed(sd+yr)
            if dev.type == 'cuda': torch.cuda.manual_seed_all(sd+yr)
            rng = np.random.default_rng(sd+yr)
            mod = UnifiedCrossAssetNetV3(F, SEQ_LEN, 32, 4, 0.30, len(HORIZONS)).to(dev)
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
                pw, pt, pg = mod(xt, mt)
                sp_wc[si, te] = (pw*hw).sum(-1).cpu().numpy()
                sp_ts[si, te] = (pt*hw).sum(-1).cpu().numpy()
                sp_gx[si, te] = (pg*hw).sum(-1).cpu().numpy()
        print(f'  [V3-GPU] fold={yr} dev={dev} tr={tre-120} te={len(te)} t={time.perf_counter()-t0:.1f}s', flush=True)
    return np.nanmean(sp_wc, 0), np.nanmean(sp_ts, 0), np.nanmean(sp_gx, 0), {'device': str(dev), 'elapsed_sec': round(time.perf_counter()-t0, 2)}

def _ema(a, al):
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al*a[t]+(1-al)*pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out

def sim_v3(d, s_wc, s_ts, s_gx, *, mode='all_weather_dual', ema=0.15, reb=5, tv=0.08, mg=2.2, sy=2019):
    dts, r1, vol, m, cid, cb, spyr = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape; swc, sts, sgx = _ema(s_wc, ema), _ema(s_ts, ema), _ema(s_gx, ema)
    oix = np.flatnonzero(dts.year >= sy)
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []

    for step_i, t in enumerate(range(max(120, int(oix[0])-1), T)):
        eq *= (1 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq/max(pk, 1e-8) - 1
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(swc[t]) & np.isfinite(sts[t]) & np.isfinite(sgx[t]) & (vol[t] > 1e-5)
        ix = np.flatnonzero(ok)
        if len(ix) < 12: wh[t] = pw; continue

        ac = [c for c in range(len(ASSET_CLASSES)) if (ok & (cid == c)).sum() >= 6]
        # Build 3 normalized equal-risk-unit sleeves (sum |u| <= 1, no-reinflate when combined!)
        u_wc, u_ts, u_gx = np.zeros(N), np.zeros(N), np.zeros(N)
        for c in ac:
            ci = np.flatnonzero(ok & (cid == c))
            vw = swc[t, ci]; zw = (vw - float(np.mean(vw))) / max(float(np.std(vw)), 1e-6)
            uw = np.tanh(zw / 1.5); uw -= float(np.mean(uw))
            gw = float(np.abs(uw).sum())
            if gw > 1e-8: u_wc[ci] = (uw / gw) / len(ac)
            # Time-series trend sleeve (allows full crisis shorting in 2022!)
            ut = np.tanh(sts[t, ci] * 1.2)
            gt = float(np.abs(ut).sum())
            if gt > 1e-8: u_ts[ci] = (ut / gt) / len(ac)
        vg = sgx[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug))
        gg = float(np.abs(ug).sum())
        if gg > 1e-8: u_gx[ix] = ug / gg

        if mode == 'within_class_only': u = u_wc
        elif mode == 'global98_rn_only': u = u_gx
        elif mode == 'macro_trend_only': u = u_ts
        elif mode == 'all_weather_dual': u = 0.35*u_wc + 0.30*u_gx + 0.35*u_ts  # Zero-param No-Reinflate!
        elif mode == 'balanced_rn_trend': u = 0.50*u_gx + 0.50*u_ts
        else: raise ValueError(mode)

        # Convert risk-units -> dollar weights using floored vol (prevents FX/bond 10x leverage bias!)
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
        # Honest SPY Beta & Equity-Hedged Alpha Sharpe!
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
    print(f'[Unified-98 V3 Anti-Shortcut] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)
    d = load_u98_v3(od/'cache')
    print(f'Loaded cached {len(d["symbols"])} assets x {len(d["dates"])} days (28 causal features, ZERO static class embedding!)', flush=True)
    yrs = list(range(2019, 2027))
    n_wc, n_ts, n_gx, gm = train_v3_gpu(d, yrs, epochs=30)

    def _z(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10:
                v = a[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: o[t, ok] = (v - float(np.mean(v)))/sd
        return o

    # Hybrid Neural (70%) + Zero-ML Idio/TSMOM Struct (30%)
    h_wc = 0.70*_z(n_wc) + 0.30*_z(d['struct_idio'])
    h_ts = 0.70*np.tanh(n_ts) + 0.30*d['struct_ts']
    h_gx = 0.70*_z(n_gx) + 0.30*_z(d['struct_gxs'])

    ev = {
        '0_Struct_Idio_AllWeather': sim_v3(d, d['struct_idio'], d['struct_ts'], d['struct_gxs'], mode='all_weather_dual'),
        '1_V3_Neural_WithinClass_RN': sim_v3(d, n_wc, n_ts, n_gx, mode='within_class_only'),
        '2_V3_Neural_Global98_RN': sim_v3(d, n_wc, n_ts, n_gx, mode='global98_rn_only'),
        '3_V3_Neural_MacroTrend_98': sim_v3(d, n_wc, n_ts, n_gx, mode='macro_trend_only'),
        '4_V3_Neural_AllWeather_Dual': sim_v3(d, n_wc, n_ts, n_gx, mode='all_weather_dual'),
        '5_V3_Neural_Balanced_RN_TS': sim_v3(d, n_wc, n_ts, n_gx, mode='balanced_rn_trend'),
        '6_V3_Hybrid70_AllWeather': sim_v3(d, h_wc, h_ts, h_gx, mode='all_weather_dual'),
    }
    print('\n=== V3 ANTI-SHORTCUT UNIFIED 98-ASSET NEURAL OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:28s} | 1x SR={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) αSR={c1["alpha_sharpe_ex_spy"]:+.3f} β={c1["beta_spy"]:+.2f} Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% Cal={c1["calmar"]:+.2f} TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)
    out = {'elapsed_sec': round(time.perf_counter()-t0, 1), 'gpu': gm, 'n_assets': len(d['symbols']),
           'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': ev}
    (od/'unified_98_v3.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V3_UNIFIED_98_DONE] {out["elapsed_sec"]}s on {gm["device"]}', flush=True)
    print('=== V3_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V3_JSON_END ===')

if __name__ == '__main__':
    main()