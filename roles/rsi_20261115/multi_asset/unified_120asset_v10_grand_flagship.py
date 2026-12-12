"""V10 6.85M-Param Macro-FiLM / Perceiver-IO / TriStat-FiLM Flagship + 11.6M Cross-Gen Grand Ensemble."""
import concurrent.futures, copy, json, math, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_

ASSET_CLASSES = ['global_futures', 'us_equities', 'global_etfs', 'crypto_majors']
CLUSTERS = [
    ('eq_idx',   0, 3.0, ['ES=F', 'NQ=F', 'YM=F', 'RTY=F']),
    ('metals',   0, 3.0, ['GC=F', 'SI=F', 'HG=F', 'PL=F', 'PA=F']),
    ('energy',   0, 3.0, ['CL=F', 'NG=F', 'RB=F', 'HO=F']),
    ('agri',     0, 3.0, ['ZC=F', 'ZS=F', 'ZW=F', 'ZM=F', 'ZL=F', 'KC=F', 'SB=F', 'CC=F', 'CT=F']),
    ('rates',    0, 3.0, ['ZT=F', 'ZF=F', 'ZN=F', 'ZB=F']),
    ('fx',       0, 3.0, ['6E=F', '6J=F', '6B=F', '6A=F', '6C=F', '6S=F']),
    ('us_eq',    1, 5.0, [
        'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'AVGO', 'AMD', 'ORCL', 'CRM',
        'JPM', 'BAC', 'GS', 'MS', 'BLK', 'V', 'MA', 'SPGI',
        'LLY', 'UNH', 'JNJ', 'ABBV', 'MRK', 'TMO', 'ABT', 'ISRG',
        'CAT', 'GE', 'HON', 'UNP', 'RTX', 'DE', 'LMT', 'LIN',
        'XOM', 'CVX', 'COP', 'EOG', 'WMT', 'COST', 'HD', 'MCD', 'PG', 'KO', 'PEP', 'NKE', 'TJX',
        'NEE', 'DUK', 'SO', 'VZ', 'AMT',
    ]),
    ('intl_crd', 2, 4.0, ['EFA', 'EEM', 'EWJ', 'EWG', 'EWU', 'EWY', 'EWT', 'EWA', 'EWZ', 'FXI', 'LQD', 'HYG']),
    ('crypto',   3, 8.0, [
        'BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD', 'ADA-USD', 'DOGE-USD', 'LINK-USD',
        'LTC-USD', 'BCH-USD', 'AVAX-USD', 'DOT-USD', 'UNI7083-USD', 'ATOM-USD', 'XLM-USD', 'ETC-USD',
        'FIL-USD', 'NEAR-USD', 'AAVE-USD', 'TRX-USD', 'ALGO-USD', 'VET-USD', 'HBAR-USD', 'ICP-USD',
    ]),
]
CLUSTER_NAMES = [c[0] for c in CLUSTERS]
HORIZONS, SEEDS, PURGE = (10, 21, 42, 63), (101, 202, 303, 404, 505), 65


def _dl_one(sym: str, rng: str = '12y'):
    url = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={rng}&interval=1d'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.loads(r.read().decode())['chart']['result'][0]
            ts = pd.to_datetime(res['timestamp'], unit='s', utc=True).tz_convert(None).normalize()
            q = res['indicators']['quote'][0]
            adj = res['indicators'].get('adjclose', [{}])[0].get('adjclose')
            rc = np.asarray(q['close'], float)
            cl = np.asarray(adj, float) if adj is not None else rc
            rat = np.where((rc > 0) & np.isfinite(rc) & np.isfinite(cl), cl / rc, 1.0)
            df = pd.DataFrame({'c': cl, 'h': np.asarray(q['high'], float) * rat, 'l': np.asarray(q['low'], float) * rat}, index=ts)
            df = df[~df.index.duplicated(keep='last')].sort_index().replace([np.inf, -np.inf], np.nan).dropna(subset=['c'])
            return sym, df[df['c'] > 0]
        except Exception:
            time.sleep(0.3 * (k + 1))
    return sym, None


def _macd_odd(lc, vrp, fast, slow):
    raw = (lc.ewm(span=fast, adjust=False, min_periods=fast).mean() - lc.ewm(span=slow, adjust=False, min_periods=slow).mean()) / (vrp * math.sqrt(float(slow)))
    return np.tanh((raw / raw.rolling(63, min_periods=20).std().clip(lower=1e-4)) / 2.0)


def _donchian_odd(lc, lh, ll, win):
    hi = lh.rolling(win, min_periods=max(5, win // 3)).max()
    lo = ll.rolling(win, min_periods=max(5, win // 3)).min()
    return ((2.0 * lc - hi - lo) / (hi - lo).clip(lower=1e-5)).clip(-1.0, 1.0)


def load_u120_v10(cdir: Path, v6_cache: Path = Path('/content/multi_asset_v6/cache')) -> dict:
    cdir.mkdir(parents=True, exist_ok=True)
    syms, p_ids, cl_ids, costs = [], [], [], []
    for k, (_, pid, cb, slist) in enumerate(CLUSTERS):
        for s in slist:
            syms.append(s); p_ids.append(pid); cl_ids.append(k); costs.append(cb)

    v6_c = v6_cache / 'u162_c.csv'
    cp, hp, lp, sp = cdir / 'u120_c.csv', cdir / 'u120_h.csv', cdir / 'u120_l.csv', cdir / 'u120_spy.csv'
    if v6_c.is_file() and (v6_cache / 'u162_h.csv').is_file() and (v6_cache / 'u162_l.csv').is_file():
        cv6 = pd.read_csv(v6_c, index_col=0, parse_dates=True).astype(float)
        hv6 = pd.read_csv(v6_cache / 'u162_h.csv', index_col=0, parse_dates=True).astype(float)
        lv6 = pd.read_csv(v6_cache / 'u162_l.csv', index_col=0, parse_dates=True).astype(float)
        keep = [i for i, s in enumerate(syms) if s in cv6.columns]
        syms = [syms[i] for i in keep]; p_ids = [p_ids[i] for i in keep]; cl_ids = [cl_ids[i] for i in keep]; costs = [costs[i] for i in keep]
        c_all, h_all, l_all = cv6[syms], hv6[syms], lv6[syms]
        spy_c = cv6['SPY'] if 'SPY' in cv6.columns else pd.Series(dtype=float)
    elif cp.is_file() and sp.is_file():
        c_all = pd.read_csv(cp, index_col=0, parse_dates=True).astype(float)
        h_all = pd.read_csv(hp, index_col=0, parse_dates=True).astype(float)
        l_all = pd.read_csv(lp, index_col=0, parse_dates=True).astype(float)
        spy_c = pd.read_csv(sp, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
        keep = [i for i, s in enumerate(syms) if s in c_all.columns]
        syms = [syms[i] for i in keep]; p_ids = [p_ids[i] for i in keep]; cl_ids = [cl_ids[i] for i in keep]; costs = [costs[i] for i in keep]
        c_all, h_all, l_all = c_all[syms], h_all[syms], l_all[syms]
    else:
        raw = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for sym, df in ex.map(_dl_one, list(dict.fromkeys(syms + ['SPY']))):
                if df is not None and len(df) >= 700: raw[sym] = df
        keep = [i for i, s in enumerate(syms) if s in raw]
        syms = [syms[i] for i in keep]; p_ids = [p_ids[i] for i in keep]; cl_ids = [cl_ids[i] for i in keep]; costs = [costs[i] for i in keep]
        c_all = pd.DataFrame({s: raw[s]['c'] for s in syms}).sort_index()
        eq_cols = [s for s, k in zip(syms, cl_ids) if k == 6]
        c_all = c_all.loc[c_all[eq_cols].notna().sum(1) >= 35].ffill(limit=3)[syms].astype(float)
        h_all = pd.DataFrame({s: raw[s]['h'] for s in syms}).reindex(c_all.index).ffill(limit=3).fillna(c_all)[syms].astype(float)
        l_all = pd.DataFrame({s: raw[s]['l'] for s in syms}).reindex(c_all.index).ffill(limit=3).fillna(c_all)[syms].astype(float)
        spy_c = raw['SPY']['c'].reindex(c_all.index).ffill() if 'SPY' in raw else pd.Series(1.0, index=c_all.index)
        c_all.to_csv(cp); h_all.to_csv(hp); l_all.to_csv(lp); spy_c.to_frame('SPY').to_csv(sp)

    u_cls, u_cl, u_cost = np.asarray(p_ids, np.int64), np.asarray(cl_ids, np.int64), np.asarray(costs, float)
    r1 = c_all.pct_change(fill_method=None).clip(-0.30, 0.30)
    lc, lh, ll = np.log(c_all.clip(lower=1e-8)), np.log(np.maximum(h_all, c_all).clip(lower=1e-8)), np.log(np.minimum(l_all, c_all).clip(lower=1e-8))
    v10 = r1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    v20 = r1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    v60 = r1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    v252 = r1.rolling(252, min_periods=60).std().clip(lower=1e-4)
    vrp = (0.5 * v20 + 0.5 * v60).clip(lower=1e-4); vrp_fl = vrp.clip(lower=0.005)

    r_np = r1.to_numpy(float); T, N = r_np.shape
    idio_r = np.zeros((T, N), float)
    for k in range(len(CLUSTERS)):
        ix = np.flatnonzero(u_cl == k)
        if not len(ix): continue
        sub = r_np[:, ix]; ok_row = np.isfinite(sub).any(axis=1)
        cl_r = np.zeros(T, float); cl_r[ok_row] = np.nanmean(sub[ok_row], axis=1)
        f = pd.Series(cl_r, index=c_all.index); fv = f.rolling(60, min_periods=20).var().clip(lower=1e-8)
        for j in ix:
            s = r1.iloc[:, j]; beta = (s.rolling(60, min_periods=20).cov(f) / fv).shift(1).clip(-2.0, 3.0).fillna(1.0)
            idio_r[:, j] = (s - beta * f).fillna(0.0).to_numpy(float)
    idio_df = pd.DataFrame(idio_r, index=c_all.index, columns=syms); iv60 = idio_df.rolling(60, min_periods=20).std().clip(lower=1e-4)

    m5, m10 = np.tanh(((lc - lc.shift(5)) / (vrp * math.sqrt(5))) / 2.0), np.tanh(((lc - lc.shift(10)) / (vrp * math.sqrt(10))) / 2.0)
    m21, m63 = np.tanh(((lc - lc.shift(21)) / (vrp * math.sqrt(21))) / 2.0), np.tanh(((lc - lc.shift(63)) / (vrp * math.sqrt(63))) / 2.0)
    m126, m252 = np.tanh(((lc - lc.shift(126)) / (vrp * math.sqrt(126))) / 2.0), np.tanh(((lc - lc.shift(252)) / (vrp * math.sqrt(252))) / 2.0)
    mskp = np.tanh(((lc.shift(10) - lc.shift(252)) / (vrp * math.sqrt(242))) / 2.0)
    macd1, macd2, macd3 = _macd_odd(lc, vrp, 8, 24), _macd_odd(lc, vrp, 16, 48), _macd_odd(lc, vrp, 32, 96)
    don20, don63, don126, don252 = _donchian_odd(lc, lh, ll, 20), _donchian_odd(lc, lh, ll, 63), _donchian_odd(lc, lh, ll, 126), _donchian_odd(lc, lh, ll, 252)
    lma20, lma50, lma200 = np.tanh((lc - lc.rolling(20, min_periods=10).mean()) / (vrp * 4.5)), np.tanh((lc - lc.rolling(50, min_periods=20).mean()) / (vrp * 7.0)), np.tanh((lc - lc.rolling(200, min_periods=60).mean()) / (vrp * 14.0))
    tq21, tq63 = np.tanh((r1.rolling(21, min_periods=10).mean() / v20) * 4.0), np.tanh((r1.rolling(63, min_periods=20).mean() / v60) * 6.0)
    pf63 = (r1 > 0).astype(float).rolling(63, min_periods=20).mean() * 2.0 - 1.0
    im21, im63, im126 = np.tanh((idio_df.rolling(21, min_periods=10).sum() / (iv60 * math.sqrt(21))) / 2.0), np.tanh((idio_df.rolling(63, min_periods=20).sum() / (iv60 * math.sqrt(63))) / 2.0), np.tanh((idio_df.rolling(126, min_periods=40).sum() / (iv60 * math.sqrt(126))) / 2.0)
    acc1, acc2 = m21 - m63, m63 - m252
    rz = (r1 / v60).clip(-4.0, 4.0)
    skew63 = np.tanh((rz ** 3).rolling(63, min_periods=20).mean() / 3.0)
    clv21 = np.tanh((((2.0 * lc - lh - ll) / (lh - ll).clip(lower=1e-5)).clip(-1.0, 1.0)).rolling(21, min_periods=10).mean() * 3.0)

    def _grk(df): return np.nan_to_num(2.0 * df.rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0).astype(np.float32)
    def _rk_by(df, ids, kmax):
        out = np.zeros(df.shape, np.float32)
        for k in range(kmax):
            ix = np.flatnonzero(ids == k)
            if len(ix): out[:, ix] = np.nan_to_num(2.0 * df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    X_odd = np.stack([
        _tn(m5), _tn(m10), _tn(m21), _tn(m63), _tn(m126), _tn(m252), _tn(mskp),
        _tn(macd1), _tn(macd2), _tn(macd3), _tn(don20), _tn(don63), _tn(don126), _tn(don252),
        _tn(lma20), _tn(lma50), _tn(lma200), _tn(tq21), _tn(tq63), _tn(pf63),
        _tn(im21), _tn(im63), _tn(im126), _grk(macd2), _grk(m126), _rk_by(im126, u_cl, len(CLUSTERS)),
        _tn(acc1), _tn(acc2), _tn(skew63), _tn(clv21), _rk_by(m63, u_cls, len(ASSET_CLASSES)), _grk(im63),
    ], -1).astype(np.float32)

    vrat1, vrat2 = np.tanh(-np.log(v10 / v60)), np.tanh(np.log(v20 / v252))
    vofv = np.tanh(v10.rolling(20, min_periods=10).std() / v60 - 0.5)
    hlr = np.tanh((lh - ll).rolling(20, min_periods=10).mean() / (vrp * 1.5) - 1.0)
    vrk, abs1, abs2 = _grk(v60), np.abs(_tn(macd2)), np.abs(_tn(m126))
    jmp = (r1.abs() > 2.0 * v60).astype(float).rolling(20, min_periods=10).mean() * 4.0 - 0.5
    disp = np.repeat(np.tanh((np.nanstd(_tn(macd2), 1, keepdims=True) - 0.45) * 2.5), N, 1)
    sync = np.abs(np.nanmean(np.sign(np.nan_to_num(r_np)), 1))
    sync_m = np.repeat(pd.Series(sync).rolling(20, min_periods=5).mean().fillna(0.2).to_numpy(np.float32)[:, None] * 2.0 - 0.5, N, 1)
    kurt63 = np.tanh(((rz ** 4).rolling(63, min_periods=20).mean() - 3.0) / 8.0)
    ok_r = np.isfinite(r_np).any(axis=1); mkt_r = np.zeros(T, float); mkt_r[ok_r] = np.nanmean(r_np[ok_r], axis=1)
    mkt_s = pd.Series(mkt_r, index=c_all.index)
    cmkt63 = np.stack([np.nan_to_num(r1.iloc[:, j].rolling(63, min_periods=20).corr(mkt_s).to_numpy(np.float32), nan=0.0).clip(-1.0, 1.0) for j in range(N)], 1)
    X_even = np.stack([
        _tn(vrat1), _tn(vrat2), _tn(vofv), _tn(hlr), vrk, abs1, abs2, _tn(jmp),
        disp.astype(np.float32), sync_m.astype(np.float32), _tn(kurt63), cmkt63.astype(np.float32),
    ], -1).astype(np.float32)

    def _ewma(a, hl):
        lam = math.exp(-math.log(2.0) / hl); o = np.empty_like(a); o[0] = a[0]
        for t in range(1, len(a)): o[t] = (1.0 - lam) * a[t] + lam * o[t - 1]
        return o

    MS_odd = np.concatenate([X_odd, _ewma(X_odd, 5.0), _ewma(X_odd, 21.0), _ewma(X_odd, 63.0)], -1).astype(np.float32)
    MS_even = np.concatenate([X_even, _ewma(X_even, 5.0), _ewma(X_even, 21.0), _ewma(X_even, 63.0)], -1).astype(np.float32)
    struct_ts = (0.25 * _tn(macd2) + 0.25 * _tn(macd3) + 0.20 * _tn(m126) + 0.15 * _tn(m252) + 0.15 * _tn(don126)).astype(np.float64)
    struct_xs = (0.35 * _grk(macd2) + 0.35 * _grk(m126) + 0.30 * _rk_by(im126, u_cl, len(CLUSTERS))).astype(np.float64)

    vnp = vrp_fl.to_numpy(float); vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(r_np), 0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    lcnp = lc.to_numpy(float)
    y_ts, y_xs = np.full((T, N, len(HORIZONS)), np.nan, np.float32), np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    rnr = np.zeros((T, N), np.float32)
    rnr[:-1] = np.clip(np.nan_to_num(r_np[1:]) / np.maximum(np.nan_to_num(vnp[:-1], nan=0.02), 0.005), -5.0, 5.0)
    for hi_i, H in enumerate(HORIZONS):
        fwd = np.full((T, N), np.nan)
        fwd[:T - H] = (lcnp[H:] - lcnp[:T - H]) / (np.maximum(vnp[:T - H], 0.005) * math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0); y_ts[:, :, hi_i] = fwd.astype(np.float32)
        for t in range(T):
            ok = mask[t] & np.isfinite(fwd[t])
            if ok.sum() >= 10:
                v = fwd[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: y_xs[t, ok, hi_i] = ((v - float(np.mean(v))) / sd).astype(np.float32)

    spy_r = np.nan_to_num(spy_c.reindex(c_all.index).pct_change(fill_method=None).to_numpy(float)) if len(spy_c) else np.zeros(T)
    return {
        'dates': c_all.index, 'symbols': syms, 'cls_ids': u_cls, 'cluster_ids': u_cl, 'cost_bps': u_cost,
        'ret1': np.nan_to_num(r_np), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask,
        'MS_odd': MS_odd, 'MS_even': MS_even, 'struct_ts': struct_ts, 'struct_xs': struct_xs,
        'Y_ts': y_ts, 'Y_xs': y_xs, 'r_next_risk': rnr, 'spy_r': spy_r,
    }


# ==================== 3 SCALED-UP ORTHOGONAL MACRO-FILM / PERCEIVER ARCHITECTURES (~6.85M PARAMS) ====================
class GRN(nn.Module):
    def __init__(self, di, do, drop=0.33):
        super().__init__()
        self.f1, self.f2 = nn.Linear(di, do), nn.Linear(do, do * 2)
        self.sk = nn.Linear(di, do) if di != do else nn.Identity()
        self.dp, self.nm = nn.Dropout(drop), nn.LayerNorm(do)
    def forward(self, x):
        a, g = self.f2(self.dp(F_.gelu(self.f1(x)))).chunk(2, -1)
        return self.nm(self.sk(x) + a * torch.sigmoid(g))


def _pool_macro_tokens(h, mf, mask, cm, ev_logits, k_cl):
    cl_l = ev_logits[:, :, :k_cl].masked_fill((cm == 0)[None, :, :] | (~mask)[:, :, None], -1e4)
    cl_w = torch.softmax(cl_l, dim=1) * cm[None, :, :] * mf
    z_cl = torch.einsum('bnk,bnd->bkd', cl_w, h)
    gl_l = ev_logits[:, :, k_cl:].masked_fill((~mask)[:, :, None], -1e4)
    gl_w = torch.softmax(gl_l, dim=1) * mf
    z_gl = torch.einsum('bng,bnd->bgd', gl_w, h)
    return torch.cat([z_cl, z_gl], 1)


class Fam1_DeepFiLM_MacroAttn(nn.Module):
    """~2.4M-Param Dual-Stage Macro-FiLM Network w/ 3-Layer 15x15 Macro Token Self-Attention."""
    def __init__(self, mo=128, me=48, d=240, heads=8, k_cl=9, n_gl=6, drop=0.33, nh=4):
        super().__init__()
        nf = mo + me; self.k_cl, self.n_gl = k_cl, n_gl
        self.nm = nn.LayerNorm(nf); self.g1, self.g2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.pw1 = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 32), nn.GELU(), nn.Linear(32, k_cl + n_gl))
        self.pw2 = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 32), nn.GELU(), nn.Linear(32, k_cl + n_gl))
        self.att1 = nn.TransformerEncoderLayer(d, heads, d * 3, drop, F_.gelu, batch_first=True, norm_first=True)
        self.att2 = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, d * 3, drop, F_.gelu, batch_first=True, norm_first=True) for _ in range(2)])
        self.f1 = nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d * 2))
        self.f2 = nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d * 2))
        self.nm1, self.nm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids, ev1, ev2):
        h = self.g1(self.nm(x)); mf = mask.unsqueeze(-1).to(h.dtype); cm = F_.one_hot(cl_ids, self.k_cl).to(h.dtype)
        z1 = self.att1(_pool_macro_tokens(h, mf, mask, cm, ev1, self.k_cl))
        gam1, bet1 = self.f1(torch.cat([torch.einsum('bkd,nk->bnd', z1[:, :self.k_cl], cm), z1[:, self.k_cl:].mean(1, keepdim=True).expand_as(h)], -1)).chunk(2, -1)
        h = self.nm1(h * (1.0 + torch.tanh(gam1)) + bet1) * mf
        h = self.g2(h)
        z2 = _pool_macro_tokens(h, mf, mask, cm, ev2, self.k_cl)
        for blk in self.att2: z2 = blk(z2)
        gam2, bet2 = self.f2(torch.cat([torch.einsum('bkd,nk->bnd', z2[:, :self.k_cl], cm), z2[:, self.k_cl:].mean(1, keepdim=True).expand_as(h)], -1)).chunk(2, -1)
        hf = self.nm2(h * (1.0 + torch.tanh(gam2)) + bet2) * mf
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        ev1, ev2 = self.pw1(xe).float(), self.pw2(xe).float()
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids, ev1, ev2)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids, ev1, ev2)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


class Fam2_PerceiverMacroNet(nn.Module):
    """~2.3M-Param Vol-Weighted Pooling + 15x15 Macro Self-Attn + Perceiver-IO 120x15 Cross-Attn Decode."""
    def __init__(self, mo=128, me=48, d=256, heads=8, k_cl=9, n_gl=6, drop=0.33, nh=4):
        super().__init__()
        nf = mo + me; self.k_cl, self.n_gl, self.h, self.dh = k_cl, n_gl, heads, d // heads
        self.nm = nn.LayerNorm(nf); self.g1, self.g2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.pw = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 32), nn.GELU(), nn.Linear(32, k_cl + n_gl))
        self.attns = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, d * 3, drop, F_.gelu, batch_first=True, norm_first=True) for _ in range(2)])
        self.nq, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wkv, self.wproj = nn.Linear(d, d), nn.Linear(d, d * 2), nn.Linear(d, d)
        self.film = nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d * 2))
        self.fnm, self.dp = nn.LayerNorm(d), nn.Dropout(drop)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids, ev_l):
        b, n, _ = x.shape; h = self.g2(self.g1(self.nm(x))); mf = mask.unsqueeze(-1).to(h.dtype)
        cm = F_.one_hot(cl_ids, self.k_cl).to(h.dtype)
        z = _pool_macro_tokens(h, mf, mask, cm, ev_l, self.k_cl)
        for blk in self.attns: z = blk(z)
        q = self.wq(self.nq(h)).reshape(b, n, self.h, self.dh).transpose(1, 2)
        k, v = self.wkv(self.nkv(z)).reshape(b, self.k_cl + self.n_gl, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        dec = self.wproj(F_.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, -1))
        zb = torch.einsum('bkd,nk->bnd', z[:, :self.k_cl], cm)
        gam, bet = self.film(torch.cat([zb, dec], -1)).chunk(2, -1)
        hf = self.fnm((h + self.dp(dec)) * (1.0 + torch.tanh(gam)) + bet) * mf
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        ev_l = self.pw(xe).float()
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids, ev_l)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids, ev_l)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


class _MacroMixBlock(nn.Module):
    def __init__(self, n_tok=10, d=240, drop=0.33):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.tk = nn.Sequential(nn.Linear(n_tok, n_tok * 4), nn.GELU(), nn.Dropout(drop), nn.Linear(n_tok * 4, n_tok))
        self.ch = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d))
        self.dp = nn.Dropout(drop)
    def forward(self, z):
        z = z + self.dp(self.tk(self.n1(z).transpose(1, 2)).transpose(1, 2))
        return z + self.dp(self.ch(self.n2(z)))


class Fam3_TriStat_FiLM_Mixer(nn.Module):
    """~2.1M-Param Tri-Statistic 10-Token Macro MLP-Mixer w/ FiLM Multiplicative Conditioning."""
    def __init__(self, mo=128, me=48, d=240, k_cl=9, drop=0.33, nh=4):
        super().__init__()
        nf = mo + me; self.k_cl = k_cl
        self.nm = nn.LayerNorm(nf); self.g1, self.g2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.p_cl, self.p_gl = nn.Linear(d * 3, d), nn.Linear(d * 3, d)
        self.mix = nn.ModuleList([_MacroMixBlock(k_cl + 1, d, drop) for _ in range(4)])
        self.film = nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d * 2))
        self.fnm = nn.LayerNorm(d)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids):
        h = self.g2(self.g1(self.nm(x))); mf = mask.unsqueeze(-1).to(h.dtype)
        cm = F_.one_hot(cl_ids, self.k_cl).to(h.dtype)
        cl_cnt = torch.einsum('bn,nk->bk', mf.squeeze(-1), cm).unsqueeze(-1).clamp(min=1.0)
        z_cl = F_.gelu(self.p_cl(torch.cat([
            torch.einsum('bnd,nk->bkd', h * mf, cm) / cl_cnt,
            torch.sqrt(torch.einsum('bnd,nk->bkd', (h * h) * mf, cm) / cl_cnt + 1e-6),
            (h.abs() * mf).unsqueeze(2).mul(cm[None, :, :, None]).amax(dim=1),
        ], -1)))
        gl_cnt = mf.sum(1, keepdim=True).clamp(min=1.0)
        z_gl = F_.gelu(self.p_gl(torch.cat([
            (h * mf).sum(1, keepdim=True) / gl_cnt,
            torch.sqrt(((h * h) * mf).sum(1, keepdim=True) / gl_cnt + 1e-6),
            (h.abs() * mf).amax(dim=1, keepdim=True),
        ], -1)))
        z = torch.cat([z_cl, z_gl], 1)
        for blk in self.mix: z = blk(z)
        zb = torch.einsum('bkd,nk->bnd', z[:, :self.k_cl], cm)
        zg = z[:, self.k_cl:].expand_as(h)
        gam, bet = self.film(torch.cat([zb, zg], -1)).chunk(2, -1)
        hf = self.fnm(h * (1.0 + torch.tanh(gam)) + bet) * mf
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


def train_v10_gpu(name: str, factory, d: dict, yrs: list[int], *, epochs: int = 26, lr: float = 7.5e-4):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if (dev.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = (dev.type == 'cuda')
    dts, Xo, Xe, yts, yxs, rnr, m = d['dates'], d['MS_odd'], d['MS_even'], d['Y_ts'], d['Y_xs'], d['r_next_risk'], d['mask']
    cl_t = torch.as_tensor(d['cluster_ids'], dtype=torch.long, device=dev)
    cost_t = torch.as_tensor(d['cost_bps'] * 1e-4, dtype=torch.float32, device=dev)
    hw = torch.tensor([0.10, 0.25, 0.35, 0.30], dtype=torch.float32, device=dev)
    cl_masks = [torch.as_tensor(d['cluster_ids'] == k, dtype=torch.bool, device=dev) for k in range(len(CLUSTERS))]
    p_masks = [torch.as_tensor(d['cls_ids'] == pid, dtype=torch.bool, device=dev) for pid in range(len(ASSET_CLASSES))]
    T, N = m.shape
    sp_ts, sp_xs = np.full((len(SEEDS), T, N), np.nan), np.full((len(SEEDS), T, N), np.nan)
    t0 = time.perf_counter()

    with torch.no_grad():
        chk = factory().to(dev).eval(); n_params = sum(p.numel() for p in chk.parameters())
        xo_t, xe_t = torch.randn(2, N, Xo.shape[2], device=dev), torch.randn(2, N, Xe.shape[2], device=dev)
        mk_t = torch.ones(2, N, dtype=torch.bool, device=dev)
        a1, a2 = chk(xo_t, xe_t, mk_t, cl_t); b1, b2 = chk(-xo_t, xe_t, mk_t, cl_t)
        err = max(float((a1 + b1).abs().max()), float((a2 + b2).abs().max()))
        assert err < 1e-5, f'{name} OddSym failed: {err}'
        print(f'  [{name}] params={n_params:,} | OddSym err={err:.2e} | amp={amp_dtype}', flush=True)

    def blks(rows, bsz=96):
        out = []
        for s in range(0, len(rows), bsz):
            tg = rows[s:s + bsz]
            if len(tg) < 16: continue
            out.append({
                'xo': torch.as_tensor(Xo[tg], device=dev), 'xe': torch.as_tensor(Xe[tg], device=dev),
                'm': torch.as_tensor(m[tg], device=dev),
                'yts': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev), 'ots': torch.as_tensor(np.isfinite(yts[tg]) & m[tg, :, None], device=dev),
                'yxs': torch.as_tensor(np.nan_to_num(yxs[tg]), device=dev), 'oxs': torch.as_tensor(np.isfinite(yxs[tg]) & m[tg, :, None], device=dev),
                'rnr': torch.as_tensor(rnr[tg], device=dev),
            })
        return out

    def loss_fn(mod, b):
        xo_i, xe_i = b['xo'], b['xe']
        if mod.training:
            xo_i = xo_i + 0.05 * torch.randn_like(xo_i)
            xe_i = xe_i + 0.03 * torch.randn_like(xe_i)
            xo_i = xo_i * ((torch.rand((1, 1, xo_i.shape[-1]), device=dev) > 0.10).to(xo_i.dtype) * (1.0 / 0.90))
        pts, pxs = mod(xo_i, xe_i, b['m'], cl_t)
        pts, pxs = pts.float(), pxs.float()
        d1 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        d2 = torch.where(b['oxs'], pxs - b['yxs'], torch.zeros_like(pxs))
        mse = (d1 * d1).sum() / b['ots'].float().sum().clamp(min=1.0) + (d2 * d2).sum() / b['oxs'].float().sum().clamp(min=1.0)
        mf = b['m'].float(); sts, sxs = (pts * hw).sum(-1), (pxs * hw).sum(-1)

        w_fut, act_f = torch.zeros_like(sts), torch.zeros((sts.shape[0], 1), device=dev)
        for cm in cl_masks[:6]:
            mc = mf * cm.unsqueeze(0).float(); n_k = mc.sum(1, keepdim=True); vc = (n_k >= 2.0).float()
            act_f = act_f + vc
            wt = torch.tanh(sts * 1.2) * mc; wt = wt / wt.abs().sum(1, keepdim=True).clamp(min=(0.35 * n_k).clamp(min=1.0))
            w_fut = w_fut + wt * vc
        w_ts = 0.25 * (w_fut / act_f.clamp(min=1.0))
        for cm in (cl_masks[6], cl_masks[7], cl_masks[8]):
            mc = mf * cm.unsqueeze(0).float(); n_k = mc.sum(1, keepdim=True); vc = (n_k >= 4.0).float()
            wt = torch.tanh(sts * 1.2) * mc; wt = wt / wt.abs().sum(1, keepdim=True).clamp(min=(0.35 * n_k).clamp(min=1.0))
            w_ts = w_ts + 0.25 * wt * vc

        w_wc = torch.zeros_like(sts)
        for pm in p_masks:
            mc = mf * pm.unsqueeze(0).float(); n_p = mc.sum(1, keepdim=True); vp = (n_p >= 6.0).float()
            mu_p = (sxs * mc).sum(1, keepdim=True) / n_p.clamp(min=1.0)
            ww = torch.tanh(sxs - mu_p) * mc; ww = ww - ((ww * mc).sum(1, keepdim=True) / n_p.clamp(min=1.0)) * mc
            ww = ww / ww.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_wc = w_wc + 0.25 * ww * vp

        mu_x = (sxs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_xs = torch.tanh(sxs - mu_x) * mf
        w_xs = w_xs - ((w_xs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
        w_xs = w_xs / w_xs.abs().sum(1, keepdim=True).clamp(min=1e-6)
        w_j = 0.45 * w_ts + 0.45 * w_xs + 0.10 * w_wc
        smooth = 0.12 * ((sts[1:] - sts[:-1]).pow(2).mean() + (sxs[1:] - sxs[:-1]).pow(2).mean())
        def net_ss(w):
            dw = (w[1:] - w[:-1]).abs(); pr = (w[:-1] * b['rnr'][:-1]).sum(1) - (dw * (cost_t * 75.0)).sum(1)
            sh = pr.mean() / (pr.std(unbiased=False) + 1e-4)
            dn = torch.sqrt(torch.clamp(-pr, min=0.0).pow(2).mean() + 1e-6)
            cvar10 = torch.topk(-pr, max(4, int(0.10 * len(pr)))).values.mean()
            return -(0.65 * sh + 0.35 * (pr.mean() / (dn + 1e-4))) + 4.0 * (dw * dw).sum(1).mean() + 0.25 * cvar10
        return 0.35 * mse + 0.30 * net_ss(w_ts) + 0.30 * net_ss(w_xs) + 0.45 * net_ss(w_j) + smooth

    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0]) - PURGE < 380: continue
        cut = int(te[0]) - PURGE; vl = min(180, max(90, int((cut - 120) * 0.18))); tre = cut - vl - PURGE
        if tre < 180: continue
        tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre + PURGE, cut))
        if not tb or not vb: continue
        nb_t = max(len(tb) - 1, 1)
        te_chunks = [te[i:i + 96] for i in range(0, len(te), 96)]
        for si, sd in enumerate(SEEDS):
            torch.manual_seed(sd + yr)
            if dev.type == 'cuda': torch.cuda.manual_seed_all(sd + yr)
            rng = np.random.default_rng(sd + yr)
            mod = factory().to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=3.0e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - 3, 1), eta_min=lr * 0.1)
            scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))
            top3, bv, bad = [], 1e9, 0
            for ep in range(epochs):
                mod.train()
                if ep < 3:
                    for pg in opt.param_groups: pg['lr'] = lr * (ep + 1) / 3.0
                for bi in rng.permutation(len(tb)):
                    w_rec = 0.60 + 0.40 * (float(bi) / nb_t)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp): loss = w_rec * loss_fn(mod, tb[bi])
                    if scaler.is_enabled():
                        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); scaler.step(opt); scaler.update()
                    else:
                        loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                if ep >= 2: sch.step()
                mod.eval()
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    v = sum(float(loss_fn(mod, b).item()) for b in vb) / len(vb)
                top3.append((v, copy.deepcopy(mod.state_dict())))
                top3 = sorted(top3, key=lambda x: x[0])[:3]
                if v < bv - 1e-5: bv, bad = v, 0
                else:
                    bad += 1
                    if bad >= 6: break
            avg_sd = {k: (sum(sd_i[k] for _, sd_i in top3) / len(top3) if top3[0][1][k].is_floating_point() else top3[0][1][k]) for k in top3[0][1]}
            mod.load_state_dict(avg_sd); mod.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                for tc in te_chunks:
                    pt, px = mod(torch.as_tensor(Xo[tc], device=dev), torch.as_tensor(Xe[tc], device=dev), torch.as_tensor(m[tc], device=dev), cl_t)
                    sp_ts[si, tc], sp_xs[si, tc] = (pt.float() * hw).sum(-1).cpu().numpy(), (px.float() * hw).sum(-1).cpu().numpy()
        print(f'  [{name}] fold={yr} tr={tre-120} te={len(te)} t={time.perf_counter()-t0:.1f}s', flush=True)
    ok_ts, ok_xs = np.isfinite(sp_ts).any(0), np.isfinite(sp_xs).any(0)
    m_ts, m_xs = np.full((T, N), np.nan), np.full((T, N), np.nan)
    m_ts[ok_ts] = np.nanmean(sp_ts[:, ok_ts], 0); m_xs[ok_xs] = np.nanmean(sp_xs[:, ok_xs], 0)
    return m_ts, m_xs, {'params': n_params, 'elapsed_sec': round(time.perf_counter() - t0, 2)}


def _ema(a, al):
    if isinstance(al, (tuple, list)): return 0.5 * _ema(a, al[0]) + 0.5 * _ema(a, al[1])
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al * a[t] + (1.0 - al) * pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out


def _dual_vol(w, csh90, csh20):
    return max(math.sqrt(max(float(w @ csh90 @ w), 1e-10) * 252.0), 0.85 * math.sqrt(max(float(w @ csh20 @ w), 1e-10) * 252.0))


def _norm_sleeve(w, csh90, csh20, tv, mg, cap=0.05):
    gr = float(np.abs(w).sum())
    if gr <= 1e-12: return np.zeros_like(w)
    w = np.clip(w / gr, -cap, cap)
    return w * min(mg / max(float(np.abs(w).sum()), 1e-6), tv / max(_dual_vol(w, csh90, csh20), 0.03))


def _stat_audit(nr: np.ndarray, alpha_r: np.ndarray, od: pd.DatetimeIndex) -> dict:
    ys = {}
    for yr in sorted(set(od.year)):
        sr = nr[od.year == yr]
        if len(sr) >= 20:
            ys[str(yr)] = {'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252)), 3),
                           'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100, 2)}
    tstat = float(np.mean(alpha_r) / max(float(np.std(alpha_r, ddof=1)) / math.sqrt(max(len(alpha_r), 1)), 1e-12))
    rng_b = np.random.default_rng(42); bl = 21; nb = (len(nr) + bl - 1) // bl
    starts = rng_b.integers(0, len(nr), size=(500, nb))
    bidx = (starts[:, :, None] + np.arange(bl)[None, None, :]) % len(nr)
    bs = nr[bidx.reshape(500, -1)[:, :len(nr)]]
    bs_sr = (bs.mean(1) / np.maximum(bs.std(1, ddof=1), 1e-12)) * math.sqrt(252.0)
    ci95 = [round(float(np.percentile(bs_sr, 2.5)), 4), round(float(np.percentile(bs_sr, 97.5)), 4)]
    sr_ns = float(np.mean(nr) / max(float(np.std(nr, ddof=1)), 1e-12))
    z = (nr - float(np.mean(nr))) / max(float(np.std(nr, ddof=1)), 1e-12)
    skew, kurt = float(np.mean(z ** 3)), float(np.mean(z ** 4))
    denom = math.sqrt(max(1.0 - skew * sr_ns + ((kurt - 1.0) / 4.0) * (sr_ns ** 2), 1e-8) / max(len(nr) - 1, 1))
    psr = round(0.5 * (1.0 + math.erf((sr_ns / denom) / math.sqrt(2.0))), 5)
    return {'yearly_sharpe': ys, 'alpha_tstat_ex_spy': round(tstat, 3), 'boot_sr_ci95': ci95, 'psr_gt0': psr}


def sim_v10(d, s_ts, s_xs, *, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.06, reb=5, tv=0.08, mg=2.2, beta_cap=None, sy=2019):
    dts, r1, vol, m, cid, clid, cb, spyr = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cluster_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape; sts, sxs = _ema(s_ts, ema), _ema(s_xs, ema); oix = np.flatnonzero(dts.year >= sy)
    es_idx = d['symbols'].index('ES=F') if 'ES=F' in d['symbols'] else None
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []
    for step_i, t in enumerate(range(max(120, int(oix[0]) - 1), T)):
        eq *= (1.0 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq / max(pk, 1e-8) - 1.0
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(sts[t]) & np.isfinite(sxs[t]) & (vol[t] > 1e-5); ix = np.flatnonzero(ok)
        if len(ix) < 16: wh[t] = pw; continue

        cw90, cw20 = r1[max(0, t - 89):t + 1], r1[max(0, t - 19):t + 1]
        cv90, cv20 = np.cov(cw90, rowvar=False), np.cov(cw20, rowvar=False)
        csh90 = 0.65 * cv90 + 0.35 * np.diag(np.maximum(np.diag(cv90), 0.005 ** 2))
        csh20 = 0.65 * cv20 + 0.35 * np.diag(np.maximum(np.diag(cv20), 0.005 ** 2))

        u_ts = np.zeros(N); act_fut = [k for k in range(6) if (ok & (clid == k)).sum() >= 2]
        if act_fut:
            for k in act_fut:
                ci = np.flatnonzero(ok & (clid == k)); sc = sts[t, ci]
                ut = np.tanh(sc / max(float(np.sqrt(np.mean(sc * sc))), 0.35))
                u_ts[ci] = (ut / max(float(np.abs(ut).sum()), 0.35 * len(ci))) * (0.25 / len(act_fut))
        for k in (6, 7, 8):
            ci = np.flatnonzero(ok & (clid == k))
            if len(ci) >= 4:
                sc = sts[t, ci]; ut = np.tanh(sc / max(float(np.sqrt(np.mean(sc * sc))), 0.35))
                u_ts[ci] = (ut / max(float(np.abs(ut).sum()), 0.35 * len(ci))) * 0.25
        w_ts = np.zeros(N); w_ts[ix] = u_ts[ix] / vol[t, ix]
        w_ts = _norm_sleeve(w_ts, csh90, csh20, tv * min(1.0, float(np.abs(u_ts).sum()) / 0.45), mg, cap=0.05)

        vg = sxs[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug))
        u_xs = np.zeros(N); gg = float(np.abs(ug).sum())
        if gg > 1e-8: u_xs[ix] = ug / gg
        w_xs = np.zeros(N); w_xs[ix] = u_xs[ix] / vol[t, ix]
        w_xs = _norm_sleeve(w_xs, csh90, csh20, tv, mg, cap=0.05)

        u_wc = np.zeros(N); act_p = [p for p in range(4) if (ok & (cid == p)).sum() >= 6]
        for p in act_p:
            pi = np.flatnonzero(ok & (cid == p)); vp = sxs[t, pi]; zp = (vp - float(np.mean(vp))) / max(float(np.std(vp)), 1e-6)
            up = np.tanh(zp / 1.5); up -= float(np.mean(up)); gp = float(np.abs(up).sum())
            if gp > 1e-8: u_wc[pi] = (up / gp) / len(act_p)
        w_wc = np.zeros(N); w_wc[ix] = u_wc[ix] / vol[t, ix]
        w_wc = _norm_sleeve(w_wc, csh90, csh20, tv, mg, cap=0.05)

        wr = w_ts_wt * w_ts + w_xs_wt * w_xs + w_wc_wt * w_wc
        ev = _dual_vol(wr, csh90, csh20)
        etv = tv * max(0.55, 1.0 + 3.5 * (dd + 0.03)) if dd < -0.03 else tv
        wt = np.clip(wr * min(mg / max(float(np.abs(wr).sum()), 1e-6), etv / max(ev, 1e-4)), -0.055, 0.055)
        if beta_cap is not None and es_idx is not None:
            cw60 = r1[max(0, t - 59):t + 1]; ph, eh = cw60 @ wt, cw60[:, es_idx]
            bh = float(np.cov(ph, eh)[0, 1] / max(float(np.var(eh)), 1e-8))
            if abs(bh) > beta_cap:
                wt[es_idx] = float(np.clip(wt[es_idx] - (bh - np.sign(bh) * beta_cap), -0.055, 0.055))
        wn = np.where(np.abs(wt - pw) >= 0.005, wt, pw); gn = float(np.abs(wn).sum())
        if gn > mg: wn *= (mg / gn)
        wh[t] = wn; pw = wn
        if t >= int(oix[0]): dnets.append(float(np.sum(wn)))

    od = dts[oix]; we = wh[oix - 1]; wp = np.vstack([np.zeros((1, N)), we[:-1]])
    grs = np.sum(we * r1[oix], 1); dwa = np.abs(we - wp); c1x = np.sum(dwa * (cb[None, :] * 1e-4), 1); tod = np.sum(dwa, 1)
    spy_o = spyr[oix]; attr, cl_attr = {}, {}
    for c_i, cn in enumerate(ASSET_CLASSES):
        ci = np.flatnonzero(cid == c_i)
        cr = np.sum(we[:, ci] * r1[oix][:, ci] - dwa[:, ci] * (cb[ci][None, :] * 1e-4), 1)
        attr[cn] = {'tot_ret_pct': round(float(np.sum(cr)) * 100, 2), 'sharpe_contrib': round(float((np.mean(cr) / max(np.std(cr, ddof=1), 1e-12)) * math.sqrt(252)), 3)}
    for k, kn in enumerate(CLUSTER_NAMES):
        ci = np.flatnonzero(clid == k)
        cr = np.sum(we[:, ci] * r1[oix][:, ci] - dwa[:, ci] * (cb[ci][None, :] * 1e-4), 1)
        cl_attr[kn] = {'tot_ret_pct': round(float(np.sum(cr)) * 100, 2), 'sharpe_contrib': round(float((np.mean(cr) / max(np.std(cr, ddof=1), 1e-12)) * math.sqrt(252)), 3)}
    def stf(mul, with_audit=False):
        nr = grs - mul * c1x; eqc = np.cumprod(1.0 + nr); ar = float(eqc[-1] ** (252.0 / len(nr)) - 1.0)
        sh = float((np.mean(nr) / max(np.std(nr, ddof=1), 1e-12)) * math.sqrt(252)); md = float(np.min(eqc / np.maximum.accumulate(eqc) - 1.0))
        beta_spy = float(np.cov(nr, spy_o)[0, 1] / max(np.var(spy_o), 1e-12)); alpha_r = nr - beta_spy * spy_o
        alpha_sh = float((np.mean(alpha_r) / max(np.std(alpha_r, ddof=1), 1e-12)) * math.sqrt(252))
        subs = {}
        for sn, smk in [('2019_2021', (od.year >= 2019) & (od.year <= 2021)), ('2022_Bear', od.year == 2022), ('2023_2024', (od.year >= 2023) & (od.year <= 2024)), ('2025_2026', od.year >= 2025)]:
            sr = nr[smk]
            if len(sr) >= 20: subs[sn] = {'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252)), 3), 'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100, 2)}
        mo = (1.0 + pd.Series(nr, index=od)).resample('ME').prod() - 1.0
        res = {'sharpe': round(sh, 4), 'alpha_sharpe_ex_spy': round(alpha_sh, 4), 'beta_spy': round(beta_spy, 3),
               'ann_ret_pct': round(ar * 100, 2), 'tot_ret_pct': round(float(eqc[-1] - 1.0) * 100, 2),
               'mdd_pct': round(md * 100, 2), 'calmar': round(ar / abs(md), 3) if md < -1e-6 else 0.0,
               'ann_to_x': round(float(np.mean(tod) * 252), 2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we), 1))), 3),
               'mean_net': round(float(np.mean(dnets)), 4), 'win_mo_pct': round(float((mo > 0).mean() * 100), 1),
               'subwindows': subs, 'monthly_rets': {str(k.strftime('%Y-%m')): round(float(v) * 100, 2) for k, v in mo.items()}}
        if with_audit: res.update(_stat_audit(nr, alpha_r, od))
        return res
    lw = sorted([(d['symbols'][i], CLUSTER_NAMES[clid[i]], round(float(wh[-1, i]), 4)) for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    s1, s2 = stf(1.0, True), stf(2.0, False)
    return {'cost1': {k: v for k, v in s1.items() if k != 'monthly_rets'}, 'cost2': {k: v for k, v in s2.items() if k != 'monthly_rets'},
            'monthly_rets_1x': s1['monthly_rets'], 'class_attr': attr, 'cluster_attr': cl_attr,
            'top_longs': lw[:10], 'top_shorts': lw[-10:][::-1], 'latest_date': str(dts[-1].date())}


def main():
    t0 = time.perf_counter(); od = Path('/content/multi_asset_v10'); od.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'[Unified-120 V10 Grand Flagship 6.85M] torch={torch.__version__} gpu={gpu_name}', flush=True)
    d = load_u120_v10(od / 'cache')
    cc = {ASSET_CLASSES[c]: int((d['cls_ids'] == c).sum()) for c in range(len(ASSET_CLASSES))}
    clc = {CLUSTER_NAMES[k]: int((d['cluster_ids'] == k).sum()) for k in range(len(CLUSTERS))}
    print(f'Loaded {len(d["symbols"])} assets x {len(d["dates"])} days | 176 dims | pillars={cc}', flush=True)
    yrs = list(range(2019, 2027))

    a_ts, a_xs, ma = train_v10_gpu('Fam1_DeepFiLM_2.4M',       lambda: Fam1_DeepFiLM_MacroAttn(128, 48, 224, 8, 9, 6, 0.33, 4),  d, yrs, epochs=26, lr=7.5e-4)
    b_ts, b_xs, mb = train_v10_gpu('Fam2_PerceiverMacro_2.3M', lambda: Fam2_PerceiverMacroNet(128, 48, 240, 8, 9, 6, 0.33, 4),     d, yrs, epochs=26, lr=7.5e-4)
    c_ts, c_xs, mc = train_v10_gpu('Fam3_TriStatFiLM_2.1M',    lambda: Fam3_TriStat_FiLM_Mixer(128, 48, 224, 9, 0.33, 4),           d, yrs, epochs=26, lr=8.0e-4)
    np.savez_compressed(od / 'v10_preds.npz', a_ts=a_ts, a_xs=a_xs, b_ts=b_ts, b_xs=b_xs, c_ts=c_ts, c_xs=c_xs)

    def _rn(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10: v = a[t, ok]; o[t, ok] = v / max(float(np.sqrt(np.mean(v * v))), 1e-6)
        return o

    e_ts = 0.40 * _rn(a_ts) + 0.30 * _rn(b_ts) + 0.30 * _rn(c_ts)
    e_xs = 0.40 * _rn(a_xs) + 0.30 * _rn(b_xs) + 0.30 * _rn(c_xs)

    ev = {
        '0_Struct_120_V10':              sim_v10(d, d['struct_ts'], d['struct_xs'], w_ts_wt=0.50, w_xs_wt=0.50, w_wc_wt=0.0, ema=0.07),
        '1_Fam1_DeepFiLM_2.4M':          sim_v10(d, a_ts, a_xs, w_ts_wt=0.50, w_xs_wt=0.50, w_wc_wt=0.0, ema=0.07),
        '2_Fam2_PerceiverMacro_2.3M':    sim_v10(d, b_ts, b_xs, w_ts_wt=0.50, w_xs_wt=0.50, w_wc_wt=0.0, ema=0.07),
        '3_Fam3_TriStatFiLM_2.1M':       sim_v10(d, c_ts, c_xs, w_ts_wt=0.50, w_xs_wt=0.50, w_wc_wt=0.0, ema=0.07),
        '4_Ens3Fam_V10_4Pillar_TSOnly':  sim_v10(d, e_ts, e_xs, w_ts_wt=1.00, w_xs_wt=0.00, w_wc_wt=0.0, ema=0.07),
        '5_Ens3Fam_V10_Global120_RN':    sim_v10(d, e_ts, e_xs, w_ts_wt=0.00, w_xs_wt=1.00, w_wc_wt=0.0, ema=0.07),
        '6_Ens3Fam_V10_Master_50_50':    sim_v10(d, e_ts, e_xs, w_ts_wt=0.50, w_xs_wt=0.50, w_wc_wt=0.0, ema=0.07),
        '7_Ens3Fam_V10_Master_45_45_10': sim_v10(d, e_ts, e_xs, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.06),
        '8_Ens3Fam_V10_Master_DualEMA':  sim_v10(d, e_ts, e_xs, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=(0.05, 0.10)),
        '9_Ens3Fam_V10_Master_BetaCap20': sim_v10(d, e_ts, e_xs, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.06, beta_cap=0.20),
    }
    v8_p, v9_p = Path('/content/multi_asset_v8/v8_preds.npz'), Path('/content/multi_asset_v9/v9_preds.npz')
    if v8_p.is_file() and v9_p.is_file():
        v8z, v9z = np.load(v8_p), np.load(v9_p)
        g_ts = 0.55 * e_ts + 0.25 * _rn(v9z['b_ts']) + 0.10 * _rn(v9z['a_ts']) + 0.10 * _rn(v8z['b_ts'])
        g_xs = 0.55 * e_xs + 0.25 * _rn(v9z['b_xs']) + 0.10 * _rn(v9z['a_xs']) + 0.10 * _rn(v8z['b_xs'])
        ev['10_GrandEns_V8_V9_V10_11M'] = sim_v10(d, g_ts, g_xs, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.06)

    tot_p = ma['params'] + mb['params'] + mc['params']
    print(f'\n=== V10 120-ASSET 3-FAMILY ({tot_p:,} PARAMS) + GRAND ENSEMBLE OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:31s} | 1x={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) αSR={c1["alpha_sharpe_ex_spy"]:+.3f}(t={c1["alpha_tstat_ex_spy"]:+.2f}) CI95={c1["boot_sr_ci95"]} PSR={c1["psr_gt0"]:.3f} Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)

    best_k = max([k for k in ev if not k.startswith('0_')], key=lambda k: ev[k]['cost1']['sharpe'])
    keep_mo = {'0_Struct_120_V10', '5_Ens3Fam_V10_Global120_RN', '7_Ens3Fam_V10_Master_45_45_10', '10_GrandEns_V8_V9_V10_11M', best_k}
    compact_ev = {k: ({kk: vv for kk, vv in v.items() if kk != 'monthly_rets_1x'} | ({'monthly_rets_1x': v['monthly_rets_1x']} if k in keep_mo else {})) for k, v in ev.items()}
    out = {'elapsed_sec': round(time.perf_counter() - t0, 1), 'gpu': gpu_name, 'total_params': tot_p,
           'families': {'Fam1': ma, 'Fam2': mb, 'Fam3': mc}, 'n_assets': len(d['symbols']),
           'class_counts': cc, 'cluster_counts': clc, 'best_model': best_k,
           'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': compact_ev}
    (od / 'unified_120_v10.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V10_UNIFIED_120_DONE] {out["elapsed_sec"]}s on {gpu_name} | total_params={tot_p:,} | best={best_k}', flush=True)
    print('=== V10_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V10_JSON_END ===')

if __name__ == '__main__':
    main()
