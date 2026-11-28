"""V7 Ultimate 4.4M-Param 120-Asset 9-Cluster Odd-Symmetric Cross-Sectional Neural Engine."""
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
HORIZONS, SEEDS, PURGE = (5, 10, 21, 42, 63), (101, 202, 303, 404), 65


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


def load_u120_v7(cdir: Path, v6_cache: Path = Path('/content/multi_asset_v6/cache')) -> dict:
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

    u_cls = np.asarray(p_ids, np.int64)
    u_cl = np.asarray(cl_ids, np.int64)
    u_cost = np.asarray(costs, float)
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

    r_np = r1.to_numpy(float); T, N = r_np.shape
    idio_r = np.zeros((T, N), float)
    for k in range(len(CLUSTERS)):
        ix = np.flatnonzero(u_cl == k)
        if not len(ix): continue
        f = pd.Series(np.nanmean(r_np[:, ix], axis=1), index=c_all.index)
        fv = f.rolling(60, min_periods=20).var().clip(lower=1e-8)
        for j in ix:
            s = r1.iloc[:, j]
            beta = (s.rolling(60, min_periods=20).cov(f) / fv).shift(1).clip(-2.0, 3.0).fillna(1.0)
            idio_r[:, j] = (s - beta * f).fillna(0.0).to_numpy(float)
    idio_df = pd.DataFrame(idio_r, index=c_all.index, columns=syms)
    iv60 = idio_df.rolling(60, min_periods=20).std().clip(lower=1e-4)

    # 26 STRICTLY ODD DIRECTIONAL FEATURES
    m5  = np.tanh(((lc - lc.shift(5))   / (vrp * math.sqrt(5)))   / 2.0)
    m10 = np.tanh(((lc - lc.shift(10))  / (vrp * math.sqrt(10)))  / 2.0)
    m21 = np.tanh(((lc - lc.shift(21))  / (vrp * math.sqrt(21)))  / 2.0)
    m63 = np.tanh(((lc - lc.shift(63))  / (vrp * math.sqrt(63)))  / 2.0)
    m126 = np.tanh(((lc - lc.shift(126)) / (vrp * math.sqrt(126))) / 2.0)
    m252 = np.tanh(((lc - lc.shift(252)) / (vrp * math.sqrt(252))) / 2.0)
    mskp = np.tanh(((lc.shift(10) - lc.shift(252)) / (vrp * math.sqrt(242))) / 2.0)
    macd1, macd2, macd3 = _macd_odd(lc, vrp, 8, 24), _macd_odd(lc, vrp, 16, 48), _macd_odd(lc, vrp, 32, 96)
    don20, don63, don126, don252 = _donchian_odd(lc, lh, ll, 20), _donchian_odd(lc, lh, ll, 63), _donchian_odd(lc, lh, ll, 126), _donchian_odd(lc, lh, ll, 252)
    lma20  = np.tanh((lc - lc.rolling(20,  min_periods=10).mean()) / (vrp * 4.5))
    lma50  = np.tanh((lc - lc.rolling(50,  min_periods=20).mean()) / (vrp * 7.0))
    lma200 = np.tanh((lc - lc.rolling(200, min_periods=60).mean()) / (vrp * 14.0))
    tq21 = np.tanh((r1.rolling(21, min_periods=10).mean() / v20) * 4.0)
    tq63 = np.tanh((r1.rolling(63, min_periods=20).mean() / v60) * 6.0)
    pf63 = (r1 > 0).astype(float).rolling(63, min_periods=20).mean() * 2.0 - 1.0
    im21  = np.tanh((idio_df.rolling(21,  min_periods=10).sum() / (iv60 * math.sqrt(21)))  / 2.0)
    im63  = np.tanh((idio_df.rolling(63,  min_periods=20).sum() / (iv60 * math.sqrt(63)))  / 2.0)
    im126 = np.tanh((idio_df.rolling(126, min_periods=40).sum() / (iv60 * math.sqrt(126))) / 2.0)

    def _grk(df): return np.nan_to_num(2.0 * df.rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0).astype(np.float32)
    def _crk(df):
        out = np.zeros(df.shape, np.float32)
        for k in range(len(CLUSTERS)):
            ix = np.flatnonzero(u_cl == k)
            if len(ix): out[:, ix] = np.nan_to_num(2.0 * df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    X_odd = np.stack([
        _tn(m5), _tn(m10), _tn(m21), _tn(m63), _tn(m126), _tn(m252), _tn(mskp),
        _tn(macd1), _tn(macd2), _tn(macd3), _tn(don20), _tn(don63), _tn(don126), _tn(don252),
        _tn(lma20), _tn(lma50), _tn(lma200), _tn(tq21), _tn(tq63), _tn(pf63),
        _tn(im21), _tn(im63), _tn(im126), _grk(macd2), _grk(m126), _crk(im126),
    ], -1).astype(np.float32)  # [T, N, 26]

    # 10 STRICTLY EVEN FEATURES
    vrat1, vrat2 = np.tanh(-np.log(v10 / v60)), np.tanh(np.log(v20 / v252))
    vofv = np.tanh(v10.rolling(20, min_periods=10).std() / v60 - 0.5)
    hlr = np.tanh((lh - ll).rolling(20, min_periods=10).mean() / (vrp * 1.5) - 1.0)
    vrk, abs1, abs2 = _grk(v60), np.abs(_tn(macd2)), np.abs(_tn(m126))
    jmp = (r1.abs() > 2.0 * v60).astype(float).rolling(20, min_periods=10).mean() * 4.0 - 0.5
    disp = np.repeat(np.tanh((np.nanstd(_tn(macd2), 1, keepdims=True) - 0.45) * 2.5), N, 1)
    sync = np.abs(np.nanmean(np.sign(np.nan_to_num(r_np)), 1))
    sync_m = np.repeat(pd.Series(sync).rolling(20, min_periods=5).mean().fillna(0.2).to_numpy(np.float32)[:, None] * 2.0 - 0.5, N, 1)
    X_even = np.stack([_tn(vrat1), _tn(vrat2), _tn(vofv), _tn(hlr), vrk, abs1, abs2, _tn(jmp), disp.astype(np.float32), sync_m.astype(np.float32)], -1).astype(np.float32)

    def _ewma(a, hl):
        lam = math.exp(-math.log(2.0) / hl); o = np.empty_like(a); o[0] = a[0]
        for t in range(1, len(a)): o[t] = (1.0 - lam) * a[t] + lam * o[t - 1]
        return o

    # 4 Causal Multi-Horizon Scales -> 104 ODD + 40 EVEN = 144 DIMS
    MS_odd = np.concatenate([X_odd, _ewma(X_odd, 5.0), _ewma(X_odd, 21.0), _ewma(X_odd, 63.0)], -1).astype(np.float32)
    MS_even = np.concatenate([X_even, _ewma(X_even, 5.0), _ewma(X_even, 21.0), _ewma(X_even, 63.0)], -1).astype(np.float32)

    struct_ts = (0.25 * _tn(macd2) + 0.25 * _tn(macd3) + 0.20 * _tn(m126) + 0.15 * _tn(m252) + 0.15 * _tn(don126)).astype(np.float64)
    struct_xs = (0.35 * _grk(macd2) + 0.35 * _grk(m126) + 0.30 * _crk(im126)).astype(np.float64)

    vnp = vrp_fl.to_numpy(float); vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(r_np), 0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    lcnp = lc.to_numpy(float)
    y_ts = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    y_xs = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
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


# ==================== 3 ORTHOGONAL TENSOR-CORE ODD-SYMMETRIC ARCHITECTURES (~4.4M PARAMS) ====================
class GRN(nn.Module):
    def __init__(self, di, do, drop=0.30):
        super().__init__()
        self.f1, self.f2 = nn.Linear(di, do), nn.Linear(do, do * 2)
        self.sk = nn.Linear(di, do) if di != do else nn.Identity()
        self.dp, self.nm = nn.Dropout(drop), nn.LayerNorm(do)
    def forward(self, x):
        a, g = self.f2(self.dp(F_.gelu(self.f1(x)))).chunk(2, -1)
        return self.nm(self.sk(x) + a * torch.sigmoid(g))


class ClusterBiasBlock(nn.Module):
    def __init__(self, d=256, heads=8, ffn=3, k_cl=9, drop=0.30):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, d * 3), nn.Linear(d, d)
        self.cl_bias = nn.Parameter(torch.zeros(heads, k_cl, k_cl))
        self.ff = nn.Sequential(nn.Linear(d, d * ffn), nn.GELU(), nn.Dropout(drop), nn.Linear(d * ffn, d))
        self.dp_p, self.dp = drop, nn.Dropout(drop)
    def forward(self, h, mask, cl_ids):
        b, n, d = h.shape
        q, k, v = self.qkv(self.n1(h)).reshape(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        bias = self.cl_bias[:, cl_ids[:, None], cl_ids[None, :]].unsqueeze(0).to(q.dtype).expand(b, -1, -1, -1).clone()
        kp = ~mask
        ap = kp.all(1)
        if ap.any(): kp = kp.clone(); kp[ap, 0] = False
        bias = bias.masked_fill(kp[:, None, None, :], -1e4)
        a = F_.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dp_p if self.training else 0.0)
        h = h + self.dp(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        h = h + self.dp(self.ff(self.n2(h)))
        return h * mask.unsqueeze(-1).to(h.dtype)


class Arch1_CrossClusterTrans(nn.Module):
    """~2.45M-Param 120-Asset Cross-Attention Transformer w/ Learned 9x9 Cluster-Pair Attention Bias."""
    def __init__(self, mo=104, me=40, d=256, heads=8, k_cl=9, drop=0.30, nh=5):
        super().__init__()
        nf = mo + me
        self.nm = nn.LayerNorm(nf); self.vsn1, self.vsn2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.xs = nn.ModuleList([ClusterBiasBlock(d, heads, 3, k_cl, drop) for _ in range(3)])
        self.xa = nn.Parameter(torch.zeros(1)); self.fnm = nn.LayerNorm(d)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids):
        ha = self.vsn2(self.vsn1(self.nm(x)))
        hx = ha
        for blk in self.xs: hx = blk(hx, mask, cl_ids)
        hf = self.fnm(ha + torch.tanh(self.xa) * (hx - ha)) * mask.unsqueeze(-1).to(ha.dtype)
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


class _SwiGLUBlock(nn.Module):
    def __init__(self, d=288, ff=384, drop=0.30):
        super().__init__()
        self.nm = nn.LayerNorm(d)
        self.w_in = nn.Linear(d, ff * 2)
        self.w_out = nn.Linear(ff, d)
        self.dp = nn.Dropout(drop)
    def forward(self, h):
        a, g = self.w_in(self.nm(h)).chunk(2, -1)
        return h + self.dp(self.w_out(self.dp(a * F_.silu(g))))


class Arch2_SwiGLUMacroGate(nn.Module):
    """~1.20M-Param Deep Residual SwiGLU Network w/ Hierarchical Cluster-Mean & Global-Mean Gating."""
    def __init__(self, mo=104, me=40, d=288, ff=384, k_cl=9, drop=0.30, nh=5):
        super().__init__()
        nf = mo + me; self.k_cl = k_cl
        self.in_nm = nn.LayerNorm(nf); self.in_p = nn.Linear(nf, d)
        self.blocks = nn.ModuleList([_SwiGLUBlock(d, ff, drop) for _ in range(3)])
        self.ctx_g = nn.Linear(d * 3, d); self.ctx_p = nn.Linear(d * 3, d)
        self.fnm = nn.LayerNorm(d); self.dp = nn.Dropout(drop)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids):
        h = self.dp(F_.silu(self.in_p(self.in_nm(x))))
        for blk in self.blocks: h = blk(h)
        mf = mask.unsqueeze(-1).to(h.dtype)
        gl_m = (h * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        cm = F_.one_hot(cl_ids, self.k_cl).to(h.dtype)  # [N, K]
        cl_cnt = torch.einsum('bn,nk->bk', mf.squeeze(-1), cm).unsqueeze(-1).clamp(min=1.0)
        cl_m = torch.einsum('bnd,nk->bkd', h * mf, cm) / cl_cnt
        cl_h = torch.einsum('bkd,nk->bnd', cl_m, cm)
        cat = torch.cat([h, h - cl_h, h - gl_m.expand_as(h)], -1)
        hf = self.fnm(h + torch.sigmoid(self.ctx_g(cat)) * F_.gelu(self.ctx_p(cat))) * mf
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


class _ClusterMixBlock(nn.Module):
    def __init__(self, k_cl=9, d=256, drop=0.30):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.tk = nn.Sequential(nn.Linear(k_cl, k_cl * 4), nn.GELU(), nn.Dropout(drop), nn.Linear(k_cl * 4, k_cl))
        self.ch = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d))
        self.dp = nn.Dropout(drop)
    def forward(self, z):
        z = z + self.dp(self.tk(self.n1(z).transpose(1, 2)).transpose(1, 2))
        return z + self.dp(self.ch(self.n2(z)))


class Arch3_ClusterFactorMixer(nn.Module):
    """~780K-Param 9-Cluster Macro Prototype MLP-Mixer w/ Gated Broadcast Cross-Injection."""
    def __init__(self, mo=104, me=40, d=256, k_cl=9, drop=0.30, nh=5):
        super().__init__()
        nf = mo + me; self.k_cl = k_cl
        self.nm = nn.LayerNorm(nf); self.g1, self.g2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.mix = nn.ModuleList([_ClusterMixBlock(k_cl, d, drop) for _ in range(2)])
        self.bg, self.bp = nn.Linear(d * 2, d), nn.Linear(d * 2, d); self.fnm = nn.LayerNorm(d)
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 2))
    def _core(self, x, mask, cl_ids):
        h = self.g2(self.g1(self.nm(x))); mf = mask.unsqueeze(-1).to(h.dtype)
        cm = F_.one_hot(cl_ids, self.k_cl).to(h.dtype)
        cl_cnt = torch.einsum('bn,nk->bk', mf.squeeze(-1), cm).unsqueeze(-1).clamp(min=1.0)
        z = torch.einsum('bnd,nk->bkd', h * mf, cm) / cl_cnt
        for blk in self.mix: z = blk(z)
        zb = torch.einsum('bkd,nk->bnd', z, cm)
        cat = torch.cat([h, zb], -1)
        hf = self.fnm(h + torch.sigmoid(self.bg(cat)) * F_.gelu(self.bp(cat))) * mf
        return self.hts(hf), self.hxs(hf)
    def forward(self, xo, xe, mask, cl_ids):
        tp, xp = self._core(torch.cat([xo, xe], -1), mask, cl_ids)
        tn, xn = self._core(torch.cat([-xo, xe], -1), mask, cl_ids)
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (tp - tn) * g[:, :, 0:1], 0.5 * (xp - xn) * g[:, :, 1:2]


def train_arch_gpu(name: str, factory, d: dict, yrs: list[int], *, epochs: int = 28, lr: float = 7.5e-4):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if (dev.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    use_amp = (dev.type == 'cuda')
    dts, Xo, Xe, yts, yxs, rnr, m = d['dates'], d['MS_odd'], d['MS_even'], d['Y_ts'], d['Y_xs'], d['r_next_risk'], d['mask']
    cl_t = torch.as_tensor(d['cluster_ids'], dtype=torch.long, device=dev)
    cost_t = torch.as_tensor(d['cost_bps'] * 1e-4, dtype=torch.float32, device=dev)
    hw = torch.tensor([0.08, 0.14, 0.26, 0.28, 0.24], dtype=torch.float32, device=dev)
    cl_masks = [torch.as_tensor(d['cluster_ids'] == k, dtype=torch.bool, device=dev) for k in range(len(CLUSTERS))]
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
            xo_i = xo_i + 0.04 * torch.randn_like(xo_i)
            xe_i = xe_i + 0.03 * torch.randn_like(xe_i)
        pts, pxs = mod(xo_i, xe_i, b['m'], cl_t)
        pts, pxs = pts.float(), pxs.float()
        d1 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        d2 = torch.where(b['oxs'], pxs - b['yxs'], torch.zeros_like(pxs))
        mse = (d1 * d1).sum() / b['ots'].float().sum().clamp(min=1.0) + (d2 * d2).sum() / b['oxs'].float().sum().clamp(min=1.0)
        mf = b['m'].float(); sts, sxs = (pts * hw).sum(-1), (pxs * hw).sum(-1)
        w_ts, w_wc, act_c = torch.zeros_like(sts), torch.zeros_like(sts), torch.zeros((sts.shape[0], 1), device=dev)
        for cm in cl_masks:
            mc = mf * cm.unsqueeze(0).float(); n_k = mc.sum(1, keepdim=True); vc = (n_k >= 2.0).float()
            act_c = act_c + vc
            wt = torch.tanh(sts * 1.2) * mc; wt = wt / wt.abs().sum(1, keepdim=True).clamp(min=(0.35 * n_k).clamp(min=1.0))
            w_ts = w_ts + wt * vc
            mu_c = (sxs * mc).sum(1, keepdim=True) / n_k.clamp(min=1.0)
            ww = torch.tanh(sxs - mu_c) * mc; ww = ww - ((ww * mc).sum(1, keepdim=True) / n_k.clamp(min=1.0)) * mc
            ww = ww / ww.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_wc = w_wc + ww * vc
        w_ts = w_ts / act_c.clamp(min=1.0); w_wc = w_wc / act_c.clamp(min=1.0)
        mu_x = (sxs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_xs = torch.tanh(sxs - mu_x) * mf
        w_xs = w_xs - ((w_xs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
        w_xs = w_xs / w_xs.abs().sum(1, keepdim=True).clamp(min=1e-6)
        w_j = 0.65 * w_ts + 0.25 * w_xs + 0.10 * w_wc
        def net_ss(w):
            dw = (w[1:] - w[:-1]).abs(); pr = (w[:-1] * b['rnr'][:-1]).sum(1) - (dw * (cost_t * 60.0)).sum(1)
            sh = pr.mean() / (pr.std(unbiased=False) + 1e-4)
            dn = torch.sqrt(torch.clamp(-pr, min=0.0).pow(2).mean() + 1e-6)
            return -(0.65 * sh + 0.35 * (pr.mean() / (dn + 1e-4))) + 3.0 * (dw * dw).sum(1).mean()
        return 0.38 * mse + 0.32 * net_ss(w_ts) + 0.22 * net_ss(w_xs) + 0.42 * net_ss(w_j)

    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0]) - PURGE < 380: continue
        cut = int(te[0]) - PURGE; vl = min(180, max(90, int((cut - 120) * 0.18))); tre = cut - vl - PURGE
        if tre < 180: continue
        tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre + PURGE, cut))
        if not tb or not vb: continue
        te_chunks = [te[i:i + 128] for i in range(0, len(te), 128)]
        for si, sd in enumerate(SEEDS):
            torch.manual_seed(sd + yr)
            if dev.type == 'cuda': torch.cuda.manual_seed_all(sd + yr)
            rng = np.random.default_rng(sd + yr)
            mod = factory().to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=2.0e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - 3, 1), eta_min=lr * 0.1)
            scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))
            bsd, bv, bad = copy.deepcopy(mod.state_dict()), 1e9, 0
            for ep in range(epochs):
                mod.train()
                if ep < 3:
                    for pg in opt.param_groups: pg['lr'] = lr * (ep + 1) / 3.0
                for bi in rng.permutation(len(tb)):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp): loss = loss_fn(mod, tb[bi])
                    if scaler.is_enabled():
                        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); scaler.step(opt); scaler.update()
                    else:
                        loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                if ep >= 2: sch.step()
                mod.eval()
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    v = sum(float(loss_fn(mod, b).item()) for b in vb) / len(vb)
                if v < bv - 1e-5: bv, bsd, bad = v, copy.deepcopy(mod.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 6: break
            mod.load_state_dict(bsd); mod.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                for tc in te_chunks:
                    pt, px = mod(torch.as_tensor(Xo[tc], device=dev), torch.as_tensor(Xe[tc], device=dev), torch.as_tensor(m[tc], device=dev), cl_t)
                    sp_ts[si, tc], sp_xs[si, tc] = (pt.float() * hw).sum(-1).cpu().numpy(), (px.float() * hw).sum(-1).cpu().numpy()
        print(f'  [{name}] fold={yr} tr={tre-120} te={len(te)} t={time.perf_counter()-t0:.1f}s', flush=True)
    return np.nanmean(sp_ts, 0), np.nanmean(sp_xs, 0), {'params': n_params, 'elapsed_sec': round(time.perf_counter() - t0, 2)}


def _ema(a, al):
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al * a[t] + (1.0 - al) * pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out


def sim_v7(d, s_ts, s_xs, *, mode='ts65_xs25_wc10', alloc='div_rp', ema=0.12, reb=5, tv=0.08, mg=2.4, sy=2019):
    dts, r1, vol, m, cid, clid, cb, spyr = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cluster_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape; K = len(CLUSTERS); sts, sxs = _ema(s_ts, ema), _ema(s_xs, ema); oix = np.flatnonzero(dts.year >= sy)
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []
    for step_i, t in enumerate(range(max(120, int(oix[0]) - 1), T)):
        eq *= (1.0 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq / max(pk, 1e-8) - 1.0
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(sts[t]) & np.isfinite(sxs[t]) & (vol[t] > 1e-5); ix = np.flatnonzero(ok)
        if len(ix) < 16: wh[t] = pw; continue

        u_ts, u_xs, u_wc = np.zeros(N), np.zeros(N), np.zeros(N)
        for k in range(K):
            ci = np.flatnonzero(ok & (clid == k))
            if len(ci) < 2: continue
            sc_c = sts[t, ci]
            u_ts[ci] = np.tanh(sc_c / max(float(np.sqrt(np.mean(sc_c * sc_c))), 0.35))
            vx = sxs[t, ci]; zx = (vx - float(np.mean(vx))) / max(float(np.std(vx)), 1e-6)
            uw = np.tanh(zx / 1.5); uw -= float(np.mean(uw)); u_wc[ci] = uw
        vg = sxs[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug)); u_xs[ix] = ug

        if mode == 'ts_only': u = u_ts
        elif mode == 'global_rn': u = u_xs
        elif mode == 'within_cl_rn': u = u_wc
        elif mode == 'ts65_xs35': u = 0.65 * u_ts + 0.35 * u_xs
        elif mode == 'ts65_xs25_wc10': u = 0.65 * u_ts + 0.25 * u_xs + 0.10 * u_wc
        else: raise ValueError(mode)

        cw = r1[max(0, t - 89):t + 1]; wr = np.zeros(N)
        if mode == 'global_rn':
            wr[ix] = u[ix] / vol[t, ix]; gr = float(np.abs(wr).sum())
            if gr > 1e-12: wr = np.clip(wr / gr, -0.05, 0.05)
        else:
            W_cl = np.zeros((K, N)); act_k = []
            for k in range(K):
                ci = np.flatnonzero(ok & (clid == k))
                if len(ci) < 2: continue
                wk = u[ci] / vol[t, ci]; gw = float(np.abs(wk).sum())
                if gw <= 1e-10: continue
                cap_k = max(0.12, 1.8 / len(ci))
                wk = np.clip(wk / gw, -cap_k, cap_k)
                cv_k = np.cov(cw[:, ci], rowvar=False)
                csh_k = 0.70 * cv_k + 0.30 * np.diag(np.maximum(np.diag(cv_k), 0.005 ** 2))
                ev_k = math.sqrt(max(float(wk @ csh_k @ wk), 1e-10) * 252.0)
                conv_k = min(1.0, float(np.sqrt(np.mean(u[ci] ** 2))) / 0.35)
                W_cl[k, ci] = wk * (conv_k / max(ev_k, 0.04)); act_k.append(k)
            if act_k:
                b = np.zeros(K)
                if alloc == 'div_rp' and len(act_k) >= 2:
                    R_k = cw[:, ix] @ W_cl[act_k][:, ix].T
                    sd_k = np.maximum(np.std(R_k, 0), 1e-5); Z_k = R_k / sd_k[None, :]
                    C_k = (Z_k.T @ Z_k) / max(len(Z_k) - 1, 1); C_sh = 0.70 * C_k + 0.30 * np.eye(len(act_k))
                    inv_deg = 1.0 / np.maximum(np.sum(np.maximum(C_sh, 0.0), axis=1), 0.5)
                    inv_deg /= inv_deg.sum(); b[act_k] = inv_deg
                else:
                    b[act_k] = 1.0 / len(act_k)
                wr = (b[:, None] * W_cl).sum(axis=0)

        cv_g = np.cov(cw, rowvar=False); csh_g = 0.65 * cv_g + 0.35 * np.diag(np.maximum(np.diag(cv_g), 0.005 ** 2))
        ev = math.sqrt(max(float(wr @ csh_g @ wr), 1e-10) * 252.0)
        etv = tv * max(0.55, 1.0 + 3.5 * (dd + 0.03)) if dd < -0.03 else tv
        wt = np.clip(wr * min(mg / max(float(np.abs(wr).sum()), 1e-6), etv / max(ev, 1e-4)), -0.06, 0.06)
        wn = np.where(np.abs(wt - pw) >= 0.004, wt, pw); gn = float(np.abs(wn).sum())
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
    def stf(mul):
        nr = grs - mul * c1x; eqc = np.cumprod(1.0 + nr); ar = float(eqc[-1] ** (252.0 / len(nr)) - 1.0)
        sh = float((np.mean(nr) / max(np.std(nr, ddof=1), 1e-12)) * math.sqrt(252)); md = float(np.min(eqc / np.maximum.accumulate(eqc) - 1.0))
        beta_spy = float(np.cov(nr, spy_o)[0, 1] / max(np.var(spy_o), 1e-12)); alpha_r = nr - beta_spy * spy_o
        alpha_sh = float((np.mean(alpha_r) / max(np.std(alpha_r, ddof=1), 1e-12)) * math.sqrt(252))
        subs = {}
        for sn, smk in [('2019_2021', (od.year >= 2019) & (od.year <= 2021)), ('2022_Bear', od.year == 2022), ('2023_2024', (od.year >= 2023) & (od.year <= 2024)), ('2025_2026', od.year >= 2025)]:
            sr = nr[smk]
            if len(sr) >= 20: subs[sn] = {'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252)), 3), 'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100, 2)}
        mo = (1.0 + pd.Series(nr, index=od)).resample('ME').prod() - 1.0
        return {'sharpe': round(sh, 4), 'alpha_sharpe_ex_spy': round(alpha_sh, 4), 'beta_spy': round(beta_spy, 3),
                'ann_ret_pct': round(ar * 100, 2), 'tot_ret_pct': round(float(eqc[-1] - 1.0) * 100, 2),
                'mdd_pct': round(md * 100, 2), 'calmar': round(ar / abs(md), 3) if md < -1e-6 else 0.0,
                'ann_to_x': round(float(np.mean(tod) * 252), 2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we), 1))), 3),
                'mean_net': round(float(np.mean(dnets)), 4), 'win_mo_pct': round(float((mo > 0).mean() * 100), 1),
                'subwindows': subs, 'monthly_rets': {str(k.strftime('%Y-%m')): round(float(v) * 100, 2) for k, v in mo.items()}}
    lw = sorted([(d['symbols'][i], CLUSTER_NAMES[clid[i]], round(float(wh[-1, i]), 4)) for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    s1, s2 = stf(1.0), stf(2.0)
    return {'cost1': {k: v for k, v in s1.items() if k != 'monthly_rets'}, 'cost2': {k: v for k, v in s2.items() if k != 'monthly_rets'},
            'monthly_rets_1x': s1['monthly_rets'], 'class_attr': attr, 'cluster_attr': cl_attr,
            'top_longs': lw[:10], 'top_shorts': lw[-10:][::-1], 'latest_date': str(dts[-1].date())}


def main():
    t0 = time.perf_counter(); od = Path('/content/multi_asset_v7'); od.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'[Unified-120 V7 Ultimate 9-Cluster 4.4M] torch={torch.__version__} gpu={gpu_name}', flush=True)
    d = load_u120_v7(od / 'cache')
    cc = {ASSET_CLASSES[c]: int((d['cls_ids'] == c).sum()) for c in range(len(ASSET_CLASSES))}
    clc = {CLUSTER_NAMES[k]: int((d['cluster_ids'] == k).sum()) for k in range(len(CLUSTERS))}
    print(f'Loaded {len(d["symbols"])} deduplicated assets x {len(d["dates"])} days | pillars={cc} | 9-clusters={clc}', flush=True)
    yrs = list(range(2019, 2027))

    a_ts, a_xs, ma = train_arch_gpu('Arch1_CrossTrans_2.5M',  lambda: Arch1_CrossClusterTrans(104, 40, 256, 8, 9, 0.30, 5), d, yrs, epochs=28, lr=7.0e-4)
    b_ts, b_xs, mb = train_arch_gpu('Arch2_SwiGLUGate_1.1M',  lambda: Arch2_SwiGLUMacroGate(104, 40, 288, 384, 9, 0.30, 5), d, yrs, epochs=28, lr=8.5e-4)
    c_ts, c_xs, mc = train_arch_gpu('Arch3_ClusterMixer_750K', lambda: Arch3_ClusterFactorMixer(104, 40, 256, 9, 0.30, 5), d, yrs, epochs=28, lr=9.0e-4)

    def _rn(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10: v = a[t, ok]; o[t, ok] = v / max(float(np.sqrt(np.mean(v * v))), 1e-6)
        return o

    e_ts = 0.45 * _rn(a_ts) + 0.30 * _rn(b_ts) + 0.25 * _rn(c_ts)
    e_xs = 0.45 * _rn(a_xs) + 0.30 * _rn(b_xs) + 0.25 * _rn(c_xs)
    h_ts, h_xs = 0.80 * e_ts + 0.20 * _rn(d['struct_ts']), 0.80 * e_xs + 0.20 * _rn(d['struct_xs'])

    ev = {
        '0_Struct_120_DivRP':         sim_v7(d, d['struct_ts'], d['struct_xs'], mode='ts65_xs25_wc10', alloc='div_rp'),
        '1_Arch1_CrossTrans_2.5M':    sim_v7(d, a_ts, a_xs, mode='ts65_xs25_wc10', alloc='div_rp'),
        '2_Arch2_SwiGLUGate_1.1M':    sim_v7(d, b_ts, b_xs, mode='ts65_xs25_wc10', alloc='div_rp'),
        '3_Arch3_ClusterMixer_750K':  sim_v7(d, c_ts, c_xs, mode='ts65_xs25_wc10', alloc='div_rp'),
        '4_Ens3Arch_ERB_3Sleeve':     sim_v7(d, e_ts, e_xs, mode='ts65_xs25_wc10', alloc='erb'),
        '5_Ens3Arch_DivRP_TS65':      sim_v7(d, e_ts, e_xs, mode='ts65_xs35', alloc='div_rp'),
        '6_Ens3Arch_DivRP_3Sleeve':   sim_v7(d, e_ts, e_xs, mode='ts65_xs25_wc10', alloc='div_rp'),
        '7_Ens3Arch_DivRP_TSOnly':    sim_v7(d, e_ts, e_xs, mode='ts_only', alloc='div_rp'),
        '8_Ens3Arch_Global120_RN':    sim_v7(d, e_ts, e_xs, mode='global_rn', alloc='erb'),
        '9_Hybrid80_Ens3Arch_DivRP':  sim_v7(d, h_ts, h_xs, mode='ts65_xs25_wc10', alloc='div_rp'),
    }
    tot_p = ma['params'] + mb['params'] + mc['params']
    print(f'\n=== V7 120-ASSET 9-CLUSTER 3-ARCH ({tot_p:,} PARAMS) OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:28s} | 1x SR={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) αSR={c1["alpha_sharpe_ex_spy"]:+.3f} β={c1["beta_spy"]:+.2f} Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% Cal={c1["calmar"]:+.2f} TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)

    best_k = max([k for k in ev if not k.startswith('0_')], key=lambda k: ev[k]['cost1']['sharpe'])
    keep_mo = {'0_Struct_120_DivRP', '6_Ens3Arch_DivRP_3Sleeve', best_k}
    compact_ev = {k: ({kk: vv for kk, vv in v.items() if kk != 'monthly_rets_1x'} | ({'monthly_rets_1x': v['monthly_rets_1x']} if k in keep_mo else {})) for k, v in ev.items()}
    out = {'elapsed_sec': round(time.perf_counter() - t0, 1), 'gpu': gpu_name, 'total_params': tot_p,
           'architectures': {'Arch1': ma, 'Arch2': mb, 'Arch3': mc}, 'n_assets': len(d['symbols']),
           'class_counts': cc, 'cluster_counts': clc, 'best_model': best_k,
           'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': compact_ev}
    (od / 'unified_120_v7.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V7_UNIFIED_120_DONE] {out["elapsed_sec"]}s on {gpu_name} | total_params={tot_p:,} | best={best_k}', flush=True)
    print('=== V7_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V7_JSON_END ===')

if __name__ == '__main__':
    main()
