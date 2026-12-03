"""V25 (v0.39) orthogonal multi-architecture, risk-cost-aligned walk-forward research."""
from statistics import NormalDist
from tempfile import TemporaryDirectory, NamedTemporaryFile
import argparse, concurrent.futures, copy, hashlib, json, math, multiprocessing as mp, os, time, urllib.request
from pathlib import Path
from zipfile import BadZipFile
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
HORIZONS = (10, 21, 42, 63)
SEEDS_8 = (101, 202, 303, 404, 505, 606, 707, 808)
SEEDS_BASE = SEEDS_8
SEEDS_DISJ_8 = (909, 1010, 1111, 1212, 1313, 1414, 1515, 1616)
SEEDS = SEEDS_8
PURGE = 65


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


def _rolling_ols_stats(lcnp: np.ndarray, win: int):
    T, N = lcnp.shape
    t_out, r2_out = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32)
    if T < win:
        return t_out, r2_out
    w = np.arange(win, dtype=np.float64) - 0.5 * (win - 1)
    ww = float(np.sum(w * w))
    sw = np.lib.stride_tricks.sliding_window_view(lcnp, win, axis=0)
    ok = np.isfinite(sw).all(axis=-1)
    sw_c = np.where(ok[:, :, None], sw, 0.0)
    yc = sw_c - sw_c.mean(axis=-1, keepdims=True)
    tss = np.sum(yc * yc, axis=-1)
    beta = (yc @ w) / ww
    ess = (beta * beta) * ww
    rss = np.maximum(tss - ess, 1e-10)
    r2 = np.where(ok & (tss > 1e-10), np.clip(ess / np.maximum(tss, 1e-10), 0.0, 1.0), 0.0)
    tstat = np.where(ok & (tss > 1e-10), beta / np.sqrt(rss / (max(win - 2, 1) * ww)), 0.0)
    t_out[win - 1:] = np.tanh(tstat / 4.0).astype(np.float32)
    r2_out[win - 1:] = (2.0 * r2 - 1.0).astype(np.float32)
    return t_out, r2_out


def _anchor_corr_even(r1: pd.DataFrame, syms: list[str], anchor: str, win: int = 63) -> np.ndarray:
    T, N = r1.shape
    if anchor not in syms:
        return np.zeros((T, N), np.float32)
    anc = r1[anchor]
    out = np.zeros((T, N), np.float32)
    for j in range(N):
        c = r1.iloc[:, j].rolling(win, min_periods=20).corr(anc).to_numpy(np.float32)
        out[:, j] = np.nan_to_num(c, nan=0.0).clip(-1.0, 1.0)
    return out


def load_u120_v25(
    cdir: Path,
    fallback_caches: tuple[Path, ...] = (
        Path('/content/multi_asset_v24/cache'),
        Path('/content/multi_asset_v23/cache'),
        Path('/content/multi_asset_v22/cache'),
        Path('/content/multi_asset_v21/cache'),
        Path('/content/multi_asset_v20/cache'),
        Path('/content/multi_asset_v19/cache'),
        Path('/content/multi_asset_v18/cache'),
        Path('/content/multi_asset_v17/cache'),
        Path('/content/multi_asset_v16/cache'),
        Path('/content/multi_asset_v15/cache'),
        Path('/content/multi_asset_v14/cache'),
        Path('/content/multi_asset_v13/cache'),
        Path('/content/multi_asset_v12/cache'),
    ),
    v6_cache: Path = Path('/content/multi_asset_v6/cache'),
) -> dict:
    cdir.mkdir(parents=True, exist_ok=True)
    syms, p_ids, cl_ids, costs = [], [], [], []
    for k, (_, pid, cb, slist) in enumerate(CLUSTERS):
        for s in slist:
            syms.append(s); p_ids.append(pid); cl_ids.append(k); costs.append(cb)

    def _align(df_c, df_h, df_l, s_spy):
        nonlocal syms, p_ids, cl_ids, costs
        keep = [i for i, s in enumerate(syms) if s in df_c.columns]
        syms = [syms[i] for i in keep]; p_ids = [p_ids[i] for i in keep]
        cl_ids = [cl_ids[i] for i in keep]; costs = [costs[i] for i in keep]
        return df_c[syms], df_h[syms], df_l[syms], s_spy

    c_all = h_all = l_all = spy_c = None
    for fc in (cdir, *fallback_caches):
        if (fc / 'u120_c.csv').is_file() and (fc / 'u120_h.csv').is_file() and (fc / 'u120_l.csv').is_file() and (fc / 'u120_spy.csv').is_file():
            c_all, h_all, l_all, spy_c = _align(
                pd.read_csv(fc / 'u120_c.csv', index_col=0, parse_dates=True).astype(float),
                pd.read_csv(fc / 'u120_h.csv', index_col=0, parse_dates=True).astype(float),
                pd.read_csv(fc / 'u120_l.csv', index_col=0, parse_dates=True).astype(float),
                pd.read_csv(fc / 'u120_spy.csv', index_col=0, parse_dates=True).iloc[:, 0].astype(float),
            )
            break
    if c_all is None and (v6_cache / 'u162_c.csv').is_file() and (v6_cache / 'u162_h.csv').is_file() and (v6_cache / 'u162_l.csv').is_file():
        cv6 = pd.read_csv(v6_cache / 'u162_c.csv', index_col=0, parse_dates=True).astype(float)
        c_all, h_all, l_all, spy_c = _align(
            cv6,
            pd.read_csv(v6_cache / 'u162_h.csv', index_col=0, parse_dates=True).astype(float),
            pd.read_csv(v6_cache / 'u162_l.csv', index_col=0, parse_dates=True).astype(float),
            cv6['SPY'] if 'SPY' in cv6.columns else pd.Series(dtype=float),
        )
    if c_all is None:
        raw = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for sym, df in ex.map(_dl_one, list(dict.fromkeys(syms + ['SPY']))):
                if df is not None and len(df) >= 700: raw[sym] = df
        keep = [i for i, s in enumerate(syms) if s in raw]
        syms = [syms[i] for i in keep]; p_ids = [p_ids[i] for i in keep]
        cl_ids = [cl_ids[i] for i in keep]; costs = [costs[i] for i in keep]
        c_all = pd.DataFrame({s: raw[s]['c'] for s in syms}).sort_index()
        eq_cols = [s for s, k in zip(syms, cl_ids) if k == 6]
        c_all = c_all.loc[c_all[eq_cols].notna().sum(1) >= 35].ffill(limit=3)[syms].astype(float)
        h_all = pd.DataFrame({s: raw[s]['h'] for s in syms}).reindex(c_all.index).ffill(limit=3).fillna(c_all)[syms].astype(float)
        l_all = pd.DataFrame({s: raw[s]['l'] for s in syms}).reindex(c_all.index).ffill(limit=3).fillna(c_all)[syms].astype(float)
        spy_c = raw['SPY']['c'].reindex(c_all.index).ffill() if 'SPY' in raw else pd.Series(1.0, index=c_all.index)
        c_all.to_csv(cdir / 'u120_c.csv'); h_all.to_csv(cdir / 'u120_h.csv')
        l_all.to_csv(cdir / 'u120_l.csv'); spy_c.to_frame('SPY').to_csv(cdir / 'u120_spy.csv')

    return build_v25_tensors_from_ohlc(c_all, h_all, l_all, spy_c, syms, p_ids, cl_ids, costs)


def _odd_rank(frame):
    # Subtract the finite-sample rank offset before conversion to float32.
    count = frame.count(axis=1)
    return ((2 * frame.rank(axis=1)).sub(count + 1, axis=0)
            .div(count, axis=0).fillna(0).to_numpy(np.float32))


def build_v25_tensors_from_ohlc(
    c_all: pd.DataFrame, h_all: pd.DataFrame, l_all: pd.DataFrame, spy_c: pd.Series,
    syms: list[str], p_ids: list[int], cl_ids: list[int], costs: list[float],
) -> dict:
    """Builds 288-dim strictly causal odd (176) + even (112) features + 1d/5d risk-normalized returns."""
    u_cls, u_cl, u_cost = np.asarray(p_ids, np.int64), np.asarray(cl_ids, np.int64), np.asarray(costs, float)
    r1 = c_all.pct_change(fill_method=None).clip(-0.30, 0.30)
    lc, lh, ll = np.log(c_all.clip(lower=1e-8)), np.log(np.maximum(h_all, c_all).clip(lower=1e-8)), np.log(np.minimum(l_all, c_all).clip(lower=1e-8))
    v5 = r1.rolling(5, min_periods=3).std().clip(lower=1e-4)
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
    im21 = np.tanh((idio_df.rolling(21, min_periods=10).sum() / (iv60 * math.sqrt(21))) / 2.0)
    im63 = np.tanh((idio_df.rolling(63, min_periods=20).sum() / (iv60 * math.sqrt(63))) / 2.0)
    im126 = np.tanh((idio_df.rolling(126, min_periods=40).sum() / (iv60 * math.sqrt(126))) / 2.0)
    acc1, acc2 = m21 - m63, m63 - m252
    rz = (r1 / v60).clip(-4.0, 4.0)
    skew63 = np.tanh((rz ** 3).rolling(63, min_periods=20).mean() / 3.0)
    clv21 = np.tanh((((2.0 * lc - lh - ll) / (lh - ll).clip(lower=1e-5)).clip(-1.0, 1.0)).rolling(21, min_periods=10).mean() * 3.0)

    lcnp = lc.to_numpy(float)
    lin_t21, lin_r2_21 = _rolling_ols_stats(lcnp, 21)
    lin_t63, _ = _rolling_ols_stats(lcnp, 63)

    def _grk(df): return np.nan_to_num(2.0 * df.rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0).astype(np.float32)
    def _rk_by(df, ids, kmax):
        out = np.zeros(df.shape, np.float32)
        for k in range(kmax):
            ix = np.flatnonzero(ids == k)
            if len(ix): out[:, ix] = np.nan_to_num(2.0 * df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32) - 1.0, nan=0.0)
        return out
    def _cl_mean(arr):
        out = np.zeros_like(arr, dtype=np.float32)
        for k in range(len(CLUSTERS)):
            ix = np.flatnonzero(u_cl == k)
            if len(ix): out[:, ix] = np.nanmean(arr[:, ix], axis=1, keepdims=True)
        return np.nan_to_num(out, nan=0.0).astype(np.float32)
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    m63_np = _tn(m63)
    cl_m63 = _cl_mean(m63_np)
    rel_cl63 = (m63_np - cl_m63).clip(-3.0, 3.0)

    def semi_asym(win, minimum):
        up = r1.clip(lower=0).pow(2).rolling(win, min_periods=minimum).mean()
        down = (-r1).clip(lower=0).pow(2).rolling(win, min_periods=minimum).mean()
        return (up - down) / (up + down + 1e-8)

    es = r1['ES=F'] if 'ES=F' in syms else r1.mean(axis=1)
    beta = r1.rolling(60, min_periods=20).cov(es).div(
        es.rolling(60, min_periods=20).var().clip(lower=1e-8), axis=0)
    residual = r1 - beta.shift(1).clip(-2, 3).fillna(0.0).mul(es, axis=0)
    iv_es60 = residual.rolling(60, min_periods=20).std().clip(lower=1e-4)
    def hedged(win):
        return np.tanh(residual.rolling(win, min_periods=max(10, win // 3)).sum() / (2 * math.sqrt(win) * iv_es60))
    hedged63 = hedged(63)
    cluster_rank = np.zeros((T, N), np.float32)
    for group in np.unique(u_cl):
        members = u_cl == group
        cluster_rank[:, members] = _odd_rank(m21.loc[:, members])

    X_odd = np.stack([
        _tn(m5), _tn(m10), _tn(m21), m63_np, _tn(m126), _tn(m252), _tn(mskp),
        _tn(macd1), _tn(macd2), _tn(macd3), _tn(don20), _tn(don63), _tn(don126), _tn(don252),
        _tn(lma20), _tn(lma50), _tn(lma200), _tn(tq21), _tn(tq63), _tn(pf63),
        _tn(im21), _tn(im63), _tn(im126), _grk(macd2), _grk(m126), _rk_by(im126, u_cl, len(CLUSTERS)),
        _tn(acc1), _tn(acc2), _tn(skew63), _tn(clv21), _rk_by(m63, u_cls, len(ASSET_CLASSES)), _grk(im63),
        lin_t21, lin_t63, cl_m63, rel_cl63,
        _tn(-np.tanh(r1 / v20 / 2)), _tn(np.tanh(lc.diff(2) / (2 * math.sqrt(2) * vrp))),
        _tn(semi_asym(21, 10)), _tn(semi_asym(63, 20)), _tn(hedged(21)), _tn(hedged63),
        _odd_rank(hedged63), cluster_rank,
    ], -1).astype(np.float32)

    dl_abs = lc.diff().abs()
    er21_raw = ((lc - lc.shift(21)).abs() / dl_abs.rolling(21, min_periods=10).sum().clip(lower=1e-5)).clip(0.0, 1.0)
    er63_raw = ((lc - lc.shift(63)).abs() / dl_abs.rolling(63, min_periods=25).sum().clip(lower=1e-5)).clip(0.0, 1.0)
    er21_f, er63_f = 2.0 * _tn(er21_raw) - 1.0, 2.0 * _tn(er63_raw) - 1.0
    vr_5_20 = np.tanh(np.log((lc - lc.shift(5)).rolling(63, min_periods=20).var().clip(lower=1e-8) / (5.0 * r1.rolling(63, min_periods=20).var().clip(lower=1e-8))))
    vr_10_63 = np.tanh(np.log((lc - lc.shift(10)).rolling(126, min_periods=40).var().clip(lower=1e-8) / (10.0 * r1.rolling(126, min_periods=40).var().clip(lower=1e-8))))
    ac1_63 = r1.rolling(63, min_periods=20).corr(r1.shift(1)).clip(-1.0, 1.0)
    ac5_63 = r1.rolling(63, min_periods=20).corr(r1.shift(5)).clip(-1.0, 1.0)
    vrat_fast = np.tanh(-np.log(v5 / v20))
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
    c_es63, c_zn63, c_cl63 = _anchor_corr_even(r1, syms, 'ES=F'), _anchor_corr_even(r1, syms, 'ZN=F'), _anchor_corr_even(r1, syms, 'CL=F')
    macro_er = np.nan_to_num(er63_raw.mean(axis=1).ewm(span=10, adjust=False).mean().to_numpy(np.float32), nan=0.25)
    macro_er_2d = np.repeat((2.0 * macro_er - 1.0)[:, None], N, 1).astype(np.float32)

    pk20 = np.sqrt((lh - ll).pow(2).rolling(20, min_periods=10).mean() / (4 * math.log(2))).clip(lower=1e-4)
    bond_corr = np.zeros(T)
    if 'ES=F' in syms and 'ZN=F' in syms:
        bond_corr = es.rolling(63, min_periods=20).corr(r1['ZN=F']).clip(-1, 1).fillna(0)
    inv_n = 1 / rz.count(axis=1).clip(lower=2)
    base_corr = inv_n.rolling(63, min_periods=20).mean()
    absorb = ((rz.mean(axis=1).rolling(63, min_periods=20).var() - base_corr) / (1 - base_corr)).clip(0, 1)
    def broadcast(series):
        return np.broadcast_to(np.asarray(series)[:, None], (T, N))
    risk_cost_even = np.tanh(np.log((u_cost * 1e-4 / vrp_fl).clip(1e-4, 0.5) / 0.03))
    X_even = np.stack([
        _tn(vrat1), _tn(vrat2), _tn(vofv), _tn(hlr), vrk, abs1, abs2, _tn(jmp),
        disp.astype(np.float32), sync_m.astype(np.float32), _tn(kurt63), cmkt63.astype(np.float32),
        er21_f, er63_f, lin_r2_21, _tn(vr_5_20), _tn(vr_10_63), _tn(ac1_63), _tn(ac5_63),
        _tn(vrat_fast), c_es63, c_zn63, c_cl63, macro_er_2d,
        _tn(np.tanh(np.log(pk20 / v20))), broadcast(bond_corr), broadcast((2 * absorb - 1).fillna(0)),
        _tn(risk_cost_even),
    ], -1).astype(np.float32)

    def _ewma(a, hl):
        lam = math.exp(-math.log(2.0) / hl); o = np.empty_like(a); o[0] = a[0]
        for t in range(1, len(a)): o[t] = (1.0 - lam) * a[t] + lam * o[t - 1]
        return o

    o5, o21, o63 = _ewma(X_odd, 5.0), _ewma(X_odd, 21.0), _ewma(X_odd, 63.0)
    e5, e21, e63 = _ewma(X_even, 5.0), _ewma(X_even, 21.0), _ewma(X_even, 63.0)
    MS_odd = np.concatenate([X_odd, o5, o21, o63], -1).astype(np.float32)     # 176
    MS_even = np.concatenate([X_even, e5, e21, e63], -1).astype(np.float32)   # 112

    struct_ts = (0.25 * _tn(macd2) + 0.25 * _tn(macd3) + 0.20 * _tn(m126) + 0.15 * _tn(m252) + 0.15 * _tn(don126)).astype(np.float64)
    struct_xs = (0.35 * _grk(macd2) + 0.35 * _grk(m126) + 0.30 * _rk_by(im126, u_cl, len(CLUSTERS))).astype(np.float64)

    vnp = vrp_fl.to_numpy(float); vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(r_np), 0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    y_ts = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    y_xs = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    y_wc = np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    rnr = np.zeros((T, N), np.float32)
    rnr[:-1] = np.clip(np.nan_to_num(r_np[1:]) / np.maximum(np.nan_to_num(vnp[:-1], nan=0.02), 0.005), -5.0, 5.0)
    r5d = np.zeros((T, N), np.float32)
    r5d[:-5] = np.clip(np.nan_to_num(lcnp[5:] - lcnp[:-5]) / (np.maximum(np.nan_to_num(vnp[:-5], nan=0.02), 0.005) * math.sqrt(5.0)), -6.0, 6.0)
    for hi_i, H in enumerate(HORIZONS):
        fwd = np.full((T, N), np.nan)
        if T > H:
            fwd[:-H] = (lcnp[H:] - lcnp[:-H]) / (np.maximum(vnp[:-H], 0.005) * math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0); y_ts[:, :, hi_i] = fwd.astype(np.float32)
        for t in range(T):
            ok = mask[t] & np.isfinite(fwd[t])
            if ok.sum() >= 10:
                v = fwd[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: y_xs[t, ok, hi_i] = ((v - float(np.mean(v))) / sd).astype(np.float32)
            for p in range(len(ASSET_CLASSES)):
                pk = ok & (u_cls == p)
                if pk.sum() >= 6:
                    vp = fwd[t, pk]; sdp = float(np.std(vp))
                    if sdp > 1e-6: y_wc[t, pk, hi_i] = ((vp - float(np.mean(vp))) / sdp).astype(np.float32)

    spy_r = np.nan_to_num(spy_c.reindex(c_all.index).pct_change(fill_method=None).to_numpy(float)) if len(spy_c) else np.zeros(T)
    spy_vol = pd.Series(spy_r).rolling(60, min_periods=20).std().fillna(0.02).clip(lower=0.005)
    spy_next = np.zeros(T, np.float32)
    spy_next[:-1] = np.clip(spy_r[1:] / spy_vol.to_numpy()[:-1], -5, 5)
    return {
        'cost_risk': np.clip(u_cost[None, :] * 1e-4 / np.maximum(np.nan_to_num(vnp, nan=0.02), 0.005), 0, 0.25).astype(np.float32),
        'spy_next_risk': spy_next,
        'dates': c_all.index, 'symbols': syms, 'cls_ids': u_cls, 'cluster_ids': u_cl, 'cost_bps': u_cost,
        'ret1': np.nan_to_num(r_np), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask, 'macro_er': macro_er,
        'MS_odd': MS_odd, 'MS_even': MS_even,
        'struct_ts': struct_ts, 'struct_xs': struct_xs,
        'Y_ts': y_ts, 'Y_xs': y_xs, 'Y_wc': y_wc,
        'r_next_risk': rnr, 'r_5d_risk': r5d, 'spy_r': spy_r,
    }


class GRN(nn.Module):
    def __init__(self, di, do, drop=0.33):
        super().__init__()
        self.f1, self.f2 = nn.Linear(di, do), nn.Linear(do, do * 2)
        self.sk = nn.Linear(di, do) if di != do else nn.Identity()
        self.dp, self.nm = nn.Dropout(drop), nn.LayerNorm(do)

    def forward(self, x):
        a, g = self.f2(self.dp(F_.gelu(self.f1(x)))).chunk(2, -1)
        return self.nm(self.sk(x) + a * torch.sigmoid(g))


def _tristat_group(h, mf, gm, proj):
    cnt = torch.einsum('bn,nk->bk', mf.squeeze(-1), gm).unsqueeze(-1).clamp(min=1.0)
    z_mean = torch.einsum('bnd,nk->bkd', h * mf, gm) / cnt
    z_rms = torch.sqrt(torch.einsum('bnd,nk->bkd', (h * h) * mf, gm) / cnt + 1e-6)
    z_max = (h.abs() * mf).unsqueeze(2).mul(gm[None, :, :, None]).amax(dim=1)
    return F_.gelu(proj(torch.cat([z_mean, z_rms, z_max], -1)))


def _tristat_global(h, mf, proj):
    cnt = mf.sum(1, keepdim=True).clamp(min=1.0)
    z_mean = (h * mf).sum(1, keepdim=True) / cnt
    z_rms = torch.sqrt(((h * h) * mf).sum(1, keepdim=True) / cnt + 1e-6)
    z_max = (h.abs() * mf).amax(dim=1, keepdim=True)
    return F_.gelu(proj(torch.cat([z_mean, z_rms, z_max], -1)))


def _hier_tristat_pool(h, mf, cm, pm, p_cl, p_pl, p_gl):
    return torch.cat([_tristat_group(h, mf, cm, p_cl), _tristat_group(h, mf, pm, p_pl), _tristat_global(h, mf, p_gl)], 1)


class _SwiGLURegimeMoE(nn.Module):
    """Strictly even-routed K-expert SwiGLU Regime Mixture-of-Experts preserving 0.00e+00 odd-symmetry."""
    def __init__(self, d, me, n_exp=4, ef=300, drop=0.33):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, n_exp))
        self.ex_in = nn.ModuleList([nn.Linear(d, ef * 2) for _ in range(n_exp)])
        self.ex_out = nn.ModuleList([nn.Linear(ef, d) for _ in range(n_exp)])
        self.dp, self.enm = nn.Dropout(drop), nn.LayerNorm(d)

    def route(self, xe):
        return torch.softmax(self.router(xe) / 1.2, dim=-1)

    def apply(self, hf, rw, mf):
        moe = torch.zeros_like(hf)
        for e in range(self.n_exp):
            a, g = self.ex_in[e](hf).chunk(2, -1)
            moe = moe + self.ex_out[e](self.dp(a * F_.silu(g))) * rw[:, :, e:e + 1]
        return self.enm(hf + self.dp(moe)) * mf


class _TriHead(nn.Module):
    """Universal 120-asset shared multi-horizon Tri-Head with strictly even regime gating."""
    def __init__(self, d, me, nh, drop):
        super().__init__()
        self.hts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hxs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.hwc = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, nh))
        self.cg = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 48), nn.GELU(), nn.Linear(48, 3))

    def split_scores(self, hf):
        return self.hts(hf), self.hxs(hf), self.hwc(hf)

    def sym_out(self, pos, neg, xe):
        g = 0.25 + 1.25 * torch.sigmoid(self.cg(xe))
        return 0.5 * (pos[0] - neg[0]) * g[:, :, 0:1], 0.5 * (pos[1] - neg[1]) * g[:, :, 1:2], 0.5 * (pos[2] - neg[2]) * g[:, :, 2:3]


class _BaseHierTri(nn.Module):
    def __init__(self, k_cl=9, n_p=4):
        super().__init__()
        self.k_cl, self.n_p = k_cl, n_p
        self.register_buffer('cl_to_p', torch.tensor([0, 0, 0, 0, 0, 0, 1, 2, 3], dtype=torch.long), persistent=False)

    def _masks(self, cl_ids, mask, dtype):
        mf = mask.unsqueeze(-1).to(dtype)
        cm = F_.one_hot(cl_ids, self.k_cl).to(dtype)
        pm = F_.one_hot(self.cl_to_p[cl_ids], self.n_p).to(dtype)
        return mf, cm, pm


def _even_token_ctx(xe: torch.Tensor, mf: torch.Tensor, cm: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
    """Strictly-even 14-token hierarchical regime summary [B, 14, me] matching cluster/pillar/global order."""
    cnt_cl = torch.einsum('bn,nk->bk', mf.squeeze(-1), cm).unsqueeze(-1).clamp(min=1.0)
    xe_cl = torch.einsum('bnd,nk->bkd', xe * mf, cm) / cnt_cl
    cnt_pl = torch.einsum('bn,np->bp', mf.squeeze(-1), pm).unsqueeze(-1).clamp(min=1.0)
    xe_pl = torch.einsum('bnd,np->bpd', xe * mf, pm) / cnt_pl
    cnt_gl = mf.sum(1, keepdim=True).clamp(min=1.0)
    xe_gl = (xe * mf).sum(1, keepdim=True) / cnt_gl
    return torch.cat([xe_cl, xe_pl, xe_gl], dim=1)


class _TokenRegimeMacroMixBlock(nn.Module):
    """Fixed-position 14-Token MacroMix modulated by strictly-even per-token regime FiLM gates [B, 14, d]."""
    def __init__(self, n_tok=14, d=240, me=96, drop=0.33):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.tk = nn.Sequential(nn.Linear(n_tok, n_tok * 4), nn.GELU(), nn.Dropout(drop), nn.Linear(n_tok * 4, n_tok))
        self.ch = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d))
        self.rg1 = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
        self.rg2 = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
        self.dp = nn.Dropout(drop)

    def forward(self, z: torch.Tensor, xe_tok: torch.Tensor) -> torch.Tensor:
        g1 = 1.0 + torch.tanh(self.rg1(xe_tok))
        g2 = 1.0 + torch.tanh(self.rg2(xe_tok))
        z = z + g1 * self.dp(self.tk(self.n1(z).transpose(1, 2)).transpose(1, 2))
        return z + g2 * self.dp(self.ch(self.n2(z)))


class Fam1_TokRegDual_RiskCost(_BaseHierTri):
    """Dual-scale MacroMix with an even, zero-initialized per-cluster residual gate."""

    def __init__(self, mo=176, me=112, d=240, k_cl=9, n_p=4, n_exp=4, ef=300, drop=0.33, nh=4):
        super().__init__(k_cl, n_p)
        nf = mo + me
        n_tok = k_cl + n_p + 1
        self.nm = nn.LayerNorm(nf)
        self.g1, self.g2 = GRN(nf, d, drop), GRN(d, d, drop)
        self.p_cl, self.p_pl, self.p_gl = nn.Linear(d * 3, d), nn.Linear(d * 3, d), nn.Linear(d * 3, d)
        self.mix_fast = nn.ModuleList([_TokenRegimeMacroMixBlock(n_tok, d, me, drop) for _ in range(2)])
        self.mix_deep = nn.ModuleList([_TokenRegimeMacroMixBlock(n_tok, d, me, drop) for _ in range(4)])
        self.reg_gate = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
        self.cl_skip_gate = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
        nn.init.zeros_(self.cl_skip_gate[-1].weight)
        nn.init.zeros_(self.cl_skip_gate[-1].bias)
        self.film = nn.Sequential(nn.Linear(d * 3, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d * 2))
        self.fnm = nn.LayerNorm(d)
        self.moe = _SwiGLURegimeMoE(d, me, n_exp=n_exp, ef=ef, drop=drop)
        self.heads = _TriHead(d, me, nh, drop)

    def _core(self, x, mask, cl_ids, rw, xe_tok, alpha):
        h = self.g2(self.g1(self.nm(x)))
        mf, cm, pm = self._masks(cl_ids, mask, h.dtype)
        z0 = _hier_tristat_pool(h, mf, cm, pm, self.p_cl, self.p_pl, self.p_gl)
        xt = xe_tok.to(h.dtype)
        zf = z0
        for blk in self.mix_fast:
            zf = blk(zf, xt)
        zd = z0
        for blk in self.mix_deep:
            zd = blk(zd, xt)
        a = alpha.to(h.dtype)
        z = a * zd + (1.0 - a) * zf
        cl_g = torch.tanh(self.cl_skip_gate(xt[:, :self.k_cl]))
        zb_tok = z[:, :self.k_cl] + cl_g * z0[:, :self.k_cl]
        zb = torch.einsum('bkd,nk->bnd', zb_tok, cm)
        zp = torch.einsum('bpd,np->bnd', z[:, self.k_cl:self.k_cl + self.n_p], pm)
        zg = z[:, self.k_cl + self.n_p:].expand_as(h)
        gam, bet = self.film(torch.cat([zb, zp, zg], -1)).chunk(2, -1)
        hf = self.moe.apply(self.fnm(h * (1.0 + torch.tanh(gam)) + bet), rw, mf)
        return self.heads.split_scores(hf)

    def forward(self, xo, xe, mask, cl_ids):
        rw = self.moe.route(xe)
        mf, cm, pm = self._masks(cl_ids, mask, xe.dtype)
        xe_tok = _even_token_ctx(xe, mf, cm, pm)
        xe_gl = xe_tok[:, -1]
        alpha = torch.sigmoid(self.reg_gate(xe_gl)).unsqueeze(1)
        pos = self._core(torch.cat([xo, xe], -1), mask, cl_ids, rw, xe_tok, alpha)
        neg = self._core(torch.cat([-xo, xe], -1), mask, cl_ids, rw, xe_tok, alpha)
        return self.heads.sym_out(pos, neg, xe)


class _TemporalBlock(nn.Module):
    def __init__(self, d, dilation, drop):
        super().__init__()
        self.pad = 2 * dilation
        self.depth = nn.Conv1d(d, d, 3, dilation=dilation, groups=d)
        self.point = nn.Conv1d(d, 2*d, 1)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, mf):
        x = F_.pad(h.permute(1, 2, 0), (self.pad, 0), mode='replicate')
        value = F_.glu(self.point(self.depth(x)), dim=1).permute(2, 0, 1)
        return self.norm(h + self.drop(value)) * mf


class _RoutedHierarchy(_BaseHierTri):
    def __init__(self, mo, me, d, drop, nh, ef, static_depth, film_inputs):
        super().__init__()
        self.nm = nn.LayerNorm(mo + me)
        self.g1 = GRN(mo + me, d, drop)
        self.p_cl, self.p_pl, self.p_gl = (nn.Linear(3*d, d) for _ in range(3))
        self.static = nn.ModuleList(_TokenRegimeMacroMixBlock(14, d, me, drop) for _ in range(static_depth))
        self.film = nn.Sequential(nn.Linear(film_inputs*d, 2*d), nn.GELU(), nn.Dropout(drop), nn.Linear(2*d, 2*d))
        self.fnm = nn.LayerNorm(d)
        self.moe = _SwiGLURegimeMoE(d, me, ef=ef, drop=drop)
        self.heads = _TriHead(d, me, nh, drop)

    def forward(self, xo, xe, mask, cl_ids):
        mf, cm, pm = self._masks(cl_ids, mask, xe.dtype)
        xt = _even_token_ctx(xe, mf, cm, pm)
        rw = self.moe.route(xe)
        routing = self.routing(xe, mask)

        def branch(odd):
            h = self.g1(self.nm(torch.cat((odd, xe), dim=-1)))
            h, extra = self.encode(h, mf, routing)
            z = _hier_tristat_pool(h, mf, cm, pm, self.p_cl, self.p_pl, self.p_gl)
            for block in self.static:
                z = block(z, xt)
            context = [torch.einsum('bkd,nk->bnd', z[:, :9], cm),
                       torch.einsum('bkd,nk->bnd', z[:, 9:13], pm), z[:, -1:].expand_as(h)]
            gam, bet = self.film(torch.cat(context + extra, dim=-1)).chunk(2, dim=-1)
            return self.heads.split_scores(self.moe.apply(self.fnm(h * (1 + gam.tanh()) + bet), rw, mf))
        return self.heads.sym_out(branch(xo), branch(-xo), xe)


class Fam2_CausalTCN_MacroMix(_RoutedHierarchy):
    CAUSAL_PREFIX = causal_prefix = 16

    def __init__(self, mo=176, me=112, d=256, nh=4, drop=0.33, ef=384):
        super().__init__(mo, me, d, drop, nh, ef, 3, 3)
        self.temporal = nn.ModuleList(_TemporalBlock(d, dil, drop) for dil in (1, 2, 4))

    def routing(self, xe, mask):
        return None

    def encode(self, h, mf, routing):
        h = h * mf
        for block in self.temporal:
            h = block(h, mf)
        return h, []


class Fam3_EvenFactorAttn_HierMix(_RoutedHierarchy):
    def __init__(self, mo=176, me=112, d=240, nh=4, drop=0.33, ef=440):
        super().__init__(mo, me, d, drop, nh, ef, 2, 4)
        self.g2 = GRN(d, d, drop)
        self.factor_norm = nn.LayerNorm(me)
        self.factor_key = nn.Linear(me, 12)
        self.factor_qry = nn.Linear(me, 12)
        self.latent = nn.ModuleList(_TokenRegimeMacroMixBlock(12, d, me, drop) for _ in range(2))

    def routing(self, xe, mask):
        # Promote logits before masking so -1e9 is representable under FP16 AMP.
        features = self.factor_norm(xe)
        logits = self.factor_key(features).float().masked_fill(~mask[..., None], -1e9)
        pin = (logits / 1.2).softmax(dim=1)
        pout = (self.factor_qry(features).float() / 1.2).softmax(dim=-1)
        return pin, pout, torch.einsum('bnk,bnm->bkm', pin.to(xe.dtype), xe * mask[..., None])

    def encode(self, h, mf, routing):
        h = self.g2(h)
        pin, pout, context = routing
        z = torch.einsum('bnk,bnd->bkd', pin.to(h.dtype), h * mf.to(h.dtype))
        for block in self.latent:
            z = block(z, context)
        return h, [torch.einsum('bnk,bkd->bnd', pout.to(z.dtype), z)]


class Fam4_AlphaPure_ExBeta_MoE(Fam1_TokRegDual_RiskCost):
    def __init__(self, mo=176, me=112, d=240, nh=4, drop=0.35, **kwargs):
        super().__init__(mo=mo, me=me, d=d, nh=nh, drop=drop, **kwargs)


FAMILIES = (
    (Fam1_TokRegDual_RiskCost, SEEDS_DISJ_8, dict(ic_w=0.14, ema_alpha=0.14, ema_klen=25, ss_w=(0.50, 0.50))),
    (Fam2_CausalTCN_MacroMix, SEEDS_BASE, dict(ic_w=0.12, ema_alpha=0.14, ema_klen=25, ss_w=(0.50, 0.50))),
    (Fam3_EvenFactorAttn_HierMix, SEEDS_DISJ_8, dict(ic_w=0.14, ema_alpha=0.16, ema_klen=22, ss_w=(0.55, 0.45))),
    (Fam4_AlphaPure_ExBeta_MoE, SEEDS_BASE, dict(ic_w=0.14, beta_pen=0.80, down_beta_pen=0.60,
        pillar_w=0.16, weight_decay=0.04, lr=7e-4, ema_alpha=0.14, ema_klen=25, ss_w=(0.5, 0.5))),
)
MODEL_REGISTRY = {factory.__name__: factory for factory, _, _ in FAMILIES}


def _predict_chunk(mod, ctx, rows):
    start = int(rows[0])
    left = max(0, start - getattr(mod, 'causal_prefix', 0))
    sl = slice(left, int(rows[-1]) + 1)
    args = [torch.as_tensor(ctx[key][sl], device=ctx['dev']) for key in ('Xo', 'Xe', 'm')]
    return tuple(x[start-left:] for x in mod(*args, ctx['cl_t']))


def _ss_pair(pr):
    sh = pr.mean() / (pr.std(unbiased=False) + 1e-4)
    dn = torch.sqrt(torch.clamp(-pr, min=0.0).pow(2).mean() + 1e-6)
    return 0.65 * sh + 0.35 * pr.mean() / (dn + 1e-4)


def _risk_objective(w_sm, b, cost_mul, ss_w):
    dw1 = w_sm.diff(dim=0).abs()
    pr1 = (w_sm[:-1] * b['rnr'][:-1]).sum(1) - (dw1 * (b['cr'][:-1] * cost_mul)).sum(1)
    ss1 = _ss_pair(pr1)
    phases = []
    if len(w_sm) >= 10:
        for off in range(min(5, len(w_sm) - 5)):
            a, z = w_sm[off:-5:5], w_sm[off+5::5]
            returns, cost = b['r5d'][off:-5:5], b['cr'][off:-5:5]
            m = min(len(a), len(z), len(returns))
            if m >= 3:
                net = (a[:m] * returns[:m]).sum(1) - ((z[:m]-a[:m]).abs() * (cost[:m] * (cost_mul / math.sqrt(5)))).sum(1)
                phases.append(_ss_pair(net))
    ss5 = torch.stack(phases).mean() if phases else ss1
    cvar = torch.topk(-pr1, max(4, int(0.10 * len(pr1)))).values.mean()
    return -(ss_w[0]*ss1 + ss_w[1]*ss5) + 6 * dw1.square().sum(1).mean() + 0.20*cvar, pr1


def _beta_loss(pr, sp, beta_pen, down_beta_pen):
    pc, sc = pr - pr.mean(), sp - sp.mean()
    r2 = (pc * sc).mean().square() / (pc.square().mean().clamp(min=1e-5) * sc.square().mean().clamp(min=1e-5))
    penalty = beta_pen * r2
    dn = sp < -0.5
    if down_beta_pen and dn.sum() >= 4:
        corr = (pc[dn]*sc[dn]).mean() / (pr.std(unbiased=False).clamp(min=1e-4) * sp.std(unbiased=False).clamp(min=1e-4))
        penalty = penalty + down_beta_pen * corr.relu().square()
    return penalty

_WORKER_CTX: dict = {}


def _enable_tf32(dev: torch.device) -> None:
    if dev.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')


def _auto_workers() -> int:
    if not torch.cuda.is_available():
        return 1
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 70.0:
        return 12
    if vram_gb >= 35.0:
        return 8
    if vram_gb >= 20.0:
        return 4
    return 2


def _causal_ema_conv(w: torch.Tensor, alpha: float = 0.20, klen: int = 20) -> torch.Tensor:
    """Vectorized strictly causal exponential moving smoother over batch time axis [B, N]."""
    b, n = w.shape
    l = min(klen, b)
    if l <= 1:
        return w
    pows = torch.arange(l - 1, -1, -1, device=w.device, dtype=w.dtype)
    ker = (1.0 - alpha) ** pows
    ker = (ker / ker.sum()).reshape(1, 1, l)
    wt = w.transpose(0, 1).unsqueeze(1)
    pad = wt[:, :, :1].expand(n, 1, l - 1)
    return F_.conv1d(torch.cat([pad, wt], dim=2), ker).squeeze(1).transpose(0, 1)


def _build_ctx(d: dict, precision: str = 'fp32') -> dict:
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _enable_tf32(dev)
    prec = precision.lower()
    if prec == 'fp32' or dev.type != 'cuda':
        amp_dtype, use_amp = torch.float32, False
    elif prec == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise ValueError('BF16 requires a CUDA device with BF16 support')
        amp_dtype, use_amp = torch.bfloat16, True
    elif prec == 'fp16':
        amp_dtype, use_amp = torch.float16, True
    else:
        raise ValueError(f'Unknown precision={precision!r}')
    dy = np.asarray(d['dates_year'], np.int32) if 'dates_year' in d else np.asarray(d['dates'].year, np.int32)
    return {
        'dev': dev, 'amp_dtype': amp_dtype, 'use_amp': use_amp,
        'dates_year': dy, 'm': d['mask'], 'Xo': d['MS_odd'], 'Xe': d['MS_even'],
        'yts': d['Y_ts'], 'yxs': d['Y_xs'], 'ywc': d['Y_wc'],
        'rnr': d['r_next_risk'], 'r5d': d['r_5d_risk'],
        'cl_t': torch.as_tensor(d['cluster_ids'], dtype=torch.long, device=dev),
        'cr': d['cost_risk'], 'spy_nr': d['spy_next_risk'],
        'hw': torch.tensor([0.10, 0.25, 0.35, 0.30], dtype=torch.float32, device=dev),
        'cl_masks': [torch.as_tensor(d['cluster_ids'] == k, dtype=torch.bool, device=dev) for k in range(len(CLUSTERS))],
        'p_masks': [torch.as_tensor(d['cls_ids'] == pid, dtype=torch.bool, device=dev) for pid in range(len(ASSET_CLASSES))],
    }


def _fit_single_fold_seed(
    ctx: dict, factory, yr: int, sd: int, epochs: int, lr: float, bsz: int,
    ema_alpha: float, ema_klen: int, ss_w: tuple[float, float], wj_w: tuple[float, float, float],
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
    cost_mul: float = 1.15, beta_pen: float = 0.10, down_beta_pen: float = 0.0,
):
    dev, amp_dtype, use_amp = ctx['dev'], ctx['amp_dtype'], ctx['use_amp']
    dy, m, Xo, Xe = ctx['dates_year'], ctx['m'], ctx['Xo'], ctx['Xe']
    yts, yxs, ywc, rnr, r5d = ctx['yts'], ctx['yxs'], ctx['ywc'], ctx['rnr'], ctx['r5d']
    cl_t, hw, cl_masks, p_masks = ctx['cl_t'], ctx['hw'], ctx['cl_masks'], ctx['p_masks']

    te = np.flatnonzero(dy == yr)
    if not len(te) or int(te[0]) - PURGE < 380:
        return None
    cut = int(te[0]) - PURGE
    vl = min(180, max(90, int((cut - 120) * 0.18)))
    tre = cut - vl - PURGE
    if tre < 180:
        return None

    def blks(rows):
        out = []
        for s in range(0, len(rows), bsz):
            tg = rows[s:s + bsz]
            if len(tg) < 16:
                continue
            out.append({
                'xo': torch.as_tensor(Xo[tg], device=dev), 'xe': torch.as_tensor(Xe[tg], device=dev),
                'm': torch.as_tensor(m[tg], device=dev),
                'yts': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev), 'ots': torch.as_tensor(np.isfinite(yts[tg]) & m[tg, :, None], device=dev),
                'yxs': torch.as_tensor(np.nan_to_num(yxs[tg]), device=dev), 'oxs': torch.as_tensor(np.isfinite(yxs[tg]) & m[tg, :, None], device=dev),
                'ywc': torch.as_tensor(np.nan_to_num(ywc[tg]), device=dev), 'owc': torch.as_tensor(np.isfinite(ywc[tg]) & m[tg, :, None], device=dev),
                'cr': torch.as_tensor(ctx['cr'][tg], device=dev),
                'spy_nr': torch.as_tensor(ctx['spy_nr'][tg], device=dev),
                'rnr': torch.as_tensor(rnr[tg], device=dev), 'r5d': torch.as_tensor(r5d[tg], device=dev),
            })
        return out

    tb, vb = blks(np.arange(120, tre)), blks(np.arange(tre + PURGE, cut))
    if not tb or not vb:
        return None
    contiguous = np.split(te, np.flatnonzero(np.diff(te) != 1) + 1)
    te_chunks = [rows[i:i + bsz] for rows in contiguous for i in range(0, len(rows), bsz)]

    def loss_fn(mod, b):
        xo_i, xe_i = b['xo'], b['xe']
        if mod.training:
            xo_i = xo_i + 0.05 * torch.randn_like(xo_i)
            xe_i = xe_i + 0.03 * torch.randn_like(xe_i)
            xo_i = xo_i * ((torch.rand((1, 1, xo_i.shape[-1]), device=dev) > 0.10).to(xo_i.dtype) * (1.0 / 0.90))
        pts, pxs, pwc = mod(xo_i, xe_i, b['m'], cl_t)
        pts, pxs, pwc = pts.float(), pxs.float(), pwc.float()
        d1 = torch.where(b['ots'], pts - b['yts'], torch.zeros_like(pts))
        d2 = torch.where(b['oxs'], pxs - b['yxs'], torch.zeros_like(pxs))
        d3 = torch.where(b['owc'], pwc - b['ywc'], torch.zeros_like(pwc))
        mse = (d1 * d1).sum() / b['ots'].float().sum().clamp(min=1.0) + (d2 * d2).sum() / b['oxs'].float().sum().clamp(min=1.0) + 0.5 * (d3 * d3).sum() / b['owc'].float().sum().clamp(min=1.0)

        mf = b['m'].float()
        sts, sxs, swc = (pts * hw).sum(-1), (pxs * hw).sum(-1), (pwc * hw).sum(-1)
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

        w_wc = torch.zeros_like(swc)
        for pm in p_masks:
            mc = mf * pm.unsqueeze(0).float(); n_p = mc.sum(1, keepdim=True); vp = (n_p >= 6.0).float()
            mu_p = (swc * mc).sum(1, keepdim=True) / n_p.clamp(min=1.0)
            ww = torch.tanh(swc - mu_p) * mc; ww = ww - ((ww * mc).sum(1, keepdim=True) / n_p.clamp(min=1.0)) * mc
            ww = ww / ww.abs().sum(1, keepdim=True).clamp(min=1e-6)
            w_wc = w_wc + 0.25 * ww * vp

        mu_x = (sxs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)
        w_xs = torch.tanh(sxs - mu_x) * mf
        w_xs = w_xs - ((w_xs * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
        w_xs = w_xs / w_xs.abs().sum(1, keepdim=True).clamp(min=1e-6)
        w_j = wj_w[0] * w_ts + wj_w[1] * w_xs + wj_w[2] * w_wc
        smooth = 0.16 * ((sts[1:] - sts[:-1]).pow(2).mean() + (sxs[1:] - sxs[:-1]).pow(2).mean() + (swc[1:] - swc[:-1]).pow(2).mean())

        def net_ss(w):
            with torch.autocast(device_type=dev.type, enabled=False):
                return _risk_objective(_causal_ema_conv(w.float(), ema_alpha, ema_klen), b, cost_mul, ss_w)

        joint, pr1 = net_ss(w_j)
        tot_loss = mse_w * mse + sum(weight * net_ss(w)[0] for weight, w in zip(sleeve_w, (w_ts, w_xs, w_wc))) + sleeve_w[3] * joint + smooth
        if beta_pen or down_beta_pen:
            tot_loss = tot_loss + _beta_loss(pr1, b['spy_nr'][:-1], beta_pen, down_beta_pen)
        if pillar_w > 0.0:
            p_losses = [net_ss(w_j * pm.unsqueeze(0).float())[0] for pm in p_masks]
            tot_loss = tot_loss + pillar_w * (sum(p_losses) / len(p_losses))
        if ic_w > 0.0:
            def _cos_ic(pr, tg, om_b):
                om = om_b.float()
                pm = torch.where(om_b, pr, torch.zeros_like(pr))
                tm = torch.where(om_b, tg, torch.zeros_like(tg))
                cnt = om.sum(1, keepdim=True).clamp(min=1.0)
                pc = (pm - pm.sum(1, keepdim=True) / cnt) * om
                tc = (tm - tm.sum(1, keepdim=True) / cnt) * om
                den = torch.sqrt((pc * pc).sum(1).clamp(min=1e-8) * (tc * tc).sum(1).clamp(min=1e-8))
                val = (om.sum(1) >= 8.0).float()
                return 1.0 - (((pc * tc).sum(1) / den) * val).sum() / val.sum().clamp(min=1.0)
            ic_l = _cos_ic(pts, b['yts'], b['ots']) + _cos_ic(pxs, b['yxs'], b['oxs']) + 0.5 * _cos_ic(pwc, b['ywc'], b['owc'])
            tot_loss = tot_loss + ic_w * ic_l
        return tot_loss

    torch.manual_seed(sd + yr)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(sd + yr)
    rng = np.random.default_rng(sd + yr)
    mod = factory().to(dev)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - 3, 1), eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))
    top3, bv, bad = [], 1e9, 0
    for ep in range(epochs):
        mod.train()
        if ep < 3:
            for pg in opt.param_groups:
                pg['lr'] = lr * (ep + 1) / 3.0
        for bi in rng.permutation(len(tb)):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                loss = loss_fn(mod, tb[bi])
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
        if ep >= 2:
            sch.step()
        mod.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            v = sum(float(loss_fn(mod, b).item()) for b in vb) / len(vb)
        if not math.isfinite(v):
            raise FloatingPointError(f'Nonfinite validation loss in {yr} seed {sd}')
        top3.append((v, copy.deepcopy(mod.state_dict())))
        top3 = sorted(top3, key=lambda x: x[0])[:3]
        if v < bv - 1e-5:
            bv, bad = v, 0
        else:
            bad += 1
            if bad >= 6:
                break
    avg_sd = {k: (sum(sd_i[k] for _, sd_i in top3) / len(top3) if top3[0][1][k].is_floating_point() else top3[0][1][k]) for k in top3[0][1]}
    mod.load_state_dict(avg_sd); mod.eval()

    N = m.shape[1]
    p_ts, p_xs, p_wc = np.full((len(te), N), np.nan), np.full((len(te), N), np.nan), np.full((len(te), N), np.nan)
    pos = 0
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        for tc in te_chunks:
            pt, px, pwo = _predict_chunk(mod, ctx, tc)
            k = len(tc)
            p_ts[pos:pos + k] = (pt.float() * hw).sum(-1).cpu().numpy()
            p_xs[pos:pos + k] = (px.float() * hw).sum(-1).cpu().numpy()
            p_wc[pos:pos + k] = (pwo.float() * hw).sum(-1).cpu().numpy()
            pos += k
    return te, p_ts, p_xs, p_wc


def _worker_init(tensor_file_str: str, precision: str = 'fp32') -> None:
    torch.set_num_threads(2)
    d_light = torch.load(tensor_file_str, map_location='cpu', weights_only=False)
    _WORKER_CTX.clear()
    _WORKER_CTX.update(_build_ctx(d_light, precision=precision))


def _run_fold_seed_task(task: tuple):
    model_key, yr, si, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay, cost_mul, beta_pen, down_beta_pen = task
    factory = MODEL_REGISTRY[model_key]
    res = _fit_single_fold_seed(
        _WORKER_CTX, factory, yr, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w,
        sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w, weight_decay=weight_decay, cost_mul=cost_mul, beta_pen=beta_pen, down_beta_pen=down_beta_pen,
    )
    if res is None:
        return yr, si, None, None, None, None
    te, p_ts, p_xs, p_wc = res
    return yr, si, te, p_ts, p_xs, p_wc


def train_v25_gpu(
    name: str, factory, d: dict, yrs: list[int], *,
    seeds: tuple[int, ...] = SEEDS, ckpt_dir: Path | None = None,
    epochs: int = 24, lr: float = 7.5e-4, bsz: int = 96,
    ema_alpha: float = 0.20, ema_klen: int = 20,
    ss_w: tuple[float, float] = (0.65, 0.35),
    wj_w: tuple[float, float, float] = (0.45, 0.45, 0.10),
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
    cost_mul: float = 1.15, beta_pen: float = 0.10, down_beta_pen: float = 0.0,
    workers: int = 1, model_key: str | None = None, tensor_cache: Path | None = None, precision: str = 'fp32',
):
    signature = dict(model=name, years=list(yrs), precision=precision, epochs=epochs, bsz=bsz, lr=lr,
                     ema_alpha=ema_alpha, ema_klen=ema_klen, ss_w=list(ss_w), wj_w=list(wj_w),
                     sleeve_w=list(sleeve_w), mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w,
                     weight_decay=weight_decay, cost_mul=cost_mul, beta_pen=beta_pen, down_beta_pen=down_beta_pen)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = ckpt_dir / f'{name}_preds.npz'
        if ckpt_p.is_file():
            scores, meta = _load_checkpoint(ckpt_p, d, seeds)
            if meta['training'] != signature:
                raise ValueError(f'{ckpt_p}: training configuration differs')
            return (*scores, meta)

    ctx = _build_ctx(d, precision=precision)
    dev, amp_dtype = ctx['dev'], ctx['amp_dtype']
    Xo, Xe, cl_t = ctx['Xo'], ctx['Xe'], ctx['cl_t']
    T, N = ctx['m'].shape
    sp_ts, sp_xs, sp_wc = np.full((len(seeds), T, N), np.nan), np.full((len(seeds), T, N), np.nan), np.full((len(seeds), T, N), np.nan)
    t0 = time.perf_counter()

    with torch.no_grad():
        chk = factory().to(dev).eval(); n_params = sum(p.numel() for p in chk.parameters())
        xo_t = torch.randn(2, N, Xo.shape[2], device=dev); xe_t = torch.randn(2, N, Xe.shape[2], device=dev)
        mk_t = torch.ones(2, N, dtype=torch.bool, device=dev)
        mk_t[0, -5:] = False
        a1, a2, a3 = chk(xo_t, xe_t, mk_t, cl_t); b1, b2, b3 = chk(-xo_t, xe_t, mk_t, cl_t)
        err = max(float((a1 + b1).abs().max()), float((a2 + b2).abs().max()), float((a3 + b3).abs().max()))
        assert err < 1e-6, f'{name} OddSym failed: {err}'
        print(f'  [{name}] params={n_params:,} | OddSym err={err:.2e} | seeds={len(seeds)} | workers={workers} | amp={amp_dtype} | ic_w={ic_w} | pillar_w={pillar_w}', flush=True)

    if workers > 1 and model_key is not None:
        tcache = tensor_cache
        if tcache is None:
            raise ValueError('Parallel workers require a shard-private tensor_cache')
        tcache.parent.mkdir(parents=True, exist_ok=True)
        if not tcache.is_file():
            d_light = {
                'dates_year': ctx['dates_year'], 'mask': ctx['m'], 'MS_odd': Xo, 'MS_even': Xe,
                'Y_ts': ctx['yts'], 'Y_xs': ctx['yxs'], 'Y_wc': ctx['ywc'],
                'r_next_risk': ctx['rnr'], 'r_5d_risk': ctx['r5d'],
                'cost_risk': ctx['cr'], 'spy_next_risk': ctx['spy_nr'],
                'cluster_ids': d['cluster_ids'], 'cls_ids': d['cls_ids'], 'cost_bps': d['cost_bps'],
            }
            tmp_tc = tcache.with_suffix('.pt.tmp')
            torch.save(d_light, tmp_tc)
            os.replace(tmp_tc, tcache)
        del ctx
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

        tasks = [
            (model_key, int(yr), si, int(sd), epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay, cost_mul, beta_pen, down_beta_pen)
            for yr in reversed(yrs)
            for si, sd in enumerate(seeds)
        ]
        done_per_yr = {int(yr): 0 for yr in yrs}
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context('spawn'),
            initializer=_worker_init, initargs=(str(tcache), precision),
        ) as ex:
            futs = [ex.submit(_run_fold_seed_task, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                yr, si, te, p_ts, p_xs, p_wc = fut.result()
                if te is not None:
                    sp_ts[si, te], sp_xs[si, te], sp_wc[si, te] = p_ts, p_xs, p_wc
                done_per_yr[yr] += 1
                if done_per_yr[yr] == len(seeds) and te is not None:
                    print(f'  [{name}] fold={yr} te={len(te)} seeds={len(seeds)} done t={time.perf_counter()-t0:.1f}s', flush=True)
    else:
        for yr in yrs:
            ran, te_len = False, 0
            for si, sd in enumerate(seeds):
                res = _fit_single_fold_seed(
                    ctx, factory, yr, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w,
                    sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w, weight_decay=weight_decay, cost_mul=cost_mul, beta_pen=beta_pen, down_beta_pen=down_beta_pen,
                )
                if res is not None:
                    te, p_ts, p_xs, p_wc = res
                    sp_ts[si, te], sp_xs[si, te], sp_wc[si, te] = p_ts, p_xs, p_wc
                    ran, te_len = True, len(te)
            if ran:
                print(f'  [{name}] fold={yr} te={te_len} seeds={len(seeds)} done t={time.perf_counter()-t0:.1f}s', flush=True)

    m_ts, m_xs, m_wc = np.full((T, N), np.nan), np.full((T, N), np.nan), np.full((T, N), np.nan)
    for sp, ms in ((sp_ts, m_ts), (sp_xs, m_xs), (sp_wc, m_wc)):
        ok = np.isfinite(sp).any(0)
        ms[ok] = np.nanmean(sp[:, ok], 0)
    if not all(np.isfinite(scores).any() for scores in (m_ts, m_xs, m_wc)):
        raise ValueError('No eligible training fold produced predictions')
    meta = {'training': signature, 'data_sha256': _data_id(d), 'params': n_params, 'elapsed_sec': round(time.perf_counter() - t0, 2), 'seeds': len(seeds), 'seed_list': list(seeds)}
    if ckpt_dir is not None:
        with NamedTemporaryFile(dir=ckpt_dir, suffix='.npz', delete=False) as f:
            np.savez_compressed(f, ts=m_ts, xs=m_xs, wc=m_wc, meta=np.array(json.dumps(meta)))
        os.replace(f.name, ckpt_dir / f'{name}_preds.npz')
    return m_ts, m_xs, m_wc, meta


def _ema(a, al):
    if isinstance(al, (tuple, list)):
        return 0.5 * _ema(a, al[0]) + 0.5 * _ema(a, al[1])
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al * a[t] + (1.0 - al) * pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out


def _dual_vol(w, csh90, csh20):
    return max(math.sqrt(max(float(w @ csh90 @ w), 1e-10) * 252.0), 0.85 * math.sqrt(max(float(w @ csh20 @ w), 1e-10) * 252.0))


def _norm_sleeve(w, csh90, csh20, tv, mg, cap=0.05):
    gr = float(np.abs(w).sum())
    if gr <= 1e-12:
        return np.zeros_like(w)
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


def eval_weight_matrix(d: dict, wh: np.ndarray, *, sy: int = 2019, return_daily: bool = False):
    """Evaluate exact OOS performance of a pre-computed causal daily weight matrix wh[T, N]."""
    dts, r1, cid, clid, cb, spyr = d['dates'], d['ret1'], d['cls_ids'], d['cluster_ids'], d['cost_bps'], d['spy_r']
    T, N = r1.shape
    oix = np.flatnonzero(dts.year >= sy)
    od = dts[oix]
    # A window starting on the first data row has no previous position.
    we = wh[np.maximum(oix - 1, 0)]
    if len(oix) and oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, N)), we[:-1]])
    grs = np.sum(we * r1[oix], 1)
    dwa = np.abs(we - wp)
    c1x = np.sum(dwa * (cb[None, :] * 1e-4), 1)
    tod = np.sum(dwa, 1)
    if return_daily:
        return grs - c1x
    dnets = np.sum(wh[oix], 1)
    spy_o = spyr[oix]
    attr, cl_attr = {}, {}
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
            if len(sr) >= 20:
                subs[sn] = {'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252)), 3), 'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100, 2)}
        mo = (1.0 + pd.Series(nr, index=od)).resample('ME').prod() - 1.0
        res = {'sharpe': round(sh, 4), 'alpha_sharpe_ex_spy': round(alpha_sh, 4), 'beta_spy': round(beta_spy, 3),
               'ann_ret_pct': round(ar * 100, 2), 'tot_ret_pct': round(float(eqc[-1] - 1.0) * 100, 2),
               'mdd_pct': round(md * 100, 2), 'calmar': round(ar / abs(md), 3) if md < -1e-6 else 0.0,
               'ann_to_x': round(float(np.mean(tod) * 252), 2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we), 1))), 3),
               'mean_net': round(float(np.mean(dnets)), 4), 'win_mo_pct': round(float((mo > 0).mean() * 100), 1),
               'subwindows': subs, 'monthly_rets': {str(k.strftime('%Y-%m')): round(float(v) * 100, 2) for k, v in mo.items()}}
        if with_audit:
            res.update(_stat_audit(nr, alpha_r, od))
        return res

    lw = sorted([(d['symbols'][i], CLUSTER_NAMES[clid[i]], round(float(wh[-1, i]), 4)) for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    s1, s2 = stf(1.0, True), stf(2.0, False)
    return {'cost1': {k: v for k, v in s1.items() if k != 'monthly_rets'}, 'cost2': {k: v for k, v in s2.items() if k != 'monthly_rets'},
            'monthly_rets_1x': s1['monthly_rets'], 'class_attr': attr, 'cluster_attr': cl_attr,
            'top_longs': lw[:10], 'top_shorts': lw[-10:][::-1], 'latest_date': str(dts[-1].date())}


def _sharpe_budget(history: np.ndarray, temp: float, lower: float, upper: float) -> np.ndarray:
    sharpe = history.mean(0) / np.maximum(history.std(0, ddof=1), 1e-12) * math.sqrt(252.0)
    sharpe = np.clip(sharpe, -1.0, 2.0)
    budget = np.exp(temp * (sharpe - sharpe.max()))
    budget /= budget.sum()
    for _ in range(3):
        budget = np.clip(budget / budget.sum(), lower, upper)
        budget /= budget.sum()
    return budget


def _eb_sharpe_budget(hist, kappa, temp, lower, upper):
    hist = np.asarray(hist)[-252:]
    sr = np.clip(hist.mean(0) / np.maximum(hist.std(0, ddof=1), 1e-12) * math.sqrt(252), -1.5, 2.5)
    logits = temp * sr * len(hist) / (len(hist) + kappa)
    mass = np.exp(logits - logits.max())
    # Bounded simplex: find the common multiplier on the free coordinates.
    lo, hi = 0., upper / mass.min()
    for _ in range(48):
        mid = (lo + hi) / 2
        if np.clip(mid * mass, lower, upper).sum() < 1:
            lo = mid
        else:
            hi = mid
    return np.clip(mass * ((lo + hi) / 2), lower, upper)


def _block_mp_corr(window, pillars, stress):
    ew = np.exp2(np.arange(1-len(window), 1) / 45.)
    ew /= ew.sum()
    centered = window - ew @ window
    cov = (ew[:, None] * centered).T @ centered
    sd = np.sqrt(np.diag(cov).clip(1e-12))
    corr = cov / np.outer(sd, sd)
    corr *= np.where(pillars[:, None] == pillars[None, :], 1., .25)
    np.fill_diagonal(corr, 1.)
    vals, vecs = np.linalg.eigh((corr + corr.T) / 2)
    q = len(vals) * (ew @ ew)
    floor = max(.25, (1 - math.sqrt(min(q, .95))) ** 2)
    mp_corr = (vecs * np.maximum(vals, floor)) @ vecs.T
    scale = np.sqrt(np.diag(mp_corr))
    mp_corr /= np.outer(scale, scale)
    ridge = .88 - .18 * stress
    return (1 - ridge) * mp_corr + ridge * np.eye(len(vals))


def _soft_beta_projection(wt, window, benchmark, es_idx, equity_mask, vol, cap, mg):
    if np.var(benchmark) < 1e-8 and es_idx is not None:
        benchmark = window[:, es_idx]
    centered = benchmark - benchmark.mean()
    beta = np.clip((centered @ (window-window.mean(0))) / max(centered @ centered, len(window)*1e-8), -2, 3)
    exposure = wt @ beta
    if abs(exposure) > cap and equity_mask.any():
        direction = beta[equity_mask] / np.maximum(vol[equity_mask]**2, 1e-5)
        denom = direction @ beta[equity_mask]
        if denom > 1e-8:
            wt = wt.copy()
            wt[equity_mask] -= .85 * (exposure - np.sign(exposure)*cap) * direction / denom
    wt = np.clip(wt, -.055, .055)
    return wt * min(1., mg / max(np.abs(wt).sum(), 1e-12))


def compute_weights_v25(
    d, s_ts, s_xs, s_wc=None, *,
    w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, reb=5, tv=0.08, mg=2.2,
    beta_cap=None, corr_lam=None, pillar_adapt=False, cluster_adapt=False,
    pillar_net_adapt: bool = False, eb_hier_adapt=False, beta_proj="es_only", pillar_temp=1.35, cluster_temp=1.20, sy=2019,
):
    """Compute strictly causal daily target weight matrix wh[T, N] with optional trailing pillar and cluster budgets."""
    dts, r1, vol, m, cid, clid = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cluster_ids']
    if eb_hier_adapt or pillar_net_adapt or corr_lam == 'block_mp' or beta_proj == 'soft_multi':
        # Fix reduction order for equivalent Pandas (column-major) and NumPy panels.
        r1 = np.ascontiguousarray(r1)
    if beta_proj not in ('soft_multi', 'es_only'):
        raise ValueError(f'Unknown beta projection {beta_proj!r}')
    T, N = r1.shape
    sts, sxs = _ema(s_ts, ema), _ema(s_xs, ema)
    swc = _ema(s_wc if s_wc is not None else s_xs, ema)
    oix = np.flatnonzero(dts.year >= sy)
    es_idx = d['symbols'].index('ES=F') if 'ES=F' in d['symbols'] else None
    p_idx = [np.flatnonzero(cid == p_i) for p_i in range(4)]
    cl_idx = [np.flatnonzero(clid == k) for k in range(9)]
    wh = np.zeros((T, N))
    if not len(oix):
        return wh
    first_oos = int(oix[0])
    eq, pk, pw = 1.0, 1.0, np.zeros(N)
    p_hist, cl_hist = [], []
    prev_pw = pw.copy()
    adapt = pillar_adapt or cluster_adapt or eb_hier_adapt or pillar_net_adapt
    for step_i, t in enumerate(range(max(120, first_oos - 1), T)):
        eq *= (1.0 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq / max(pk, 1e-8) - 1.0
        if t >= first_oos:
            # Book today's realized returns with weights decided on prior rows.
            if eb_hier_adapt or pillar_net_adapt:
                realized = pw * r1[t] - np.abs(pw - prev_pw) * (d['cost_bps'] * 1e-4)
                p_hist.append([realized[pi].sum() for pi in p_idx])
                if eb_hier_adapt:
                    cl_hist.append([realized[ci].sum() for ci in cl_idx])
            else:
                p_hist.append([float(np.dot(pw[pi], r1[t, pi])) for pi in p_idx])
                cl_hist.append([float(np.dot(pw[ci], r1[t, ci])) for ci in cl_idx])
        prev_pw = pw
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            continue
        ok = m[t] & np.isfinite(sts[t]) & np.isfinite(sxs[t]) & np.isfinite(swc[t]) & (vol[t] > 1e-5); ix = np.flatnonzero(ok)
        if len(ix) < 16:
            wh[t] = pw
            continue

        pw_ts = np.full(4, 0.25)
        if adapt and len(p_hist) >= 126:
            arr_p = np.asarray(p_hist[-252:])
            if eb_hier_adapt:
                pw_ts = _eb_sharpe_budget(arr_p, 63., 1.25, .10, .45)
            elif cluster_adapt and not pillar_net_adapt:
                pw_ts = _sharpe_budget(arr_p, pillar_temp, 0.08, 0.48)
            else:
                pw_ts = _sharpe_budget(arr_p, 1.2, 0.10, 0.45)
        fw_fut = None
        if eb_hier_adapt and len(cl_hist) >= 126:
            fw_fut = _eb_sharpe_budget(np.asarray(cl_hist[-252:])[:, :6], 189., .90, .06, .30)
        elif cluster_adapt and not pillar_net_adapt and len(cl_hist) >= 126:
            arr_c = np.asarray(cl_hist[-252:])[:, :6]
            fw_fut = _sharpe_budget(arr_c, cluster_temp, 0.04, 0.36)

        cw90, cw20 = r1[max(0, t - 89):t + 1], r1[max(0, t - 19):t + 1]
        cv90, cv20 = np.cov(cw90, rowvar=False), np.cov(cw20, rowvar=False)
        csh90 = 0.65 * cv90 + 0.35 * np.diag(np.maximum(np.diag(cv90), 0.005 ** 2))
        csh20 = 0.65 * cv20 + 0.35 * np.diag(np.maximum(np.diag(cv20), 0.005 ** 2))

        u_ts = np.zeros(N); act_fut = [k for k in range(6) if (ok & (clid == k)).sum() >= 2]
        if act_fut:
            fut_sum = max(float(fw_fut[act_fut].sum()), 1e-8) if fw_fut is not None else None
            for k in act_fut:
                fut_wt = pw_ts[0] / len(act_fut) if fw_fut is None else pw_ts[0] * (fw_fut[k] / fut_sum)
                ci = np.flatnonzero(ok & (clid == k)); sc = sts[t, ci]
                ut = np.tanh(sc / max(float(np.sqrt(np.mean(sc * sc))), 0.35))
                u_ts[ci] = (ut / max(float(np.abs(ut).sum()), 0.35 * len(ci))) * fut_wt
        for k, p_i in ((6, 1), (7, 2), (8, 3)):
            ci = np.flatnonzero(ok & (clid == k))
            if len(ci) >= 4:
                sc = sts[t, ci]; ut = np.tanh(sc / max(float(np.sqrt(np.mean(sc * sc))), 0.35))
                u_ts[ci] = (ut / max(float(np.abs(ut).sum()), 0.35 * len(ci))) * float(pw_ts[p_i])
        w_ts = np.zeros(N); w_ts[ix] = u_ts[ix] / vol[t, ix]
        w_ts = _norm_sleeve(w_ts, csh90, csh20, tv * min(1.0, float(np.abs(u_ts).sum()) / 0.45), mg, cap=0.05)

        vg = sxs[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug))
        u_xs = np.zeros(N); gg = float(np.abs(ug).sum())
        if gg > 1e-8:
            u_xs[ix] = ug / gg
        w_xs = np.zeros(N); w_xs[ix] = u_xs[ix] / vol[t, ix]
        w_xs = _norm_sleeve(w_xs, csh90, csh20, tv, mg, cap=0.05)

        u_wc = np.zeros(N); act_p = [p for p in range(4) if (ok & (cid == p)).sum() >= 6]
        if act_p:
            sp_sum = max(float(sum(pw_ts[p] for p in act_p)), 1e-8)
            for p in act_p:
                pi = np.flatnonzero(ok & (cid == p)); vp = swc[t, pi]; zp = (vp - float(np.mean(vp))) / max(float(np.std(vp)), 1e-6)
                up = np.tanh(zp / 1.5); up -= float(np.mean(up)); gp = float(np.abs(up).sum())
                if gp > 1e-8:
                    u_wc[pi] = (up / gp) * (float(pw_ts[p]) / sp_sum if adapt else (1.0 / len(act_p)))
        w_wc = np.zeros(N); w_wc[ix] = u_wc[ix] / vol[t, ix]
        w_wc = _norm_sleeve(w_wc, csh90, csh20, tv, mg, cap=0.05)

        wr = w_ts_wt * w_ts + w_xs_wt * w_xs + w_wc_wt * w_wc
        if corr_lam is not None and len(ix) >= 16:
            block_adaptive = corr_lam == 'block_adaptive'
            if corr_lam in ('adaptive', 'block_mp') or block_adaptive:
                ew20 = np.mean(cw20[:, ix], axis=1)
                ew90 = np.mean(cw90[:, ix], axis=1)
                v_rat = float(np.std(ew20, ddof=1)) / max(float(np.std(ew90, ddof=1)), 1e-6)
                stress = float(np.clip(max((v_rat - 1.10) / 0.50, (-dd - 0.03) / 0.06), 0.0, 1.0))
                lam_eff = 0.90 - 0.22 * stress if block_adaptive else 0.92 - 0.20 * stress
            else:
                lam_eff = float(corr_lam)
            if corr_lam == 'block_mp':
                c_sh = _block_mp_corr(r1[max(0, t-119):t+1, ix], cid[ix], stress)
            else:
                sub_r = cw90[:, ix]
                sd_s = np.maximum(np.std(sub_r, axis=0, ddof=1), 1e-6)
                z_s = np.nan_to_num((sub_r - np.mean(sub_r, axis=0)) / sd_s, nan=0.0)
                c90 = np.nan_to_num((z_s.T @ z_s) / max(len(sub_r) - 1, 1), nan=0.0)
                if block_adaptive:
                    same_p = cid[ix, None] == cid[None, ix]
                    c90 = np.where(same_p, c90, 0.25 * c90)
                c_sh = (1.0 - lam_eff) * c90 + lam_eff * np.eye(len(ix))
                np.fill_diagonal(c_sh, 1.0)
            u_dc = np.linalg.solve(c_sh, wr[ix] * vol[t, ix])
            wr_dc = np.zeros(N)
            wr_dc[ix] = u_dc / vol[t, ix]
            wr = wr_dc
        ev = _dual_vol(wr, csh90, csh20)
        etv = tv * max(0.55, 1.0 + 3.5 * (dd + 0.03)) if dd < -0.03 else tv
        wt = np.clip(wr * min(mg / max(float(np.abs(wr).sum()), 1e-6), etv / max(ev, 1e-4)), -0.055, 0.055)
        if beta_cap is not None and beta_proj == 'soft_multi':
            sl = slice(max(0, t-59), t+1)
            eq_m = ok & (np.isin(cid, [1, 2]) | (clid == 0))
            wt = _soft_beta_projection(wt, r1[sl], d['spy_r'][sl], es_idx, eq_m, vol[t], beta_cap, mg)
        elif beta_cap is not None and es_idx is not None:
            cw60 = r1[max(0, t - 59):t + 1]; ph, eh = cw60 @ wt, cw60[:, es_idx]
            bh = float(np.cov(ph, eh)[0, 1] / max(float(np.var(eh)), 1e-8))
            if abs(bh) > beta_cap:
                wt[es_idx] = float(np.clip(wt[es_idx] - (bh - np.sign(bh) * beta_cap), -0.055, 0.055))
        wn = np.where(np.abs(wt - pw) >= 0.005, wt, pw); gn = float(np.abs(wn).sum())
        if gn > mg:
            wn *= (mg / gn)
        wh[t] = wn; pw = wn
    return wh


def sim_v25(
    d, s_ts, s_xs, s_wc=None, *,
    w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, reb=5, tv=0.08, mg=2.2,
    beta_cap=None, corr_lam=None, pillar_adapt=False, cluster_adapt=False,
    pillar_net_adapt: bool = False, eb_hier_adapt=False, beta_proj="es_only", pillar_temp=1.35, cluster_temp=1.20, vol_retarget=False, sy=2019,
    return_daily=False, return_weights=False,
):
    wh = compute_weights_v25(
        d, s_ts, s_xs, s_wc, w_ts_wt=w_ts_wt, w_xs_wt=w_xs_wt, w_wc_wt=w_wc_wt,
        ema=ema, reb=reb, tv=tv, mg=mg, beta_cap=beta_cap, corr_lam=corr_lam,
        pillar_adapt=pillar_adapt, pillar_net_adapt=pillar_net_adapt, cluster_adapt=cluster_adapt, pillar_temp=pillar_temp,
        cluster_temp=cluster_temp, eb_hier_adapt=eb_hier_adapt, beta_proj=beta_proj, sy=sy,
    )
    if vol_retarget:
        wh = vol_retarget_weights(d, wh, tv=tv, mg=mg, sy=sy)
    res = eval_weight_matrix(d, wh, sy=sy, return_daily=return_daily)
    return (res, wh) if return_weights else res


def vol_retarget_weights(
    d: dict, wh: np.ndarray, *, tv: float = 0.08, lookback: int = 60,
    max_scale: float = 1.28, min_scale: float = 0.78, mg: float = 2.2, cap: float = 0.055,
    reb: int = 21, ema_sc: float = 0.35, min_delta: float = 0.05, sy: int = 2019,
) -> np.ndarray:
    """Smooth exposure changes using unscaled portfolio returns through the preceding day."""
    dr = eval_weight_matrix(d, wh, sy=sy, return_daily=True)
    oix = np.flatnonzero(d['dates'].year >= sy)
    wh_out = wh.copy()
    sc = 1.0
    for i, t in enumerate(oix):
        if i >= 20 and (i % reb == 0):
            win = dr[max(0, i - lookback):i]
            rv = float(np.std(win, ddof=1)) * math.sqrt(252.0)
            target = float(np.clip(tv / max(rv, 0.045), min_scale, max_scale))
            cand = (1.0 - ema_sc) * sc + ema_sc * target
            if abs(cand - sc) >= min_delta:
                sc = cand
        w = np.clip(wh[t] * sc, -cap, cap)
        gr = float(np.abs(w).sum())
        if gr > mg:
            w = w * (mg / max(gr, 1e-8))
        wh_out[t] = w
    return wh_out


def blend_weight_matrices(d: dict, wh_list: list[np.ndarray], alphas: list[float] | None = None, *, sy: int = 2019, scale_gross: float = 1.0, vol_retarget: bool = False, tv: float = 0.08, mg: float = 2.2, cap: float = 0.055, return_weights: bool = False):
    """True portfolio-weight ensemble across M causal weight matrices w/ optional causal VolRetarget."""
    M = len(wh_list)
    w = np.full(M, 1.0 / M) if alphas is None else (np.asarray(alphas, dtype=float) / np.sum(alphas))
    wh = sum(float(w[m_i]) * wh_list[m_i] for m_i in range(M))
    if scale_gross != 1.0:
        wh = np.clip(wh * scale_gross, -cap, cap)
        gr = np.sum(np.abs(wh), axis=1, keepdims=True)
        wh = np.where(gr > mg, wh * (mg / np.maximum(gr, 1e-8)), wh)
    if vol_retarget:
        wh = vol_retarget_weights(d, wh, tv=tv, mg=mg, cap=cap, sy=sy)
    res = eval_weight_matrix(d, wh, sy=sy)
    return (res, wh) if return_weights else res


WARM_FAMILIES = {
    24: ('Fam1_TokRegDual_IC12_Disj8', 'Fam2_TokRegDual_IC18_RegDrop', 'Fam3_TokRegDual_IC12_Reb5Match', 'Fam4_TokRegDual_ClustSkip_IC12'),
    19: ('Fam1_V16Apex_HierTriMoE_FP32',),
    20: ('Fam1_V16Apex_HierTriMoE_Disj', 'Fam2_RegimeGatedMacroMix_MoE', 'Fam3_DualScaleMacroMix_IC'),
    21: ('Fam1_RegimeGated_Disj8', 'Fam2_RegimeGated_DualScale_MoE', 'Fam3_TokenRegimeMacroMix_MoE'),
    22: ('Fam1_TokRegDual_MoE', 'Fam2_RegGateDual_Disj8', 'Fam3_TokRegMix_Disj8', 'Fam4_RegimeGated_RegDrop_MoE'),
    23: ('Fam1_TokRegDual_Disj8', 'Fam2_TokRegDual_IC12', 'Fam3_TokRegDual_PillarBal', 'Fam4_TokRegTriScale_MoE'),
}
WEIGHT_VARIANTS = {
    'EMA045': {},
    'PilAdp': {'pillar_adapt': True},
    'ClustAdp': {'cluster_adapt': True},
    'BlockCorr': {'corr_lam': 'block_adaptive'},
    'ClustBlockCorr': {'cluster_adapt': True, 'corr_lam': 'block_adaptive'},
}


def _load_warm_predictions(root: Path, shape: tuple[int, int]) -> dict:
    cross_map = {}
    for version, families in WARM_FAMILIES.items():
        for i, family in enumerate(families, 1):
            name = f'V{version}_Fam{i}'
            path = root / f'multi_asset_v{version}' / f'{family}_preds.npz'
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as checkpoint:
                    scores = tuple(checkpoint[key] for key in ('ts', 'xs', 'wc'))
                    meta = json.loads(str(checkpoint['meta']))
                    seed_list = meta.get('seed_list')
                    seed_count = len(seed_list) if seed_list is not None else meta.get('seeds', 8)
                if not all(a.shape == shape and np.isfinite(a).any() for a in scores):
                    raise ValueError(f'incompatible score matrices, expected {shape}')
                if not isinstance(seed_count, int) or seed_count < 1:
                    raise ValueError(f'invalid seed count {seed_count!r}')
            except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                print(f'  [CrossGen] Skipped {name}: {exc}', flush=True)
                continue
            cross_map[name] = (scores, seed_count)
            print(f'  [CrossGen] Loaded {name} ({seed_count} seeds) from {path}', flush=True)
    return cross_map


EB = dict(eb_hier_adapt=True)
SOFT = dict(**EB, beta_proj='soft_multi')
WEIGHT_VARIANTS.update({
    'PilNet': dict(pillar_net_adapt=True),
    'PilNet_SoftBeta14': dict(pillar_net_adapt=True, beta_proj='soft_multi', beta_cap=0.14),
    'PilNet_BlockMP_SoftBeta12': dict(pillar_net_adapt=True, corr_lam='block_mp', beta_proj='soft_multi', beta_cap=0.12),
    'EBHier': EB,
    'EBHier_SoftBeta12': dict(**SOFT, beta_cap=.12),
    'EBHier_SoftBeta14': dict(**SOFT, beta_cap=.14),
    'EBHier_BlockMP': dict(**EB, corr_lam='block_mp'),
    'EBHier_BlockMP_SoftBeta12': dict(**SOFT, corr_lam='block_mp', beta_cap=.12),
})
INDIVIDUAL = ('EMA045', 'PilNet', 'PilNet_SoftBeta14', 'PilNet_BlockMP_SoftBeta12')
PRIMARY = ('PilNet', 'PilNet_SoftBeta14')
ENSEMBLE = (*PRIMARY, 'EMA045', 'PilNet_BlockMP_SoftBeta12', 'EBHier_SoftBeta14', 'ClustAdp', 'ClustBlockCorr')
HYBRID = 'Hyb6040_PilNetSoftBeta'


def _hybrid_weights(sums, seeds):
    return (0.60 * sums['PilNet_SoftBeta14'] + 0.40 * sums['PilNet_BlockMP_SoftBeta12']) / seeds

YEARS = tuple(range(2019, 2027))


def _data_id(d):
    digest = hashlib.sha256(json.dumps(d['symbols']).encode())
    digest.update(d['dates'].asi8.tobytes())
    for key in ('ret1', 'MS_odd', 'MS_even', 'mask', 'cost_risk', 'spy_next_risk', 'cluster_ids', 'cls_ids'):
        digest.update(memoryview(np.ascontiguousarray(d[key])).cast('B'))
    return digest.hexdigest()


def _load_checkpoint(path, d, seeds):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        scores = tuple(z[k] for k in ('ts', 'xs', 'wc'))
    if (meta['seed_list'] != list(seeds) or meta['data_sha256'] != _data_id(d)
            or meta['training']['model'] + '_preds.npz' != path.name):
        raise ValueError(f'{path}: checkpoint identity mismatch')
    for s in scores:
        if s.shape != d['mask'].shape or not np.isfinite(s).any() or np.isinf(s).any():
            raise ValueError(f'{path}: invalid score matrix')
    return scores, meta


def _correlation(models, names, variant):
    monthly = pd.DataFrame({n: models[f'{n}_{variant}']['monthly_rets_1x'] for n in names})
    matrix = monthly.corr().to_numpy()
    off = matrix[np.triu_indices(len(names), 1)]
    return dict(families=names, matrix=[[float(x) if np.isfinite(x) else None for x in row] for row in matrix],
                mean_offdiag_corr=float(off.mean()) if np.isfinite(off).all() else None)


def _daily_sr(r):
    if len(r) < 3 or r.std(ddof=1) <= 1e-12:
        return None
    return float(r.mean() / r.std(ddof=1))


def _dsr(r, dispersion):
    # Bailey & Lopez de Prado, The Deflated Sharpe Ratio, equations (1), (2).
    sr = _daily_sr(r)
    if sr is None or dispersion is None:
        return None
    z = (r-r.mean()) / r.std()
    skew, kurt = np.mean(z**3), np.mean(z**4)
    se = math.sqrt(max(1 - skew*sr + (kurt-1)*sr**2/4, 1e-12) / (len(r)-1))
    normal = NormalDist()
    gamma = .5772156649015329
    probs = {}
    for n in (50, 150, 300):
        benchmark = dispersion*((1-gamma)*normal.inv_cdf(1-1/n) + gamma*normal.inv_cdf(1-1/(math.e*n)))
        probs[str(n)] = dict(dsr=normal.cdf((sr-benchmark)/se), benchmark_daily_sr=benchmark)
    return dict(sr_annual=sr*math.sqrt(252), trial_daily_sr_std=dispersion, n_eff=probs)


def _audit(daily, primaries, spy, years):
    audit = {p: {} for p in primaries}
    periods = {'full': np.ones(len(years), bool), '2019_2022': years <= 2022,
               '2023_2026': (years >= 2023) & (years <= 2026), '2025_2026': (years >= 2025) & (years <= 2026)}
    for period, ix in periods.items():
        sp = spy[ix]
        for p in primaries:
            audit[p][period] = {'days': int(ix.sum()), 'total': None, 'ex_spy': None}
        if len(sp) < 3:
            continue
        total = {name: r[ix] for name, r in daily.items()}
        # Match V24's sample covariance / population variance convention.
        alpha = {name: r - sp*(np.cov(r, sp)[0, 1]/max(sp.var(), 1e-12)) for name, r in total.items()}
        for label, trials in (('total', total), ('ex_spy', alpha)):
            srs = [sr for r in trials.values() if (sr := _daily_sr(r)) is not None]
            disp = float(np.std(srs, ddof=1)) if len(srs) >= 2 else None
            for p in primaries:
                audit[p][period][label] = _dsr(trials[p], disp)
    return audit


def _evaluate(d, checkpoints, warm):
    models = {'0_Struct_120_V25': sim_v25(d, d['struct_ts'], d['struct_xs'],
              w_ts_wt=.50, w_xs_wt=.50, w_wc_wt=0., ema=.07)}
    names = list(checkpoints)
    total_seeds = sum(meta['seeds'] for _, meta in checkpoints.values())
    prefix = f'WtEns_V25_{total_seeds}S'
    primaries = [f'{prefix}_{v}' for v in PRIMARY]
    daily = {}
    def record(name, w):
        models[name] = eval_weight_matrix(d, w)
        daily[name] = eval_weight_matrix(d, w, return_daily=True)

    sums = {}
    for name, (scores, meta) in checkpoints.items():
        for variant in dict.fromkeys((*INDIVIDUAL, *ENSEMBLE)):
            w = compute_weights_v25(d, *scores, **WEIGHT_VARIANTS[variant])
            if variant in INDIVIDUAL:
                key = f'{name}_{variant}'
                record(key, w)
                if variant not in ('EMA045', 'PilNet_SoftBeta14'):
                    models[key].pop('monthly_rets_1x')
            if variant in ENSEMBLE:
                if variant not in sums:
                    sums[variant] = np.zeros_like(w)
                sums[variant] += meta['seeds'] * w
    for variant in ENSEMBLE:
        record(f'{prefix}_{variant}', sums[variant]/total_seeds)
    record(f'{prefix}_{HYBRID}', _hybrid_weights(sums, total_seeds))
    for tag, key in zip(('PRIMARY_SR', 'PRIMARY_CALMAR'), primaries):
        models[key]['pre_registered_primary'] = tag
    if len(warm) >= 4:
        warm_seeds = total_seeds
        variants = INDIVIDUAL
        for scores, seeds in warm.values():
            warm_seeds += seeds
            for variant in variants:
                sums[variant] += seeds * compute_weights_v25(d, *scores, **WEIGHT_VARIANTS[variant])
        warm_prefix = f'WtEns_AllWarm_{warm_seeds}S'
        for variant in variants:
            models[f'{warm_prefix}_{variant}'] = eval_weight_matrix(d, sums[variant]/warm_seeds)
        models[f'{warm_prefix}_{HYBRID}'] = eval_weight_matrix(d, _hybrid_weights(sums, warm_seeds))
    oos = d['dates'].year >= 2019
    return dict(models=models, pre_registered_primaries=primaries,
                dsr_method='Daily non-annualized SR, sample SD across registered V25 learned trials within each window, population skew and non-excess kurtosis; null for undefined estimates.',
                families={name: meta for name, (_, meta) in checkpoints.items()},
                total_params=sum(meta['params'] for _, meta in checkpoints.values()),
                crossgen_seed_counts={name: n for name, (_, n) in warm.items()},
                evidence_level='descriptive', dsr_evidence_level='statistical sensitivity analysis',
                dsr_trial_universe=list(daily),
                dsr_audit=_audit(daily, primaries, d['spy_r'][oos], np.asarray(d['dates'].year[oos])),
                inter_family_corr_ema045=_correlation(models, names, 'EMA045'),
                inter_family_corr_primary=_correlation(models, names, 'PilNet_SoftBeta14'))


def _atomic_write(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
    os.replace(f.name, path)


def _print_leaderboard(result):
    print('Model | SR 1x | SR 2x | aSR 1x | Calmar 1x | MDD 1x | Subwindow SR 1x')
    for name, model in result['models'].items():
        c1, c2 = model['cost1'], model['cost2']
        windows = ' '.join(f'{label}={w["sharpe"]:+.3f}' for label, w in c1['subwindows'].items())
        tag = model.get('pre_registered_primary', '')
        print(f'{name:50s} | {c1["sharpe"]:+.3f} | {c2["sharpe"]:+.3f} | '
              f'{c1["alpha_sharpe_ex_spy"]:+.3f} | {c1["calmar"]:.3f} | '
              f'{c1["mdd_pct"]:.2f}% | {windows} {tag}'.rstrip())
    for key in ('inter_family_corr_ema045', 'inter_family_corr_primary'):
        corr = result[key]['mean_offdiag_corr']
        print(f'{key} mean off-diag: {corr:.3f}' if corr is not None else f'{key} mean off-diag: n/a')
    for name in result['pre_registered_primaries']:
        audit = result['dsr_audit'][name]['full']
        scores = []
        for series in ('total', 'ex_spy'):
            stat = audit[series]
            scores.append(f'{series}={stat["n_eff"]["150"]["dsr"]:.3f}' if stat else f'{series}=n/a')
        print(f'{name} DSR@150 (full): {" ".join(scores)}')


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'), default='fp32')
    parser.add_argument('--families', default='1,2,3,4')
    parser.add_argument('--out-dir', type=Path, default=Path('/content/multi_asset_v25'))
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--warm-root', type=Path, default=Path('/content'))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--merge-only', action='store_true')
    modes.add_argument('--train-only', action='store_true')
    args = parser.parse_args(argv)
    ids = args.families.split(',')
    if (not all(x in ('1', '2', '3', '4') for x in ids) or len(set(ids)) != len(ids)
            or args.workers < 0):
        parser.error('Expected unique family IDs 1..4 and nonnegative workers')
    if len(ids) < 4 and not (args.train_only or args.merge_only):
        parser.error('Select --train-only for a partial family shard')
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or out/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    # Lock the directory itself while resolving/downloading a cold shared OHLC cache.
    import fcntl
    fd = os.open(cache, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        d = load_u120_v25(cache)
    finally:
        os.close(fd)
    if not args.merge_only:
        with TemporaryDirectory(dir=out) as shard:
            for idx in map(int, ids):
                factory, seeds, options = FAMILIES[idx-1]
                train_v25_gpu(factory.__name__, factory, d, list(YEARS), seeds=seeds, ckpt_dir=out,
                              workers=args.workers or _auto_workers(), model_key=factory.__name__,
                              tensor_cache=Path(shard)/'tensors.pt', precision=args.precision, **options)
    if args.train_only:
        return
    checkpoints = {f.__name__: _load_checkpoint(out/f'{f.__name__}_preds.npz', d, seeds)
                   for f, seeds, _ in FAMILIES}
    warm = _load_warm_predictions(args.warm_root, d['mask'].shape)
    result = _evaluate(d, checkpoints, warm)
    candidates = {name: model['cost1'] for name, model in result['models'].items()
                  if name != '0_Struct_120_V25'}
    precisions = {meta['training']['precision'] for _, meta in checkpoints.values()}
    result.update(
        elapsed_sec=round(time.perf_counter() - started, 2),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        precision=next(iter(precisions)) if len(precisions) == 1 else 'mixed',
        seeds_base=list(FAMILIES[1][1]), seeds_disjoint=list(FAMILIES[0][1]),
        n_assets=len(d['symbols']), date_range=[str(day.date()) for day in d['dates'][[0, -1]]],
        class_counts={name: int((d['cls_ids'] == i).sum()) for i, name in enumerate(ASSET_CLASSES)},
        cluster_counts={name: int((d['cluster_ids'] == i).sum()) for i, name in enumerate(CLUSTER_NAMES)},
        crossgen_loaded=sorted(warm),
        best_model=max(candidates, key=lambda name: candidates[name]['sharpe']),
        best_calmar_model=max(candidates, key=lambda name: candidates[name]['calmar']),
    )
    _print_leaderboard(result)
    results = out/'results'
    results.mkdir(exist_ok=True)
    compact = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    _atomic_write(results/'unified_120_v25_results.json', json.dumps(result, indent=2, allow_nan=False).encode())
    _atomic_write(out/'v25_compact.json', compact)
    digest = hashlib.sha256(compact).hexdigest()
    _atomic_write(out/'v25_compact.json.sha256', f'{digest}  v25_compact.json\n'.encode())
    print(f'COMPACT_LEN: {len(compact)} COMPACT_SHA256: {digest}', flush=True)


if __name__ == '__main__':
    main()
