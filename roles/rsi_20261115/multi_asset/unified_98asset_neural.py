import concurrent.futures, copy, json, math, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ASSET_CLASSES = ['global_futures', 'us_equities', 'global_etfs', 'crypto_majors']
UNIVERSES = {
    'global_futures': {'cost_bps': 3.0, 'symbols': ['ES=F','NQ=F','YM=F','RTY=F','GC=F','SI=F','HG=F','PL=F','CL=F','NG=F','RB=F','HO=F','ZC=F','ZS=F','ZW=F','KC=F','SB=F','ZN=F','ZB=F','6E=F','6J=F','6B=F']},
    'us_equities': {'cost_bps': 5.0, 'symbols': ['AAPL','MSFT','NVDA','GOOGL','AMZN','META','AVGO','AMD','ORCL','CRM','JPM','BAC','GS','MS','BLK','V','LLY','UNH','JNJ','ABBV','MRK','TMO','XOM','CVX','CAT','GE','HON','UNP','LIN','WMT','COST','HD','MCD','PG','KO','NEE']},
    'global_etfs': {'cost_bps': 4.0, 'symbols': ['SPY','QQQ','IWM','EFA','EEM','TLT','IEF','HYG','GLD','SLV','USO','XLK','XLF','XLE','XLV','XLI','XLP','XLU','XLY','XLB']},
    'crypto_majors': {'cost_bps': 8.0, 'symbols': ['BTC-USD','ETH-USD','BNB-USD','SOL-USD','XRP-USD','ADA-USD','DOGE-USD','LINK-USD','LTC-USD','BCH-USD','AVAX-USD','DOT-USD','UNI7083-USD','ATOM-USD','XLM-USD','ETC-USD','FIL-USD','NEAR-USD','AAVE-USD','TRX-USD']},
}
HORIZONS, SEQ_LEN, SEEDS, PURGE = (5, 10, 21, 42), 45, (101, 202, 303), 45

def _dl_one(sym, rng='12y'):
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
            df = pd.DataFrame({'c': cl, 'h': np.asarray(q['high'], float)*rat, 'l': np.asarray(q['low'], float)*rat}, index=ts)
            df = df[~df.index.duplicated(keep='last')].sort_index().replace([np.inf, -np.inf], np.nan).dropna(subset=['c'])
            return sym, df[df['c'] > 0]
        except Exception:
            time.sleep(0.35*(k+1))
    return sym, None

def load_unified_panel(cdir: Path):
    cdir.mkdir(parents=True, exist_ok=True)
    cp, hp, lp, mp = cdir/'u98_c.csv', cdir/'u98_h.csv', cdir/'u98_l.csv', cdir/'u98_meta.json'
    if cp.is_file() and mp.is_file():
        meta = json.loads(mp.read_text())
        c_all = pd.read_csv(cp, index_col=0, parse_dates=True)
        h_all = pd.read_csv(hp, index_col=0, parse_dates=True)
        l_all = pd.read_csv(lp, index_col=0, parse_dates=True)
        u_syms, u_cls, u_cost = meta['syms'], meta['cls'], meta['cost']
    else:
        all_req = [(cid, UNIVERSES[u]['cost_bps'], s) for cid, u in enumerate(ASSET_CLASSES) for s in UNIVERSES[u]['symbols']]
        uniq_syms = list(dict.fromkeys(s for _, _, s in all_req))
        raw = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for sym, df in ex.map(_dl_one, uniq_syms):
                if df is not None and len(df) >= 700:
                    raw[sym] = df
        cs, hs, ls, u_syms, u_cls, u_cost, seen = {}, {}, {}, [], [], [], set()
        for cid, cb, s in all_req:
            if s in raw and s not in seen:
                seen.add(s); u_syms.append(s); u_cls.append(cid); u_cost.append(cb)
                cs[s], hs[s], ls[s] = raw[s]['c'], raw[s]['h'].fillna(raw[s]['c']), raw[s]['l'].fillna(raw[s]['c'])
        c_all = pd.DataFrame(cs).sort_index()
        eq_cols = [s for s in UNIVERSES['us_equities']['symbols'] if s in c_all.columns]
        c_all = c_all.loc[c_all[eq_cols].notna().sum(1) >= 20].ffill(limit=3)[u_syms]
        h_all = pd.DataFrame(hs).reindex(c_all.index).ffill(limit=3).fillna(c_all)[u_syms]
        l_all = pd.DataFrame(ls).reindex(c_all.index).ffill(limit=3).fillna(c_all)[u_syms]
        c_all.to_csv(cp); h_all.to_csv(hp); l_all.to_csv(lp)
        mp.write_text(json.dumps({'syms': u_syms, 'cls': u_cls, 'cost': u_cost}))

    c_all, h_all, l_all = c_all.astype(float), h_all.astype(float), l_all.astype(float)
    r1 = c_all.pct_change(fill_method=None).clip(-0.30, 0.30)
    lc = np.log(c_all.clip(lower=1e-8))
    v10 = r1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    v20 = r1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    v60 = r1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    vrp = (0.5*v20 + 0.5*v60).clip(lower=1e-4)
    dv20 = np.sqrt((r1.clip(upper=0.0)**2).rolling(20, min_periods=10).mean()).clip(lower=1e-4)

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

    cls_arr = np.asarray(u_cls, dtype=np.int64)
    def _grk(df): return np.nan_to_num(2.0*df.rank(axis=1, pct=True).to_numpy(np.float32)-1.0, nan=0.0).astype(np.float32)
    def _wrk(df):
        out = np.zeros(df.shape, np.float32)
        for cid in range(len(ASSET_CLASSES)):
            ix = np.flatnonzero(cls_arr == cid)
            if len(ix): out[:, ix] = np.nan_to_num(2.0*df.iloc[:, ix].rank(axis=1, pct=True).to_numpy(np.float32)-1.0, nan=0.0)
        return out
    def _tn(df): return np.nan_to_num(df.to_numpy(np.float32), nan=0.0).clip(-3.0, 3.0)

    X = np.stack([_tn(m10),_tn(m21),_tn(m63),_tn(m126),_tn(m252),_tn(mskip),_tn(ma20),_tn(ma50),_tn(ma200),
                  _tn(hi252),_tn(tq63),_tn(pf63),_tn(vrat),_tn(dq),_tn(rv5),_tn(hlr),
                  _grk(m21),_grk(m63),_grk(m126),_grk(m252),_wrk(m21),_wrk(m63),_wrk(m126),_wrk(tq63)], -1).astype(np.float32)
    lam = math.exp(-math.log(2.0)/8.0); X_sm = np.empty_like(X); X_sm[0] = X[0]
    for t in range(1, len(X)): X_sm[t] = (1-lam)*X[t] + lam*X_sm[t-1]
    struct_ts = (0.15*_tn(m21)+0.25*_tn(m63)+0.25*_tn(m126)+0.20*_tn(m252)+0.15*_tn(tq63)).astype(np.float64)
    struct_xs = (0.25*_grk(m63)+0.25*_grk(m126)+0.20*_grk(m252)+0.15*_wrk(m63)+0.15*_wrk(tq63)).astype(np.float64)

    T, N = c_all.shape; rnp, vnp = r1.to_numpy(float), vrp.to_numpy(float)
    vcnt = np.cumsum(np.isfinite(c_all.to_numpy(float)) & np.isfinite(rnp), axis=0)
    mask = np.isfinite(c_all.to_numpy(float)) & np.isfinite(vnp) & (vnp > 1e-5) & (vcnt >= 100); mask[:120] = False
    lcnp = lc.to_numpy(float)
    y_ts, y_xs = np.full((T, N, len(HORIZONS)), np.nan, np.float32), np.full((T, N, len(HORIZONS)), np.nan, np.float32)
    rnr = np.zeros((T, N), np.float32)
    rnr[:-1] = np.clip(np.nan_to_num(rnp[1:]) / np.maximum(np.nan_to_num(vnp[:-1], nan=0.02), 1e-4), -5.0, 5.0)
    for hi_i, H in enumerate(HORIZONS):
        fwd = np.full((T, N), np.nan)
        fwd[:T-H] = (lcnp[H:] - lcnp[:T-H]) / (np.maximum(vnp[:T-H], 1e-4)*math.sqrt(float(H)))
        fwd = np.clip(fwd, -4.0, 4.0); y_ts[:, :, hi_i] = fwd.astype(np.float32)
        for t in range(T):
            ok = mask[t] & np.isfinite(fwd[t])
            if ok.sum() >= 10:
                v = fwd[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: y_xs[t, ok, hi_i] = ((v - float(np.mean(v)))/sd).astype(np.float32)
    return {'dates': c_all.index, 'symbols': u_syms, 'cls_ids': cls_arr, 'cost_bps': np.asarray(u_cost, float),
            'ret1': np.nan_to_num(rnp), 'vol_rp': np.nan_to_num(vnp, nan=0.02), 'mask': mask, 'X': X, 'X_sm': X_sm,
            'struct_ts': struct_ts, 'struct_xs': struct_xs, 'Y_ts': y_ts, 'Y_xs': y_xs, 'r_next_risk': rnr}

class UnifiedCrossAssetNet(nn.Module):
    def __init__(self, nf=24, nc=4, L=45, d=32, heads=4, drop=0.30, nh=4):
        super().__init__()
        self.d, self.l0, self.l1, self.l2 = d, min(15, L), max(1, L//3), max(1, L//9)
        self.in_norm, self.cls_emb = nn.LayerNorm(nf), nn.Embedding(nc, d)
        self.p0, self.p1, self.p2 = nn.Linear(nf, d), nn.Linear(nf, d), nn.Linear(nf, d)
        self.s01, self.s12 = nn.Linear(self.l0, self.l1), nn.Linear(self.l1, self.l2)
        self.t21, self.t10 = nn.Linear(self.l2, self.l1), nn.Linear(self.l1, self.l0)
        self.tp0, self.tp1, self.tp2 = nn.Linear(self.l0, 1), nn.Linear(self.l1, 1), nn.Linear(self.l2, 1)
        self.sgate = nn.Linear(d*3, 3)
        self.an1, self.an2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d*2), nn.GELU(), nn.Dropout(drop), nn.Linear(d*2, d))
        self.drop = nn.Dropout(drop); self.xalpha = nn.Parameter(torch.zeros(1)); self.fnorm = nn.LayerNorm(d)
        self.h_xs = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))
        self.h_ts = nn.Sequential(nn.Dropout(drop), nn.Linear(d, nh))
    @staticmethod
    def _dec(z, k=5):
        if z.shape[-1] < 2: return z, torch.zeros_like(z)
        ke = min(k, z.shape[-1])
        tr = F_.avg_pool1d(F_.pad(z, (ke-1, 0), mode='replicate'), ke, 1)
        return tr, z - tr
    def forward(self, x, mask, cls_ids):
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
        ha = (w[:,0:1]*q0 + w[:,1:2]*q1 + w[:,2:3]*q2).reshape(b, n, self.d) + self.cls_emb(cls_ids).unsqueeze(0)
        kp = ~mask; ap = kp.all(1)
        if ap.any(): kp = kp.clone(); kp[ap, 0] = False
        q = self.an1(ha); a, _ = self.attn(q, q, q, key_padding_mask=kp, need_weights=False)
        ht = ha + self.drop(a); ht = ht + self.drop(self.ff(self.an2(ht)))
        hf = self.fnorm(ha + torch.tanh(self.xalpha)*(ht - ha)) * mask.unsqueeze(-1).to(ha.dtype)
        return self.h_xs(hf), self.h_ts(hf)

def _seq(X, rows, L):
    out = np.zeros((len(rows), X.shape[1], L, X.shape[2]), np.float32)
    for i, r in enumerate(rows):
        seg = X[max(0, r-L+1):r+1]; le = seg.shape[0]
        out[i, :, L-le:, :] = np.transpose(seg, (1, 0, 2))
        if le < L: out[i, :, :L-le, :] = out[i, :, L-le:L-le+1, :]
    return out

def train_ridge(d, yrs, alpha=500.0):
    dts, X, yxs, yts, m = d['dates'], d['X_sm'], d['Y_xs'], d['Y_ts'], d['mask']
    T, N, F = X.shape; hw = np.array([0.15, 0.25, 0.35, 0.25])
    yx, yt = np.sum(np.nan_to_num(yxs)*hw[None,None,:], -1), np.sum(np.nan_to_num(yts)*hw[None,None,:], -1)
    ox, ot = m & np.isfinite(yxs).all(-1), m & np.isfinite(yts).all(-1)
    px, pt = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for yr in yrs:
        te = np.flatnonzero(dts.year == yr)
        if not len(te) or int(te[0])-PURGE < 260: continue
        tr = np.arange(120, int(te[0])-PURGE)
        xm, ym = X[tr][ox[tr]], yx[tr][ox[tr]]
        px[te] = np.einsum('tnf,f->tn', X[te], np.linalg.solve(xm.T@xm + alpha*np.eye(F), xm.T@ym))
        xm2, ym2 = X[tr][ot[tr]], yt[tr][ot[tr]]
        pt[te] = np.einsum('tnf,f->tn', X[te], np.linalg.solve(xm2.T@xm2 + alpha*np.eye(F), xm2.T@ym2))
    return px, pt

def train_gpu_net(d, yrs, epochs=28):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dts, X, yxs, yts, rnr, m = d['dates'], d['X'], d['Y_xs'], d['Y_ts'], d['r_next_risk'], d['mask']
    ct = torch.as_tensor(d['cls_ids'], dtype=torch.long, device=dev)
    cost_t = torch.as_tensor(d['cost_bps']*1e-4, dtype=torch.float32, device=dev)
    hw = torch.tensor([0.15, 0.25, 0.35, 0.25], dtype=torch.float32, device=dev)
    T, N, F = X.shape; spx, spt = np.full((len(SEEDS), T, N), np.nan), np.full((len(SEEDS), T, N), np.nan); t0 = time.perf_counter()
    def blks(rows):
        out = []
        for s in range(0, len(rows), 84):
            tg = rows[s:s+84]
            if len(tg) < 16: continue
            out.append({'x': torch.as_tensor(_seq(X, tg, SEQ_LEN), device=dev), 'm': torch.as_tensor(m[tg], device=dev),
                        'yx': torch.as_tensor(np.nan_to_num(yxs[tg]), device=dev), 'ox': torch.as_tensor(np.isfinite(yxs[tg])&m[tg,:,None], device=dev),
                        'yt': torch.as_tensor(np.nan_to_num(yts[tg]), device=dev), 'ot': torch.as_tensor(np.isfinite(yts[tg])&m[tg,:,None], device=dev),
                        'r': torch.as_tensor(rnr[tg], device=dev)})
        return out
    def lfn(mod, b):
        px, pt = mod(b['x'], b['m'], ct)
        d1 = torch.where(b['ox'], px-b['yx'], torch.zeros_like(px)); d2 = torch.where(b['ot'], pt-b['yt'], torch.zeros_like(pt))
        mse = (d1*d1).sum()/b['ox'].float().sum().clamp(min=1.0) + (d2*d2).sum()/b['ot'].float().sum().clamp(min=1.0)
        mf = b['m'].to(px.dtype); sx, st = (px*hw).sum(-1), (pt*hw).sum(-1)
        cx = (sx - (sx*mf).sum(1, keepdim=True)/mf.sum(1, keepdim=True).clamp(min=1.0))*mf
        wx = torch.tanh(cx)*mf; wx = wx/wx.abs().sum(1, keepdim=True).clamp(min=1e-6)
        wc = torch.tanh(0.55*st + 0.45*cx)*mf; wc = wc/wc.abs().sum(1, keepdim=True).clamp(min=1e-6)
        def nsh(w):
            dw = (w[1:]-w[:-1]).abs(); pr = (w[:-1]*b['r'][:-1]).sum(1) - (dw*(cost_t*60.0)).sum(1)
            return -(pr.mean()/(pr.std(unbiased=False)+1e-4)) + 1.5*(dw*dw).sum(1).mean()
        return 0.5*mse + 0.35*nsh(wx) + 0.35*nsh(wc)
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
            mod = UnifiedCrossAssetNet(F, len(ASSET_CLASSES), SEQ_LEN, 32, 4, 0.30, len(HORIZONS)).to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.2e-3, weight_decay=8e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            bsd, bv, bad = copy.deepcopy(mod.state_dict()), 1e9, 0
            for _ in range(epochs):
                mod.train()
                for bi in rng.permutation(len(tb)):
                    opt.zero_grad(); lfn(mod, tb[bi]).backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                sch.step(); mod.eval()
                with torch.no_grad(): v = sum(float(lfn(mod, b).item()) for b in vb)/len(vb)
                if v < bv - 1e-5: bv, bsd, bad = v, copy.deepcopy(mod.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 6: break
            mod.load_state_dict(bsd); mod.eval()
            with torch.no_grad():
                px, pt = mod(xt, mt, ct)
                spx[si, te], spt[si, te] = (px*hw).sum(-1).cpu().numpy(), (pt*hw).sum(-1).cpu().numpy()
        print(f'  [Unified-98 GPU] fold={yr} dev={dev} tr={tre-120} te={len(te)} t={time.perf_counter()-t0:.1f}s', flush=True)
    return np.nanmean(spx, 0), np.nanmean(spt, 0), {'device': str(dev), 'elapsed_sec': round(time.perf_counter()-t0, 2)}

def _ema(a, al):
    out = np.full_like(a, np.nan); pr = np.zeros(a.shape[1]); ini = np.zeros(a.shape[1], bool)
    for t in range(len(a)):
        ok = np.isfinite(a[t]); cur = np.where(ini, al*a[t]+(1-al)*pr, a[t])
        pr = np.where(ok, cur, pr); ini |= ok; out[t] = np.where(ok, pr, np.nan)
    return out

def sim_u98(d, sxs, sts, mode='global_risk_neutral', ema=0.18, reb=5, tv=0.08, mg=2.5, sy=2019):
    dts, r1, vol, m, cid, cb = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cost_bps']
    T, N = r1.shape; sx, st = _ema(sxs, ema), _ema(sts, ema); oix = np.flatnonzero(dts.year >= sy)
    wh = np.zeros((T, N)); eq, pk, pw = 1.0, 1.0, np.zeros(N); dnets = []
    for step_i, t in enumerate(range(max(120, int(oix[0])-1), T)):
        eq *= (1 + float(np.dot(pw, r1[t]))); pk = max(pk, eq); dd = eq/max(pk, 1e-8) - 1
        if step_i % reb != 0 and step_i > 0:
            wh[t] = pw
            if t >= int(oix[0]): dnets.append(float(np.sum(pw)))
            continue
        ok = m[t] & np.isfinite(sx[t]) & np.isfinite(st[t]) & (vol[t] > 1e-5); ix = np.flatnonzero(ok)
        if len(ix) < 12: wh[t] = pw; continue
        u = np.zeros(N)
        if mode == 'global_risk_neutral':
            v = sx[t, ix]; z = (v - float(np.mean(v)))/max(float(np.std(v)), 1e-6)
            u[ix] = np.tanh(z/1.5); u[ix] -= float(np.mean(u[ix]))
        elif mode == 'within_class_neutral':
            ac = [c for c in range(len(ASSET_CLASSES)) if (ok & (cid == c)).sum() >= 6]
            for c in ac:
                ci = np.flatnonzero(ok & (cid == c)); v = sx[t, ci]
                uc = np.tanh((v-float(np.mean(v)))/max(float(np.std(v)),1e-6)/1.5); uc -= float(np.mean(uc))
                g = float(np.abs(uc).sum())
                if g > 1e-8: u[ci] = (uc/g)/len(ac)
        elif mode == 'all_weather_ts_xs':
            ac = [c for c in range(len(ASSET_CLASSES)) if (ok & (cid == c)).sum() >= 6]
            zg = np.zeros(N); v = sx[t, ix]; zg[ix] = (v-float(np.mean(v)))/max(float(np.std(v)), 1e-6)
            for c in ac:
                ci = np.flatnonzero(ok & (cid == c)); uc = np.tanh((0.60*st[t, ci]+0.40*zg[ci])/1.2)
                g = float(np.abs(uc).sum())
                if g > 1e-8: u[ci] = (uc/g)/len(ac)
        wr = np.zeros(N); wr[ix] = u[ix]/vol[t, ix]
        gr = float(np.abs(wr).sum())
        if gr > 1e-12: wr = np.clip(wr/gr, -0.06, 0.06)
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
    attr = {}
    for c_i, cn in enumerate(ASSET_CLASSES):
        ci = np.flatnonzero(cid == c_i)
        cr = np.sum(we[:, ci]*r1[oix][:, ci] - dwa[:, ci]*(cb[ci][None,:]*1e-4), 1)
        attr[cn] = {'tot_ret_pct': round(float(np.sum(cr))*100, 2), 'sharpe_contrib': round(float((np.mean(cr)/max(np.std(cr, ddof=1),1e-12))*math.sqrt(252)), 3)}
    def stf(mul):
        nr = grs - mul*c1x; eqc = np.cumprod(1+nr); ar = float(eqc[-1]**(252/len(nr))-1)
        sh = float((np.mean(nr)/max(np.std(nr, ddof=1),1e-12))*math.sqrt(252)); md = float(np.min(eqc/np.maximum.accumulate(eqc)-1))
        subs = {}
        for sn, smk in [('2019_2021',(od.year>=2019)&(od.year<=2021)),('2022_Bear',od.year==2022),('2023_2024',(od.year>=2023)&(od.year<=2024)),('2025_2026',od.year>=2025)]:
            sr = nr[smk]
            if len(sr) >= 20: subs[sn] = {'sharpe': round(float((np.mean(sr)/max(np.std(sr, ddof=1),1e-12))*math.sqrt(252)), 3), 'ret_pct': round(float(np.prod(1+sr)-1)*100, 2)}
        mo = (1+pd.Series(nr, index=od)).resample('ME').prod()-1
        return {'sharpe': round(sh,4), 'ann_ret_pct': round(ar*100,2), 'tot_ret_pct': round(float(eqc[-1]-1)*100,2),
                'mdd_pct': round(md*100,2), 'calmar': round(ar/abs(md),3) if md<-1e-6 else 0.0,
                'ann_to_x': round(float(np.mean(tod)*252),2), 'mean_gross': round(float(np.mean(np.sum(np.abs(we),1))),3),
                'mean_net': round(float(np.mean(dnets)),4), 'win_mo_pct': round(float((mo>0).mean()*100),1), 'subwindows': subs}
    lw = sorted([(d['symbols'][i], ASSET_CLASSES[cid[i]], round(float(wh[-1, i]), 4)) for i in range(N) if abs(float(wh[-1, i])) > 1e-4], key=lambda x: -x[2])
    return {'cost1': stf(1.0), 'cost2': stf(2.0), 'class_attr': attr, 'top_longs': lw[:8], 'top_shorts': lw[-8:][::-1], 'latest_date': str(dts[-1].date())}

def main():
    t0 = time.perf_counter(); od = Path('/content/multi_asset_out'); od.mkdir(parents=True, exist_ok=True)
    print(f'[Unified-98 V2] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)
    d = load_unified_panel(od/'cache')
    cc = {ASSET_CLASSES[c]: int((d['cls_ids']==c).sum()) for c in range(len(ASSET_CLASSES))}
    print(f'Loaded {len(d["symbols"])} mixed assets x {len(d["dates"])} days ({d["dates"][0].date()}..{d["dates"][-1].date()}) | {cc}', flush=True)
    yrs = list(range(2019, 2027))
    rx, rt = train_ridge(d, yrs, 500.0); nx, nt, gm = train_gpu_net(d, yrs, 28)
    def _z(a):
        o = np.full_like(a, np.nan)
        for t in range(len(a)):
            ok = d['mask'][t] & np.isfinite(a[t])
            if ok.sum() >= 10:
                v = a[t, ok]; sd = float(np.std(v))
                if sd > 1e-6: o[t, ok] = (v - float(np.mean(v)))/sd
        return o
    hx = 0.55*_z(nx) + 0.20*_z(rx) + 0.25*_z(d['struct_xs'])
    ht = 0.55*np.tanh(nt) + 0.20*np.tanh(rt) + 0.25*d['struct_ts']
    ev = {
        '1_Struct_Global98_RN': sim_u98(d, d['struct_xs'], d['struct_ts'], 'global_risk_neutral'),
        '2_Ridge_Global98_RN': sim_u98(d, rx, rt, 'global_risk_neutral'),
        '3_GPU_Net_Global98_RN': sim_u98(d, nx, nt, 'global_risk_neutral'),
        '4_GPU_Net_WithinClass_RN': sim_u98(d, nx, nt, 'within_class_neutral'),
        '5_GPU_Net_AllWeather_98': sim_u98(d, nx, nt, 'all_weather_ts_xs'),
        '6_Hybrid_AllWeather_98': sim_u98(d, hx, ht, 'all_weather_ts_xs'),
        '7_Hybrid_Global98_RN': sim_u98(d, hx, ht, 'global_risk_neutral'),
    }
    print('\n=== UNIFIED 98-ASSET NEURAL CROSS-SECTIONAL OOS (2019-2026) ===', flush=True)
    for k, v in ev.items():
        c1, c2 = v['cost1'], v['cost2']; sb = {sk: sv['sharpe'] for sk, sv in c1['subwindows'].items()}
        print(f'  {k:28s} | 1x SR={c1["sharpe"]:+.3f} (2x={c2["sharpe"]:+.3f}) Ann={c1["ann_ret_pct"]:+6.2f}% MDD={c1["mdd_pct"]:+6.2f}% Cal={c1["calmar"]:+.2f} TO={c1["ann_to_x"]:4.1f}x | {sb}', flush=True)
    out = {'elapsed_sec': round(time.perf_counter()-t0, 1), 'gpu': gm, 'n_assets': len(d['symbols']), 'class_counts': cc,
           'date_range': [str(d['dates'][0].date()), str(d['dates'][-1].date())], 'models': ev}
    (od/'unified_98_v2.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[V2_UNIFIED_98_DONE] {out["elapsed_sec"]}s on {gm["device"]}', flush=True)
    print('=== V2_JSON_BEGIN ===')
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print('=== V2_JSON_END ===')

if __name__ == '__main__':
    main()