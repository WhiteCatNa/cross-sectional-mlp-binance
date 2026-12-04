"""V27 (v0.44) pre-registered EvenFactorAttn-ClustSkip walk-forward study.

The primary SR and Calmar variants are PilNet and PilNet_BlockCorr respectively.
All four families use the V26 five-phase REGDROP objective on clean 240d inputs.
"""
import argparse
import concurrent.futures
import hashlib
import hmac
import json
import multiprocessing as mp
import os
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

if __package__:
    from . import unified_120asset_v24_cluster_blockcorr_apex as v24
    from . import unified_120asset_v25_ortho_riskcost_apex as v25
    from . import unified_120asset_v26_ortho_clustskip_apex as v26
else:  # Direct script entry point on Colab.
    import unified_120asset_v24_cluster_blockcorr_apex as v24
    import unified_120asset_v25_ortho_riskcost_apex as v25
    import unified_120asset_v26_ortho_clustskip_apex as v26

ASSET_CLASSES = v24.ASSET_CLASSES
CLUSTER_NAMES = v24.CLUSTER_NAMES
PURGE = v26.PURGE
YEARS = tuple(range(2019, 2027))
build_v27_tensors_from_ohlc = v24.build_v24_tensors_from_ohlc
causal_meta_weight_blend = v24.causal_meta_weight_blend
eval_weight_matrix = v25.eval_weight_matrix
_build_ctx = v24._build_ctx
_auto_workers = v24._auto_workers
_atomic_write = v25._atomic_write
_risk_objective = v26._risk_objective
_fit_single_fold_seed = v26._fit_single_fold_seed
_data_id = v26._data_id

SEEDS_V27_A = (3333, 3434, 3535, 3636, 3737, 3838, 3939, 4040)
SEEDS_V27_B = (4141, 4242, 4343, 4444, 4545, 4646, 4747, 4848)


def load_u120_v27(cdir, fallback_caches=None):
    if fallback_caches is None:
        fallback_caches = tuple(Path(f'/content/multi_asset_v{i}/cache') for i in range(26, 11, -1))
    return v26.load_u120_v26(Path(cdir), fallback_caches=fallback_caches)


class Fam1_EvenFactorAttn_ClustSkip_Disj8(v26.Fam2_EvenFactorAttn_ClustSkip_IC18):
    """Replicate the V26 backbone under the V27 disjoint seed block."""


def _even_gate(me, d, *, zero_init=False):
    gate = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
    if zero_init:
        nn.init.zeros_(gate[-1].weight)
        nn.init.zeros_(gate[-1].bias)
    return gate


def _mix_blocks(count, tokens, d, me, drop):
    return nn.ModuleList(v25._TokenRegimeMacroMixBlock(tokens, d, me, drop) for _ in range(count))


def _mix(blocks, z, even):
    for block in blocks:
        z = block(z, even)
    return z


class _FactorStream(nn.Module):
    def __init__(self, k, depth, temperature, d, me, drop):
        super().__init__()
        self.temperature = temperature
        self.norm = nn.LayerNorm(me)
        self.key, self.query = nn.Linear(me, k), nn.Linear(me, k)
        self.blocks = _mix_blocks(depth, k, d, me, drop)

    def routing(self, xe, mask):
        features = self.norm(xe)
        logits = self.key(features).float().masked_fill(~mask[..., None], -1e9)
        pin = (logits / self.temperature).softmax(dim=1)
        pout = (self.query(features).float() / self.temperature).softmax(dim=-1)
        lat_ctx = torch.einsum('bnk,bnm->bkm', pin.to(xe.dtype), xe * mask[..., None])
        return pin, pout, lat_ctx

    def forward(self, h, mf, routing, skip=None):
        pin, pout, lat_ctx = routing
        z0 = torch.einsum('bnk,bnd->bkd', pin.to(h.dtype), h * mf.to(h.dtype))
        z = _mix(self.blocks, z0, lat_ctx)
        if skip is not None:
            z = z + skip * z0
        return torch.einsum('bnk,bkd->bnd', pout.to(z.dtype), z)


class _EvenFactorClustSkip(v25._RoutedHierarchy):
    def __init__(self, mo, me, d, nh, drop, ef, static_depth=2):
        super().__init__(mo, me, d, drop, nh, ef, static_depth, 4)
        self.g2 = v25.GRN(d, d, drop)
        self.cl_skip_gate = _even_gate(me, d, zero_init=True)

    def _static_context(self, z0, xt, alpha):
        return _mix(self.static, z0, xt)

    def forward(self, xo, xe, mask, cl_ids):
        mf, cm, pm = self._masks(cl_ids, mask, xe.dtype)
        xt = v25._even_token_ctx(xe, mf, cm, pm)
        rw = self.moe.route(xe)
        routing = self.routing(xe, mask)
        cl_skip = self.cl_skip_gate(xt[:, :9]).tanh()
        alpha, pl_skip = self._static_gates(xt)

        def branch(odd):
            h = self.g2(self.g1(self.nm(torch.cat((odd, xe), dim=-1))))
            z0 = v25._hier_tristat_pool(h, mf, cm, pm, self.p_cl, self.p_pl, self.p_gl)
            z = self._static_context(z0, xt, alpha)
            clusters = z[:, :9] + cl_skip * z0[:, :9]
            pillars = z[:, 9:13]
            if pl_skip is not None:
                pillars = pillars + pl_skip * z0[:, 9:13]
            zb = torch.einsum('bkd,nk->bnd', clusters, cm)
            zp = torch.einsum('bpd,np->bnd', pillars, pm)
            zg = z[:, -1:].expand_as(h)
            latent = self._latent_context(h, mf, routing)
            gam, bet = self.film(torch.cat((zb, zp, zg, latent), dim=-1)).chunk(2, dim=-1)
            return self.heads.split_scores(self.moe.apply(self.fnm(h * (1 + gam.tanh()) + bet), rw, mf))

        return self.heads.sym_out(branch(xo), branch(-xo), xe)

    def _static_gates(self, xt):
        return None, None


class _LatentSkipEvenFactor(_EvenFactorClustSkip):
    def __init__(self, mo, me, d, nh, drop, ef, *, k, depth, temperature, static_depth=2):
        super().__init__(mo, me, d, nh, drop, ef, static_depth)
        self.latent = _FactorStream(k, depth, temperature, d, me, drop)
        self.lat_skip_gate = _even_gate(me, d, zero_init=True)

    def routing(self, xe, mask):
        route = self.latent.routing(xe, mask)
        return route, self.lat_skip_gate(route[-1]).tanh()

    def _latent_context(self, h, mf, routing):
        route, skip = routing
        return self.latent(h, mf, route, skip)


class Fam2_DualScaleEvenFactor_ClustSkip(_LatentSkipEvenFactor):
    """Use width 228 to keep the two static stacks within the family budget."""

    def __init__(self, mo=144, me=96, d=228, nh=4, drop=0.36, ef=320):
        super().__init__(mo, me, d, nh, drop, ef, k=12, depth=2, temperature=1.2, static_depth=0)
        self.mix_fast = _mix_blocks(2, 14, d, me, drop)
        self.mix_deep = _mix_blocks(4, 14, d, me, drop)
        self.reg_gate = _even_gate(me, d)
        self.pl_skip_gate = _even_gate(me, d, zero_init=True)

    def _static_gates(self, xt):
        return self.reg_gate(xt[:, -1]).sigmoid().unsqueeze(1), self.pl_skip_gate(xt[:, 9:13]).tanh()

    def _static_context(self, z0, xt, alpha):
        fast = _mix(self.mix_fast, z0, xt)
        deep = _mix(self.mix_deep, z0, xt)
        return alpha * deep + (1 - alpha) * fast


class Fam3_MultiResEvenFactor_ClustSkip(_EvenFactorClustSkip):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.36, ef=360):
        super().__init__(mo, me, d, nh, drop, ef)
        self.coarse = _FactorStream(8, 2, 1.5, d, me, drop)
        self.fine = _FactorStream(16, 2, 0.9, d, me, drop)
        self.res_gate = _even_gate(me, d)

    def routing(self, xe, mask):
        return self.coarse.routing(xe, mask), self.fine.routing(xe, mask), self.res_gate(xe).sigmoid()

    def _latent_context(self, h, mf, routing):
        coarse, fine, gate = routing
        return gate * self.fine(h, mf, fine) + (1 - gate) * self.coarse(h, mf, coarse)


class Fam4_WideEvenFactor3L_ClustSkip_IC14(_LatentSkipEvenFactor):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.34, ef=380):
        super().__init__(mo, me, d, nh, drop, ef, k=16, depth=3, temperature=1.1)


REGDROP = dict(v26.REGDROP)
FAMILIES = (
    (Fam1_EvenFactorAttn_ClustSkip_Disj8, SEEDS_V27_A, dict(REGDROP)),
    (Fam2_DualScaleEvenFactor_ClustSkip, SEEDS_V27_B, dict(REGDROP)),
    (Fam3_MultiResEvenFactor_ClustSkip, SEEDS_V27_A, dict(REGDROP, ic_w=0.16)),
    (Fam4_WideEvenFactor3L_ClustSkip_IC14, SEEDS_V27_B, dict(REGDROP, ic_w=0.14, weight_decay=3.5e-2, lr=7.5e-4)),
)
MODEL_REGISTRY = {factory.__name__: factory for factory, _, _ in FAMILIES}
_WORKER_CTX = {}


def compute_weights_v27(d, *scores, corr_lam=None, **options):
    if corr_lam != 'block_diag':
        return v26.compute_weights_v26(d, *scores, corr_lam=corr_lam, **options)
    return _compute_block_diag_weights(d, *scores, **options)


def _block_diag_corr(window, pillars, stress):
    sd = np.maximum(np.std(window, axis=0, ddof=1), 1e-6)
    z = np.nan_to_num((window - np.mean(window, axis=0)) / sd, nan=0.0)
    corr = np.nan_to_num((z.T @ z) / max(len(window) - 1, 1), nan=0.0)
    corr = np.where(pillars[:, None] == pillars[None, :], corr, 0.0)
    lam_eff = 0.90 - 0.22 * stress
    corr *= 1.0 - lam_eff
    np.fill_diagonal(corr, 1.0)
    return corr


def _compute_block_diag_weights(
    d, s_ts, s_xs, s_wc=None, *,
    w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, reb=5, tv=0.08, mg=2.2,
    beta_cap=None, pillar_adapt=False, cluster_adapt=False,
    pillar_net_adapt: bool = False, eb_hier_adapt=False, beta_proj="es_only", pillar_temp=1.35, cluster_temp=1.20, sy=2019,
):
    """V25 causal allocation loop specialized for intra-pillar correlation shrinkage."""
    dts, r1, vol, m, cid, clid = d['dates'], d['ret1'], d['vol_rp'], d['mask'], d['cls_ids'], d['cluster_ids']
    r1 = np.ascontiguousarray(r1)
    if beta_proj not in ('soft_multi', 'es_only'):
        raise ValueError(f'Unknown beta projection {beta_proj!r}')
    T, N = r1.shape
    sts, sxs = v25._ema(s_ts, ema), v25._ema(s_xs, ema)
    swc = v25._ema(s_wc if s_wc is not None else s_xs, ema)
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
                pw_ts = v25._eb_sharpe_budget(arr_p, 63., 1.25, .10, .45)
            elif cluster_adapt and not pillar_net_adapt:
                pw_ts = v25._sharpe_budget(arr_p, pillar_temp, 0.08, 0.48)
            else:
                pw_ts = v25._sharpe_budget(arr_p, 1.2, 0.10, 0.45)
        fw_fut = None
        if eb_hier_adapt and len(cl_hist) >= 126:
            fw_fut = v25._eb_sharpe_budget(np.asarray(cl_hist[-252:])[:, :6], 189., .90, .06, .30)
        elif cluster_adapt and not pillar_net_adapt and len(cl_hist) >= 126:
            arr_c = np.asarray(cl_hist[-252:])[:, :6]
            fw_fut = v25._sharpe_budget(arr_c, cluster_temp, 0.04, 0.36)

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
        w_ts = v25._norm_sleeve(w_ts, csh90, csh20, tv * min(1.0, float(np.abs(u_ts).sum()) / 0.45), mg, cap=0.05)

        vg = sxs[t, ix]; zg = (vg - float(np.mean(vg))) / max(float(np.std(vg)), 1e-6)
        ug = np.tanh(zg / 1.5); ug -= float(np.mean(ug))
        u_xs = np.zeros(N); gg = float(np.abs(ug).sum())
        if gg > 1e-8:
            u_xs[ix] = ug / gg
        w_xs = np.zeros(N); w_xs[ix] = u_xs[ix] / vol[t, ix]
        w_xs = v25._norm_sleeve(w_xs, csh90, csh20, tv, mg, cap=0.05)

        u_wc = np.zeros(N); act_p = [p for p in range(4) if (ok & (cid == p)).sum() >= 6]
        if act_p:
            sp_sum = max(float(sum(pw_ts[p] for p in act_p)), 1e-8)
            for p in act_p:
                pi = np.flatnonzero(ok & (cid == p)); vp = swc[t, pi]; zp = (vp - float(np.mean(vp))) / max(float(np.std(vp)), 1e-6)
                up = np.tanh(zp / 1.5); up -= float(np.mean(up)); gp = float(np.abs(up).sum())
                if gp > 1e-8:
                    u_wc[pi] = (up / gp) * (float(pw_ts[p]) / sp_sum if adapt else (1.0 / len(act_p)))
        w_wc = np.zeros(N); w_wc[ix] = u_wc[ix] / vol[t, ix]
        w_wc = v25._norm_sleeve(w_wc, csh90, csh20, tv, mg, cap=0.05)

        wr = w_ts_wt * w_ts + w_xs_wt * w_xs + w_wc_wt * w_wc
        ew20 = np.mean(cw20[:, ix], axis=1)
        ew90 = np.mean(cw90[:, ix], axis=1)
        v_rat = float(np.std(ew20, ddof=1)) / max(float(np.std(ew90, ddof=1)), 1e-6)
        stress = float(np.clip(max((v_rat - 1.10) / 0.50, (-dd - 0.03) / 0.06), 0.0, 1.0))
        c_sh = _block_diag_corr(cw90[:, ix], cid[ix], stress)
        u_dc = np.linalg.solve(c_sh, wr[ix] * vol[t, ix])
        wr_dc = np.zeros(N)
        wr_dc[ix] = u_dc / vol[t, ix]
        wr = wr_dc
        ev = v25._dual_vol(wr, csh90, csh20)
        etv = tv * max(0.55, 1.0 + 3.5 * (dd + 0.03)) if dd < -0.03 else tv
        wt = np.clip(wr * min(mg / max(float(np.abs(wr).sum()), 1e-6), etv / max(ev, 1e-4)), -0.055, 0.055)
        if beta_cap is not None and beta_proj == 'soft_multi':
            sl = slice(max(0, t-59), t+1)
            eq_m = ok & (np.isin(cid, [1, 2]) | (clid == 0))
            wt = v25._soft_beta_projection(wt, r1[sl], d['spy_r'][sl], es_idx, eq_m, vol[t], beta_cap, mg)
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


def sim_v27(d, *scores, sy=2019, vol_retarget=False, return_daily=False, return_weights=False, **options):
    weights = compute_weights_v27(d, *scores, sy=sy, **options)
    if vol_retarget:
        weights = v25.vol_retarget_weights(d, weights, sy=sy, tv=options.get('tv', .08), mg=options.get('mg', 2.2))
    result = eval_weight_matrix(d, weights, sy=sy, return_daily=return_daily)
    return (result, weights) if return_weights else result


def _worker_init(tensor_file_str: str, precision: str = 'fp32') -> None:
    torch.set_num_threads(2)
    d_light = torch.load(tensor_file_str, map_location='cpu', weights_only=False)
    _WORKER_CTX.clear()
    _WORKER_CTX.update(_build_ctx(d_light, precision=precision))


def _run_fold_seed_task(task: tuple):
    model_key, yr, si, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay = task
    factory = MODEL_REGISTRY[model_key]
    res = _fit_single_fold_seed(
        _WORKER_CTX, factory, yr, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w,
        sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w, weight_decay=weight_decay,
    )
    if res is None:
        return yr, si, None, None, None, None
    te, p_ts, p_xs, p_wc = res
    return yr, si, te, p_ts, p_xs, p_wc


def train_v27_gpu(
    name: str, factory, d: dict, yrs: list[int], *,
    seeds: tuple[int, ...] = SEEDS_V27_A, ckpt_dir: Path | None = None,
    epochs: int = 24, lr: float = 7.5e-4, bsz: int = 96,
    ema_alpha: float = 0.20, ema_klen: int = 20,
    ss_w: tuple[float, float] = (0.65, 0.35),
    wj_w: tuple[float, float, float] = (0.45, 0.45, 0.10),
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
    workers: int = 1, model_key: str | None = None, tensor_cache: Path | None = None, precision: str = 'fp32',
):
    signature = _training_signature(name, yrs, precision, epochs=epochs, lr=lr, bsz=bsz,
                                    ema_alpha=ema_alpha, ema_klen=ema_klen, ss_w=ss_w, wj_w=wj_w,
                                    sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w,
                                    weight_decay=weight_decay)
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
        chk = factory().to(device=dev, dtype=torch.float32).eval()
        n_params = sum(p.numel() for p in chk.parameters())
        xo_t = torch.randn(2, N, Xo.shape[-1], device=dev, dtype=torch.float32)
        xe_t = torch.randn(2, N, Xe.shape[-1], device=dev, dtype=torch.float32)
        mk_t = torch.ones(2, N, dtype=torch.bool, device=dev)
        mk_t[0, -5:] = False
        positive = chk(xo_t, xe_t, mk_t, cl_t)
        negative = chk(-xo_t, xe_t, mk_t, cl_t)
        err = torch.stack([(a + b).abs().amax() for a, b in zip(positive, negative)]).amax().item()
        if not err < 1e-5:
            raise ValueError(f'{name} OddSym failed: {err}')
        print(f'  [{name}] params={n_params:,} | OddSym err={err:.2e} | seeds={len(seeds)} | workers={workers} | amp={amp_dtype} | ic_w={ic_w} | pillar_w={pillar_w}', flush=True)
    del chk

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
                'cluster_ids': d['cluster_ids'], 'cls_ids': d['cls_ids'], 'cost_bps': d['cost_bps'],
            }
            tmp_tc = tcache.with_suffix('.pt.tmp')
            torch.save(d_light, tmp_tc)
            os.replace(tmp_tc, tcache)
        del ctx
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

        tasks = [
            (model_key, int(yr), si, int(sd), epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay)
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
                    sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w, weight_decay=weight_decay,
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
        _save_checkpoint(ckpt_p, (m_ts, m_xs, m_wc), meta)
    return m_ts, m_xs, m_wc, meta


def _training_signature(name, years, precision, *, epochs=24, lr=7.5e-4, bsz=96,
                        ema_alpha=0.20, ema_klen=20, ss_w=(0.65, 0.35),
                        wj_w=(0.45, 0.45, 0.10), sleeve_w=(0.25, 0.30, 0.15, 0.45),
                        mse_w=0.35, ic_w=0.0, pillar_w=0.0, weight_decay=3.0e-2):
    return dict(model=name, years=list(years), precision=precision, epochs=epochs, bsz=bsz, lr=lr,
                ema_alpha=ema_alpha, ema_klen=ema_klen, ss_w=list(ss_w), wj_w=list(wj_w),
                sleeve_w=list(sleeve_w), mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w,
                weight_decay=weight_decay)


def _sha_receipt(path, payload):
    digest = hashlib.sha256(payload).hexdigest()
    _atomic_write(path.with_suffix(path.suffix + '.sha256'), f'{digest}  {path.name}\n'.encode())
    return digest


def _save_checkpoint(path, scores, meta):
    with BytesIO() as tmp:
        np.savez_compressed(tmp, ts=scores[0], xs=scores[1], wc=scores[2],
                            meta=np.array(json.dumps(meta, allow_nan=False)))
        payload = tmp.getvalue()
    _atomic_write(path, payload)
    _sha_receipt(path, payload)


def _load_checkpoint(path, d, seeds):
    payload = path.read_bytes()
    receipt = path.with_suffix(path.suffix + '.sha256')
    expected = f'{hashlib.sha256(payload).hexdigest()}  {path.name}\n'
    if not receipt.is_file() or not hmac.compare_digest(receipt.read_bytes(), expected.encode()):
        raise ValueError(f'{path}: checkpoint SHA-256 mismatch or missing receipt')
    with np.load(BytesIO(payload), allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        scores = tuple(z[key] for key in ('ts', 'xs', 'wc'))
    if (meta['seed_list'] != list(seeds) or meta['data_sha256'] != _data_id(d)
            or meta['seeds'] != len(seeds)
            or f'{meta["training"]["model"]}_preds.npz' != path.name):
        raise ValueError(f'{path}: checkpoint identity mismatch')
    for score in scores:
        if score.shape != d['mask'].shape or not np.isfinite(score).any() or np.isinf(score).any():
            raise ValueError(f'{path}: invalid score matrix')
    return scores, meta


WARM_FAMILIES = {24: tuple(v24.MODEL_REGISTRY), 26: tuple(v26.MODEL_REGISTRY)}
EVEN_FACTOR_WARM = ('V26_Fam2', 'V26_Fam4')
WEIGHT_VARIANTS = {
    'EMA045': {},
    'PilNet': dict(pillar_net_adapt=True),
    'PilNet_BlockCorr': dict(pillar_net_adapt=True, corr_lam='block_adaptive'),
    'PilNet_BlockDiag': dict(pillar_net_adapt=True, corr_lam='block_diag'),
    'PilNet_SoftBeta14': dict(pillar_net_adapt=True, beta_proj='soft_multi', beta_cap=0.14),
    'ClustAdp': dict(cluster_adapt=True),
    'ClustBlockCorr': dict(cluster_adapt=True, corr_lam='block_adaptive'),
}
INDIVIDUAL = ('EMA045', 'PilNet', 'PilNet_BlockCorr', 'PilNet_BlockDiag', 'ClustBlockCorr')
PRIMARY = ('PilNet', 'PilNet_BlockCorr')
ENSEMBLE = tuple(WEIGHT_VARIANTS)
HYBRID = v26.HYBRID
META = v26.META


def _load_warm_predictions(root, shape):
    warm = {}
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
                    seeds = len(seed_list) if seed_list is not None else meta.get('seeds', 8)
                if not all(s.shape == shape and np.isfinite(s).any() and not np.isinf(s).any() for s in scores):
                    raise ValueError(f'incompatible score matrices, expected {shape}')
                if type(seeds) is not int or seeds < 1:
                    raise ValueError(f'invalid seed count {seeds!r}')
            except (OSError, ValueError, KeyError, TypeError, EOFError, v25.BadZipFile) as exc:
                print(f'  [CrossGen] Skipped {name}: {exc}', flush=True)
                continue
            warm[name] = (scores, seeds)
            print(f'  [CrossGen] Loaded {name} ({seeds} seeds) from {path}', flush=True)
    return warm


def _evaluate(d, checkpoints, warm):
    models = {'0_Struct_120_V27': sim_v27(d, d['struct_ts'], d['struct_xs'],
              w_ts_wt=.50, w_xs_wt=.50, w_wc_wt=0., ema=.07)}
    names = list(checkpoints)
    total_seeds = sum(meta['seeds'] for _, meta in checkpoints.values())
    prefix = f'WtEns_V27_{total_seeds}S'
    primaries = [f'{prefix}_{variant}' for variant in PRIMARY]
    daily = {}
    sums = {}
    meta_inputs = []

    def record(name, weights, audit):
        models[name] = eval_weight_matrix(d, weights)
        if audit:
            daily[name] = eval_weight_matrix(d, weights, return_daily=True)

    def add(scores, seeds, variants, totals, components, family=None):
        for variant in variants:
            w = compute_weights_v27(d, *scores, **WEIGHT_VARIANTS[variant])
            if variant in PRIMARY:
                components.append(w)
            if family is not None and variant in INDIVIDUAL:
                key = f'{family}_{variant}'
                record(key, w, audit=True)
                if variant not in ('EMA045', *PRIMARY):
                    models[key].pop('monthly_rets_1x')
            if variant not in totals:
                totals[variant] = np.zeros_like(w)
            totals[variant] += seeds * w

    def ensemble(label, seeds, variants, totals, components, audit=False):
        for variant in variants:
            record(f'{label}_{variant}', totals[variant] / seeds, audit)
        hybrid = (0.60 * totals['PilNet'] + 0.40 * totals['PilNet_BlockCorr']) / seeds
        record(f'{label}_{HYBRID}', hybrid, audit)
        _, weights = causal_meta_weight_blend(d, components, return_weights=True)
        record(f'{label}_{META}', weights, audit)

    for name, (scores, meta) in checkpoints.items():
        add(scores, meta['seeds'], ENSEMBLE, sums, meta_inputs, family=name)
    ensemble(prefix, total_seeds, ENSEMBLE, sums, meta_inputs, audit=True)
    for tag, key in zip(('PRIMARY_SR', 'PRIMARY_CALMAR'), primaries):
        models[key]['pre_registered_primary'] = tag

    if warm:
        all_sums = {variant: sums[variant].copy() for variant in INDIVIDUAL}
        all_inputs = list(meta_inputs)
        even_seeds = total_seeds
        for name, (scores, seeds) in warm.items():
            # Reuse each warm weight matrix for both pools.
            warm_sums, warm_inputs = {}, []
            add(scores, seeds, INDIVIDUAL, warm_sums, warm_inputs)
            for variant, weights in warm_sums.items():
                all_sums[variant] += weights
                if name in EVEN_FACTOR_WARM:
                    sums[variant] += weights
            all_inputs.extend(warm_inputs)
            if name in EVEN_FACTOR_WARM:
                even_seeds += seeds
                meta_inputs.extend(warm_inputs)
        all_seeds = total_seeds + sum(seeds for _, seeds in warm.values())
        ensemble(f'WtEns_AllWarm_{all_seeds}S', all_seeds, INDIVIDUAL, all_sums, all_inputs)
        if even_seeds > total_seeds:
            ensemble(f'WtEns_EvenFactorPool_{even_seeds}S', even_seeds, INDIVIDUAL, sums, meta_inputs)

    oos = d['dates'].year >= 2019
    return dict(models=models, pre_registered_primaries=primaries,
                dsr_method='Daily non-annualized SR, sample SD across registered V27 learned trials within each window, population skew and non-excess kurtosis; null for undefined estimates.',
                families={name: meta for name, (_, meta) in checkpoints.items()},
                total_params=sum(meta['params'] for _, meta in checkpoints.values()),
                crossgen_seed_counts={name: n for name, (_, n) in warm.items()},
                evidence_level='descriptive', dsr_evidence_level='statistical sensitivity analysis',
                dsr_trial_universe=list(daily),
                dsr_audit=v25._audit(daily, primaries, d['spy_r'][oos], np.asarray(d['dates'].year[oos])),
                inter_family_corr_ema045=v25._correlation(models, names, 'EMA045'),
                inter_family_corr_primary=v25._correlation(models, names, 'PilNet_BlockCorr'))


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'), default='fp32')
    parser.add_argument('--families', default='1,2,3,4')
    parser.add_argument('--out-dir', type=Path, default=Path('/content/multi_asset_v27'))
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
        d = load_u120_v27(cache)
    finally:
        os.close(fd)
    if not args.merge_only:
        with TemporaryDirectory(dir=out) as shard:
            for idx in map(int, ids):
                factory, seeds, options = FAMILIES[idx-1]
                train_v27_gpu(factory.__name__, factory, d, list(YEARS), seeds=seeds, ckpt_dir=out,
                              workers=args.workers or _auto_workers(), model_key=factory.__name__,
                              tensor_cache=Path(shard)/'tensors.pt', precision=args.precision, **options)
    if args.train_only:
        return
    checkpoints = {f.__name__: _load_checkpoint(out/f'{f.__name__}_preds.npz', d, seeds)
                   for f, seeds, _ in FAMILIES}
    for factory, _, options in FAMILIES:
        training = checkpoints[factory.__name__][1]['training']
        precision = training.get('precision')
        if precision not in ('fp32', 'fp16', 'bf16') or training != _training_signature(
                factory.__name__, YEARS, precision, **options):
            raise ValueError(f'{factory.__name__}: checkpoint differs from the registered training protocol')
    warm = _load_warm_predictions(args.warm_root, d['mask'].shape)
    result = _evaluate(d, checkpoints, warm)
    candidates = {name: model['cost1'] for name, model in result['models'].items()
                  if name != '0_Struct_120_V27'}
    precisions = {meta['training']['precision'] for _, meta in checkpoints.values()}
    result.update(
        elapsed_sec=round(time.perf_counter() - started, 2),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        precision=next(iter(precisions)) if len(precisions) == 1 else 'mixed',
        seeds_a=list(FAMILIES[0][1]), seeds_b=list(FAMILIES[1][1]),
        n_assets=len(d['symbols']), date_range=[str(day.date()) for day in d['dates'][[0, -1]]],
        class_counts={name: int((d['cls_ids'] == i).sum()) for i, name in enumerate(ASSET_CLASSES)},
        cluster_counts={name: int((d['cluster_ids'] == i).sum()) for i, name in enumerate(CLUSTER_NAMES)},
        crossgen_loaded=sorted(warm),
        best_model=max(candidates, key=lambda name: candidates[name]['sharpe']),
        best_calmar_model=max(candidates, key=lambda name: candidates[name]['calmar']),
    )
    v25._print_leaderboard(result)
    results = out/'results'
    results.mkdir(exist_ok=True)
    compact = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    _atomic_write(results/'unified_120_v27_results.json', json.dumps(result, indent=2, allow_nan=False).encode())
    _atomic_write(out/'v27_compact.json', compact)
    digest = _sha_receipt(out/'v27_compact.json', compact)
    print(f'COMPACT_LEN: {len(compact)} COMPACT_SHA256: {digest}', flush=True)


if __name__ == '__main__':
    main()
