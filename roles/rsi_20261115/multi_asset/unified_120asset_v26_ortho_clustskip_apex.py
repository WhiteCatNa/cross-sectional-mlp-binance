"""V26 (v0.42) pre-registered ClustSkip and EvenFactorAttn 2×2 walk-forward study.

The two objectives share architecture-specific seed lists, pairing the objective
comparison within each backbone. Primary SR uses PilNet and Calmar uses
PilNet_BlockCorr. No V26 empirical result is used to choose these variants.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from torch import nn

if __package__:
    from . import unified_120asset_v24_cluster_blockcorr_apex as v24
    from . import unified_120asset_v25_ortho_riskcost_apex as v25
else:  # Direct script entry point on Colab.
    import unified_120asset_v24_cluster_blockcorr_apex as v24
    import unified_120asset_v25_ortho_riskcost_apex as v25

ASSET_CLASSES = v24.ASSET_CLASSES
CLUSTER_NAMES = v24.CLUSTER_NAMES
PURGE = v24.PURGE
build_v26_tensors_from_ohlc = v24.build_v24_tensors_from_ohlc
causal_meta_weight_blend = v24.causal_meta_weight_blend
eval_weight_matrix = v25.eval_weight_matrix
_build_ctx = v24._build_ctx
_auto_workers = v24._auto_workers
_causal_ema_conv = v24._causal_ema_conv
_ss_pair = v25._ss_pair
_predict_chunk = v25._predict_chunk
_atomic_write = v25._atomic_write
_print_leaderboard = v25._print_leaderboard


def compute_weights_v26(d, *scores, **options):
    # Use identical reduction order for both column-major OHLC and row-major replay.
    panel = dict(d, ret1=np.ascontiguousarray(d['ret1']))
    return v25.compute_weights_v25(panel, *scores, **options)


def sim_v26(d, *scores, sy=2019, vol_retarget=False, return_daily=False, return_weights=False, **options):
    weights = compute_weights_v26(d, *scores, sy=sy, **options)
    if vol_retarget:
        weights = v25.vol_retarget_weights(d, weights, sy=sy, tv=options.get('tv', .08), mg=options.get('mg', 2.2))
    result = eval_weight_matrix(d, weights, sy=sy, return_daily=return_daily)
    return (result, weights) if return_weights else result


def load_u120_v26(cdir, fallback_caches=None):
    # An explicitly supplied complete cache takes precedence.
    if fallback_caches is None:
        fallback_caches = tuple(Path(f'/content/multi_asset_v{i}/cache') for i in range(25, 11, -1))
    return v24.load_u120_v24(cdir, fallback_caches=(cdir, *fallback_caches))


SEEDS_V26_A = (1717, 1818, 1919, 2020, 2121, 2222, 2323, 2424)
SEEDS_V26_B = (2525, 2626, 2727, 2828, 2929, 3030, 3131, 3232)


class Fam1_ClustSkip_IC18_RegDrop(v24.Fam4_TokRegDual_ClustSkip_IC12):
    def __init__(self, drop=0.36, **kwargs):
        super().__init__(drop=drop, **kwargs)


class Fam2_EvenFactorAttn_ClustSkip_IC18(v25.Fam3_EvenFactorAttn_HierMix):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.36, ef=420):
        super().__init__(mo, me, d, nh, drop, ef)
        self.cl_skip_gate = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, d))
        nn.init.zeros_(self.cl_skip_gate[-1].weight)
        nn.init.zeros_(self.cl_skip_gate[-1].bias)

    def forward(self, xo, xe, mask, cl_ids):
        mf, cm, pm = self._masks(cl_ids, mask, xe.dtype)
        xt = v25._even_token_ctx(xe, mf, cm, pm)
        rw = self.moe.route(xe)
        routing = self.routing(xe, mask)

        def branch(odd):
            h = self.g1(self.nm(torch.cat((odd, xe), dim=-1)))
            h, extra = self.encode(h, mf, routing)
            z0 = v25._hier_tristat_pool(h, mf, cm, pm, self.p_cl, self.p_pl, self.p_gl)
            z = z0
            for block in self.static:
                z = block(z, xt)
            clusters = z[:, :9] + self.cl_skip_gate(xt[:, :9]).tanh() * z0[:, :9]
            context = [torch.einsum('bkd,nk->bnd', clusters, cm),
                       torch.einsum('bkd,nk->bnd', z[:, 9:13], pm), z[:, -1:].expand_as(h)]
            gam, bet = self.film(torch.cat(context + extra, dim=-1)).chunk(2, dim=-1)
            return self.heads.split_scores(self.moe.apply(self.fnm(h * (1 + gam.tanh()) + bet), rw, mf))
        return self.heads.sym_out(branch(xo), branch(-xo), xe)


class Fam3_ClustSkip_PilBal_Reb5Match(Fam1_ClustSkip_IC18_RegDrop):
    """ClustSkip with pillar balancing and five-day rebalance matching."""


class Fam4_EvenFactorAttn_PilBal_Reb5Match(Fam2_EvenFactorAttn_ClustSkip_IC18):
    """EvenFactorAttn with pillar balancing and five-day rebalance matching."""


REGDROP = dict(ic_w=0.18, pillar_w=0., weight_decay=4e-2, lr=7e-4,
               ema_alpha=0.20, ema_klen=20, ss_w=(0.65, 0.35))
REBMATCH = dict(ic_w=0.16, pillar_w=0.10, weight_decay=4e-2, lr=7e-4,
                ema_alpha=0.14, ema_klen=25, ss_w=(0.50, 0.50))
FAMILIES = (
    (Fam1_ClustSkip_IC18_RegDrop, SEEDS_V26_A, REGDROP),
    (Fam2_EvenFactorAttn_ClustSkip_IC18, SEEDS_V26_B, REGDROP),
    (Fam3_ClustSkip_PilBal_Reb5Match, SEEDS_V26_A, REBMATCH),
    (Fam4_EvenFactorAttn_PilBal_Reb5Match, SEEDS_V26_B, REBMATCH),
)
MODEL_REGISTRY = {factory.__name__: factory for factory, _, _ in FAMILIES}
_WORKER_CTX = {}


def _risk_objective(w_sm, b, cost_t, ss_w):
    dw1 = w_sm.diff(dim=0).abs()
    pr1 = (w_sm[:-1] * b['rnr'][:-1]).sum(1) - (dw1 * (cost_t * 85.0)).sum(1)
    ss1 = _ss_pair(pr1)
    phases = []
    for off in range(min(5, len(w_sm) - 5)):
        held = w_sm[off:-5:5]
        dw5 = (w_sm[off+5::5] - held).abs()
        pr5 = (held * b['r5d'][off:-5:5]).sum(1) - (dw5 * (cost_t * 45.0)).sum(1)
        phases.append(_ss_pair(pr5))
    ss5 = torch.stack(phases).mean() if phases else ss1
    cvar = torch.topk(-pr1, max(4, int(0.10 * len(pr1)))).values.mean()
    return -(ss_w[0]*ss1 + ss_w[1]*ss5) + 6 * dw1.square().sum(1).mean() + 0.20*cvar


def _fit_single_fold_seed(
    ctx: dict, factory, yr: int, sd: int, epochs: int, lr: float, bsz: int,
    ema_alpha: float, ema_klen: int, ss_w: tuple[float, float], wj_w: tuple[float, float, float],
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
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
                return _risk_objective(_causal_ema_conv(w.float(), ema_alpha, ema_klen), b, ctx['cost_t'], ss_w)

        joint = net_ss(w_j)
        tot_loss = mse_w * mse + sum(weight * net_ss(w) for weight, w in zip(sleeve_w, (w_ts, w_xs, w_wc))) + sleeve_w[3] * joint + smooth
        if pillar_w > 0.0:
            p_losses = [net_ss(w_j * pm.unsqueeze(0).float()) for pm in p_masks]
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


def train_v26_gpu(
    name: str, factory, d: dict, yrs: list[int], *,
    seeds: tuple[int, ...] = SEEDS_V26_A, ckpt_dir: Path | None = None,
    epochs: int = 24, lr: float = 7.5e-4, bsz: int = 96,
    ema_alpha: float = 0.20, ema_klen: int = 20,
    ss_w: tuple[float, float] = (0.65, 0.35),
    wj_w: tuple[float, float, float] = (0.45, 0.45, 0.10),
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
    workers: int = 1, model_key: str | None = None, tensor_cache: Path | None = None, precision: str = 'fp32',
):
    signature = dict(model=name, years=list(yrs), precision=precision, epochs=epochs, bsz=bsz, lr=lr,
                     ema_alpha=ema_alpha, ema_klen=ema_klen, ss_w=list(ss_w), wj_w=list(wj_w),
                     sleeve_w=list(sleeve_w), mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w,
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
        with NamedTemporaryFile(dir=ckpt_dir, suffix='.npz', delete=False) as f:
            np.savez_compressed(f, ts=m_ts, xs=m_xs, wc=m_wc, meta=np.array(json.dumps(meta)))
        os.replace(f.name, ckpt_dir / f'{name}_preds.npz')
    return m_ts, m_xs, m_wc, meta


WARM_FAMILIES = {**v25.WARM_FAMILIES, 25: tuple(v25.MODEL_REGISTRY)}
WEIGHT_VARIANTS = {
    'EMA045': {},
    'PilNet': dict(pillar_net_adapt=True),
    'PilNet_BlockCorr': dict(pillar_net_adapt=True, corr_lam='block_adaptive'),
    'PilNet_SoftBeta14': dict(pillar_net_adapt=True, beta_proj='soft_multi', beta_cap=0.14),
    'ClustBlockCorr': dict(cluster_adapt=True, corr_lam='block_adaptive'),
}
INDIVIDUAL = ('EMA045', 'PilNet', 'PilNet_BlockCorr', 'PilNet_SoftBeta14')
PRIMARY = ('PilNet', 'PilNet_BlockCorr')
ENSEMBLE = (*PRIMARY, 'EMA045', 'PilNet_SoftBeta14', 'ClustBlockCorr')
HYBRID = 'Hyb6040_PilNet_BlkCorr'
META = 'CausalMeta_PilNetBlk'
YEARS = tuple(range(2019, 2027))


def _data_id(d):
    digest = hashlib.sha256(json.dumps(d['symbols']).encode())
    dates = d['dates'].as_unit('ns') if hasattr(d['dates'], 'as_unit') else d['dates']
    digest.update(np.asarray(dates.asi8, dtype='<i8').tobytes())
    for key, dtype in [('cls_ids', '<i8'), ('cluster_ids', '<i8'), ('cost_bps', '<f8'), ('mask', '?')]:
        digest.update(np.asarray(d[key], dtype=dtype).tobytes())
    for key in ('ret1', 'vol_rp', 'spy_r'):
        values = np.round(np.asarray(d[key], dtype='<f8'), 6)
        values[values == 0] = 0.0  # Canonicalize rounded negative zero.
        digest.update(values.tobytes())
    return digest.hexdigest()


def _load_checkpoint(path, d, seeds):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        scores = tuple(z[k] for k in ('ts', 'xs', 'wc'))
    if (meta['seed_list'] != list(seeds) or meta['data_sha256'] != _data_id(d)
            or meta['seeds'] != len(seeds)
            or meta['training']['model'] + '_preds.npz' != path.name):
        raise ValueError(f'{path}: checkpoint identity mismatch')
    for s in scores:
        if s.shape != d['mask'].shape or not np.isfinite(s).any() or np.isinf(s).any():
            raise ValueError(f'{path}: invalid score matrix')
    return scores, meta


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
            except (OSError, ValueError, KeyError, TypeError, EOFError, v25.BadZipFile) as exc:
                print(f'  [CrossGen] Skipped {name}: {exc}', flush=True)
                continue
            cross_map[name] = (scores, seed_count)
            print(f'  [CrossGen] Loaded {name} ({seed_count} seeds) from {path}', flush=True)
    return cross_map


def _evaluate(d, checkpoints, warm):
    models = {'0_Struct_120_V26': sim_v26(d, d['struct_ts'], d['struct_xs'],
              w_ts_wt=.50, w_xs_wt=.50, w_wc_wt=0., ema=.07)}
    names = list(checkpoints)
    total_seeds = sum(meta['seeds'] for _, meta in checkpoints.values())
    prefix = f'WtEns_V26_{total_seeds}S'
    primaries = [f'{prefix}_{v}' for v in PRIMARY]
    daily = {}
    def record(name, w):
        models[name] = eval_weight_matrix(d, w)
        daily[name] = eval_weight_matrix(d, w, return_daily=True)

    meta_inputs = []
    sums = {}
    for name, (scores, meta) in checkpoints.items():
        for variant in ENSEMBLE:
            w = compute_weights_v26(d, *scores, **WEIGHT_VARIANTS[variant])
            if variant in PRIMARY:
                meta_inputs.append(w)
            if variant in INDIVIDUAL:
                key = f'{name}_{variant}'
                record(key, w)
                if variant not in ('EMA045', 'PilNet_BlockCorr'):
                    models[key].pop('monthly_rets_1x')
            if variant not in sums:
                sums[variant] = np.zeros_like(w)
            sums[variant] += meta['seeds'] * w
    for variant in ENSEMBLE:
        record(f'{prefix}_{variant}', sums[variant]/total_seeds)
    record(f'{prefix}_{HYBRID}', (0.6*sums['PilNet'] + 0.4*sums['PilNet_BlockCorr'])/total_seeds)
    _, meta_weights = causal_meta_weight_blend(d, meta_inputs, return_weights=True)
    record(f'{prefix}_{META}', meta_weights)
    for tag, key in zip(('PRIMARY_SR', 'PRIMARY_CALMAR'), primaries):
        models[key]['pre_registered_primary'] = tag
    if warm:
        warm_seeds = total_seeds
        variants = INDIVIDUAL
        for scores, seeds in warm.values():
            warm_seeds += seeds
            for variant in variants:
                w = compute_weights_v26(d, *scores, **WEIGHT_VARIANTS[variant])
                sums[variant] += seeds * w
                if variant in PRIMARY:
                    meta_inputs.append(w)
        warm_prefix = f'WtEns_AllWarm_{warm_seeds}S'
        for variant in variants:
            models[f'{warm_prefix}_{variant}'] = eval_weight_matrix(d, sums[variant]/warm_seeds)
        models[f'{warm_prefix}_{HYBRID}'] = eval_weight_matrix(d, (0.6*sums['PilNet'] + 0.4*sums['PilNet_BlockCorr'])/warm_seeds)
        models[f'{warm_prefix}_{META}'] = causal_meta_weight_blend(d, meta_inputs)
    oos = d['dates'].year >= 2019
    return dict(models=models, pre_registered_primaries=primaries,
                dsr_method='Daily non-annualized SR, sample SD across registered V26 learned trials within each window, population skew and non-excess kurtosis; null for undefined estimates.',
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
    parser.add_argument('--out-dir', type=Path, default=Path('/content/multi_asset_v26'))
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
        d = load_u120_v26(cache)
    finally:
        os.close(fd)
    if not args.merge_only:
        with TemporaryDirectory(dir=out) as shard:
            for idx in map(int, ids):
                factory, seeds, options = FAMILIES[idx-1]
                train_v26_gpu(factory.__name__, factory, d, list(YEARS), seeds=seeds, ckpt_dir=out,
                              workers=args.workers or _auto_workers(), model_key=factory.__name__,
                              tensor_cache=Path(shard)/'tensors.pt', precision=args.precision, **options)
    if args.train_only:
        return
    checkpoints = {f.__name__: _load_checkpoint(out/f'{f.__name__}_preds.npz', d, seeds)
                   for f, seeds, _ in FAMILIES}
    for factory, _, options in FAMILIES:
        training = checkpoints[factory.__name__][1]['training']
        expected = dict(epochs=24, bsz=96, years=list(YEARS))
        expected.update(options)
        if any(training[key] != (list(value) if isinstance(value, tuple) else value)
               for key, value in expected.items()):
            raise ValueError(f'{factory.__name__}: checkpoint differs from the registered training protocol')
    warm = _load_warm_predictions(args.warm_root, d['mask'].shape)
    result = _evaluate(d, checkpoints, warm)
    candidates = {name: model['cost1'] for name, model in result['models'].items()
                  if name != '0_Struct_120_V26'}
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
    _atomic_write(results/'unified_120_v26_results.json', json.dumps(result, indent=2, allow_nan=False).encode())
    _atomic_write(out/'v26_compact.json', compact)
    digest = hashlib.sha256(compact).hexdigest()
    _atomic_write(out/'v26_compact.json.sha256', f'{digest}  v26_compact.json\n'.encode())
    print(f'COMPACT_LEN: {len(compact)} COMPACT_SHA256: {digest}', flush=True)


if __name__ == '__main__':
    main()
