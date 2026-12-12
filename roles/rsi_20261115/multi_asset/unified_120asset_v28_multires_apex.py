"""V28 (v0.46) registered MultiRes EvenFactor-ClustSkip study.

PilNet is the primary Sharpe variant and ClustBlockDiag is the primary Calmar
variant. All four families use V26's five-phase REGDROP on clean 240d inputs.
"""
import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

if __package__:
    from . import unified_120asset_v24_cluster_blockcorr_apex as v24
    from . import unified_120asset_v25_ortho_riskcost_apex as v25
    from . import unified_120asset_v26_ortho_clustskip_apex as v26
    from . import unified_120asset_v27_evenfactor_apex as v27
else:  # Direct script entry point on Colab.
    import unified_120asset_v24_cluster_blockcorr_apex as v24
    import unified_120asset_v25_ortho_riskcost_apex as v25
    import unified_120asset_v26_ortho_clustskip_apex as v26
    import unified_120asset_v27_evenfactor_apex as v27

ASSET_CLASSES = v24.ASSET_CLASSES
CLUSTER_NAMES = v24.CLUSTER_NAMES
PURGE = v27.PURGE
YEARS = tuple(range(2019, 2027))
build_v28_tensors_from_ohlc = v24.build_v24_tensors_from_ohlc
compute_weights_v28 = v27.compute_weights_v27
sim_v28 = v27.sim_v27
causal_meta_weight_blend = v24.causal_meta_weight_blend
eval_weight_matrix = v25.eval_weight_matrix
_build_ctx = v24._build_ctx
_auto_workers = v24._auto_workers
_atomic_write = v25._atomic_write
_risk_objective = v26._risk_objective
_fit_single_fold_seed = v26._fit_single_fold_seed
_data_id = v26._data_id
_sha_receipt = v27._sha_receipt
_save_checkpoint = v27._save_checkpoint
_load_checkpoint = v27._load_checkpoint

SEEDS_V28_A = (4949, 5050, 5151, 5252, 5353, 5454, 5555, 5656)
SEEDS_V28_B = (5757, 5858, 5959, 6060, 6161, 6262, 6363, 6464)


def load_u120_v28(cdir, fallback_caches=None):
    if fallback_caches is None:
        fallback_caches = tuple(Path(f'/content/multi_asset_v{i}/cache') for i in range(27, 11, -1))
    return v27.load_u120_v27(cdir, fallback_caches=fallback_caches)


class Fam1_MultiResEvenFactor_Disj8(v27.Fam3_MultiResEvenFactor_ClustSkip):
    """Replicate V27 Fam3 under V28's disjoint seeds."""


class Fam2_MultiResEvenFactor3L_ClustSkip(v27._EvenFactorClustSkip):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.36, ef=360):
        super().__init__(mo, me, d, nh, drop, ef)
        self.coarse = v27._FactorStream(8, 2, 1.5, d, me, drop)
        self.fine = v27._FactorStream(16, 3, 0.9, d, me, drop)
        self.fine_skip_gate = v27._even_gate(me, d, zero_init=True)
        self.res_gate = v27._even_gate(me, d)

    def routing(self, xe, mask):
        coarse = self.coarse.routing(xe, mask)
        fine = self.fine.routing(xe, mask)
        skip = self.fine_skip_gate(fine[-1]).tanh()
        return coarse, fine, skip, self.res_gate(xe).sigmoid()

    def _latent_context(self, h, mf, routing):
        coarse, fine, skip, gate = routing
        return gate * self.fine(h, mf, fine, skip=skip) + (1 - gate) * self.coarse(h, mf, coarse)


class Fam3_TriResEvenFactor_ClustSkip(v27._EvenFactorClustSkip):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.36, ef=360):
        super().__init__(mo, me, d, nh, drop, ef)
        self.macro = v27._FactorStream(4, 2, 1.8, d, me, drop)
        self.mid = v27._FactorStream(10, 2, 1.2, d, me, drop)
        self.fine = v27._FactorStream(20, 2, 0.8, d, me, drop)
        self.res_gate = nn.Sequential(nn.LayerNorm(me), nn.Linear(me, 64), nn.GELU(), nn.Linear(64, 3))
        self.fine_skip_gate = v27._even_gate(me, d, zero_init=True)

    def routing(self, xe, mask):
        macro = self.macro.routing(xe, mask)
        mid = self.mid.routing(xe, mask)
        fine = self.fine.routing(xe, mask)
        skip = self.fine_skip_gate(fine[-1]).tanh()
        return macro, mid, fine, skip, self.res_gate(xe).softmax(dim=-1)

    def _latent_context(self, h, mf, routing):
        macro, mid, fine, skip, gate = routing
        return (gate[..., 0:1] * self.macro(h, mf, macro)
                + gate[..., 1:2] * self.mid(h, mf, mid)
                + gate[..., 2:3] * self.fine(h, mf, fine, skip=skip))


class Fam4_MultiResEvenFactor_IC20_RegDrop(v27._EvenFactorClustSkip):
    def __init__(self, mo=144, me=96, d=240, nh=4, drop=0.38, ef=360):
        super().__init__(mo, me, d, nh, drop, ef)
        self.coarse = v27._FactorStream(8, 2, 1.4, d, me, drop)
        self.fine = v27._FactorStream(16, 2, 0.85, d, me, drop)
        self.res_gate = v27._even_gate(me, d)

    def routing(self, xe, mask):
        return self.coarse.routing(xe, mask), self.fine.routing(xe, mask), self.res_gate(xe).sigmoid()

    def _latent_context(self, h, mf, routing):
        coarse, fine, gate = routing
        return gate * self.fine(h, mf, fine) + (1 - gate) * self.coarse(h, mf, coarse)


REGDROP = dict(v26.REGDROP)
FAMILIES = (
    (Fam1_MultiResEvenFactor_Disj8, SEEDS_V28_A, dict(v27.FAMILIES[2][2])),
    (Fam2_MultiResEvenFactor3L_ClustSkip, SEEDS_V28_B, dict(REGDROP, ic_w=.15, weight_decay=.038, lr=.0007)),
    (Fam3_TriResEvenFactor_ClustSkip, SEEDS_V28_A, dict(REGDROP, ic_w=.16, weight_decay=.040, lr=.0007)),
    (Fam4_MultiResEvenFactor_IC20_RegDrop, SEEDS_V28_B, dict(REGDROP, ic_w=.20, weight_decay=.045, lr=.00068)),
)
MODEL_REGISTRY = {factory.__name__: factory for factory, _, _ in FAMILIES}
_WORKER_CTX = {}


def _training_signature(name, years, precision, **options):
    return dict(v27._training_signature(name, years, precision, **options), version='v28')


def _worker_init(tensor_file_str: str, precision: str, factory) -> None:
    torch.set_num_threads(2)
    d_light = torch.load(tensor_file_str, map_location='cpu', weights_only=False)
    _WORKER_CTX.clear()
    _WORKER_CTX.update(_build_ctx(d_light, precision=precision), factory=factory)


def _run_fold_seed_task(task: tuple):
    yr, si, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay = task
    factory = _WORKER_CTX['factory']
    res = _fit_single_fold_seed(
        _WORKER_CTX, factory, yr, sd, epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w,
        sleeve_w=sleeve_w, mse_w=mse_w, ic_w=ic_w, pillar_w=pillar_w, weight_decay=weight_decay,
    )
    if res is None:
        return yr, si, None, None, None, None
    te, p_ts, p_xs, p_wc = res
    return yr, si, te, p_ts, p_xs, p_wc


def train_v28_gpu(
    name: str, factory, d: dict, yrs: list[int], *,
    seeds: tuple[int, ...] = SEEDS_V28_A, ckpt_dir: Path | None = None,
    epochs: int = 24, lr: float = 7.5e-4, bsz: int = 96,
    ema_alpha: float = 0.20, ema_klen: int = 20,
    ss_w: tuple[float, float] = (0.65, 0.35),
    wj_w: tuple[float, float, float] = (0.45, 0.45, 0.10),
    sleeve_w: tuple[float, float, float, float] = (0.25, 0.30, 0.15, 0.45),
    mse_w: float = 0.35, ic_w: float = 0.0, pillar_w: float = 0.0, weight_decay: float = 3.0e-2,
    workers: int = 1, model_key: str | None = None, tensor_cache: Path | None = None, precision: str = 'fp32',
):
    if model_key is not None and MODEL_REGISTRY.get(model_key) is not factory:
        raise ValueError(f'{name}: model_key does not match factory')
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
        if err != 0.0:
            raise ValueError(f'{name} OddSym failed: {err}')
        print(f'  [{name}] params={n_params:,} | OddSym err={err:.2e} | seeds={len(seeds)} | workers={workers} | amp={amp_dtype} | ic_w={ic_w} | pillar_w={pillar_w}', flush=True)
    del chk

    if workers > 1:
        tcache = tensor_cache
        if tcache is None:
            raise ValueError('Parallel workers require a shard-private tensor_cache')
        tcache.parent.mkdir(parents=True, exist_ok=True)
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
            (int(yr), si, int(sd), epochs, lr, bsz, ema_alpha, ema_klen, ss_w, wj_w, sleeve_w, mse_w, ic_w, pillar_w, weight_decay)
            for yr in reversed(yrs)
            for si, sd in enumerate(seeds)
        ]
        done_per_yr = {int(yr): 0 for yr in yrs}
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context('spawn'),
            initializer=_worker_init, initargs=(str(tcache), precision, factory),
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


WARM_FAMILIES = {24: tuple(v24.MODEL_REGISTRY), 26: tuple(v26.MODEL_REGISTRY), 27: tuple(v27.MODEL_REGISTRY)}
WARM_POOLS = {
    'MultiResPool': ('V27_Fam3',),
    'CleanEvenFactorPool': ('V26_Fam2', 'V26_Fam4', 'V27_Fam1', 'V27_Fam3', 'V27_Fam4'),
    'AllWarm': tuple(f'V{version}_Fam{i}' for version, families in WARM_FAMILIES.items()
                     for i in range(1, len(families) + 1)),
}
WEIGHT_VARIANTS = {
    'EMA045': {},
    'PilNet': dict(pillar_net_adapt=True),
    'PilNet_BlockCorr': dict(pillar_net_adapt=True, corr_lam='block_adaptive'),
    'PilNet_BlockDiag': dict(pillar_net_adapt=True, corr_lam='block_diag'),
    'ClustAdp': dict(cluster_adapt=True),
    'ClustBlockCorr': dict(cluster_adapt=True, corr_lam='block_adaptive'),
    'ClustBlockDiag': dict(cluster_adapt=True, corr_lam='block_diag'),
    'EBHier_PilNet': dict(eb_hier_adapt=True),
    'EBHier_BlockDiag': dict(eb_hier_adapt=True, corr_lam='block_diag'),
}
PRIMARY = ('PilNet', 'ClustBlockDiag')
INDIVIDUAL = ('EMA045', 'PilNet', 'PilNet_BlockDiag', 'ClustBlockCorr', 'ClustBlockDiag',
              'EBHier_PilNet', 'EBHier_BlockDiag')
ENSEMBLE = tuple(WEIGHT_VARIANTS)
HYBRID = 'Hyb6040_PilNet_ClustBlkDiag'
META = 'CausalMeta_PilNet_ClustBlkDiag'
META_EB = 'CausalMeta_EBHier'
META_VARIANTS = {META: PRIMARY, META_EB: ('EBHier_PilNet', 'EBHier_BlockDiag')}


def _load_warm_predictions(warm_root, expected_shape, data_d):
    warm = {}
    for version, families in WARM_FAMILIES.items():
        for i, family in enumerate(families, 1):
            name = f'V{version}_Fam{i}'
            path = Path(warm_root) / f'multi_asset_v{version}' / f'{family}_preds.npz'
            if not path.is_file():
                continue
            try:
                if version == 27:
                    scores, meta = v27._load_checkpoint(path, data_d, v27.FAMILIES[i - 1][1])
                else:
                    with np.load(path, allow_pickle=False) as checkpoint:
                        scores = tuple(checkpoint[key] for key in ('ts', 'xs', 'wc'))
                        meta = json.loads(str(checkpoint['meta']))
                    if not isinstance(meta, dict):
                        raise ValueError('expected checkpoint metadata object')
                    if version == 26 and 'data_sha256' in meta and meta['data_sha256'] != _data_id(data_d):
                        raise ValueError('data identity mismatch')
                seed_list = meta.get('seed_list')
                seeds = len(seed_list) if seed_list is not None else meta.get('seeds', 8)
                if type(seeds) is not int or seeds < 1 or meta.get('seeds', seeds) != seeds:
                    raise ValueError(f'invalid seed count {seeds!r}')
                if not all(s.shape == expected_shape and np.isfinite(s).any() and not np.isinf(s).any()
                           for s in scores):
                    raise ValueError(f'incompatible score matrices, expected {expected_shape}')
            except (OSError, ValueError, KeyError, TypeError, EOFError, v25.BadZipFile) as exc:
                print(f'  [CrossGen] Skipped {name}: {exc}', flush=True)
                continue
            warm[name] = (scores, seeds)
            print(f'  [CrossGen] Loaded {name} ({seeds} seeds) from {path}', flush=True)
    return warm


def _evaluate(d, checkpoints, warm):
    models = {'0_Struct_120_V28': sim_v28(d, d['struct_ts'], d['struct_xs'],
              w_ts_wt=.50, w_xs_wt=.50, w_wc_wt=0., ema=.07)}
    names = list(checkpoints)
    total_seeds = sum(meta['seeds'] for _, meta in checkpoints.values())
    prefix = f'WtEns_V28_{total_seeds}S'
    primaries = [f'{prefix}_{variant}' for variant in PRIMARY]
    daily = {}

    def record(name, weights, audit):
        models[name] = eval_weight_matrix(d, weights)
        if audit:
            daily[name] = eval_weight_matrix(d, weights, return_daily=True)

    def family_weights(scores):
        return {variant: compute_weights_v28(d, *scores, **WEIGHT_VARIANTS[variant])
                for variant in ENSEMBLE}

    def ensemble(label, members, seeds, audit=False):
        means = {variant: sum(seed_count * weights[variant] for weights, seed_count in members) / seeds
                 for variant in ENSEMBLE}
        for variant, weights in means.items():
            record(f'{label}_{variant}', weights, audit)
        record(f'{label}_{HYBRID}', .60 * means['PilNet'] + .40 * means['ClustBlockDiag'], audit)
        for suffix, variants in META_VARIANTS.items():
            components = [weights[variant] for weights, _ in members for variant in variants]
            result, weights = causal_meta_weight_blend(d, components, return_weights=True)
            name = f'{label}_{suffix}'
            models[name] = result
            if audit:
                daily[name] = eval_weight_matrix(d, weights, return_daily=True)

    cold = []
    for name, (scores, meta) in checkpoints.items():
        weights = family_weights(scores)
        for variant in INDIVIDUAL:
            record(f'{name}_{variant}', weights[variant], audit=True)
        cold.append((weights, meta['seeds']))
    ensemble(prefix, cold, total_seeds, audit=True)
    for tag, key in zip(('PRIMARY_SR', 'PRIMARY_CALMAR'), primaries):
        models[key]['pre_registered_primary'] = tag

    warm_members = {name: (family_weights(scores), seeds) for name, (scores, seeds) in warm.items()}
    for pool, eligible in WARM_POOLS.items():
        selected = [warm_members[name] for name in eligible if name in warm_members]
        if selected:
            pool_seeds = total_seeds + sum(seeds for _, seeds in selected)
            ensemble(f'WtEns_{pool}_{pool_seeds}S', cold + selected, pool_seeds)

    oos = d['dates'].year >= 2019
    return dict(
        models=models, pre_registered_primaries=primaries,
        dsr_method='Daily non-annualized SR, sample SD across registered V28-only learned trials within each '
                   'window, population skew and non-excess kurtosis; null for undefined estimates.',
        families={name: meta for name, (_, meta) in checkpoints.items()},
        total_params=sum(meta['params'] for _, meta in checkpoints.values()),
        crossgen_seed_counts={name: seeds for name, (_, seeds) in warm.items()},
        evidence_level='descriptive', dsr_evidence_level='statistical sensitivity analysis',
        dsr_trial_universe=list(daily),
        dsr_audit=v25._audit(daily, primaries, d['spy_r'][oos], np.asarray(d['dates'].year[oos])),
        inter_family_corr_ema045=v25._correlation(models, names, 'EMA045'),
        inter_family_corr_primary=v25._correlation(models, names, 'ClustBlockDiag'),
    )


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'), default='fp32')
    parser.add_argument('--families', default='1,2,3,4')
    parser.add_argument('--out-dir', type=Path, default=Path('/content/multi_asset_v28'))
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
        d = load_u120_v28(cache)
    finally:
        os.close(fd)
    if not args.merge_only:
        with TemporaryDirectory(dir=out) as shard:
            for idx in map(int, ids):
                factory, seeds, options = FAMILIES[idx-1]
                train_v28_gpu(factory.__name__, factory, d, list(YEARS), seeds=seeds, ckpt_dir=out,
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
    warm = _load_warm_predictions(args.warm_root, d['mask'].shape, d)
    result = _evaluate(d, checkpoints, warm)
    candidates = {name: model['cost1'] for name, model in result['models'].items()
                  if name != '0_Struct_120_V28'}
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
    _atomic_write(results/'unified_120_v28_results.json', json.dumps(result, indent=2, allow_nan=False).encode())
    _atomic_write(out/'v28_compact.json', compact)
    digest = _sha_receipt(out/'v28_compact.json', compact)
    print(f'COMPACT_LEN: {len(compact)} COMPACT_SHA256: {digest}', flush=True)


if __name__ == '__main__':
    main()
