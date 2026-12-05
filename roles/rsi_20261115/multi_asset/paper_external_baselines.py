"""External paper benchmarks using the frozen V28 panel and portfolio accounting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import linalg, stats
import torch

if __package__:
    from . import unified_120asset_v24_cluster_blockcorr_apex as v24
    from . import unified_120asset_v25_ortho_riskcost_apex as v25
    from . import unified_120asset_v26_ortho_clustskip_apex as v26
    from . import unified_120asset_v27_evenfactor_apex as v27
    from . import unified_120asset_v28_multires_apex as v28
else:
    import unified_120asset_v24_cluster_blockcorr_apex as v24
    import unified_120asset_v25_ortho_riskcost_apex as v25
    import unified_120asset_v26_ortho_clustskip_apex as v26
    import unified_120asset_v27_evenfactor_apex as v27
    import unified_120asset_v28_multires_apex as v28


PURGE = 65
YEARS = tuple(range(2019, 2027))
DATE_RANGE = ('2014-12-03', '2026-12-02')
ANNUALIZATION = 252
REBALANCE, TARGET_VOL, MAX_GROSS, ASSET_CAP, DEADBAND = 5, .08, 2.2, .055, .005
EQUAL_WEIGHT = 'Ext1_EqualWeight_120'
RISK_PARITY = 'Ext2_RiskParity_120'
TSMOM = 'Ext3_TSMOM_MOP2012'
CSMOM = 'Ext4_CSMOM_AMP2013'
MOM_BLEND = 'Ext3b_TS_CS_MomBlend'
RIDGE = 'Ext5_Ridge_240d'
LIGHTGBM = 'Ext6_LightGBM_240d'
NEURAL = 'Ext7_UnconstrainedGRN_240d'
MOM_VARIANTS = ('EMA045', 'ClustBlockDiag')
LEARNED_VARIANTS = ('EMA045', 'PilNet', 'PilNet_BlockDiag', 'ClustBlockDiag')
TARGETS = ('Y_ts', 'Y_xs', 'Y_wc')
RIDGE_ALPHAS = (10., 100., 1000., 10000., 100000.)
LGB_SEEDS = (101, 202, 303)
NEURAL_SEEDS = v28.SEEDS_V28_A
LGB_OPTIONS = dict(
    objective='regression', n_estimators=400, learning_rate=.03, num_leaves=31,
    min_child_samples=200, subsample=.8, subsample_freq=1, colsample_bytree=.5,
    reg_lambda=10., n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1,
)
NEURAL_OPTIONS = dict(v26.REGDROP, epochs=24, bsz=96, wj_w=(.45, .45, .10),
                      sleeve_w=(.25, .30, .15, .45), mse_w=.35)


def _paired_returns(a, b, lags):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 3:
        raise ValueError('Expected paired 1-D returns with at least three observations')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Paired returns must be finite on every date')
    if lags is None:
        lags = int(4 * (len(a) / 100) ** (2 / 9))
    if not isinstance(lags, (int, np.integer)) or not 0 <= lags < len(a):
        raise ValueError('lags must be an integer in [0, T)')
    return a, b, int(lags)


def _bartlett_cross_products(values, lags):
    """Unnormalized Bartlett HAC cross-products of centered moments or OLS scores."""
    result = values.T @ values
    for lag in range(1, lags + 1):
        cross = values[lag:].T @ values[:-lag]
        result += (1 - lag / (lags + 1)) * (cross + cross.T)
    return result


def ledoit_wolf_sharpe_test(r_a: np.ndarray, r_b: np.ndarray, *, lags: int | None = None) -> dict:
    """Ledoit–Wolf (2008) asymptotic paired Sharpe test with Bartlett HAC."""
    a, b, lags = _paired_returns(r_a, r_b, lags)
    # Scale each margin for conditioning. Sharpe is invariant to positive scaling.
    volatility = np.array([a.std(), b.std()])
    valid = (volatility > 0) & np.array([np.ptp(a) > 0, np.ptp(b) > 0])
    ab = np.column_stack((a, b)) / np.where(valid, volatility, 1.)
    mu = ab.mean(axis=0)
    sr = np.where(valid, mu, 0.)
    delta = float(sr[0] - sr[1])
    se = z = 0.
    if valid.all() and not np.array_equal(a, b):
        moments = np.column_stack((ab, ab ** 2))
        # After scaling, each population SD is one. The gradient with respect
        # to (mu_a, mu_b, E[a^2], E[b^2]) retains the paired cross terms.
        gradient = np.array([1 + mu[0] ** 2, -1 - mu[1] ** 2, -.5 * mu[0], .5 * mu[1]])
        centered = moments - moments.mean(axis=0)
        cov = _bartlett_cross_products(centered, lags) / len(a) ** 2
        se = math.sqrt(max(float(gradient @ cov @ gradient), 0.))
        if se > 0.:
            z = delta / se
    return dict(delta_sr_ann=delta * math.sqrt(ANNUALIZATION), se_daily=se,
                z_stat=z, p_value=float(2 * stats.norm.sf(abs(z))), lags=lags,
                inference_defined=bool(valid.all() and (se > 0. or np.array_equal(a, b))))


def newey_west_alpha_test(r_port: np.ndarray, r_bench: np.ndarray, *, lags: int | None = None) -> dict:
    """OLS alpha with the Newey–West (1987) Bartlett sandwich covariance."""
    y, b, lags = _paired_returns(r_port, r_bench, lags)
    # Center/scale the benchmark for numerical stability, then transform both
    # coefficients and covariance back to the original intercept and slope.
    scale = b.std()
    if np.ptp(b) == 0.:
        design = np.ones((len(y), 1))
        transform = np.array([[1.], [0.]])
    else:
        design = np.column_stack((np.ones(len(y)), (b - b.mean()) / scale))
        transform = np.array([[1., -b.mean() / scale], [0., 1. / scale]])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    alpha, beta = transform @ coef
    resid = y - design @ coef
    bread = np.linalg.inv(design.T @ design)
    influence = (design * resid[:, None]) @ bread @ transform.T
    se = np.sqrt(np.maximum(np.diag(_bartlett_cross_products(influence, lags)), 0.))
    residual_sd = resid.std()
    has_residual_noise = residual_sd > 10 * np.finfo(float).eps * np.max(np.abs(y))
    t_alpha, t_beta = np.divide(
        (alpha, beta), se, out=np.zeros(2), where=(se > 0.) & has_residual_noise,
    )
    centered = y - y.mean()
    total_ss = centered @ centered
    return dict(
        alpha_ann_pct=float(alpha * ANNUALIZATION * 100), beta=float(beta),
        r2=float(1. - (resid @ resid) / total_ss) if np.ptp(y) > 0. else 0.,
        t_alpha_nw=float(t_alpha), p_alpha_nw=float(2 * stats.t.sf(abs(t_alpha), len(y) - design.shape[1])),
        t_beta_nw=float(t_beta),
        info_ratio_ann=float(alpha / residual_sd * math.sqrt(ANNUALIZATION)) if has_residual_noise else 0.,
        lags=lags, inference_defined=bool(se[0] > 0. and has_residual_noise),
        beta_identified=design.shape[1] == 2,
    )


def expanding_purged_splits(dates_year: np.ndarray, years=range(2019, 2027), purge: int = PURGE):
    """Yield V26 cutoffs with one full purge before validation and one before test."""
    dates_year = np.asarray(dates_year)
    if dates_year.ndim != 1 or np.any(dates_year[1:] < dates_year[:-1]):
        raise ValueError('Expected a chronological 1-D array of years')
    if not isinstance(purge, (int, np.integer)) or purge < 0:
        raise ValueError('purge must be a nonnegative integer')
    for yr in years:
        te = np.flatnonzero(dates_year == yr)
        if not len(te):
            continue
        cut = int(te[0]) - purge
        if cut < 380:
            continue
        vl = min(180, max(90, int((cut - 120) * .18)))
        tre = cut - vl - purge
        if tre >= 180:
            yield yr, np.arange(120, tre), np.arange(cut - vl, cut), te


def _covariance(window):
    cov = np.atleast_2d(np.cov(window, rowvar=False))
    return .65 * cov + .35 * np.diag(np.maximum(np.diag(cov), .005 ** 2))


def passive_weights(d, *, risk_parity=False, sy=2019):
    """Long-only, five-day targets with daily eligibility exits."""
    ret, vol, mask = d['ret1'], d['vol_rp'], d['mask']
    weights = np.zeros_like(ret, dtype=float)
    oos = np.flatnonzero(d['dates'].year >= sy)
    if not len(oos):
        return weights
    first = max(120, int(oos[0]) - 1)
    previous = np.zeros(ret.shape[1])
    for t in range(first, len(ret)):
        active = mask[t] & (vol[t] > 1e-5)
        if (t - first) % REBALANCE == 0 and active.any():
            raw = active.astype(float)
            if risk_parity:
                for pillar in range(4):
                    group = active & (d['cls_ids'] == pillar)
                    if group.any():
                        raw[group] = .25 / (group.sum() * vol[t, group])
            raw /= raw.sum()
            annual_vol = v25._dual_vol(raw, _covariance(ret[t - 89:t + 1]), _covariance(ret[t - 19:t + 1]))
            target = np.minimum(raw * min(MAX_GROSS, TARGET_VOL / annual_vol), ASSET_CAP)
            previous = np.where(np.abs(target - previous) >= DEADBAND, target, previous)
        previous = np.where(active, previous, 0.)
        gross = previous.sum()
        if gross > MAX_GROSS:
            previous *= MAX_GROSS / gross
        weights[t] = previous
    return weights


def _rank_z(values, active):
    ranked = stats.rankdata(values[active])
    out = np.zeros_like(values)
    if len(ranked) > 1 and ranked.std() > 0.:
        out[active] = (ranked - ranked.mean()) / ranked.std()
    return out


def momentum_scores(d):
    """Log return from close t-252 to close t-21, with daily cross-sectional ranks."""
    ret, vol = d['ret1'], d['vol_rp']
    ts, xs, wc = (np.full(ret.shape, np.nan) for _ in range(3))
    log_ret = np.log1p(ret)
    for t in range(252, len(ret)):
        momentum = log_ret[t - 251:t - 20].sum(axis=0)
        active = d['mask'][t] & (vol[t] > 1e-5)
        ts[t] = np.divide(momentum, vol[t], out=np.zeros_like(momentum), where=active)
        xs[t] = _rank_z(momentum, active)
        for pillar in range(4):
            group = d['cls_ids'] == pillar
            wc[t, group] = _rank_z(momentum[group], active[group])
    return ts, xs, wc


def _strategy_weights(d, scores, variant, mix):
    return v28.compute_weights_v28(
        d, *scores, w_ts_wt=mix[0], w_xs_wt=mix[1], w_wc_wt=mix[2],
        **v28.WEIGHT_VARIANTS[variant],
    )


def _momentum_weights(d):
    ts, xs, wc = momentum_scores(d)
    zero = np.where(np.isfinite(ts), 0., np.nan)
    for name, scores, mix, variants in (
        (TSMOM, (ts, zero, zero), (1., 0., 0.), MOM_VARIANTS),
        (CSMOM, (zero, xs, wc), (0., .8, .2), MOM_VARIANTS),
        (MOM_BLEND, (ts, xs, wc), (.45, .45, .10), ('EMA045', 'PilNet', 'ClustBlockDiag')),
    ):
        for variant in variants:
            yield f'{name}_{variant}', _strategy_weights(d, scores, variant, mix)


def _horizon_weights():
    # V24 stores these weights in _build_ctx in this checkout.
    weights = np.asarray(getattr(v24, 'HORIZON_WEIGHTS', (.10, .25, .35, .30)), dtype=np.float64)
    return weights / weights.sum()


def _features(d, rows):
    return np.concatenate((d['MS_odd'][rows], d['MS_even'][rows]), axis=-1)


def _daily_rank_ic(pred, ranked_targets, valid):
    pred_rank = stats.rankdata(np.where(valid, pred, np.nan), axis=1, nan_policy='omit')
    counts = valid.sum(axis=1, keepdims=True)
    pred_rank = np.where(valid, pred_rank - (counts + 1) / 2, 0.)
    denom = np.linalg.norm(pred_rank, axis=1) * np.linalg.norm(ranked_targets, axis=1)
    ok = (denom > 0.) & (counts[:, 0] >= 2)
    if not ok.any():
        return 0.
    return float(np.mean((pred_rank[ok] * ranked_targets[ok]).sum(axis=1) / denom[ok]))


def _ridge_head(x_tr, y_tr, x_va, y_va, valid_va, x_te):
    mean = x_tr.mean(axis=0, dtype=np.float64)
    scale = x_tr.std(axis=0, dtype=np.float64)
    scale[scale == 0.] = 1.
    train = (x_tr - mean) / scale
    validate = (x_va - mean) / scale
    intercept = y_tr.mean()
    gram, rhs = train.T @ train, train.T @ (y_tr - intercept)
    identity = np.eye(gram.shape[0])
    ranked = stats.rankdata(np.where(valid_va, y_va, np.nan), axis=1, nan_policy='omit')
    ranked = np.where(valid_va, ranked - (valid_va.sum(axis=1, keepdims=True) + 1) / 2, 0.)
    best_ic = -np.inf
    for alpha in RIDGE_ALPHAS:
        coeff = linalg.solve(gram + alpha * identity, rhs, assume_a='pos')
        ic = _daily_rank_ic(validate @ coeff + intercept, ranked, valid_va)
        if ic > best_ic:
            best_ic, best_alpha, best_coeff = ic, alpha, coeff
    return (x_te - mean) / scale @ best_coeff + intercept, best_alpha


def _lightgbm_head(x_tr, y_tr, x_va, y_va, x_te, seeds, n_jobs):
    import lightgbm as lgb

    total = np.zeros(len(x_te))
    iterations = []
    for seed in seeds:
        model = lgb.LGBMRegressor(**dict(LGB_OPTIONS, random_state=seed, n_jobs=n_jobs))
        model.fit(x_tr, y_tr, eval_X=x_va, eval_y=y_va, callbacks=[lgb.early_stopping(30, verbose=False)])
        iterations.append(model.best_iteration_)
        total += model.booster_.predict(x_te, num_iteration=model.best_iteration_, num_threads=n_jobs)
    return total / len(seeds), iterations


def _score_checkpoint(out_dir, name):
    return Path(out_dir) / f'{name}_preds.npz'


def _validate_oos_scores(scores, d, years):
    oos = np.isin(d['dates'].year, years)
    for score in scores:
        if not np.isfinite(score[oos]).all() or not np.isnan(score[~oos]).all():
            raise ValueError('Scores must be finite on every requested OOS row and NaN elsewhere')


def _training_metadata(d, name, years, seeds, **options):
    meta = dict(training=dict(model=name, years=list(years), purge=PURGE, **options),
                data_sha256=v26._data_id(d), seed_list=list(seeds), seeds=len(seeds))
    if 'cache_sha256' in d:
        meta['cache_sha256'] = d['cache_sha256']
    return meta


def _save_scores(out_dir, d, scores, meta):
    path = _score_checkpoint(out_dir, meta['training']['model'])
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_oos_scores(scores, d, meta['training']['years'])
    v27._save_checkpoint(path, scores, meta)


def _tabular_settings(name, n_jobs):
    settings = dict(horizon_weights=_horizon_weights().tolist())
    if name == RIDGE:
        return dict(settings, alphas=list(RIDGE_ALPHAS), validation='mean daily Spearman IC')
    return dict(settings, options=dict(LGB_OPTIONS, n_jobs=n_jobs), early_stopping_rounds=30)


def fit_tabular_baseline(d, name, *, years=YEARS, seeds=LGB_SEEDS, n_jobs=1, out_dir=None):
    """Fit three horizon-weighted regressors per eligible V26 fold."""
    if name not in (RIDGE, LIGHTGBM):
        raise ValueError(f'Unknown tabular baseline {name!r}')
    years = tuple(int(yr) for yr in years)
    seeds = () if name == RIDGE else tuple(seeds)
    if name == LIGHTGBM and (not seeds or len(set(seeds)) != len(seeds)):
        raise ValueError('LightGBM requires at least one distinct seed')
    shape = d['mask'].shape
    if d['MS_odd'].shape != (*shape, 144) or d['MS_even'].shape != (*shape, 96):
        raise ValueError('Expected aligned 144 odd and 96 even features')
    scores = tuple(np.full(shape, np.nan) for _ in TARGETS)
    horizon_weights = _horizon_weights()
    meta = _training_metadata(d, name, years, seeds, **_tabular_settings(name, n_jobs))
    meta['folds'] = {}
    for yr, tr, va, te in expanding_purged_splits(d['dates'].year, years):
        x_tr, x_va, x_te = (_features(d, rows) for rows in (tr, va, te))
        flat_te = x_te.reshape(-1, x_te.shape[-1])
        selected = {}
        for key, score in zip(TARGETS, scores):
            y_tr, y_va = (d[key][rows] @ horizon_weights for rows in (tr, va))
            train = d['mask'][tr] & np.isfinite(y_tr)
            validate = d['mask'][va] & np.isfinite(y_va)
            if not (train.any() and validate.any()):
                raise ValueError(f'{yr} {key}: no finite training or validation targets')
            if name == RIDGE:
                pred, detail = _ridge_head(x_tr[train], y_tr[train], x_va, y_va, validate, flat_te)
            else:
                pred, detail = _lightgbm_head(x_tr[train], y_tr[train], x_va[validate],
                                              y_va[validate], flat_te, seeds, n_jobs)
            score[te] = pred.reshape(len(te), shape[1])
            selected[key] = detail
        meta['folds'][str(yr)] = selected
        print(f'  [{name}] fold={yr} te={len(te)} done', flush=True)
    if not meta['folds']:
        raise ValueError('No eligible expanding fold')
    _validate_oos_scores(scores, d, years)
    if out_dir is not None:
        _save_scores(out_dir, d, scores, meta)
    return scores, meta


class UnconstrainedGRN_240d(v26.Fam1_ClustSkip_IC18_RegDrop):
    """V26 ClustSkip backbone with direct, biased horizon heads."""

    def __init__(self):
        super().__init__()
        del self.heads.cg  # The even gate belongs to the symmetric output projection.

    def forward(self, xo, xe, mask, cl_ids):
        rw = self.moe.route(xe)
        mf, cm, pm = self._masks(cl_ids, mask, xe.dtype)
        tokens = v24._even_token_ctx(xe, mf, cm, pm)
        alpha = torch.sigmoid(self.reg_gate(tokens[:, -1])).unsqueeze(1)
        return self._core(torch.cat((xo, xe), dim=-1), mask, cl_ids, rw, tokens, alpha)


_NEURAL_CTX = None
_NEURAL_KEYS = ('mask', 'MS_odd', 'MS_even', *TARGETS, 'r_next_risk', 'r_5d_risk',
                'cluster_ids', 'cls_ids', 'cost_bps')


def _fp32_context(d):
    ctx = v26._build_ctx(d, precision='fp32')
    if ctx['dev'].type == 'cuda':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return ctx


def _neural_worker_init(tensor_file):
    global _NEURAL_CTX
    torch.set_num_threads(2)
    _NEURAL_CTX = _fp32_context(torch.load(tensor_file, map_location='cpu', weights_only=False))


def _neural_fold(task, ctx=None):
    year, test_rows, seeds = task
    ctx = _NEURAL_CTX if ctx is None else ctx
    total = np.zeros((3, len(test_rows), ctx['m'].shape[1]))
    for seed in seeds:
        result = v26._fit_single_fold_seed(ctx, UnconstrainedGRN_240d, year, seed, **NEURAL_OPTIONS)
        if result is None or not np.array_equal(result[0], test_rows):
            raise ValueError(f'{year} seed {seed}: V26 fold did not return the expected test rows')
        total += np.stack(result[1:])
    return test_rows, total / len(seeds)


def fit_neural_baseline(d, out_dir, *, years=YEARS, seeds=NEURAL_SEEDS, workers=1):
    """Train the unconstrained ablation with V26's unchanged REGDROP objective."""
    years, seeds = tuple(int(yr) for yr in years), tuple(seeds)
    if workers < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected positive worker count and distinct neural seeds')
    dates_year = np.asarray(d['dates'].year)
    tasks = [(yr, te, seeds) for yr, _, _, te in expanding_purged_splits(dates_year, years)]
    if [task[0] for task in tasks] != list(years) or not tasks:
        raise ValueError('Missing eligible V26 folds for neural training')
    scores = tuple(np.full(d['mask'].shape, np.nan) for _ in TARGETS)
    data = dict({key: d[key] for key in _NEURAL_KEYS}, dates_year=dates_year)

    def store(results):
        for rows, predictions in results:
            for score, pred in zip(scores, predictions):
                score[rows] = pred

    if workers == 1:
        old_precision = torch.get_float32_matmul_precision()
        old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            ctx = _fp32_context(data)
            store(_neural_fold(task, ctx) for task in tasks)
        finally:
            torch.set_float32_matmul_precision(old_precision)
            torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_dir) as tmp:
            path = Path(tmp) / 'tensors.pt'
            torch.save(data, path)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                     initializer=_neural_worker_init, initargs=(path,)) as pool:
                store(pool.map(_neural_fold, tasks))

    meta = _training_metadata(d, NEURAL, years, seeds, precision='fp32', **NEURAL_OPTIONS)
    meta['params'] = sum(param.numel() for param in UnconstrainedGRN_240d().parameters())
    _save_scores(out_dir, d, scores, meta)
    return scores, meta


def _load_scores(out_dir, d, name, seeds):
    path = _score_checkpoint(out_dir, name)
    scores, meta = v27._load_checkpoint(path, d, seeds)
    settings = dict(NEURAL_OPTIONS, precision='fp32') if name == NEURAL else _tabular_settings(name, 1)
    expected = _training_metadata(d, name, YEARS, seeds, **settings)['training']
    if (meta['training'] != json.loads(json.dumps(expected))
            or meta.get('cache_sha256') != d.get('cache_sha256')):
        raise ValueError(f'{path}: checkpoint protocol or cache identity mismatch')
    _validate_oos_scores(scores, d, YEARS)
    return scores, meta


def _reference_weights(d, root, module, version):
    """Rebuild the two pre-registered cold ensemble primaries from verified scores."""
    totals = {variant: np.zeros(d['mask'].shape) for variant in module.PRIMARY}
    total_seeds = 0
    for factory, seeds, options in module.FAMILIES:
        name = factory.__name__
        path = _score_checkpoint(root, name)
        scores, meta = module._load_checkpoint(path, d, seeds)
        training = meta['training']
        precision = training.get('precision')
        if precision not in ('fp32', 'fp16', 'bf16') or training != module._training_signature(
            name, YEARS, precision, **options
        ):
            raise ValueError(f'{path}: reference training protocol mismatch')
        _validate_oos_scores(scores, d, YEARS)
        n_seeds = len(seeds)
        total_seeds += n_seeds
        compute = v28.compute_weights_v28 if version == 28 else v27.compute_weights_v27
        for variant, total in totals.items():
            total += n_seeds * compute(d, *scores, **module.WEIGHT_VARIANTS[variant])
    return {f'WtEns_V{version}_{total_seeds}S_{variant}': total / total_seeds
            for variant, total in totals.items()}


def _evaluate(d, learned, references):
    models, daily, reference_alpha = {}, {}, {}
    spy = d['spy_r'][d['dates'].year >= YEARS[0]]

    def record(name, weights):
        metrics = v25.eval_weight_matrix(d, weights)
        daily[name] = v25.eval_weight_matrix(d, weights, return_daily=True)
        metrics['newey_west_ex_spy'] = newey_west_alpha_test(daily[name], spy)
        metrics['yearly_sharpe'] = metrics['cost1']['yearly_sharpe']
        metrics['subwindows'] = metrics['cost1']['subwindows']
        models[name] = metrics

    record(EQUAL_WEIGHT, passive_weights(d))
    record(RISK_PARITY, passive_weights(d, risk_parity=True))
    for name, weights in _momentum_weights(d):
        record(name, weights)
    for name, (scores, _) in learned.items():
        for variant in LEARNED_VARIANTS:
            record(f'{name}_{variant}', _strategy_weights(d, scores, variant, (.45, .45, .10)))

    pairwise, pairwise_alpha = {}, {}
    for name, weights in references.items():
        reference_returns = v25.eval_weight_matrix(d, weights, return_daily=True)
        reference_alpha[name] = newey_west_alpha_test(reference_returns, spy)
        pairwise[name] = {baseline: ledoit_wolf_sharpe_test(reference_returns, returns)
                          for baseline, returns in daily.items()}
        pairwise_alpha[name] = {baseline: newey_west_alpha_test(reference_returns - returns, spy)
                                for baseline, returns in daily.items()}
    costs = [float(d['cost_bps'][d['cls_ids'] == pillar][0]) for pillar in range(4)]
    return dict(
        models=models, pairwise_ledoit_wolf=pairwise,
        pairwise_newey_west_ex_spy=pairwise_alpha,
        newey_west_ex_spy_references=reference_alpha,
        training={name: meta for name, (_, meta) in learned.items()},
        protocol=dict(
            purge=PURGE, years=list(YEARS), n_assets=len(d['symbols']), date_range=list(DATE_RANGE),
            data_sha256=v26._data_id(d), cache_sha256=d.get('cache_sha256'), evidence_level='descriptive',
            n_pillars=4, n_clusters=9, cost_bps=costs, cost_multipliers=[1, 2],
            hac_evidence_level='statistical', hac_cost_multiplier=1,
            pairwise_direction='reference minus external baseline',
        ),
    )


def _load_frozen_panel(cache_dir):
    paths = [cache_dir / f'u120_{suffix}.csv' for suffix in ('c', 'h', 'l', 'spy')]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Frozen V28 cache files required: ' + ', '.join(missing))
    cache_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    d = v28.load_u120_v28(cache_dir, fallback_caches=())
    dates = d['dates']
    if (d['mask'].shape[1] != 120 or tuple(str(x.date()) for x in dates[[0, -1]]) != DATE_RANGE
            or not dates.is_monotonic_increasing or not dates.is_unique
            or set(d['cls_ids']) != set(range(4)) or set(d['cluster_ids']) != set(range(9))
            or not np.array_equal(d['cost_bps'], np.array([3., 5., 4., 8.])[d['cls_ids']])
            or tuple(yr for yr, *_ in expanding_purged_splits(dates.year)) != YEARS):
        raise ValueError('Cache does not match the registered 120-asset V28 panel')
    d['cache_sha256'] = cache_hashes
    return d


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('/content/multi_asset_v28/cache'))
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/paper_baselines')
    parser.add_argument('--compare-v27', type=Path)
    parser.add_argument('--compare-v28', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--include-neural', action='store_true')
    mode.add_argument('--neural-only', action='store_true')
    mode.add_argument('--merge-only', action='store_true')
    parser.add_argument('--workers', type=int, default=1, help='Spawned neural fold workers')
    parser.add_argument('--precision', choices=('fp32',), default='fp32')
    parser.add_argument('--lgb-seeds', type=int, choices=range(1, len(LGB_SEEDS) + 1), default=len(LGB_SEEDS))
    parser.add_argument('--neural-seeds', type=int, choices=range(1, len(NEURAL_SEEDS) + 1),
                        default=len(NEURAL_SEEDS))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.neural_only and (args.compare_v27 or args.compare_v28):
        parser.error('Provide reference checkpoints during evaluation or --merge-only')
    d = _load_frozen_panel(args.cache_dir)
    out = args.out_dir
    lgb_seeds, neural_seeds = LGB_SEEDS[:args.lgb_seeds], NEURAL_SEEDS[:args.neural_seeds]
    if args.neural_only or args.include_neural:
        fit_neural_baseline(d, out, seeds=neural_seeds, workers=args.workers)
    if args.neural_only:
        return
    if not args.merge_only:
        fit_tabular_baseline(d, RIDGE, out_dir=out)
        fit_tabular_baseline(d, LIGHTGBM, seeds=lgb_seeds, out_dir=out)
    learned = {
        RIDGE: _load_scores(out, d, RIDGE, ()),
        LIGHTGBM: _load_scores(out, d, LIGHTGBM, lgb_seeds),
    }
    if args.include_neural or (args.merge_only and _score_checkpoint(out, NEURAL).is_file()):
        learned[NEURAL] = _load_scores(out, d, NEURAL, neural_seeds)
    references = {}
    for root, module, version in ((args.compare_v27, v27, 27), (args.compare_v28, v28, 28)):
        if root is not None:
            references.update(_reference_weights(d, root, module, version))
    result = _evaluate(d, learned, references)
    path = out / 'paper_external_baselines_results.json'
    payload = json.dumps(result, indent=2, allow_nan=False).encode()
    v25._atomic_write(path, payload)
    v27._sha_receipt(path, payload)


if __name__ == '__main__':
    main()
