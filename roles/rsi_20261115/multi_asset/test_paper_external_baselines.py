"""CPU engineering checks for the paper baselines using synthetic data."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats
import torch

from roles.rsi_20261115.multi_asset import paper_external_baselines as paper


@pytest.fixture(scope='module')
def panel():
    rng = np.random.default_rng(713)
    shape = (770, 36)
    clusters = np.arange(shape[1]) % 9
    pillars = np.maximum(clusters - 5, 0)
    xo = rng.normal(size=(*shape, 144)).astype(np.float32)
    xe = rng.normal(size=(*shape, 96)).astype(np.float32)
    spy = rng.normal(.0004, .008, shape[0])
    ret = .75 * spy[:, None] + rng.normal(0, .009, shape)
    data = dict(
        dates=pd.bdate_range('2017-01-02', periods=shape[0]),
        symbols=['ES=F', *(f'S{i}' for i in range(1, shape[1]))],
        cls_ids=pillars, cluster_ids=clusters, cost_bps=np.array([3., 5., 4., 8.])[pillars],
        ret1=ret, vol_rp=.012 + .001 * np.arange(shape[1])[None, :] * np.ones(shape),
        mask=np.ones(shape, dtype=bool), spy_r=spy, MS_odd=xo, MS_even=xe,
        r_next_risk=np.zeros(shape, dtype=np.float32), r_5d_risk=np.zeros(shape, dtype=np.float32),
    )
    for i, key in enumerate(paper.TARGETS):
        noise = rng.normal(size=(*shape, 4)).astype(np.float32)
        data[key] = (.7 * xo[..., i:i + 1] - .4 * xe[..., i:i + 1] + .3 * noise)
        data[key][-63:, :, -1] = np.nan
    data['mask'][:120] = False
    data['mask'][530:540, 0] = False
    return data


def test_splits_match_v26_cutoffs_and_label_boundaries():
    dates = pd.bdate_range('2014-12-03', '2026-12-02')
    years = np.asarray(dates.year)
    assert paper.PURGE == paper.v26.PURGE == 65 > max(paper.v24.HORIZONS)
    splits = list(paper.expanding_purged_splits(years))
    assert tuple(yr for yr, *_ in splits) == paper.YEARS
    for yr, train, validate, test in splits:
        first_test = int(np.flatnonzero(years == yr)[0])
        cut = first_test - 65
        val_len = min(180, max(90, int((cut - 120) * .18)))
        train_end = cut - val_len - 65
        np.testing.assert_array_equal(train, np.arange(120, train_end))
        np.testing.assert_array_equal(validate, np.arange(train_end + 65, cut))
        np.testing.assert_array_equal(test, np.flatnonzero(years == yr))
        assert train[-1] + 65 == validate[0] - 1
        assert validate[-1] + 65 == test[0] - 1
    assert not list(paper.expanding_purged_splits(np.r_[[2018] * 444, [2019] * 12]))
    assert len(list(paper.expanding_purged_splits(np.r_[[2018] * 445, [2019] * 12]))) == 1


def test_ledoit_wolf_identical_and_constant_returns():
    a = np.random.default_rng(12).normal(size=400)
    identical = paper.ledoit_wolf_sharpe_test(a, a)
    assert identical['delta_sr_ann'] == identical['z_stat'] == identical['se_daily'] == 0.
    assert identical['p_value'] == 1.
    degenerate = paper.ledoit_wolf_sharpe_test(np.full_like(a, .001), a)
    assert not degenerate['inference_defined']
    assert all(np.isfinite(value) for value in degenerate.values())


def test_ledoit_wolf_superiority_and_swap():
    rng = np.random.default_rng(853)
    a = .004 + rng.normal(0., .01, 1200)
    b = rng.normal(0., .01, 1200)
    forward = paper.ledoit_wolf_sharpe_test(a, b)
    reverse = paper.ledoit_wolf_sharpe_test(b, a)
    assert forward['delta_sr_ann'] > 0. and forward['p_value'] < .01
    assert forward['delta_sr_ann'] == pytest.approx(-reverse['delta_sr_ann'])
    assert forward['z_stat'] == pytest.approx(-reverse['z_stat'])
    assert forward['p_value'] == pytest.approx(reverse['p_value'])
    assert forward['lags'] == int(np.floor(4 * (len(a) / 100) ** (2 / 9)))


def _bartlett_kernel(size, lags):
    rows = np.arange(size)
    return np.maximum(1 - np.abs(rows[:, None] - rows) / (lags + 1), 0.)


def test_ledoit_wolf_matches_unscaled_four_moment_delta_method():
    rng = np.random.default_rng(30)
    a = .002 + .01 * signal.lfilter([1], [1, -.6], rng.normal(size=256))
    b = .001 + .35 * a + rng.normal(0, .014, len(a))
    lags = 5
    moments = np.column_stack((a, b, a * a, b * b))
    mu_a, mu_b, g_a, g_b = moments.mean(axis=0)
    vol_a, vol_b = a.std(), b.std()
    grad = np.array([g_a / vol_a ** 3, -g_b / vol_b ** 3,
                     -.5 * mu_a / vol_a ** 3, .5 * mu_b / vol_b ** 3])
    series = (moments - moments.mean(axis=0)) @ grad
    expected_se = np.sqrt(series @ _bartlett_kernel(len(a), lags) @ series) / len(a)
    actual = paper.ledoit_wolf_sharpe_test(a, b, lags=lags)
    assert actual['se_daily'] == pytest.approx(expected_se, rel=1e-12)
    assert actual['z_stat'] == pytest.approx((mu_a / vol_a - mu_b / vol_b) / expected_se)


def test_newey_west_recovers_alpha_beta_and_bartlett_sandwich():
    rng = np.random.default_rng(432)
    spy = rng.normal(.001, .012, 1000)
    resid = signal.lfilter([1], [1, -.55], rng.normal(0, .002, len(spy)))
    port = .0017 + 1.35 * spy + resid
    lags = 6
    result = paper.newey_west_alpha_test(port, spy, lags=lags)
    assert result['alpha_ann_pct'] == pytest.approx(.0017 * 25200, abs=5.)
    assert result['beta'] == pytest.approx(1.35, abs=.02)
    assert result['r2'] > .95 and result['p_alpha_nw'] < .01
    x = np.column_stack((np.ones(len(spy)), spy))
    coef = np.linalg.lstsq(x, port, rcond=None)[0]
    residual = port - x @ coef
    scores = x * residual[:, None]
    inv = np.linalg.inv(x.T @ x)
    covariance = inv @ scores.T @ _bartlett_kernel(len(x), lags) @ scores @ inv
    np.testing.assert_allclose(
        [result['t_alpha_nw'], result['t_beta_nw']], coef / np.sqrt(np.diag(covariance)), rtol=1e-12,
    )
    assert result['info_ratio_ann'] == pytest.approx(coef[0] / residual.std() * np.sqrt(252))
    assert result['p_alpha_nw'] == pytest.approx(2 * stats.t.sf(abs(result['t_alpha_nw']), len(spy) - 2))


def test_hac_degenerate_regression_and_pair_validation():
    y = np.linspace(-.01, .01, 100)
    result = paper.newey_west_alpha_test(y, np.ones_like(y))
    assert result['beta'] == 0. and not result['beta_identified']
    exact = paper.newey_west_alpha_test(.002 + 2 * y, y)
    assert not exact['inference_defined'] and exact['p_alpha_nw'] == 1.
    for test in (paper.ledoit_wolf_sharpe_test, paper.newey_west_alpha_test):
        with pytest.raises(ValueError, match='paired'):
            test(y[:-1], y)
        with pytest.raises(ValueError, match='finite'):
            test(y, np.full_like(y, np.nan))
        with pytest.raises(ValueError, match='lags'):
            test(y, y, lags=-1)


@pytest.mark.parametrize('risk_parity', [False, True])
def test_passive_causality_risk_constraints_and_rebalance(panel, risk_parity):
    cutoff = 620
    returns = panel['ret1'].copy()
    returns[cutoff:] *= -3.
    changed = dict(panel, ret1=returns)
    weights = paper.passive_weights(panel, risk_parity=risk_parity)
    other = paper.passive_weights(changed, risk_parity=risk_parity)
    np.testing.assert_array_equal(weights[:cutoff], other[:cutoff])
    assert np.any(weights[cutoff:] != other[cutoff:])
    assert weights.min() == 0. and weights.max() <= paper.ASSET_CAP
    assert np.max(weights.sum(axis=1)) <= paper.MAX_GROSS + 1e-12
    assert not weights[~panel['mask']].any()
    first = np.flatnonzero(panel['dates'].year == 2019)[0] - 1
    np.testing.assert_array_equal(weights[first:first + 5], np.tile(weights[first], (5, 1)))
    ret = panel['ret1']
    assert paper.v25._dual_vol(weights[first], paper._covariance(ret[first - 89:first + 1]),
                               paper._covariance(ret[first - 19:first + 1])) <= .08 + 1e-12


def test_all_momentum_overlays_are_prefix_causal(panel):
    cutoff = 610
    returns = panel['ret1'].copy()
    returns[cutoff:] = np.random.default_rng(776).normal(.006, .025, returns[cutoff:].shape)
    changed = dict(panel, ret1=returns)
    original = dict(paper._momentum_weights(panel))
    actual = dict(paper._momentum_weights(changed))
    assert set(original) == {
        *(f'{key}_{variant}' for key in (paper.TSMOM, paper.CSMOM) for variant in paper.MOM_VARIANTS),
        *(f'{paper.MOM_BLEND}_{variant}' for variant in ('EMA045', 'PilNet', 'ClustBlockDiag')),
    }
    for key, weights in original.items():
        np.testing.assert_array_equal(weights[:cutoff], actual[key][:cutoff])
        assert np.any(weights[cutoff:] != actual[key][cutoff:])
    t = 560
    ret = panel['ret1'][t - 251:t - 20]
    momentum = np.log(np.prod(1. + ret, axis=0))
    ts, xs, wc = paper.momentum_scores(panel)
    np.testing.assert_allclose(ts[t], momentum / panel['vol_rp'][t])
    np.testing.assert_allclose(xs[t].mean(), 0., atol=1e-12)
    for pillar in range(4):
        np.testing.assert_allclose(wc[t, panel['cls_ids'] == pillar].mean(), 0., atol=1e-12)


@pytest.mark.parametrize('name', [paper.RIDGE, paper.LIGHTGBM])
def test_tabular_oos_predictions_receipt_and_test_fold_isolation(panel, name, tmp_path):
    years = (2019,)
    seeds = (101,)
    learn = dict(years=years, seeds=seeds, n_jobs=1)
    scores, meta = paper.fit_tabular_baseline(panel, name, out_dir=tmp_path, **learn)
    mask = panel['dates'].year == 2019
    for score in scores:
        assert np.isfinite(score[mask]).all()
        assert np.isnan(score[~mask]).all()
        assert np.ptp(score[mask]) > 0.
    path = paper._score_checkpoint(tmp_path, name)
    receipt = path.with_suffix('.npz.sha256')
    assert receipt.read_text() == f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n'
    loaded, saved = paper.v27._load_checkpoint(path, panel, meta['seed_list'])
    for expected, actual in zip(scores, loaded):
        np.testing.assert_array_equal(actual, expected)
    assert saved['folds'] == meta['folds']
    assert saved['training']['horizon_weights'] == [.10, .25, .35, .30]

    # Change held-out labels and returns, and change only a suffix of held-out features.
    # Earlier test predictions still exercise the fitted preprocessing and model.
    changed = {**panel, **{key: panel[key].copy() for key in (*paper.TARGETS, 'ret1', 'MS_odd', 'MS_even')}}
    for key in (*paper.TARGETS, 'ret1'):
        changed[key][mask] *= -100.
    split = np.flatnonzero(mask)[len(np.flatnonzero(mask)) // 2]
    changed['MS_odd'][split:] *= -4.
    changed['MS_even'][split:] += 10.
    after, after_meta = paper.fit_tabular_baseline(changed, name, **learn)
    assert meta['folds'] == after_meta['folds']
    for before, perturb in zip(scores, after):
        np.testing.assert_array_equal(before[:split], perturb[:split])
        assert np.any(before[split:] != perturb[split:])


def test_unconstrained_neural_forward_backward_and_odd_error(panel):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(77)
        model = paper.UnconstrainedGRN_240d().float().eval()
        xo = torch.from_numpy(panel['MS_odd'][560:562])
        xe = torch.from_numpy(panel['MS_even'][560:562])
        mask, clusters = torch.from_numpy(panel['mask'][560:562]), torch.from_numpy(panel['cluster_ids'])
        pos = model(xo, xe, mask, clusters)
        with torch.no_grad():
            neg = model(-xo, xe, mask, clusters)
            odd_err = max((a + b).abs().max().item() for a, b in zip(pos, neg))
        assert odd_err > 1e-3
        assert all(p.shape == (2, 36, 4) and p.dtype == torch.float32 and p.isfinite().all() for p in pos)
        sum(p.square().mean() for p in pos).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert model.heads.hts[-1].bias.grad.abs().max() > 0.
    finally:
        torch.set_num_threads(previous)


def test_neural_uses_v26_regdrop_and_ensembles_seeds(panel, monkeypatch, tmp_path):
    calls = []

    def fit(ctx, factory, year, seed, **opts):
        assert factory is paper.UnconstrainedGRN_240d
        assert not ctx['use_amp']
        assert all(opts[key] == value for key, value in paper.v26.REGDROP.items())
        calls.append((year, seed))
        te = np.flatnonzero(ctx['dates_year'] == year)
        return te, *(np.full((len(te), ctx['m'].shape[1]), seed + i) for i in range(3))

    monkeypatch.setattr(paper.v26, '_fit_single_fold_seed', fit)
    scores, meta = paper.fit_neural_baseline(panel, tmp_path, years=(2019,), seeds=(101, 202))
    assert calls == [(2019, 101), (2019, 202)]
    assert meta['training']['precision'] == 'fp32'
    oos = panel['dates'].year == 2019
    for i, score in enumerate(scores):
        assert (score[oos] == 151.5 + i).all()
        assert np.isnan(score[~oos]).all()


def test_merge_only_builds_all_variants_and_paired_tables(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(paper, 'YEARS', (2019,))
    monkeypatch.setattr(paper, '_load_frozen_panel', lambda _: panel)

    def unexpected_training(*args, **kwargs):
        pytest.fail('merge-only attempted training')

    monkeypatch.setattr(paper, 'fit_neural_baseline', unexpected_training)
    monkeypatch.setattr(paper, 'fit_tabular_baseline', unexpected_training)
    oos = panel['dates'].year == 2019
    scores = tuple(np.where(oos[:, None], panel['MS_odd'][..., i], np.nan) for i in range(3))
    for name, seeds in ((paper.RIDGE, ()), (paper.LIGHTGBM, paper.LGB_SEEDS), (paper.NEURAL, paper.NEURAL_SEEDS)):
        settings = (dict(paper.NEURAL_OPTIONS, precision='fp32') if name == paper.NEURAL
                    else paper._tabular_settings(name, 1))
        meta = paper._training_metadata(panel, name, (2019,), seeds, **settings)
        paper._save_scores(tmp_path, panel, scores, meta)

    reference = 'WtEns_V28_32S_PilNet'
    monkeypatch.setattr(paper, '_reference_weights', lambda *args: {reference: paper.passive_weights(panel)})
    paper.main(['--merge-only', '--out-dir', str(tmp_path), '--compare-v28', str(tmp_path)])
    output = tmp_path / 'paper_external_baselines_results.json'
    result = json.loads(output.read_text())
    models = result['models']
    assert len(models) == 21
    assert set(result['pairwise_ledoit_wolf'][reference]) == set(models)
    assert set(result['pairwise_newey_west_ex_spy'][reference]) == set(models)
    assert result['pairwise_ledoit_wolf'][reference][paper.EQUAL_WEIGHT]['p_value'] == 1.
    assert result['protocol']['purge'] == 65
    for model in models.values():
        assert {'cost1', 'cost2', 'monthly_rets_1x', 'class_attr', 'cluster_attr',
                'yearly_sharpe', 'subwindows', 'newey_west_ex_spy'} <= model.keys()
    assert output.with_suffix('.json.sha256').read_text().startswith(hashlib.sha256(output.read_bytes()).hexdigest())
