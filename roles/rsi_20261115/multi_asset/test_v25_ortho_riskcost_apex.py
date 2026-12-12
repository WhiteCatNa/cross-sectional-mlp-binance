"""Standalone V25 verification. No downloaded data or writes to the research tree."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm

from roles.rsi_20261115.multi_asset import unified_120asset_v24_cluster_blockcorr_apex as ref
from roles.rsi_20261115.multi_asset import unified_120asset_v25_ortho_riskcost_apex as v

CACHE = Path('/Users/jiangzhiwei/.gemini/antigravity/brain/9cff7981-919b-416e-a290-6e395de91f2b/scratch/u120_cache')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def ohlc(t=660, n=30):
    rng = np.random.default_rng(713)
    clusters = np.arange(n) % 9
    symbols = [f'S{i}' for i in range(n)]
    symbols[0], symbols[4] = 'ES=F', 'ZN=F'
    pillars = np.maximum(clusters-5, 0)
    dates = pd.bdate_range('2017-01-02', periods=t)
    common = rng.normal(0, .01, t)
    close = pd.DataFrame(100*np.exp(np.cumsum(common[:, None] + rng.normal(0, .008, (t,n)), axis=0)),
                         index=dates, columns=symbols)
    return (close, close * 1.01, close * .99, pd.Series(100*np.exp(common.cumsum()), index=dates),
            symbols, pillars, clusters, np.choose(pillars, [3., 5., 4., 8.]))


@pytest.fixture(scope='module')
def synthetic():
    return v.build_v25_tensors_from_ohlc(*ohlc())


def test_feature_contract_and_future_perturbation(synthetic):
    args = ohlc()
    d = synthetic
    old = ref.build_v24_tensors_from_ohlc(*args)
    for key, width, old_width in [('MS_odd', 44, 36), ('MS_even', 28, 24)]:
        a = d[key].reshape(660, 30, 4, width)
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a[..., :old_width], old[key].reshape(660, 30, 4, old_width))
    for key in ['mask', 'struct_ts', 'struct_xs', 'Y_ts', 'Y_xs', 'Y_wc', 'r_next_risk', 'r_5d_risk']:
        np.testing.assert_array_equal(d[key], old[key])
    cr = np.clip(args[-1][None, :]*1e-4 / np.maximum(d['vol_rp'], .005), 0, .25).astype('f')
    np.testing.assert_array_equal(d['cost_risk'], cr)
    spy = d['spy_r']
    vol = pd.Series(spy).rolling(60, min_periods=20).std().fillna(.02).clip(lower=.005)
    target = np.r_[np.clip(spy[1:] / vol.values[:-1], -5, 5), 0].astype('f')
    np.testing.assert_array_equal(d['spy_next_risk'], target)
    cut = 348
    for frame in args[:4]:
        frame.iloc[cut+1:] *= 1.13
    changed = v.build_v25_tensors_from_ohlc(*args)
    for key in ['MS_odd', 'MS_even', 'cost_risk', 'mask', 'macro_er']:
        np.testing.assert_array_equal(changed[key][:cut+1], d[key][:cut+1])
    assert changed['spy_next_risk'][cut] != target[cut]


def test_new_ranks_and_absent_benchmarks():
    rank = pd.DataFrame([[1., 2., 2., np.nan], [np.nan, 0., np.nan, np.nan]])
    np.testing.assert_array_equal(v._odd_rank(-rank), -v._odd_rank(rank))
    args = list(ohlc(200))
    args[4] = [f'S{i}' for i in range(30)]
    for frame in args[:3]:
        frame.columns = args[4]
    d = v.build_v25_tensors_from_ohlc(*args)
    assert not d['MS_even'][:, :, 25].any()
    assert np.abs(d['MS_odd'][-1, :, 40]).max() > 0


@pytest.mark.parametrize('factory,expected', list(zip(v.MODEL_REGISTRY.values(), [4220671, 4166789, 4136503, 4220671])))
@torch.no_grad()
def test_default_model_odd_symmetry(factory, expected):
    torch.manual_seed(410)
    mod = factory().eval()
    xo, xe = torch.randn(6, 13, 176), torch.randn(6, 13, 112)
    mask = torch.rand(6, 13) > .20
    mask[2] = False
    cl = torch.arange(13) % 9
    pos, neg = mod(xo, xe, mask, cl), mod(-xo, xe, mask, cl)
    assert all(a.shape == (6, 13, 4) for a in pos)
    err = max((a+b).abs().max().item() for a, b in zip(pos, neg))
    count = sum(p.numel() for p in mod.parameters())
    print(f'{factory.__name__} params={count:,} odd_error={err:.2e}')
    assert count == expected and err == 0.
    assert any(torch.count_nonzero(a) for a in pos)


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
@torch.no_grad()
def test_cpu_bfloat16_autocast(factory):
    model = factory(d=32, ef=32).eval()
    xo, xe = torch.randn(6, 13, 176), torch.randn(6, 13, 112)
    mask = torch.rand(6, 13) > .2
    mask[2] = False
    with torch.autocast('cpu', dtype=torch.bfloat16):
        outputs = model(xo, xe, mask, torch.arange(13) % 9)
    assert all(torch.isfinite(out).all() for out in outputs)


def test_hedged_momentum_survives_market_holiday():
    args = ohlc(t=180)
    for frame in args[:3]:
        frame.iloc[165, 1] = np.nan
    d = v.build_v25_tensors_from_ohlc(*args)
    r = args[0].pct_change(fill_method=None).clip(-.30, .30)
    es, asset = r.iloc[:, 0], r.iloc[:, 1]
    beta = asset.rolling(60, min_periods=20).cov(es) / es.rolling(60, min_periods=20).var()
    residual = asset - beta.shift(1).clip(-2, 3).fillna(0) * es
    for col, win in [(40, 21), (41, 63)]:
        for end in (25, 175):
            history = residual.iloc[:end + 1]
            expected = np.tanh(history.tail(win).sum() / (2 * math.sqrt(win) * history.tail(60).std()))
            assert abs(expected) > 1e-5
            assert d['MS_odd'][end, 1, col] == pytest.approx(expected, abs=1e-6)


@torch.no_grad()
def test_tcn_prefix_and_future():
    torch.manual_seed(913)
    m = v.Fam2_CausalTCN_MacroMix(d=32, ef=32).eval()
    ctx = dict(Xo=torch.randn(53, 9, 176), Xe=torch.randn(53, 9, 112), m=torch.rand(53, 9)>.1,
               dev='cpu', cl_t=torch.arange(9))
    def predict():
        batches = [v._predict_chunk(m, ctx, np.arange(i, min(i+7, 53))) for i in range(8, 53, 7)]
        return [torch.cat(items) for items in zip(*batches)]
    full = m(ctx['Xo'], ctx['Xe'], ctx['m'], ctx['cl_t'])
    chunks = predict()
    for a, b in zip(chunks, full):
        torch.testing.assert_close(a, b[8:], rtol=1e-5, atol=1e-6)
    ctx['Xo'][26:] *= -3
    ctx['Xe'][26:] += 3
    ctx['m'][26:] = False
    for a, b in zip(chunks, predict()):
        assert torch.equal(a[:18], b[:18])
        assert not torch.equal(a[18:], b[18:])


def test_exact_risk_loss_and_gradients():
    torch.manual_seed(112)
    w = torch.randn(40, 6, requires_grad=True)
    b = dict(cr=torch.rand_like(w)*.04, rnr=torch.randn_like(w), r5d=torch.randn_like(w))
    loss, pr = v._risk_objective(w, b, 1.15, (.5, .5))
    net = (w[:-1]*b['rnr'][:-1]).sum(1) - ((w[1:]-w[:-1]).abs()*(b['cr'][:-1]*1.15)).sum(1)
    torch.testing.assert_close(pr, net)
    phases = []
    for k in range(5):
        i = torch.arange(k, len(w)-5, 5)
        phases.append(v._ss_pair((w[i]*b['r5d'][i] - (w[i+5]-w[i]).abs()*b['cr'][i]*(1.15/math.sqrt(5))).sum(1)))
    expected = 6*w.diff(dim=0).square().sum(1).mean() + .2*(-net).topk(4).values.mean() - .5*(v._ss_pair(net)+sum(phases)/5)
    torch.testing.assert_close(loss, expected)
    sp = torch.linspace(-2, 2, len(pr))
    assert v._beta_loss(sp, sp, .8, .6) > v._beta_loss(-sp, sp, .8, .6)
    (loss + v._beta_loss(pr, sp, .8, .6)).backward()
    assert torch.isfinite(w.grad).all()


def test_eb_shrinkage_bounds_and_net_attribution(synthetic, monkeypatch):
    rng = np.random.default_rng(214)
    hist = rng.normal(0, .01, (170, 6)) + np.arange(6)*.00008
    low = v._eb_sharpe_budget(hist, 63, .9, .06, .30)
    high = v._eb_sharpe_budget(hist, 189, .9, .06, .30)
    assert low.std() > high.std()
    assert high.sum() == pytest.approx(1) and .06 <= high.min() <= high.max() <= .30
    d = dict(synthetic, cost_bps=np.full(30, 40.))
    captured = {}
    original = v._eb_sharpe_budget
    def budget(history, kappa, *args):
        captured.setdefault(kappa, np.copy(history))
        return original(history, kappa, *args)
    monkeypatch.setattr(v, '_eb_sharpe_budget', budget)
    wh = v.compute_weights_v25(d, d['struct_ts'], d['struct_xs'], sy=2018, eb_hier_adapt=True)
    first = np.flatnonzero(d['dates'].year >= 2018)[0]
    for kappa, groups in [(63., d['cls_ids']), (189., d['cluster_ids'])]:
        history = captured[kappa]
        rows = np.arange(first, first+len(history))
        held = wh[rows-1]
        costs = np.abs(held - wh[rows-2]) * .004
        assert costs.sum() > 0
        net = held*d['ret1'][rows]-costs
        for j in range(history.shape[1]):
            np.testing.assert_allclose(history[:,j], net[:,groups==j].sum(1), atol=1e-14)


def test_pilnet_net_attribution_and_equal_cluster_budgets(synthetic, monkeypatch):
    d = dict(synthetic, cost_bps=np.linspace(10., 40., 30))
    args = d, d['struct_ts'], d['struct_xs']
    histories = []
    budget = v._sharpe_budget

    def pillar_budget(history, temperature, lower, upper):
        assert history.shape[1] == 4
        assert (temperature, lower, upper) == (1.2, 0.10, 0.45)
        histories.append(history.copy())
        return budget(history, temperature, lower, upper)

    monkeypatch.setattr(v, '_sharpe_budget', pillar_budget)
    _, weights = v.sim_v25(*args, sy=2018, pillar_net_adapt=True, return_weights=True)
    first = np.flatnonzero(d['dates'].year >= 2018)[0]
    history = histories[0]
    rows = np.arange(first, first + len(history))
    held = weights[rows - 1]
    costs = np.abs(held - weights[rows - 2]) * (d['cost_bps'] * 1e-4)
    assert costs.sum() > 0
    net = held * d['ret1'][rows] - costs
    expected = np.column_stack([net[:, d['cls_ids'] == j].sum(axis=1) for j in range(4)])
    np.testing.assert_allclose(history, expected, atol=1e-14)
    np.testing.assert_array_equal(weights, v.compute_weights_v25(
        *args, sy=2018, pillar_net_adapt=True, cluster_adapt=True))
    zero_cost = dict(d, cost_bps=np.zeros_like(d['cost_bps']))
    args = zero_cost, *args[1:]
    # The legacy pillar-only allocator splits the futures pillar equally across active clusters.
    np.testing.assert_allclose(v.compute_weights_v25(*args, sy=2018, pillar_net_adapt=True),
                               v.compute_weights_v25(*args, sy=2018, pillar_adapt=True), atol=1e-12)


def test_block_mp_pd_and_beta_projection():
    rng = np.random.default_rng(41)
    b = rng.normal(0, .01, 25)
    window = b[:, None] + rng.normal(0, .0005, (25, 60))
    window[:, -1] = 0
    corr = v._block_mp_corr(window, np.arange(60)%4, 1.)
    np.testing.assert_allclose(corr, corr.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(corr), 1., atol=1e-14)
    assert np.linalg.eigvalsh(corr).min() >= .25
    w = np.full(60, .03)
    mask = np.arange(60) < 45
    soft = v._soft_beta_projection(w, window, b, 0, mask, window.std(0), .12, 2.)
    beta = (window-window.mean(0)).T @ (b-b.mean()) / ((b-b.mean())@(b-b.mean()))
    legacy = w.copy()
    legacy[0] = -.055
    assert abs(soft @ beta)-.12 < .3*(abs(legacy @ beta)-.12)
    assert abs(soft).max() <= .055 and abs(soft).sum() <= 2.


@pytest.mark.parametrize('mode', ['PilNet', 'PilNet_SoftBeta14', 'PilNet_BlockMP_SoftBeta12', 'EBHier', 'EBHier_BlockMP', 'EBHier_SoftBeta12', 'EBHier_BlockMP_SoftBeta12'])
def test_portfolio_prefix(synthetic, mode):
    d = synthetic
    kw = dict(sy=2018, **v.WEIGHT_VARIANTS[mode])
    args = [d['struct_ts'], d['struct_xs']]
    w = v.compute_weights_v25(d, *args, **kw)
    changed = dict(d)
    cut = 520
    for key in ('ret1', 'spy_r'):
        changed[key] = d[key].copy()
        changed[key][cut+1:] *= -2
    new = [s.copy() for s in args]
    for s in new:
        s[cut+1:] *= -1
    w2 = v.compute_weights_v25(changed, *new, **kw)
    np.testing.assert_array_equal(w[:cut+1], w2[:cut+1])
    assert np.max(abs(w[cut+1:]-w2[cut+1:])) > .001
    assert np.abs(w).sum(1).max() <= 2.2+1e-12 and np.abs(w).max() <= .055


@pytest.mark.skipif(not CACHE.is_dir(), reason='Real U120 OHLC cache unavailable')
def test_real_cache():
    d = v.load_u120_v25(CACHE, fallback_caches=())
    for key, width in [('MS_odd', 176), ('MS_even', 112)]:
        assert d[key].shape == (3017, 120, width)
        assert np.isfinite(d[key]).all()
    for mode in v.WEIGHT_VARIANTS.values():
        res = v.sim_v25(d, d['struct_ts'], d['struct_xs'], **mode)
        assert res['monthly_rets_1x']
        assert np.isfinite(res['cost1']['sharpe'])


def test_dsr_reference():
    r = np.array([-.01, .005, .016, -.007, .01, .008, -.02, .015]*9)
    sr = r.mean()/r.std(ddof=1)
    z = (r-r.mean())/r.std()
    err = np.sqrt((1-np.mean(z**3)*sr+(np.mean(z**4)-1)*sr**2/4)/(len(r)-1))
    audit = v._dsr(r, .037)
    for n in (50,150,300):
        g = np.euler_gamma
        threshold = .037*((1-g)*norm.ppf(1-1/n)+g*norm.ppf(1-1/(n*np.e)))
        assert audit['n_eff'][str(n)]['dsr'] == pytest.approx(norm.cdf((sr-threshold)/err), abs=1e-14)


def test_training_shards_and_merge(tmp_path, monkeypatch, synthetic, capsys):
    # Keep actual folds, objectives, architectures, NPZ IO and CLI. Scale only model widths and compute.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(v, 'load_u120_v25', lambda path: synthetic)
    families = []
    for cls, seeds, options in v.FAMILIES:
        def factory(cls=cls):
            return cls(d=16, ef=20)
        factory.__name__ = cls.__name__
        families.append((factory, seeds[:1], dict(options, epochs=1, bsz=32)))
    monkeypatch.setattr(v, 'FAMILIES', families)
    monkeypatch.setattr(v, 'YEARS', (2019,))
    common = ['--workers','1','--out-dir',str(tmp_path),'--warm-root',str(tmp_path)]
    for shard, n in [('1,2', 2), ('3,4', 4)]:
        v.main(common + ['--train-only', '--families', shard])
        assert len(list(tmp_path.glob('*_preds.npz'))) == n
        assert not (tmp_path/'v25_compact.json').exists()
    files = list(tmp_path.glob('*_preds.npz'))
    checksums = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    monkeypatch.setattr(v, 'train_v25_gpu', lambda *a, **kw: pytest.fail('merge invoked training'))
    v.main(common + ['--merge-only'])
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in checksums.items())
    compact = (tmp_path/'v25_compact.json').read_bytes()
    receipt = (tmp_path/'v25_compact.json.sha256').read_text().split()[0]
    assert hashlib.sha256(compact).hexdigest() == receipt
    report = json.loads(compact)
    assert report['elapsed_sec'] > 0 and report['gpu'] == 'CPU' and report['precision'] == 'fp32'
    assert report['seeds_base'] == list(v.SEEDS_BASE[:1])
    assert report['seeds_disjoint'] == list(v.SEEDS_DISJ_8[:1])
    assert report['crossgen_loaded'] == []
    for key, names, ids in [('class_counts', v.ASSET_CLASSES, 'cls_ids'),
                            ('cluster_counts', v.CLUSTER_NAMES, 'cluster_ids')]:
        assert report[key] == dict(zip(names, np.bincount(synthetic[ids])))
    candidates = set(report['models']) - {'0_Struct_120_V25'}
    for key, metric in [('best_model', 'sharpe'), ('best_calmar_model', 'calmar')]:
        assert report[key] in candidates
        assert report['models'][report[key]]['cost1'][metric] == max(
            report['models'][name]['cost1'][metric] for name in candidates)
    stdout = capsys.readouterr().out
    for label in ('SR 1x', 'SR 2x', 'aSR', 'Calmar', 'MDD', '2019_2021=', 'PRIMARY_SR',
                  'PRIMARY_CALMAR', 'inter_family_corr_primary mean off-diag', 'DSR@150'):
        assert label in stdout
    assert len(report['models']) == 25
    assert report == json.loads((tmp_path/'results/unified_120_v25_results.json').read_bytes())
    for key in ('inter_family_corr_primary','inter_family_corr_ema045'):
        c = np.array(report[key]['matrix'])
        assert c.shape == (4,4)
        np.testing.assert_allclose(c.diagonal(), 1)
        assert report[key]['mean_offdiag_corr'] == pytest.approx(c[np.triu_indices(4,1)].mean())
    assert report['pre_registered_primaries'] == ['WtEns_V25_4S_PilNet', 'WtEns_V25_4S_PilNet_SoftBeta14']
    for name, tag in zip(report['pre_registered_primaries'], ('PRIMARY_SR', 'PRIMARY_CALMAR')):
        assert report['models'][name]['pre_registered_primary'] == tag
        assert name.startswith('WtEns_V25_4S_') and report['models'][name]['pre_registered_primary']
        audit = report['dsr_audit'][name]
        assert set(audit) == {'full','2019_2022','2023_2026','2025_2026'}
        assert audit['2025_2026']['total'] is None
        for field in ('total','ex_spy'):
            assert set(audit['full'][field]['n_eff']) == {'50','150','300'}


def test_new_features_against_independent_formulas(synthetic):
    close, high, low, _, _, _, cl, cost = ohlc()
    r = close.pct_change().clip(-.30, .30)
    v20 = r.rolling(20, min_periods=10).std().clip(lower=1e-4)
    v60 = r.rolling(60, min_periods=20).std().clip(lower=1e-4)
    vrp = (v20+v60)/2
    log = np.log(close)
    es = r['ES=F']
    beta = r.rolling(60, min_periods=20).cov(es).div(es.rolling(60, min_periods=20).var(), axis=0)
    resid = r-beta.shift(1).clip(-2., 3.).fillna(0).mul(es, axis=0)
    iv = resid.rolling(60, min_periods=20).std().clip(lower=1e-4)
    odd = [-np.tanh(r/v20/2), np.tanh(log.diff(2)/vrp/math.sqrt(2)/2)]
    for win, mp in [(21,10), (63,20)]:
        up = r.clip(lower=0).pow(2).rolling(win, min_periods=mp).mean()
        dn = r.clip(upper=0).pow(2).rolling(win, min_periods=mp).mean()
        odd.append((up-dn)/(up+dn+1e-8))
    for win in (21,63):
        odd.append(np.tanh(resid.rolling(win, min_periods=max(10, win // 3)).sum()/iv/math.sqrt(win)/2))
    odd.append(pd.DataFrame(v._odd_rank(odd[-1])))
    m21 = np.tanh(log.diff(21)/vrp/math.sqrt(21)/2)
    rank = np.empty(close.shape)
    for group in np.unique(cl):
        rank[:,cl==group] = v._odd_rank(m21.loc[:,cl==group])
    odd.append(pd.DataFrame(rank))
    for i, expected in enumerate(odd, 36):
        np.testing.assert_allclose(synthetic['MS_odd'][-80:, :, i], expected.values[-80:], atol=1e-6)
    pk = np.sqrt((np.log(high)-np.log(low)).pow(2).rolling(20).mean()/(4*math.log(2)))
    avg = (r/v60).clip(-4,4).mean(axis=1).rolling(63).var()
    n = close.shape[1]
    even = [np.tanh(np.log(pk/v20)), es.rolling(63).corr(r['ZN=F']).clip(-1,1),
            2*((avg-1/n)/(1-1/n)).clip(0,1)-1, np.tanh(np.log((cost*1e-4/vrp.clip(lower=.005)).clip(1e-4,.5)/.03))]
    for i, expected in enumerate(even, 24):
        values = expected.values[-80:]
        if values.ndim == 1:
            values = np.broadcast_to(values[:, None], (80,n))
        np.testing.assert_allclose(synthetic['MS_even'][-80:, :, i], values, atol=1e-6)


@pytest.mark.parametrize('variant', list(ref.WEIGHT_VARIANTS))
def test_unmodified_legacy_weights(synthetic, variant):
    args = synthetic, synthetic['struct_ts'], synthetic['struct_xs']
    options = dict(sy=2018, **ref.WEIGHT_VARIANTS[variant])
    np.testing.assert_array_equal(v.compute_weights_v25(*args, **options), ref.compute_weights_v24(*args, **options))


def test_warm_registry_and_weighting(synthetic, tmp_path):
    names = v.WARM_FAMILIES[24]
    scores = tuple(synthetic[k] for k in ('struct_ts', 'struct_xs', 'struct_xs'))
    where = tmp_path/'multi_asset_v24'
    where.mkdir()
    for i, name in enumerate(names):
        np.savez(where/f'{name}_preds.npz', **dict(zip(('ts','xs','wc'), scores)), meta=json.dumps({'seeds': i+1}))
    warm = v._load_warm_predictions(tmp_path, synthetic['mask'].shape)
    assert [n for _, n in warm.values()] == [1, 2, 3, 4]
    mock = {f.__name__: (scores, {'seeds':8, 'params':0}) for f, _, _ in v.FAMILIES}
    report = v._evaluate(synthetic, mock, warm)
    for variant in ('EMA045', 'PilNet', 'PilNet_SoftBeta14', 'PilNet_BlockMP_SoftBeta12', 'Hyb6040_PilNetSoftBeta'):
        a = report['models'][f'WtEns_AllWarm_42S_{variant}']
        b = report['models'][f'WtEns_V25_32S_{variant}']
        assert a['monthly_rets_1x'] == b['monthly_rets_1x']
    w_soft = v.compute_weights_v25(synthetic, *scores, **v.WEIGHT_VARIANTS['PilNet_SoftBeta14'])
    w_block = v.compute_weights_v25(synthetic, *scores, **v.WEIGHT_VARIANTS['PilNet_BlockMP_SoftBeta12'])
    expected = v.eval_weight_matrix(synthetic, 0.60 * w_soft + 0.40 * w_block)
    for prefix in ('WtEns_AllWarm_42S', 'WtEns_V25_32S'):
        assert report['models'][prefix + '_Hyb6040_PilNetSoftBeta']['monthly_rets_1x'] == expected['monthly_rets_1x']
    assert len(report['models']) == 30
