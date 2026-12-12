"""Standalone V26 verification. No downloaded data or writes to the research tree."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115.multi_asset import unified_120asset_v24_cluster_blockcorr_apex as ref
from roles.rsi_20261115.multi_asset import unified_120asset_v26_ortho_clustskip_apex as v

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
    return v.build_v26_tensors_from_ohlc(*ohlc())


def test_feature_contract_and_future_perturbation(synthetic):
    args = ohlc()
    ref_data = ref.build_v24_tensors_from_ohlc(*args)
    for key, width in [('MS_odd', 144), ('MS_even', 96)]:
        assert synthetic[key].shape[-1] == width
        np.testing.assert_array_equal(synthetic[key], ref_data[key])
    cut = 348
    for frame in args[:4]:
        frame.iloc[cut+1:] *= 1.13
    changed = v.build_v26_tensors_from_ohlc(*args)
    for key in ('MS_odd', 'MS_even', 'mask', 'vol_rp', 'ret1', 'spy_r'):
        np.testing.assert_array_equal(changed[key][:cut+1], synthetic[key][:cut+1])
    assert np.any(changed['MS_odd'][cut+1:] != synthetic['MS_odd'][cut+1:])


def test_checkpoint_identity(synthetic):
    digest = v._data_id(synthetic)
    assert v._data_id(dict(synthetic, MS_odd=synthetic['MS_odd']+1e-7)) == digest
    for key in ('ret1', 'vol_rp', 'spy_r', 'cls_ids', 'cluster_ids', 'cost_bps', 'mask'):
        value = synthetic[key].copy()
        if key == 'mask':
            value.flat[-1] = not value.flat[-1]
        else:
            value.flat[-1] += 1 if key.endswith('_ids') else 1e-4
        assert v._data_id(dict(synthetic, **{key: value})) != digest


@pytest.mark.parametrize('factory,expected', list(zip(v.MODEL_REGISTRY.values(), [4123055, 4009047, 4123055, 4009047])))
@torch.no_grad()
def test_default_model_odd_symmetry(factory, expected):
    torch.manual_seed(410)
    mod = factory().eval()
    xo, xe = torch.randn(6, 13, 144), torch.randn(6, 13, 96)
    mask = torch.rand(6, 13) > .20
    mask[2] = False
    cl = torch.arange(13) % 9
    assert torch.count_nonzero(mod.cl_skip_gate[-1].weight) == 0
    assert torch.count_nonzero(mod.cl_skip_gate[-1].bias) == 0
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
    xo, xe = torch.randn(6, 13, 144), torch.randn(6, 13, 96)
    mask = torch.rand(6, 13) > .2
    mask[2] = False
    with torch.autocast('cpu', dtype=torch.bfloat16):
        outputs = model(xo, xe, mask, torch.arange(13) % 9)
    assert all(torch.isfinite(out).all() for out in outputs)


@pytest.mark.parametrize('length', (16, 40))
def test_five_phase_flat_bps_objective(length):
    torch.manual_seed(73)
    w = torch.randn(length, 7, requires_grad=True)
    cost = torch.arange(1, 8) * .0001
    b = dict(rnr=torch.randn_like(w), r5d=torch.randn_like(w))
    net = (w[:-1]*b['rnr'][:-1] - w.diff(dim=0).abs()*cost*85).sum(1)
    phases = []
    for k in range(5):
        i = torch.arange(k, len(w)-5, 5)
        net5 = (w[i]*b['r5d'][i] - (w[i+5]-w[i]).abs()*cost*45).sum(1)
        phases.append(v._ss_pair(net5))
    expected = (6*w.diff(dim=0).square().sum(1).mean() + .2*(-net).topk(4).values.mean()
                - .65*v._ss_pair(net) - .35*sum(phases)/5)
    loss = v._risk_objective(w, b, cost, (.65,.35))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(w.grad).all()


@pytest.mark.parametrize('mode', v.WEIGHT_VARIANTS)
def test_portfolio_prefix(synthetic, mode):
    d = synthetic
    kw = dict(sy=2018, **v.WEIGHT_VARIANTS[mode])
    args = [d['struct_ts'], d['struct_xs']]
    w = v.compute_weights_v26(d, *args, **kw)
    changed = dict(d)
    cut = 520
    for key in ('ret1', 'spy_r'):
        changed[key] = d[key].copy()
        changed[key][cut+1:] *= -2
    new = [s.copy() for s in args]
    for s in new:
        s[cut+1:] *= -1
    w2 = v.compute_weights_v26(changed, *new, **kw)
    np.testing.assert_array_equal(w[:cut+1], w2[:cut+1])
    assert np.max(abs(w[cut+1:]-w2[cut+1:])) > .001
    assert np.abs(w).sum(1).max() <= 2.2+1e-12 and np.abs(w).max() <= .055


@pytest.mark.skipif(not CACHE.is_dir(), reason='Real U120 OHLC cache unavailable')
def test_real_cache():
    d = v.load_u120_v26(CACHE, fallback_caches=())
    for key, width in [('MS_odd', 144), ('MS_even', 96)]:
        assert d[key].shape == (3017, 120, width)
        assert np.isfinite(d[key]).all()
    primary_weights = []
    for name, mode in v.WEIGHT_VARIANTS.items():
        res, weights = v.sim_v26(d, d['struct_ts'], d['struct_xs'], return_weights=True, **mode)
        assert res['monthly_rets_1x']
        assert np.isfinite(weights).all()
        assert np.abs(weights).max() <= .055 + 1e-12
        assert np.abs(weights).sum(axis=1).max() <= 2.2 + 1e-12
        json.dumps(res, allow_nan=False)
        if name in v.PRIMARY:
            primary_weights.append(weights)
    for weights in (0.6*primary_weights[0] + 0.4*primary_weights[1],
                    v.causal_meta_weight_blend(d, primary_weights, return_weights=True)[1]):
        assert np.isfinite(weights).all()
        json.dumps(v.eval_weight_matrix(d, weights), allow_nan=False)


def test_meta_prefix(synthetic):
    d = synthetic
    scores = (d['struct_ts'], d['struct_xs'])
    weights = [v.compute_weights_v26(d, *scores, sy=2018, **v.WEIGHT_VARIANTS[name]) for name in v.PRIMARY]
    _, baseline = v.causal_meta_weight_blend(d, weights, sy=2018, return_weights=True)
    cut = 520
    changed = [w.copy() for w in weights]
    for w in changed:
        w[cut+1:] *= -1
    ret = d['ret1'].copy()
    ret[cut+1:] *= -2
    _, perturbed = v.causal_meta_weight_blend(dict(d, ret1=ret), changed, sy=2018, return_weights=True)
    np.testing.assert_array_equal(baseline[:cut+1], perturbed[:cut+1])
    assert np.any(baseline[cut+1:] != perturbed[cut+1:])
    assert abs(baseline).max() <= .055 + 1e-12 and abs(baseline).sum(1).max() <= 2.2 + 1e-12


def test_training_shards_and_merge(tmp_path, monkeypatch, synthetic, capsys):
    # Keep actual folds, objectives, architectures, NPZ IO and CLI. Scale only model widths and compute.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(v, 'load_u120_v26', lambda path: synthetic)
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
        assert not (tmp_path/'v26_compact.json').exists()
    files = list(tmp_path.glob('*_preds.npz'))
    checksums = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    monkeypatch.setattr(v, 'train_v26_gpu', lambda *a, **kw: pytest.fail('merge invoked training'))
    v.main(common + ['--merge-only'])
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in checksums.items())
    compact = (tmp_path/'v26_compact.json').read_bytes()
    receipt = (tmp_path/'v26_compact.json.sha256').read_text().split()[0]
    assert hashlib.sha256(compact).hexdigest() == receipt
    report = json.loads(compact)
    assert report['elapsed_sec'] > 0 and report['gpu'] == 'CPU' and report['precision'] == 'fp32'
    assert report['seeds_base'] == list(v.SEEDS_V26_B[:1])
    assert report['seeds_disjoint'] == list(v.SEEDS_V26_A[:1])
    assert report['crossgen_loaded'] == []
    for key, names, ids in [('class_counts', v.ASSET_CLASSES, 'cls_ids'),
                            ('cluster_counts', v.CLUSTER_NAMES, 'cluster_ids')]:
        assert report[key] == dict(zip(names, np.bincount(synthetic[ids])))
    candidates = set(report['models']) - {'0_Struct_120_V26'}
    for key, metric in [('best_model', 'sharpe'), ('best_calmar_model', 'calmar')]:
        assert report[key] in candidates
        assert report['models'][report[key]]['cost1'][metric] == max(
            report['models'][name]['cost1'][metric] for name in candidates)
    stdout = capsys.readouterr().out
    for label in ('SR 1x', 'SR 2x', 'aSR', 'Calmar', 'MDD', '2019_2021=', 'PRIMARY_SR',
                  'PRIMARY_CALMAR', 'inter_family_corr_primary mean off-diag', 'DSR@150'):
        assert label in stdout
    assert len(report['models']) == 24
    assert 'WtEns_V26_4S_CausalMeta_PilNetBlk' in report['models']
    assert report == json.loads((tmp_path/'results/unified_120_v26_results.json').read_bytes())
    for key in ('inter_family_corr_primary','inter_family_corr_ema045'):
        c = np.array(report[key]['matrix'])
        assert c.shape == (4,4)
        np.testing.assert_allclose(c.diagonal(), 1)
        assert report[key]['mean_offdiag_corr'] == pytest.approx(c[np.triu_indices(4,1)].mean())
    assert report['pre_registered_primaries'] == ['WtEns_V26_4S_PilNet', 'WtEns_V26_4S_PilNet_BlockCorr']
    for name, tag in zip(report['pre_registered_primaries'], ('PRIMARY_SR', 'PRIMARY_CALMAR')):
        assert report['models'][name]['pre_registered_primary'] == tag
        assert name.startswith('WtEns_V26_4S_') and report['models'][name]['pre_registered_primary']
        audit = report['dsr_audit'][name]
        assert set(audit) == {'full','2019_2022','2023_2026','2025_2026'}
        assert audit['2025_2026']['total'] is None
        for field in ('total','ex_spy'):
            assert set(audit['full'][field]['n_eff']) == {'50','150','300'}


def test_warm_registry_and_weighting(synthetic, tmp_path):
    names = v.WARM_FAMILIES[24]
    scores = tuple(synthetic[k] for k in ('struct_ts', 'struct_xs', 'struct_xs'))
    where = tmp_path/'multi_asset_v24'
    where.mkdir()
    warm_scores = tuple(-x for x in scores)
    for i, name in enumerate(names):
        np.savez(where/f'{name}_preds.npz', **dict(zip(('ts','xs','wc'), warm_scores)), meta=json.dumps({'seeds': i+1}))
    warm = v._load_warm_predictions(tmp_path, synthetic['mask'].shape)
    assert [n for _, n in warm.values()] == [1, 2, 3, 4]
    mock = {f.__name__: (scores, {'seeds':8, 'params':0}) for f, _, _ in v.FAMILIES}
    report = v._evaluate(synthetic, mock, warm)
    cold_inputs, warm_inputs = [], []
    for mode in v.INDIVIDUAL:
        options = v.WEIGHT_VARIANTS[mode]
        cold_w = v.compute_weights_v26(synthetic, *scores, **options)
        warm_w = v.compute_weights_v26(synthetic, *warm_scores, **options)
        expected = v.eval_weight_matrix(synthetic, (32*cold_w + 10*warm_w)/42)
        assert report['models'][f'WtEns_AllWarm_42S_{mode}'] == expected
        if mode in v.PRIMARY:
            cold_inputs.append(cold_w)
            warm_inputs.append(warm_w)
    for prefix, components, sums, count in (
        ('WtEns_V26_32S', cold_inputs*4, cold_inputs, 1),
        ('WtEns_AllWarm_42S', cold_inputs*4 + warm_inputs*4,
         [32*c + 10*w for c, w in zip(cold_inputs, warm_inputs)], 42),
    ):
        hybrid = v.eval_weight_matrix(synthetic, (.6*sums[0] + .4*sums[1])/count)
        assert report['models'][prefix + '_' + v.HYBRID] == hybrid
        assert report['models'][prefix + '_' + v.META] == ref.causal_meta_weight_blend(synthetic, components)
    assert len(report['models']) == 30
