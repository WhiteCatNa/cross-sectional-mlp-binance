"""V27 engineering checks using synthetic data and temporary artifacts."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115.multi_asset import unified_120asset_v27_evenfactor_apex as v


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def synthetic():
    rng = np.random.default_rng(713)
    t, n = 660, 36
    clusters = np.arange(n) % 9
    pillars = np.maximum(clusters - 5, 0)
    dates = pd.bdate_range('2017-01-02', periods=t)
    symbols = ['ES=F', *[f'S{i}' for i in range(1, n)]]
    common = rng.normal(0, .01, t)
    close = pd.DataFrame(100 * np.exp(np.cumsum(common[:, None] + rng.normal(0, .008, (t, n)), axis=0)),
                         index=dates, columns=symbols)
    return v.build_v27_tensors_from_ohlc(
        close, close * 1.01, close * .99, pd.Series(100 * np.exp(common.cumsum()), index=dates),
        symbols, pillars, clusters, np.choose(pillars, [3., 5., 4., 8.]),
    )


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
@torch.no_grad()
def test_default_models_and_zero_init(factory):
    torch.manual_seed(410)
    model = factory().eval()
    xo, xe = torch.randn(3, 120, 144), torch.randn(3, 120, 96)
    mk = torch.ones(3, 120, dtype=torch.bool)
    mk[0, -5:] = False
    mk[2] = False
    cl = torch.arange(120) % 9

    gates = {'cl_skip_gate'}
    if factory is v.Fam2_DualScaleEvenFactor_ClustSkip:
        gates.update(('pl_skip_gate', 'lat_skip_gate'))
    if factory is v.Fam4_WideEvenFactor3L_ClustSkip_IC14:
        gates.add('lat_skip_gate')
    outputs = {}
    hooks = [getattr(model, name).register_forward_hook(
        lambda mod, args, out, name=name: outputs.__setitem__(name, out)
    ) for name in gates]
    pos, neg = model(xo, xe, mk, cl), model(-xo, xe, mk, cl)
    for hook in hooks:
        hook.remove()
    assert outputs.keys() == gates
    assert all(out.abs().max().item() == 0.0 for out in outputs.values())
    assert all(a.shape == (3, 120, 4) for a in pos)
    assert any(torch.count_nonzero(a) for a in pos)
    assert all(torch.count_nonzero(a[~mk]) == 0 for a in pos)
    err = max((a + b).abs().max().item() for a, b in zip(pos, neg))
    count = sum(p.numel() for p in model.parameters())
    print(f'{factory.__name__} params={count:,} | OddSym err={err:.2e}', flush=True)
    assert 3_800_000 <= count <= 5_000_000
    assert err == 0.0 and err < 1e-5


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
@torch.no_grad()
def test_bfloat16_masking(factory):
    model = factory(d=16, ef=20).eval()
    xo, xe = torch.randn(3, 13, 144), torch.randn(3, 13, 96)
    mask = torch.rand(3, 13) > .2
    mask[2] = False
    with torch.autocast('cpu', dtype=torch.bfloat16):
        scores = model(xo, xe, mask, torch.arange(13) % 9)
    assert all(torch.isfinite(score).all() for score in scores)


def test_registered_protocol_and_cache_precedence(monkeypatch, tmp_path):
    assert (v.PURGE, v.YEARS) == (65, tuple(range(2019, 2027)))
    assert v.build_v27_tensors_from_ohlc is v.v24.build_v24_tensors_from_ohlc
    assert v._fit_single_fold_seed is v.v26._fit_single_fold_seed
    assert v._risk_objective is v.v26._risk_objective
    a = (3333, 3434, 3535, 3636, 3737, 3838, 3939, 4040)
    b = (4141, 4242, 4343, 4444, 4545, 4646, 4747, 4848)
    assert tuple(seeds for _, seeds, _ in v.FAMILIES) == (a, b, a, b)
    expected_opt = ((.18, .04, .0007), (.18, .04, .0007), (.16, .04, .0007), (.14, .035, .00075))
    for (_, _, options), (ic, decay, lr) in zip(v.FAMILIES, expected_opt):
        assert options == dict(ic_w=ic, pillar_w=0., weight_decay=decay, lr=lr,
                               ema_alpha=.20, ema_klen=20, ss_w=(.65, .35))
    monkeypatch.setattr(v.v24, 'load_u120_v24', lambda cdir, fallback_caches: (cdir, fallback_caches))
    path, fallbacks = v.load_u120_v27(tmp_path)
    assert path == tmp_path
    assert fallbacks == (tmp_path, *(Path(f'/content/multi_asset_v{i}/cache') for i in range(26, 11, -1)))
    assert v.load_u120_v27(tmp_path, fallback_caches=())[1] == (tmp_path,)


@pytest.mark.parametrize('mode', (None, 'adaptive', 'block_adaptive', 'block_mp'))
def test_legacy_modes_bitwise(synthetic, mode):
    args = (synthetic['struct_ts'], synthetic['struct_xs'])
    options = dict(sy=2018, corr_lam=mode, pillar_net_adapt=True)
    actual = v.compute_weights_v27(synthetic, *args, **options)
    np.testing.assert_array_equal(actual, v.v25.compute_weights_v25(synthetic, *args, **options))
    np.testing.assert_array_equal(actual, v.v26.compute_weights_v26(synthetic, *args, **options))


@pytest.mark.parametrize('stress', (0., .5, 1.))
def test_block_diag_corr(synthetic, stress):
    window = synthetic['ret1'][340:430]
    pillars = synthetic['cls_ids']
    same_p = pillars[:, None] == pillars[None, :]
    empirical = np.corrcoef(window, rowvar=False)
    assert np.max(np.abs(empirical[~same_p])) > .1
    actual = v._block_diag_corr(window, pillars, stress)
    assert np.count_nonzero(actual[~same_p]) == 0
    expected = np.where(same_p, (.10 + .22 * stress) * empirical, 0.)
    np.fill_diagonal(expected, 1.)
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0.)


def test_block_diag_future_return_invariance(synthetic, monkeypatch):
    args = (synthetic['struct_ts'], synthetic['struct_xs'])
    options = dict(sy=2018, **v.WEIGHT_VARIANTS['PilNet_BlockDiag'])
    orig = v._block_diag_corr
    calls = []

    def inspect(window, pillars, stress):
        result = orig(window, pillars, stress)
        assert np.count_nonzero(result[pillars[:, None] != pillars[None, :]]) == 0
        calls.append(stress)
        return result

    monkeypatch.setattr(v, '_block_diag_corr', inspect)
    baseline = v.compute_weights_v27(synthetic, *args, **options)
    assert calls and np.max(np.abs(baseline)) <= .055
    changed = synthetic['ret1'].copy()
    cut = 520
    changed[cut+1:] *= -5
    perturbed = v.compute_weights_v27(dict(synthetic, ret1=changed), *args, **options)
    np.testing.assert_array_equal(baseline[:cut+1], perturbed[:cut+1])
    assert np.any(baseline[cut+1:] != perturbed[cut+1:])


def test_canonical_data_id(synthetic):
    assert v._data_id is v.v26._data_id
    d = synthetic
    numeric = ('ret1', 'vol_rp', 'spy_r', 'cls_ids', 'cluster_ids', 'cost_bps')
    foreign = {key: np.array(d[key], dtype=d[key].dtype.newbyteorder('>'), order='F') for key in numeric}
    foreign['dates'] = d['dates'].as_unit('us')
    foreign['mask'] = np.asfortranarray(d['mask'])
    assert v._data_id(dict(d, **foreign)) == v._data_id(d)
    ret = d['ret1'].copy()
    ret[-1, -1] += .0001
    assert v._data_id(dict(d, ret1=ret)) != v._data_id(d)


def test_standalone_cli(tmp_path):
    for module in (v, v.v24, v.v25, v.v26):
        shutil.copyfile(module.__file__, tmp_path / Path(module.__file__).name)
    result = subprocess.run(
        [sys.executable, '-E', '-s', '-B', str(tmp_path / Path(v.__file__).name), '--help'],
        cwd=tmp_path.parent, check=True, capture_output=True, text=True,
    )
    for flag in ('--workers', '--precision', '--families', '--out-dir', '--cache-dir',
                 '--warm-root', '--train-only', '--merge-only'):
        assert flag in result.stdout


def test_training_shards_and_merge(tmp_path, monkeypatch, synthetic):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(v, 'load_u120_v27', lambda path: synthetic)
    families = []
    for cls, seeds, options in v.FAMILIES:
        def factory(cls=cls):
            return cls(d=16, ef=20)
        factory.__name__ = cls.__name__
        families.append((factory, seeds[:1], dict(options, epochs=1, bsz=32)))
    monkeypatch.setattr(v, 'FAMILIES', families)
    monkeypatch.setattr(v, 'MODEL_REGISTRY', {factory.__name__: factory for factory, _, _ in families})
    monkeypatch.setattr(v, 'YEARS', (2019,))

    out = tmp_path / 'v27'
    compact = out / 'v27_compact.json'
    common = ['--workers', '1', '--out-dir', str(out), '--warm-root', str(tmp_path)]
    for shard, count in [('1,2', 2), ('3,4', 4)]:
        v.main(common + ['--train-only', '--families', shard])
        assert len(list(out.glob('*_preds.npz'))) == len(list(out.glob('*_preds.npz.sha256'))) == count
        assert not compact.exists()

    ts, xs = synthetic['struct_ts'], synthetic['struct_xs']
    for version, idx, seeds, scale in ((24, 0, 2, -1), (26, 0, 3, .5), (26, 1, 4, -2), (26, 3, 5, 2)):
        folder = tmp_path / f'multi_asset_v{version}'
        folder.mkdir(exist_ok=True)
        family = v.WARM_FAMILIES[version][idx]
        np.savez(folder / f'{family}_preds.npz', ts=scale*ts, xs=scale*xs, wc=scale*xs,
                 meta=json.dumps({'seeds': seeds}))

    filename = out / f'{families[0][0].__name__}_preds.npz'
    scores, meta = v._load_checkpoint(filename, synthetic, families[0][1])
    receipt = filename.with_suffix('.npz.sha256')
    original, original_sha = filename.read_bytes(), receipt.read_bytes()
    filename.write_bytes(original + b'corruption')
    monkeypatch.setattr(v, 'train_v27_gpu', lambda *a, **kw: pytest.fail('merge invoked training'))
    with pytest.raises(ValueError, match='SHA-256'):
        v.main(common + ['--merge-only'])
    filename.write_bytes(original)
    v._save_checkpoint(filename, scores, dict(meta, training=dict(meta['training'], wj_w=[.4, .4, .2])))
    with pytest.raises(ValueError, match='registered training protocol'):
        v.main(common + ['--merge-only'])
    assert not compact.exists()
    filename.write_bytes(original)
    receipt.write_bytes(original_sha)

    checkpoints = {path: path.read_bytes() for path in out.glob('*_preds.npz*')}
    v.main(common + ['--merge-only'])
    assert all(path.read_bytes() == content for path, content in checkpoints.items())
    assert compact.with_suffix('.json.sha256').read_text().split()[0] == hashlib.sha256(compact.read_bytes()).hexdigest()
    report = json.loads(compact.read_bytes())
    assert report == json.loads((out / 'results/unified_120_v27_results.json').read_bytes())
    json.dumps(report, allow_nan=False)
    assert {path.name for path in out.iterdir() if path not in checkpoints} == {
        'cache', 'results', 'v27_compact.json', 'v27_compact.json.sha256',
    }
    assert report['crossgen_seed_counts'] == {'V24_Fam1': 2, 'V26_Fam1': 3, 'V26_Fam2': 4, 'V26_Fam4': 5}

    models = report['models']
    for prefix, variants in (('WtEns_V27_4S', v.ENSEMBLE), ('WtEns_AllWarm_18S', v.INDIVIDUAL),
                             ('WtEns_EvenFactorPool_13S', v.INDIVIDUAL)):
        for variant in (*variants, v.HYBRID, v.META):
            assert models[f'{prefix}_{variant}']['monthly_rets_1x']
    for factory, _, _ in families:
        for variant in ('EMA045', *v.PRIMARY):
            assert models[f'{factory.__name__}_{variant}']['monthly_rets_1x']
    assert report['pre_registered_primaries'] == ['WtEns_V27_4S_PilNet', 'WtEns_V27_4S_PilNet_BlockCorr']
    for name, tag in zip(report['pre_registered_primaries'], ('PRIMARY_SR', 'PRIMARY_CALMAR')):
        assert models[name]['pre_registered_primary'] == tag
        audit = report['dsr_audit'][name]['full']
        assert set(audit['total']['n_eff']) == {'50', '150', '300'}
    for field in ('inter_family_corr_ema045', 'inter_family_corr_primary'):
        assert np.asarray(report[field]['matrix']).shape == (4, 4)

    mode = v.WEIGHT_VARIANTS['PilNet_BlockDiag']
    cold = [v.compute_weights_v27(synthetic, *v._load_checkpoint(out / f'{factory.__name__}_preds.npz',
                                                                  synthetic, seeds)[0], **mode)
            for factory, seeds, _ in families]
    warm = {scale: v.compute_weights_v27(synthetic, scale*ts, scale*xs, scale*xs, **mode)
            for scale in (-1, .5, -2, 2)}
    even = sum(cold) + 4*warm[-2] + 5*warm[2]
    all_warm = even + 2*warm[-1] + 3*warm[.5]
    for prefix, weight in (('WtEns_EvenFactorPool_13S', even/13), ('WtEns_AllWarm_18S', all_warm/18)):
        expected = v.eval_weight_matrix(synthetic, weight)
        assert models[f'{prefix}_PilNet_BlockDiag']['cost1']['sharpe'] == pytest.approx(expected['cost1']['sharpe'])
