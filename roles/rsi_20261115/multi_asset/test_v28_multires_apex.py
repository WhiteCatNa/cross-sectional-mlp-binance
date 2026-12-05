"""V28 engineering checks on synthetic data using isolated artifacts."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115.multi_asset import unified_120asset_v28_multires_apex as v


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def synthetic():
    rng = np.random.default_rng(713)
    t, n = 770, 36
    clusters = np.arange(n) % 9
    pillars = np.maximum(clusters - 5, 0)
    dates = pd.bdate_range('2017-01-02', periods=t)
    symbols = ['ES=F', *[f'S{i}' for i in range(1, n)]]
    common = rng.normal(0, .01, t)
    close = pd.DataFrame(100 * np.exp(np.cumsum(common[:, None] + rng.normal(0, .008, (t, n)), axis=0)),
                         index=dates, columns=symbols)
    return v.build_v28_tensors_from_ohlc(
        close, close * 1.01, close * .99, pd.Series(100 * np.exp(common.cumsum()), index=dates),
        symbols, pillars, clusters, np.choose(pillars, [3., 5., 4., 8.]),
    )


@pytest.fixture(scope='module')
def model_inputs():
    generator = torch.Generator().manual_seed(688)
    xo = torch.randn(3, 120, 144, generator=generator, dtype=torch.float32)
    xe = torch.randn(3, 120, 96, generator=generator, dtype=torch.float32)
    mask = torch.ones(3, 120, dtype=torch.bool)
    mask[0, -7:] = False
    mask[2] = False
    return xo, xe, mask, torch.arange(120) % 9


def test_registered_protocol(monkeypatch, tmp_path):
    assert v.PURGE == v.v27.PURGE == 65 > max(v.v24.HORIZONS)
    assert v.YEARS == tuple(range(2019, 2027))
    assert v.build_v28_tensors_from_ohlc is v.v24.build_v24_tensors_from_ohlc
    assert v._fit_single_fold_seed is v.v26._fit_single_fold_seed
    assert v._risk_objective is v.v26._risk_objective
    assert v._data_id is v.v26._data_id
    a, b = v.SEEDS_V28_A, v.SEEDS_V28_B
    assert a == tuple(range(4949, 5657, 101))
    assert b == tuple(range(5757, 6465, 101))
    assert set(a).isdisjoint(b)
    assert tuple(seeds for _, seeds, _ in v.FAMILIES) == (a, b, a, b)
    for seeds in (v.v24.SEEDS_BASE, v.v24.SEEDS_DISJ_8,
                  *(seeds for module in (v.v26, v.v27) for _, seeds, _ in module.FAMILIES)):
        assert (set(a) | set(b)).isdisjoint(seeds)
    assert v.FAMILIES[0][2] == v.v27.FAMILIES[2][2]
    for (_, _, opts), (ic, decay, lr) in zip(v.FAMILIES[1:], ((.15, .038, .0007),
                                                            (.16, .040, .0007), (.20, .045, .00068))):
        assert opts == dict(v.v26.REGDROP, ic_w=ic, weight_decay=decay, lr=lr)
    assert v._training_signature('model', v.YEARS, 'fp32')['version'] == 'v28'

    monkeypatch.setattr(v.v24, 'load_u120_v24', lambda cdir, fallback_caches: (cdir, fallback_caches))
    path, fallbacks = v.load_u120_v28(tmp_path)
    assert path == tmp_path
    assert fallbacks == (tmp_path, *(Path(f'/content/multi_asset_v{i}/cache') for i in range(27, 11, -1)))
    assert v.load_u120_v28(tmp_path, fallback_caches=())[1] == (tmp_path,)


def test_architectures_and_parameter_budget():
    configurations = (
        (('coarse', 8, 2, 1.5), ('fine', 16, 2, .9)),
        (('coarse', 8, 2, 1.5), ('fine', 16, 3, .9)),
        (('macro', 4, 2, 1.8), ('mid', 10, 2, 1.2), ('fine', 20, 2, .8)),
        (('coarse', 8, 2, 1.4), ('fine', 16, 2, .85)),
    )
    counts = []
    for (factory, _, _), config, drop in zip(v.FAMILIES, configurations, (.36, .36, .36, .38)):
        model = factory()
        assert isinstance(model, v.v27._EvenFactorClustSkip)
        assert len(model.static) == 2
        assert model.film[2].p == drop
        for name, k, depth, temp in config:
            stream = getattr(model, name)
            assert (stream.key.out_features, stream.query.out_features, len(stream.blocks), stream.temperature) == (
                k, k, depth, temp)
        assert sum(isinstance(module, v.v27._FactorStream) for module in model.modules()) == len(config)
        counts.append(sum(param.numel() for param in model.parameters()))
    assert counts[0] == counts[3] == 4_415_383
    assert len(set(counts)) == 3
    assert 17_000_000 < sum(counts) < 22_000_000
    print(f'V28 parameters by family: {counts}, total={sum(counts):,}')


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
@torch.no_grad()
def test_exact_fp32_odd_symmetry_and_mask(factory, model_inputs):
    torch.manual_seed(410)
    xo, xe, mask, clusters = model_inputs
    model = factory().float().eval()

    def scores_and_error():
        pos = model(xo, xe, mask, clusters)
        neg = model(-xo, xe, mask, clusters)
        assert all(a.dtype == torch.float32 and a.shape == (3, 120, 4) for a in pos)
        assert all(torch.count_nonzero(a[~mask]).item() == 0 for a in (*pos, *neg))
        assert all(torch.count_nonzero(a[mask]).item() > 0 for a in pos)
        return pos, max((a + b).abs().amax().item() for a, b in zip(pos, neg))

    initial_scores, initial_error = scores_and_error()
    for gate in (model.cl_skip_gate, getattr(model, 'fine_skip_gate', None)):
        if gate is not None:
            gate[-1].weight.normal_(std=.05)
            gate[-1].bias.normal_(std=.05)
    changed_scores, changed_error = scores_and_error()
    assert all(not torch.equal(initial, changed) for initial, changed in zip(initial_scores, changed_scores))
    print(f'{factory.__name__}: FP32 odd error init={initial_error:.2e}, perturbed={changed_error:.2e}')
    assert initial_error == changed_error == 0.0


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
@torch.no_grad()
def test_exact_zero_init_gates(factory, model_inputs):
    model = factory().eval()
    gates = ['cl_skip_gate']
    if factory in (v.Fam2_MultiResEvenFactor3L_ClustSkip, v.Fam3_TriResEvenFactor_ClustSkip):
        gates.append('fine_skip_gate')
    else:
        assert not hasattr(model, 'fine_skip_gate')
    inputs_seen = {}

    def record(name):
        def hook(_module, args, output):
            inputs_seen[name] = args[0]
            assert torch.count_nonzero(output).item() == 0
        return hook

    hooks = []
    for name in gates:
        gate = getattr(model, name)
        assert all(torch.count_nonzero(p).item() == 0 for p in gate[-1].parameters())
        hooks.append(gate.register_forward_hook(record(name)))
    model(*model_inputs)
    for hook in hooks:
        hook.remove()
    assert set(inputs_seen) == set(gates)
    assert inputs_seen['cl_skip_gate'].shape == (3, 9, 96)
    if 'fine_skip_gate' in gates:
        assert inputs_seen['fine_skip_gate'].shape == (3, model.fine.key.out_features, 96)


@pytest.mark.parametrize('factory', v.MODEL_REGISTRY.values())
def test_finite_training_gradients(factory, model_inputs):
    torch.manual_seed(808)
    model = factory().train()
    outputs = model(*model_inputs)
    sum(score.square().mean() for score in outputs).backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing
    nonfinite = [name for name, p in model.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not nonfinite


@pytest.mark.parametrize('variant', ('ClustBlockDiag', 'EBHier_BlockDiag'))
def test_block_diag_causality_and_limits(synthetic, monkeypatch, variant):
    first_oos = int(np.flatnonzero(synthetic['dates'].year == 2019)[0])
    cutoff = first_oos - 1 + 5 * 32  # A rebalance row after 126 observations.
    scores = (synthetic['struct_ts'], synthetic['struct_xs'])
    options = v.WEIGHT_VARIANTS[variant]
    inspected_budgets = []
    budget_fn = '_eb_sharpe_budget' if variant == 'EBHier_BlockDiag' else '_sharpe_budget'
    original = getattr(v.v25, budget_fn)

    def track_budget(history, *args):
        inspected_budgets.append(history.shape)
        return original(history, *args)

    monkeypatch.setattr(v.v25, budget_fn, track_budget)
    weights = v.compute_weights_v28(synthetic, *scores, **options)
    assert {cols for _, cols in inspected_budgets} == {4, 6}
    ret = synthetic['ret1'].copy()
    ret[cutoff:] *= -5
    changed = v.compute_weights_v28(dict(synthetic, ret1=ret), *scores, **options)
    np.testing.assert_array_equal(weights[:cutoff], changed[:cutoff])
    assert not np.array_equal(weights[cutoff], changed[cutoff])
    for matrix in (weights, changed):
        assert np.isfinite(matrix).all()
        assert np.abs(matrix).max() <= .055
        assert np.abs(matrix).sum(axis=1).max() <= 2.2 + 1e-12


def test_block_diag_variants_are_distinct(synthetic):
    scores = (synthetic['struct_ts'], synthetic['struct_xs'])
    cluster, eb, pillar = [v.compute_weights_v28(synthetic, *scores, **v.WEIGHT_VARIANTS[key])
                           for key in ('ClustBlockDiag', 'EBHier_BlockDiag', 'PilNet_BlockDiag')]
    assert not np.allclose(cluster, eb)
    assert not np.allclose(cluster, pillar)
    assert not np.allclose(eb, pillar)


def assert_receipt(path):
    receipt = path.with_suffix(path.suffix + '.sha256')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt.read_text() == f'{digest}  {path.name}\n'


class SmallCPUFactory:
    """Picklable factory that requires two distinct spawned workers to participate."""

    def __init__(self, worker_markers):
        self.parent_pid = os.getpid()
        self.worker_markers = worker_markers

    def __call__(self):
        if os.getpid() != self.parent_pid:
            assert not torch.cuda.is_available()
            (self.worker_markers / str(os.getpid())).touch()
            deadline = time.monotonic() + 30
            while len(list(self.worker_markers.iterdir())) < 2:
                if time.monotonic() >= deadline:
                    raise RuntimeError('second CPU worker did not start')
                time.sleep(.02)
        return v.Fam2_MultiResEvenFactor3L_ClustSkip(d=12)


def test_two_spawned_cpu_workers_and_cache_hit(tmp_path, monkeypatch, synthetic):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    marker_folder = tmp_path / 'workers'
    marker_folder.mkdir()
    factory = SmallCPUFactory(marker_folder)
    name = 'TwoWorkerSmoke'
    options = dict(seeds=v.SEEDS_V28_B[:2], epochs=1, bsz=32, ckpt_dir=tmp_path,
                   workers=2, tensor_cache=tmp_path / 'shard' / 'tensors.pt')
    *scores, meta = v.train_v28_gpu(name, factory, synthetic, [2019], **options)
    assert len(list(marker_folder.iterdir())) == 2
    oos = synthetic['dates'].year == 2019
    for score in scores:
        assert np.isnan(score[~oos]).all() and np.isfinite(score[oos]).all()
    path = tmp_path / f'{name}_preds.npz'
    assert_receipt(path)
    assert meta['training']['version'] == 'v28' and meta['seeds'] == 2

    def fail_factory():
        pytest.fail('cache hit instantiated a model')

    *cached, cached_meta = v.train_v28_gpu(name, fail_factory, synthetic, [2019], **options)
    assert cached_meta == meta
    np.testing.assert_array_equal(scores, cached)
    with pytest.raises(ValueError, match='training configuration differs'):
        v.train_v28_gpu(name, fail_factory, synthetic, [2019], **dict(options, epochs=2))


@pytest.mark.parametrize('corruption', ('npz', 'receipt', 'missing receipt'))
def test_checkpoint_rejects_tampering(tmp_path, synthetic, corruption):
    path = tmp_path / 'Test_preds.npz'
    receipt = path.with_suffix('.npz.sha256')
    scores = tuple(synthetic['struct_ts'] for _ in range(3))
    seeds = v.SEEDS_V28_A
    meta = dict(training=v._training_signature('Test', v.YEARS, 'fp32'),
                data_sha256=v._data_id(synthetic), seeds=len(seeds), seed_list=list(seeds))
    v._save_checkpoint(path, scores, meta)
    assert_receipt(path)
    if corruption == 'missing receipt':
        receipt.unlink()
    else:
        target = path if corruption == 'npz' else receipt
        payload = target.read_bytes()
        target.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(ValueError, match='SHA-256'):
        v._load_checkpoint(path, synthetic, seeds)


def test_standalone_colab_import_and_cli(tmp_path):
    for module in (v.v24, v.v25, v.v26, v.v27, v):
        shutil.copyfile(module.__file__, tmp_path / Path(module.__file__).name)
    name = Path(v.__file__).stem
    code = f'import {name} as v; assert v.__package__ == ""; assert len(v.FAMILIES) == 4'
    subprocess.run([sys.executable, '-E', '-s', '-B', '-c', code], cwd=tmp_path, check=True)
    result = subprocess.run([sys.executable, '-E', '-s', '-B', str(tmp_path / f'{name}.py'), '--help'],
                            cwd=tmp_path.parent, check=True, capture_output=True, text=True)
    for flag in ('--workers', '--precision', '--families', '--out-dir', '--cache-dir',
                 '--warm-root', '--train-only', '--merge-only'):
        assert flag in result.stdout


def write_warm_checkpoint(root, version, index, scores, d):
    folder = root / f'multi_asset_v{version}'
    folder.mkdir(exist_ok=True)
    name = v.WARM_FAMILIES[version][index]
    path = folder / f'{name}_preds.npz'
    module = {24: v.v24, 26: v.v26, 27: v.v27}[version]
    if version == 24:
        seeds = module.SEEDS_BASE
    else:
        seeds = module.FAMILIES[index][1]
    meta = dict(seeds=len(seeds), seed_list=list(seeds))
    if version == 27:
        meta.update(training=v.v27._training_signature(name, v.YEARS, 'fp32'), data_sha256=v._data_id(d))
        v.v27._save_checkpoint(path, scores, meta)
    else:
        if version == 26:
            meta['data_sha256'] = v._data_id(d)
        np.savez(path, ts=scores[0], xs=scores[1], wc=scores[2], meta=json.dumps(meta))
    return path


def test_warm_loading_rejects_invalid_archives(tmp_path, synthetic):
    shape = synthetic['mask'].shape
    scores = tuple(synthetic['struct_ts'] for _ in range(3))
    assert v._load_warm_predictions(tmp_path, shape, synthetic) == {}
    v24_path = write_warm_checkpoint(tmp_path, 24, 0, scores, synthetic)
    write_warm_checkpoint(tmp_path, 26, 0, tuple(s[:-1] for s in scores), synthetic)
    v27_path = write_warm_checkpoint(tmp_path, 27, 2, scores, synthetic)
    assert set(v._load_warm_predictions(tmp_path, shape, synthetic)) == {'V24_Fam1', 'V27_Fam3'}
    v27_path.with_suffix('.npz.sha256').unlink()
    v24_path.write_bytes(b'corrupt')
    assert v._load_warm_predictions(tmp_path, shape, synthetic) == {}


def test_merge_only_registered_report(tmp_path, monkeypatch, synthetic):
    monkeypatch.setattr(v, 'load_u120_v28', lambda _: synthetic)
    monkeypatch.setattr(v, 'train_v28_gpu', lambda *_a, **_kw: pytest.fail('merge invoked training'))
    out = tmp_path / 'v28'
    out.mkdir()
    ts, xs = synthetic['struct_ts'], synthetic['struct_xs']
    cold_scores, warm_scores = {}, {}
    for i, (factory, seeds, options) in enumerate(v.FAMILIES):
        name = factory.__name__
        scores = (ts + .1 * i * xs, xs - .15 * i * ts, xs + .1 * i * ts)
        cold_scores[name] = scores
        meta = dict(training=v._training_signature(name, v.YEARS, 'fp32', **options),
                    params=sum(p.numel() for p in factory().parameters()), data_sha256=v._data_id(synthetic),
                    seeds=len(seeds), seed_list=list(seeds))
        v._save_checkpoint(out / f'{name}_preds.npz', scores, meta)

    for version in (24, 26, 27):
        for i in range(4):
            factor = (version - 25) * .4 + i * .35
            scores = (-ts + factor * xs, factor * xs + .2 * ts, xs - .5 * factor * ts)
            warm_scores[f'V{version}_Fam{i+1}'] = scores
            write_warm_checkpoint(tmp_path, version, i, scores, synthetic)

    first = out / f'{next(iter(cold_scores))}_preds.npz'
    before = {file: file.read_bytes() for file in out.glob('*.npz*')}
    seeds = v.FAMILIES[0][1]
    scores, meta = v._load_checkpoint(first, synthetic, seeds)
    v._save_checkpoint(first, scores, dict(meta, training=dict(meta['training'], version='v27')))
    args = ['--merge-only', '--out-dir', str(out), '--warm-root', str(tmp_path)]
    with pytest.raises(ValueError, match='registered training protocol'):
        v.main(args)
    assert not (out / 'v28_compact.json').exists()
    for path in (first, first.with_suffix('.npz.sha256')):
        path.write_bytes(before[path])

    v.main(args)
    assert all(path.read_bytes() == payload for path, payload in before.items())
    compact = out / 'v28_compact.json'
    assert_receipt(compact)
    report = json.loads(compact.read_bytes())
    assert report == json.loads((out / 'results/unified_120_v28_results.json').read_bytes())
    assert report['crossgen_seed_counts'] == dict.fromkeys(warm_scores, 8)

    models = report['models']
    pools = {
        'WtEns_V28_32S': (),
        'WtEns_MultiResPool_40S': ('V27_Fam3',),
        'WtEns_CleanEvenFactorPool_72S': ('V26_Fam2', 'V26_Fam4', 'V27_Fam1', 'V27_Fam3', 'V27_Fam4'),
        'WtEns_AllWarm_128S': tuple(warm_scores),
    }
    for prefix in pools:
        for variant in (*v.ENSEMBLE, v.HYBRID, v.META, v.META_EB):
            assert models[f'{prefix}_{variant}']['monthly_rets_1x']
    for name in cold_scores:
        for variant in v.INDIVIDUAL:
            assert models[f'{name}_{variant}']['monthly_rets_1x']
    primaries = ['WtEns_V28_32S_PilNet', 'WtEns_V28_32S_ClustBlockDiag']
    assert report['pre_registered_primaries'] == primaries
    for name, tag in zip(primaries, ('PRIMARY_SR', 'PRIMARY_CALMAR')):
        assert models[name]['pre_registered_primary'] == tag
        audit = report['dsr_audit'][name]
        assert set(audit) == {'full', '2019_2022', '2023_2026', '2025_2026'}
        assert set(audit['full']['total']['n_eff']) == {'50', '150', '300'}
        assert set(audit['full']['ex_spy']['n_eff']) == {'50', '150', '300'}
    for field in ('inter_family_corr_ema045', 'inter_family_corr_primary'):
        assert np.asarray(report[field]['matrix']).shape == (4, 4)

    # Rebuild representative pool, hybrid, and both meta weights from raw member weights.
    all_scores = dict(cold_scores, **warm_scores)
    component_variants = ('PilNet', 'ClustBlockDiag', 'EBHier_PilNet', 'EBHier_BlockDiag')
    weights = {key: {variant: v.compute_weights_v28(synthetic, *scores, **v.WEIGHT_VARIANTS[variant])
                     for variant in component_variants}
               for key, scores in all_scores.items()}
    for prefix, warm_names in pools.items():
        members = [weights[key] for key in (*cold_scores, *warm_names)]
        pilnet, blockdiag = (np.mean([w[key] for w in members], axis=0) for key in component_variants[:2])
        for variant, w in (('ClustBlockDiag', blockdiag), (v.HYBRID, .60 * pilnet + .40 * blockdiag)):
            expected = v.eval_weight_matrix(synthetic, w)
            assert models[f'{prefix}_{variant}']['cost1']['sharpe'] == pytest.approx(expected['cost1']['sharpe'])
        for suffix, variants in ((v.META, component_variants[:2]), (v.META_EB, component_variants[2:])):
            expected = v.causal_meta_weight_blend(synthetic, [w[key] for w in members for key in variants])
            assert models[f'{prefix}_{suffix}'] == json.loads(json.dumps(expected))
