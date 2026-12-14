"""Ultra-Fast Cloud-Rule-V4 Compliant Unit & Synthetic Smoke Suite for V18 Grand Synthesis (Round 2).

ZERO real-bundle loading, ZERO heavy compute on Mac!
Uses ONLY tiny synthetic shapes (`T <= 28, N <= 6`) so full verification completes quickly on CPU:
  1. `py_compile` / `compile()` preflight across ALL V18 package files + strict isolation audit.
  2. `Opt-16` data-firewall & symbol-resolution check on `agent11_v18_integrator/colab_bench_spec.json`.
  3. All 15/15 V18 sibling modules discovered & available + disjoint V18 seeds + 5 orthogonal families.
  4. Exact `0.00e+00` FP32 sign-odd actor, sign-even structurally-monotone 10-quantile critic,
     temporal causal prefix invariance, dead-coin leak, `< 1e-5` perm equivariance, AND Opt-13
     Missing-OI / `full_micro_outage` sanitizer resilience across ALL 5 families (68o/43e FactorIsolatedV18)
     + legacy `v17_grand` A/B check.
  5. Tiny synthetic (`T=28, N=6`) end-to-end training step (`FactorIsolatedV18Actor` + `MonotoneQuantileCriticV18`
     + `Opt-04` V18 DG + `Opt-05` V18 SHAC + `RewardHealthMonitor` + `Opt-15` causal static-bias loss),
     BTC-absent `btc_ref_ret1` shared panel cache isolation, Opt-04 R9 batched rank parity & DG-ValGate.
  6. Native Opt-12/14/15/18/07/08 post-policy & ensemble pipeline (`0.00e+00` sign-odd, causal, Hard C0,
     strict scale-down-only `<= 1.0x`, Opt-14 Carry/Basis Specialist pillar).
  7. `colab_v18_launcher.py` allowlist tarball + clean-directory isolated import-closure + chunked SHA-256!
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import (
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    CryptoFoldSplit,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    compute_causal_dg_seed_weights,
    sym_odd_rank_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.colab_v18_launcher import (
    AGENT11_DIR,
    prepare_v18_colab_artifacts,
    preflight_compile_v18,
    reassemble_chunked_download,
    write_chunked_download_manifest,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu import (
    CVaRSHACConfigV18,
    DOMAIN_SHIFT_MASK_MICRO4_IDX,
    FastV18CryptoEnv,
    PROTECTED_EVEN_FILM_IDX,
    apply_momentum_crash_shield_causal,
    apply_scale_down_only_tail_control,
    apply_static_bias_neutralizer_causal,
    build_opt14_carry_basis_specialist_pillar,
    build_v18_actor,
    build_v18_critic,
    build_v18_universal_stream_layout,
    compute_v18_physics_panels,
    deterministic_rollout_v18_actor,
    discover_v18_sibling_modules,
    enforce_exact_fp32_v18,
    probe_v18_grand_invariants,
    resolve_v18_state_dims,
    train_cvar_shac_v18_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.train_v18_gpu import (
    SEEDS_V18_GPU,
    V18_FAMILIES,
    _ensure_v18_shared_panels,
    build_v18_pure_and_crossgen_ensembles,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
    _extract_spec_symbol_refs,
    _resolve_dotted_ref,
    audit_spec_data_firewall,
)


def _make_tiny_synthetic_bundle(T: int = 28, N: int = 6, *, btc_absent: bool = False, seed: int = 2026) -> CryptoMarketBundle:
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2023-01-01', periods=T, freq='4h')
    syms = [f'ALT{i}USDT' for i in range(N)] if btc_absent else (['BTCUSDT'] + [f'ALT{i}USDT' for i in range(1, N)])
    alive = np.ones((T, N), dtype=bool)
    if N >= 5:
        alive[:5, -1] = False
    ret1 = rng.normal(0.0, 0.015, size=(T, N)).astype(np.float32) * alive
    funding = rng.normal(0.0, 0.0004, size=(T, N)).astype(np.float32) * alive
    vol_ref = (rng.uniform(0.01, 0.03, size=(T, N)).astype(np.float32)) * alive + (~alive) * 0.015
    v6 = (vol_ref * rng.uniform(0.8, 1.4, size=(T, N)).astype(np.float32)) * alive + (~alive) * 0.015
    btc_beta = (rng.uniform(0.5, 1.3, size=(T, N)).astype(np.float32)) * alive
    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        d = np.maximum(vol_ref[t], 1e-3)
        c = 0.25 * np.outer(d, d) + 0.75 * np.diag(d * d)
        cov[t] = c.astype(np.float32)
    X_odd = (rng.normal(0.0, 0.8, size=(T, N, MARKET_ODD_DIM)).astype(np.float32)) * alive[:, :, None]
    X_even = (rng.uniform(0.1, 1.2, size=(T, N, MARKET_EVEN_DIM)).astype(np.float32)) * alive[:, :, None]
    b = CryptoMarketBundle(
        timestamps=ts, symbols=syms, btc_idx=-1 if btc_absent else 0,
        alive=alive, ret1=ret1, funding=funding, vol_ref=vol_ref, v6=v6,
        btc_beta=btc_beta, cov_shrunk=cov, X_odd=X_odd, X_even=X_even,
        data_sha256='synthetic_v18_tiny_sha256_000000',
    )
    if btc_absent:
        setattr(b, 'btc_ref_ret1', rng.normal(0.0, 0.012, size=(T,)).astype(np.float32))
    return b


def test_v18_compile_preflight_isolation_and_opt16_spec_firewall():
    checked = preflight_compile_v18()
    for req in ('__init__.py', 'models_v18_gpu.py', 'train_v18_gpu.py', 'colab_v18_launcher.py', 'test_v18_gpu.py'):
        assert req in checked, checked

    # Strict isolation: ZERO references to forbidden audit directories or lockbox tokens
    bad_tokens = [
        bytes.fromhex(h).decode()
        for h in ['626c696e645f6f6f735f6175646974', '6f7665726669745f6175646974', '323032363132', '756e7365656e3136']
    ]
    for p in sorted(list(AGENT11_DIR.glob('*.py')) + list(AGENT11_DIR.glob('*.json'))):
        txt = p.read_text(encoding='utf-8')
        for tok in bad_tokens:
            assert re.search(tok, txt, re.IGNORECASE) is None, f'Forbidden token {tok!r} in {p.name}'

    # Opt-16 Firewall + Symbol-Resolution Check on `colab_bench_spec.json`
    spec_path = AGENT11_DIR / 'colab_bench_spec.json'
    assert spec_path.is_file()
    spec_data = json.loads(spec_path.read_text(encoding='utf-8'))
    fw = audit_spec_data_firewall(spec_data, 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent11_v18_integrator/colab_bench_spec.json')
    assert fw['ok'] is True, fw
    for ref in _extract_spec_symbol_refs(spec_data):
        ok, msg = _resolve_dotted_ref('agent11_v18_integrator', ref)
        assert ok, f'Unresolved spec ref {ref}: {msg}'


def test_v18_all_15_siblings_bound_disjoint_seeds_and_disjoint_4tower_layout():
    reg = discover_v18_sibling_modules()
    missing = [k for k, v in reg.items() if not v['available']]
    assert not missing, f'Missing V18 sibling bindings: {missing}'

    assert len(SEEDS_V18_GPU) == 12 and len(set(SEEDS_V18_GPU)) == 12
    assert not (set(SEEDS_V18_GPU) & set(range(11313, 12500)))
    assert len(V18_FAMILIES) == 5 and len({f.name for f in V18_FAMILIES}) == 5
    # Disjoint 4-tower layout validation for BOTH 68o/43e (v18_universal) & 67o/42e (v17_v4)
    lay_u = build_v18_universal_stream_layout(odd_dim=68, even_dim=43, feature_mode='v18_universal')
    lay_u.validate_disjoint()
    assert len(lay_u.idx_nonbasis) == 10 and set(lay_u.idx_nonbasis) == set(range(54, 64))
    assert set(lay_u.idx_carry) >= {64, 65, 66, 67}
    assert set(PROTECTED_EVEN_FILM_IDX).issubset(set(lay_u.idx_xs_even))
    lay_17 = build_v18_universal_stream_layout(odd_dim=67, even_dim=42, feature_mode='v17_v4')
    lay_17.validate_disjoint()


def test_v18_exact_fp32_invariants_monotone_critic_and_missing_oi_all_5_families():
    assert enforce_exact_fp32_v18() is True
    odd_dim, even_dim = resolve_v18_state_dims(feature_mode='v18_universal')
    assert (odd_dim, even_dim) == (68, 43)

    base = CVaRSHACConfigV18(
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        odd_dim=odd_dim, even_dim=even_dim,
        d_stream=8, d_even=16, d_model=16, d_critic=16, d_temp=6, seq_len=4,
        num_envs=4, horizon=4, total_iters=1, critic_epochs=1,
    )
    for spec in V18_FAMILIES:
        sc = spec.build_shac_cfg(base, odd_dim=odd_dim, even_dim=even_dim)
        actor = build_v18_actor(sc, device='cpu', odd_dim=odd_dim, even_dim=even_dim)
        critic = build_v18_critic(sc, device='cpu', odd_dim=odd_dim, even_dim=even_dim)
        pr = probe_v18_grand_invariants(
            actor, critic, device='cpu', n_coins_list=(6, 4), seq_len=4,
            lambda_cvar=sc.lambda_cvar, feature_mode='v18_universal',
        )
        assert pr['mu_sign_odd_max_err'] == 0.0, (spec.name, pr)
        assert pr['q10_sign_even_max_err'] == 0.0, (spec.name, pr)
        assert pr['cvar_sign_even_max_err'] == 0.0, (spec.name, pr)
        assert pr['q10_monotone_non_crossing'] is True, (spec.name, pr)
        assert pr['causal_prefix_max_err'] == 0.0, (spec.name, pr)
        assert pr['dead_coin_leak_actor_max_err'] == 0.0, (spec.name, pr)
        assert pr['dead_coin_leak_critic_max_err'] == 0.0, (spec.name, pr)
        assert pr['missing_oi_sign_odd_max_err'] == 0.0, (spec.name, pr)
        assert pr['opt13_sanitized_finite'] is True, (spec.name, pr)
        assert pr['perm_max_err'] < 1e-5, (spec.name, pr)
        assert pr['exact_fp32_zero'] is True, (spec.name, pr)


def test_v18_tiny_synthetic_train_step_btc_ref_cache_batched_rank_and_dg_valgate(tmp_path):
    b_std = _make_tiny_synthetic_bundle(T=28, N=6, btc_absent=False, seed=42)
    b_alt = _make_tiny_synthetic_bundle(T=28, N=5, btc_absent=True, seed=99)

    # 1. Opt-03 V18 universal (68o/43e) & V17 v4 (67o/42e) BTC-absent causality + btc_ref_ret1 cache isolation
    do_u, de_u = compute_v18_physics_panels(b_alt, feature_mode='v18_universal')
    assert (do_u.shape[-1], de_u.shape[-1]) == (26, 13)
    ref_ext = getattr(b_alt, 'btc_ref_ret1')
    spec_v17_compat = V18_FAMILIES[0]
    p_ref = _ensure_v18_shared_panels(
        b_alt, spec_v17_compat, spec_v17_compat.build_env_cfg(), 'u_alt',
        odd_dim=MARKET_ODD_DIM + 2 + do_u.shape[-1], even_dim=MARKET_EVEN_DIM + 6 + de_u.shape[-1],
        btc_ref_ret1=ref_ext, cache_dir=tmp_path / 'pcache',
    )
    assert float(np.max(np.abs(np.load(p_ref[2]) - do_u))) == 0.0
    b_alt_noref = CryptoMarketBundle(
        timestamps=b_alt.timestamps, symbols=list(b_alt.symbols), btc_idx=-1,
        alive=b_alt.alive.copy(), ret1=b_alt.ret1.copy(), funding=b_alt.funding.copy(),
        vol_ref=b_alt.vol_ref.copy(), v6=b_alt.v6.copy(), btc_beta=b_alt.btc_beta.copy(),
        cov_shrunk=b_alt.cov_shrunk.copy(), X_odd=b_alt.X_odd.copy(), X_even=b_alt.X_even.copy(),
        data_sha256=b_alt.data_sha256,
    )
    p_noref = _ensure_v18_shared_panels(
        b_alt_noref, spec_v17_compat, spec_v17_compat.build_env_cfg(), 'u_alt',
        odd_dim=MARKET_ODD_DIM + 2 + do_u.shape[-1], even_dim=MARKET_EVEN_DIM + 6 + de_u.shape[-1],
        btc_ref_ret1=None, cache_dir=tmp_path / 'pcache',
    )
    assert p_ref[2] != p_noref[2], 'Cache key must distinguish btc_ref_ret1 vs None!'

    # 2. Opt-04 R9 batched rank exact 0.00e+00 parity vs scalar rank
    gen = torch.Generator().manual_seed(7)
    x_t = torch.randn((3, 6, 8), generator=gen, dtype=torch.float32)
    al_t = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.float32)
    rk_b = sym_odd_rank_batched(x_t, al_t, scale_mode='core_env')
    for c in range(8):
        assert float((rk_b[:, :, c] - sym_odd_rank_torch(x_t[:, :, c], al_t, scale_mode='core_env')).abs().max().item()) == 0.0

    # 3. Tiny synthetic 1-iter V18 training step (FactorIsolatedV18 + MonotoneCritic + Opt-04/05/15!)
    odd_dim, even_dim = resolve_v18_state_dims(b_std, feature_mode='v18_universal')
    spec = V18_FAMILIES[0]
    base = CVaRSHACConfigV18(
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        odd_dim=odd_dim, even_dim=even_dim,
        d_stream=8, d_even=16, d_model=16, d_critic=16, d_temp=6, seq_len=4,
        num_envs=4, horizon=4, total_iters=1, critic_epochs=1,
    )
    sc = spec.build_shac_cfg(base, odd_dim=odd_dim, even_dim=even_dim)
    ec, rc = spec.build_env_cfg(), spec.build_reward_cfg()
    sp = CryptoFoldSplit(refit='tiny_f0', train_start=0, train_end=16, val_start=16, val_end=22, test_start=22, test_end=28)
    actor, critic, flog = train_cvar_shac_v18_fold_seed(b_std, b_std, sp, ec, rc, sc, seed=13131, device='cpu')
    w_test = flog['w_test_oos']
    assert w_test.shape == (6, 6) and np.all(np.isfinite(w_test))
    assert float(np.max(np.abs(w_test))) <= 0.1801
    assert float(np.max(np.sum(np.abs(w_test), axis=1))) <= 2.0005
    assert float(np.max(np.abs(np.sum(w_test, axis=1)))) <= 0.0501
    assert flog['critic_q_cross_rate_end'] == 0.0, 'MonotoneQuantileCriticV18 must have exact 0.0 crossing rate!'
    assert 'health_summary' in flog

    # 4. Missing-OI & Opt-13 live-sanitized deterministic rollout
    env_tiny = FastV18CryptoEnv(
        b_std, env_cfg=ec, reward_cfg=rc, device='cpu',
        feature_mode='v18_universal', domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
    )
    w_nooi, _ = deterministic_rollout_v18_actor(actor, env_tiny, 22, 28, cfg=sc, missing_oi_eval=True, sanitize_oi_live=True)
    assert np.all(np.isfinite(w_nooi)) and float(np.max(np.abs(np.sum(w_nooi, axis=1)))) <= 0.0501

    # 5. Opt-04 R9 DG-ValGate exact sign-even invariance
    rng = np.random.default_rng(123)
    w_val = rng.normal(0.0, 0.05, size=(6, 12, 6)).astype(np.float32)
    vm = {'J': np.linspace(-0.2, 1.5, 6), 'nr2': rng.normal(0.0, 0.01, size=(6, 11))}
    a1, _ = compute_causal_dg_seed_weights(w_val, vm, b_std, 10, 22, cfg=CausalDGSeedGateConfig(rebalance_bars=6))
    b_std_neg = CryptoMarketBundle(
        timestamps=b_std.timestamps, symbols=list(b_std.symbols), btc_idx=b_std.btc_idx,
        alive=b_std.alive.copy(), ret1=-b_std.ret1, funding=-b_std.funding,
        vol_ref=b_std.vol_ref.copy(), v6=b_std.v6.copy(), btc_beta=b_std.btc_beta.copy(),
        cov_shrunk=b_std.cov_shrunk.copy(), X_odd=-b_std.X_odd, X_even=b_std.X_even.copy(),
        data_sha256=b_std.data_sha256,
    )
    a2, _ = compute_causal_dg_seed_weights(-w_val, vm, b_std_neg, 10, 22, cfg=CausalDGSeedGateConfig(rebalance_bars=6))
    assert float(np.max(np.abs(a1 - a2))) == 0.0 and abs(float(np.sum(a1)) - 1.0) < 1e-12


def test_v18_native_opt07_08_12_14_15_18_pipeline_invariants_and_c0():
    b = _make_tiny_synthetic_bundle(T=28, N=6, btc_absent=False, seed=77)
    rng = np.random.default_rng(78)
    w1 = (rng.normal(0.0, 0.07, size=(28, 6)) * b.alive).astype(np.float32)
    w2 = (rng.normal(0.0, 0.07, size=(28, 6)) * b.alive).astype(np.float32)
    b_neg = CryptoMarketBundle(
        timestamps=b.timestamps, symbols=list(b.symbols), btc_idx=b.btc_idx,
        alive=b.alive.copy(), ret1=-b.ret1, funding=-b.funding,
        vol_ref=b.vol_ref.copy(), v6=b.v6.copy(), btc_beta=b.btc_beta.copy(),
        cov_shrunk=b.cov_shrunk.copy(), X_odd=-b.X_odd, X_even=b.X_even.copy(),
        data_sha256=b.data_sha256,
    )

    # 1. Opt-15 Native Static-Bias Neutralizer exact sign-odd & Hard C0
    sb_p = apply_static_bias_neutralizer_causal(w1, b.alive, window=12, strength=0.30)
    sb_n = apply_static_bias_neutralizer_causal(-w1, b.alive, window=12, strength=0.30)
    assert float(np.max(np.abs(sb_p + sb_n))) <= 1e-6

    # 2. Opt-12 Native Momentum-Crash Shield exact sign-odd & Hard C0
    cs_p = apply_momentum_crash_shield_causal(b, w1)
    cs_n = apply_momentum_crash_shield_causal(b_neg, -w1)
    assert float(np.max(np.abs(cs_p + cs_n))) <= 1e-6

    # 3. Opt-18 Native Scale-Down-Only Tail Shield exact sign-odd, Hard C0, & gross NEVER increases!
    w_c0 = apply_static_bias_neutralizer_causal(w1, b.alive, window=12, strength=0.0)
    sd_p = apply_scale_down_only_tail_control(b, w_c0)
    sd_n = apply_scale_down_only_tail_control(b_neg, -w_c0)
    assert float(np.max(np.abs(sd_p + sd_n))) <= 1e-6
    assert float(np.max(np.sum(np.abs(sd_p), axis=1) - np.sum(np.abs(w_c0), axis=1))) <= 1e-4

    # 4. Opt-14 Native Carry/Basis Specialist Pillar exact sign-odd & Hard C0
    cb_p, cb_diag = build_opt14_carry_basis_specialist_pillar(b)
    cb_n, _ = build_opt14_carry_basis_specialist_pillar(b_neg)
    assert float(np.max(np.abs(cb_p + cb_n))) <= 1e-6
    assert 'reb_rate' in cb_diag

    # 5. Full Pure-V18 Ensemble Pipeline (Opt-07 + Opt-08 + Opt-12 + Opt-14 + Opt-15 + Opt-18) Hard C0!
    v18_map = {V18_FAMILIES[0].name: w_c0, V18_FAMILIES[2].name: apply_static_bias_neutralizer_causal(w2, b.alive, window=12, strength=0.0)}
    ens_specs, diags = build_v18_pure_and_crossgen_ensembles(b, v18_map, legacy_maps=None, n_seeds=2, include_opt14_specialist=True)
    assert len(ens_specs) >= 5
    assert 'opt08_qvol_source' in diags and 'opt14_carry_basis_diag' in diags
    for ename, arr in ens_specs:
        assert np.all(np.isfinite(arr)), ename
        assert float(np.max(np.abs(arr))) <= 0.1801, ename
        assert float(np.max(np.sum(np.abs(arr), axis=1))) <= 2.0005, ename
        assert float(np.max(np.abs(np.sum(arr, axis=1)))) <= 0.0501, ename
        assert float(np.max(np.abs(arr[~b.alive]))) == 0.0, ename


def test_v18_colab_launcher_pack_clean_import_closure_and_chunk_sha(tmp_path):
    pack_dir = tmp_path / 'pack'
    tar_path, remote_py, meta = prepare_v18_colab_artifacts(
        out_dir=pack_dir, reuse_bundles=True, only_family=0, gpu_workers=4, smoke=True
    )
    assert tar_path.is_file() and remote_py.is_file()
    assert meta['n_packaged_files'] >= 30

    bad_sub = [bytes.fromhex(h).decode() for h in ['626c696e645f6f6f735f6175646974', '6f7665726669745f6175646974']]
    with tarfile.open(tar_path, 'r:gz') as tf:
        names = tf.getnames()
    for n in names:
        for bs in bad_sub:
            assert bs not in n, f'Forbidden path in tarball: {n}'
        if 'opt_lab/' in n:
            assert not n.endswith('.npz'), f'Unexpected .npz inside opt_lab tarball: {n}'

    # Clean-directory isolated import-closure check (proves ALL 15/15 sibling modules import cleanly on Colab!)
    clean_dir = tmp_path / 'clean_extract'
    clean_dir.mkdir()
    with tarfile.open(tar_path, 'r:gz') as tf:
        tf.extractall(clean_dir)
    for rel in (
        'roles', 'roles/rsi_20261115', 'roles/rsi_20261115/rl_crypto_next',
        'roles/rsi_20261115/rl_crypto_next/hourly_1h', 'roles/rsi_20261115/rl_crypto_next/opt_lab',
    ):
        d = clean_dir / rel
        if d.is_dir():
            (d / '__init__.py').touch(exist_ok=True)
    for sub in (clean_dir / 'roles/rsi_20261115/rl_crypto_next/opt_lab').iterdir():
        if sub.is_dir() and sub.name.startswith('agent'):
            (sub / '__init__.py').touch(exist_ok=True)

    env = os.environ.copy()
    env['PYTHONPATH'] = str(clean_dir)
    res = subprocess.run(
        [
            sys.executable, '-c',
            'import roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu as m; '
            'import roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.train_v18_gpu as t; '
            'import roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.colab_v18_launcher as c; '
            'reg = m.discover_v18_sibling_modules(); '
            'assert all(v["available"] for v in reg.values()), [k for k,v in reg.items() if not v["available"]]; '
            'assert len(t.V18_FAMILIES) == 5 and m.enforce_exact_fp32_v18(); '
            'print("CLEAN_IMPORT_15_OF_15_OK")',
        ],
        cwd=str(clean_dir), env=env, capture_output=True, text=True, check=True,
    )
    assert 'CLEAN_IMPORT_15_OF_15_OK' in res.stdout

    # Chunked download manifest SHA-256 roundtrip + tamper rejection
    src_arch = tmp_path / 'dummy.tar.gz'
    src_arch.write_bytes(os.urandom(250_000))
    chunks_dir = tmp_path / 'chunks'
    m_path = write_chunked_download_manifest(src_arch, chunks_dir, chunk_bytes=64_000)
    dst_arch = tmp_path / 'reassembled.tar.gz'
    got_sha = reassemble_chunked_download(m_path, dst_arch)
    assert got_sha == hashlib.sha256(src_arch.read_bytes()).hexdigest()
    assert dst_arch.read_bytes() == src_arch.read_bytes()

    p0 = chunks_dir / 'dlpart_0000.bin'
    bad_b = bytearray(p0.read_bytes())
    bad_b[0] ^= 0xFF
    p0.write_bytes(bytes(bad_b))
    try:
        reassemble_chunked_download(m_path, tmp_path / 'bad.tar.gz')
        assert False, 'Tampered chunk should have failed SHA-256 verification!'
    except ValueError:
        pass
