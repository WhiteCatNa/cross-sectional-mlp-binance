"""Unit and adversarial tests for Opt-10 Promotion Gatekeeper (`promotion_gate.py`)."""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent10_validation_gate.promotion_gate import (
    GateConfig,
    _fast_eval_weight_matrix,
    _load_weight_from_npz,
    compute_cscv_pbo,
    compute_romano_wolf_stepm,
    evaluate_candidate,
    scan_trial_ledger,
    verify_transform_callable_invariants,
    verify_weight_callable_invariants,
)


def _load_u16_4h_bundle():
    bpath = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz'
    if not bpath.is_file():
        pytest.skip('Frozen u16 4h bundle not present')
    return load_crypto_bundle(cache_path=bpath)


# ---------------------------------------------------------------------------
# 1. CSCV / PBO Exactness & Null/Signal Properties
# ---------------------------------------------------------------------------

def test_cscv_purged_and_standard_match_bruteforce():
    rng = np.random.default_rng(42)
    K, S, L = 6, 8, 80
    T = S * L
    R = rng.normal(0.0002, 0.01, size=(K, T))
    names = [f'm{i}' for i in range(K)]

    for purge in (0, 20):
        res = compute_cscv_pbo(R, names, n_blocks=S, purge_bars=purge, bars_per_year=BARS_PER_YEAR)
        assert res['n_combinations'] == math.comb(S, S // 2)
        assert res['exact_enumeration'] is True

        # Brute-force recomputation for all C(8,4)=70 splits
        half_p = purge // 2
        ann = math.sqrt(float(BARS_PER_YEAR))
        logits_bf = []
        for comb in itertools.combinations(range(S), S // 2):
            comb_set = set(comb)
            is_idx, oos_idx = [], []
            for b in range(S):
                s0, s1 = b * L, (b + 1) * L
                if b in comb_set:
                    l_cut = s0 + (half_p if (b > 0 and (b - 1) not in comb_set) else 0)
                    r_cut = s1 - (half_p if (b < S - 1 and (b + 1) not in comb_set) else 0)
                    is_idx.extend(range(l_cut, r_cut))
                else:
                    l_cut = s0 + (half_p if (b > 0 and (b - 1) in comb_set) else 0)
                    r_cut = s1 - (half_p if (b < S - 1 and (b + 1) in comb_set) else 0)
                    oos_idx.extend(range(l_cut, r_cut))
            r_is = R[:, is_idx]
            r_oos = R[:, oos_idx]
            sr_is = np.mean(r_is, axis=1) / np.std(r_is, axis=1, ddof=1) * ann
            sr_oos = np.mean(r_oos, axis=1) / np.std(r_oos, axis=1, ddof=1) * ann
            n_star = int(np.argmax(sr_is))
            val = sr_oos[n_star]
            rank = float(np.sum(sr_oos < val) + 0.5 * (np.sum(sr_oos == val) + 1.0))
            om = rank / (K + 1.0)
            logits_bf.append(math.log(om / (1.0 - om)))

        pbo_bf = float(np.mean(np.asarray(logits_bf) < 0.0))
        assert abs(res['pbo'] - round(pbo_bf, 5)) < 1e-12
        assert abs(res['logit_distribution']['mean'] - round(float(np.mean(logits_bf)), 4)) < 1e-12


def test_cscv_null_vs_signal_separation():
    rng = np.random.default_rng(123)
    K, T = 24, 1600
    names = [f's{i}' for i in range(K)]

    # Pure IID noise -> PBO near 0.50
    R_null = rng.normal(0.0, 0.01, size=(K, T))
    res_null = compute_cscv_pbo(R_null, names, n_blocks=16, max_combos=1000, seed=7)
    assert 0.35 <= res_null['pbo'] <= 0.65
    assert res_null['degradation_regression']['slope'] < 0.2

    # One dominant true signal + 23 noise -> PBO near 0
    R_sig = rng.normal(0.0, 0.01, size=(K, T))
    R_sig[0] = rng.normal(0.0025, 0.01, size=T)
    res_sig = compute_cscv_pbo(R_sig, names, n_blocks=16, max_combos=1000, seed=7)
    assert res_sig['pbo'] < 0.05
    assert res_sig['logit_distribution']['quantiles']['q50'] > 2.0
    assert res_sig['winner_forensics'][0]['model'] == 's0'


# ---------------------------------------------------------------------------
# 2. Romano-Wolf StepM FWER Properties
# ---------------------------------------------------------------------------

def test_romano_wolf_stepm_fwer_and_power():
    rng = np.random.default_rng(99)
    K, T = 16, 2000
    names = [f'm{i}' for i in range(K)]

    # Pure null: FWER controlled
    D_null = rng.normal(0.0, 0.01, size=(K, T))
    rw_null = compute_romano_wolf_stepm(D_null, names, mean_block=20.0, n_reps=1000, seed=11)
    assert rw_null['n_sig_tstat_01'] == 0
    # Verify monotonic step-down ordering by t_stat_hac
    ordered = sorted(rw_null['models'].values(), key=lambda x: -x['t_stat_hac'])
    pvals = [x['p_rw_tstat'] for x in ordered]
    assert all(pvals[i] <= pvals[i + 1] + 1e-9 for i in range(len(pvals) - 1))

    # 2 strong signals + 14 noise
    D_mix = rng.normal(0.0, 0.01, size=(K, T))
    D_mix[0] = rng.normal(0.0018, 0.01, size=T)
    D_mix[1] = rng.normal(0.0015, 0.01, size=T)
    rw_mix = compute_romano_wolf_stepm(D_mix, names, mean_block=20.0, n_reps=1000, seed=11)
    assert rw_mix['models']['m0']['p_rw_tstat'] < 0.01
    assert rw_mix['models']['m1']['p_rw_tstat'] < 0.01
    assert rw_mix['n_sig_tstat_05'] >= 2
    assert rw_mix['n_sig_tstat_05'] <= 4


# ---------------------------------------------------------------------------
# 3. Callable Invariant Verifier (Causality, Odd-Symmetry, Permutation)
# ---------------------------------------------------------------------------

def test_callable_invariants_pass_and_catch_violations():
    bundle = _load_u16_4h_bundle()

    def clean_fn(b):
        # Strictly causal, sign-odd, coin-permutation-equivariant zero-centered signal
        raw = np.where(b.alive, 0.04 * np.tanh(b.X_odd[:, :, 0]), 0.0).astype(np.float32)
        n_a = np.maximum(np.sum(b.alive, axis=1, keepdims=True), 1.0).astype(np.float32)
        mu = np.sum(raw, axis=1, keepdims=True) / n_a
        return np.where(b.alive, raw - mu, 0.0).astype(np.float32)

    inv_ok = verify_weight_callable_invariants(clean_fn, bundle, t0=8000)
    assert inv_ok['caus_max_abs_diff'] == 0.0
    assert inv_ok['odd_max_abs_diff'] == 0.0
    assert inv_ok['perm_max_abs_diff'] <= 1e-6

    def leaky_fn(b):
        w = clean_fn(b)
        # Deliberate future leakage: uses mean of future bar 9000 at bar 100
        w[100] = w[100] + 0.01 * b.ret1[9000]
        return w

    inv_leak = verify_weight_callable_invariants(leaky_fn, bundle, t0=8000)
    assert inv_leak['caus_max_abs_diff'] > 1e-4

    def biased_fn(b):
        return np.where(b.alive, clean_fn(b) + np.float32(0.02), 0.0).astype(np.float32)

    inv_odd = verify_weight_callable_invariants(biased_fn, bundle, t0=8000)
    assert inv_odd['odd_max_abs_diff'] > 0.01

    def non_perm_fn(b):
        w = clean_fn(b)
        w[:, 0] *= 2.0  # Breaks coin permutation equivariance
        return w

    inv_perm = verify_weight_callable_invariants(non_perm_fn, bundle, t0=8000)
    assert inv_perm['perm_max_abs_diff'] > 1e-4


# ---------------------------------------------------------------------------
# 4. Fast Evaluator vs Canonical Parity & 8-Point Gate Adversarial Checks
# ---------------------------------------------------------------------------

def test_fast_evaluator_matches_canonical_and_gate_verdicts():
    bundle = _load_u16_4h_bundle()
    ckpt = NEXT_CKPT_ROOT / 'v16' / 'V16_WtEns_48S_ValGated_Raw_oos.npz'
    if not ckpt.is_file():
        pytest.skip('V16_WtEns_48S_ValGated_Raw checkpoint not present')
    w = _load_weight_from_npz(ckpt)

    fast_m, _ = _fast_eval_weight_matrix(bundle, w, timeframe='4h')
    canon_m = eval_crypto_weight_matrix(bundle, w)

    assert abs(fast_m['sr_0x'] - canon_m['stress_and_breadth']['sharpe_4h_0x']) < 1e-4
    assert abs(fast_m['sr_1x'] - canon_m['cost1']['sharpe_4h']) < 1e-4
    assert abs(fast_m['sr_2x'] - canon_m['cost2']['sharpe_4h']) < 1e-4
    assert abs(fast_m['sr_3x'] - canon_m['stress_and_breadth']['sharpe_4h_3x']) < 1e-4
    assert abs(fast_m['break_even_x'] - canon_m['stress_and_breadth']['break_even_x']) < 2e-3
    assert abs(fast_m['ann_ret_pct'] - canon_m['cost1']['ann_ret_pct']) < 0.02
    assert abs(fast_m['mdd_pct'] - canon_m['cost1']['mdd_pct']) < 0.02
    assert abs(fast_m['calmar'] - canon_m['cost1']['calmar']) < 0.01
    assert abs(fast_m['ex_trx_1x_sr'] - canon_m['stress_and_breadth']['ex_trx_1x_sr']) < 1e-4
    assert fast_m['pos_coins'] == canon_m['stress_and_breadth']['pos_coins']
    assert abs(fast_m['bear_sr_1x'] - canon_m['bear_sr_1x']) < 1e-4
    assert abs(fast_m['jul_aug_2026_sr'] - canon_m['subperiods_6']['26JulAug']['sharpe_4h_1x']) < 1e-4
    assert abs(fast_m['c0_audit']['max_abs_net'] - canon_m['risk_and_bias_audit']['max_abs_net']) < 1e-4

    # Certified V16 clean ensemble should PASS all 8 gates
    res_pass = evaluate_candidate(
        w,
        bundle,
        name='V16_WtEns_48S_ValGated_Raw',
        source_agent='V16_ensemble',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=400,
        rw_p_1x=0.002,
        rw_p_2x=0.004,
        full_canonical=False,
    )
    assert res_pass['verdict'] == 'PASS', f"Expected PASS, got {res_pass['verdict']} fails={res_pass['hard_fails']} cautions={res_pass['cautions']}"

    # Static unverified .npz (no callable, no v_gen cert) MUST NOT silently PASS (capped at CONDITIONAL)
    res_static = evaluate_candidate(
        w,
        bundle,
        name='static_unverified',
        source_agent='agent07_test',
        boot_reps=400,
        rw_p_1x=0.002,
        full_canonical=False,
    )
    assert res_static['verdict'] == 'CONDITIONAL'
    assert 'gate1_causality' in res_static['cautions']
    assert 'gate2_odd_symmetry' in res_static['cautions']

    # Inject net exposure violation (mn > 0.05) -> REJECT on Gate 3
    w_net_bad = w.copy()
    w_net_bad[-100:, :] += 0.01  # +0.16 net across 16 coins
    res_net = evaluate_candidate(
        w_net_bad,
        bundle,
        name='net_violator',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=400,
        full_canonical=False,
    )
    assert res_net['verdict'] == 'REJECT'
    assert 'gate3_hard_c0' in res_net['hard_fails']

    # Inject pre-OOS non-zero weight -> REJECT on Gate 1 & Gate 3
    w_pre_bad = w.copy()
    w_pre_bad[100, 0] = 0.05
    res_pre = evaluate_candidate(
        w_pre_bad,
        bundle,
        name='pre_oos_violator',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=400,
        full_canonical=False,
    )
    assert res_pre['verdict'] == 'REJECT'
    assert 'gate1_causality' in res_pre['hard_fails']
    assert 'gate3_hard_c0' in res_pre['hard_fails']

    # Exaggerated claimed metrics -> flagged in claim_audit
    res_claim = evaluate_candidate(
        w,
        bundle,
        name='claim_inflator',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        claimed_metrics={'sr_1x': 3.50, 'calmar': 9.9},
        boot_reps=400,
        rw_p_1x=0.002,
        full_canonical=False,
    )
    assert res_claim['claim_audit']['claims_verified'] is False
    assert 'claim_discrepancy' in res_claim['cautions']


def test_transform_callable_invariants_and_trial_ledger():
    bundle = _load_u16_4h_bundle()
    T, N = bundle.ret1.shape
    rng = np.random.default_rng(7)
    w_in = np.where(bundle.alive, rng.normal(0.0, 0.03, size=(T, N)), 0.0).astype(np.float32)

    def clean_transform(b, w):
        return np.where(b.alive, np.clip(0.5 * w, -0.18, 0.18), 0.0).astype(np.float32)

    inv = verify_transform_callable_invariants(clean_transform, bundle, w_in, t0=8000)
    assert inv['caus_max_abs_diff'] == 0.0
    assert inv['odd_max_abs_diff'] == 0.0
    assert inv['perm_max_abs_diff'] == 0.0

    def leaky_transform(b, w):
        out = clean_transform(b, w)
        out[100] = out[100] + 0.1 * w[9000]
        return out

    inv_bad = verify_transform_callable_invariants(leaky_transform, bundle, w_in, t0=8000)
    assert inv_bad['caus_max_abs_diff'] > 1e-4

    ledger = scan_trial_ledger()
    assert ledger['prior_v1_v6_trials'] == 34
    assert ledger['v7_v16_live_models'] == 118
    assert ledger['hourly_1h_mode_a_trials'] >= 18
    assert ledger['hourly_1h_mode_b_trials'] >= 3
    assert ledger['n_nominal_total'] >= 173


def test_gate8_frequency_invariance_1h_vs_4h():
    from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal

    if not DEFAULT_1H_BUNDLE_PATH.is_file():
        pytest.skip('Frozen 1h bundle not present')
    b4 = _load_u16_4h_bundle()
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    ckpt = NEXT_CKPT_ROOT / 'v16' / 'V16_WtEns_48S_ValGated_Raw_oos.npz'
    if not ckpt.is_file():
        pytest.skip('V16_WtEns_48S_ValGated_Raw not present')
    w4 = _load_weight_from_npz(ckpt)
    w1 = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)

    r4 = evaluate_candidate(
        w4, b4, name='ref4h', timeframe='4h',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=200, full_canonical=False,
    )
    r1 = evaluate_candidate(
        w1, b1, name='ref1h', timeframe='1h',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=200, full_canonical=False,
    )
    g8_4 = r4['gates']['gate8_tail_and_plateau_stability']
    g8_1 = r1['gates']['gate8_tail_and_plateau_stability']
    assert g8_1['noise5_retention_ratio'] >= 0.92, f"1h fill-noise retention regressed: {g8_1['noise5_retention_ratio']}"
    assert g8_1['kurt'] < 50.0 and abs(g8_1['kurt'] - g8_4['kurt']) / max(g8_4['kurt'], 1.0) < 0.35, (
        f"4h-equiv kurtosis mismatch: 1h={g8_1['kurt']} vs 4h={g8_4['kurt']}"
    )
    assert r1['verdict'] == 'PASS', f"Step-held PASS 4h strategy should also PASS on 1h, got {r1['verdict']} fails={r1['hard_fails']} caut={r1['cautions']}"


def test_fast_cbb_matches_reference_exact():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent10_validation_gate.promotion_gate import (
        BARS_PER_YEAR,
        BARS_PER_YEAR_1H,
        _fast_cbb_sharpe_cis,
        compute_circular_block_bootstrap_cis,
        make_circular_block_indices,
    )

    rng = np.random.default_rng(1234)
    r1 = rng.normal(0.00025, 0.003, size=5844)
    r2 = rng.normal(0.00020, 0.003, size=5844)
    idx = make_circular_block_indices(5844, block_bars=42, n_reps=300, seed=42)
    ref = compute_circular_block_bootstrap_cis(r1, r2, block_bars=42, n_reps=300, seed=42, indices=idx)
    fast = _fast_cbb_sharpe_cis(r1, r2, block_bars=42, n_reps=300, seed=42, indices=idx, bars_per_year=BARS_PER_YEAR)
    for k in ('sr_1x', 'sr_2x'):
        assert abs(fast[k]['boot_mean'] - ref[k]['boot_mean']) <= 1e-4
        assert abs(fast[k]['boot_se'] - ref[k]['boot_se']) <= 1e-4
        assert abs(fast[k]['ci95'][0] - ref[k]['ci95'][0]) <= 1e-4
        assert abs(fast[k]['ci95'][1] - ref[k]['ci95'][1]) <= 1e-4
        assert abs(fast[k]['p_gt_0'] - ref[k]['p_gt_0']) <= 1e-4
    fast_1h = _fast_cbb_sharpe_cis(r1, r2, block_bars=42, n_reps=300, seed=42, indices=idx, bars_per_year=BARS_PER_YEAR_1H)
    assert abs(fast_1h['sr_1x']['boot_mean'] - 2.0 * fast['sr_1x']['boot_mean']) <= 2e-4



