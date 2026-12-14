"""Lightweight Synthetic Unit Tests for Opt-10 Promotion Gate v2.0 (Cloud Rule V4 Compliant).

Strictly synthetic (`T <= 64`, `K <= 6`, runtime `< 2s`), ZERO historical bundle or checkpoint I/O on Mac.
Verifies all 5 Anti-Overfitting Gate Upgrades:
1. Phipson-Smyth `(k+1)/(B+1)` + exact Clopper-Pearson binomial CI calibration (never `p=0.0`).
2. Strict separation of paired block-bootstrap (`boot_pos_diff_frac`, `ci95`) vs null-imposed
   Rademacher block-sign-flip permutation (`perm_p_one_sided`, `perm_p_two_sided`, `cp95`).
3. Within-cohort CSCV PBO resistance to median dilution from weak legacy anchors.
4. Mandatory UTC 4h-compounded Sharpe gate (`sr_1x_4h_equiv`, `vr_4h_over_4x1h`, `sr_1x_vr_inflation`).
5. True Cumulative Trial Ledger (`Tier A / Tier B / Tier C`) recursive nested grid/sweep counter
   across `agent{01..20}_*` (excluding `agent10_validation_gate`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent10_validation_gate.promotion_gate import (
    GATE_VERSION,
    GateConfig,
    _extract_trial_count_from_json,
    _fast_cbb_sharpe_cis,
    _fast_eval_weight_matrix,
    audit_sibling_reports,
    calibrate_hansen_spa_result,
    compare_strategies_paired_calibrated,
    compute_cscv_pbo,
    compute_effective_trials_diagnostics,
    compute_romano_wolf_stepm,
    discover_live_v_gen_records,
    evaluate_candidate,
    evaluate_disjoint_universe_transfer,
    phipson_smyth_p_and_cp_ci,
    scan_opt_lab_artifacts,
    scan_trial_ledger,
)


def test_phipson_smyth_and_clopper_pearson_exact():
    assert GATE_VERSION == 'opt10_promotion_gate_v2.3'
    # k=0 out of B=1000 must NEVER yield p=0.0; exact PS = 1/1001, CP95_lo = 0.0, CP95_hi = 1 - 0.025^(1/1000)
    c0 = phipson_smyth_p_and_cp_ci(0, 1000, alpha=0.05)
    assert abs(c0['p_phipson_smyth'] - (1.0 / 1001.0)) <= 1e-6
    assert c0['p_phipson_smyth'] > 0.0
    assert c0['cp95'][0] == 0.0
    expected_hi = 1.0 - (0.025 ** (1.0 / 1000.0))
    assert abs(c0['cp95'][1] - expected_hi) <= 1e-5

    # k=B boundary
    cmax = phipson_smyth_p_and_cp_ci(100, 100, alpha=0.05)
    assert cmax['p_phipson_smyth'] == 1.0
    assert cmax['cp95'][1] == 1.0

    # Hansen SPA calibration converts raw 0.0 -> 1/(B+1) and attaches CP95
    spa_raw = {'n_reps': 5000, 'p_spa_consistent': 0.0, 'p_rc': 0.002, 't_spa_obs': 4.8}
    spa_cal = calibrate_hansen_spa_result(spa_raw, alpha=0.05)
    assert spa_cal['p_spa_consistent'] == round(1.0 / 5001.0, 6)
    assert spa_cal['p_spa_consistent_raw'] == 0.0
    assert spa_cal['p_spa_consistent_cp95'][1] > spa_cal['p_spa_consistent']


def test_paired_bootstrap_vs_null_permutation_separation():
    rng = np.random.default_rng(2026)
    T = 64
    base = rng.normal(0.0005, 0.005, size=T)
    # Null case: candidate == base + zero-mean symmetric tiny noise
    cand_null = base + rng.normal(0.0, 0.0002, size=T)
    res_null = compare_strategies_paired_calibrated(
        cand_null, base, block_bars=4, n_reps=200, seed=42, bars_per_year=2190,
    )
    assert res_null['paired_block_bootstrap']['is_null_hypothesis_p_value'] is False
    assert res_null['null_imposed_block_signflip_permutation']['is_null_hypothesis_p_value'] is True
    assert 0.0 <= res_null['paired_block_bootstrap']['boot_pos_diff_frac'] <= 1.0
    assert res_null['null_imposed_block_signflip_permutation']['perm_p_two_sided'] >= 1.0 / 201.0
    assert res_null['null_imposed_block_signflip_permutation']['perm_p_two_sided'] > 0.05

    # Strong positive signal case: candidate adds consistent positive alpha across all blocks
    cand_sig = base + 0.006 + rng.normal(0.0, 0.0005, size=T)
    res_sig = compare_strategies_paired_calibrated(
        cand_sig, base, block_bars=4, n_reps=200, seed=42, bars_per_year=2190,
    )
    assert res_sig['delta_sr_obs'] > 5.0
    assert res_sig['paired_block_bootstrap']['boot_pos_diff_frac'] >= 0.99
    assert res_sig['paired_block_bootstrap']['ci95_lo'] > 0.0
    assert res_sig['null_imposed_block_signflip_permutation']['perm_p_one_sided'] <= 0.01
    assert res_sig['null_imposed_block_signflip_permutation']['perm_p_one_sided'] >= res_sig['null_imposed_block_signflip_permutation']['p_min_floor']
    assert res_sig['ledoit_wolf_hac_test']['lw_hac_z'] > 2.5


def test_within_cohort_cscv_exposes_median_dilution():
    rng = np.random.default_rng(77)
    T = 64
    # 4 pure-noise models around identical positive drift (no true winner -> within-cohort PBO ~ 0.5)
    common = rng.normal(0.002, 0.004, size=(1, T))
    cohort = common + rng.normal(0.0, 0.005, size=(4, T))
    # 2 weak negative legacy anchors that drag down the pooled median
    weak_anchors = rng.normal(-0.004, 0.005, size=(2, T))
    pooled = np.vstack([cohort, weak_anchors])

    c_within = compute_cscv_pbo(cohort, [f'c{i}' for i in range(4)], n_blocks=6, purge_bars=0, seed=11)
    c_pooled = compute_cscv_pbo(pooled, [f'c{i}' for i in range(4)] + ['leg0', 'leg1'], n_blocks=6, purge_bars=0, seed=11)
    # Within-cohort PBO exposes overfitting risk, whereas adding weak anchors artificially deflates full-pool PBO
    assert c_within['pbo'] > 0.30
    assert c_pooled['pbo'] < c_within['pbo'] - 0.15


def test_mandatory_utc_4h_equiv_sharpe_and_vr_guard():
    T = 64  # 16 UTC 4h bars of 1h data (4 coins)
    N = 4
    ts = pd.date_range('2024-01-01 00:00:00', periods=T, freq='1h')
    # Build strongly positively autocorrelated 1h returns (constant sign within each 4h block -> VR ~ 3.5-4.0!)
    rng = np.random.default_rng(99)
    block_ret = rng.normal(0.003, 0.006, size=(T // 4, N))
    ret1 = np.repeat(block_ret, 4, axis=0).astype(np.float64)
    # Add tiny 1h wiggle so var(1h) > 0 while VR(4h / 4*1h) >> 1.5
    ret1 += rng.normal(0.0, 0.0005, size=(T, N))

    bundle = SimpleNamespace(
        timestamps=ts,
        symbols=['BTCUSDT', 'ETHUSDT', 'TRXUSDT', 'XRPUSDT'],
        ret1=ret1,
        funding=np.zeros((T, N), dtype=np.float64),
        vol_ref=np.full((T, N), 0.01, dtype=np.float64),
        alive=np.ones((T, N), dtype=bool),
    )
    w = np.tile(np.array([[0.10, -0.10, 0.08, -0.08]], dtype=np.float32), (T, 1))
    metrics, arrays = _fast_eval_weight_matrix(bundle, w, timeframe='1h', start='2024-01-01', end='2026-09-01')

    assert 'sr_1x_4h_equiv' in metrics and 'vr_4h_over_4x1h' in metrics and 'sr_1x_vr_inflation' in metrics
    assert metrics['vr_4h_over_4x1h'] > 2.0, f"Expected VR>2.0 on positively autocorrelated 1h blocks, got {metrics['vr_4h_over_4x1h']}"
    # Native 1h sqrt(8760) Sharpe is inflated relative to exact UTC 4h-compounded Sharpe
    assert abs(metrics['sr_1x']) > abs(metrics['sr_1x_4h_equiv'])
    assert len(arrays['r4_1x']) == len(arrays['nr_1x']) // 4

    # Gate 4 must flag extreme VR inflation (> 0.40 -> FAIL) on positive inflated Sharpe
    if metrics['sr_1x_vr_inflation'] > 0.40:
        res = evaluate_candidate(
            w, bundle, name='vr_inflated_1h', timeframe='1h',
            cfg=GateConfig(max_vr_inflation_caution=0.15, max_vr_inflation_reject=0.40),
            precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
            boot_reps=100, full_canonical=False, seed=42,
        )
        assert res['gates']['gate4_statistical_significance']['hac_dsr_clock'] == 'utc_4h_compounded'
        assert res['gates']['gate4_statistical_significance']['status'] == 'FAIL'


def test_tier_abc_nested_trial_ledger_and_20agent_scan(tmp_path: Path):
    # Synthetic nested sibling reports across agent08 & agent14 (and agent10 ignored)
    a8 = tmp_path / 'agent08_exec'
    a14 = tmp_path / 'agent14_meta'
    a10 = tmp_path / 'agent10_validation_gate'
    for d in (a8, a14, a10):
        d.mkdir(parents=True)

    nested_rep = {
        'candidates': {'c1': {'sr_1x': 2.5}, 'c2': {'sr_1x': 2.6}},
        'plateau_stability_3x3': {
            'c1': {'grid_1x': {'g1': 2.4, 'g2': 2.5, 'g3': 2.6, 'g4': 2.5, 'g5': 2.4, 'g6': 2.5, 'g7': 2.6, 'g8': 2.5, 'g9': 2.4}},
            'c2': {'grid_1x': {'g1': 2.4, 'g2': 2.5, 'g3': 2.6, 'g4': 2.5}},
        },
    }
    assert _extract_trial_count_from_json(nested_rep) >= 15  # 2 candidates + 9 + 4 nested grid points!
    (a8 / 'ROUND_1_REPORT.json').write_text(json.dumps(nested_rep), encoding='utf-8')
    (a14 / 'ROUND_1_REPORT.json').write_text(json.dumps({'sweep_results': [{'sr_1x': i} for i in range(12)]}), encoding='utf-8')
    (a10 / 'ROUND_1_REPORT.json').write_text(json.dumps({'candidates': [{'sr_1x': i} for i in range(99)]}), encoding='utf-8')

    scan = scan_opt_lab_artifacts(tmp_path)
    assert 'agent08_exec' in scan['trials_by_agent']
    assert 'agent14_meta' in scan['trials_by_agent']
    assert 'agent10_validation_gate' not in scan['trials_by_agent']
    assert scan['trials_by_agent']['agent08_exec'] >= 15
    assert scan['trials_by_agent']['agent14_meta'] == 12

    ledger = scan_trial_ledger(
        summary_json=tmp_path / 'missing_summary.json',
        mode_a_json=tmp_path / 'missing_ma.json',
        runs_dir=tmp_path / 'missing_runs',
        hourly_ckpt_dir=tmp_path / 'missing_h1',
        opt_lab_dir=tmp_path,
    )
    tt = ledger['trial_tiers']
    assert tt['tier_a_core_trained_models'] >= 152
    assert tt['tier_b_opt_lab_exported_candidates'] == 0
    assert tt['tier_c_nested_grids_sweeps_ablations'] >= 27
    assert tt['total_nominal_all_tiers'] == (
        tt['tier_a_core_trained_models']
        + tt['tier_b_opt_lab_exported_candidates']
        + tt['tier_c_nested_grids_sweeps_ablations']
    )


def test_romano_wolf_stepm_ps_cp95_and_fast_cbb_micro():
    rng = np.random.default_rng(55)
    T, K = 64, 5
    mat = rng.normal(0.0, 0.01, size=(K, T))
    mat[0] += 0.008  # Strong signal
    rw = compute_romano_wolf_stepm(mat, [f'm{i}' for i in range(K)], mean_block=4.0, n_reps=200, seed=42)
    assert rw['p_min_floor'] == round(1.0 / 201.0, 6)
    m0 = rw['models']['m0']
    assert m0['p_rw_tstat'] >= rw['p_min_floor']
    assert m0['p_rw_tstat'] < 0.05
    assert m0['p_rw_tstat_cp95'][0] <= m0['p_rw_tstat'] <= m0['p_rw_tstat_cp95'][1]

    cbb = _fast_cbb_sharpe_cis(mat[0], mat[1], block_bars=4, n_reps=100, seed=42, bars_per_year=2190)
    assert cbb['sr_1x']['ci95'][0] <= cbb['sr_1x']['boot_mean'] <= cbb['sr_1x']['ci95'][1]
    assert math.isfinite(cbb['sr_2x']['boot_se'])


def test_static_vs_dynamic_bias_attribution_gate():
    T, N = 64, 4
    ts = pd.date_range('2024-01-01 00:00:00', periods=T, freq='4h')
    rng = np.random.default_rng(101)
    # Coin 0 has strong static positive drift; Coins 1..3 oscillate zero-mean
    ret1 = rng.normal(0.0, 0.004, size=(T, N))
    ret1[:, 0] += 0.004
    bundle = SimpleNamespace(
        timestamps=ts,
        symbols=['TRXUSDT', 'BTCUSDT', 'ETHUSDT', 'XRPUSDT'],
        ret1=ret1,
        funding=np.zeros((T, N), dtype=np.float64),
        vol_ref=np.full((T, N), 0.01, dtype=np.float64),
        alive=np.ones((T, N), dtype=bool),
    )
    # Pure static portfolio (constant weights -> 100% static bias, dynamic_sr_0x == 0!)
    w_static = np.tile(np.array([[0.15, -0.05, -0.05, -0.05]], dtype=np.float32), (T, 1))
    res_stat = evaluate_candidate(
        w_static, bundle, name='pure_static_bias', timeframe='4h',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=100, full_canonical=False, seed=42,
    )
    svd_s = res_stat['gates']['gate8_tail_and_plateau_stability']['static_vs_dynamic']
    assert abs(svd_s['static_pnl_share'] - 1.0) <= 1e-4
    assert abs(svd_s['dynamic_sr_0x']) <= 1e-6
    assert any('static_bias_dominance' in c for c in res_stat['gates']['gate8_tail_and_plateau_stability']['cautions'])

    # Pure dynamic timing portfolio (zero time-mean weights, timed accurately on next-bar sign)
    w_dyn = np.zeros((T, N), dtype=np.float32)
    sig = np.sign(ret1[1:, :] - np.mean(ret1[1:, :], axis=1, keepdims=True))
    w_dyn[:-1, :] = (0.08 * sig).astype(np.float32)
    w_dyn -= np.mean(w_dyn, axis=0, keepdims=True)
    res_dyn = evaluate_candidate(
        w_dyn, bundle, name='pure_dynamic_timing', timeframe='4h',
        precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
        boot_reps=100, full_canonical=False, seed=42,
    )
    svd_d = res_dyn['gates']['gate8_tail_and_plateau_stability']['static_vs_dynamic']
    assert abs(svd_d['static_pnl_share']) < 0.05
    assert svd_d['dynamic_sr_0x'] > 5.0


def test_disjoint_universe_u44_transfer_gate():
    T, N = 64, 6
    ts = pd.date_range('2024-01-01 00:00:00', periods=T, freq='4h')
    rng = np.random.default_rng(202)
    ret1 = rng.normal(0.0, 0.006, size=(T, N))
    bundle = SimpleNamespace(
        timestamps=ts,
        symbols=[f'ALT{i}USDT' for i in range(N)],
        ret1=ret1,
        funding=np.zeros((T, N), dtype=np.float64),
        vol_ref=np.full((T, N), 0.01, dtype=np.float64),
        alive=np.ones((T, N), dtype=bool),
    )
    # Good zero-shot dynamic transfer on disjoint coins
    w_good = np.zeros((T, N), dtype=np.float32)
    w_good[:-1, :] = (0.06 * np.sign(ret1[1:, :] - np.mean(ret1[1:, :], axis=1, keepdims=True))).astype(np.float32)
    w_good -= np.mean(w_good, axis=1, keepdims=True)
    out_pass = evaluate_disjoint_universe_transfer(
        w_good, bundle, name='good_u44', u16_sr_1x_4h=2.8, boot_reps=100, seed=42,
    )
    assert out_pass['verdict'] == 'TRANSFER_PASS'
    assert out_pass['c0_ok'] is True
    assert out_pass['pos_coin_frac'] >= 0.80
    assert out_pass['transfer_retention_vs_u16'] is not None and out_pass['transfer_retention_vs_u16'] > 1.0

    # Bad inverted transfer -> TRANSFER_REJECT
    out_fail = evaluate_disjoint_universe_transfer(
        -w_good, bundle, name='bad_u44', u16_sr_1x_4h=2.8, boot_reps=100, seed=42,
    )
    assert out_fail['verdict'] == 'TRANSFER_REJECT'
    assert len(out_fail['fails']) >= 2


def test_colab_bench_spec_passes_opt16_firewall_and_extractors():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
        _extract_cpu_cli_commands,
        _extract_spec_symbol_refs,
        _resolve_dotted_ref,
        _rewrite_python_cmd,
        audit_spec_data_firewall,
    )

    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    spec_data = json.loads(spec_path.read_text(encoding='utf-8'))
    fw = audit_spec_data_firewall(spec_data, 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent10_validation_gate/colab_bench_spec.json')
    assert fw['ok'], f"Opt-16 firewall rejected colab_bench_spec.json: {fw['issues']}"

    refs = _extract_spec_symbol_refs(spec_data)
    assert len(refs) >= 3
    for ref in refs:
        ok, detail = _resolve_dotted_ref('agent10_validation_gate', ref)
        assert ok, f'Unresolved symbol ref {ref}: {detail}'

    cmds = _extract_cpu_cli_commands(spec_data, cuda_available=False)
    assert len(cmds) >= 1, f'Expected >=1 CPU-eligible benchmark command, got {len(cmds)}: {cmds}'
    assert any(bid == 'opt10_round7_full_gatekeeper' for bid, _ in cmds), f'Missing round7 gatekeeper cmd: {cmds}'
    for bid, raw_cmd in cmds:
        argv = _rewrite_python_cmd(raw_cmd)
        assert len(argv) >= 3, f'Malformed rewritten argv for {bid}: {argv}'


def test_effective_trials_diagnostics_clusters_vs_clones():
    # Two orthogonal factors, each replicated into 3 near-identical clones (rho ~ 0.995) -> K=6 models, 2 true clusters
    rng = np.random.default_rng(314)
    T = 64
    f1 = rng.normal(0.0, 0.01, size=T)
    f2 = rng.normal(0.0, 0.01, size=T)
    f2 = f2 - (np.dot(f2, f1) / max(np.dot(f1, f1), 1e-12)) * f1  # exact orthogonalization
    R = np.vstack([
        f1,
        f1 + rng.normal(0.0, 0.0004, size=T),
        f1 + rng.normal(0.0, 0.0004, size=T),
        f2,
        f2 + rng.normal(0.0, 0.0004, size=T),
        f2 + rng.normal(0.0, 0.0004, size=T),
    ])
    diag = compute_effective_trials_diagnostics(np.corrcoef(R), cluster_corr_threshold=0.85)
    assert diag['k_models'] == 6
    assert diag['n_eff_corr_clusters'] == 2
    assert diag['max_cluster_size'] == 3
    assert 1.9 <= diag['n_eff_eigen_pr'] <= 2.15
    assert 1.9 <= diag['n_eff_spectral_entropy'] <= 2.25


def test_colab_isolated_fallback_without_summary_json(tmp_path: Path):
    # Build synthetic v15 & v16 checkpoint dirs without evolution_summary.json or mode_a_results.json
    ck = tmp_path / 'ckpts'
    (ck / 'v15').mkdir(parents=True)
    (ck / 'v16').mkdir(parents=True)
    dummy = np.zeros((4, 2), dtype=np.float32)
    np.savez(ck / 'v15' / 'V15_Fam1_Alpha_oos.npz', weights=dummy)
    np.savez(ck / 'v16' / 'V16_Fam1_Beta_oos.npz', weights=dummy)
    np.savez(ck / 'v16' / 'V16_WtEns_48S_ValGated_Raw_oos.npz', weights=dummy)

    recs = discover_live_v_gen_records(ck)
    assert len(recs) == 3
    assert sum(1 for r in recs if r['kind'] == 'family') == 2
    assert sum(1 for r in recs if r['kind'] == 'ensemble') == 1
    assert all(r['exact_fp32_zero'] is True for r in recs)

    # Missing summary_json + missing mode_a_json on Colab -> fallback keeps Mode A floor >= 18 and v_gen count accurate
    ledger = scan_trial_ledger(
        summary_json=tmp_path / 'missing_summary.json',
        mode_a_json=tmp_path / 'missing_mode_a.json',
        runs_dir=tmp_path / 'missing_runs',
        ckpt_root=tmp_path / 'missing_ckpts',
        hourly_ckpt_dir=tmp_path / 'missing_h1',
        opt_lab_dir=tmp_path,
    )
    assert ledger['hourly_1h_mode_a_trials'] == 18
    assert ledger['mode_a_source'] == 'frozen_historical_floor_18'
    assert ledger['v7_v16_live_models'] == 118
    assert ledger['n_nominal_total'] >= 170


def test_sibling_hygiene_catches_soft_dsr_zero_p_and_1h_vr(tmp_path: Path):
    a12 = tmp_path / 'agent12_mock'
    a12.mkdir(parents=True)
    (a12 / 'ROUND_1_REPORT.json').write_text(
        json.dumps({
            'metrics_1h': {'sharpe_1h': 3.40},
            'stats': {'dsr_n40': 0.999, 'p_spa_consistent': 0.0},
        }),
        encoding='utf-8',
    )
    ledger = {'n_nominal_total': 600, 'n_eff_corr_adjusted': 300}
    findings = audit_sibling_reports(tmp_path, ledger)
    sevs = {f['severity'] for f in findings}
    assert 'P2_SOFT_TRIAL_COUNT' in sevs
    assert 'P2_ZERO_MC_PVALUE' in sevs
    assert 'P2_UNADJUSTED_1H_VR' in sevs


def test_infra_and_spec_files_excluded_from_trial_ledger(tmp_path: Path):
    # Runner infrastructure agent16 (incl. mirrored sibling_reports) & spec/synthetic JSONs must NEVER inflate trials
    a16 = tmp_path / 'agent16_colab_cpu_bench_runner' / 'colab_outputs' / 'sibling_reports' / 'agent08_execution_stress'
    a16.mkdir(parents=True)
    (a16 / 'ROUND_7_REPORT.json').write_text(json.dumps({'candidates': [{'sr_1x': i} for i in range(50)]}), encoding='utf-8')
    a15 = tmp_path / 'agent15_static_bias_decomposer'
    a15.mkdir(parents=True)
    (a15 / 'colab_bench_spec.json').write_text(json.dumps({'benchmarks': [{'id': f'b{i}'} for i in range(10)]}), encoding='utf-8')
    (a15 / 'ROUND_2_SYNTHETIC_REPORT.json').write_text(json.dumps({'candidates': [{'sr_1x': i} for i in range(25)]}), encoding='utf-8')
    (a15 / 'ROUND_3_JOINT_STRESS_REPORT.json').write_text(json.dumps({'synthetic_shape': [64, 8], 'joint_cases': [{'sr_1x': 9.8}]}), encoding='utf-8')
    (a15 / 'V18_SPRINT_MANIFEST.json').write_text(json.dumps({'models': [{'sr_1x': i} for i in range(15)]}), encoding='utf-8')
    a18 = tmp_path / 'agent18_tail_risk_drawdown_control'
    a18.mkdir(parents=True)
    (a18 / 'ROUND_2_REPORT.json').write_text(json.dumps({'grid': {'T': 96, 'N': 8}, 'regimes': {'R1': {'sr_1x': 21.0}}}), encoding='utf-8')

    scan = scan_opt_lab_artifacts(tmp_path)
    assert 'agent16_colab_cpu_bench_runner' not in scan['trials_by_agent']
    assert scan['trials_by_agent'].get('agent15_static_bias_decomposer', 0) == 0
    assert scan['trials_by_agent'].get('agent18_tail_risk_drawdown_control', 0) == 0
    assert scan['total_sibling_trials_reported'] == 0



