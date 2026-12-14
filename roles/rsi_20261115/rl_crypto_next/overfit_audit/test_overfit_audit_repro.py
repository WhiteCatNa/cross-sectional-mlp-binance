"""Clean-room reproducibility, statistical calibration & epistemic discipline test suite
for Overfit Prosecutor 1 & Overfit Prosecutor 2 (`overfit_audit/`).

Designed to run on Google Colab CPU (Cloud Rule V3) after clean-room execution of
`prosecutor1_stat_placebo.py` and `prosecutor2_blind_liedetector.py`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roles.rsi_20261115.rl_crypto_next.overfit_audit.audit_stats_utils import (
    classify_blind_epistemic_status,
    exact_clopper_pearson_ci,
    phipson_smyth_p,
)

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[3]
V1_DIR = AUDIT_DIR / 'v1_baseline_archive'

P1_JSON = AUDIT_DIR / 'PROSECUTOR_1_STAT_PLACEBO_REPORT.json'
P1_SHA = AUDIT_DIR / 'PROSECUTOR_1_STAT_PLACEBO_REPORT.json.sha256'
P1_MD = AUDIT_DIR / 'PROSECUTOR_1_STAT_PLACEBO_REPORT.md'
P1_PY = AUDIT_DIR / 'prosecutor1_stat_placebo.py'

P2_JSON = AUDIT_DIR / 'PROSECUTOR_2_BLIND_LIE_DETECTOR.json'
P2_SHA = AUDIT_DIR / 'PROSECUTOR_2_BLIND_LIE_DETECTOR.json.sha256'
P2_MD = AUDIT_DIR / 'PROSECUTOR_2_BLIND_LIE_DETECTOR.md'
P2_PY = AUDIT_DIR / 'prosecutor2_blind_liedetector.py'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _assert_all_finite(obj: Any, loc: str = 'root') -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f'Non-finite float at {loc}: {obj}'
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f'{loc}.{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f'{loc}[{i}]')


def test_exact_phipson_smyth_and_clopper_pearson_math() -> None:
    # B=20, k=0 must NEVER produce p=0.0; exact 1/21 = 0.047619 and CP95 one-sided = 13.91%
    cp0 = exact_clopper_pearson_ci(0, 20, alpha=0.05)
    assert cp0['count'] == 0 and cp0['n'] == 20
    assert abs(cp0['p_emp_phipson_smyth'] - (1.0 / 21.0)) < 1e-6
    assert abs(cp0['cp95_one_sided_upper'] - (1.0 - 0.05 ** (1.0 / 20.0))) < 5e-4
    assert cp0['cp95_two_sided_ci'][0] == 0.0
    assert abs(cp0['cp95_two_sided_ci'][1] - (1.0 - 0.025 ** (1.0 / 20.0))) < 5e-4

    # k=10, n=20 symmetric interval ~ [0.2720, 0.7280]
    cp10 = exact_clopper_pearson_ci(10, 20, alpha=0.05)
    assert abs(cp10['cp95_two_sided_ci'][0] - 0.2720) < 5e-4
    assert abs(cp10['cp95_two_sided_ci'][1] - 0.7280) < 5e-4
    assert abs(cp10['p_emp_phipson_smyth'] - (11.0 / 21.0)) < 1e-6

    # Monotonicity across k=0..20
    prev_up = -1.0
    for k in range(21):
        c = exact_clopper_pearson_ci(k, 20, alpha=0.05)
        assert c['p_emp_phipson_smyth'] > 0.0
        assert c['cp95_two_sided_ci'][0] <= c['raw_frac'] <= c['cp95_two_sided_ci'][1]
        assert c['cp95_one_sided_upper'] >= prev_up - 1e-9
        prev_up = c['cp95_one_sided_upper']

    assert classify_blind_epistemic_status(-0.58, 3.26) == 'ZERO_EFFECT_NOT_EXCLUDED_95CI'
    assert classify_blind_epistemic_status(0.78, 8.05) == 'BLIND_CI95_ABOVE_ZERO'
    assert classify_blind_epistemic_status(-7.18, -2.23) == 'BLIND_CI95_BELOW_ZERO'


def test_json_finiteness_sha256_and_zero_host_paths() -> None:
    for jp, sp in [(P1_JSON, P1_SHA), (P2_JSON, P2_SHA)]:
        assert jp.is_file(), f'Missing {jp}'
        assert sp.is_file(), f'Missing sidecar {sp}'
        raw = jp.read_text(encoding='utf-8')
        data = json.loads(raw)
        _assert_all_finite(data, jp.name)
        expected_sha = sp.read_text(encoding='utf-8').strip().split()[0]
        assert _sha256(jp) == expected_sha, f'SHA-256 mismatch for {jp.name}'
        # Zero absolute host paths in machine-readable JSON
        assert '/Users/' not in raw, f'Absolute macOS path leaked into {jp.name}'
        assert '/content/' not in raw, f'Absolute Colab path leaked into {jp.name}'
        assert data.get('audit_revision') == 'v2_calibrated_cleanroom'


def test_p1_zero_blind_lockbox_leakage() -> None:
    for path in (P1_PY, P1_JSON):
        raw = path.read_text(encoding='utf-8')
        # Exclude the script docstring / data_scope / epistemic disclaimer phrase mentioning ZERO blind_oos_audit access
        scrubbed = re.sub(r'ZERO[^.\n]*blind_oos_audit[^\n]*', '', raw, flags=re.I)
        scrubbed = re.sub(r'blind_oos_audit[^\n]*access', '', scrubbed, flags=re.I)
        for forbidden in ('da5fbb488990f12a', 'u16_4h_blind_forward_202612', 'unseen16_4h_blind_bundle', 'from roles.rsi_20261115.rl_crypto_next.blind_oos_audit'):
            assert forbidden not in scrubbed, f'Forbidden blind reference "{forbidden}" found in {path.name}'


def test_p1_placebo_b20_finite_sample_calibration_and_provenance() -> None:
    p1 = json.loads(P1_JSON.read_text(encoding='utf-8'))
    # Provenance ledger present and marks reused windows as EXPLORATORY
    ledger = p1['dataset_provenance_ledger']
    assert set(ledger.keys()) == {'u16_4h_le_2026_09', 'u16_1h_le_2026_09', 'u60_4h_and_disjoint_u44_le_2026_09'}
    for k, rec in ledger.items():
        assert rec['can_serve_as_independent_future_confirmation'] is False, f'{k} must not be marked as independent confirmation'

    p5 = p1['part5a_synthetic_placebos']
    lim = p5['small_sample_placebo_limitation']
    assert lim['n_reps_per_family'] == 20
    assert abs(lim['zero_exceedance_phipson_smyth_p_emp'] - (1.0 / 21.0)) < 1e-5
    assert abs(lim['zero_exceedance_cp95_one_sided_upper'] - 0.1391) < 5e-4

    # Check every placebo family carries exact Phipson-Smyth & Clopper-Pearson bounds with p_emp > 0
    for fam in ('block_sign_randomized_20', 'coin_permuted_20', 'time_shifted_20'):
        fobj = p5[fam]
        assert fobj['n_reps'] == 20
        for mkey in ('opt07_1x', 'opt08_1x', 'opt08_delta_1x', 'stacked_1x'):
            m = fobj[mkey]
            for skey in ('gt_0p5_finite_sample', 'gt_0_finite_sample', 'ge_2p0_finite_sample'):
                fs = m[skey]
                assert fs['n'] == 20
                assert fs['p_emp_phipson_smyth'] >= (1.0 / 21.0) - 1e-6
                if fs['count'] == 0:
                    assert abs(fs['cp95_one_sided_upper'] - 0.1391) < 5e-4

    # Self-contained addendum reproduced inside script
    add = p5['static_coin_bias_and_ar1_null_addendum']
    assert add['pure_static_mean_portfolio_raw_0x_1x'][0] > 0.80
    assert add['pure_static_mean_opt07_lift_0x_1x'][0] > 0.20
    ar1 = add['pure_ar1_zero_mean_null_n20']
    assert ar1['n_reps'] == 20
    assert ar1['opt07_1x_gt_0p5_finite_sample']['p_emp_phipson_smyth'] >= (1.0 / 21.0) - 1e-6


def test_p2_epistemic_calibration_zero_effect_and_paired_boot() -> None:
    p2 = json.loads(P2_JSON.read_text(encoding='utf-8'))
    assert p2['frozen_version_snapshot']['blind_1h_bundles_present'] == []

    # All 6 windows documented in provenance ledger
    ledger = p2['dataset_provenance_ledger']
    assert len(ledger) == 6
    assert ledger['u16_le_2026_09']['epistemic_tier'] == 'EXPLORATORY_REUSED_SAMPLE'

    # Verify zero_effect_not_excluded_1x_95ci matches ci95_1x across ALL test2 blind lockboxes
    # AND enforce Codex 01:21 discipline: paired bootstrap is NOT a null-imposed permutation p-value!
    assert 'window_overlap_and_dependence' in p2['epistemic_governance']
    t2 = p2['test2_opt07_08_09_transforms']
    for lb in ('lockbox_A_u16_fwd', 'lockbox_B_unseen16_fwd', 'lockbox_C_unseen16_25_26', 'lockbox_Cpre_unseen16_24_25', 'lockbox_D_unseen16_24_26'):
        for name, rec in t2[lb].items():
            ci1 = rec['ci95_1x']
            expected_inc0 = bool(ci1[0] <= 0.0 <= ci1[1])
            assert rec['zero_effect_not_excluded_1x_95ci'] is expected_inc0, f'{lb}.{name} mismatch'
            assert rec['epistemic_status_1x'] == classify_blind_epistemic_status(ci1[0], ci1[1])
            if 'delta_vs_ref' in rec:
                dv = rec['delta_vs_ref']
                assert 'boot_pos_diff_frac' in dv
                assert 'p_emp_beats_base_phipson_smyth' not in dv, 'Do not conflate non-null bootstrap share with null p-value!'
                assert 'beats_base_cp95_two_sided_ci' not in dv, 'Do not present Monte Carlo count CI as true win rate!'
                assert dv['delta_ci95_includes_zero'] is bool(dv['ci95_lo'] <= 0.0 <= dv['ci95_hi'])

    # Confirm Lockbox C (365d) and Lockbox D (2.67y) 100% still include zero in 95% CI
    tally = p2['epistemic_governance']['blind_test2_zero_effect_tally_1x']
    assert tally['lockbox_C_unseen16_25_26']['ci95_strictly_above_zero_1x'] == 0
    assert tally['lockbox_D_unseen16_24_26']['ci95_strictly_above_zero_1x'] == 0


def test_all_124_2x2_interaction_identities_exact() -> None:
    p1 = json.loads(P1_JSON.read_text(encoding='utf-8'))
    n_p1 = 0
    for m_obj in p1['part6_2x2_controlled_decomposition'].values():
        if not isinstance(m_obj, dict) or 'decomp_4h_clock' not in m_obj:
            continue
        for clock_key in ('decomp_4h_clock', 'decomp_native_clock'):
            dmap = m_obj.get(clock_key, {})
            for cost in ('0x', '1x', '2x', '3x'):
                if cost not in dmap:
                    continue
                cobj = dmap[cost]
                calc_i = (cobj['combined'] - cobj['base']) - (cobj['exec_only'] - cobj['base']) - (cobj['risk_only'] - cobj['base'])
                assert abs(calc_i - cobj['interaction_I']) < 1e-3, f'P1 2x2 err {clock_key}.{cost}: {calc_i} vs {cobj["interaction_I"]}'
                n_p1 += 1
    assert n_p1 == 40, f'Expected 40 P1 2x2 cells, got {n_p1}'

    p2 = json.loads(P2_JSON.read_text(encoding='utf-8'))
    n_p2 = 0
    for lb_obj in p2['controlled_2x2_decomposition'].values():
        for design_obj in lb_obj.values():
            for cost in ('cost_0x', 'cost_1x', 'cost_2x', 'cost_3x'):
                if cost not in design_obj:
                    continue
                cobj = design_obj[cost]
                calc_i = (cobj['combined'] - cobj['baseline']) - (cobj['exec_only'] - cobj['baseline']) - (cobj['risk_only'] - cobj['baseline'])
                assert abs(calc_i - cobj['interaction_I']) < 2e-3, f'P2 2x2 err {cost}: {calc_i} vs {cobj["interaction_I"]}'
                n_p2 += 1
    assert n_p2 >= 40, f'Expected >=40 P2 2x2 cells, got {n_p2}'


def test_markdown_epistemic_discipline_no_overclaims() -> None:
    forbidden = [
        r'\bIS REAL\b',
        r'\bVERIFIED REAL\b',
        r'\bSOLID REAL ALPHA\b',
        r'Realistic Live',
    ]
    erratum_md = AUDIT_DIR / 'AUDIT_CONCLUSION_AND_ERRATUM.md'
    assert erratum_md.is_file(), 'Missing AUDIT_CONCLUSION_AND_ERRATUM.md'
    for md_path in (P1_MD, P2_MD):
        txt = md_path.read_text(encoding='utf-8')
        for pat in forbidden:
            assert not re.search(pat, txt, flags=re.I), f'Overclaim pattern "{pat}" still present in {md_path.name}'
    err_txt = erratum_md.read_text(encoding='utf-8')
    err_body_before_quotes = err_txt.split('## 四、')[0]
    for pat in forbidden:
        assert not re.search(pat, err_body_before_quotes, flags=re.I), f'Overclaim pattern "{pat}" present in {erratum_md.name} conclusion'
    p1_txt = P1_MD.read_text(encoding='utf-8')
    assert '13.91%' in p1_txt and '0.0476' in p1_txt
    assert 'v1_baseline_archive' in err_txt and 'boot_pos_diff_frac' in err_txt


def test_cross_os_parity_against_v1_mac_baseline() -> None:
    """Verify clean-room Colab Linux v2 reproduces frozen v1 Mac baseline metrics."""
    v1_p1_path = V1_DIR / 'PROSECUTOR_1_STAT_PLACEBO_REPORT.json'
    v1_p2_path = V1_DIR / 'PROSECUTOR_2_BLIND_LIE_DETECTOR.json'
    if not (v1_p1_path.is_file() and v1_p2_path.is_file()):
        pytest.skip('v1 baseline archive not present')

    v1_p1 = json.loads(v1_p1_path.read_text(encoding='utf-8'))
    v2_p1 = json.loads(P1_JSON.read_text(encoding='utf-8'))
    for name in ('V16_PreReg_40F', 'Hier2L_Bal_8p5', 'Opt07_R4_TripleCrown', 'Opt08_R7_All40F_1h', 'ModeB_V2_CausalInvCorrDD'):
        assert abs(v2_p1['part1_haircuts_1x'][name]['sr_ann_4h'] - v1_p1['part1_haircuts_1x'][name]['sr_ann_4h']) < 1e-3
        assert abs(v2_p1['part1_haircuts_1x'][name]['t_hac6'] - v1_p1['part1_haircuts_1x'][name]['t_hac6']) < 1e-2
    assert abs(
        v2_p1['part5a_synthetic_placebos']['block_sign_randomized_20']['opt07_1x']['mean']
        - v1_p1['part5a_synthetic_placebos']['block_sign_randomized_20']['opt07_1x']['mean']
    ) < 1e-3
    assert abs(
        v2_p1['part5a_synthetic_placebos']['time_shifted_20']['opt07_0x']['mean']
        - v1_p1['part5a_synthetic_placebos']['time_shifted_20']['opt07_0x']['mean']
    ) < 1e-3

    v1_p2 = json.loads(v1_p2_path.read_text(encoding='utf-8'))
    v2_p2 = json.loads(P2_JSON.read_text(encoding='utf-8'))
    n_checked_p2 = 0
    for lb in ('lockbox_A_u16_fwd', 'lockbox_B_unseen16_fwd', 'lockbox_C_unseen16_25_26', 'lockbox_Cpre_unseen16_24_25', 'lockbox_D_unseen16_24_26'):
        v1_lb = v1_p2['test2_opt07_08_09_transforms'][lb]
        v2_lb = v2_p2['test2_opt07_08_09_transforms'][lb]
        assert set(v1_lb.keys()) == set(v2_lb.keys()), f'Strategy key set drift on {lb}'
        for strat in sorted(v1_lb.keys()):
            for key in ('sr_0x', 'sr_1x', 'sr_2x', 'sr_3x', 'mdd_pct', 'to_yr'):
                d = abs(float(v2_lb[strat][key]) - float(v1_lb[strat][key]))
                assert d < 5e-3, f'P2 parity drift on {lb}.{strat}.{key}: v2={v2_lb[strat][key]} vs v1={v1_lb[strat][key]} (diff={d})'
            n_checked_p2 += 1
    assert n_checked_p2 == 127, f'Expected 127 Test 2 blind strategy parity checks, got {n_checked_p2}'
