"""Unit verification for RL Crypto Next evolution report, DSR monotonicity, and 0-overlap plotter."""
from __future__ import annotations

import hashlib
import json

from roles.rsi_20261115.rl_crypto_next.evolution_report import (
    DSR_N_EFF,
    HISTORICAL_V1_V6_ANCHORS,
    build_evolution_report,
    compute_cumulative_dsr,
)
from roles.rsi_20261115.rl_crypto_next.plot_evolution import MIN_PT, render_evolution_figure


def test_evolution_report_sha256_and_dsr_monotonicity(tmp_path):
    runs_dir = tmp_path / 'runs'
    runs_dir.mkdir()
    out_json = tmp_path / 'summary.json'
    rep = build_evolution_report(runs_dir=runs_dir, out_json=out_json)
    assert out_json.is_file()
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    assert out_json.with_suffix('.json.sha256').read_text().strip().split()[0] == sha
    assert rep['n_total_records'] == len(HISTORICAL_V1_V6_ANCHORS)

    dsr = compute_cumulative_dsr(rep['records'], n_eff_grid=DSR_N_EFF)
    for mname, info in dsr['models'].items():
        probs = [info['dsr_by_n_eff'][str(n)] for n in DSR_N_EFF]
        for p in probs:
            assert 0.0 <= p <= 1.0
        assert probs[0] >= probs[1] - 1e-6 >= probs[2] - 2e-6, (mname, probs)


def test_evolution_plotter_zero_overlap(tmp_path):
    runs_dir = tmp_path / 'runs'
    runs_dir.mkdir()
    rep = build_evolution_report(runs_dir=runs_dir, out_json=tmp_path / 'sum.json')
    fig_p = tmp_path / 'evo.png'
    info = render_evolution_figure(rep, out_path=fig_p, brain_copy_path=None, dpi=150)
    assert fig_p.is_file() and fig_p.stat().st_size > 20_000
    assert info['text_audit']['n_overlaps'] == 0
    assert info['text_audit']['min_fontsize_pt'] >= MIN_PT
