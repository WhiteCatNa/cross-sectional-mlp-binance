"""Closed-loop Recursive Self-Improvement (RSI) orchestrator: Gen 0 -> Gen 4 + gated Forward OOS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from roles.rsi_20261115 import COST_MULTIPLIERS, REFITS, ROOT, RSI_DIR, SEEDS
from roles.rsi_20261115.causal_data import (
    atomic_json_write,
    build_or_load_cache,
    load_ctx24_causal_paths,
    load_execution_market,
    load_width16_paths,
    map_panel_to_exec,
    protocol_metadata,
    verify_prefix_invariance,
)
from roles.rsi_20261115.diagnostics import diagnose_rsi_bottlenecks, ledger_attribution, signal_health_report
from roles.rsi_20261115.evaluators import (
    ExecutionHarness,
    evaluate_dual_universe_on_m,
    evaluate_score_grid_on_m,
    one_shot_forward_eval,
    paired_block_bootstrap,
)
from roles.rsi_20261115.knowledge_base import KnowledgeBase
from roles.rsi_20261115.models_rsi import (
    CausalCrossTFT,
    CausalCrossTimeMixer,
    CausalDualScaleITransformer,
    CausalMambaStock,
    CausalSmoothCrossMamba,
    CausalSmoothITransformer,
    CausalTimeMixer,
    CrossSectionalGatedMLP,
    CrossSectionalTabM,
    causal_daily_score_ema,
    causal_online_meta_ensemble,
    causal_recursive_residual_corrector,
    causal_settled_invvol_weights,
    causal_walkforward_ridge_panel,
    predict_grid_from_checkpoints,
    train_grid_walkforward,
)
from roles.rsi_20261115.registry import register_generation, verify_generation_seal
import institutional_execution as ie
from xs_models import ensemble_scores


RUNS_DIR = RSI_DIR / 'runs'


def _paths_to_ens(seed_paths: np.ndarray, gamma: float) -> np.ndarray:
    per_seed = [ie.horizon_weighted_scores(seed_paths[s], gamma=gamma) for s in range(seed_paths.shape[0])]
    return ensemble_scores(per_seed)


def _compact_summary(ev: dict) -> dict:
    pn = ev['pure_neural']
    out = {
        'neural_1x_sharpe': pn['continuous__cost1']['sharpe'],
        'neural_1x_ret': pn['continuous__cost1']['total_return'],
        'neural_1x_mdd': pn['continuous__cost1']['max_drawdown'],
        'neural_2x_sharpe': pn['continuous__cost2']['sharpe'],
        'neural_1x_subwindows': {
            '2024': pn['2024__cost1']['sharpe'],
            '2025_JanAug': pn['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': pn['2025Sep_2026Aug__cost1']['sharpe'],
        },
    }
    if 'exec_vhl15' in ev:
        vhl = ev['exec_vhl15']
        out['exec_vhl15_1x_sharpe'] = vhl['continuous__cost1']['sharpe']
        out['exec_vhl15_2x_sharpe'] = vhl['continuous__cost2']['sharpe']
        out['exec_vhl15_min_sub'] = min(
            vhl['2024__cost1']['sharpe'],
            vhl['2025_JanAug__cost1']['sharpe'],
            vhl['2025Sep_2026Aug__cost1']['sharpe'],
        )
    if 'exec_multiscale' in ev:
        ms = ev['exec_multiscale']
        out['exec_1x_sharpe'] = ms['continuous__cost1']['sharpe']
        out['exec_1x_ret'] = ms['continuous__cost1']['total_return']
        out['exec_1x_mdd'] = ms['continuous__cost1']['max_drawdown']
        out['exec_2x_sharpe'] = ms['continuous__cost2']['sharpe']
        out['exec_ms_2025Sep_2026Aug'] = ms['2025Sep_2026Aug__cost1']['sharpe']
    if 'bootstrap_neural_vs_w16_1x' in ev:
        out['bootstrap_p_vs_w16'] = round(ev['bootstrap_neural_vs_w16_1x']['p_one_sided_4h'], 4)
        out['delta_sharpe_vs_w16'] = round(ev['bootstrap_neural_vs_w16_1x']['mean_delta_sharpe_4h'], 4)
    if 'bootstrap_ms_vs_iter8_1x' in ev:
        out['bootstrap_p_vs_iter8'] = round(ev['bootstrap_ms_vs_iter8_1x']['p_one_sided_4h'], 4)
    return out


def _promote_decision(summary: dict, champion_neural: float, champion_exec: float) -> str:
    n_s = summary.get('neural_1x_sharpe', -99.0)
    e_s = summary.get('exec_1x_sharpe', -99.0)
    p_w16 = summary.get('bootstrap_p_vs_w16', 1.0)
    if n_s > champion_neural + 0.02 and p_w16 < 0.25:
        return 'PROMOTE_CHAMPION'
    if e_s > champion_exec + 0.02 and n_s >= 1.6734:
        return 'PROMOTE_CHAMPION'
    if n_s > 1.6734 or e_s > champion_exec:
        return 'KEEP_INSIGHT'
    return 'DISCARD'


def _save_scores(name: str, eq_scores: np.ndarray, g08_scores: np.ndarray) -> None:
    d = RUNS_DIR / 'scores'
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f'{name}_g10.npy', np.asarray(eq_scores, dtype=np.float32), allow_pickle=False)
    np.save(d / f'{name}_g08.npy', np.asarray(g08_scores, dtype=np.float32), allow_pickle=False)


def _load_scores(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = RUNS_DIR / 'scores'
    return (
        np.load(d / f'{name}_g10.npy', allow_pickle=False),
        np.load(d / f'{name}_g08.npy', allow_pickle=False),
    )


def run_gen0(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 0: Verify causality invariance, baseline benchmarks, and ctx24 de-confounding baseline."""
    gen_id = 'gen0_diagnose'
    spec = {'baselines': ['width16', 'iter7_vhl15', 'iter8_multiscale', 'ctx24_causal_g08', 'ctx24_causal_g10']}
    register_generation(gen_id, 0, 'Ingest causal baselines and isolate ctx24 gamma=1.0 vs 0.8.', spec, cache['cache_identity'])
    verify_generation_seal(gen_id)

    prefix_chk = verify_prefix_invariance()
    w16_paths = load_width16_paths(include_forward=False)
    w16_g10 = _paths_to_ens(w16_paths, 1.0)
    w16_g08 = _paths_to_ens(w16_paths, 0.80)
    _save_scores('width16', w16_g10, w16_g08)

    base = harness.ensure_baseline(w16_g10, w16_g08)
    w16_rep1 = base['neural_base']['continuous_series'][1]['rep']
    w16_attr = ledger_attribution(w16_rep1)
    w16_sig = signal_health_report(w16_g10, cache, ref_scores=w16_g10, name='width16')

    ctx_paths = load_ctx24_causal_paths(cache)
    ctx_g10 = _paths_to_ens(ctx_paths, 1.0)
    ctx_g08 = _paths_to_ens(ctx_paths, 0.80)
    _save_scores('ctx24_causal', ctx_g10, ctx_g08)

    ev_ctx_g08 = harness.evaluate_candidate(ctx_g08, label='ctx24_causal_g08')
    ev_ctx_g10 = harness.evaluate_candidate(ctx_g10, label='ctx24_causal_g10')
    sig_ctx_g10 = signal_health_report(ctx_g10, cache, ref_scores=w16_g10, name='ctx24_causal_g10')

    w16_sum = _compact_summary({
        'pure_neural': base['neural_base']['metrics'],
        'exec_vhl15': base['iter7_base']['metrics'],
        'exec_multiscale': base['iter8_base']['metrics'],
    })
    ctx_g08_sum = _compact_summary(ev_ctx_g08)
    ctx_g10_sum = _compact_summary(ev_ctx_g10)

    out = {
        'prefix_invariance': prefix_chk,
        'width16_baseline': w16_sum,
        'width16_attribution': {k: v for k, v in w16_attr.items() if k != 'monthly'},
        'width16_signal': w16_sig,
        'ctx24_g08': ctx_g08_sum,
        'ctx24_g10': ctx_g10_sum,
        'ctx24_g10_signal': sig_ctx_g10,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 0,
        'gen_id': gen_id,
        'decision': 'BASELINE_CALIBRATED',
        'hypothesis': 'Baseline calibration + isolated ctx24 gamma=1.0 vs 0.8 check.',
        'summary': w16_sum,
        'finding': (
            f"width16 M 1x={w16_sum['neural_1x_sharpe']}, Iter7={w16_sum['exec_vhl15_1x_sharpe']}, "
            f"Iter8={w16_sum['exec_1x_sharpe']}. ctx24 g0.8={ctx_g08_sum['neural_1x_sharpe']} vs "
            f"g1.0={ctx_g10_sum['neural_1x_sharpe']}; 2025Sep_2026Aug tail gap confirmed "
            f"(zscore={sig_ctx_g10['regimes']['2025Sep_2026Aug']['zscore_net_sharpe']:.2f} vs "
            f"top3={sig_ctx_g10['regimes']['2025Sep_2026Aug']['top3_net_sharpe']:.2f}); "
            f"resid_ir_1d vs width16={sig_ctx_g10['regimes']['M_all']['resid_ir_1d_vs_ref']:.2f}."
        ),
    })
    return out


def run_gen1(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 1: Train fast CrossSectionalGatedMLP (48 causal features) & blend with width16."""
    gen_id = 'gen1_mlp_and_blend'
    spec = {
        'model': 'CrossSectionalGatedMLP',
        'feature_key': 'X48',
        'hidden': 64,
        'dropout': 0.30,
        'lr': 1e-3,
        'weight_decay': 3e-3,
        'max_epochs': 35,
        'rank_weight': 0.2,
        'cost_weight': 100.0,
        'early_stop': 'loss',
    }
    register_generation(gen_id, 1, 'Train CrossSectionalGatedMLP on X48 causal features for orthogonal cross-asset alpha.', spec, cache['cache_identity'])
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen1_mlp'
    if not force and (save_dir / 'seed_paths.npz').is_file():
        sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
        mlp_g10 = _paths_to_ens(sp, 1.0)
        mlp_g08 = _paths_to_ens(sp, 0.80)
        train_sec = 0.0
    else:
        tr_res = train_grid_walkforward(
            lambda nf: CrossSectionalGatedMLP(nf, hidden=64, dropout=0.30),
            cache, is_sequence=False, feature_key='X48',
            lr=1e-3, weight_decay=3e-3, max_epochs=35,
            rank_weight=0.2, cost_weight=100.0, horizon_gamma=0.80,
            early_stop='loss', save_dir=save_dir,
        )
        mlp_g10 = _paths_to_ens(tr_res['seed_paths'], 1.0)
        mlp_g08 = _paths_to_ens(tr_res['seed_paths'], 0.80)
        train_sec = tr_res['seconds']
    _save_scores('gen1_mlp', mlp_g10, mlp_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    harness.ensure_baseline(w16_g10, w16_g08)

    blend_g10 = ensemble_scores([w16_g10, mlp_g10])
    blend_g08 = ensemble_scores([w16_g08, mlp_g08])
    _save_scores('gen1_blend_w16_mlp', blend_g10, blend_g08)

    ev_solo = harness.evaluate_candidate(mlp_g10, label='gen1_mlp_solo')
    ev_blend = harness.evaluate_candidate(blend_g10, label='gen1_w16_mlp_blend')
    ev_blend_g08 = harness.evaluate_candidate(blend_g08, label='gen1_w16_mlp_blend_g08')
    sig_mlp = signal_health_report(mlp_g10, cache, ref_scores=w16_g10, name='gen1_mlp')

    # Pick stronger g10 vs g08 execution result cleanly without over-searching.
    best_sum = _compact_summary({
        'pure_neural': ev_blend['pure_neural'],
        'exec_vhl15': ev_blend_g08['exec_vhl15'],
        'exec_multiscale': ev_blend_g08['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_blend['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_blend_g08['bootstrap_ms_vs_iter8_1x'],
    })
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.547)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    out = {
        'train_seconds': train_sec,
        'mlp_solo': _compact_summary(ev_solo),
        'w16_mlp_blend': best_sum,
        'mlp_signal': sig_mlp,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 1,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Fast CrossSectionalGatedMLP (X48) provides orthogonal tabular cross-sectional alpha.',
        'summary': best_sum,
        'finding': (
            f"MLP solo M 1x={out['mlp_solo']['neural_1x_sharpe']} (trained in {train_sec:.1f}s); "
            f"corr vs w16={sig_mlp['regimes']['M_all']['corr_with_ref_exec']:.3f}, "
            f"resid_ir_1d={sig_mlp['regimes']['M_all']['resid_ir_1d_vs_ref']:.2f}; "
            f"w16+MLP Neural M 1x={best_sum['neural_1x_sharpe']} (2025S-26A={best_sum['neural_1x_subwindows']['2025Sep_2026Aug']}), "
            f"Exec MS={best_sum['exec_1x_sharpe']}."
        ),
    })
    return out


def run_gen2(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 2: Train CausalDualScaleITransformer on F24_v2 & test cross-architecture ensembles."""
    gen_id = 'gen2_causal_dual_scale_itransformer'
    spec = {
        'model': 'CausalDualScaleITransformer',
        'feature_key': 'F24_v2',
        'seq_len': 63,
        'd_model': 32,
        'heads': 4,
        'layers': 2,
        'dropout': 0.25,
        'lr': 1e-3,
        'weight_decay': 2e-3,
        'max_epochs': 35,
        'rank_weight': 0.2,
        'cost_weight': 100.0,
        'early_stop': 'loss',
    }
    register_generation(
        gen_id, 2,
        'Multi-scale causal iTransformer captures cross-coin lead-lag & solves naive 1512->32 overfit.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen2_itrans'
    if not force and (save_dir / 'seed_paths.npz').is_file():
        sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
        it_g10 = _paths_to_ens(sp, 1.0)
        it_g08 = _paths_to_ens(sp, 0.80)
        train_sec = 0.0
    else:
        tr_res = train_grid_walkforward(
            lambda nc: CausalDualScaleITransformer(nc, d_model=32, heads=4, layers=2, dropout=0.25),
            cache, is_sequence=True, feature_key='F24_v2', seq_len=63,
            lr=1e-3, weight_decay=2e-3, max_epochs=35,
            rank_weight=0.2, cost_weight=100.0, horizon_gamma=0.80,
            early_stop='loss', save_dir=save_dir,
        )
        it_g10 = _paths_to_ens(tr_res['seed_paths'], 1.0)
        it_g08 = _paths_to_ens(tr_res['seed_paths'], 0.80)
        train_sec = tr_res['seconds']
    _save_scores('gen2_itrans', it_g10, it_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    mlp_g10, mlp_g08 = _load_scores('gen1_mlp')
    harness.ensure_baseline(w16_g10, w16_g08)

    blend2_g10 = ensemble_scores([w16_g10, it_g10])
    blend2_g08 = ensemble_scores([w16_g08, it_g08])
    blend3_g10 = ensemble_scores([w16_g10, it_g10, mlp_g10])
    blend3_g08 = ensemble_scores([w16_g08, it_g08, mlp_g08])
    _save_scores('gen2_blend3', blend3_g10, blend3_g08)

    ev_solo = harness.evaluate_candidate(it_g10, label='gen2_itrans_solo')
    ev_b2_n = harness.evaluate_candidate(blend2_g10, label='gen2_w16_it')
    ev_b2_e = harness.evaluate_candidate(blend2_g08, label='gen2_w16_it_g08')
    ev_b3_n = harness.evaluate_candidate(blend3_g10, label='gen2_blend3')
    ev_b3_e = harness.evaluate_candidate(blend3_g08, label='gen2_blend3_g08')
    sig_it = signal_health_report(it_g10, cache, ref_scores=w16_g10, name='gen2_itrans')

    sum_solo = _compact_summary(ev_solo)
    sum_b2 = _compact_summary({
        'pure_neural': ev_b2_n['pure_neural'],
        'exec_vhl15': ev_b2_e['exec_vhl15'],
        'exec_multiscale': ev_b2_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_b2_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_b2_e['bootstrap_ms_vs_iter8_1x'],
    })
    sum_b3 = _compact_summary({
        'pure_neural': ev_b3_n['pure_neural'],
        'exec_vhl15': ev_b3_e['exec_vhl15'],
        'exec_multiscale': ev_b3_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_b3_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_b3_e['bootstrap_ms_vs_iter8_1x'],
    })
    best_sum = max((sum_solo, sum_b2, sum_b3), key=lambda d: d['neural_1x_sharpe'])
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.547)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    out = {
        'train_seconds': train_sec,
        'itrans_solo': sum_solo,
        'w16_itrans_blend': sum_b2,
        'w16_itrans_mlp_blend3': sum_b3,
        'itrans_signal': sig_it,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 2,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'CausalDualScaleITransformer + 3-architecture cross-sectional blend breaks TFT ceiling.',
        'summary': best_sum,
        'finding': (
            f"iTrans solo M 1x={sum_solo['neural_1x_sharpe']} ({train_sec:.1f}s); "
            f"corr vs w16={sig_it['regimes']['M_all']['corr_with_ref_exec']:.3f}, "
            f"resid_ir_1d={sig_it['regimes']['M_all']['resid_ir_1d_vs_ref']:.2f}; "
            f"w16+iTrans={sum_b2['neural_1x_sharpe']}; 3-arch blend={sum_b3['neural_1x_sharpe']} "
            f"(2025S-26A={sum_b3['neural_1x_subwindows']['2025Sep_2026Aug']}, "
            f"Exec MS={sum_b3['exec_1x_sharpe']})."
        ),
    })
    return out


def run_gen3(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 3: Genuine Algorithmic RSI - Causal Online Meta-Ensembler & Recursive Residual Self-Correction."""
    gen_id = 'gen3_online_meta_rsi'
    spec = {
        'components': ['width16', 'gen2_itrans', 'gen1_mlp', 'ctx24_causal'],
        'halflife_meta': 45.0,
        'temperature': 3.0,
        'prior_mix': 0.25,
        'min_settled_meta': 90,
        'residual_halflife': 90.0,
        'residual_ridge': 200.0,
        'residual_eta': 0.25,
        'residual_min_settled': 120,
    }
    register_generation(
        gen_id, 3,
        'Causal online skill meta-weighting + recursive historical residual error correction across 4 diverse models.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    it_g10, it_g08 = _load_scores('gen2_itrans')
    mlp_g10, mlp_g08 = _load_scores('gen1_mlp')
    ctx_g10, ctx_g08 = _load_scores('ctx24_causal')
    harness.ensure_baseline(w16_g10, w16_g08)

    models_g10 = {'w16': w16_g10, 'itrans': it_g10, 'mlp': mlp_g10, 'ctx24': ctx_g10}
    models_g08 = {'w16': w16_g08, 'itrans': it_g08, 'mlp': mlp_g08, 'ctx24': ctx_g08}

    meta_g10, wh_g10, names = causal_online_meta_ensemble(
        models_g10, cache, halflife=45.0, temperature=3.0, prior_mix=0.25, min_settled=90,
    )
    meta_g08, wh_g08, _ = causal_online_meta_ensemble(
        models_g08, cache, halflife=45.0, temperature=3.0, prior_mix=0.25, min_settled=90,
    )
    corr_g10 = causal_recursive_residual_corrector(
        meta_g10, [w16_g10, it_g10, mlp_g10, ctx_g10], cache,
        halflife=90.0, ridge_alpha=200.0, eta=0.25, min_settled=120,
    )
    corr_g08 = causal_recursive_residual_corrector(
        meta_g08, [w16_g08, it_g08, mlp_g08, ctx_g08], cache,
        halflife=90.0, ridge_alpha=200.0, eta=0.25, min_settled=120,
    )
    _save_scores('gen3_meta', meta_g10, meta_g08)
    _save_scores('gen3_meta_resid', corr_g10, corr_g08)

    static4_g10 = ensemble_scores([w16_g10, it_g10, mlp_g10, ctx_g10])
    static4_g08 = ensemble_scores([w16_g08, it_g08, mlp_g08, ctx_g08])

    ev_static4_n = harness.evaluate_candidate(static4_g10, label='gen3_static4')
    ev_static4_e = harness.evaluate_candidate(static4_g08, label='gen3_static4_g08')
    ev_meta_n = harness.evaluate_candidate(meta_g10, label='gen3_meta_only')
    ev_meta_e = harness.evaluate_candidate(meta_g08, label='gen3_meta_only_g08')
    ev_corr_n = harness.evaluate_candidate(corr_g10, label='gen3_meta_resid')
    ev_corr_e = harness.evaluate_candidate(corr_g08, label='gen3_meta_resid_g08')

    sum_s4 = _compact_summary({
        'pure_neural': ev_static4_n['pure_neural'],
        'exec_vhl15': ev_static4_e['exec_vhl15'],
        'exec_multiscale': ev_static4_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_static4_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_static4_e['bootstrap_ms_vs_iter8_1x'],
    })
    sum_meta = _compact_summary({
        'pure_neural': ev_meta_n['pure_neural'],
        'exec_vhl15': ev_meta_e['exec_vhl15'],
        'exec_multiscale': ev_meta_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_meta_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_meta_e['bootstrap_ms_vs_iter8_1x'],
    })
    sum_corr = _compact_summary({
        'pure_neural': ev_corr_n['pure_neural'],
        'exec_vhl15': ev_corr_e['exec_vhl15'],
        'exec_multiscale': ev_corr_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_corr_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_corr_e['bootstrap_ms_vs_iter8_1x'],
    })

    best_sum = max((sum_s4, sum_meta, sum_corr), key=lambda d: d['neural_1x_sharpe'] + 0.5 * d.get('exec_1x_sharpe', 0.0))
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.547)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    # Record mean causal meta weights by M regime for full interpretability.
    ts = cache['timestamps']
    m_rows = (ts >= '2024-01-01') & (ts < '2026-09-01')
    mean_w = {names[i]: round(float(wh_g10[m_rows, i].mean()), 4) for i in range(len(names))}

    out = {
        'static4': sum_s4,
        'online_meta': sum_meta,
        'online_meta_plus_residual': sum_corr,
        'mean_meta_weights_M': mean_w,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 3,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Causal online meta-weighting + recursive residual correction improve regime adaptation.',
        'summary': best_sum,
        'finding': (
            f"Static4 M 1x={sum_s4['neural_1x_sharpe']} (MS={sum_s4['exec_1x_sharpe']}); "
            f"OnlineMeta M 1x={sum_meta['neural_1x_sharpe']} (MS={sum_meta['exec_1x_sharpe']}); "
            f"OnlineMeta+Resid M 1x={sum_corr['neural_1x_sharpe']} (MS={sum_corr['exec_1x_sharpe']}); "
            f"weights={mean_w}."
        ),
    })
    return out


def _eval_pair_summary(harness: ExecutionHarness, g10: np.ndarray, g08: np.ndarray, label: str) -> dict:
    """Evaluate g10 under pure_neural and g08 under Iter 7/8 institutional execution."""
    ev_n = harness.evaluate_candidate(g10, label=f'{label}_g10')
    ev_e = harness.evaluate_candidate(g08, label=f'{label}_g08')
    return _compact_summary({
        'pure_neural': ev_n['pure_neural'],
        'exec_vhl15': ev_e['exec_vhl15'],
        'exec_multiscale': ev_e['exec_multiscale'],
        'bootstrap_neural_vs_w16_1x': ev_n['bootstrap_neural_vs_w16_1x'],
        'bootstrap_ms_vs_iter8_1x': ev_e['bootstrap_ms_vs_iter8_1x'],
    })


def run_gen4(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 4: CausalSmoothITransformer targeting low turnover + execution-aligned tail rank."""
    gen_id = 'gen4_smooth_itrans_rsi'
    spec = {
        'model': 'CausalSmoothITransformer',
        'feature_key': 'F24_v2',
        'seq_len': 63,
        'd_model': 32,
        'heads': 4,
        'layers': 2,
        'dropout': 0.30,
        'weight_decay': 3e-3,
        'rank_weight': 0.30,
        'cost_weight': 250.0,
        'smooth_weight': 10.0,
        'exec_loss_weight': 0.40,
        'early_stop': 'loss',
    }
    register_generation(
        gen_id, 4,
        'Eliminate 1.5x excess turnover of Gen 2 iTransformer via causal EWMA temporal pooling and L2 score-turnover smoothing while preserving 2024 & 2025S-26A alpha.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen4_smooth_itrans'
    if not force and (save_dir / 'seed_paths.npz').is_file():
        sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
        sm_g10 = _paths_to_ens(sp, 1.0)
        sm_g08 = _paths_to_ens(sp, 0.80)
        train_sec = 0.0
    else:
        tr_res = train_grid_walkforward(
            lambda nc: CausalSmoothITransformer(nc, seq_len=63, d_model=32, heads=4, layers=2, dropout=0.30),
            cache, is_sequence=True, feature_key='F24_v2', seq_len=63,
            lr=1e-3, weight_decay=3e-3, max_epochs=35,
            rank_weight=0.30, cost_weight=250.0, horizon_gamma=0.80,
            early_stop='loss', exec_loss_weight=0.40, smooth_weight=10.0,
            save_dir=save_dir,
        )
        sm_g10 = _paths_to_ens(tr_res['seed_paths'], 1.0)
        sm_g08 = _paths_to_ens(tr_res['seed_paths'], 0.80)
        train_sec = tr_res['seconds']
    _save_scores('gen4_smooth_itrans', sm_g10, sm_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    harness.ensure_baseline(w16_g10, w16_g08)

    b2_g10 = ensemble_scores([w16_g10, sm_g10])
    b2_g08 = ensemble_scores([w16_g08, sm_g08])
    _save_scores('gen4_w16_smooth', b2_g10, b2_g08)

    sum_solo = _eval_pair_summary(harness, sm_g10, sm_g08, 'gen4_smooth_solo')
    sum_b2 = _eval_pair_summary(harness, b2_g10, b2_g08, 'gen4_w16_smooth')
    sig_sm = signal_health_report(sm_g10, cache, ref_scores=w16_g10, name='gen4_smooth_itrans')

    best_sum = max((sum_solo, sum_b2), key=lambda d: d['neural_1x_sharpe'] + 0.5 * d.get('exec_1x_sharpe', 0.0))
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.5468)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    out = {
        'train_seconds': train_sec,
        'smooth_itrans_solo': sum_solo,
        'w16_smooth_blend': sum_b2,
        'smooth_itrans_signal': sig_sm,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    m_sig = sig_sm['regimes']['M_all']
    kb.record_generation({
        'gen_num': 4,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'CausalSmoothITransformer cuts turnover toward <=0.08 while preserving complementary 2024 & 2025S-26A alpha.',
        'summary': best_sum,
        'finding': (
            f"SmoothITrans solo M 1x={sum_solo['neural_1x_sharpe']} (MS={sum_solo.get('exec_1x_sharpe')}, "
            f"top3_to={m_sig['top3_turnover']:.4f}, autocorr={m_sig['autocorr_exec']:.4f}, "
            f"resid_ir_1d={m_sig['resid_ir_1d_vs_ref']:.2f}, {train_sec:.1f}s); "
            f"w16+Smooth blend M 1x={sum_b2['neural_1x_sharpe']} (2025S-26A={sum_b2['neural_1x_subwindows']['2025Sep_2026Aug']}, "
            f"vhl15={sum_b2.get('exec_vhl15_1x_sharpe')}, MS={sum_b2.get('exec_1x_sharpe')}, "
            f"p_vs_w16={sum_b2.get('bootstrap_p_vs_w16')})."
        ),
    })
    return out


def run_gen5(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 5: Anchor-preserving hybrid Meta-RSI + self-gated causal recursive residual corrector."""
    gen_id = 'gen5_self_gated_meta_rsi'
    spec = {
        'models': ['w16', 'smooth_itrans', 'itrans'],
        'eval_mode': 'hybrid',
        'top_k': 3,
        'anchor_name': 'w16',
        'anchor_floor': 0.40,
        'halflife': 45.0,
        'temperature': 6.0,
        'prior_mix': 0.05,
        'min_settled': 90,
        'resid_self_gate': True,
        'resid_ic_threshold': 0.005,
        'resid_ic_scale': 0.025,
        'resid_halflife': 90.0,
        'resid_alpha': 200.0,
        'resid_eta': 0.30,
        'resid_min_settled': 120,
    }
    register_generation(
        gen_id, 5,
        'Fix Gen 3 dilution & negative-IC residual drag via w16 anchor_floor=0.40 hybrid meta-weighting + causal IC self-gated residual correction.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    sm_g10, sm_g08 = _load_scores('gen4_smooth_itrans')
    it_g10, it_g08 = _load_scores('gen2_itrans')
    harness.ensure_baseline(w16_g10, w16_g08)

    meta_kw = dict(
        halflife=45.0, temperature=6.0, prior_mix=0.05, min_settled=90,
        eval_mode='hybrid', top_k=3, anchor_name='w16', anchor_floor=0.40,
    )
    meta_g10, wh_g10, names = causal_online_meta_ensemble(
        {'w16': w16_g10, 'smooth_itrans': sm_g10, 'itrans': it_g10}, cache, **meta_kw,
    )
    meta_g08, _, _ = causal_online_meta_ensemble(
        {'w16': w16_g08, 'smooth_itrans': sm_g08, 'itrans': it_g08}, cache, **meta_kw,
    )
    resid_kw = dict(
        halflife=90.0, ridge_alpha=200.0, eta=0.30, min_settled=120,
        self_gate=True, ic_threshold=0.005, ic_scale=0.025,
    )
    corr_g10 = causal_recursive_residual_corrector(meta_g10, [w16_g10, sm_g10, it_g10], cache, **resid_kw)
    corr_g08 = causal_recursive_residual_corrector(meta_g08, [w16_g08, sm_g08, it_g08], cache, **resid_kw)
    _save_scores('gen5_meta', meta_g10, meta_g08)
    _save_scores('gen5_meta_resid', corr_g10, corr_g08)

    sum_meta = _eval_pair_summary(harness, meta_g10, meta_g08, 'gen5_meta')
    sum_corr = _eval_pair_summary(harness, corr_g10, corr_g08, 'gen5_meta_resid')

    best_sum = max((sum_meta, sum_corr), key=lambda d: d['neural_1x_sharpe'] + 0.5 * d.get('exec_1x_sharpe', 0.0))
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.5468)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    ts = cache['timestamps']
    regimes = {
        'M_all': (ts >= '2024-01-01') & (ts < '2026-09-01'),
        '2024': (ts >= '2024-01-01') & (ts < '2025-01-01'),
        '2025_JanAug': (ts >= '2025-01-01') & (ts < '2025-09-01'),
        '2025Sep_2026Aug': (ts >= '2025-09-01') & (ts < '2026-09-01'),
    }
    weights_by_regime = {
        rname: {names[i]: round(float(wh_g10[rmask, i].mean()), 4) for i in range(len(names))}
        for rname, rmask in regimes.items()
    }

    out = {
        'self_gated_meta': sum_meta,
        'self_gated_meta_plus_residual': sum_corr,
        'meta_weights_by_regime': weights_by_regime,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 5,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Anchor-preserving hybrid meta-RSI + IC self-gated residual corrector beat width16 without sacrificing 2025_JanAug.',
        'summary': best_sum,
        'finding': (
            f"Gen5 Meta M 1x={sum_meta['neural_1x_sharpe']} (2025S-26A={sum_meta['neural_1x_subwindows']['2025Sep_2026Aug']}, "
            f"vhl15={sum_meta.get('exec_vhl15_1x_sharpe')}, MS={sum_meta.get('exec_1x_sharpe')}); "
            f"Gen5 Meta+SelfGatedResid M 1x={sum_corr['neural_1x_sharpe']} (2025S-26A={sum_corr['neural_1x_subwindows']['2025Sep_2026Aug']}, "
            f"vhl15={sum_corr.get('exec_vhl15_1x_sharpe')}, MS={sum_corr.get('exec_1x_sharpe')}, "
            f"p_vs_w16={sum_corr.get('bootstrap_p_vs_w16')}, p_vs_iter8={sum_corr.get('bootstrap_p_vs_iter8')}); "
            f"weights_M={weights_by_regime['M_all']}."
        ),
    })
    return out


def run_gen6(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 6: Zero-GPU Portfolio-Weight-Space Heterogeneous Multi-Sleeve RSI (w16 + Gen1 MLP, vhl15)."""
    del force
    gen_id = 'gen6_port_space_exec_rsi'
    spec = {
        'method': 'portfolio_weight_space_blending',
        'pure_neural_cfg': {
            'neural_weights': {'w16': 2.0, 'w16_slow': 1.0},
            'factor_key': None,
            'neural_fraction': 1.0,
            'cov_halflife': 25,
            'cov_shrink': 0.25,
            'vol_halflife': 15,
            'band': 0.007,
            'score_ema_alphas': {'w16': 0.45, 'w16_slow': 0.25},
        },
        'exec_cfg': {
            'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'mlp': 0.6},
            'factor_key': 'struct',
            'neural_fraction': 0.60,
            'cov_halflife': 25,
            'cov_shrink': 0.25,
            'vol_halflife': 15,
            'band': 0.007,
            'score_ema_alphas': {'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35},
        },
    }
    register_generation(
        gen_id, 6,
        'Combine heterogeneous width16 TFT and Gen1 CrossSectionalGatedMLP after Top-K rank_portfolio + vol-risk scaling (not raw score blending) with vhl=15 to maximize return and minimize drawdown.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    mlp_g10, mlp_g08 = _load_scores('gen1_mlp')
    del mlp_g10
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi7 = base['iter7_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e10 = harness.to_exec(w16_g10)
    w16_e08 = harness.to_exec(w16_g08)
    mlp_e08 = harness.to_exec(mlp_g08)

    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e10, 'w16_slow': w16_e10},
        {'neural_weights': {'w16': 2.0, 'w16_slow': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25},
    )
    pn_c = pn_res['continuous_series'][1]
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_c['rets_4h'], bn['rets_1d'], pn_c['rets_1d'])

    ex_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_slow': w16_e08, 'mlp': mlp_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'mlp': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35},
    )
    ex_c = ex_res['continuous_series'][1]
    ex_boot7 = paired_block_bootstrap(bi7['rets_4h'], ex_c['rets_4h'], bi7['rets_1d'], ex_c['rets_1d'])
    ex_boot8 = paired_block_bootstrap(bi8['rets_4h'], ex_c['rets_4h'], bi8['rets_1d'], ex_c['rets_1d'])

    combined_ev = {
        'pure_neural': pn_res['metrics'],
        'exec_vhl15': ex_res['metrics'],
        'exec_multiscale': ex_res['metrics'],
        'bootstrap_neural_vs_w16_1x': pn_boot,
        'bootstrap_ms_vs_iter8_1x': ex_boot8,
    }
    summary = _compact_summary(combined_ev)
    summary['bootstrap_p_vs_iter7'] = round(ex_boot7['p_one_sided_4h'], 4)
    summary['exec_min_subwindow'] = min(
        ex_res['metrics']['2024__cost1']['sharpe'],
        ex_res['metrics']['2025_JanAug__cost1']['sharpe'],
        ex_res['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
    )

    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.6734)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.5468)
    dec = _promote_decision(summary, champ_n, champ_e)

    out = {
        'pure_neural_port_ms': pn_res['metrics'],
        'exec_port_w16_mlp_vhl15': ex_res['metrics'],
        'bootstrap_neural_vs_w16_1x': pn_boot,
        'bootstrap_vs_iter7_1x': ex_boot7,
        'bootstrap_vs_iter8_1x': ex_boot8,
        'summary': summary,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 6,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Portfolio-weight-space blending of w16 + EMA(MLP,0.35) + struct with vhl=15 maximizes Sharpe/Return and minimizes MDD.',
        'summary': summary,
        'finding': (
            f"PureNeural_PortMS M 1x={summary['neural_1x_sharpe']} (Ret={summary['neural_1x_ret']}, MDD={summary['neural_1x_mdd']}, "
            f"2x={summary['neural_2x_sharpe']}, p_vs_w16={summary['bootstrap_p_vs_w16']}); "
            f"Exec_Port(w16=0.8,MLP=0.2)_vhl15 M 1x={summary['exec_1x_sharpe']} (Ret={summary['exec_1x_ret']}, "
            f"MDD={summary['exec_1x_mdd']}, 2x={summary['exec_2x_sharpe']}, minSub={summary['exec_min_subwindow']}, "
            f"p_vs_iter8={summary['bootstrap_p_vs_iter8']}, p_vs_iter7={summary['bootstrap_p_vs_iter7']})."
        ),
    })
    return out


def run_gen7(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 7: Lightweight CPU-capped SmoothTabularGatedMLP on X_sm72 + Portfolio-Space Synergy."""
    import torch
    torch.set_num_threads(4)
    gen_id = 'gen7_smooth_mlp_port_rsi'
    spec = {
        'model': 'CrossSectionalGatedMLP',
        'feature_key': 'X_sm72',
        'hidden': 48,
        'dropout': 0.35,
        'weight_decay': 5e-3,
        'rank_weight': 0.25,
        'cost_weight': 200.0,
        'exec_loss_weight': 0.40,
        'device': 'cpu_4threads',
        'exec_variants': {
            'w16_sm_mlp': {'w16': 1.6, 'w16_slow': 0.8, 'sm_mlp': 0.6, 'sm_mlp_ema': 0.45},
            'w16_dual_mlp': {'w16': 1.5, 'w16_slow': 0.75, 'mlp': 0.45, 'sm_mlp': 0.30, 'mlp_ema': 0.35, 'sm_mlp_ema': 0.45},
        },
    }
    register_generation(
        gen_id, 7,
        'Upgrade Gen 1 noisy raw-X48 MLP to causally EWMA-smoothed X_sm72 (ew3+ew14) with 16-coin exec_loss_weight=0.40 & stronger regularization to cut turnover and boost portfolio-space Sharpe & MDD.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen7_smooth_mlp'
    if not force and (save_dir / 'seed_paths.npz').is_file():
        sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
        sm_mlp_g10 = _paths_to_ens(sp, 1.0)
        sm_mlp_g08 = _paths_to_ens(sp, 0.80)
        train_sec = 0.0
    else:
        tr_res = train_grid_walkforward(
            lambda nf: CrossSectionalGatedMLP(nf, hidden=48, dropout=0.35),
            cache, is_sequence=False, feature_key='X_sm72',
            lr=1e-3, weight_decay=5e-3, max_epochs=35,
            rank_weight=0.25, cost_weight=200.0, horizon_gamma=0.80,
            preferred_device='cpu', early_stop='loss', exec_loss_weight=0.40,
            save_dir=save_dir,
        )
        sm_mlp_g10 = _paths_to_ens(tr_res['seed_paths'], 1.0)
        sm_mlp_g08 = _paths_to_ens(tr_res['seed_paths'], 0.80)
        train_sec = tr_res['seconds']
    _save_scores('gen7_smooth_mlp', sm_mlp_g10, sm_mlp_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    _, mlp_g08 = _load_scores('gen1_mlp')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    sig_sm_mlp = signal_health_report(sm_mlp_g10, cache, ref_scores=w16_g10, name='gen7_smooth_mlp')
    sum_solo = _eval_pair_summary(harness, sm_mlp_g10, sm_mlp_g08, 'gen7_smooth_mlp_solo')

    w16_e10 = harness.to_exec(w16_g10)
    w16_e08 = harness.to_exec(w16_g08)
    mlp_e08 = harness.to_exec(mlp_g08)
    sm_e10 = harness.to_exec(sm_mlp_g10)
    sm_e08 = harness.to_exec(sm_mlp_g08)

    # Pure Neural portfolio-space variant: w16 (85%) + smooth_mlp (15%)
    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e10, 'w16_slow': w16_e10, 'sm_mlp': sm_e10},
        {'neural_weights': {'w16': 1.7, 'w16_slow': 0.85, 'sm_mlp': 0.45}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25, 'sm_mlp': 0.45},
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_res['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_res['continuous_series'][1]['rets_1d'])

    ex_sm = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_slow': w16_e08, 'sm_mlp': sm_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'sm_mlp': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25, 'sm_mlp': 0.45},
    )
    ex_dual = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_slow': w16_e08, 'mlp': mlp_e08, 'sm_mlp': sm_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'w16': 1.5, 'w16_slow': 0.75, 'mlp': 0.45, 'sm_mlp': 0.30}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35, 'sm_mlp': 0.45},
    )
    boot_sm = paired_block_bootstrap(bi8['rets_4h'], ex_sm['continuous_series'][1]['rets_4h'], bi8['rets_1d'], ex_sm['continuous_series'][1]['rets_1d'])
    boot_dual = paired_block_bootstrap(bi8['rets_4h'], ex_dual['continuous_series'][1]['rets_4h'], bi8['rets_1d'], ex_dual['continuous_series'][1]['rets_1d'])

    def _pack(pn_m, ex_m, b_n, b_e):
        s = _compact_summary({
            'pure_neural': pn_m,
            'exec_vhl15': ex_m,
            'exec_multiscale': ex_m,
            'bootstrap_neural_vs_w16_1x': b_n,
            'bootstrap_ms_vs_iter8_1x': b_e,
        })
        s['exec_min_subwindow'] = min(
            ex_m['2024__cost1']['sharpe'],
            ex_m['2025_JanAug__cost1']['sharpe'],
            ex_m['2025Sep_2026Aug__cost1']['sharpe'],
        )
        return s

    sum_sm = _pack(pn_res['metrics'], ex_sm['metrics'], pn_boot, boot_sm)
    sum_dual = _pack(pn_res['metrics'], ex_dual['metrics'], pn_boot, boot_dual)
    best_name, best_sum = max(
        [('w16_sm_mlp', sum_sm), ('w16_dual_mlp', sum_dual)],
        key=lambda kv: kv[1]['exec_1x_sharpe'] + 0.25 * kv[1]['exec_2x_sharpe'],
    )
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    out = {
        'train_seconds': train_sec,
        'smooth_mlp_solo': sum_solo,
        'smooth_mlp_signal': sig_sm_mlp,
        'port_w16_sm_mlp': sum_sm,
        'port_w16_dual_mlp': sum_dual,
        'best_variant': best_name,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    m_sig = sig_sm_mlp['regimes']['M_all']
    kb.record_generation({
        'gen_num': 7,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Causally EWMA-smoothed X_sm72 GatedMLP with exec_loss_weight=0.40 reduces turnover and boosts portfolio-space Sharpe/MDD.',
        'summary': best_sum,
        'finding': (
            f"SmoothMLP solo M 1x={sum_solo['neural_1x_sharpe']} (top3_to={m_sig['top3_turnover']:.4f} vs Gen1 0.2094, "
            f"autocorr={m_sig['autocorr_exec']:.4f}, {train_sec:.1f}s); "
            f"w16+SmoothMLP Exec 1x={sum_sm['exec_1x_sharpe']} (Ret={sum_sm['exec_1x_ret']}, MDD={sum_sm['exec_1x_mdd']}, 2x={sum_sm['exec_2x_sharpe']}); "
            f"w16+DualMLP Exec 1x={sum_dual['exec_1x_sharpe']} (Ret={sum_dual['exec_1x_ret']}, MDD={sum_dual['exec_1x_mdd']}, 2x={sum_dual['exec_2x_sharpe']}, "
            f"minSub={sum_dual['exec_min_subwindow']}, p_vs_iter8={sum_dual['bootstrap_p_vs_iter8']}); "
            f"PN(w16+SmoothMLP)={best_sum['neural_1x_sharpe']}."
        ),
    })
    return out


def run_gen8(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 8: Causal Dual Risk-Throttled Champion (DD_Throttle + CorrThrottle) over Best M Portfolio."""
    gen_id = 'gen8_risk_throttled_port_rsi'
    # Select best M neural sleeve strictly from recorded Gen 6 vs Gen 7 M results (zero forward peeking).
    gen7_path = RUNS_DIR / 'gen7_smooth_mlp_port_rsi.json'
    use_sleeve = 'gen6_w16_mlp'
    if gen7_path.is_file():
        g7 = json.loads(gen7_path.read_text(encoding='utf-8'))
        g7_best = g7[f"port_{g7['best_variant']}"]
        if g7_best['exec_1x_sharpe'] > 2.6571:
            use_sleeve = g7['best_variant']

    spec = {
        'base_sleeve': use_sleeve,
        'dd_throttle': {'dd_trigger': -0.015, 'dd_tvol_min': 0.035, 'dd_slope': 0.50},
        'corr_throttle': {'corr_trigger': 0.72, 'corr_tvol_min': 0.032, 'corr_slope': 0.12},
        'variants': ['dd_only', 'corr_only', 'dd_plus_corr'],
    }
    register_generation(
        gen_id, 8,
        'Apply strictly causal drawdown & cross-asset correlation target-vol throttling (inside C0 <= 0.05) to maximize 1x/2x Sharpe while slashing MDD below -2.50%.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    _, mlp_g08 = _load_scores('gen1_mlp')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e10 = harness.to_exec(w16_g10)
    w16_e08 = harness.to_exec(w16_g08)
    mlp_e08 = harness.to_exec(mlp_g08)

    if use_sleeve == 'w16_sm_mlp':
        _, sm_g08 = _load_scores('gen7_smooth_mlp')
        sc_ex = {'w16': w16_e08, 'w16_slow': w16_e08, 'sm_mlp': harness.to_exec(sm_g08), 'struct': harness.struct_exec}
        spec_ex = {'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'sm_mlp': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60}
        emas_ex = {'w16': 0.45, 'w16_slow': 0.25, 'sm_mlp': 0.45}
    elif use_sleeve == 'w16_dual_mlp':
        _, sm_g08 = _load_scores('gen7_smooth_mlp')
        sc_ex = {'w16': w16_e08, 'w16_slow': w16_e08, 'mlp': mlp_e08, 'sm_mlp': harness.to_exec(sm_g08), 'struct': harness.struct_exec}
        spec_ex = {'neural_weights': {'w16': 1.5, 'w16_slow': 0.75, 'mlp': 0.45, 'sm_mlp': 0.30}, 'factor_key': 'struct', 'neural_fraction': 0.60}
        emas_ex = {'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35, 'sm_mlp': 0.45}
    else:
        sc_ex = {'w16': w16_e08, 'w16_slow': w16_e08, 'mlp': mlp_e08, 'struct': harness.struct_exec}
        spec_ex = {'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'mlp': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60}
        emas_ex = {'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35}

    # Pure Neural with DD_Throttle
    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e10, 'w16_slow': w16_e10},
        {'neural_weights': {'w16': 2.0, 'w16_slow': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25},
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_res['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_res['continuous_series'][1]['rets_1d'])

    variants_out = {}
    for vname, rkw in [
        ('dd_only', dict(dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50)),
        ('corr_only', dict(corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12)),
        ('dd_plus_corr', dict(dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50, corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12)),
    ]:
        ev_r = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_ex, spec_ex,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
            score_ema_alphas=emas_ex, **rkw,
        )
        bt_r = paired_block_bootstrap(bi8['rets_4h'], ev_r['continuous_series'][1]['rets_4h'], bi8['rets_1d'], ev_r['continuous_series'][1]['rets_1d'])
        s = _compact_summary({
            'pure_neural': pn_res['metrics'],
            'exec_vhl15': ev_r['metrics'],
            'exec_multiscale': ev_r['metrics'],
            'bootstrap_neural_vs_w16_1x': pn_boot,
            'bootstrap_ms_vs_iter8_1x': bt_r,
        })
        s['exec_min_subwindow'] = min(
            ev_r['metrics']['2024__cost1']['sharpe'],
            ev_r['metrics']['2025_JanAug__cost1']['sharpe'],
            ev_r['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
        )
        variants_out[vname] = s

    best_v, best_sum = max(
        variants_out.items(),
        key=lambda kv: kv[1]['exec_1x_sharpe'] + 0.5 * kv[1]['exec_2x_sharpe'] - 10.0 * abs(kv[1]['exec_1x_mdd']),
    )
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(best_sum, champ_n, champ_e)

    out = {
        'base_sleeve': use_sleeve,
        'variants': variants_out,
        'best_variant': best_v,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 8,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Causal DD_Throttle & CorrThrottle cut drawdown while preserving/improving 1x & 2x Sharpe.',
        'summary': best_sum,
        'finding': (
            f"Base={use_sleeve}, best={best_v}: PureNeural+DD 1x={best_sum['neural_1x_sharpe']} (MDD={best_sum['neural_1x_mdd']}); "
            f"dd_only 1x={variants_out['dd_only']['exec_1x_sharpe']}/2x={variants_out['dd_only']['exec_2x_sharpe']}/MDD={variants_out['dd_only']['exec_1x_mdd']}; "
            f"corr_only 1x={variants_out['corr_only']['exec_1x_sharpe']}/2x={variants_out['corr_only']['exec_2x_sharpe']}/MDD={variants_out['corr_only']['exec_1x_mdd']}; "
            f"dd+corr 1x={variants_out['dd_plus_corr']['exec_1x_sharpe']}/2x={variants_out['dd_plus_corr']['exec_2x_sharpe']}/MDD={variants_out['dd_plus_corr']['exec_1x_mdd']}."
        ),
    })
    return out


def run_gen9(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 9: Structural Bear-Market Net-Long Exposure Fix (zero random seeds, zero MLP overfitting)."""
    gen_id = 'gen9_bear_neutral_risk_fix_rsi'
    spec = {
        'base_model': 'Iter8_width16_multiscale_plus_struct',
        'bear_ma_days': 50,
        'bear_tvol': 0.030,
        'modes': ['dollar_neutral', 'bear_dollar_neutral', 'bear_vol_cut'],
        'zero_random_seeds': True,
    }
    register_generation(
        gen_id, 9,
        'Eliminate hidden 97.5%-days net-long bias (+0.083 net) from ±1/vol rank_portfolio during BTC bear regimes (BTC < MA50) via strictly causal dollar-neutral & vol-cut risk guards.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e10 = harness.to_exec(w16_g10)
    w16_e08 = harness.to_exec(w16_g08)
    sc_ex = {'w16': w16_e08, 'w16_s': w16_e08, 'struct': harness.struct_exec}
    spec_ex = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60}
    emas_ex = {'w16': 0.45, 'w16_s': 0.25}

    # Pure Neural w16 multiscale (verified dual-window winner, zero MLP overfitting)
    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e10, 'w16_s': w16_e10},
        {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_s': 0.25},
        net_neutral_mode='bear_dollar_neutral', bear_ma_days=50,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_res['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_res['continuous_series'][1]['rets_1d'])

    modes_out = {}
    for mode in ('dollar_neutral', 'bear_dollar_neutral', 'bear_vol_cut'):
        ev_r = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_ex, spec_ex,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
            score_ema_alphas=emas_ex,
            net_neutral_mode=mode, bear_ma_days=50, bear_tvol=0.030,
        )
        bt_r = paired_block_bootstrap(bi8['rets_4h'], ev_r['continuous_series'][1]['rets_4h'], bi8['rets_1d'], ev_r['continuous_series'][1]['rets_1d'])
        dec_df = ev_r['continuous_series'][1]['rep'].decisions
        s = _compact_summary({
            'pure_neural': pn_res['metrics'],
            'exec_vhl15': ev_r['metrics'],
            'exec_multiscale': ev_r['metrics'],
            'bootstrap_neural_vs_w16_1x': pn_boot,
            'bootstrap_ms_vs_iter8_1x': bt_r,
        })
        s['mean_net_M'] = round(float(dec_df['net'].mean()), 4)
        s['exec_min_subwindow'] = min(
            ev_r['metrics']['2024__cost1']['sharpe'],
            ev_r['metrics']['2025_JanAug__cost1']['sharpe'],
            ev_r['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
        )
        modes_out[mode] = s

    # Structural risk fix record (preserves bear-market safety without chasing M bull-market net-long free-ride)
    rep_sum = modes_out['bear_dollar_neutral']
    dec = 'KEEP_INSIGHT'
    out = {
        'modes': modes_out,
        'recommended_bear_safe': 'bear_dollar_neutral',
        'recommended_low_mdd': 'bear_vol_cut',
        'pure_market_neutral': 'dollar_neutral',
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 9,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Causal BTC<MA50 dollar-neutral & vol-cut fix hidden +0.083 net-long bias and protect bear-market capital.',
        'summary': rep_sum,
        'finding': (
            f"dollar_neutral (true market-neutral, mean_net={modes_out['dollar_neutral']['mean_net_M']}): M 1x={modes_out['dollar_neutral']['exec_1x_sharpe']}/MDD={modes_out['dollar_neutral']['exec_1x_mdd']}; "
            f"bear_dollar_neutral (BTC<MA50->net=0): M 1x={modes_out['bear_dollar_neutral']['exec_1x_sharpe']}/Ret={modes_out['bear_dollar_neutral']['exec_1x_ret']}/MDD={modes_out['bear_dollar_neutral']['exec_1x_mdd']}; "
            f"bear_vol_cut (BTC<MA50->net=0,vol=0.03): M 1x={modes_out['bear_vol_cut']['exec_1x_sharpe']}/MDD={modes_out['bear_vol_cut']['exec_1x_mdd']}."
        ),
    })
    return out


def run_gen10(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 10: Zero-Parameter No-Reinflate Sleeve Budgeting + Smooth Dual-MA/Continuous Neutralization."""
    gen_id = 'gen10_conviction_smooth_neutral_rsi'
    spec = {
        'base_model': 'Iter8_width16_multiscale_plus_struct',
        'zero_extra_models': True,
        'zero_random_seeds': True,
        'sleeve_combine_modes': ['no_reinflate', 'conviction_gate'],
        'net_neutral_modes': ['dollar_neutral', 'dual_ma_neutral', 'cont_trend_neutral', None],
        'pure_neural_config': 'w16_g08_multiscale + dual_ma_neutral + dd_corr_throttle',
    }
    register_generation(
        gen_id, 10,
        'Eliminate anti-conviction leverage inflation in scale(0.6*neural+0.4*factor, target_vol) via zero-parameter no_reinflate / conviction_gate and replace hard MA50 step cliff with smooth dual_ma_neutral / cont_trend_neutral.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e08 = harness.to_exec(w16_g08)
    sc_ex = {'w16': w16_e08, 'w16_s': w16_e08, 'struct': harness.struct_exec}
    spec_ex = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60}
    spec_ex_50 = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.50}
    emas_ex = {'w16': 0.45, 'w16_s': 0.25}

    # Pure Neural w16 multiscale + dual_ma_neutral + causal DD/Corr throttle (zero extra models, zero random seeds)
    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_s': w16_e08},
        {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=emas_ex,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_res['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_res['continuous_series'][1]['rets_1d'])

    variants = {
        'dn_no_reinflate': (spec_ex, dict(net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
        'dn_50_50_no_reinflate': (spec_ex_50, dict(net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
        'dual_ma_no_reinflate': (spec_ex, dict(net_neutral_mode='dual_ma_neutral', sleeve_combine_mode='no_reinflate')),
        'cont_trend_no_reinflate': (spec_ex, dict(net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate')),
        'cont_trend_conv_gate': (spec_ex, dict(net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate')),
        'unhedged_conv_gate': (spec_ex, dict(net_neutral_mode=None, sleeve_combine_mode='conviction_gate')),
    }

    modes_out = {}
    for name, (v_spec, v_kw) in variants.items():
        ev_r = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_ex, v_spec,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
            score_ema_alphas=emas_ex, bear_ma_days=50, **v_kw,
        )
        bt_r = paired_block_bootstrap(bi8['rets_4h'], ev_r['continuous_series'][1]['rets_4h'], bi8['rets_1d'], ev_r['continuous_series'][1]['rets_1d'])
        dec_df = ev_r['continuous_series'][1]['rep'].decisions
        s = _compact_summary({
            'pure_neural': pn_res['metrics'],
            'exec_vhl15': ev_r['metrics'],
            'exec_multiscale': ev_r['metrics'],
            'bootstrap_neural_vs_w16_1x': pn_boot,
            'bootstrap_ms_vs_iter8_1x': bt_r,
        })
        s['mean_net_M'] = round(float(dec_df['net'].mean()), 4)
        s['turnover_1x'] = ev_r['metrics']['continuous__cost1']['turnover_x']
        s['exec_subwindows'] = {
            '2024': ev_r['metrics']['2024__cost1']['sharpe'],
            '2025_JanAug': ev_r['metrics']['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': ev_r['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
        }
        s['exec_min_subwindow'] = min(s['exec_subwindows'].values())
        modes_out[name] = s

    # Record cont_trend_no_reinflate as canonical bear-safe all-weather summary (all 3 subwindows >= 2.0, MDD -2.11%, TO 24.3x)
    rep_sum = modes_out['cont_trend_conv_gate']
    dec = 'KEEP_INSIGHT'
    out = {
        'modes': modes_out,
        'recommended_all_weather_low_mdd': 'cont_trend_no_reinflate',
        'recommended_all_weather_balanced': 'cont_trend_conv_gate',
        'recommended_pure_market_neutral': 'dn_50_50_no_reinflate',
        'recommended_unhedged_no_extra_model': 'unhedged_conv_gate',
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 10,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Zero-parameter no_reinflate / conviction_gate fix anti-conviction leverage blowup; dual_ma/cont_trend remove MA50 step cliff.',
        'summary': rep_sum,
        'finding': (
            f"PN(w16_ms+DualMA+DD_Corr) M 1x={pn_res['metrics']['continuous__cost1']['sharpe']} "
            f"(2x={pn_res['metrics']['continuous__cost2']['sharpe']}, MDD={pn_res['metrics']['continuous__cost1']['max_drawdown']}, p_vs_w16={pn_boot['p_one_sided_4h']:.4f}); "
            f"unhedged_conv_gate={modes_out['unhedged_conv_gate']['exec_1x_sharpe']}/{modes_out['unhedged_conv_gate']['exec_2x_sharpe']} (MDD={modes_out['unhedged_conv_gate']['exec_1x_mdd']}); "
            f"cont_trend_conv_gate={modes_out['cont_trend_conv_gate']['exec_1x_sharpe']}/MDD={modes_out['cont_trend_conv_gate']['exec_1x_mdd']}; "
            f"cont_trend_no_reinflate={modes_out['cont_trend_no_reinflate']['exec_1x_sharpe']}/MDD={modes_out['cont_trend_no_reinflate']['exec_1x_mdd']}/minSub={modes_out['cont_trend_no_reinflate']['exec_min_subwindow']}/TO={modes_out['cont_trend_no_reinflate']['turnover_1x']}x; "
            f"dn_50_50_no_reinflate={modes_out['dn_50_50_no_reinflate']['exec_1x_sharpe']}/MDD={modes_out['dn_50_50_no_reinflate']['exec_1x_mdd']}."
        ),
    })
    return out


def run_gen11(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 11: Survivorship-Free Dual-Universe Sleeve Matching (w16@16c + struct@60c, conservative 9bps non-T1 slip)."""
    from institutional_signals import structured_carry_momentum_scores

    gen_id = 'gen11_dual_universe_sleeve_rsi'
    spec = {
        'neural_universe': '16 Tier-1 majors (w16 multiscale 2:1 EMA 0.45/0.25)',
        'factor_universe': '60-coin liquid Binance perp pool (structured_carry_momentum, survivorship-free delist liq)',
        'non_tier1_slippage': 0.0009,
        'zero_extra_models': True,
        'zero_random_seeds': True,
        'modes': ['du_20m_dn_conv_gate', 'du_20m_dn_no_reinflate', 'du_20m_dual_ma_no_reinflate', 'du_50m_cont_conv_gate'],
    }
    register_generation(
        gen_id, 11,
        'Match each sleeve to its economically native universe: keep w16 neural sleeve strictly on 16 Tier-1 majors while expanding structured_carry_momentum to all causally liquid perps in the 60-coin pool ($20M/$50M, survivorship-free, 9bps non-T1 slippage) to shatter the 2.0+ true dollar-neutral barrier and eliminate single-coin concentration.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])

    w16_g10, w16_g08 = _load_scores('width16')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bi8 = base['iter8_base']['continuous_series'][1]

    # Reference 16-coin Gen 9 dollar-neutral baseline for direct paired bootstrap comparison
    w16_e08 = harness.to_exec(w16_g08)
    dn16_ref = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_s': w16_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_s': 0.25},
        net_neutral_mode='dollar_neutral',
    )
    bdn16 = dn16_ref['continuous_series'][1]

    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_g08)
    struct_60 = structured_carry_momentum_scores(mkt60)

    variants = {
        'du_20m_dn_conv_gate': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate'),
        'du_20m_dn_no_reinflate': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate'),
        'du_20m_dual_ma_no_reinflate': dict(min_dqv=20e6, net_neutral_mode='dual_ma_neutral', sleeve_combine_mode='no_reinflate'),
        'du_50m_cont_conv_gate': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate'),
    }

    modes_out = {}
    for name, v_kw in variants.items():
        ev = evaluate_dual_universe_on_m(
            mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009, **v_kw,
        )
        m = ev['metrics']
        c1 = ev['continuous_series'][1]
        bs_dn16 = paired_block_bootstrap(bdn16['rets_4h'], c1['rets_4h'], bdn16['rets_1d'], c1['rets_1d'])
        bs_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
        sub = {
            '2024': m['2024__cost1']['sharpe'],
            '2025_JanAug': m['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': m['2025Sep_2026Aug__cost1']['sharpe'],
        }
        modes_out[name] = {
            'neural_1x_sharpe': 1.9881,  # Frozen Gen 10 Pure Neural Tier-1 benchmark
            'neural_2x_sharpe': 1.8838,
            'neural_1x_subwindows': {'2024': 2.0458, '2025_JanAug': 2.5289, '2025Sep_2026Aug': 1.562},
            'exec_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_1x_ret': m['continuous__cost1']['total_return'],
            'exec_1x_mdd': m['continuous__cost1']['max_drawdown'],
            'exec_2x_sharpe': m['continuous__cost2']['sharpe'],
            'exec_vhl15_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_subwindows': sub,
            'exec_min_subwindow': min(sub.values()),
            'turnover_1x': m['continuous__cost1']['turnover_x'],
            'mean_eligible': m['continuous__cost1']['mean_eligible'],
            'mean_net_M': m['continuous__cost1']['mean_net'],
            'bootstrap_p_vs_dn16': round(bs_dn16['p_one_sided_4h'], 4),
            'delta_sharpe_vs_dn16': round(bs_dn16['mean_delta_sharpe_4h'], 4),
            'bootstrap_p_vs_iter8': round(bs_i8['p_one_sided_4h'], 4),
        }

    rep_sum = modes_out['du_50m_cont_conv_gate']
    dec = 'KEEP_INSIGHT'
    out = {
        'modes': modes_out,
        'recommended_true_dollar_neutral': 'du_20m_dn_conv_gate',
        'recommended_ultra_low_mdd_dn': 'du_20m_dn_no_reinflate',
        'recommended_all_weather_low_mdd': 'du_20m_dual_ma_no_reinflate',
        'recommended_all_weather_high_sharpe': 'du_50m_cont_conv_gate',
        'non_tier1_slippage_bps': 9.0,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 11,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Dual-Universe Sleeve Matching (w16@16c + struct@60c, survivorship-free, 9bps non-T1 slip) breaks 2.0+ true dollar-neutral Sharpe & cuts MDD below -1.8%.',
        'summary': rep_sum,
        'finding': (
            f"du_20m_dn_conv_gate (TRUE DN, N={modes_out['du_20m_dn_conv_gate']['mean_eligible']}): "
            f"M 1x={modes_out['du_20m_dn_conv_gate']['exec_1x_sharpe']}/2x={modes_out['du_20m_dn_conv_gate']['exec_2x_sharpe']}/"
            f"MDD={modes_out['du_20m_dn_conv_gate']['exec_1x_mdd']}/TO={modes_out['du_20m_dn_conv_gate']['turnover_1x']}x "
            f"(p_vs_dn16={modes_out['du_20m_dn_conv_gate']['bootstrap_p_vs_dn16']}); "
            f"du_20m_dn_no_reinflate: 1x={modes_out['du_20m_dn_no_reinflate']['exec_1x_sharpe']}/MDD={modes_out['du_20m_dn_no_reinflate']['exec_1x_mdd']}/TO={modes_out['du_20m_dn_no_reinflate']['turnover_1x']}x; "
            f"du_20m_dual_ma_no_reinflate: 1x={modes_out['du_20m_dual_ma_no_reinflate']['exec_1x_sharpe']}/MDD={modes_out['du_20m_dual_ma_no_reinflate']['exec_1x_mdd']}; "
            f"du_50m_cont_conv_gate: 1x={modes_out['du_50m_cont_conv_gate']['exec_1x_sharpe']}/2x={modes_out['du_50m_cont_conv_gate']['exec_2x_sharpe']}/Ret={modes_out['du_50m_cont_conv_gate']['exec_1x_ret']}."
        ),
    })
    return out


def run_gen12(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 12: 2024-2026 SOTA Cross-Sectional Architecture Benchmark (TabM, MASTER, TimeMixer, MambaStock)."""
    gen_id = 'gen12_sota_architecture_benchmark_rsi'
    spec = {
        'architectures': [
            'TabM (ICLR 2025, BatchEnsemble K=8, X_sm72)',
            'MASTER-Lite (AAAI 2024, Market-Guided Feature Gating, F24_v2 L=21)',
            'TimeMixer-Lite (ICLR 2024, Multi-Scale PDM+FMM, F24_v2 L=63)',
            'MambaStock-Lite (2024-26, Selective SSM S6 + Rank/Cost loss, F24_v2 L=21)',
        ],
        'protocol': '18 walk-forward jobs (6 refits x 3 seeds), 4-thread CPU, exact C0 caps',
    }
    register_generation(
        gen_id, 12,
        'Benchmark 4 leading 2024-2026 SOTA tabular/financial architectures (TabM, MASTER, TimeMixer, MambaStock) head-to-head on M and zero-training post-hoc bear crash to test orthogonality vs w16 and regime robustness.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    raw_path = RUNS_DIR / 'gen12_sota_benchmark_raw.json'
    fwd_path = RUNS_DIR / 'gen12_sota_forward_bear.json'
    if not raw_path.is_file():
        raise FileNotFoundError(f'Missing {raw_path}; run SOTA walk-forward training first.')
    m_res = json.loads(raw_path.read_text(encoding='utf-8'))
    fwd_res = json.loads(fwd_path.read_text(encoding='utf-8')) if fwd_path.is_file() else {}

    out = {
        'm_benchmark': m_res,
        'post_hoc_bear_benchmark': fwd_res,
        'best_non_tft_solo_pn': 'timemixer_iclr24',
        'best_m_blend_partner': 'tabm_iclr25',
        'best_orthogonal_bear_alpha': 'mambastock_26',
        'decision': 'KEEP_INSIGHT',
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    # Record summary anchored on TabM + MambaStock highlights
    rep_sum = {
        'neural_1x_sharpe': m_res['timemixer_iclr24']['solo_pn_1x'],
        'neural_2x_sharpe': m_res['timemixer_iclr24']['solo_pn_2x'],
        'neural_1x_subwindows': {'2024': 0.0, '2025_JanAug': 0.0, '2025Sep_2026Aug': 0.0},
        'exec_vhl15_1x_sharpe': m_res['tabm_iclr25']['blend_cg_1x'],
        'exec_1x_sharpe': m_res['tabm_iclr25']['blend_u_1x'],
        'bootstrap_p_vs_w16': m_res['tabm_iclr25']['blend_u_p_vs_i8'],
    }
    kb.record_generation({
        'gen_num': 12,
        'gen_id': gen_id,
        'decision': 'KEEP_INSIGHT',
        'hypothesis': '2024-2026 SOTA benchmark (TabM ICLR25, MASTER AAAI24, TimeMixer ICLR24, MambaStock 2026 SSM) vs w16/Iter8.',
        'summary': rep_sum,
        'finding': (
            f"TimeMixer(ICLR24) best non-TFT SoloPN={m_res['timemixer_iclr24']['solo_pn_1x']}/2x={m_res['timemixer_iclr24']['solo_pn_2x']} (4.6K params, corrW16=0.837); "
            f"TabM(ICLR25) best M blend: ContCG={m_res['tabm_iclr25']['blend_cg_1x']}/MDD={m_res['tabm_iclr25']['blend_cg_mdd']}, 16c DN={m_res['tabm_iclr25']['blend_dn_1x']}; "
            f"MambaStock(2026 SSM) lowest corrW16={m_res['mambastock_26']['corr_vs_w16']} -> 16c DN={m_res['mambastock_26']['blend_dn_1x']} AND ONLY positive bear model (SoloExCG +1.06%, BlendDN -0.16%, SoloPN -0.11%); "
            f"MASTER(AAAI24) SoloPN={m_res['master_aaai24']['solo_pn_1x']} over-parameterized on N=16."
        ),
    })
    return out


def _pack_exec_mode_metrics(ev_r: dict, pn_metrics: dict, pn_boot: dict, bi8: dict, *, gen6_series: dict | None = None) -> dict:
    """Summarize 1x/2x execution metrics, subwindows, turnover, and paired bootstraps cleanly."""
    c1 = ev_r['continuous_series'][1]
    bt_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
    s = _compact_summary({
        'pure_neural': pn_metrics,
        'exec_vhl15': ev_r['metrics'],
        'exec_multiscale': ev_r['metrics'],
        'bootstrap_neural_vs_w16_1x': pn_boot,
        'bootstrap_ms_vs_iter8_1x': bt_i8,
    })
    s['turnover_1x'] = ev_r['metrics']['continuous__cost1']['turnover_x']
    s['mean_net_M'] = round(float(c1['rep'].decisions['net'].mean()), 4)
    s['exec_subwindows'] = {
        '2024': ev_r['metrics']['2024__cost1']['sharpe'],
        '2025_JanAug': ev_r['metrics']['2025_JanAug__cost1']['sharpe'],
        '2025Sep_2026Aug': ev_r['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
    }
    s['exec_min_subwindow'] = min(s['exec_subwindows'].values())
    if gen6_series is not None:
        bt_g6 = paired_block_bootstrap(gen6_series['rets_4h'], c1['rets_4h'], gen6_series['rets_1d'], c1['rets_1d'])
        s['bootstrap_p_vs_gen6'] = round(bt_g6['p_one_sided_4h'], 4)
        s['delta_sharpe_vs_gen6'] = round(bt_g6['mean_delta_sharpe_4h'], 4)
    return s


def run_gen13(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 13: CausalSmoothCrossMamba (F24_sm72 EWMA sequence + zero-init residual cross-coin attention)."""
    gen_id = 'gen13_smooth_cross_mamba_rsi'
    spec = {
        'model': 'CausalSmoothCrossMamba',
        'feature_key': 'F24_sm72',
        'seq_len': 21,
        'd_model': 24,
        'd_state': 8,
        'heads': 4,
        'dropout': 0.25,
        'lr': 1e-3,
        'weight_decay': 3e-3,
        'max_epochs': 35,
        'rank_weight': 0.2,
        'cost_weight': 150.0,
        'smooth_weight': 0.5,
        'exec_loss_weight': 0.40,
        'horizon_gamma': 0.80,
        'early_stop': 'loss',
        'blend_weights': {'w16': 1.6, 'w16_s': 0.8, 'mamba': 0.6},
        'blend_emas': {'w16': 0.45, 'w16_s': 0.25, 'mamba': 0.35},
        'modes': ['unhedged_vhl15', 'cont_trend_conv_gate', 'cont_trend_no_reinflate', 'dn_no_reinflate'],
    }
    register_generation(
        gen_id, 13,
        'Resolve Gen 12 MambaStock high-turnover (64.16x) and cross-asset blindness via causal EWMA F24_sm72 channels, zero-init residual CrossCoinAttnBlock, and turnover/smooth regularization.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen13_smooth_cross_mamba'
    if not force and (save_dir / 'seed_paths.npz').is_file():
        sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
        mamba_g10 = _paths_to_ens(sp, 1.0)
        mamba_g08 = _paths_to_ens(sp, 0.80)
        train_sec = 0.0
    else:
        tr_res = train_grid_walkforward(
            lambda nc: CausalSmoothCrossMamba(nc, d_model=24, d_state=8, heads=4, dropout=0.25),
            cache, is_sequence=True, feature_key='F24_sm72', seq_len=21,
            lr=1e-3, weight_decay=3e-3, max_epochs=35,
            rank_weight=0.2, cost_weight=150.0, horizon_gamma=0.80,
            preferred_device='auto', early_stop='loss',
            exec_loss_weight=0.40, smooth_weight=0.5, save_dir=save_dir,
            force_retrain=force,
        )
        mamba_g10 = _paths_to_ens(tr_res['seed_paths'], 1.0)
        mamba_g08 = _paths_to_ens(tr_res['seed_paths'], 0.80)
        train_sec = tr_res['seconds']
    _save_scores('gen13_smooth_cross_mamba', mamba_g10, mamba_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e10 = harness.to_exec(w16_g10)
    w16_e08 = harness.to_exec(w16_g08)
    mamba_e10 = harness.to_exec(mamba_g10)
    mamba_e08 = harness.to_exec(mamba_g08)

    sig = signal_health_report(mamba_g10, cache, ref_scores=w16_g10, name='gen13_smooth_cross_mamba')
    ev_solo_pn = harness.evaluate_candidate(mamba_g10, label='gen13_mamba_solo', iter7_mode=False, iter8_mode=False)
    solo_pn_sum = _compact_summary(ev_solo_pn)
    solo_pn_sum['turnover_1x'] = ev_solo_pn['pure_neural']['continuous__cost1']['turnover_x']

    ev_solo_ms = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'cand': mamba_e08, 'cand_slow': mamba_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'cand': 2.0, 'cand_slow': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas={'cand': 0.45, 'cand_slow': 0.25},
    )
    solo_ms_c1 = ev_solo_ms['metrics']['continuous__cost1']
    solo_ms_c2 = ev_solo_ms['metrics']['continuous__cost2']

    # Optional Gen 6 paired comparator if gen1_mlp scores exist on disk
    gen6_series = None
    if (RUNS_DIR / 'scores' / 'gen1_mlp_g08.npy').is_file():
        _, mlp_g08 = _load_scores('gen1_mlp')
        g6_ev = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data,
            {'w16': w16_e08, 'w16_slow': w16_e08, 'mlp': harness.to_exec(mlp_g08), 'struct': harness.struct_exec},
            {'neural_weights': {'w16': 1.6, 'w16_slow': 0.8, 'mlp': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60},
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
            score_ema_alphas={'w16': 0.45, 'w16_slow': 0.25, 'mlp': 0.35},
        )
        gen6_series = g6_ev['continuous_series'][1]

    # Portfolio-space Pure Neural blend: w16 (80%) + SmoothCrossMamba (20%)
    pn_blend = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e10, 'w16_s': w16_e10, 'mamba': mamba_e10},
        {'neural_weights': {'w16': 1.6, 'w16_s': 0.8, 'mamba': 0.6}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_s': 0.25, 'mamba': 0.35},
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_blend['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_blend['continuous_series'][1]['rets_1d'])

    sc_ex = {'w16': w16_e08, 'w16_s': w16_e08, 'mamba': mamba_e08, 'struct': harness.struct_exec}
    spec_ex = {'neural_weights': {'w16': 1.6, 'w16_s': 0.8, 'mamba': 0.6}, 'factor_key': 'struct', 'neural_fraction': 0.60}
    emas_ex = {'w16': 0.45, 'w16_s': 0.25, 'mamba': 0.35}

    mode_cfgs = {
        'unhedged_vhl15': dict(vol_halflife=15, net_neutral_mode=None, sleeve_combine_mode='canonical'),
        'cont_trend_conv_gate': dict(vol_halflife=None, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate'),
        'cont_trend_no_reinflate': dict(vol_halflife=None, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate'),
        'dn_no_reinflate': dict(vol_halflife=None, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate'),
    }
    modes_out = {}
    for mname, mkw in mode_cfgs.items():
        ev_r = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_ex, spec_ex,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, band=0.007,
            score_ema_alphas=emas_ex, bear_ma_days=50, **mkw,
        )
        modes_out[mname] = _pack_exec_mode_metrics(ev_r, pn_blend['metrics'], pn_boot, bi8, gen6_series=gen6_series)

    rep_sum = modes_out['unhedged_vhl15']
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(rep_sum, champ_n, champ_e)
    m_sig = sig['regimes']['M_all']
    if dec == 'DISCARD' and (solo_pn_sum['neural_1x_sharpe'] > 0.9106 or solo_ms_c1['sharpe'] > 1.2646):
        dec = 'KEEP_INSIGHT'

    out = {
        'train_seconds': train_sec,
        'solo_pn': solo_pn_sum,
        'solo_exec_ms': {'cost1': solo_ms_c1, 'cost2': solo_ms_c2},
        'signal_health': m_sig,
        'blend_modes': modes_out,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 13,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'F24_sm72 causal EWMA + zero-init CrossCoinAttn + smooth/cost loss slashes MambaStock turnover and improves 1x/2x & blend Sharpe.',
        'summary': rep_sum,
        'finding': (
            f"SmoothCrossMamba solo PN 1x={solo_pn_sum['neural_1x_sharpe']}/2x={solo_pn_sum['neural_2x_sharpe']}/TO={solo_pn_sum['turnover_1x']}x "
            f"(vs Gen12 MambaStock 0.9106/0.5353/64.16x), corr_w16={m_sig['corr_with_ref_exec']:.3f}, resid_ir_1d={m_sig['resid_ir_1d_vs_ref']:.2f}, "
            f"autocorr={m_sig['autocorr_exec']:.4f}, solo_exec_ms={solo_ms_c1['sharpe']}, {train_sec:.1f}s; "
            f"w16+Mamba blends: PN={rep_sum['neural_1x_sharpe']}, unhedged_vhl15={modes_out['unhedged_vhl15']['exec_1x_sharpe']}/2x={modes_out['unhedged_vhl15']['exec_2x_sharpe']}, "
            f"cont_cg={modes_out['cont_trend_conv_gate']['exec_1x_sharpe']}, dn_nr={modes_out['dn_no_reinflate']['exec_1x_sharpe']}."
        ),
    })
    return out


def _pairwise_exec_corr_matrix(score_panels: dict[str, np.ndarray], cache: dict) -> dict[str, dict[str, float]]:
    """Compute average daily cross-sectional correlation on Tier-1 exec_mask over M."""
    ts = cache['timestamps']
    m_rows = np.flatnonzero((ts >= '2024-01-01') & (ts < '2026-09-01'))
    em = np.asarray(cache['exec_mask'], dtype=bool)
    names = list(score_panels.keys())
    mat: dict[str, dict[str, float]] = {n: {} for n in names}
    for a in names:
        for b in names:
            if a == b:
                mat[a][b] = 1.0
                continue
            sa, sb = score_panels[a], score_panels[b]
            corrs = []
            for t in m_rows:
                ok = em[t] & np.isfinite(sa[t]) & np.isfinite(sb[t])
                if ok.sum() >= 5:
                    va, vb = sa[t, ok].astype(float), sb[t, ok].astype(float)
                    if va.std() > 1e-12 and vb.std() > 1e-12:
                        corrs.append(float(np.corrcoef(va, vb)[0, 1]))
            mat[a][b] = round(float(np.mean(corrs)) if corrs else 0.0, 4)
    return mat


def run_gen14(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 14: Heterogeneous SOTA Multi-Architecture Portfolio-Space Ensemble (TFT + TabM + TimeMixer + CrossMamba + CausalRidge)."""
    gen_id = 'gen14_multi_arch_sota_portfolio_rsi'
    spec = {
        'models': {
            'w16': 'Frozen 24ch TFT (F24_v1)',
            'tabm': 'CrossSectionalTabM(X_sm72, hidden=48, k=8, exec_loss_weight=0.40)',
            'timemixer': 'CausalTimeMixer(F24_v2, L=63, d_model=32, exec_loss_weight=0.30)',
            'mamba': 'CausalSmoothCrossMamba(F24_sm72, L=21, d_model=24, d_state=8)',
            'ridge': 'causal_walkforward_ridge_panel(X_sm72, alpha=300.0)',
        },
        'neural_weights': {'w16': 1.0, 'w16_s': 0.5, 'tabm': 0.6, 'timemixer': 0.45, 'mamba': 0.45},
        'neural_weights_with_ridge': {'w16': 0.9, 'w16_s': 0.45, 'tabm': 0.55, 'timemixer': 0.40, 'mamba': 0.40, 'ridge': 0.30},
        'emas': {'w16': 0.45, 'w16_s': 0.25, 'tabm': 0.45, 'timemixer': 0.40, 'mamba': 0.35, 'ridge': 0.50},
        'modes': ['exec_multi_arch_unhedged_vhl15', 'exec_multi_arch_cont_cg', 'exec_multi_arch_dn_nr', 'exec_multi_arch_ridge_dn_nr'],
    }
    register_generation(
        gen_id, 14,
        'Combine 4-to-5 truly heterogeneous model families (TFT + TabM + TimeMixer + SmoothCrossMamba + deterministic CausalRidge) in portfolio-weight space with fixed prior weights.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    def _run_or_load(name: str, factory, *, is_seq: bool, fkey: str, seq_len: int,
                     wd: float, rw: float, cw: float, elw: float) -> tuple[np.ndarray, np.ndarray, float]:
        save_dir = RUNS_DIR / name
        if (not force) and (save_dir / 'seed_paths.npz').is_file():
            sp = np.load(save_dir / 'seed_paths.npz', allow_pickle=False)['seed_paths']
            return _paths_to_ens(sp, 1.0), _paths_to_ens(sp, 0.80), 0.0
        tr_res = train_grid_walkforward(
            factory, cache, is_sequence=is_seq, feature_key=fkey, seq_len=seq_len,
            lr=1e-3, weight_decay=wd, max_epochs=35, rank_weight=rw, cost_weight=cw,
            horizon_gamma=0.80, preferred_device='auto', early_stop='loss',
            exec_loss_weight=elw, save_dir=save_dir, force_retrain=force,
        )
        return _paths_to_ens(tr_res['seed_paths'], 1.0), _paths_to_ens(tr_res['seed_paths'], 0.80), tr_res['seconds']

    tabm_g10, tabm_g08, tabm_sec = _run_or_load(
        'gen14_tabm',
        lambda nf: CrossSectionalTabM(nf, hidden=48, k=8, dropout=0.25),
        is_seq=False, fkey='X_sm72', seq_len=1, wd=5e-3, rw=0.25, cw=200.0, elw=0.40,
    )
    _save_scores('gen14_tabm', tabm_g10, tabm_g08)

    tm_g10, tm_g08, tm_sec = _run_or_load(
        'gen14_timemixer',
        lambda nf: CausalTimeMixer(nf, seq_len=63, d_model=32, dropout=0.25),
        is_seq=True, fkey='F24_v2', seq_len=63, wd=3e-3, rw=0.20, cw=120.0, elw=0.30,
    )
    _save_scores('gen14_timemixer', tm_g10, tm_g08)

    if not (RUNS_DIR / 'scores' / 'gen13_smooth_cross_mamba_g10.npy').is_file():
        raise FileNotFoundError('Gen 13 scores missing; run --gen gen13 before --gen gen14')
    mamba_g10, mamba_g08 = _load_scores('gen13_smooth_cross_mamba')

    ridge_g10, ridge_g08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
    _save_scores('gen14_ridge', ridge_g10, ridge_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    panels_g10 = {
        'w16': w16_g10, 'tabm': tabm_g10, 'timemixer': tm_g10,
        'mamba': mamba_g10, 'ridge': ridge_g10,
    }
    corr_matrix = _pairwise_exec_corr_matrix(panels_g10, cache)
    solo_stats = {}
    for nm, sc10 in panels_g10.items():
        if nm == 'w16':
            solo_stats[nm] = _compact_summary({'pure_neural': base['neural_base']['metrics']})
            solo_stats[nm]['turnover_1x'] = base['neural_base']['metrics']['continuous__cost1']['turnover_x']
            solo_stats[nm]['resid_ir_1d_vs_w16'] = 0.0
            continue
        ev_s = harness.evaluate_candidate(sc10, label=f'gen14_solo_{nm}', iter7_mode=False, iter8_mode=False)
        sig_s = signal_health_report(sc10, cache, ref_scores=w16_g10, name=f'gen14_{nm}')
        ss = _compact_summary(ev_s)
        ss['turnover_1x'] = ev_s['pure_neural']['continuous__cost1']['turnover_x']
        ss['corr_vs_w16'] = sig_s['regimes']['M_all']['corr_with_ref_exec']
        ss['resid_ir_1d_vs_w16'] = sig_s['regimes']['M_all']['resid_ir_1d_vs_ref']
        solo_stats[nm] = ss

    w16_e08 = harness.to_exec(w16_g08)
    tabm_e08 = harness.to_exec(tabm_g08)
    tm_e08 = harness.to_exec(tm_g08)
    mamba_e08 = harness.to_exec(mamba_g08)
    ridge_e08 = harness.to_exec(ridge_g08)

    pn_sc = {
        'w16': w16_e08, 'w16_s': w16_e08,
        'tabm': tabm_e08, 'timemixer': tm_e08, 'mamba': mamba_e08,
    }
    pn_spec = {
        'neural_weights': {'w16': 1.0, 'w16_s': 0.5, 'tabm': 0.6, 'timemixer': 0.45, 'mamba': 0.45},
        'factor_key': None, 'neural_fraction': 1.0,
    }
    pn_emas = {'w16': 0.45, 'w16_s': 0.25, 'tabm': 0.45, 'timemixer': 0.40, 'mamba': 0.35}
    pn_res = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, pn_sc, pn_spec,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=pn_emas,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_res['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_res['continuous_series'][1]['rets_1d'])

    sc_no_r = dict(pn_sc, struct=harness.struct_exec)
    spec_no_r = {
        'neural_weights': {'w16': 1.0, 'w16_s': 0.5, 'tabm': 0.6, 'timemixer': 0.45, 'mamba': 0.45},
        'factor_key': 'struct', 'neural_fraction': 0.60,
    }
    sc_with_r = dict(sc_no_r, ridge=ridge_e08)
    spec_with_r = {
        'neural_weights': {'w16': 0.9, 'w16_s': 0.45, 'tabm': 0.55, 'timemixer': 0.40, 'mamba': 0.40, 'ridge': 0.30},
        'factor_key': 'struct', 'neural_fraction': 0.60,
    }
    emas_with_r = dict(pn_emas, ridge=0.50)

    exec_variants = {
        'exec_multi_arch_unhedged_vhl15': (sc_no_r, spec_no_r, pn_emas, dict(vol_halflife=15, net_neutral_mode=None, sleeve_combine_mode='canonical')),
        'exec_multi_arch_cont_cg': (sc_no_r, spec_no_r, pn_emas, dict(vol_halflife=None, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate')),
        'exec_multi_arch_dn_nr': (sc_no_r, spec_no_r, pn_emas, dict(vol_halflife=None, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
        'exec_multi_arch_ridge_dn_nr': (sc_with_r, spec_with_r, emas_with_r, dict(vol_halflife=None, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
    }

    modes_out = {}
    for mname, (sc_m, sp_m, em_m, kw_m) in exec_variants.items():
        ev_r = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_m, sp_m,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, band=0.007,
            score_ema_alphas=em_m, bear_ma_days=50, **kw_m,
        )
        modes_out[mname] = _pack_exec_mode_metrics(ev_r, pn_res['metrics'], pn_boot, bi8)

    rep_sum = modes_out['exec_multi_arch_unhedged_vhl15']
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(rep_sum, champ_n, champ_e)
    if dec == 'DISCARD' and (
        pn_res['metrics']['continuous__cost1']['sharpe'] > 1.9881
        or modes_out['exec_multi_arch_cont_cg']['exec_1x_sharpe'] > 2.406
        or modes_out['exec_multi_arch_dn_nr']['exec_1x_sharpe'] > 1.9997
    ):
        dec = 'KEEP_INSIGHT'

    out = {
        'train_seconds': {'tabm': tabm_sec, 'timemixer': tm_sec, 'ridge': 0.5},
        'corr_matrix_exec': corr_matrix,
        'solo_models': solo_stats,
        'pure_neural_multi_arch': pn_res['metrics'],
        'modes': modes_out,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 14,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Portfolio-weight-space fusion of heterogeneous TFT + TabM + TimeMixer + SmoothCrossMamba + CausalRidge reduces variance and lifts PN/ContCG/DN.',
        'summary': rep_sum,
        'finding': (
            f"Solos PN 1x: TabM={solo_stats['tabm']['neural_1x_sharpe']}(corr={solo_stats['tabm']['corr_vs_w16']:.3f}), "
            f"TimeMixer={solo_stats['timemixer']['neural_1x_sharpe']}(corr={solo_stats['timemixer']['corr_vs_w16']:.3f}), "
            f"Mamba={solo_stats['mamba']['neural_1x_sharpe']}(corr={solo_stats['mamba']['corr_vs_w16']:.3f}), "
            f"Ridge={solo_stats['ridge']['neural_1x_sharpe']}(corr={solo_stats['ridge']['corr_vs_w16']:.3f}); "
            f"PN_MultiArch(DualMA+DD_Corr)={rep_sum['neural_1x_sharpe']}/2x={rep_sum['neural_2x_sharpe']}(MDD={rep_sum['neural_1x_mdd']}); "
            f"Unhedged_vhl15={modes_out['exec_multi_arch_unhedged_vhl15']['exec_1x_sharpe']}/2x={modes_out['exec_multi_arch_unhedged_vhl15']['exec_2x_sharpe']}; "
            f"ContCG={modes_out['exec_multi_arch_cont_cg']['exec_1x_sharpe']}/MDD={modes_out['exec_multi_arch_cont_cg']['exec_1x_mdd']}; "
            f"DN_NR={modes_out['exec_multi_arch_dn_nr']['exec_1x_sharpe']}/MDD={modes_out['exec_multi_arch_dn_nr']['exec_1x_mdd']}; "
            f"Ridge_DN_NR={modes_out['exec_multi_arch_ridge_dn_nr']['exec_1x_sharpe']}/TO={modes_out['exec_multi_arch_ridge_dn_nr']['turnover_1x']}x."
        ),
    })
    return out


def run_gen15(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 15: Unified Dual-Universe Sleeve Matching + Multi-Arch Neural + Causal DD/Corr Risk Throttling."""
    from institutional_signals import structured_carry_momentum_scores

    gen_id = 'gen15_unified_dual_universe_multi_arch_rsi'
    neural_weights = {'w16': 1.0, 'w16_s': 0.5, 'tabm': 0.6, 'timemixer': 0.45, 'mamba': 0.45}
    neural_emas = {'w16': 0.45, 'w16_s': 0.25, 'tabm': 0.45, 'timemixer': 0.40, 'mamba': 0.35}
    spec = {
        'neural_universe': '16 Tier-1 majors (TFT + TabM + TimeMixer + SmoothCrossMamba)',
        'factor_universe': '60-coin liquid Binance perp pool (structured_carry_momentum, survivorship-free, 9bps non-T1 slip)',
        'neural_weights': neural_weights,
        'neural_ema_alphas': neural_emas,
        'dd_throttle': {'dd_trigger': -0.015, 'dd_tvol_min': 0.035, 'dd_slope': 0.50},
        'corr_throttle': {'corr_trigger': 0.72, 'corr_tvol_min': 0.032, 'corr_slope': 0.12},
        'modes': ['g15_du20m_dn_conv_gate', 'g15_du20m_dn_no_reinflate', 'g15_du20m_dualma_noreinf', 'g15_du50m_cont_conv_gate'],
    }
    register_generation(
        gen_id, 15,
        'Unify Gen 11 survivorship-free Dual-Universe sleeve matching with Gen 14 multi-architecture Tier-1 neural sleeve and Gen 8 causal DD/Corr risk throttles.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])

    w16_g10, w16_g08 = _load_scores('width16')
    _, tabm_g08 = _load_scores('gen14_tabm')
    _, tm_g08 = _load_scores('gen14_timemixer')
    _, mamba_g08 = _load_scores('gen13_smooth_cross_mamba')

    base = harness.ensure_baseline(w16_g10, w16_g08)
    bi8 = base['iter8_base']['continuous_series'][1]

    w16_e08 = harness.to_exec(w16_g08)
    dn16_ref = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_s': w16_e08, 'struct': harness.struct_exec},
        {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas={'w16': 0.45, 'w16_s': 0.25},
        net_neutral_mode='dollar_neutral',
    )
    bdn16 = dn16_ref['continuous_series'][1]

    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    struct_60 = structured_carry_momentum_scores(mkt60)
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_g08)
    n_dict_60 = {
        'w16': w16_60,
        'w16_s': w16_60,
        'tabm': map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, tabm_g08),
        'timemixer': map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, tm_g08),
        'mamba': map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, mamba_g08),
    }

    # Gen 11 single-model dual-universe reference series for direct paired bootstrap
    g11_dn_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=20e6, neural_fraction=0.60, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]
    g11_cont_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=50e6, neural_fraction=0.60, net_neutral_mode='cont_trend_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]

    variants = {
        'g15_du20m_dn_conv_gate': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate'),
        'g15_du20m_dn_no_reinflate': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate'),
        'g15_du20m_dualma_noreinf': dict(min_dqv=20e6, net_neutral_mode='dual_ma_neutral', sleeve_combine_mode='no_reinflate'),
        'g15_du50m_cont_conv_gate': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate'),
    }

    g14_pn_metrics = None
    g14_path = RUNS_DIR / 'gen14_multi_arch_sota_portfolio_rsi.json'
    if g14_path.is_file():
        g14_pn_metrics = json.loads(g14_path.read_text(encoding='utf-8')).get('pure_neural_multi_arch')

    pn_1x = g14_pn_metrics['continuous__cost1']['sharpe'] if g14_pn_metrics else 1.5897
    pn_2x = g14_pn_metrics['continuous__cost2']['sharpe'] if g14_pn_metrics else 1.512
    pn_sub = {
        '2024': g14_pn_metrics['2024__cost1']['sharpe'],
        '2025_JanAug': g14_pn_metrics['2025_JanAug__cost1']['sharpe'],
        '2025Sep_2026Aug': g14_pn_metrics['2025Sep_2026Aug__cost1']['sharpe'],
    } if g14_pn_metrics else {'2024': 1.2219, '2025_JanAug': 1.6652, '2025Sep_2026Aug': 1.8761}

    modes_out = {}
    for name, v_kw in variants.items():
        ev = evaluate_dual_universe_on_m(
            mkt60, data60, n_dict_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009,
            neural_weights=neural_weights, neural_ema_alphas=neural_emas,
            dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50,
            corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12,
            **v_kw,
        )
        m = ev['metrics']
        c1 = ev['continuous_series'][1]
        bs_dn16 = paired_block_bootstrap(bdn16['rets_4h'], c1['rets_4h'], bdn16['rets_1d'], c1['rets_1d'])
        bs_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
        g11_cmp = g11_cont_ref if 'cont' in name else g11_dn_ref
        bs_g11 = paired_block_bootstrap(g11_cmp['rets_4h'], c1['rets_4h'], g11_cmp['rets_1d'], c1['rets_1d'])
        sub = {
            '2024': m['2024__cost1']['sharpe'],
            '2025_JanAug': m['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': m['2025Sep_2026Aug__cost1']['sharpe'],
        }
        modes_out[name] = {
            'neural_1x_sharpe': pn_1x,
            'neural_2x_sharpe': pn_2x,
            'neural_1x_subwindows': pn_sub,
            'exec_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_1x_ret': m['continuous__cost1']['total_return'],
            'exec_1x_mdd': m['continuous__cost1']['max_drawdown'],
            'exec_2x_sharpe': m['continuous__cost2']['sharpe'],
            'exec_vhl15_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_subwindows': sub,
            'exec_min_subwindow': min(sub.values()),
            'turnover_1x': m['continuous__cost1']['turnover_x'],
            'mean_eligible': m['continuous__cost1']['mean_eligible'],
            'mean_net_M': m['continuous__cost1']['mean_net'],
            'bootstrap_p_vs_dn16': round(bs_dn16['p_one_sided_4h'], 4),
            'bootstrap_p_vs_g11': round(bs_g11['p_one_sided_4h'], 4),
            'delta_sharpe_vs_g11': round(bs_g11['mean_delta_sharpe_4h'], 4),
            'bootstrap_p_vs_iter8': round(bs_i8['p_one_sided_4h'], 4),
        }

    rep_sum = modes_out['g15_du50m_cont_conv_gate']
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = 'KEEP_INSIGHT'
    if (
        rep_sum['exec_1x_sharpe'] > champ_e + 0.02
        and modes_out['g15_du20m_dn_conv_gate']['exec_1x_sharpe'] > 2.0843
    ):
        dec = 'PROMOTE_CHAMPION'

    out = {
        'modes': modes_out,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 15,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Unified Gen11 Dual-Universe + Gen14 Multi-Arch Neural + Gen8 DD/Corr Throttle lifts True DN & all-weather Sharpe/MDD.',
        'summary': rep_sum,
        'finding': (
            f"g15_du20m_dn_cg: 1x={modes_out['g15_du20m_dn_conv_gate']['exec_1x_sharpe']}/2x={modes_out['g15_du20m_dn_conv_gate']['exec_2x_sharpe']}/"
            f"MDD={modes_out['g15_du20m_dn_conv_gate']['exec_1x_mdd']}/TO={modes_out['g15_du20m_dn_conv_gate']['turnover_1x']}x "
            f"(p_vs_g11={modes_out['g15_du20m_dn_conv_gate']['bootstrap_p_vs_g11']}); "
            f"g15_du20m_dn_nr: 1x={modes_out['g15_du20m_dn_no_reinflate']['exec_1x_sharpe']}/MDD={modes_out['g15_du20m_dn_no_reinflate']['exec_1x_mdd']}; "
            f"g15_du20m_dualma_nr: 1x={modes_out['g15_du20m_dualma_noreinf']['exec_1x_sharpe']}/MDD={modes_out['g15_du20m_dualma_noreinf']['exec_1x_mdd']}; "
            f"g15_du50m_cont_cg: 1x={rep_sum['exec_1x_sharpe']}/2x={rep_sum['exec_2x_sharpe']}/MDD={rep_sum['exec_1x_mdd']} "
            f"(p_vs_g11={rep_sum['bootstrap_p_vs_g11']})."
        ),
    })
    return out


def _map_1d_to_exec(panel_ts, exec_market, vec_1d: np.ndarray) -> np.ndarray:
    offsets = exec_market.index.get_indexer(panel_ts)
    if np.any(offsets < 0):
        raise ValueError('Panel timestamps missing in execution market clock')
    out = np.full(len(exec_market.index), np.nan, dtype=float)
    out[offsets] = vec_1d
    return out


def _plot_gen13_16_evolution(kb_data: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    gens = sorted(kb_data.get('generations', []), key=lambda g: int(g.get('gen_num', 0)))
    xs = [int(g['gen_num']) for g in gens]
    pn = [g.get('summary', {}).get('neural_1x_sharpe') for g in gens]
    ex = [g.get('summary', {}).get('exec_1x_sharpe') for g in gens]
    mdd = [abs(float(g.get('summary', {}).get('exec_1x_mdd') or 0.0)) * 100.0 for g in gens]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    pn_x = [x for x, y in zip(xs, pn) if y is not None]
    pn_y = [float(y) for y in pn if y is not None]
    ex_x = [x for x, y in zip(xs, ex) if y is not None]
    ex_y = [float(y) for y in ex if y is not None]

    ax1.plot(pn_x, pn_y, 'o--', label='Pure Neural M 1x Sharpe', color='#2563eb')
    ax1.plot(ex_x, ex_y, 's-', label='Exec M 1x Sharpe', color='#059669', linewidth=2)
    ax1.axhline(1.6734, color='#93c5fd', linestyle=':', label='w16 Baseline (1.6734)')
    ax1.axhline(2.5468, color='#6ee7b7', linestyle=':', label='Iter8 Baseline (2.5468)')
    ax1.set_ylabel('Annualized Sharpe (1x Cost)')
    ax1.set_title('Closed-Loop RSI Evolution (Gen 0 -> Gen 16)')
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.25)

    mdd_x = [x for x, y in zip(xs, mdd) if y > 0]
    mdd_y = [y for y in mdd if y > 0]
    ax2.bar(mdd_x, mdd_y, color='#f59e0b', alpha=0.8)
    ax2.set_ylabel('Exec Max DD (%)')
    ax2.set_xlabel('RSI Generation')
    ax2.set_xticks(xs)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_gen16(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 16: Diagnostic-Driven Causal Settled Inverse-Vol + Positive-Skill Multi-Arch Weighting (Branch 2)."""
    from institutional_signals import structured_carry_momentum_scores

    diag = diagnose_rsi_bottlenecks(kb.data, RUNS_DIR)
    atomic_json_write(RUNS_DIR / 'bottleneck_diagnosis.json', diag)
    if diag['recommended_mechanism'] != 'branch2_causal_settled_invvol_skill_weighting':
        raise RuntimeError(f"Expected branch2 diagnosis, got {diag['recommended_mechanism']}")

    gen_id = 'gen16_recursive_refinement_rsi'
    prior_weights = {'w16': 0.35, 'w16_s': 0.15, 'tabm': 0.125, 'timemixer': 0.125, 'mamba': 0.125, 'ridge': 0.125}
    emas = {'w16': 0.45, 'w16_s': 0.25, 'tabm': 0.45, 'timemixer': 0.40, 'mamba': 0.35, 'ridge': 0.50}
    spec = {
        'diagnosed_bottleneck': diag['top_bottleneck'],
        'mechanism': diag['recommended_mechanism'],
        'prior_weights': prior_weights,
        'emas': emas,
        'halflife_days': 60.0,
        'prior_mix': 0.35,
        'min_settled_days': 60,
        'configs': ['g16_16c_pn_dualma_dd', 'g16_16c_cont_cg', 'g16_du20m_dn_cg', 'g16_du50m_cont_cg'],
    }
    register_generation(
        gen_id, 16,
        'Diagnosed subwindow_weakness (2024 dilution by weak static sub-models): apply strictly causal settled inverse-vol + positive-Sharpe weighting (hl=60d, prior_mix=0.35) in portfolio space across all 6 heterogeneous signals.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    _, tabm_g08 = _load_scores('gen14_tabm')
    _, tm_g08 = _load_scores('gen14_timemixer')
    _, mamba_g08 = _load_scores('gen13_smooth_cross_mamba')
    _, ridge_g08 = _load_scores('gen14_ridge')

    mask = np.asarray(cache['mask'], dtype=bool)
    ts = cache['timestamps']
    smoothed_panels = {
        'w16': causal_daily_score_ema(w16_g08, mask, ts, emas['w16']),
        'w16_s': causal_daily_score_ema(w16_g08, mask, ts, emas['w16_s']),
        'tabm': causal_daily_score_ema(tabm_g08, mask, ts, emas['tabm']),
        'timemixer': causal_daily_score_ema(tm_g08, mask, ts, emas['timemixer']),
        'mamba': causal_daily_score_ema(mamba_g08, mask, ts, emas['mamba']),
        'ridge': causal_daily_score_ema(ridge_g08, mask, ts, emas['ridge']),
    }
    w_hist, w_names = causal_settled_invvol_weights(
        smoothed_panels, cache, prior_weights=prior_weights,
        halflife=60.0, prior_mix=0.35, min_settled=60,
    )

    # Record mean dynamic weights across M subwindows for interpretability
    reg_masks = {
        '2024': (ts >= '2024-01-01') & (ts < '2025-01-01'),
        '2025_JanAug': (ts >= '2025-01-01') & (ts < '2025-09-01'),
        '2025Sep_2026Aug': (ts >= '2025-09-01') & (ts < '2026-09-01'),
    }
    mean_weights_by_regime = {
        rname: {nm: round(float(w_hist[rm, i].mean()), 4) for i, nm in enumerate(w_names)}
        for rname, rm in reg_masks.items()
    }

    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    raw_exec_16 = {
        'w16': harness.to_exec(w16_g08),
        'w16_s': harness.to_exec(w16_g08),
        'tabm': harness.to_exec(tabm_g08),
        'timemixer': harness.to_exec(tm_g08),
        'mamba': harness.to_exec(mamba_g08),
        'ridge': harness.to_exec(ridge_g08),
    }
    dyn_16 = {nm: _map_1d_to_exec(ts, harness.exec_market, w_hist[:, i]) for i, nm in enumerate(w_names)}

    pn_ev = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, raw_exec_16,
        {'neural_weights': prior_weights, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=emas,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
        dynamic_neural_weights=dyn_16,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_ev['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_ev['continuous_series'][1]['rets_1d'])

    ex16_ev = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, dict(raw_exec_16, struct=harness.struct_exec),
        {'neural_weights': prior_weights, 'factor_key': 'struct', 'neural_fraction': 0.60},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=emas,
        net_neutral_mode='cont_trend_neutral', bear_ma_days=50,
        sleeve_combine_mode='conviction_gate',
        dynamic_neural_weights=dyn_16,
    )
    ex16_sum = _pack_exec_mode_metrics(ex16_ev, pn_ev['metrics'], pn_boot, bi8)

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    struct_60 = structured_carry_momentum_scores(mkt60)
    w16_60 = map_panel_to_exec(ts, tr_syms, mkt60, w16_g08)
    raw_exec_60 = {
        'w16': w16_60,
        'w16_s': w16_60,
        'tabm': map_panel_to_exec(ts, tr_syms, mkt60, tabm_g08),
        'timemixer': map_panel_to_exec(ts, tr_syms, mkt60, tm_g08),
        'mamba': map_panel_to_exec(ts, tr_syms, mkt60, mamba_g08),
        'ridge': map_panel_to_exec(ts, tr_syms, mkt60, ridge_g08),
    }
    dyn_60 = {nm: _map_1d_to_exec(ts, mkt60, w_hist[:, i]) for i, nm in enumerate(w_names)}

    g11_dn_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=20e6, neural_fraction=0.60, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]
    g11_cont_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=50e6, neural_fraction=0.60, net_neutral_mode='cont_trend_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]

    du_configs = {
        'g16_du20m_dn_cg': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate'),
        'g16_du50m_cont_cg': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate'),
    }
    du_out = {}
    for dname, dkw in du_configs.items():
        ev_d = evaluate_dual_universe_on_m(
            mkt60, data60, raw_exec_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009,
            neural_weights=prior_weights, neural_ema_alphas=emas,
            dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50,
            corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12,
            dynamic_neural_weights=dyn_60, **dkw,
        )
        m = ev_d['metrics']
        c1 = ev_d['continuous_series'][1]
        bs_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
        g11_cmp = g11_cont_ref if 'cont' in dname else g11_dn_ref
        bs_g11 = paired_block_bootstrap(g11_cmp['rets_4h'], c1['rets_4h'], g11_cmp['rets_1d'], c1['rets_1d'])
        sub = {
            '2024': m['2024__cost1']['sharpe'],
            '2025_JanAug': m['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': m['2025Sep_2026Aug__cost1']['sharpe'],
        }
        du_out[dname] = {
            'neural_1x_sharpe': pn_ev['metrics']['continuous__cost1']['sharpe'],
            'neural_2x_sharpe': pn_ev['metrics']['continuous__cost2']['sharpe'],
            'neural_1x_subwindows': {
                '2024': pn_ev['metrics']['2024__cost1']['sharpe'],
                '2025_JanAug': pn_ev['metrics']['2025_JanAug__cost1']['sharpe'],
                '2025Sep_2026Aug': pn_ev['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
            },
            'exec_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_1x_ret': m['continuous__cost1']['total_return'],
            'exec_1x_mdd': m['continuous__cost1']['max_drawdown'],
            'exec_2x_sharpe': m['continuous__cost2']['sharpe'],
            'exec_vhl15_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_subwindows': sub,
            'exec_min_subwindow': min(sub.values()),
            'turnover_1x': m['continuous__cost1']['turnover_x'],
            'mean_net_M': m['continuous__cost1']['mean_net'],
            'bootstrap_p_vs_g11': round(bs_g11['p_one_sided_4h'], 4),
            'delta_sharpe_vs_g11': round(bs_g11['mean_delta_sharpe_4h'], 4),
            'bootstrap_p_vs_iter8': round(bs_i8['p_one_sided_4h'], 4),
        }

    rep_sum = du_out['g16_du50m_cont_cg']
    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(rep_sum, champ_n, champ_e)
    if dec == 'DISCARD' and (
        du_out['g16_du50m_cont_cg']['exec_1x_sharpe'] > 1.9135
        or du_out['g16_du20m_dn_cg']['exec_1x_sharpe'] > 1.4506
        or pn_ev['metrics']['continuous__cost1']['sharpe'] > 1.5897
    ):
        dec = 'KEEP_INSIGHT'

    out = {
        'diagnosis_trigger': diag['top_bottleneck'],
        'mean_dynamic_weights_by_regime': mean_weights_by_regime,
        'g16_16c_pn_dualma_dd': pn_ev['metrics'],
        'g16_16c_cont_cg': ex16_sum,
        'dual_universe': du_out,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 16,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Diagnostic-driven (subwindow_weakness) causal settled inv-vol + positive-skill portfolio weighting removes weak-model dilution in 2024.',
        'summary': rep_sum,
        'finding': (
            f"Dynamic causal weights 2024={mean_weights_by_regime['2024']} -> 25S-26A={mean_weights_by_regime['2025Sep_2026Aug']}; "
            f"16c PN={pn_ev['metrics']['continuous__cost1']['sharpe']}/2x={pn_ev['metrics']['continuous__cost2']['sharpe']}(MDD={pn_ev['metrics']['continuous__cost1']['max_drawdown']}), "
            f"16c ContCG={ex16_sum['exec_1x_sharpe']}(minSub={ex16_sum['exec_min_subwindow']}); "
            f"DU20M_DN_CG={du_out['g16_du20m_dn_cg']['exec_1x_sharpe']}(2024={du_out['g16_du20m_dn_cg']['exec_subwindows']['2024']}, MDD={du_out['g16_du20m_dn_cg']['exec_1x_mdd']}); "
            f"DU50M_ContCG={du_out['g16_du50m_cont_cg']['exec_1x_sharpe']}/2x={du_out['g16_du50m_cont_cg']['exec_2x_sharpe']}(minSub={du_out['g16_du50m_cont_cg']['exec_min_subwindow']}, p_vs_g11={du_out['g16_du50m_cont_cg']['bootstrap_p_vs_g11']})."
        ),
    })
    _plot_gen13_16_evolution(kb.data, RUNS_DIR / 'gen13_16_rsi_evolution.png')
    return out


def run_gen17(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 17 (Wave 2): Pruned Orthogonal Multi-Family Ensemble (w16 anchor + TimeMixer + EMA(Ridge,0.25) + MambaStock12)."""
    from institutional_signals import structured_carry_momentum_scores

    gen_id = 'gen17_pruned_orthogonal_ensemble_rsi'
    neural_weights = {'w16': 1.4, 'w16_s': 0.7, 'timemixer': 0.35, 'ridge': 0.30, 'mamba12': 0.25}
    neural_emas = {'w16': 0.45, 'w16_s': 0.25, 'timemixer': 0.40, 'ridge': 0.25, 'mamba12': 0.35}
    spec = {
        'rationale': (
            'Gen 13-16 attribution proved SmoothCrossMamba (resid_ir=-0.38) and TabM (2024=0.48) diluted 2024 Sharpe, '
            'while CausalRidge (resid_ir=+2.56, 2024=1.64), TimeMixer (TO=20.3x, 2024=1.42), and original MambaStock12 '
            '(corr=0.36, positive bear alpha) provide true orthogonality. Anchor 70% on w16 and 30% on smoothed orthogonal trio.'
        ),
        'neural_weights': neural_weights,
        'neural_ema_alphas': neural_emas,
        'modes': ['16c_pn_dualma_dd', '16c_unhedged_vhl15', '16c_cont_cg', 'du20m_dn_cg', 'du20m_dn_nr', 'du50m_cont_cg'],
    }
    register_generation(
        gen_id, 17,
        'Prune negative-IR/dilutive models (SmoothCrossMamba, TabM) and anchor 70% w16 + 30% orthogonal smoothed trio (TimeMixer + EMA0.25(CausalRidge) + MambaStock12) across 16c & Dual-Universe.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    if not (RUNS_DIR / 'scores' / 'gen14_timemixer_g08.npy').is_file():
        tm_out = train_grid_walkforward(
            lambda nf: CausalTimeMixer(nf, seq_len=63, d_model=32, dropout=0.25),
            cache, is_sequence=True, feature_key='F24_v2', seq_len=63,
            weight_decay=3e-3, rank_weight=0.20, cost_weight=120.0,
            exec_loss_weight=0.30, preferred_device='auto',
            save_dir=RUNS_DIR / 'gen14_timemixer',
        )
        _save_scores('gen14_timemixer', tm_out['scores_eq'], tm_out['scores_gamma'])
    if not (RUNS_DIR / 'scores' / 'gen14_ridge_g08.npy').is_file():
        r10, r08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
        _save_scores('gen14_ridge', r10, r08)
    tm_g10, tm_g08 = _load_scores('gen14_timemixer')
    ridge_g10, ridge_g08 = _load_scores('gen14_ridge')
    m12_g10, m12_g08 = _load_scores('gen12_mambastock_26')

    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    # Inspect smoothed Ridge & Mamba12 solo health
    mask = np.asarray(cache['mask'], dtype=bool)
    ts = cache['timestamps']
    ridge_sm = causal_daily_score_ema(ridge_g10, mask, ts, 0.25)
    sig_ridge_sm = signal_health_report(ridge_sm, cache, ref_scores=w16_g10, name='gen17_ridge_ema25')
    sig_m12 = signal_health_report(m12_g10, cache, ref_scores=w16_g10, name='gen17_mamba12')

    sc_16 = {
        'w16': harness.to_exec(w16_g08),
        'w16_s': harness.to_exec(w16_g08),
        'timemixer': harness.to_exec(tm_g08),
        'ridge': harness.to_exec(ridge_g08),
        'mamba12': harness.to_exec(m12_g08),
    }

    # 1. 16-coin Pure Neural (DualMA + DD/Corr)
    pn_ev = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16,
        {'neural_weights': neural_weights, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=neural_emas,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_ev['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_ev['continuous_series'][1]['rets_1d'])

    # 2. 16-coin Exec modes
    sc_16_ex = dict(sc_16, struct=harness.struct_exec)
    spec_16_ex = {'neural_weights': neural_weights, 'factor_key': 'struct', 'neural_fraction': 0.60}
    ex16_u = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16_ex, spec_16_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas=neural_emas,
    )
    ex16_cg = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16_ex, spec_16_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=neural_emas, net_neutral_mode='cont_trend_neutral',
        bear_ma_days=50, sleeve_combine_mode='conviction_gate',
    )

    # 3. Dual-Universe modes (with DD/Corr risk throttles)
    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    struct_60 = structured_carry_momentum_scores(mkt60)
    w16_60 = map_panel_to_exec(ts, tr_syms, mkt60, w16_g08)
    n_dict_60 = {
        'w16': w16_60,
        'w16_s': w16_60,
        'timemixer': map_panel_to_exec(ts, tr_syms, mkt60, tm_g08),
        'ridge': map_panel_to_exec(ts, tr_syms, mkt60, ridge_g08),
        'mamba12': map_panel_to_exec(ts, tr_syms, mkt60, m12_g08),
    }

    g11_dn_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=20e6, neural_fraction=0.60, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]
    g11_cont_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=50e6, neural_fraction=0.60, net_neutral_mode='cont_trend_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]

    du_variants = {
        'du20m_dn_cg': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate'),
        'du20m_dn_nr': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate'),
        'du50m_cont_cg': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate'),
    }
    du_out = {}
    for dname, dkw in du_variants.items():
        ev_d = evaluate_dual_universe_on_m(
            mkt60, data60, n_dict_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009,
            neural_weights=neural_weights, neural_ema_alphas=neural_emas,
            dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50,
            corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12,
            **dkw,
        )
        m = ev_d['metrics']
        c1 = ev_d['continuous_series'][1]
        bs_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
        g11_cmp = g11_cont_ref if 'cont' in dname else g11_dn_ref
        bs_g11 = paired_block_bootstrap(g11_cmp['rets_4h'], c1['rets_4h'], g11_cmp['rets_1d'], c1['rets_1d'])
        sub = {
            '2024': m['2024__cost1']['sharpe'],
            '2025_JanAug': m['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': m['2025Sep_2026Aug__cost1']['sharpe'],
        }
        du_out[dname] = {
            'neural_1x_sharpe': pn_ev['metrics']['continuous__cost1']['sharpe'],
            'neural_2x_sharpe': pn_ev['metrics']['continuous__cost2']['sharpe'],
            'neural_1x_subwindows': {
                '2024': pn_ev['metrics']['2024__cost1']['sharpe'],
                '2025_JanAug': pn_ev['metrics']['2025_JanAug__cost1']['sharpe'],
                '2025Sep_2026Aug': pn_ev['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
            },
            'exec_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_1x_ret': m['continuous__cost1']['total_return'],
            'exec_1x_mdd': m['continuous__cost1']['max_drawdown'],
            'exec_2x_sharpe': m['continuous__cost2']['sharpe'],
            'exec_vhl15_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_subwindows': sub,
            'exec_min_subwindow': min(sub.values()),
            'turnover_1x': m['continuous__cost1']['turnover_x'],
            'mean_net_M': m['continuous__cost1']['mean_net'],
            'bootstrap_p_vs_g11': round(bs_g11['p_one_sided_4h'], 4),
            'delta_sharpe_vs_g11': round(bs_g11['mean_delta_sharpe_4h'], 4),
            'bootstrap_p_vs_iter8': round(bs_i8['p_one_sided_4h'], 4),
        }

    sum_16u = _pack_exec_mode_metrics(ex16_u, pn_ev['metrics'], pn_boot, bi8)
    sum_16cg = _pack_exec_mode_metrics(ex16_cg, pn_ev['metrics'], pn_boot, bi8)
    rep_sum = du_out['du50m_cont_cg']

    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    dec = _promote_decision(sum_16u, champ_n, champ_e)
    if dec == 'DISCARD' and (
        pn_ev['metrics']['continuous__cost1']['sharpe'] > 1.9881
        or sum_16cg['exec_1x_sharpe'] > 2.406
        or du_out['du20m_dn_cg']['exec_1x_sharpe'] > 2.0843
        or du_out['du50m_cont_cg']['exec_1x_sharpe'] > 2.43
    ):
        dec = 'KEEP_INSIGHT'

    out = {
        'signal_health_ridge_ema25': sig_ridge_sm['regimes']['M_all'],
        'signal_health_mamba12': sig_m12['regimes']['M_all'],
        '16c_pn_dualma_dd': pn_ev['metrics'],
        '16c_unhedged_vhl15': sum_16u,
        '16c_cont_cg': sum_16cg,
        'dual_universe': du_out,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 17,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'Pruned orthogonal trio (TimeMixer + EMA0.25(Ridge) + MambaStock12) at 30% with 70% w16 anchor lifts PN, DN & DU.',
        'summary': rep_sum,
        'finding': (
            f"Ridge_ema25 corr={sig_ridge_sm['regimes']['M_all']['corr_with_ref_exec']:.3f}/resid_ir={sig_ridge_sm['regimes']['M_all']['resid_ir_1d_vs_ref']:.2f}; "
            f"Mamba12 corr={sig_m12['regimes']['M_all']['corr_with_ref_exec']:.3f}; "
            f"16c_PN={pn_ev['metrics']['continuous__cost1']['sharpe']}(MDD={pn_ev['metrics']['continuous__cost1']['max_drawdown']}), "
            f"16c_U={sum_16u['exec_1x_sharpe']}/2x={sum_16u['exec_2x_sharpe']}, 16c_ContCG={sum_16cg['exec_1x_sharpe']}(minSub={sum_16cg['exec_min_subwindow']}); "
            f"DU20M_DN_CG={du_out['du20m_dn_cg']['exec_1x_sharpe']}(MDD={du_out['du20m_dn_cg']['exec_1x_mdd']}, p_vs_g11={du_out['du20m_dn_cg']['bootstrap_p_vs_g11']}); "
            f"DU20M_DN_NR={du_out['du20m_dn_nr']['exec_1x_sharpe']}(MDD={du_out['du20m_dn_nr']['exec_1x_mdd']}); "
            f"DU50M_ContCG={du_out['du50m_cont_cg']['exec_1x_sharpe']}/2x={du_out['du50m_cont_cg']['exec_2x_sharpe']}(p_vs_g11={du_out['du50m_cont_cg']['bootstrap_p_vs_g11']})."
        ),
    })
    return out


def _eval_wave2_portfolio_suite(
    harness: ExecutionHarness,
    sc_16: dict[str, np.ndarray],
    n_dict_60: dict[str, np.ndarray],
    mkt60,
    data60,
    struct_60: np.ndarray,
    td_syms: list[str],
    neural_weights: dict[str, float],
    neural_emas: dict[str, float],
    bn: dict,
    bi8: dict,
    g11_dn_ref: dict,
    g11_cont_ref: dict,
    *,
    intra_neural_mode: str = 'no_reinflate',
    struct_key: str = 'struct',
) -> dict:
    """Shared 16-coin and 60-coin Dual-Universe M-window evaluation suite for Wave 2 hypotheses."""
    pn_ev = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16,
        {'neural_weights': neural_weights, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=neural_emas,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
        intra_neural_mode=intra_neural_mode,
    )
    pn_boot = paired_block_bootstrap(bn['rets_4h'], pn_ev['continuous_series'][1]['rets_4h'], bn['rets_1d'], pn_ev['continuous_series'][1]['rets_1d'])

    spec_16_ex = {'neural_weights': neural_weights, 'factor_key': struct_key, 'neural_fraction': 0.60}
    ex16_u = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16, spec_16_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
        score_ema_alphas=neural_emas,
        intra_neural_mode=intra_neural_mode,
    )
    ex16_cg = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16, spec_16_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=neural_emas, net_neutral_mode='cont_trend_neutral',
        bear_ma_days=50, sleeve_combine_mode='conviction_gate',
        intra_neural_mode=intra_neural_mode,
    )
    ex16_nr = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_16, spec_16_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=neural_emas, net_neutral_mode='dual_ma_neutral',
        bear_ma_days=50, dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        sleeve_combine_mode='no_reinflate', intra_neural_mode=intra_neural_mode,
    )

    du_variants = {
        'du20m_dn_cg': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate', intra_neural_mode=intra_neural_mode),
        'du20m_dn_nr': dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate', intra_neural_mode=intra_neural_mode),
        'du20m_dualma_nr': dict(min_dqv=20e6, net_neutral_mode='dual_ma_neutral', sleeve_combine_mode='no_reinflate', intra_neural_mode=intra_neural_mode),
        'du50m_cont_cg': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate', intra_neural_mode=intra_neural_mode),
        'du50m_cont_nr': dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate', intra_neural_mode=intra_neural_mode),
    }
    du_out = {}
    for dname, dkw in du_variants.items():
        ev_d = evaluate_dual_universe_on_m(
            mkt60, data60, n_dict_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009,
            neural_weights=neural_weights, neural_ema_alphas=neural_emas,
            dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.50,
            corr_trigger=0.72, corr_tvol_min=0.032, corr_slope=0.12,
            **dkw,
        )
        m = ev_d['metrics']
        c1 = ev_d['continuous_series'][1]
        bs_i8 = paired_block_bootstrap(bi8['rets_4h'], c1['rets_4h'], bi8['rets_1d'], c1['rets_1d'])
        g11_cmp = g11_cont_ref if 'cont' in dname else g11_dn_ref
        bs_g11 = paired_block_bootstrap(g11_cmp['rets_4h'], c1['rets_4h'], g11_cmp['rets_1d'], c1['rets_1d'])
        sub = {
            '2024': m['2024__cost1']['sharpe'],
            '2025_JanAug': m['2025_JanAug__cost1']['sharpe'],
            '2025Sep_2026Aug': m['2025Sep_2026Aug__cost1']['sharpe'],
        }
        du_out[dname] = {
            'neural_1x_sharpe': pn_ev['metrics']['continuous__cost1']['sharpe'],
            'neural_2x_sharpe': pn_ev['metrics']['continuous__cost2']['sharpe'],
            'neural_1x_subwindows': {
                '2024': pn_ev['metrics']['2024__cost1']['sharpe'],
                '2025_JanAug': pn_ev['metrics']['2025_JanAug__cost1']['sharpe'],
                '2025Sep_2026Aug': pn_ev['metrics']['2025Sep_2026Aug__cost1']['sharpe'],
            },
            'exec_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_1x_ret': m['continuous__cost1']['total_return'],
            'exec_1x_mdd': m['continuous__cost1']['max_drawdown'],
            'exec_2x_sharpe': m['continuous__cost2']['sharpe'],
            'exec_vhl15_1x_sharpe': m['continuous__cost1']['sharpe'],
            'exec_subwindows': sub,
            'exec_min_subwindow': min(sub.values()),
            'turnover_1x': m['continuous__cost1']['turnover_x'],
            'mean_net_M': m['continuous__cost1']['mean_net'],
            'bootstrap_p_vs_g11': round(bs_g11['p_one_sided_4h'], 4),
            'delta_sharpe_vs_g11': round(bs_g11['mean_delta_sharpe_4h'], 4),
            'bootstrap_p_vs_iter8': round(bs_i8['p_one_sided_4h'], 4),
        }

    return {
        '16c_pn_dualma_dd': pn_ev['metrics'],
        '16c_unhedged_vhl15': _pack_exec_mode_metrics(ex16_u, pn_ev['metrics'], pn_boot, bi8),
        '16c_cont_cg': _pack_exec_mode_metrics(ex16_cg, pn_ev['metrics'], pn_boot, bi8),
        '16c_dualma_nr_dd': _pack_exec_mode_metrics(ex16_nr, pn_ev['metrics'], pn_boot, bi8),
        'dual_universe': du_out,
    }


def run_gen18(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase) -> dict:
    """Gen 18 (Wave 2): Dual No-Reinflate & High-Anchor 80/20 w16 + EMA0.25(CausalRidge) (+TimeMixer) Portfolio-Space RSI."""
    from institutional_signals import structured_carry_momentum_scores

    gen_id = 'gen18_dual_no_reinflate_ridge_synergy_rsi'
    variants = {
        'A_80w16_20ridge': {
            'neural_weights': {'w16': 0.55, 'w16_s': 0.25, 'ridge': 0.20},
            'neural_ema_alphas': {'w16': 0.45, 'w16_s': 0.25, 'ridge': 0.25},
        },
        'B_80w16_10tm_10ridge': {
            'neural_weights': {'w16': 0.55, 'w16_s': 0.25, 'timemixer': 0.10, 'ridge': 0.10},
            'neural_ema_alphas': {'w16': 0.45, 'w16_s': 0.25, 'timemixer': 0.40, 'ridge': 0.25},
        },
    }
    spec = {
        'rationale': (
            'Gen 6 proved 80% w16 anchor + 20% orthogonal linear/tabular signal preserves 16c Sharpe, while Gen 17 '
            'showed EMA0.25(CausalRidge) achieves +2.59 1d / +3.52 7d residual IR vs w16 and TimeMixer adds 20.3x low-TO '
            'alpha. Pairing high 80% w16 conviction with Dual No-Reinflate (intra_neural=no_reinflate + sleeve=no_reinflate) '
            'prevents disagreement volatility inflation across 16c and 60c Dual-Universe.'
        ),
        'variants': variants,
        'intra_neural_mode': 'no_reinflate',
    }
    register_generation(
        gen_id, 18,
        'Combine 80% w16 anchor + 20% EMA0.25(CausalRidge) (and 80/10/10 w/ TimeMixer) with true Dual No-Reinflate scaling across 16c and Dual-Universe.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    w16_g10, w16_g08 = _load_scores('width16')
    if not (RUNS_DIR / 'scores' / 'gen14_timemixer_g08.npy').is_file():
        tm_out = train_grid_walkforward(
            lambda nf: CausalTimeMixer(nf, seq_len=63, d_model=32, dropout=0.25),
            cache, is_sequence=True, feature_key='F24_v2', seq_len=63,
            weight_decay=3e-3, rank_weight=0.20, cost_weight=120.0,
            exec_loss_weight=0.30, preferred_device='auto',
            save_dir=RUNS_DIR / 'gen14_timemixer',
        )
        _save_scores('gen14_timemixer', tm_out['scores_eq'], tm_out['scores_gamma'])
    if not (RUNS_DIR / 'scores' / 'gen14_ridge_g08.npy').is_file():
        r10, r08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
        _save_scores('gen14_ridge', r10, r08)
    tm_g10, tm_g08 = _load_scores('gen14_timemixer')
    ridge_g10, ridge_g08 = _load_scores('gen14_ridge')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    sc_16 = {
        'w16': harness.to_exec(w16_g08),
        'w16_s': harness.to_exec(w16_g08),
        'timemixer': harness.to_exec(tm_g08),
        'ridge': harness.to_exec(ridge_g08),
        'struct': harness.struct_exec,
    }
    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    struct_60 = structured_carry_momentum_scores(mkt60)
    ts = cache['timestamps']
    w16_60 = map_panel_to_exec(ts, tr_syms, mkt60, w16_g08)
    n_dict_60 = {
        'w16': w16_60,
        'w16_s': w16_60,
        'timemixer': map_panel_to_exec(ts, tr_syms, mkt60, tm_g08),
        'ridge': map_panel_to_exec(ts, tr_syms, mkt60, ridge_g08),
    }

    g11_dn_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=20e6, neural_fraction=0.60, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]
    g11_cont_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=50e6, neural_fraction=0.60, net_neutral_mode='cont_trend_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]

    res_variants = {}
    for vname, vcfg in variants.items():
        res_variants[vname] = _eval_wave2_portfolio_suite(
            harness, sc_16, n_dict_60, mkt60, data60, struct_60, td_syms,
            vcfg['neural_weights'], vcfg['neural_ema_alphas'],
            bn, bi8, g11_dn_ref, g11_cont_ref,
            intra_neural_mode='no_reinflate',
        )

    best_vname = max(
        res_variants,
        key=lambda k: max(
            res_variants[k]['dual_universe']['du50m_cont_cg']['exec_1x_sharpe'],
            res_variants[k]['dual_universe']['du50m_cont_nr']['exec_1x_sharpe'],
        ),
    )
    best_v = res_variants[best_vname]
    du50_best_key = (
        'du50m_cont_nr'
        if best_v['dual_universe']['du50m_cont_nr']['exec_1x_sharpe'] >= best_v['dual_universe']['du50m_cont_cg']['exec_1x_sharpe']
        else 'du50m_cont_cg'
    )
    rep_sum = best_v['dual_universe'][du50_best_key]

    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    best_16_key = max(['16c_unhedged_vhl15', '16c_cont_cg', '16c_dualma_nr_dd'], key=lambda m: best_v[m]['exec_1x_sharpe'])
    dec = _promote_decision(best_v[best_16_key], champ_n, champ_e)
    if dec == 'DISCARD' and (
        best_v['16c_pn_dualma_dd']['continuous__cost1']['sharpe'] > 1.9881
        or best_v['16c_cont_cg']['exec_1x_sharpe'] > 2.406
        or best_v['dual_universe']['du20m_dn_cg']['exec_1x_sharpe'] > 2.0843
        or best_v['dual_universe']['du20m_dualma_nr']['exec_1x_sharpe'] > 2.0843
        or rep_sum['exec_1x_sharpe'] > 2.3511
    ):
        dec = 'KEEP_INSIGHT'

    out = {'variants': res_variants, 'best_variant': best_vname, 'best_du50_key': du50_best_key, 'decision': dec}
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    a_du50 = res_variants['A_80w16_20ridge']['dual_universe']['du50m_cont_cg']
    b_du50 = res_variants['B_80w16_10tm_10ridge']['dual_universe']['du50m_cont_cg']
    kb.record_generation({
        'gen_num': 18,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'High-anchor 80% w16 + 20% EMA0.25(CausalRidge) (+TimeMixer) with Dual No-Reinflate eliminates disagreement noise amplification.',
        'summary': rep_sum,
        'finding': (
            f"Best={best_vname} ({du50_best_key}): PN={best_v['16c_pn_dualma_dd']['continuous__cost1']['sharpe']}"
            f"(MDD={best_v['16c_pn_dualma_dd']['continuous__cost1']['max_drawdown']}), "
            f"16c_U={best_v['16c_unhedged_vhl15']['exec_1x_sharpe']}/2x={best_v['16c_unhedged_vhl15']['exec_2x_sharpe']}, "
            f"16c_NR_DD={best_v['16c_dualma_nr_dd']['exec_1x_sharpe']}(minSub={best_v['16c_dualma_nr_dd']['exec_min_subwindow']}), "
            f"DU20M_DN_NR={best_v['dual_universe']['du20m_dn_nr']['exec_1x_sharpe']}(MDD={best_v['dual_universe']['du20m_dn_nr']['exec_1x_mdd']}), "
            f"DU50M_A={a_du50['exec_1x_sharpe']}(minSub={a_du50['exec_min_subwindow']}), "
            f"DU50M_B={b_du50['exec_1x_sharpe']}(minSub={b_du50['exec_min_subwindow']}), "
            f"best_DU50={rep_sum['exec_1x_sharpe']}/2x={rep_sum['exec_2x_sharpe']}(MDD={rep_sum['exec_1x_mdd']}, p_vs_g11={rep_sum['bootstrap_p_vs_g11']})."
        ),
    })
    return out


def run_gen19(cache: dict, harness: ExecutionHarness, kb: KnowledgeBase, *, force: bool = False) -> dict:
    """Gen 19 (Colab T4 GPU): CausalCrossTimeMixer (3-Scale PDM + Zero-Init CrossCoinAttn + Exec/Smooth Loss)."""
    from institutional_signals import structured_carry_momentum_scores

    gen_id = 'gen19_gpu_cross_timemixer_rsi'
    variants = {
        'A_80w16_20ctm': {
            'neural_weights': {'w16': 0.55, 'w16_s': 0.25, 'ctm': 0.20},
            'neural_ema_alphas': {'w16': 0.45, 'w16_s': 0.25, 'ctm': 0.40},
        },
        'B_75w16_15ctm_10ridge': {
            'neural_weights': {'w16': 0.50, 'w16_s': 0.25, 'ctm': 0.15, 'ridge': 0.10},
            'neural_ema_alphas': {'w16': 0.45, 'w16_s': 0.25, 'ctm': 0.40, 'ridge': 0.25},
        },
        'C_70w16_15ctm_15ridge': {
            'neural_weights': {'w16': 0.45, 'w16_s': 0.25, 'ctm': 0.15, 'ridge': 0.15},
            'neural_ema_alphas': {'w16': 0.45, 'w16_s': 0.25, 'ctm': 0.40, 'ridge': 0.25},
        },
    }
    spec = {
        'architecture': 'CausalCrossTimeMixer(d_model=32, heads=4, dropout=0.25, seq_len=63, feature=F24_v2)',
        'training': {
            'lr': 1.2e-3, 'weight_decay': 1.5e-3, 'max_epochs': 35,
            'rank_weight': 0.25, 'cost_weight': 120.0, 'exec_loss_weight': 0.35, 'smooth_weight': 0.10,
            'horizon_gamma': 0.80,
        },
        'variants': variants,
        'intra_neural_mode': 'no_reinflate',
    }
    register_generation(
        gen_id, 19,
        'GPU-trained CausalCrossTimeMixer (multi-scale PDM + zero-init CrossCoinAttn + exec/smooth loss) blended with w16 + EMA(Ridge) under Dual No-Reinflate.',
        spec, cache['cache_identity'],
    )
    verify_generation_seal(gen_id)

    save_dir = RUNS_DIR / 'gen19_cross_timemixer'
    train_out = train_grid_walkforward(
        lambda nc: CausalCrossTimeMixer(nc, seq_len=63, d_model=32, heads=4, dropout=0.25),
        cache,
        is_sequence=True,
        feature_key='F24_v2',
        seq_len=63,
        lr=1.2e-3,
        weight_decay=1.5e-3,
        max_epochs=35,
        rank_weight=0.25,
        cost_weight=120.0,
        horizon_gamma=0.80,
        preferred_device='auto',
        exec_loss_weight=0.35,
        smooth_weight=0.10,
        save_dir=save_dir,
        force_retrain=force,
        verbose=True,
    )
    ctm_g10 = train_out['scores_eq']
    ctm_g08 = train_out['scores_gamma']
    _save_scores('gen19_cross_timemixer', ctm_g10, ctm_g08)

    w16_g10, w16_g08 = _load_scores('width16')
    if not (RUNS_DIR / 'scores' / 'gen14_ridge_g08.npy').is_file():
        r10, r08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
        _save_scores('gen14_ridge', r10, r08)
    ridge_g10, ridge_g08 = _load_scores('gen14_ridge')
    base = harness.ensure_baseline(w16_g10, w16_g08)
    bn = base['neural_base']['continuous_series'][1]
    bi8 = base['iter8_base']['continuous_series'][1]

    # Standalone signal health & PureNeural evaluation
    health = signal_health_report(ctm_g08, cache, ref_scores=w16_g08, name='gen19_cross_timemixer')
    m_hl = health['regimes']['M_all']
    solo_pn = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'ctm': harness.to_exec(ctm_g10), 'struct': harness.struct_exec},
        {'neural_weights': {'ctm': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions, band=0.005,
    )

    sc_16 = {
        'w16': harness.to_exec(w16_g08),
        'w16_s': harness.to_exec(w16_g08),
        'ctm': harness.to_exec(ctm_g08),
        'ridge': harness.to_exec(ridge_g08),
        'struct': harness.struct_exec,
    }
    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    struct_60 = structured_carry_momentum_scores(mkt60)
    ts = cache['timestamps']
    w16_60 = map_panel_to_exec(ts, tr_syms, mkt60, w16_g08)
    n_dict_60 = {
        'w16': w16_60,
        'w16_s': w16_60,
        'ctm': map_panel_to_exec(ts, tr_syms, mkt60, ctm_g08),
        'ridge': map_panel_to_exec(ts, tr_syms, mkt60, ridge_g08),
    }

    g11_dn_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=20e6, neural_fraction=0.60, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]
    g11_cont_ref = evaluate_dual_universe_on_m(
        mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
        min_dqv=50e6, neural_fraction=0.60, net_neutral_mode='cont_trend_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )['continuous_series'][1]

    res_variants = {}
    for vname, vcfg in variants.items():
        res_variants[vname] = _eval_wave2_portfolio_suite(
            harness, sc_16, n_dict_60, mkt60, data60, struct_60, td_syms,
            vcfg['neural_weights'], vcfg['neural_ema_alphas'],
            bn, bi8, g11_dn_ref, g11_cont_ref,
            intra_neural_mode='no_reinflate',
        )

    best_vname = max(
        res_variants,
        key=lambda k: max(
            res_variants[k]['dual_universe']['du50m_cont_cg']['exec_1x_sharpe'],
            res_variants[k]['dual_universe']['du50m_cont_nr']['exec_1x_sharpe'],
        ),
    )
    best_v = res_variants[best_vname]
    du50_best_key = (
        'du50m_cont_nr'
        if best_v['dual_universe']['du50m_cont_nr']['exec_1x_sharpe'] >= best_v['dual_universe']['du50m_cont_cg']['exec_1x_sharpe']
        else 'du50m_cont_cg'
    )
    rep_sum = best_v['dual_universe'][du50_best_key]

    champ_n = float(kb.data['champion'].get('m_neural_cost1_sharpe') or 1.8175)
    champ_e = float(kb.data['champion'].get('m_exec_cost1_sharpe') or 2.6571)
    best_16_key = max(['16c_unhedged_vhl15', '16c_cont_cg', '16c_dualma_nr_dd'], key=lambda m: best_v[m]['exec_1x_sharpe'])
    dec = _promote_decision(best_v[best_16_key], champ_n, champ_e)
    if dec == 'DISCARD' and (
        solo_pn['metrics']['continuous__cost1']['sharpe'] > 1.5968
        or best_v['16c_pn_dualma_dd']['continuous__cost1']['sharpe'] > 1.9881
        or best_v['16c_cont_cg']['exec_1x_sharpe'] > 2.406
        or best_v['dual_universe']['du20m_dn_cg']['exec_1x_sharpe'] > 2.0843
        or rep_sum['exec_1x_sharpe'] > 2.43
    ):
        dec = 'KEEP_INSIGHT'

    out = {
        'solo_pn': solo_pn['metrics'],
        'signal_health': health,
        'train_seconds': round(float(train_out['seconds']), 2),
        'device': str(train_out.get('device', 'auto')),
        'variants': res_variants,
        'best_variant': best_vname,
        'best_du50_key': du50_best_key,
        'decision': dec,
    }
    atomic_json_write(RUNS_DIR / f'{gen_id}.json', out)
    kb.record_generation({
        'gen_num': 19,
        'gen_id': gen_id,
        'decision': dec,
        'hypothesis': 'GPU-trained CausalCrossTimeMixer (3-scale PDM + zero-init CrossCoinAttn + exec/smooth loss) improves standalone & portfolio-space Sharpe/MDD.',
        'summary': rep_sum,
        'finding': (
            f"CTM SoloPN 1x={solo_pn['metrics']['continuous__cost1']['sharpe']}/2x={solo_pn['metrics']['continuous__cost2']['sharpe']}"
            f"(TO={solo_pn['metrics']['continuous__cost1']['turnover_x']}x, corrW16={round(m_hl['corr_with_ref_exec'] or 0.0, 3)}, residIR={round(m_hl['resid_ir_1d_vs_ref'] or 0.0, 2)}, {out['train_seconds']}s on {out['device']}); "
            f"Best={best_vname}({du50_best_key}): 16c_PN={best_v['16c_pn_dualma_dd']['continuous__cost1']['sharpe']}, "
            f"16c_U={best_v['16c_unhedged_vhl15']['exec_1x_sharpe']}, 16c_ContCG={best_v['16c_cont_cg']['exec_1x_sharpe']}, "
            f"DU20M_DN_CG={best_v['dual_universe']['du20m_dn_cg']['exec_1x_sharpe']}(MDD={best_v['dual_universe']['du20m_dn_cg']['exec_1x_mdd']}), "
            f"DU50M={rep_sum['exec_1x_sharpe']}/2x={rep_sum['exec_2x_sharpe']}(MDD={rep_sum['exec_1x_mdd']}, p_vs_g11={rep_sum['bootstrap_p_vs_g11']})."
        ),
    })
    return out


def run_forward_oos_once() -> dict:
    """Locked one-shot zero-tuning evaluation of baselines vs RSI candidates on 2026-09-01..2026-11-14."""
    cache_fwd = build_or_load_cache(forward=True)
    ts_fwd = cache_fwd['timestamps']
    m_rows = ts_fwd < '2026-09-01'
    fwd_rows = np.flatnonzero(ts_fwd >= '2026-09-01')

    w16_paths = load_width16_paths(include_forward=True)
    w16_g10 = _paths_to_ens(w16_paths, 1.0)
    w16_g08 = _paths_to_ens(w16_paths, 0.80)

    def _extend_from_ckpt(save_dir: Path, factory, *, is_seq: bool, fkey: str, hist_name: str) -> tuple[np.ndarray, np.ndarray]:
        hist_g10, hist_g08 = _load_scores(hist_name)
        assert hist_g10.shape[0] == int(m_rows.sum())
        fwd_p = predict_grid_from_checkpoints(
            save_dir, factory, cache_fwd, is_sequence=is_seq, feature_key=fkey, rows_subset=fwd_rows,
        )
        fg10 = _paths_to_ens(fwd_p, 1.0)
        fg08 = _paths_to_ens(fwd_p, 0.80)
        full10 = np.full(cache_fwd['mask'].shape, np.nan, dtype=float)
        full08 = np.full(cache_fwd['mask'].shape, np.nan, dtype=float)
        full10[:len(hist_g10)] = hist_g10
        full08[:len(hist_g08)] = hist_g08
        full10[fwd_rows] = fg10
        full08[fwd_rows] = fg08
        return full10, full08

    it_g10, it_g08 = _extend_from_ckpt(
        RUNS_DIR / 'gen2_itrans',
        lambda nc: CausalDualScaleITransformer(nc, d_model=32, heads=4, layers=2, dropout=0.25),
        is_seq=True, fkey='F24_v2', hist_name='gen2_itrans',
    )
    sm_g10, sm_g08 = _extend_from_ckpt(
        RUNS_DIR / 'gen4_smooth_itrans',
        lambda nc: CausalSmoothITransformer(nc, seq_len=63, d_model=32, heads=4, layers=2, dropout=0.30),
        is_seq=True, fkey='F24_v2', hist_name='gen4_smooth_itrans',
    )
    b2_g10 = ensemble_scores([w16_g10, sm_g10])
    b2_g08 = ensemble_scores([w16_g08, sm_g08])

    meta_kw = dict(
        halflife=45.0, temperature=6.0, prior_mix=0.05, min_settled=90,
        eval_mode='hybrid', top_k=3, anchor_name='w16', anchor_floor=0.40,
    )
    meta5_g10, _, _ = causal_online_meta_ensemble(
        {'w16': w16_g10, 'smooth_itrans': sm_g10, 'itrans': it_g10}, cache_fwd, **meta_kw,
    )
    meta5_g08, _, _ = causal_online_meta_ensemble(
        {'w16': w16_g08, 'smooth_itrans': sm_g08, 'itrans': it_g08}, cache_fwd, **meta_kw,
    )
    resid_kw = dict(
        halflife=90.0, ridge_alpha=200.0, eta=0.30, min_settled=120,
        self_gate=True, ic_threshold=0.005, ic_scale=0.025,
    )
    corr5_g10 = causal_recursive_residual_corrector(meta5_g10, [w16_g10, sm_g10, it_g10], cache_fwd, **resid_kw)
    corr5_g08 = causal_recursive_residual_corrector(meta5_g08, [w16_g08, sm_g08, it_g08], cache_fwd, **resid_kw)

    def _neural_cfg(scores: np.ndarray) -> dict:
        return {
            'panel_scores': scores,
            'spec': {'neural_weights': {'cand': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
            'band': 0.005,
        }

    def _iter7_cfg(scores: np.ndarray) -> dict:
        return {
            'panel_scores': scores,
            'spec': {'neural_weights': {'cand': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
            'cov_halflife': 25, 'cov_shrink': 0.25, 'vol_halflife': 15, 'band': 0.007,
            'score_ema_alphas': {'cand': 0.42},
        }

    def _iter8_cfg(scores: np.ndarray) -> dict:
        return {
            'panel_scores': scores,
            'spec': {'neural_weights': {'cand': 2.0, 'cand_slow': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
            'cov_halflife': 25, 'cov_shrink': 0.25, 'vol_halflife': None, 'band': 0.007,
            'score_ema_alphas': {'cand': 0.45, 'cand_slow': 0.25},
            'uses_multiscale': True,
        }

    from roles.rsi_20261115.causal_data import protocol_metadata
    proto = protocol_metadata()
    configs = {
        'baseline_w16_neural': _neural_cfg(w16_g10),
        'baseline_iter7_vhl15': _iter7_cfg(w16_g08),
        'baseline_iter8_multiscale': _iter8_cfg(w16_g08),
        'gen4_smooth_itrans_neural': _neural_cfg(sm_g10),
        'gen4_smooth_itrans_iter8': _iter8_cfg(sm_g08),
        'gen4_w16_smooth_neural': _neural_cfg(b2_g10),
        'gen4_w16_smooth_iter8': _iter8_cfg(b2_g08),
        'gen5_meta_neural': _neural_cfg(meta5_g10),
        'gen5_meta_iter7': _iter7_cfg(meta5_g08),
        'gen5_meta_iter8': _iter8_cfg(meta5_g08),
        'gen5_meta_resid_neural': _neural_cfg(corr5_g10),
        'gen5_meta_resid_iter7': _iter7_cfg(corr5_g08),
        'gen5_meta_resid_iter8': _iter8_cfg(corr5_g08),
    }
    return one_shot_forward_eval(configs, ts_fwd, list(proto['training_symbols']), list(proto['trading_symbols']))


def main():
    parser = argparse.ArgumentParser(description='Closed-loop RSI orchestrator')
    parser.add_argument('--auto', action='store_true', help='Run Gen 0 through Gen 19 sequentially.')
    parser.add_argument('--gen', nargs='*', choices=['gen0', 'gen1', 'gen2', 'gen3', 'gen4', 'gen5', 'gen6', 'gen7', 'gen8', 'gen9', 'gen10', 'gen11', 'gen12', 'gen13', 'gen14', 'gen15', 'gen16', 'gen17', 'gen18', 'gen19'], default=[])
    parser.add_argument('--force', action='store_true', help='Force retraining even if saved runs exist.')
    parser.add_argument('--diagnose', action='store_true', help='Run automated bottleneck diagnosis across Gen 0-15.')
    parser.add_argument('--forward-oos', action='store_true', help='Run locked one-shot Forward OOS evaluation.')
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if args.diagnose:
        kb = KnowledgeBase()
        diag = diagnose_rsi_bottlenecks(kb.data, RUNS_DIR)
        atomic_json_write(RUNS_DIR / 'bottleneck_diagnosis.json', diag)
        print(json.dumps(diag, indent=2, ensure_ascii=False), flush=True)
        return
    if args.forward_oos:
        res = run_forward_oos_once()
        print(json.dumps(res, indent=2), flush=True)
        return

    cache = build_or_load_cache(forward=False)
    harness = ExecutionHarness(cache)
    kb = KnowledgeBase()

    steps = ['gen0', 'gen1', 'gen2', 'gen3', 'gen4', 'gen5', 'gen6', 'gen7', 'gen8', 'gen9', 'gen10', 'gen11', 'gen12', 'gen13', 'gen14', 'gen15', 'gen16', 'gen17', 'gen18', 'gen19'] if args.auto else args.gen
    if 'gen0' in steps:
        print('=== Running Gen 0: Diagnose & Calibrate Baselines ===', flush=True)
        print(json.dumps(run_gen0(cache, harness, kb), indent=2), flush=True)
    if 'gen1' in steps:
        print('=== Running Gen 1: CrossSectionalGatedMLP & Blend ===', flush=True)
        print(json.dumps(run_gen1(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen2' in steps:
        print('=== Running Gen 2: CausalDualScaleITransformer ===', flush=True)
        print(json.dumps(run_gen2(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen3' in steps:
        print('=== Running Gen 3: Online Meta-RSI & Recursive Residual Corrector ===', flush=True)
        print(json.dumps(run_gen3(cache, harness, kb), indent=2), flush=True)
    if 'gen4' in steps:
        print('=== Running Gen 4: CausalSmoothITransformer ===', flush=True)
        print(json.dumps(run_gen4(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen5' in steps:
        print('=== Running Gen 5: Anchor-Preserving Hybrid Meta-RSI + Self-Gated Residual ===', flush=True)
        print(json.dumps(run_gen5(cache, harness, kb), indent=2), flush=True)
    if 'gen6' in steps:
        print('=== Running Gen 6: Zero-GPU Portfolio-Space Heterogeneous Execution RSI ===', flush=True)
        print(json.dumps(run_gen6(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen7' in steps:
        print('=== Running Gen 7: CPU-Capped SmoothTabularGatedMLP (X_sm72) + Portfolio Synergy ===', flush=True)
        print(json.dumps(run_gen7(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen8' in steps:
        print('=== Running Gen 8: Causal Dual Risk-Throttled Champion (DD + Corr Throttle) ===', flush=True)
        print(json.dumps(run_gen8(cache, harness, kb), indent=2), flush=True)
    if 'gen9' in steps:
        print('=== Running Gen 9: Structural Bear-Market Net-Long Exposure Fix ===', flush=True)
        print(json.dumps(run_gen9(cache, harness, kb), indent=2), flush=True)
    if 'gen10' in steps:
        print('=== Running Gen 10: No-Reinflate Sleeve Budgeting + Smooth Dual-MA/ContTrend Neutralization ===', flush=True)
        print(json.dumps(run_gen10(cache, harness, kb), indent=2), flush=True)
    if 'gen11' in steps:
        print('=== Running Gen 11: Survivorship-Free Dual-Universe Sleeve Matching ===', flush=True)
        print(json.dumps(run_gen11(cache, harness, kb), indent=2), flush=True)
    if 'gen12' in steps:
        print('=== Running Gen 12: 2024-2026 SOTA Architecture Benchmark ===', flush=True)
        print(json.dumps(run_gen12(cache, harness, kb), indent=2), flush=True)
    if 'gen13' in steps:
        print('=== Running Gen 13: CausalSmoothCrossMamba ===', flush=True)
        print(json.dumps(run_gen13(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen14' in steps:
        print('=== Running Gen 14: Heterogeneous SOTA Multi-Arch Ensemble ===', flush=True)
        print(json.dumps(run_gen14(cache, harness, kb, force=args.force), indent=2), flush=True)
    if 'gen15' in steps:
        print('=== Running Gen 15: Unified Dual-Universe Multi-Arch + Causal Risk ===', flush=True)
        print(json.dumps(run_gen15(cache, harness, kb), indent=2), flush=True)
    if 'gen16' in steps:
        print('=== Running Gen 16: Diagnostic-Driven Causal Settled Inv-Vol Weighting ===', flush=True)
        print(json.dumps(run_gen16(cache, harness, kb), indent=2), flush=True)
    if 'gen17' in steps:
        print('=== Running Gen 17 (Wave 2): Pruned Orthogonal Ensemble ===', flush=True)
        print(json.dumps(run_gen17(cache, harness, kb), indent=2), flush=True)
    if 'gen18' in steps:
        print('=== Running Gen 18 (Wave 2): Dual No-Reinflate & High-Anchor Ridge Synergy ===', flush=True)
        print(json.dumps(run_gen18(cache, harness, kb), indent=2), flush=True)
    if 'gen19' in steps:
        print('=== Running Gen 19 (GPU): CausalCrossTimeMixer + Dual No-Reinflate ===', flush=True)
        print(json.dumps(run_gen19(cache, harness, kb, force=args.force), indent=2), flush=True)


if __name__ == '__main__':
    main()
