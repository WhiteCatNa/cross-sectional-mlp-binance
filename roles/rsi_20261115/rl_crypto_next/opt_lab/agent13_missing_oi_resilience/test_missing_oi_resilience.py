"""Tiny-Tensor Unit Tests for Missing-OI & Feed-Degradation Resilience Lab (Opt-13).

STRICT CLOUD RULE V4 COMPLIANCE:
  - ZERO historical bundle loading, ZERO multi-fold training, ZERO heavy backtests.
  - All tests operate strictly on tiny synthetic tensors (`T <= 48, N <= 8`) and finish in `< 2s` on CPU!
"""
from __future__ import annotations

import json
import math
import torch
import pytest

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import StreamNormSimplexV15Actor
from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import EquivariantV17GrandActor
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import sym_odd_rank_torch
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import V17ArchConfig
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent13_missing_oi_resilience.missing_oi_resilience import (
    FAULT_MODES,
    FallbackRouterConfig,
    GracefulFallbackStreamRouter,
    LiveModalityAvailabilityDetector,
    ModalityDetectorConfig,
    ModalityHealthPortfolioGuard,
    PortfolioFeedGuardConfig,
    ResilientFeatureSanitizer,
    ResilientV17ActorConfig,
    ResilientV17InferenceWrapper,
    ResilientV17PolicyActor,
    SanitizerConfig,
    audit_panel_feed_degradation,
    causal_masked_ewma_decay_to_zero,
    compute_resilient_squeeze_brake_gate,
    enforce_exact_fp32_opt13,
    get_1h_modality_schema,
    get_v17_modality_schema,
    inject_feed_degradation,
    make_synthetic_v17_panel,
    project_weights_resilient_v17_torch,
    recompute_resilient_v17_oi_lsr_channels,
    zero_poisoning_xs_rank_torch,
)


def test_zero_poisoning_rank_immunity_and_healthy_parity() -> None:
    """Proves 0.00e+00 healthy parity AND 0.00e+00 zero-poisoning immunity under partial missingness."""
    enforce_exact_fp32_opt13()
    gen = torch.Generator().manual_seed(13)
    T, N = 24, 8
    alive = torch.ones((T, N), dtype=torch.bool)
    alive[:4, 7] = False
    # All healthy coins intentionally skewed positive so missing zeros would massively poison naive ranks!
    x = (0.65 + 0.25 * torch.randn((T, N), generator=gen)) * alive.to(torch.float32)

    # 1. Healthy parity: 100% available -> exact 0.00e+00 match to sym_odd_rank_torch
    rk_clean = zero_poisoning_xs_rank_torch(x, alive, alive, scale_mode='unit_span', shrink_mode='sqrt_breadth')
    rk_ref = sym_odd_rank_torch(x, alive, scale_mode='unit_span')
    assert float((rk_clean - rk_ref).abs().max().item()) == 0.0

    # 2. Partial outage: coins 4..7 missing OI/LSR
    mod_avail = alive.clone()
    mod_avail[:, 4:] = False
    x_zeroed = torch.where(mod_avail, x, torch.zeros_like(x))
    x_poison_hi = torch.where(mod_avail, x, torch.full_like(x, 999.0))
    x_poison_lo = torch.where(mod_avail, x, torch.full_like(x, -999.0))
    x_poison_nan = torch.where(mod_avail, x, torch.full_like(x, float('nan')))

    rk0 = zero_poisoning_xs_rank_torch(x_zeroed, alive, mod_avail, scale_mode='unit_span', shrink_mode='sqrt_breadth')
    rk_hi = zero_poisoning_xs_rank_torch(x_poison_hi, alive, mod_avail, scale_mode='unit_span', shrink_mode='sqrt_breadth')
    rk_lo = zero_poisoning_xs_rank_torch(x_poison_lo, alive, mod_avail, scale_mode='unit_span', shrink_mode='sqrt_breadth')
    rk_nan = zero_poisoning_xs_rank_torch(x_poison_nan, alive, mod_avail, scale_mode='unit_span', shrink_mode='sqrt_breadth')

    # Missing coins strictly 0.00e+00 & healthy coins invariant to arbitrary missing-coin corruption!
    assert float(rk0[:, 4:].abs().max().item()) == 0.0
    assert float((rk0 - rk_hi).abs().max().item()) == 0.0
    assert float((rk0 - rk_lo).abs().max().item()) == 0.0
    assert float((rk0 - rk_nan).abs().max().item()) == 0.0
    assert torch.isfinite(rk_nan).all()

    # Verify naive rank WOULD have been massively poisoned on missing coins (phantom extreme shorts!)
    rk_naive = sym_odd_rank_torch(x_zeroed, alive, scale_mode='unit_span')
    assert float(rk_naive[:, 4:].abs().max().item()) > 0.35

    # Exact zero cross-sectional mean & exact 0.00e+00 sign-oddness
    assert float(rk0.sum(dim=-1).abs().max().item()) < 1e-6
    rk_neg = zero_poisoning_xs_rank_torch(-x_zeroed, alive, mod_avail, scale_mode='unit_span', shrink_mode='sqrt_breadth')
    assert float((rk0 + rk_neg).abs().max().item()) == 0.0

    # 3. Degeneracy & flatness guards
    single_avail = torch.zeros_like(alive)
    single_avail[:, 0] = True
    rk_single = zero_poisoning_xs_rank_torch(x, alive, single_avail, min_valid_coins=3)
    assert float(rk_single.abs().max().item()) == 0.0

    x_flat = torch.full((T, N), 0.42) * alive.to(torch.float32)
    rk_flat = zero_poisoning_xs_rank_torch(x_flat, alive, alive)
    assert float(rk_flat.abs().max().item()) == 0.0


def test_zombie_ewma_fix_vs_upstream_freeze() -> None:
    """Proves `causal_masked_ewma_decay_to_zero` never holds stale pre-outage values during outages."""
    T, N = 40, 6
    x = torch.ones((T, N), dtype=torch.float32) * 0.8
    x[25:, :] = -0.8
    valid = torch.ones((T, N), dtype=torch.bool)
    valid[10:25, :3] = False  # 15-bar outage on coins 0..2

    out = causal_masked_ewma_decay_to_zero(x, valid, span=42.0, outage_forget_span=3.0)
    # Strictly 0.00e+00 during outage bars!
    assert float(out[10:25, :3].abs().max().item()) == 0.0
    # After 15 outage bars with forget_span=3, stale +0.8 memory is wiped -> recovery bar 25 immediately turns negative!
    assert float(out[25, 0].item()) < -0.5

    # Exact 0.00e+00 causal prefix invariance when future >= 18 is corrupted
    x_fut = x.clone()
    x_fut[18:] = 99.0
    v_fut = valid.clone()
    v_fut[18:] = False
    out_fut = causal_masked_ewma_decay_to_zero(x_fut, v_fut, span=42.0, outage_forget_span=3.0)
    assert float((out[:18] - out_fut[:18]).abs().max().item()) == 0.0

    # Exact 0.00e+00 sign-oddness
    out_neg = causal_masked_ewma_decay_to_zero(-x, valid, span=42.0, outage_forget_span=3.0)
    assert float((out + out_neg).abs().max().item()) == 0.0


def test_detector_catches_all_faults_and_streaming_parity() -> None:
    """Verifies bit-exact streaming-vs-sequence parity & detection across stale/flat/outage/recovery."""
    T, N = 36, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=8, seed=1302)
    sc = get_v17_modality_schema(67, 42)
    cfg = ModalityDetectorConfig(stale_bars=3, recovery_warmup_bars=3, min_valid_coins=3)
    det = LiveModalityAvailabilityDetector(schema=sc, cfg=cfg)

    # 1. Streaming-vs-sequence exact 0.00e+00 parity on sudden_outage_and_recovery
    so_rec, se_rec, meta = inject_feed_degradation(
        so_base, se_base, alive, mode='sudden_outage_and_recovery', schema=sc, outage_start=12, outage_end=22
    )
    rep_seq = det.detect_sequence(so_rec, se_rec, alive)
    st = det.init_state(1, N, so_rec.device)
    for t in range(T):
        rep_t, st = det.step(so_rec[t : t + 1], se_rec[t : t + 1], alive[t : t + 1], st)
        for m in det.MODALITIES:
            assert float((rep_seq.avail[m][t] - rep_t.avail[m][0]).abs().max().item()) == 0.0
            assert float((rep_seq.reliability[m][t] - rep_t.reliability[m][0]).abs().max().item()) == 0.0

    # Check onset & warmup ramp: outage [12..21] strictly 0, recovery [22, 23, 24] -> 1/3, 2/3, 1.0!
    assert float(rep_seq.reliability['oi'][12:22].abs().max().item()) == 0.0
    assert float(rep_seq.reliability['lsr'][12:22].abs().max().item()) == 0.0
    assert math.isclose(float(rep_seq.reliability['oi'][22, 0].item()), 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(float(rep_seq.reliability['oi'][23, 0].item()), 2.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(float(rep_seq.reliability['oi'][24, 0].item()), 1.0, abs_tol=1e-6)
    # Core funding & basis stayed 100% healthy!
    assert float(rep_seq.reliability['funding'][12:22, :7].min().item()) == 1.0
    assert float(rep_seq.reliability['basis'][12:22, :7].min().item()) == 1.0

    # 2. Stale/frozen non-zero feed caught strictly at t0 + stale_bars
    so_st, se_st, _ = inject_feed_degradation(
        so_base, se_base, alive, mode='stale_frozen_feed', schema=sc, outage_start=10
    )
    rep_st = det.detect_sequence(so_st, se_st, alive)
    assert float(rep_st.is_stale['oi'][13:, :7].min().item()) == 1.0
    assert float(rep_st.avail['oi'][13:].abs().max().item()) == 0.0
    assert float(rep_st.avail['lsr'][13:].abs().max().item()) == 0.0
    assert float(rep_st.avail['taker'][13:].abs().max().item()) == 0.0

    # 3. Constant non-zero placeholder feed caught immediately via xs_flat
    so_fl, se_fl, _ = inject_feed_degradation(so_base, se_base, alive, mode='constant_placeholder_feed', schema=sc)
    rep_fl = det.detect_sequence(so_fl, se_fl, alive)
    assert float(rep_fl.is_xs_flat['oi'].min().item()) == 1.0
    assert float(rep_fl.is_xs_flat['lsr'].min().item()) == 1.0
    assert float(rep_fl.crowd_avail.abs().max().item()) == 0.0

    # 4. Single surviving coin quarantined by min_valid_coins=3
    so_1c, se_1c, _ = inject_feed_degradation(so_base, se_base, alive, mode='single_coin_survivor', schema=sc)
    rep_1c = det.detect_sequence(so_1c, se_1c, alive)
    assert float(rep_1c.crowd_avail.abs().max().item()) == 0.0


@pytest.mark.parametrize('mode', FAULT_MODES)
def test_exact_fp32_invariants_across_all_11_fault_modes(mode: str) -> None:
    """Hard gate: 0.00e+00 causality, 0.00e+00 sign-odd/even, 0.00e+00 perm, 0.00e+00 dead across ALL 11 modes!"""
    torch.manual_seed(1303)
    T, N = 28, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=6, dead_until=6, seed=1304)
    vol_ref = torch.full((T, N), 0.025, dtype=torch.float32) * alive.to(torch.float32)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc, cfg=SanitizerConfig())
    router = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=24))
    router.eval()

    # Choose explicit coin mask for modes that subset coins so permutation test permutes mask consistently
    c_mask = torch.tensor([False, False, False, False, True, True, True, True], dtype=torch.bool)
    if mode == 'single_coin_survivor':
        c_mask = torch.tensor([False, True, True, True, True, True, True, True], dtype=torch.bool)

    so, se, _ = inject_feed_degradation(
        so_base, se_base, alive, mode=mode, schema=sc, outage_start=9, outage_end=19, corrupted_coin_mask=c_mask
    )

    # Full pipeline run: source recompute -> sanitize -> 4-stream router across all T bars
    with torch.no_grad():
        so_r, se_r, h_r = recompute_resilient_v17_oi_lsr_channels(so, se, alive, vol_ref)
        so_s, se_s, h_s = san.sanitize_sequence(so_r, se_r, alive)
        _, _, w_s, sc_s = router(so_s, se_s, alive, h_s, return_score=True)

    assert torch.isfinite(so_s).all() and torch.isfinite(se_s).all()
    assert torch.isfinite(w_s).all() and torch.isfinite(sc_s).all()

    # 1. Dead-coin exact 0.00e+00
    dead = ~alive
    assert float(so_s[dead].abs().max().item()) == 0.0
    assert float(se_s[dead].abs().max().item()) == 0.0
    assert float(w_s[dead].abs().max().item()) == 0.0
    assert float(sc_s[dead].abs().max().item()) == 0.0

    # 2. Exact 0.00e+00 Sign-Odd / Sign-Even Equivariance
    with torch.no_grad():
        so_rn, se_rn, h_rn = recompute_resilient_v17_oi_lsr_channels(-so, se, alive, vol_ref)
        so_sn, se_sn, h_sn = san.sanitize_sequence(so_rn, se_rn, alive)
        _, _, w_sn, sc_sn = router(so_sn, se_sn, alive, h_sn, return_score=True)

    assert float((so_s + so_sn).abs().max().item()) == 0.0, f'odd_err != 0 on {mode}'
    assert float((se_s - se_sn).abs().max().item()) == 0.0, f'even_err != 0 on {mode}'
    assert float((w_s - w_sn).abs().max().item()) == 0.0, f'simplex_even_err != 0 on {mode}'
    assert float((sc_s + sc_sn).abs().max().item()) == 0.0, f'score_odd_err != 0 on {mode}'

    # 3. Exact 0.00e+00 Causal Prefix Invariance (corrupt everything at t >= t_cut = 14)
    t_cut = 14
    so_fut = so.clone()
    se_fut = se.clone()
    al_fut = alive.clone()
    vr_fut = vol_ref.clone()
    so_fut[t_cut:] = -3.7
    se_fut[t_cut:] = 2.9
    al_fut[t_cut:, :4] = False
    vr_fut[t_cut:] = 0.09
    with torch.no_grad():
        so_rf, se_rf, _ = recompute_resilient_v17_oi_lsr_channels(so_fut, se_fut, al_fut, vr_fut)
        so_sf, se_sf, h_sf = san.sanitize_sequence(so_rf, se_rf, al_fut)
        _, _, w_sf, sc_sf = router(so_sf, se_sf, al_fut, h_sf, return_score=True)

    assert float((so_s[:t_cut] - so_sf[:t_cut]).abs().max().item()) == 0.0, f'caus_odd_err != 0 on {mode}'
    assert float((se_s[:t_cut] - se_sf[:t_cut]).abs().max().item()) == 0.0, f'caus_even_err != 0 on {mode}'
    assert float((w_s[:t_cut] - w_sf[:t_cut]).abs().max().item()) == 0.0, f'caus_w_err != 0 on {mode}'
    assert float((sc_s[:t_cut] - sc_sf[:t_cut]).abs().max().item()) == 0.0, f'caus_score_err != 0 on {mode}'

    # 4. Coin-Permutation Equivariance (exact 0.00e+00 on sanitizer/masks, < 1e-6 on neural router!)
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.long)
    with torch.no_grad():
        so_rp, se_rp, _ = recompute_resilient_v17_oi_lsr_channels(
            so[:, perm], se[:, perm], alive[:, perm], vol_ref[:, perm]
        )
        so_sp, se_sp, h_sp = san.sanitize_sequence(so_rp, se_rp, alive[:, perm])
        _, _, w_sp, sc_sp = router(so_sp, se_sp, alive[:, perm], h_sp, return_score=True)

    assert float((so_s[:, perm] - so_sp).abs().max().item()) == 0.0, f'perm_odd_err != 0 on {mode}'
    assert float((se_s[:, perm] - se_sp).abs().max().item()) == 0.0, f'perm_even_err != 0 on {mode}'
    assert float((w_s[:, perm] - w_sp).abs().max().item()) < 1e-6, f'perm_w_err >= 1e-6 on {mode}'
    assert float((sc_s[:, perm] - sc_sp).abs().max().item()) < 1e-6, f'perm_score_err >= 1e-6 on {mode}'


def test_graceful_fallback_router_renorm_and_exposure_parity() -> None:
    """Verifies surviving-stream re-normalization & partial-outage exposure parity."""
    torch.manual_seed(1305)
    T, N = 32, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, seed=1306)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc)

    # 1. Under 100% OI+LSR+Taker outage: Crowd weight strictly 0.0, surviving Price+Funding+Basis sum to 1.0!
    so_out, se_out, _ = inject_feed_degradation(so_base, se_base, alive, mode='full_micro_outage', schema=sc)
    so_c, se_c, h_c = san.sanitize_sequence(so_out, se_out, alive)

    router = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=32, use_variance_parity=True))
    router.eval()
    with torch.no_grad():
        h_p, h_n, w_out, sc_out = router(so_c, se_c, alive, h_c, return_score=True)

    assert float(w_out[..., 3].abs().max().item()) == 0.0  # Crowd strictly 0.00e+00
    surv_sum = w_out[..., :3].sum(dim=-1)
    assert float((surv_sum - 1.0).abs().max().item()) < 1e-6
    # Non-degenerate clean exposure (not collapsed to zero or constant!)
    score_rms = float(torch.sqrt((sc_out * sc_out).mean()).item())
    assert score_rms > 0.01
    assert float(sc_out.sum(dim=-1).abs().max().item()) < 1e-6

    # Corrupting dead OI/LSR even channels has 0.00e+00 effect on surviving-stream weights & scores!
    se_c_corrupt = se_c.clone()
    for ch in sc.oi_even_all_idx + sc.lsr_even_all_idx:
        se_c_corrupt[:, :, ch] = 9.5
    with torch.no_grad():
        _, _, w_cor, sc_cor = router(so_c, se_c_corrupt, alive, h_c, return_score=True)
    assert float((w_out - w_cor).abs().max().item()) == 0.0
    assert float((sc_out - sc_cor).abs().max().item()) == 0.0

    # 2. Under partial 50% outage: variance parity keeps degraded vs healthy coins scale-matched!
    so_part, se_part, _ = inject_feed_degradation(so_base, se_base, alive, mode='partial_new_coins_50pct', schema=sc)
    so_pc, se_pc, h_pc = san.sanitize_sequence(so_part, se_part, alive)

    r_par = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=32, use_variance_parity=True))
    r_nopar = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=32, use_variance_parity=False))
    r_nopar.load_state_dict(r_par.state_dict())
    r_par.eval()
    r_nopar.eval()
    with torch.no_grad():
        hm_par, _, w_par, _ = r_par(so_pc, se_pc, alive, h_pc, return_score=True)
        hm_nop, _, w_nop, _ = r_nopar(so_pc, se_pc, alive, h_pc, return_score=True)

    # Degraded coins (4..7) have w_crowd == 0, healthy coins (0..3) have w_crowd > 0
    assert float(w_par[:, 4:, 3].abs().max().item()) == 0.0
    assert float(w_par[:, :4, 3].min().item()) > 0.05
    # Measure RMS ratio (degraded / healthy): parity should move ratio strictly closer to 1.0!
    rms_h_nop = float(torch.sqrt((hm_nop[:, :4] ** 2).mean()).item())
    rms_d_nop = float(torch.sqrt((hm_nop[:, 4:] ** 2).mean()).item())
    rms_h_par = float(torch.sqrt((hm_par[:, :4] ** 2).mean()).item())
    rms_d_par = float(torch.sqrt((hm_par[:, 4:] ** 2).mean()).item())
    ratio_nop = rms_d_nop / max(rms_h_nop, 1e-8)
    ratio_par = rms_d_par / max(rms_h_par, 1e-8)
    assert abs(ratio_par - 1.0) < abs(ratio_nop - 1.0), f'Expected parity closer to 1: {ratio_par:.3f} vs {ratio_nop:.3f}'


def test_temporal_drop_cliff_elimination() -> None:
    """Verifies `sanitize_temporal_window` eliminates fake velocity cliffs at sudden outage onset."""
    T, N, L = 24, 8, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, seed=1307)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc)

    # Strong positive LSR/OI before bar 16, sudden drop to 0 at bar 16
    so_drop, se_drop, _ = inject_feed_degradation(
        so_base, se_base, alive, mode='sudden_outage_and_recovery', schema=sc, outage_start=16, outage_end=24
    )
    so_c, se_c, health = san.sanitize_sequence(so_drop, se_drop, alive)

    # Build lookback window ending at bar t=16 (`[9..16]`)
    seq_o = so_c[16 - L + 1 : 17].unsqueeze(0)  # [1, L, N, 67]
    seq_e = se_c[16 - L + 1 : 17].unsqueeze(0)  # [1, L, N, 42]
    h_end = type(health)(
        avail={k: v[16 : 17] for k, v in health.avail.items()},
        reliability={k: v[16 : 17] for k, v in health.reliability.items()},
        coverage={k: v[16 : 17] for k, v in health.coverage.items()},
        is_stale={k: v[16 : 17] for k, v in health.is_stale.items()},
        is_xs_flat={k: v[16 : 17] for k, v in health.is_xs_flat.items()},
        crowd_reliability=health.crowd_reliability[16 : 17],
        crowd_avail=health.crowd_avail[16 : 17],
    )

    # Without cliff guard: velocity `u[-1] - mean(u[:-1])` on ch32 (`ls_top_pos`) is HUGE (fake crash impulse!)
    raw_cliff = float((seq_o[:, -1, :, 32] - seq_o[:, :-1, :, 32].mean(dim=1)).abs().max().item())
    assert raw_cliff > 0.15

    # With cliff guard: dead modality across entire window is exact 0.00e+00 -> ZERO fake velocity impulse!
    sq_o_clean, sq_e_clean = san.sanitize_temporal_window(seq_o, seq_e, h_end)
    for ch in sc.oi_odd_all_idx + sc.lsr_odd_all_idx + sc.taker_odd_all_idx:
        assert float(sq_o_clean[:, :, :, ch].abs().max().item()) == 0.0
    for ch in sc.oi_even_all_idx + sc.lsr_even_all_idx:
        assert float(sq_e_clean[:, :, :, ch].abs().max().item()) == 0.0
    # Surviving Price/Funding/Basis temporal history is bit-exact untouched!
    for ch in sc.stream_price_idx + sc.stream_funding_idx + sc.stream_basis_idx:
        assert float((sq_o_clean[:, :, :, ch] - seq_o[:, :, :, ch]).abs().max().item()) == 0.0


def test_resilient_squeeze_brake_fallback() -> None:
    """Verifies exact 0.00e+00 healthy parity & active Price/Vol/Funding-Basis fallback when OI is offline."""
    oi_d42 = torch.tensor([[0.60, 0.20, -0.10, 0.80]])
    v_ratio = torch.tensor([[1.80, 1.50, 1.10, 2.00]])
    prem_abs = torch.tensor([[0.65, 0.40, 0.10, 0.80]])
    f_abs = torch.tensor([[0.55, 0.30, 0.10, 0.70]])

    # Healthy OI (rel == 1): bit-exact 0.00e+00 match to V17 formula
    g_h = compute_resilient_squeeze_brake_gate(oi_d42, v_ratio, torch.ones_like(oi_d42), prem_abs_t=prem_abs, f_abs_t=f_abs)
    g_v17 = torch.clamp(0.8 * torch.clamp(oi_d42, 0.0, 1.0) + 0.5 * torch.clamp(v_ratio - 1.15, 0.0, 1.0), 0.0, 1.2)
    assert float((g_h - g_v17).abs().max().item()) == 0.0

    # Offline OI (oi_d42=0, rel=0): V17 loses OI protection, fallback maintains strong protection via Vol+Prem+Fund!
    g_v17_dead = torch.clamp(0.5 * torch.clamp(v_ratio - 1.15, 0.0, 1.0), 0.0, 1.2)
    g_fb = compute_resilient_squeeze_brake_gate(
        torch.zeros_like(oi_d42), v_ratio, torch.zeros_like(oi_d42), prem_abs_t=prem_abs, f_abs_t=f_abs
    )
    assert float(g_fb[0, 0].item()) > float(g_v17_dead[0, 0].item()) + 0.30
    assert float(g_fb.max().item()) <= 1.2 + 1e-6


def test_v17_grand_actor_zero_retrain_wrapper_invariants() -> None:
    """Tests REAL `EquivariantV17GrandActor` wrapped in `ResilientV17InferenceWrapper` on tiny synthetic tensors."""
    torch.manual_seed(1308)
    T, N = 16, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=4, seed=1309)
    sc = get_v17_modality_schema(67, 42)
    arch_cfg = V17ArchConfig(odd_dim=67, even_dim=42, d_model=24, d_temp=8, n_heads=2, d_qk=4, use_temporal=True)
    actor = EquivariantV17GrandActor(cfg=arch_cfg)
    actor.eval()
    wrapper = ResilientV17InferenceWrapper(actor, schema=sc)
    wrapper.eval()

    for mode in ('healthy', 'partial_new_coins_50pct', 'full_micro_outage', 'stale_frozen_feed'):
        so, se, _ = inject_feed_degradation(so_base, se_base, alive, mode=mode, schema=sc, outage_start=4)

        def _run(so_in: torch.Tensor, se_in: torch.Tensor, al_in: torch.Tensor):
            st = None
            mus = []
            ws = []
            for t in range(T):
                sq_o = so_in[max(0, t - 5) : t + 1].unsqueeze(0)
                sq_e = se_in[max(0, t - 5) : t + 1].unsqueeze(0)
                mu, _, st, _ = wrapper.forward_step(
                    so_in[t : t + 1], se_in[t : t + 1], al_in[t : t + 1], st, seq_odd=sq_o, seq_even=sq_e
                )
                mus.append(mu[0])
                ws.append(actor.last_simplex_w[0])
            return torch.stack(mus, dim=0), torch.stack(ws, dim=0)

        with torch.no_grad():
            mu_p, w_p = _run(so, se, alive)
            mu_n, w_n = _run(-so, se, alive)

        assert torch.isfinite(mu_p).all()
        assert float((mu_p + mu_n).abs().max().item()) == 0.0, f'V17 wrapper odd_err != 0 on {mode}'
        assert float((w_p - w_n).abs().max().item()) == 0.0, f'V17 wrapper simplex_even_err != 0 on {mode}'
        assert float(mu_p[~alive].abs().max().item()) == 0.0, f'V17 wrapper dead_err != 0 on {mode}'

        if mode == 'full_micro_outage':
            # Crowd simplex weight MUST be exact 0.00e+00, Price+Carry strictly 1.0!
            assert float(w_p[..., 2].abs().max().item()) == 0.0
            assert float((w_p[alive][..., :2].sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
            assert float(torch.sqrt((mu_p[alive] ** 2).mean()).item()) > 0.01
        if mode == 'stale_frozen_feed':
            # By bar 7 (= outage_start 4 + stale_bars 3), crowd weight collapses strictly to 0.00e+00!
            assert float(w_p[7:, :, 2].abs().max().item()) == 0.0


def test_1h_schema_end_to_end_resilience() -> None:
    """Verifies 1h schema (36-odd/15-even) works cleanly with exact 0.00e+00 invariants."""
    torch.manual_seed(1310)
    T, N = 24, 8
    so, se, alive = make_synthetic_v17_panel(T=T, N=N, odd_dim=36, even_dim=15, dead_coin_idx=7, dead_until=5, seed=1311)
    sc = get_1h_modality_schema(36, 15)
    san = ResilientFeatureSanitizer(schema=sc)
    router = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=24))
    router.eval()

    so_out, se_out, _ = inject_feed_degradation(so, se, alive, mode='full_micro_outage', schema=sc)
    with torch.no_grad():
        so_p, se_p, h_p = san.sanitize_sequence(so_out, se_out, alive)
        _, _, w_p, sc_p = router(so_p, se_p, alive, h_p, return_score=True)
        so_n, se_n, h_n = san.sanitize_sequence(-so_out, se_out, alive)
        _, _, w_n, sc_n = router(so_n, se_n, alive, h_n, return_score=True)

    assert float(w_p[..., 3].abs().max().item()) == 0.0
    assert float((w_p[alive][..., :3].sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((sc_p + sc_n).abs().max().item()) == 0.0
    assert float(sc_p[~alive].abs().max().item()) == 0.0


def test_frozen_raw_oi_lag_echo_sentinel() -> None:
    """Proves Fast-OI-Sentinel defeats the 42-bar frozen raw-OI lag-echo trap (both feature-only & raw_oi_level)."""
    T, N = 30, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, seed=1312)
    sc = get_v17_modality_schema(67, 42)
    cfg = ModalityDetectorConfig(stale_bars=3, oi_fast_zero_bars=2)
    det = LiveModalityAvailabilityDetector(schema=sc, cfg=cfg)

    # 1. Feature-only mode: `oi_d6 == 0` from bar 10 onward while `oi_d42` STILL wobbles non-zero!
    so_echo, se_echo, _ = inject_feed_degradation(
        so_base, se_base, alive, mode='frozen_raw_oi_lag_echo', schema=sc, outage_start=10
    )
    # Confirm `oi_d42` is still non-zero (naive |oi_d42| > 1e-8 is 100% fooled!)
    assert float(se_echo[10:, :, 8].abs().min().item()) > 1e-4
    rep = det.detect_sequence(so_echo, se_echo, alive)
    # Our Fast-OI-Sentinel quarantines OI cleanly at bar 10 + oi_fast_zero_bars - 1 = 11!
    assert float(rep.avail['oi'][11:].abs().max().item()) == 0.0
    assert float(rep.is_stale['oi'][11:].min().item()) == 1.0
    # LSR and Taker stay 100% healthy!
    assert float(rep.avail['lsr'][11:].min().item()) == 1.0
    assert float(rep.avail['taker'][11:].min().item()) == 1.0

    # 2. Optional live raw_oi_level_seq mode: freezes raw OI at bar 8 -> caught strictly at bar 8+3 = 11!
    gen = torch.Generator().manual_seed(1313)
    raw_oi = torch.exp(10.0 + 0.2 * torch.randn((T, N), generator=gen))
    raw_oi[8:, :] = raw_oi[8:9, :]
    rep_raw = det.detect_sequence(so_base, se_base, alive, raw_oi_level_seq=raw_oi)
    assert float(rep_raw.avail['oi'][11:].abs().max().item()) == 0.0
    assert float(rep_raw.is_stale['oi'][11:].min().item()) == 1.0


def test_hierarchical_intra_crowd_asymmetric_fallback() -> None:
    """Proves Level-1 Intra-Crowd Fallback cleanly re-normalizes across surviving (OI, LSR, Taker) sub-feeds."""
    torch.manual_seed(1314)
    T, N = 20, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, seed=1315)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc)
    router = GracefulFallbackStreamRouter(
        schema=sc, cfg=FallbackRouterConfig(d_model=24, use_hierarchical_crowd=True, use_variance_parity=True)
    )
    router.eval()

    # Case A: OI 100% dead, LSR & Taker live -> sub-weight OI == 0.00e+00, LSR+Taker == 1.0, macro Crowd > 0!
    so_oi, se_oi, _ = inject_feed_degradation(so_base, se_base, alive, mode='oi_100_outage', schema=sc)
    so_c, se_c, h_c = san.sanitize_sequence(so_oi, se_oi, alive)
    with torch.no_grad():
        _, _, w_macro, sc_oi = router(so_c, se_c, alive, h_c, return_score=True)
    w_sub = router.last_crowd_sub_weights
    assert w_sub is not None
    assert float(w_sub[..., 0].abs().max().item()) == 0.0  # OI sub-weight strictly 0
    assert float((w_sub[..., 1] + w_sub[..., 2] - 1.0).abs().max().item()) < 1e-6
    assert float(w_macro[..., 3].min().item()) > 0.05  # Crowd stays alive via LSR+Taker!
    assert float((w_macro.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6

    # Case B: LSR 100% dead, OI & Taker live -> sub-weight LSR == 0.00e+00, OI+Taker == 1.0!
    so_ls, se_ls, _ = inject_feed_degradation(so_base, se_base, alive, mode='lsr_100_outage', schema=sc)
    so_c2, se_c2, h_c2 = san.sanitize_sequence(so_ls, se_ls, alive)
    with torch.no_grad():
        _, _, w_macro2, _ = router(so_c2, se_c2, alive, h_c2, return_score=True)
    w_sub2 = router.last_crowd_sub_weights
    assert w_sub2 is not None
    assert float(w_sub2[..., 1].abs().max().item()) == 0.0  # LSR sub-weight strictly 0
    assert float((w_sub2[..., 0] + w_sub2[..., 2] - 1.0).abs().max().item()) < 1e-6
    assert float((w_macro2.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6

    # Case C: OI + LSR + Taker ALL dead -> w_sub == 0, macro Crowd == 0, Price+Funding+Basis == 1.0!
    so_all, se_all, _ = inject_feed_degradation(so_base, se_base, alive, mode='full_micro_outage', schema=sc)
    so_c3, se_c3, h_c3 = san.sanitize_sequence(so_all, se_all, alive)
    with torch.no_grad():
        _, _, w_macro3, _ = router(so_c3, se_c3, alive, h_c3, return_score=True)
    w_sub3 = router.last_crowd_sub_weights
    assert w_sub3 is not None
    assert float(w_sub3.abs().max().item()) == 0.0
    assert float(w_macro3[..., 3].abs().max().item()) == 0.0
    assert float((w_macro3[..., :3].sum(dim=-1) - 1.0).abs().max().item()) < 1e-6


def test_resilient_v17_policy_actor_and_c0_projection_invariants() -> None:
    """Tests complete trainable `ResilientV17PolicyActor` + `project_weights_resilient_v17_torch` C0 & grad flow."""
    torch.manual_seed(1316)
    T, N = 16, 8
    so_base, se_base, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=4, seed=1317)
    sc = get_v17_modality_schema(67, 42)
    cfg = ResilientV17ActorConfig(odd_dim=67, even_dim=42, d_model=24, d_temp=8, n_heads=2, d_qk=4)
    actor = ResilientV17PolicyActor(cfg=cfg, schema=sc)
    env_cfg = CryptoEnvConfig(max_coin=0.18, max_gross=2.0, max_net=0.05, zero_center=True)

    # Tiny symmetric SPD covariance & risk tensors for projection check
    eye = torch.eye(N, dtype=torch.float32).unsqueeze(0)
    cov_t = 0.0004 * eye
    p_corr_t = eye.clone()
    v_eff = torch.full((1, N), 0.02, dtype=torch.float32)
    mkt_beta = torch.linspace(0.7, 1.3, N, dtype=torch.float32).unsqueeze(0)
    eq_dd = torch.tensor([0.02], dtype=torch.float32)
    v_ratio = torch.full((1, N), 1.65, dtype=torch.float32)

    for mode in ('healthy', 'partial_new_coins_50pct', 'full_micro_outage', 'frozen_raw_oi_lag_echo'):
        so, se, _ = inject_feed_degradation(so_base, se_base, alive, mode=mode, schema=sc, outage_start=4)
        so_c, se_c, health = actor.sanitizer.sanitize_sequence(so, se, alive)

        t = 12
        h_t = type(health)(
            avail={k: v[t : t + 1] for k, v in health.avail.items()},
            reliability={k: v[t : t + 1] for k, v in health.reliability.items()},
            coverage={k: v[t : t + 1] for k, v in health.coverage.items()},
            is_stale={k: v[t : t + 1] for k, v in health.is_stale.items()},
            is_xs_flat={k: v[t : t + 1] for k, v in health.is_xs_flat.items()},
            crowd_reliability=health.crowd_reliability[t : t + 1],
            crowd_avail=health.crowd_avail[t : t + 1],
        )
        sq_o = so_c[t - 5 : t + 1].unsqueeze(0)
        sq_e = se_c[t - 5 : t + 1].unsqueeze(0)
        al_t = alive[t : t + 1]
        al_seq = alive[t - 5 : t + 1].unsqueeze(0)
        w_prev = torch.zeros((1, N), dtype=torch.float32)

        actor.eval()
        with torch.no_grad():
            mu_p, _ = actor(
                so_c[t : t + 1], se_c[t : t + 1], al_t, h_t,
                seq_odd=sq_o, seq_even=sq_e, seq_alive=al_seq, already_sanitized=True,
            )
            w_p = project_weights_resilient_v17_torch(
                mu_p, w_prev, al_t, v_eff, cov_t, p_corr_t, mkt_beta, eq_dd,
                so_c[t : t + 1, :, 3], so_c[t : t + 1, :, 4],
                se_c[t : t + 1, :, 8], h_t.reliability['oi'], v_ratio, env_cfg,
                prem_abs_t=se_c[t : t + 1, :, 11], f_abs_t=se_c[t : t + 1, :, 10], actor=actor,
            )

            mu_n, _ = actor(
                -so_c[t : t + 1], se_c[t : t + 1], al_t, h_t,
                seq_odd=-sq_o, seq_even=sq_e, seq_alive=al_seq, already_sanitized=True,
            )
            w_n = project_weights_resilient_v17_torch(
                mu_n, -w_prev, al_t, v_eff, cov_t, p_corr_t, mkt_beta, eq_dd,
                -so_c[t : t + 1, :, 3], -so_c[t : t + 1, :, 4],
                se_c[t : t + 1, :, 8], h_t.reliability['oi'], v_ratio, env_cfg,
                prem_abs_t=se_c[t : t + 1, :, 11], f_abs_t=se_c[t : t + 1, :, 10], actor=actor,
            )

        # Bit-exact 0.00e+00 sign-odd parity on BOTH actor score AND projected C0 weights!
        assert float((mu_p + mu_n).abs().max().item()) == 0.0, f'Actor odd_err != 0 on {mode}'
        assert float((w_p + w_n).abs().max().item()) == 0.0, f'Projected C0 weight odd_err != 0 on {mode}'

        # Hard C0 constraint verification
        assert float(w_p.abs().max().item()) <= 0.18 + 1e-6
        assert float(w_p.abs().sum(dim=-1).max().item()) <= 2.0 + 1e-6
        assert float(w_p.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-6

    # Verify clean differentiable backward gradient flow under 100% OI+LSR+Taker outage!
    actor.train()
    actor.zero_grad()
    so_out, se_out, _ = inject_feed_degradation(so_base, se_base, alive, mode='full_micro_outage', schema=sc)
    so_co, se_co, h_o = actor.sanitizer.sanitize_sequence(so_out, se_out, alive)
    t = 10
    h_ot = type(h_o)(
        avail={k: v[t : t + 1] for k, v in h_o.avail.items()},
        reliability={k: v[t : t + 1] for k, v in h_o.reliability.items()},
        coverage={k: v[t : t + 1] for k, v in h_o.coverage.items()},
        is_stale={k: v[t : t + 1] for k, v in h_o.is_stale.items()},
        is_xs_flat={k: v[t : t + 1] for k, v in h_o.is_xs_flat.items()},
        crowd_reliability=h_o.crowd_reliability[t : t + 1],
        crowd_avail=h_o.crowd_avail[t : t + 1],
    )
    mu_tr, _ = actor(
        so_co[t : t + 1], se_co[t : t + 1], alive[t : t + 1], h_ot,
        seq_odd=so_co[t - 5 : t + 1].unsqueeze(0), seq_even=se_co[t - 5 : t + 1].unsqueeze(0),
        seq_alive=alive[t - 5 : t + 1].unsqueeze(0), already_sanitized=True,
    )
    loss = (mu_tr * mu_tr).mean()
    loss.backward()
    has_nonzero_grad = any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in actor.parameters())
    all_finite_grad = all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
    assert has_nonzero_grad and all_finite_grad


def test_colab_audit_entrypoint_tiny_synthetic() -> None:
    """Verifies Colab CPU benchmark entrypoint `audit_panel_feed_degradation` on tiny synthetic T=24, N=8."""
    T, N = 24, 8
    so_b, se_b, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=4, seed=1318)
    vr = torch.full((T, N), 0.02, dtype=torch.float32) * alive.to(torch.float32)
    sc = get_v17_modality_schema(67, 42)
    so_p, se_p, _ = inject_feed_degradation(so_b, se_b, alive, mode='partial_new_coins_50pct', schema=sc)

    rep = audit_panel_feed_degradation(so_p, se_p, alive, vr, schema=sc, verify_invariants=True)
    # Strict JSON serializable with allow_nan=False
    txt = json.dumps(rep, allow_nan=False)
    assert len(txt) > 100
    assert rep['invariants']['odd_err'] == 0.0
    assert rep['invariants']['even_err'] == 0.0
    assert rep['invariants']['caus_odd_err'] == 0.0
    assert rep['invariants']['caus_even_err'] == 0.0
    assert rep['invariants']['dead_err'] == 0.0
    assert rep['invariants']['nan_count'] == 0.0


def test_anti_flapping_confirm_bars_and_portfolio_guard() -> None:
    """Verifies anti-flapping confirm holdoff, portfolio feed-health risk guard, and transition turnover damper."""
    T, N = 32, 8
    so_b, se_b, alive = make_synthetic_v17_panel(T=T, N=N, seed=1322)
    sc = get_v17_modality_schema(67, 42)
    so_fl, se_fl, _ = inject_feed_degradation(
        so_b, se_b, alive, mode='intermittent_api_flapping', schema=sc, outage_start=8, outage_end=22
    )

    # With recovery_confirm_bars=1, 1-bar false recovery blips inside [8..21] stay strictly at 0.00e+00!
    cfg_hold = ModalityDetectorConfig(recovery_warmup_bars=3, recovery_confirm_bars=1)
    det_hold = LiveModalityAvailabilityDetector(schema=sc, cfg=cfg_hold)
    rep_vec = det_hold.detect_sequence(so_fl, se_fl, alive)
    assert float(rep_vec.reliability['oi'][8:22].abs().max().item()) == 0.0
    assert float(rep_vec.reliability['lsr'][8:22].abs().max().item()) == 0.0
    # After real recovery at bar 22 (following dark bars 20..21): bar 22 is confirm (0.0), 23 -> 1/3, 24 -> 2/3, 25 -> 1.0!
    assert float(rep_vec.reliability['oi'][22, 0].item()) == 0.0
    assert math.isclose(float(rep_vec.reliability['oi'][23, 0].item()), 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(float(rep_vec.reliability['oi'][25, 0].item()), 1.0, abs_tol=1e-6)

    # Exact 0.00e+00 streaming parity with confirm holdoff
    st = det_hold.init_state(1, N, so_fl.device)
    for t in range(T):
        rt, st = det_hold.step(so_fl[t : t + 1], se_fl[t : t + 1], alive[t : t + 1], st)
        for m in det_hold.MODALITIES:
            assert float((rep_vec.reliability[m][t] - rt.reliability[m][0]).abs().max().item()) == 0.0

    # Portfolio guard: healthy -> 1.0, core outage (Funding+Basis zeroed) -> throttled down cleanly!
    guard = ModalityHealthPortfolioGuard(PortfolioFeedGuardConfig(crowd_outage_haircut=0.0, funding_outage_haircut=0.20, basis_outage_haircut=0.20))
    rep_ok = det_hold.detect_sequence(so_b, se_b, alive)
    m_ok = guard.compute_feed_risk_multiplier(rep_ok, alive)
    assert float((m_ok - 1.0).abs().max().item()) == 0.0

    so_core_bad = so_b.clone()
    for ch in sc.funding_odd_probe_idx + sc.basis_odd_probe_idx:
        so_core_bad[:, :, ch] = 0.0
    rep_cb = det_hold.detect_sequence(so_core_bad, se_b, alive)
    m_cb = guard.compute_feed_risk_multiplier(rep_cb, alive)
    assert float(m_cb.max().item()) <= 0.60 + 1e-5
    assert float(m_cb.min().item()) >= 0.55 - 1e-6

    # Transition alpha damper activates strictly at sudden coverage jump (bar 8) and stays 1.0 on steady bars
    am = guard.compute_outage_transition_alpha_scale(rep_vec.coverage['oi'])
    assert float(am[0:8].min().item()) == 1.0
    assert float(am[8].item()) < 0.70


def test_chunked_sanitizer_and_streaming_raw_oi_exact_parity() -> None:
    """Verifies chunked `sanitize_sequence(chunk_t=7)` == unchunked AND vectorized == streaming with raw_oi_level."""
    T, N = 26, 8
    so_b, se_b, alive = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=4, seed=1323)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc)

    gen = torch.Generator().manual_seed(1324)
    raw_oi = torch.exp(10.0 + 0.15 * torch.randn((T, N), generator=gen))
    raw_oi[9:18, :5] = raw_oi[9:10, :5]  # freeze 5 coins' raw OI for 9 bars

    so_full, se_full, h_full = san.sanitize_sequence(so_b, se_b, alive, raw_oi_level_seq=raw_oi, chunk_t=512)
    so_chk, se_chk, _ = san.sanitize_sequence(so_b, se_b, alive, raw_oi_level_seq=raw_oi, chunk_t=7)
    assert float((so_full - so_chk).abs().max().item()) == 0.0
    assert float((se_full - se_chk).abs().max().item()) == 0.0

    # Bit-exact streaming-vs-vectorized parity WITH raw_oi_level_t!
    st = san.detector.init_state(1, N, so_b.device)
    for t in range(T):
        rt, st = san.detector.step(so_b[t : t + 1], se_b[t : t + 1], alive[t : t + 1], st, raw_oi_level_t=raw_oi[t : t + 1])
        assert float((h_full.avail['oi'][t] - rt.avail['oi'][0]).abs().max().item()) == 0.0
        assert float((h_full.reliability['oi'][t] - rt.reliability[ 'oi'][0]).abs().max().item()) == 0.0
        assert float((h_full.is_stale['oi'][t] - rt.is_stale['oi'][0]).abs().max().item()) == 0.0


def test_new_coin_onboarding_and_delisting_lifecycle() -> None:
    """Tests mid-episode new coin onboarding (Price/Funding/Basis live, OI/LSR delayed) + mid-episode delisting."""
    torch.manual_seed(1325)
    T, N = 36, 8
    so, se, alive = make_synthetic_v17_panel(T=T, N=N, seed=1326)
    sc = get_v17_modality_schema(67, 42)

    # Coin 6: new listing at bar 10, OI/LSR/Taker missing bars 10..17, turns live at bar 18!
    alive[:10, 6] = False
    so[:10, 6, :] = 0.0
    se[:10, 6, :] = 0.0
    for ch in sc.oi_odd_all_idx + sc.lsr_odd_all_idx + sc.taker_odd_all_idx:
        so[10:18, 6, ch] = 0.0
    for ch in sc.oi_even_all_idx + sc.lsr_even_all_idx:
        se[10:18, 6, ch] = 0.0

    # Coin 7: delists at bar 24!
    alive[24:, 7] = False
    so[24:, 7, :] = 0.0
    se[24:, 7, :] = 0.0

    det_cfg = ModalityDetectorConfig(recovery_warmup_bars=3, recovery_confirm_bars=1)
    san = ResilientFeatureSanitizer(schema=sc, cfg=SanitizerConfig(detector=det_cfg))
    router = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=24))
    router.eval()
    guard = ModalityHealthPortfolioGuard(PortfolioFeedGuardConfig())

    with torch.no_grad():
        so_c, se_c, h = san.sanitize_sequence(so, se, alive)
        _, _, w_s, sc_p = router(so_c, se_c, alive, h, return_score=True)
        so_cn, se_cn, h_n = san.sanitize_sequence(-so, se, alive)
        _, _, w_sn, sc_n = router(so_cn, se_cn, alive, h_n, return_score=True)

    # 1. Exact 0.00e+00 sign-odd / even / dead across the entire onboarding + delisting lifecycle!
    assert float((sc_p + sc_n).abs().max().item()) == 0.0
    assert float((w_s - w_sn).abs().max().item()) == 0.0
    assert float(sc_p[~alive].abs().max().item()) == 0.0
    assert float(w_s[~alive].abs().max().item()) == 0.0
    assert torch.isfinite(sc_p).all() and torch.isfinite(w_s).all()

    # 2. Coin 6 bars 10..17 (listed without OI/LSR): Crowd weight == 0.00e+00, Price+Funding+Basis == 1.0!
    assert float(w_s[10:18, 6, 3].abs().max().item()) == 0.0
    assert float((w_s[10:18, 6, :3].sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    # Existing coins 0..5 stay 100% healthy on OI/LSR during coin 6's missing period!
    assert float(h.avail['oi'][10:18, :6].min().item()) == 1.0
    assert float(h.avail['lsr'][10:18, :6].min().item()) == 1.0

    # 3. Coin 6 OI/LSR smooth causal onboarding ramp starting at bar 18 (confirm bar 18=0, 19=1/3, 20=2/3, 21=1.0)
    assert float(h.reliability['oi'][18, 6].item()) == 0.0
    assert math.isclose(float(h.reliability['oi'][19, 6].item()), 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(float(h.reliability['oi'][21, 6].item()), 1.0, abs_tol=1e-6)
    assert float(w_s[21:, 6, 3].min().item()) > 0.05

    # 4. Coin 7 delisting at bar 24: exact 0.00e+00 output & zero-centered surviving coins 0..6!
    assert float(sc_p[24:, 7].abs().max().item()) == 0.0
    assert float(sc_p[24:, :7].sum(dim=-1).abs().max().item()) < 1e-6

    # 5. Streaming transition alpha matches sequence mode to exact 0.00e+00!
    am_seq = guard.compute_outage_transition_alpha_scale(h.coverage['oi'])
    prev_c = None
    for t in range(T):
        am_t = guard.compute_transition_alpha_step(h.coverage['oi'][t], prev_c)
        assert float((am_seq[t] - am_t).abs().max().item()) == 0.0
        prev_c = h.coverage['oi'][t]


def test_v15_stream_norm_actor_zero_retrain_wrapper() -> None:
    """Verifies auto-schema detection & 0.00e+00 invariants on REAL V15/V16 `StreamNormSimplexV15Actor` (54/37)."""
    torch.manual_seed(1327)
    T, N = 16, 8
    so_b, se_b, alive = make_synthetic_v17_panel(T=T, N=N, odd_dim=54, even_dim=37, dead_coin_idx=7, dead_until=4, seed=1328)
    actor_v15 = StreamNormSimplexV15Actor(odd_dim=54, even_dim=37, d_model=24)
    actor_v15.eval()
    # Intentionally omit `schema=...` to verify auto-detection of V15 (54/37) without IndexError!
    wrapper = ResilientV17InferenceWrapper(actor_v15)
    assert wrapper.schema.odd_dim == 54 and wrapper.schema.even_dim == 37

    for mode in ('healthy', 'partial_new_coins_50pct', 'full_micro_outage', 'stale_frozen_feed'):
        so, se, _ = inject_feed_degradation(so_b, se_b, alive, mode=mode, schema=wrapper.schema, outage_start=4)
        st_p = None
        st_n = None
        mus_p, mus_n, ws_p = [], [], []
        with torch.no_grad():
            for t in range(T):
                mp, _, st_p, _ = wrapper.forward_step(so[t : t + 1], se[t : t + 1], alive[t : t + 1], st_p)
                ws_p.append(actor_v15.last_simplex_w[0].clone())
                mn, _, st_n, _ = wrapper.forward_step(-so[t : t + 1], se[t : t + 1], alive[t : t + 1], st_n)
                mus_p.append(mp[0])
                mus_n.append(mn[0])
        mp_all = torch.stack(mus_p, dim=0)
        mn_all = torch.stack(mus_n, dim=0)
        wp_all = torch.stack(ws_p, dim=0)
        assert torch.isfinite(mp_all).all()
        assert float((mp_all + mn_all).abs().max().item()) == 0.0, f'V15 wrapper odd_err != 0 on {mode}'
        assert float(mp_all[~alive].abs().max().item()) == 0.0, f'V15 wrapper dead_err != 0 on {mode}'
        if mode == 'full_micro_outage':
            assert float(wp_all[..., 2].abs().max().item()) == 0.0
            assert float((wp_all[alive][..., :2].sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
        if mode == 'stale_frozen_feed':
            assert float(wp_all[7:, :, 2].abs().max().item()) == 0.0




