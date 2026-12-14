"""Fast Synthetic Tensor Unit & Invariant Suite for Carry + Basis Specialist (Opt-14).

Strict Cloud Rule V4 compliant:
  - Runs exclusively on tiny synthetic tensors (`T <= 64, N <= 8`, `< 2s` total on CPU).
  - ZERO historical bundle loading, ZERO lockbox access, ZERO heavy compute.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent14_basis_carry_specialist.carry_basis_specialist import (
    CB_EVEN_DIM,
    CB_ODD_DIM,
    SCHEMA_1H_FORBIDDEN_EVEN_IDX,
    SCHEMA_1H_FORBIDDEN_ODD_IDX,
    SCHEMA_4H_FORBIDDEN_EVEN_IDX,
    SCHEMA_4H_FORBIDDEN_ODD_IDX,
    CanonicalCarryBasisSpecialist,
    CarryBasisConfig,
    CarryLossConfig,
    EquivariantCarryBasisV18Head,
    V18CarryBasisExpertAdapter,
    V18HeadConfig,
    apply_presettle_adverse_guard_step,
    compute_carry_specialist_loss_torch,
    enforce_exact_fp32,
    exact_odd_rank_cs,
    extract_carry_basis_physics_torch,
    firm_deadband_step_torch,
    fuse_4h_1h_carry_scores_safe,
    probe_carry_basis_invariants,
    project_c0_exact_torch,
    risk_scale_carry_score_torch,
    step_carry_basis_physics_torch,
)


def _make_synthetic_panel(
    *,
    T: int = 64,
    N: int = 8,
    freq: str = '1h',
    seed: int = 1401,
    start_hour: int = 0,
    with_dead_coin: bool = True,
    with_ties: bool = False,
) -> dict[str, torch.Tensor]:
    """Create tiny synthetic `[T, N, D]` tensors matching 1h or 4h bundle schemas."""
    rng = np.random.default_rng(seed)
    odd_dim = 36 if freq == '1h' else 40
    even_dim = 15 if freq == '1h' else 24
    bar_hours = 1 if freq == '1h' else 4

    # Smooth AR(1) funding/basis structure so carry signals have realistic persistence
    x_odd = np.zeros((T, N, odd_dim), dtype=np.float32)
    x_even = np.zeros((T, N, even_dim), dtype=np.float32)
    cur = rng.normal(0.0, 0.35, size=(N, odd_dim))
    for t in range(T):
        cur = 0.85 * cur + 0.25 * rng.normal(0.0, 0.35, size=(N, odd_dim))
        x_odd[t] = np.tanh(cur).astype(np.float32)
    x_even[:] = np.tanh(rng.normal(0.0, 0.5, size=(T, N, even_dim))).astype(np.float32)
    # Keep basis range (4h ch 12) non-negative in [0, 0.9]
    if freq == '4h':
        x_even[:, :, 12] = np.abs(x_even[:, :, 12]) * 0.8

    if with_ties and N >= 4:
        # Force exact ties across coins 1 and 2 to test tie-symmetric equivariance
        x_odd[:, 2, :] = x_odd[:, 1, :]
        x_even[:, 2, :] = x_even[:, 1, :]

    if freq == '1h':
        vol_ref = rng.uniform(0.004, 0.014, size=(T, N)).astype(np.float32)
    else:
        vol_ref = rng.uniform(0.008, 0.028, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.7, 1.4, size=(T, N))).astype(np.float32)
    alive = np.ones((T, N), dtype=bool)
    if with_dead_coin and N >= 6:
        alive[:20, N - 1] = False      # late listing
        alive[44:, N - 2] = False      # mid-episode delisting!

    if with_ties and N >= 4:
        vol_ref[:, 2] = vol_ref[:, 1]
        v6[:, 2] = v6[:, 1]

    # Build positive-definite symmetric covariance & row-normalized correlation inverse
    cov = np.zeros((T, N, N), dtype=np.float32)
    p_corr = np.zeros((T, N, N), dtype=np.float32)
    mkt_beta = rng.uniform(0.6, 1.5, size=(T, N)).astype(np.float32)
    if with_ties and N >= 4:
        mkt_beta[:, 2] = mkt_beta[:, 1]
    for t in range(T):
        a_f = alive[t].astype(np.float64)
        base_corr = 0.35 * np.outer(a_f, a_f)
        np.fill_diagonal(base_corr, 1.0)
        v_t = vol_ref[t].astype(np.float64)
        cov[t] = (base_corr * np.outer(v_t, v_t)).astype(np.float32)
        # Symmetric positive definite preconditioner with unit row L2 norm
        p = np.linalg.inv(0.65 * np.eye(N) + 0.35 * base_corr)
        p = 0.5 * (p + p.T)
        p = p / np.sqrt(np.maximum(np.sum(p * p, axis=1, keepdims=True), 1e-8))
        p_corr[t] = p.astype(np.float32)

    hours_utc = (start_hour + np.arange(T, dtype=np.int64) * bar_hours) % 24

    # Mask dead coins cleanly in inputs
    x_odd = np.where(alive[:, :, None], x_odd, 0.0).astype(np.float32)
    x_even = np.where(alive[:, :, None], x_even, 0.0).astype(np.float32)

    return {
        'X_odd': torch.from_numpy(x_odd),
        'X_even': torch.from_numpy(x_even),
        'vol_ref': torch.from_numpy(vol_ref),
        'v6': torch.from_numpy(v6),
        'alive': torch.from_numpy(alive),
        'hours_utc': torch.from_numpy(hours_utc),
        'cov_shrunk': torch.from_numpy(cov),
        'p_corr': torch.from_numpy(p_corr),
        'mkt_beta': torch.from_numpy(mkt_beta),
    }


def _permute_panel(panel: dict[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in panel.items():
        if k == 'hours_utc':
            out[k] = v.clone()
        elif v.ndim == 2:
            out[k] = v[:, perm].clone()
        elif v.ndim == 3 and v.shape[1] == v.shape[2] == len(perm):
            out[k] = v[:, perm][:, :, perm].clone()
        elif v.ndim == 3:
            out[k] = v[:, perm, :].clone()
        else:
            out[k] = v.clone()
    return out


def _build_model(freq: str, kind: str, **cfg_overrides):
    cfg = CarryBasisConfig.for_1h(**cfg_overrides) if freq == '1h' else CarryBasisConfig.for_4h(**cfg_overrides)
    if kind == 'canonical':
        return CanonicalCarryBasisSpecialist(cfg), cfg
    torch.manual_seed(31401)
    model = EquivariantCarryBasisV18Head(cfg, V18HeadConfig())
    model.eval()
    return model, cfg


# ==============================================================================
# 1. Exact 0.00e+00 Sign-Odd Equivariance
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
@pytest.mark.parametrize('kind', ['canonical', 'v18_head'])
def test_exact_zero_sign_odd_equivariance(freq: str, kind: str) -> None:
    assert enforce_exact_fp32()
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=1411, with_ties=True)
    model, _ = _build_model(freq, kind, rebalance_bars=8 if freq == '1h' else 2)

    with torch.no_grad():
        res_pos = model.rollout_sequence(start_idx=4, **panel)
        panel_neg = dict(panel)
        panel_neg['X_odd'] = -panel['X_odd']
        res_neg = model.rollout_sequence(start_idx=4, **panel_neg)

    odd_feat_err = float((res_pos['cb_odd'] + res_neg['cb_odd']).abs().max().item())
    even_feat_err = float((res_pos['ce_even'] - res_neg['ce_even']).abs().max().item())
    w_odd_err = float((res_pos['weights'] + res_neg['weights']).abs().max().item())

    assert float(res_pos['weights'].abs().max().item()) > 0.02, 'Weights must be non-trivial'
    assert odd_feat_err == 0.0, f'cb_odd sign-odd err={odd_feat_err:.3e}'
    assert even_feat_err == 0.0, f'ce_even sign-even err={even_feat_err:.3e}'
    assert w_odd_err == 0.0, f'weights sign-odd err={w_odd_err:.3e}'


# ==============================================================================
# 2. Exact 0.00e+00 Coin-Permutation Equivariance (Incl. Ties & Delistings)
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
@pytest.mark.parametrize('kind', ['canonical', 'v18_head'])
def test_exact_zero_permutation_equivariance(freq: str, kind: str) -> None:
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=1422, with_ties=True)
    model, _ = _build_model(freq, kind, rebalance_bars=8 if freq == '1h' else 2)

    with torch.no_grad():
        res_base = model.rollout_sequence(start_idx=4, **panel)
        for p_seed in (17, 99, 2026):
            g = torch.Generator().manual_seed(p_seed)
            perm = torch.randperm(8, generator=g)
            panel_p = _permute_panel(panel, perm)
            res_p = model.rollout_sequence(start_idx=4, **panel_p)

            feat_err = float((res_p['cb_odd'] - res_base['cb_odd'][:, perm, :]).abs().max().item())
            even_err = float((res_p['ce_even'] - res_base['ce_even'][:, perm, :]).abs().max().item())
            w_err = float((res_p['weights'] - res_base['weights'][:, perm]).abs().max().item())

            assert feat_err == 0.0, f'cb_odd perm err={feat_err:.3e}'
            assert even_err == 0.0, f'ce_even perm err={even_err:.3e}'
            assert w_err == 0.0, f'weights perm err={w_err:.3e}'


# ==============================================================================
# 3. Exact 0.00e+00 Strict Prefix Causality
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
@pytest.mark.parametrize('kind', ['canonical', 'v18_head'])
def test_exact_zero_prefix_causality(freq: str, kind: str) -> None:
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=1433)
    model, _ = _build_model(freq, kind, rebalance_bars=8 if freq == '1h' else 2)
    t0 = 36

    panel_poison = {k: v.clone() for k, v in panel.items()}
    # Violently poison ALL future tensors for t >= t0
    panel_poison['X_odd'][t0:] = -panel_poison['X_odd'][t0:] * 3.0 + 0.77
    panel_poison['X_even'][t0:] = panel_poison['X_even'][t0:] * 2.5 - 0.5
    panel_poison['vol_ref'][t0:] = panel_poison['vol_ref'][t0:] * 4.0
    panel_poison['v6'][t0:] = panel_poison['v6'][t0:] * 5.0
    panel_poison['mkt_beta'][t0:] = 2.5
    panel_poison['alive'][t0:, 0] = False

    with torch.no_grad():
        res_clean = model.rollout_sequence(start_idx=2, **panel)
        res_poison = model.rollout_sequence(start_idx=2, **panel_poison)

    caus_odd = float((res_clean['cb_odd'][:t0] - res_poison['cb_odd'][:t0]).abs().max().item())
    caus_even = float((res_clean['ce_even'][:t0] - res_poison['ce_even'][:t0]).abs().max().item())
    caus_w = float((res_clean['weights'][:t0] - res_poison['weights'][:t0]).abs().max().item())

    assert caus_odd == 0.0, f'cb_odd causality leak={caus_odd:.3e}'
    assert caus_even == 0.0, f'ce_even causality leak={caus_even:.3e}'
    assert caus_w == 0.0, f'weights causality leak={caus_w:.3e}'


# ==============================================================================
# 4. Exact 0.00e+00 ZERO Momentum-Channel Dependence (Finite & NaN Poison!)
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
@pytest.mark.parametrize('kind', ['canonical', 'v18_head'])
def test_zero_momentum_channel_dependence(freq: str, kind: str) -> None:
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=1444)
    model, _ = _build_model(freq, kind, rebalance_bars=8 if freq == '1h' else 2)

    forb_odd = SCHEMA_1H_FORBIDDEN_ODD_IDX if freq == '1h' else SCHEMA_4H_FORBIDDEN_ODD_IDX
    forb_even = SCHEMA_1H_FORBIDDEN_EVEN_IDX if freq == '1h' else SCHEMA_4H_FORBIDDEN_EVEN_IDX

    panel_finite_junk = {k: v.clone() for k, v in panel.items()}
    panel_finite_junk['X_odd'][:, :, list(forb_odd)] = 999.0
    panel_finite_junk['X_even'][:, :, list(forb_even)] = -777.0

    panel_nan_junk = {k: v.clone() for k, v in panel.items()}
    panel_nan_junk['X_odd'][:, :, list(forb_odd)] = float('nan')
    panel_nan_junk['X_even'][:, :, list(forb_even)] = float('inf')

    with torch.no_grad():
        res_base = model.rollout_sequence(start_idx=2, **panel)
        res_fin = model.rollout_sequence(start_idx=2, **panel_finite_junk)
        res_nan = model.rollout_sequence(start_idx=2, **panel_nan_junk)

    assert float((res_base['cb_odd'] - res_fin['cb_odd']).abs().max().item()) == 0.0
    assert float((res_base['ce_even'] - res_fin['ce_even']).abs().max().item()) == 0.0
    assert float((res_base['weights'] - res_fin['weights']).abs().max().item()) == 0.0

    # Slice-only firewall must even survive NaN/Inf in momentum channels with 0.00e+00 leak!
    assert torch.isfinite(res_nan['weights']).all()
    assert float((res_base['weights'] - res_nan['weights']).abs().max().item()) == 0.0


def test_autograd_zero_momentum_gradient_and_live_specialist_grads() -> None:
    """Verify V18 head has exact 0.0 grad on momentum channels and healthy finite grads on its params."""
    panel = _make_synthetic_panel(T=32, N=8, freq='1h', seed=1455, with_dead_coin=False)
    cfg = CarryBasisConfig.for_1h(rebalance_bars=8, ste_smooth_mix=0.20)
    torch.manual_seed(31402)
    head = EquivariantCarryBasisV18Head(cfg, V18HeadConfig())
    head.train()

    assert head.param_count() < 2500, f'Expected tiny specialist head, got {head.param_count()} params'

    X_odd = panel['X_odd'].clone().requires_grad_(True)
    X_even = panel['X_even'].clone().requires_grad_(True)
    res = head.rollout_sequence(
        X_odd=X_odd,
        X_even=X_even,
        vol_ref=panel['vol_ref'],
        v6=panel['v6'],
        alive=panel['alive'],
        hours_utc=panel['hours_utc'],
        cov_shrunk=panel['cov_shrunk'],
        p_corr=panel['p_corr'],
        mkt_beta=panel['mkt_beta'],
        start_idx=0,
    )
    # Synthetic carry-return proxy loss
    fake_carry_ret = -0.01 * panel['X_odd'][:, :, 18]
    loss = -(res['weights'] * fake_carry_ret).sum()
    loss.backward()

    assert X_odd.grad is not None
    # Forbidden momentum/crowd/stale-clock odd channels MUST have exact 0.0 gradient!
    forb_grad_max = float(X_odd.grad[:, :, list(SCHEMA_1H_FORBIDDEN_ODD_IDX)].abs().max().item())
    assert forb_grad_max == 0.0, f'Momentum grad leak={forb_grad_max:.3e}'
    # Carry/basis odd channels MUST have non-zero gradient!
    carry_grad_max = float(X_odd.grad[:, :, [18, 19, 20, 23, 26]].abs().max().item())
    assert carry_grad_max > 1e-6

    # All core head parameters must receive finite gradients, with active alpha/gate grads
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
    assert float(head.odd_out_w.grad.abs().max().item()) > 1e-6
    assert float(head.residual_scale.grad.abs().item()) > 1e-6


# ==============================================================================
# 5. Exact hr % 8 == 6 Settlement Safety & Zero Race-Bar (hr % 8 == 7) Churn
# ==============================================================================

@pytest.mark.parametrize('start_hour', [0, 6, 7])
def test_exact_hr_mod8_eq_6_settlement_safety_and_race_lockout(start_hour: int) -> None:
    panel = _make_synthetic_panel(
        T=64, N=8, freq='1h', seed=1466 + start_hour, start_hour=start_hour, with_dead_coin=False
    )
    model, cfg = _build_model('1h', 'canonical', rebalance_bars=16, funding_window_only=True)
    with torch.no_grad():
        res = model.rollout_sequence(start_idx=0, **panel)

    w = res['weights']
    dw = torch.diff(w, dim=0, prepend=torch.zeros_like(w[:1])).abs().sum(dim=-1)
    hrs_mod8 = (panel['hours_utc'] % 8).numpy()

    # 1. ZERO turnover on hr % 8 == 7 (0ms snapshot race bar) even if start_hour == 7!
    race_to = float(dw[hrs_mod8 == 7].sum().item())
    assert race_to == 0.0, f'0ms race bar hr%8==7 had nonzero turnover={race_to:.3e}'

    # 2. 100% of trades occur strictly on hr % 8 == 6 when funding_window_only=True!
    non_hr6_to = float(dw[hrs_mod8 != 6].sum().item())
    hr6_to = float(dw[hrs_mod8 == 6].sum().item())
    assert non_hr6_to == 0.0, f'Expected 100% trades on hr%8==6, got non-hr6 TO={non_hr6_to:.3e}'
    assert hr6_to > 0.1, 'Expected active carry rebalancing on hr%8==6'

    # 3. Also test funding_window_only=False with block_race_hour_mod8_7=True -> still 0.0 on hr%8==7!
    model_free, _ = _build_model('1h', 'canonical', rebalance_bars=1, funding_window_only=False)
    with torch.no_grad():
        res_free = model_free.rollout_sequence(start_idx=0, **panel)
    dw_free = torch.diff(res_free['weights'], dim=0, prepend=torch.zeros_like(w[:1])).abs().sum(dim=-1)
    assert float(dw_free[hrs_mod8 == 7].sum().item()) == 0.0


def test_presettle_adverse_guard_trims_only_exposed_payers_at_hr6() -> None:
    cfg = CarryBasisConfig.for_1h(presettle_fund_thresh=0.50, presettle_prem_thresh=0.25, presettle_trim_strength=0.40)
    alive = torch.ones((1, 8), dtype=torch.float32)
    w_cur = torch.tensor([[0.12, -0.12, 0.08, -0.08, 0.05, -0.05, 0.02, -0.02]], dtype=torch.float32)
    # Coin 0 is LONG and faces extreme positive funding + positive basis (about to PAY!)
    f_last = torch.tensor([[0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    prem_fast = torch.tensor([[0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    w_out, fired = apply_presettle_adverse_guard_step(w_cur, f_last, prem_fast, alive, cfg)
    assert bool(fired.item())
    assert abs(float(w_out[0, 0].item())) < abs(float(w_cur[0, 0].item()))
    # Exact sign-odd check on guard
    w_out_neg, _ = apply_presettle_adverse_guard_step(-w_cur, -f_last, -prem_fast, alive, cfg)
    assert float((w_out + w_out_neg).abs().max().item()) == 0.0
    # Exact C0 compliance
    assert float(w_out.sum().abs().item()) <= cfg.max_net + 1e-6


# ==============================================================================
# 6. Firm / SCAD Deadband Turnover Control & Unbiased Large-Move Property
# ==============================================================================

def test_firm_deadband_zero_churn_and_unbiased_large_moves() -> None:
    alive = torch.ones((1, 8), dtype=torch.float32)
    w_prev = torch.tensor([[0.10, -0.10, 0.05, -0.05, 0.02, -0.02, 0.0, 0.0]], dtype=torch.float32)
    tau = torch.full((1, 8), 0.02, dtype=torch.float32)

    # 1. Sub-deadband jitter (|dw| = 0.015 < 0.02) => exact 0.00e+00 trade!
    w_jitter = w_prev + torch.tensor([[0.015, -0.015, 0.01, -0.01, 0.005, -0.005, 0.01, -0.01]])
    w_hold, has_trade = firm_deadband_step_torch(
        w_jitter, w_prev, alive, tau, alpha_eff=1.0, firm_upper_mult=2.5, active_set_zc=True
    )
    assert not bool(has_trade.item())
    assert float((w_hold - w_prev).abs().max().item()) == 0.0

    # 2. Large regime shift on coins 0,1 (|dw| = 0.08 >= 2.5 * 0.02 = 0.05), coins 2..7 frozen
    # Firm deadband must execute 100% unbiased shift on 0,1 and EXACT 0.00 on 2..7!
    w_shift = w_prev.clone()
    w_shift[0, 0] += 0.08
    w_shift[0, 1] -= 0.08
    w_firm, has_trade_2 = firm_deadband_step_torch(
        w_shift, w_prev, alive, tau, alpha_eff=1.0, firm_upper_mult=2.5, active_set_zc=True
    )
    w_l1, _ = firm_deadband_step_torch(
        w_shift, w_prev, alive, tau, alpha_eff=1.0, firm_upper_mult=None, active_set_zc=True
    )
    assert bool(has_trade_2.item())
    assert float((w_firm[0, :2] - w_shift[0, :2]).abs().max().item()) < 1e-6  # ZERO large-move bias!
    assert float((w_l1[0, 0] - w_prev[0, 0]).item()) == pytest.approx(0.06, abs=1e-5)  # L1 shrinks by tau!
    assert float((w_firm[0, 2:] - w_prev[0, 2:]).abs().max().item()) == 0.0   # Frozen coins exact 0.00!

    # 3. Sequence turnover reduction vs zero deadband
    panel = _make_synthetic_panel(T=64, N=8, freq='4h', seed=1477, with_dead_coin=False)
    m_nod, _ = _build_model('4h', 'canonical', rebalance_bars=2, deadband_tau=0.0)
    m_firm, _ = _build_model('4h', 'canonical', rebalance_bars=2, deadband_tau=0.025, firm_upper_mult=2.5)
    with torch.no_grad():
        w0 = m_nod.rollout_sequence(start_idx=0, **panel)['weights']
        wf = m_firm.rollout_sequence(start_idx=0, **panel)['weights']
    to0 = float(torch.diff(w0, dim=0).abs().sum().item())
    tof = float(torch.diff(wf, dim=0).abs().sum().item())
    assert tof < to0, f'Expected Firm deadband to reduce turnover: {tof:.4f} vs {to0:.4f}'


# ==============================================================================
# 7. Exact Hard C0 Compliance (`MaxNet <= 0.05`, `MaxCoin <= 0.18`, `MaxGross <= 2.0`)
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
@pytest.mark.parametrize('kind', ['canonical', 'v18_head'])
def test_exact_hard_c0_compliance_and_extreme_projection_stress(freq: str, kind: str) -> None:
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=1488, with_dead_coin=True)
    model, cfg = _build_model(freq, kind, rebalance_bars=8 if freq == '1h' else 2)
    start_idx = 6
    with torch.no_grad():
        res = model.rollout_sequence(start_idx=start_idx, **panel)

    w = res['weights']
    alive = panel['alive']
    assert float(w[:start_idx].abs().max().item()) == 0.0, 'Pre-OOS leak'
    assert float(w[~alive].abs().max().item()) == 0.0, 'Dead-coin leak'
    assert float(w.abs().max().item()) <= cfg.max_coin + 1e-6
    assert float(w.abs().sum(dim=-1).max().item()) <= cfg.max_gross + 1e-6
    assert float(w.sum(dim=-1).abs().max().item()) <= cfg.max_net + 1e-6

    # Adversarial C0 stress: extreme skewed weights where max_coin binds hard on one side
    w_adv = torch.tensor([[5.0, 5.0, 5.0, -0.05, -0.02, -0.01, 0.0, 0.0]], dtype=torch.float32)
    al_adv = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    w_proj = project_c0_exact_torch(w_adv, al_adv, max_coin=0.18, max_net=0.05, max_gross=2.0, rel_share_cap=0.115)
    assert float(w_proj[0, 6:].abs().max().item()) == 0.0
    assert float(w_proj.abs().max().item()) <= 0.18 + 1e-6
    assert float(w_proj.abs().sum().item()) <= 2.0 + 1e-6
    assert float(w_proj.sum().abs().item()) <= 0.05 + 1e-6
    # Bit-exact oddness under adversarial projection
    w_proj_neg = project_c0_exact_torch(-w_adv, al_adv, max_coin=0.18, max_net=0.05, max_gross=2.0, rel_share_cap=0.115)
    assert float((w_proj + w_proj_neg).abs().max().item()) == 0.0


def test_runtime_budget_under_two_seconds() -> None:
    """Confirm full T=64, N=8 synthetic rollout runs well under 2s on CPU."""
    t0 = time.perf_counter()
    panel = _make_synthetic_panel(T=64, N=8, freq='1h', seed=1499)
    model, _ = _build_model('1h', 'v18_head', rebalance_bars=8)
    with torch.no_grad():
        res = model.rollout_sequence(start_idx=0, **panel)
    elapsed = time.perf_counter() - t0
    assert res['weights'].shape == (64, 8)
    assert res['cb_odd'].shape == (64, 8, CB_ODD_DIM)
    assert res['ce_even'].shape == (64, 8, CB_EVEN_DIM)
    assert elapsed < 2.0, f'Synthetic rollout took {elapsed:.3f}s >= 2.0s'


# ==============================================================================
# 8. Round 2: Exact 0.00e+00 Streaming-vs-Batch Parity & V18 Expert Adapter
# ==============================================================================

@pytest.mark.parametrize('freq', ['1h', '4h'])
def test_exact_zero_streaming_vs_batch_parity(freq: str) -> None:
    """Verify O(1) streaming `step_carry_basis_physics_torch` matches batch `extract_carry_basis_physics_torch` to 0.00e+00."""
    panel = _make_synthetic_panel(T=64, N=8, freq=freq, seed=2401, with_dead_coin=True, with_ties=True)
    cfg = CarryBasisConfig.for_1h() if freq == '1h' else CarryBasisConfig.for_4h()

    with torch.no_grad():
        cb_batch, ce_batch, _ = extract_carry_basis_physics_torch(
            panel['X_odd'], panel['X_even'], panel['vol_ref'], panel['v6'], panel['alive'], panel['hours_utc'], cfg
        )
        state = None
        cb_stream_list = []
        ce_stream_list = []
        for t in range(64):
            cb_t, ce_t, state, _ = step_carry_basis_physics_torch(
                panel['X_odd'][t : t + 1],
                panel['X_even'][t : t + 1],
                panel['vol_ref'][t : t + 1],
                panel['v6'][t : t + 1],
                panel['alive'][t : t + 1],
                panel['hours_utc'][t : t + 1],
                cfg,
                state=state,
            )
            cb_stream_list.append(cb_t[0])
            ce_stream_list.append(ce_t[0])

    cb_stream = torch.stack(cb_stream_list, dim=0)
    ce_stream = torch.stack(ce_stream_list, dim=0)
    assert float((cb_batch - cb_stream).abs().max().item()) == 0.0
    assert float((ce_batch - ce_stream).abs().max().item()) == 0.0


def test_v18_expert_adapter_67odd_batched_firewall_and_equivariance() -> None:
    """Verify V18CarryBasisExpertAdapter accepts raw V17/V18 [B, N, 67] / [B, N, 42] tensors cleanly."""
    B, N = 4, 8
    rng = np.random.default_rng(2402)
    X_odd = torch.from_numpy(np.tanh(rng.normal(0.0, 0.5, size=(B, N, 67))).astype(np.float32))
    X_even = torch.from_numpy(np.tanh(rng.normal(0.0, 0.5, size=(B, N, 42))).astype(np.float32))
    X_even[:, :, 12] = X_even[:, :, 12].abs() * 0.7
    vol_ref = torch.from_numpy(rng.uniform(0.008, 0.025, size=(B, N)).astype(np.float32))
    v6 = vol_ref * 1.1
    alive = torch.ones((B, N), dtype=torch.bool)
    alive[:, -1] = False
    hrs = torch.tensor([0, 4, 8, 12], dtype=torch.long)

    torch.manual_seed(31405)
    adapter = V18CarryBasisExpertAdapter(CarryBasisConfig.for_4h(), V18HeadConfig(), trainable=True)
    adapter.eval()

    with torch.no_grad():
        s0, t0, c0, st0 = adapter.forward_raw_step(X_odd, X_even, vol_ref, v6, alive, hrs)
        # Poison ALL non-carry channels (0..18, 30..66 in odd; 7..9, 13..14, 20..22, 24..41 in even) with NaN!
        X_odd_p = X_odd.clone()
        X_even_p = X_even.clone()
        forb_odd_67 = list(range(0, 19)) + list(range(30, 67))
        forb_even_42 = [7, 8, 9, 13, 14, 20, 21, 22] + list(range(24, 42))
        X_odd_p[:, :, forb_odd_67] = float('nan')
        X_even_p[:, :, forb_even_42] = float('inf')
        sp, tp, cp, _ = adapter.forward_raw_step(X_odd_p, X_even_p, vol_ref, v6, alive, hrs)

        # Sign-odd & Perm checks
        s_neg, t_neg, c_neg, _ = adapter.forward_raw_step(-X_odd, X_even, vol_ref, v6, alive, hrs)
        perm = torch.tensor([3, 7, 1, 5, 0, 6, 2, 4], dtype=torch.long)
        s_pm, t_pm, c_pm, _ = adapter.forward_raw_step(
            X_odd[:, perm, :], X_even[:, perm, :], vol_ref[:, perm], v6[:, perm], alive[:, perm], hrs
        )

    assert st0.step == 0
    assert float((s0 - sp).abs().max().item()) == 0.0
    assert float((t0 - tp).abs().max().item()) == 0.0
    assert float((c0 - cp).abs().max().item()) == 0.0
    assert float((s0 + s_neg).abs().max().item()) == 0.0
    assert float((t0 - t_neg).abs().max().item()) == 0.0
    assert float((c0 - c_neg).abs().max().item()) == 0.0
    assert float((s_pm - s0[:, perm]).abs().max().item()) == 0.0
    assert float((t_pm - t0[:, perm]).abs().max().item()) == 0.0
    assert float((c_pm - c0).abs().max().item()) == 0.0


# ==============================================================================
# 9. Round 2: Funding-Inversion Squeeze Shield & Variable-N / Missing-OI Stress
# ==============================================================================

def test_funding_inversion_shield_dampens_stale_funding_and_fast_covers() -> None:
    """Synthetic JulAug26-style funding-inversion stress test (T=64, N=8, zero momentum!)."""
    T, N = 64, 8
    panel = _make_synthetic_panel(T=T, N=N, freq='4h', seed=2403, with_dead_coin=False)
    # Construct clean steady positive carry (coins 0..3) / negative carry (coins 4..7) on t=0..31
    xo = torch.zeros_like(panel['X_odd'])
    xe = torch.zeros_like(panel['X_even'])
    sign_vec = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float32)

    for t in range(T):
        if t < 32:
            # Calm persistent regime: funding & basis aligned
            xo[t, :, 19] = 0.70 * sign_vec   # f_last
            xo[t, :, 20] = 0.65 * sign_vec   # f_18
            xo[t, :, 21] = 0.65 * sign_vec   # f_42
            xo[t, :, 22] = 0.60 * sign_vec   # f_168
            xo[t, :, 26] = 0.60 * sign_vec   # prem_cur
            xo[t, :, 27] = 0.58 * sign_vec   # prem_e6
            xo[t, :, 28] = 0.55 * sign_vec   # prem_e42
            xe[t, :, 12] = 0.15              # calm basis range
        else:
            # Abrupt funding-inversion squeeze! Leading basis & spot funding flip opposite to stale f_42/f_168
            xo[t, :, 19] = -0.80 * sign_vec  # spot funding FLIPS!
            xo[t, :, 20] = -0.45 * sign_vec  # 3d funding starts flipping
            xo[t, :, 21] = 0.55 * sign_vec   # 7d funding STILL stale positive!
            xo[t, :, 22] = 0.60 * sign_vec   # 28d funding STILL stale positive!
            xo[t, :, 26] = -0.85 * sign_vec  # spot basis FLIPS violently!
            xo[t, :, 27] = -0.75 * sign_vec  # fast basis FLIPS violently!
            xo[t, :, 28] = 0.10 * sign_vec   # slow basis lagging near zero
            xe[t, :, 12] = 0.75              # basis range turbulence spikes!
    panel['X_odd'] = xo
    panel['X_even'] = xe

    m_shield, _ = _build_model('4h', 'canonical', rebalance_bars=2, enable_inversion_shield=True)
    m_raw, _ = _build_model('4h', 'canonical', rebalance_bars=2, enable_inversion_shield=False)
    with torch.no_grad():
        res_s = m_shield.rollout_sequence(start_idx=0, **panel)
        res_r = m_raw.rollout_sequence(start_idx=0, **panel)

    # 1. Inversion hazard must stay quiet in calm phase and spike strongly after t=32
    haz_calm = float(res_s['ce_even'][:32, :, 7].mean().item())
    haz_inv = float(res_s['ce_even'][32:, :, 7].mean().item())
    assert haz_calm < 0.05 and haz_inv > 0.75

    # 2. Shielded model must fire fast-cover bypass and reduce stale-direction exposure / gross after inversion!
    assert int(res_s['inv_cover_flags'][32:].sum().item()) > 0
    gross_shield_inv = float(res_s['weights'][34:46].abs().sum(dim=-1).mean().item())
    gross_raw_inv = float(res_r['weights'][34:46].abs().sum(dim=-1).mean().item())
    assert gross_shield_inv < gross_raw_inv, (
        f'Expected inversion shield to throttle exposure during squeeze: {gross_shield_inv:.4f} vs {gross_raw_inv:.4f}'
    )

    # 3. Still bit-exact 0.00e+00 sign-odd under inversion squeeze!
    panel_neg = dict(panel)
    panel_neg['X_odd'] = -panel['X_odd']
    with torch.no_grad():
        res_s_neg = m_shield.rollout_sequence(start_idx=0, **panel_neg)
    assert float((res_s['weights'] + res_s_neg['weights']).abs().max().item()) == 0.0


@pytest.mark.parametrize('n_coins', [2, 4, 6, 8])
def test_variable_n_and_complete_oi_outage_resilience(n_coins: int) -> None:
    """Verify exact C0, 0.00e+00 odd/perm, and 0.00e+00 sensitivity to 100% OI outage across N=2..8."""
    panel = _make_synthetic_panel(T=32, N=n_coins, freq='4h', seed=2410 + n_coins, with_dead_coin=False)
    model, cfg = _build_model('4h', 'v18_head', rebalance_bars=4)

    panel_no_oi = {k: v.clone() for k, v in panel.items()}
    panel_no_oi['X_even'][:, :, [7, 8, 9, 13]] = 0.0

    with torch.no_grad():
        r0 = model.rollout_sequence(start_idx=0, **panel)
        r_no_oi = model.rollout_sequence(start_idx=0, **panel_no_oi)
        p_neg = dict(panel)
        p_neg['X_odd'] = -panel['X_odd']
        r_neg = model.rollout_sequence(start_idx=0, **p_neg)

    w = r0['weights']
    assert float((w - r_no_oi['weights']).abs().max().item()) == 0.0
    assert float((w + r_neg['weights']).abs().max().item()) == 0.0
    assert float(w.abs().max().item()) <= cfg.max_coin + 1e-6
    assert float(w.abs().sum(dim=-1).max().item()) <= cfg.max_gross + 1e-6
    assert float(w.sum(dim=-1).abs().max().item()) <= cfg.max_net + 1e-6


# ==============================================================================
# 10. Round 3: Flat-Funding Breadth Guard, Sign-Even Carry Loss, & 8-Step SHAC Convergence
# ==============================================================================

def test_effective_breadth_guard_throttles_two_coin_outlier_concentration() -> None:
    """Verify scale-down-only N_eff breadth guard throttles 2-coin flat-funding spikes with 0.00e+00 parity."""
    alive = torch.ones((1, 8), dtype=torch.float32)
    vol_ref = torch.full((1, 8), 0.015, dtype=torch.float32)
    # 6 coins clamped flat at 0.0, only 2 outlier coins carrying huge opposite scores (N_eff = 2.0 / 8 = 0.25 < 0.45)
    score_conc = torch.tensor([[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    # Balanced broad cross-section (N_eff = 8.0 / 8 = 1.0 >= 0.45 -> multiplier must be exactly 1.0!)
    score_broad = torch.tensor([[0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]], dtype=torch.float32)

    cfg_on = CarryBasisConfig.for_4h(enable_breadth_guard=True, min_eff_breadth_frac=0.45, breadth_scale_floor=0.50)
    cfg_off = CarryBasisConfig.for_4h(enable_breadth_guard=False)

    w_conc_on = risk_scale_carry_score_torch(score_conc, alive, vol_ref, cfg_on)
    w_conc_off = risk_scale_carry_score_torch(score_conc, alive, vol_ref, cfg_off)
    w_broad_on = risk_scale_carry_score_torch(score_broad, alive, vol_ref, cfg_on)
    w_broad_off = risk_scale_carry_score_torch(score_broad, alive, vol_ref, cfg_off)

    # 1. Scale-down-only: broad cross-section is untouched (0.00e+00 diff), concentrated pair is throttled!
    assert float((w_broad_on - w_broad_off).abs().max().item()) == 0.0
    assert float(w_conc_on.abs().sum().item()) < 0.65 * float(w_conc_off.abs().sum().item())

    # 2. Exact 0.00e+00 sign-odd & perm equivariance under breadth guard!
    w_conc_neg = risk_scale_carry_score_torch(-score_conc, alive, vol_ref, cfg_on)
    assert float((w_conc_on + w_conc_neg).abs().max().item()) == 0.0
    perm = torch.tensor([4, 0, 7, 2, 1, 6, 3, 5], dtype=torch.long)
    w_conc_p = risk_scale_carry_score_torch(score_conc[:, perm], alive[:, perm], vol_ref[:, perm], cfg_on)
    assert float((w_conc_p - w_conc_on[:, perm]).abs().max().item()) == 0.0


def test_carry_specialist_loss_sign_even_and_antihack_funding() -> None:
    """Verify compute_carry_specialist_loss_torch is bit-exact sign-even & enforces 1.0x negative funding."""
    panel = _make_synthetic_panel(T=32, N=8, freq='4h', seed=3401, with_dead_coin=False)
    model, cfg = _build_model('4h', 'canonical', rebalance_bars=2)
    with torch.no_grad():
        w = model.rollout_sequence(start_idx=0, **panel)['weights']

    rng = np.random.default_rng(3402)
    ret1 = torch.from_numpy(rng.normal(0.0, 0.01, size=(32, 8)).astype(np.float32))
    funding = torch.from_numpy(rng.normal(0.0, 0.0004, size=(32, 8)).astype(np.float32))
    lcfg = CarryLossConfig(funding_reward_mult=0.5)

    loss_pos, _ = compute_carry_specialist_loss_torch(w, ret1, funding, panel['vol_ref'], panel['alive'], cfg, lcfg)
    loss_neg, _ = compute_carry_specialist_loss_torch(-w, -ret1, -funding, panel['vol_ref'], panel['alive'], cfg, lcfg)
    assert float((loss_pos - loss_neg).abs().item()) == 0.0

    # R6.1 Anti-Hack: paying negative funding (w * f > 0) MUST worsen loss even if funding_reward_mult == 0.0!
    lcfg_zero = CarryLossConfig(funding_reward_mult=0.0)
    f_adverse = 0.002 * torch.sign(w)  # always paying funding!
    loss_no_f, _ = compute_carry_specialist_loss_torch(w, torch.zeros_like(ret1), torch.zeros_like(funding), panel['vol_ref'], panel['alive'], cfg, lcfg_zero)
    loss_pay_f, _ = compute_carry_specialist_loss_torch(w, torch.zeros_like(ret1), f_adverse, panel['vol_ref'], panel['alive'], cfg, lcfg_zero)
    assert float(loss_pay_f.item()) > float(loss_no_f.item())


def test_v18_head_synthetic_shac_convergence_preserves_zero_invariants() -> None:
    """8-step synthetic gradient update (T=48, N=8, <1s) lowers loss & preserves 0.00e+00 post-training invariants!"""
    panel = _make_synthetic_panel(T=48, N=8, freq='4h', seed=3403, with_dead_coin=False)
    cfg = CarryBasisConfig.for_4h(rebalance_bars=2, ste_smooth_mix=0.20)
    torch.manual_seed(31406)
    head = EquivariantCarryBasisV18Head(cfg, V18HeadConfig())
    opt = torch.optim.Adam(head.parameters(), lr=3e-2)
    lcfg = CarryLossConfig(to_budget_ann=60.0)

    # Construct synthetic carry-aligned next-bar returns + funding so optimal carry policy has positive edge
    f_sig = panel['X_odd'][:, :, 21]  # 7d funding proxy
    p_sig = panel['X_odd'][:, :, 28]  # 7d basis proxy
    ret1 = torch.zeros((48, 8), dtype=torch.float32)
    funding = torch.zeros((48, 8), dtype=torch.float32)
    ret1[1:] = -0.008 * p_sig[:-1] - 0.004 * f_sig[:-1]
    funding[1:] = 0.0005 * f_sig[:-1]

    head.train()
    losses = []
    for _ in range(8):
        opt.zero_grad()
        res = head.rollout_sequence(start_idx=0, **panel)
        loss, _ = compute_carry_specialist_loss_torch(
            res['weights'], ret1, funding, panel['vol_ref'], panel['alive'], cfg, lcfg
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    assert losses[-1] < losses[0], f'Expected synthetic training loss to improve: {losses[0]:.4f} -> {losses[-1]:.4f}'

    # Post-training invariant audit: MUST STILL be literal 0.00e+00 after optimizer updates!
    head.eval()
    with torch.no_grad():
        r_base = head.rollout_sequence(start_idx=0, **panel)
        p_neg = dict(panel)
        p_neg['X_odd'] = -panel['X_odd']
        r_neg = head.rollout_sequence(start_idx=0, **p_neg)

        perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.long)
        r_perm = head.rollout_sequence(start_idx=0, **_permute_panel(panel, perm))

        p_mom = {k: v.clone() for k, v in panel.items()}
        p_mom['X_odd'][:, :, list(SCHEMA_4H_FORBIDDEN_ODD_IDX)] = float('nan')
        p_mom['X_even'][:, :, list(SCHEMA_4H_FORBIDDEN_EVEN_IDX)] = float('inf')
        r_mom = head.rollout_sequence(start_idx=0, **p_mom)

    w = r_base['weights']
    assert float((w + r_neg['weights']).abs().max().item()) == 0.0
    assert float((r_perm['weights'] - w[:, perm]).abs().max().item()) == 0.0
    assert float((w - r_mom['weights']).abs().max().item()) == 0.0
    assert float(w.sum(dim=-1).abs().max().item()) <= cfg.max_net + 1e-6


# ==============================================================================
# 11. Round 4: MTF 4h/1h Carry Fusion, Chunked Rank Parity, & 1-Call Probe Self-Audit
# ==============================================================================

def test_mtf_4h_1h_carry_fusion_invariants_and_inversion_handoff() -> None:
    """Verify fuse_4h_1h_carry_scores_safe shifts smoothly toward 1h on inversion with 0.00e+00 odd/perm."""
    alive = torch.ones((1, 8), dtype=torch.float32)
    s_4h = torch.tensor([[1.0, 0.8, 0.5, 0.2, -0.2, -0.5, -0.8, -1.0]], dtype=torch.float32)
    s_1h = -s_4h  # 1h flipped opposite to lagging 4h!

    f_calm, sc_calm = fuse_4h_1h_carry_scores_safe(s_4h, s_1h, torch.zeros((1, 8)), alive)
    f_inv, sc_inv = fuse_4h_1h_carry_scores_safe(s_4h, s_1h, torch.full((1, 8), 0.90), alive)

    # In calm regime: 4h dominates (same sign as s_4h, scale_mult == 1.0)
    assert float((f_calm[0, 0] * s_4h[0, 0]).item()) > 0.0
    assert float(sc_calm.min().item()) == 1.0
    # In intraday inversion: shifts toward 1h (opposite sign to lagging 4h) AND scales down strictly <= 1.0!
    assert float((f_inv[0, 0] * s_1h[0, 0]).item()) > 0.0
    assert float(sc_inv.max().item()) < 0.95

    # Exact 0.00e+00 sign-odd & perm equivariance
    f_neg, sc_neg = fuse_4h_1h_carry_scores_safe(-s_4h, -s_1h, torch.full((1, 8), 0.90), alive)
    assert float((f_inv + f_neg).abs().max().item()) == 0.0
    assert float((sc_inv - sc_neg).abs().max().item()) == 0.0
    perm = torch.tensor([6, 1, 7, 3, 0, 5, 2, 4], dtype=torch.long)
    f_p, _ = fuse_4h_1h_carry_scores_safe(s_4h[:, perm], s_1h[:, perm], torch.full((1, 8), 0.90), alive[:, perm])
    assert float((f_p - f_inv[:, perm]).abs().max().item()) == 0.0


def test_chunked_odd_rank_exact_zero_parity() -> None:
    """Verify chunked `exact_odd_rank_cs` matches unchunked bit-exact 0.00e+00."""
    rng = np.random.default_rng(4401)
    x = torch.from_numpy(rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float32))
    x[:, 2] = x[:, 1]  # exact tie
    af = torch.ones((64, 8), dtype=torch.float32)
    af[10:20, 7] = 0.0
    r_full = exact_odd_rank_cs(x, af, chunk_rows=1024)
    r_cat = torch.cat([exact_odd_rank_cs(x[s : s + 13], af[s : s + 13]) for s in range(0, 64, 13)], dim=0)
    assert float((r_full - r_cat).abs().max().item()) == 0.0


@pytest.mark.parametrize('freq,kind', [('1h', 'v18_head'), ('4h', 'canonical')])
def test_one_call_probe_carry_basis_invariants(freq: str, kind: str) -> None:
    rep = probe_carry_basis_invariants(freq=freq, model_kind=kind, T=32, N=8)
    assert rep['all_pass'], rep
    assert rep['sign_odd_err'] == 0.0
    assert rep['perm_err'] == 0.0
    assert rep['prefix_caus_err'] == 0.0
    assert rep['streaming_parity_err'] == 0.0
    assert rep['momentum_nan_leak_err'] == 0.0
    assert rep['race_hr7_to'] == 0.0



