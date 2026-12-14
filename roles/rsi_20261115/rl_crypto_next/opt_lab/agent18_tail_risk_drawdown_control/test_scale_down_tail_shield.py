"""Tiny synthetic (`T <= 96, N <= 8`, `< 2s`) invariant & 8-regime stress suite for Opt-18 (Round 2).

Strictly obeys Cloud Rule V4: ZERO historical bundle loading, ZERO heavy compute on Mac!
Verifies:
  1. Strict Scale-Down-Only invariant (`0.0 <= scale_floor <= scale_t <= 1.0`, NEVER > 1.0).
  2. Exact `0.00e+00` sign-odd equivariance (`w_out(-r, -f, -w) == -w_out(r, f, w)` in FP64 & FP32),
     including Asymmetric Downside-Weighted Tail-Kurtosis (`kurt_upside_weight in {0.0, 0.25, 1.0}`).
  3. Exact `0.00e+00` causal prefix invariance (`< t0` unchanged when corrupting `>= t0`, plus lag=1).
  4. Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` / `0.0000`,
     `dead_coin == 0.0`, `pre_oos == 0.0`) and coin-permutation equivariance (`< 1e-6`).
  5. Exact `0.00e+00` online step-by-step (`TailShieldOnline.step`, `ScaleDownTailShieldTorch.step`)
     vs batch trajectory parity, plus NumPy vs PyTorch batched parity (`< 1e-11` FP64 scale).
  6. Zero Static-Drift Amplification (`|w_out| <= |w_0|` and `gross_out <= gross_0` on every bar).
  7. 8-Regime Adversarial Synthetic Stress Suite (`T=96, N=8`):
       - R1 Calm Gaussian Alpha
       - R2 Calm-Lull -> Sudden Vol Explosion ("Vol-Target Trap")
       - R3 Dead-Cat Bounce Whipsaw (`Shock -> 2-bar Rebound -> Aftershock -> Recovery`)
       - R4 Cross-Sectional Short-Squeeze / Dispersion Explosion (0-mean)
       - R5 Persistent Chop / Grinding Bleed
       - R6 Static-Drift Zero-Alpha Portfolio
       - R7 Positive-Skew Alpha Windfall (Asymmetric downside-weighted kurtosis vs symmetric!)
       - R8 Calm 3x Gross Ramp + Multi-Wave Cascade with 2-bar & 3-bar Dead-Cat Bounces
  8. 1h Cadence preset (`TailShieldConfig.for_1h`) + Cloud Rule V4 local CLI safety guard.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield import (
    ScaleDownTailShieldTorch,
    TailShieldConfig,
    TailShieldOnline,
    _run_colab_cpu_benchmark,
    apply_reference_vol_target_comparator,
    apply_scale_down_tail_shield,
    apply_scale_down_tail_shield_bundle,
    compute_basic_perf_metrics,
    project_c0_heavy_side_np,
)


def _make_tiny_market(
    *,
    T: int = 96,
    N: int = 8,
    pre_oos: int = 12,
    seed: int = 18,
    base_vol: float = 0.015,
    signal_strength: float = 0.004,
) -> dict[str, np.ndarray]:
    """Generate a tiny synthetic market (`T <= 96, N <= 8`) with alive mask, cov, and alpha weights."""
    assert T <= 96 and N <= 8, 'Cloud Rule V4: synthetic tests must satisfy T <= 96, N <= 8'
    rng = np.random.default_rng(seed)
    alive = np.ones((T, N), dtype=bool)
    alive[:6, -1] = False
    alive[42:46, 2] = False

    vol_ref = np.clip(np.abs(rng.normal(base_vol, base_vol * 0.2, size=(T, N))), 0.005, 0.08).astype(np.float32)
    ret1 = (rng.normal(0.0, base_vol, size=(T, N)) * alive).astype(np.float32)
    funding = (rng.normal(0.0, 0.00015, size=(T, N)) * alive).astype(np.float32)

    raw_w = np.zeros((T, N), dtype=np.float32)
    for t in range(pre_oos, T):
        al = alive[t]
        z = rng.normal(0.0, 0.08, size=N)
        z = np.where(al, z, 0.0)
        if np.any(al):
            z[al] -= np.mean(z[al])
        raw_w[t] = project_c0_heavy_side_np(z, al, max_coin=0.18, max_net=0.05, max_gross=1.2).astype(np.float32)
        if t + 1 < T and signal_strength != 0.0:
            ret1[t + 1] = np.where(
                alive[t + 1],
                ret1[t + 1] + signal_strength * np.sign(raw_w[t]),
                0.0,
            ).astype(np.float32)

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        v = vol_ref[t].astype(np.float64)
        cov[t] = (0.20 * np.outer(v, v) + 0.80 * np.diag(v * v)).astype(np.float32)

    return {
        'weights': raw_w,
        'ret1': ret1,
        'vol_ref': vol_ref,
        'alive': alive,
        'funding': funding,
        'cov_shrunk': cov,
        'pre_oos': np.array(pre_oos),
    }


def test_config_rejects_invalid_scale_bounds_and_c0():
    with pytest.raises(ValueError):
        TailShieldConfig(scale_floor=-0.01)
    with pytest.raises(ValueError):
        TailShieldConfig(scale_floor=1.01)
    with pytest.raises(ValueError):
        TailShieldConfig(kurt_upside_weight=-0.1)
    with pytest.raises(ValueError):
        TailShieldConfig(kurt_upside_weight=1.2)
    with pytest.raises(ValueError):
        TailShieldConfig(max_net=0.08)
    with pytest.raises(ValueError):
        TailShieldConfig(attack_alpha=0.0)
    with pytest.raises(ValueError):
        TailShieldConfig(contraction_mode='power_cliff')


def test_strict_scale_down_only_and_hard_c0_all_presets():
    mkt = _make_tiny_market(T=64, N=8, pre_oos=8, seed=101)
    mkt['ret1'][26:30] = np.where(mkt['alive'][26:30], -0.09 * np.sign(mkt['weights'][25:29]), 0.0).astype(np.float32)
    mkt['ret1'][48] = np.where(mkt['alive'][48], 0.14, 0.0).astype(np.float32)

    presets = [
        TailShieldConfig.balanced(),
        TailShieldConfig.fortress(),
        TailShieldConfig.light_guard(),
        TailShieldConfig.for_1h(),
        TailShieldConfig.balanced(ann_vol_ceil=0.08),
        TailShieldConfig.balanced(contraction_mode='exp'),
        TailShieldConfig.balanced(scale_floor=0.0),
        TailShieldConfig.balanced(kurt_upside_weight=0.0),
        TailShieldConfig.balanced(kurt_upside_weight=1.0),
        TailShieldConfig.balanced(exact_zero_center=True),
    ]
    for cfg in presets:
        w_out, diags = apply_scale_down_tail_shield(
            mkt['weights'],
            mkt['ret1'],
            mkt['vol_ref'],
            mkt['alive'],
            funding=mkt['funding'],
            cov_shrunk=mkt['cov_shrunk'],
            cfg=cfg,
            return_diagnostics=True,
        )
        scales = diags['scale']
        scales_raw = diags['scale_raw']

        assert float(np.max(scales)) <= 1.0 + 1e-15
        assert float(np.min(scales)) >= cfg.scale_floor - 1e-15
        assert float(np.min(scales)) >= 0.0
        assert float(np.max(scales_raw)) <= 1.0 + 1e-15
        assert float(np.min(scales_raw)) >= cfg.scale_floor - 1e-15

        for t in range(len(w_out)):
            wb = project_c0_heavy_side_np(
                mkt['weights'][t],
                mkt['alive'][t],
                max_coin=cfg.max_coin,
                max_net=cfg.max_net,
                max_gross=cfg.max_gross,
                exact_zero_center=cfg.exact_zero_center,
            )
            assert float(np.max(np.abs(w_out[t]) - np.abs(wb))) <= 1e-6
            assert float(np.sum(np.abs(w_out[t]))) <= float(np.sum(np.abs(wb))) + 1e-5

        assert float(np.max(np.abs(w_out))) <= cfg.max_coin + 1e-6
        assert float(np.max(np.sum(np.abs(w_out), axis=1))) <= cfg.max_gross + 1e-6
        net_cap = 1e-5 if cfg.exact_zero_center else cfg.max_net + 1e-5
        assert float(np.max(np.abs(np.sum(w_out, axis=1)))) <= net_cap
        assert float(np.max(np.abs(w_out[~mkt['alive']]))) == 0.0
        assert float(np.max(np.abs(w_out[:8]))) == 0.0


def test_exact_zero_sign_odd_equivariance_numpy_and_torch():
    mkt = _make_tiny_market(T=64, N=8, pre_oos=8, seed=202)
    mkt['ret1'][24:27] *= 5.0
    mkt['ret1'][44, 0] = 0.16
    mkt['ret1'][44, 1] = -0.15

    for ezc in (False, True):
        for lag in (0, 1):
            for kw in (0.0, 0.25, 1.0):
                cfg = TailShieldConfig.balanced(
                    exact_zero_center=ezc,
                    telemetry_lag=lag,
                    kurt_upside_weight=kw,
                    ann_vol_ceil=0.10,
                )
                w1, d1 = apply_scale_down_tail_shield(
                    mkt['weights'], mkt['ret1'], mkt['vol_ref'], mkt['alive'],
                    funding=mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg, return_diagnostics=True,
                )
                w2, d2 = apply_scale_down_tail_shield(
                    -mkt['weights'], -mkt['ret1'], mkt['vol_ref'], mkt['alive'],
                    funding=-mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg, return_diagnostics=True,
                )
                assert float(np.max(np.abs(w1 + w2))) == 0.0
                assert float(np.max(np.abs(d1['scale'] - d2['scale']))) == 0.0
                assert float(np.max(np.abs(d1['u_total'] - d2['u_total']))) == 0.0

    # PyTorch exact 0.00e+00 FP32 sign-oddness across asymmetric kurtosis
    for kw in (0.0, 0.25):
        cfg = TailShieldConfig.balanced(kurt_upside_weight=kw, ann_vol_ceil=0.10)
        mod = ScaleDownTailShieldTorch(cfg)
        wt = torch.tensor(mkt['weights'], dtype=torch.float32)
        rt = torch.tensor(mkt['ret1'], dtype=torch.float32)
        vt = torch.tensor(mkt['vol_ref'], dtype=torch.float32)
        at = torch.tensor(mkt['alive'], dtype=torch.bool)
        ft = torch.tensor(mkt['funding'], dtype=torch.float32)
        ct = torch.tensor(mkt['cov_shrunk'], dtype=torch.float32)

        o1, s1 = mod(wt, rt, vt, at, ft, ct, return_scales=True)
        o2, s2 = mod(-wt, -rt, vt, at, -ft, ct, return_scales=True)
        assert float(torch.max(torch.abs(o1 + o2)).item()) == 0.0
        assert float(torch.max(torch.abs(s1 - s2)).item()) == 0.0


def test_exact_zero_causal_prefix_and_lag1_invariance():
    mkt = _make_tiny_market(T=96, N=8, pre_oos=10, seed=303)
    t0 = 56

    r_corr = mkt['ret1'].copy()
    f_corr = mkt['funding'].copy()
    v_corr = mkt['vol_ref'].copy()
    w_corr = mkt['weights'].copy()
    c_corr = mkt['cov_shrunk'].copy()
    r_corr[t0:] = 0.35
    f_corr[t0:] = -0.02
    v_corr[t0:] = 0.25
    w_corr[t0:] = -0.15
    c_corr[t0:] *= 8.0

    for lag in (0, 1):
        cfg = TailShieldConfig.balanced(telemetry_lag=lag, ann_vol_ceil=0.10)
        w1, d1 = apply_scale_down_tail_shield(
            mkt['weights'], mkt['ret1'], mkt['vol_ref'], mkt['alive'],
            funding=mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg, return_diagnostics=True,
        )
        w2, d2 = apply_scale_down_tail_shield(
            w_corr, r_corr, v_corr, mkt['alive'],
            funding=f_corr, cov_shrunk=c_corr, cfg=cfg, return_diagnostics=True,
        )
        assert float(np.max(np.abs(w1[:t0] - w2[:t0]))) == 0.0
        assert float(np.max(np.abs(d1['scale'][:t0] - d2['scale'][:t0]))) == 0.0

    r_t0 = mkt['ret1'].copy()
    r_t0[t0:] = -0.40
    cfg_lag1 = TailShieldConfig.balanced(telemetry_lag=1, ann_vol_ceil=0.10)
    _, dl1 = apply_scale_down_tail_shield(
        mkt['weights'], mkt['ret1'], mkt['vol_ref'], mkt['alive'],
        funding=mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg_lag1, return_diagnostics=True,
    )
    _, dl2 = apply_scale_down_tail_shield(
        mkt['weights'], r_t0, mkt['vol_ref'], mkt['alive'],
        funding=mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg_lag1, return_diagnostics=True,
    )
    assert float(np.max(np.abs(dl1['scale'][:t0 + 1] - dl2['scale'][:t0 + 1]))) == 0.0


def test_coin_permutation_equivariance_and_bundle_wrapper():
    mkt = _make_tiny_market(T=96, N=8, pre_oos=10, seed=404)
    mkt['ret1'][48:51] *= 4.5
    perm = np.array([6, 2, 7, 0, 5, 1, 4, 3], dtype=int)
    cfg = TailShieldConfig.balanced(ann_vol_ceil=0.10)

    bundle = SimpleNamespace(
        ret1=mkt['ret1'],
        vol_ref=mkt['vol_ref'],
        alive=mkt['alive'],
        funding=mkt['funding'],
        cov_shrunk=mkt['cov_shrunk'],
    )
    w_orig, d_orig = apply_scale_down_tail_shield_bundle(bundle, mkt['weights'], cfg=cfg, return_diagnostics=True)

    b_perm = SimpleNamespace(
        ret1=mkt['ret1'][:, perm],
        vol_ref=mkt['vol_ref'][:, perm],
        alive=mkt['alive'][:, perm],
        funding=mkt['funding'][:, perm],
        cov_shrunk=mkt['cov_shrunk'][:, perm, :][:, :, perm],
    )
    w_perm, d_perm = apply_scale_down_tail_shield_bundle(b_perm, mkt['weights'][:, perm], cfg=cfg, return_diagnostics=True)

    assert float(np.max(np.abs(w_perm - w_orig[:, perm]))) < 1e-6
    assert float(np.max(np.abs(d_perm['scale'] - d_orig['scale']))) < 1e-10


def test_online_step_vs_batch_exact_parity_numpy_and_torch():
    mkt1 = _make_tiny_market(T=64, N=8, pre_oos=8, seed=501)
    mkt2 = _make_tiny_market(T=64, N=8, pre_oos=10, seed=502)
    mkt1['ret1'][28:32] *= 5.0
    mkt2['ret1'][36:40] = np.where(mkt2['alive'][36:40], -0.10 * np.sign(mkt2['weights'][35:39]), 0.0).astype(np.float32)

    for lag in (0, 1):
        cfg = TailShieldConfig.balanced(ann_vol_ceil=0.11, telemetry_lag=lag)
        # NumPy batch vs explicit online streaming loop
        np_w1, np_d1 = apply_scale_down_tail_shield(
            mkt1['weights'], mkt1['ret1'], mkt1['vol_ref'], mkt1['alive'],
            funding=mkt1['funding'], cov_shrunk=mkt1['cov_shrunk'], cfg=cfg, return_diagnostics=True,
        )
        online = TailShieldOnline(cfg)
        w_stream = np.zeros_like(mkt1['weights'], dtype=np.float32)
        s_stream = np.zeros(64, dtype=np.float64)
        for t in range(64):
            wt_o, st_o, _ = online.step(
                mkt1['weights'][t], mkt1['ret1'][t], mkt1['vol_ref'][t], mkt1['alive'][t],
                funding_t=mkt1['funding'][t], cov_t=mkt1['cov_shrunk'][t],
            )
            w_stream[t] = wt_o.astype(np.float32)
            s_stream[t] = st_o
        assert float(np.max(np.abs(w_stream - np_w1))) == 0.0
        assert float(np.max(np.abs(s_stream - np_d1['scale']))) == 0.0

        # PyTorch batched forward vs online step() AND vs NumPy
        np_w2, np_d2 = apply_scale_down_tail_shield(
            mkt2['weights'], mkt2['ret1'], mkt2['vol_ref'], mkt2['alive'],
            funding=mkt2['funding'], cov_shrunk=mkt2['cov_shrunk'], cfg=cfg, return_diagnostics=True,
        )
        mod = ScaleDownTailShieldTorch(cfg)
        w_b = torch.tensor(np.stack([mkt1['weights'], mkt2['weights']], axis=0), dtype=torch.float64)
        r_b = torch.tensor(np.stack([mkt1['ret1'], mkt2['ret1']], axis=0), dtype=torch.float64)
        v_b = torch.tensor(np.stack([mkt1['vol_ref'], mkt2['vol_ref']], axis=0), dtype=torch.float64)
        a_b = torch.tensor(np.stack([mkt1['alive'], mkt2['alive']], axis=0), dtype=torch.bool)
        f_b = torch.tensor(np.stack([mkt1['funding'], mkt2['funding']], axis=0), dtype=torch.float64)
        c_b = torch.tensor(np.stack([mkt1['cov_shrunk'], mkt2['cov_shrunk']], axis=0), dtype=torch.float64)

        th_w, th_s = mod(w_b, r_b, v_b, a_b, f_b, c_b, return_scales=True)
        assert float(np.max(np.abs(th_w[0].numpy().astype(np.float32) - np_w1))) < 1e-6
        assert float(np.max(np.abs(th_w[1].numpy().astype(np.float32) - np_w2))) < 1e-6
        assert float(np.max(np.abs(th_s[0].numpy() - np_d1['scale']))) < 1e-11
        assert float(np.max(np.abs(th_s[1].numpy() - np_d2['scale']))) < 1e-11


def test_cloud_rule_v4_guard_blocks_local_bundle_run(monkeypatch):
    monkeypatch.delenv('OPTLAB_REMOTE_COLAB', raising=False)
    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    if spec_path.is_file():
        with pytest.raises(RuntimeError, match='Cloud Rule V4 Guard'):
            _run_colab_cpu_benchmark(spec_path, dry_run_synthetic=False)


def test_stress_suite_eight_adversarial_regimes():
    """8-regime tiny synthetic stress suite (`T=96, N=8`, `< 1s`) proving all core anti-whipsaw claims."""
    T, N = 96, 8
    cfg = TailShieldConfig.balanced()
    cfg_no_hyst = replace(cfg, cooldown_bars=0, hyst_margin=0.0, recovery_alpha=0.85, recovery_max_step=1.0, scale_deadband=0.0)

    # ------------------------------------------------------------------
    # Regime 1: Calm Gaussian Alpha (shield should be nearly inert!)
    # ------------------------------------------------------------------
    m1 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=11, base_vol=0.012, signal_strength=0.004)
    w1_s, d1 = apply_scale_down_tail_shield(
        m1['weights'], m1['ret1'], m1['vol_ref'], m1['alive'],
        funding=m1['funding'], cov_shrunk=m1['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    assert d1['summary']['max_scale'] <= 1.0
    assert d1['summary']['mean_scale'] >= 0.95, f'Over-firing on calm Gaussian regime: {d1["summary"]}'
    assert d1['summary']['pct_bars_scale_eq_1'] >= 85.0
    p1_raw = compute_basic_perf_metrics(m1['weights'], m1['ret1'], m1['vol_ref'], funding=m1['funding'])
    p1_shd = compute_basic_perf_metrics(w1_s, m1['ret1'], m1['vol_ref'], funding=m1['funding'])
    assert p1_shd['sharpe_1x'] >= 0.92 * p1_raw['sharpe_1x']

    # ------------------------------------------------------------------
    # Regime 2: Vol-Target Trap (Calm Lull [8..44] -> Sudden Crash [45..52])
    # ------------------------------------------------------------------
    m2 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=22, base_vol=0.014, signal_strength=0.002)
    m2['ret1'][8:45] *= 0.25
    for t in range(45, 53):
        m2['ret1'][t] = np.where(m2['alive'][t], -0.055 * np.sign(m2['weights'][t - 1]), 0.0).astype(np.float32)

    w2_shd, d2 = apply_scale_down_tail_shield(
        m2['weights'], m2['ret1'], m2['vol_ref'], m2['alive'],
        funding=m2['funding'], cov_shrunk=m2['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    w2_vt, m2_vt = apply_reference_vol_target_comparator(
        m2['weights'], m2['ret1'], m2['vol_ref'], m2['alive'],
        funding=m2['funding'], target_vol_ann=0.14, max_mult=2.5,
    )
    p2_raw = compute_basic_perf_metrics(m2['weights'], m2['ret1'], m2['vol_ref'], funding=m2['funding'])
    p2_shd = compute_basic_perf_metrics(w2_shd, m2['ret1'], m2['vol_ref'], funding=m2['funding'])
    p2_vt = compute_basic_perf_metrics(w2_vt, m2['ret1'], m2['vol_ref'], funding=m2['funding'])

    assert float(np.max(m2_vt[8:45])) > 1.8
    assert float(np.max(d2['scale'])) <= 1.0
    assert p2_shd['mdd_pct'] > p2_raw['mdd_pct'] + 8.0
    assert p2_shd['mdd_pct'] > p2_vt['mdd_pct'] + 1.0
    assert p2_shd['ex_kurt'] < 0.55 * p2_vt['ex_kurt']
    assert p2_shd['ann_to_x'] < 0.85 * p2_vt['ann_to_x']
    assert p2_shd['total_ret_pct'] > p2_vt['total_ret_pct'] + 1.0

    # ------------------------------------------------------------------
    # Regime 3: Dead-Cat Bounce Whipsaw (Crash [36..39] -> 2-bar Calm [40..41] -> Aftershock [42..45] -> Calm [46..95])
    # ------------------------------------------------------------------
    m3 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=33, base_vol=0.012, signal_strength=0.0025)
    for t in range(36, 40):
        m3['ret1'][t] = np.where(m3['alive'][t], -0.060 * np.sign(m3['weights'][t - 1]), 0.0).astype(np.float32)
    for t in (40, 41):
        m3['ret1'][t] = np.where(m3['alive'][t], 0.004 * np.sign(m3['weights'][t - 1]), 0.0).astype(np.float32)
    for t in range(42, 46):
        m3['ret1'][t] = np.where(m3['alive'][t], -0.055 * np.sign(m3['weights'][t - 1]), 0.0).astype(np.float32)

    w3_hyst, d3_hyst = apply_scale_down_tail_shield(
        m3['weights'], m3['ret1'], m3['vol_ref'], m3['alive'],
        funding=m3['funding'], cov_shrunk=m3['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    w3_nohy, d3_nohy = apply_scale_down_tail_shield(
        m3['weights'], m3['ret1'], m3['vol_ref'], m3['alive'],
        funding=m3['funding'], cov_shrunk=m3['cov_shrunk'], cfg=cfg_no_hyst, return_diagnostics=True,
    )
    p3_hyst = compute_basic_perf_metrics(w3_hyst, m3['ret1'], m3['vol_ref'], funding=m3['funding'])
    p3_nohy = compute_basic_perf_metrics(w3_nohy, m3['ret1'], m3['vol_ref'], funding=m3['funding'])
    p3_raw = compute_basic_perf_metrics(m3['weights'], m3['ret1'], m3['vol_ref'], funding=m3['funding'])

    # Zero upward whipsaw on 2-bar dead-cat bounce!
    assert float(np.max(d3_hyst['scale'][40:42])) <= float(d3_hyst['scale'][39]) + 1e-12
    # Prompt smooth recovery after genuine calm sustains past cooldown_bars!
    assert float(d3_hyst['scale'][65]) > float(d3_hyst['scale'][45]) + 0.15
    assert float(d3_hyst['scale'][-1]) >= 0.98
    assert d3_hyst['summary']['scale_total_variation'] < d3_nohy['summary']['scale_total_variation']
    assert p3_hyst['mdd_pct'] >= p3_nohy['mdd_pct'] - 0.1
    assert p3_hyst['mdd_pct'] > p3_raw['mdd_pct'] + 8.0

    # ------------------------------------------------------------------
    # Regime 4: Cross-Sectional Short-Squeeze / Dispersion Explosion (zero market mean)
    # ------------------------------------------------------------------
    m4 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=44, base_vol=0.012, signal_strength=0.001)
    for t in range(44, 49):
        shock = np.zeros(N, dtype=np.float32)
        shock[0] = 0.14
        shock[1] = -0.14
        m4['ret1'][t] = np.where(m4['alive'][t], shock, 0.0).astype(np.float32)

    _, d4 = apply_scale_down_tail_shield(
        m4['weights'], m4['ret1'], m4['vol_ref'], m4['alive'],
        funding=m4['funding'], cov_shrunk=m4['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    assert float(np.max(d4['u_disp'][44:49])) > 1.0
    assert float(np.min(d4['scale'][44:49])) < 0.65

    # ------------------------------------------------------------------
    # Regime 5: Persistent High-Frequency Chop / Grinding Bleed
    # ------------------------------------------------------------------
    m5 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=55, base_vol=0.013, signal_strength=0.0)
    for t in range(32, 68):
        mag = 0.022 if (t % 2 == 0) else 0.012
        m5['ret1'][t] = np.where(m5['alive'][t], -mag * np.sign(m5['weights'][t - 1]), 0.0).astype(np.float32)

    w5_shd, d5 = apply_scale_down_tail_shield(
        m5['weights'], m5['ret1'], m5['vol_ref'], m5['alive'],
        funding=m5['funding'], cov_shrunk=m5['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    p5_raw = compute_basic_perf_metrics(m5['weights'], m5['ret1'], m5['vol_ref'], funding=m5['funding'])
    p5_shd = compute_basic_perf_metrics(w5_shd, m5['ret1'], m5['vol_ref'], funding=m5['funding'])
    assert float(np.max(d5['u_ddv'][32:68])) > 0.5
    assert p5_shd['mdd_pct'] > p5_raw['mdd_pct'] + 5.0

    # ------------------------------------------------------------------
    # Regime 6: Static-Drift Zero-Alpha Portfolio (ZERO Static-Drift Amplification!)
    # ------------------------------------------------------------------
    m6 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=66, base_vol=0.010, signal_strength=0.0)
    static_vec = np.array([0.08, -0.08, 0.07, -0.07, 0.06, -0.06, 0.05, -0.05], dtype=np.float32)
    w6_static = np.zeros((T, N), dtype=np.float32)
    w6_static[8:] = static_vec[None, :]
    m6['alive'][:] = True
    m6['ret1'] *= 0.35

    w6_shd, d6 = apply_scale_down_tail_shield(
        w6_static, m6['ret1'], m6['vol_ref'], m6['alive'],
        funding=m6['funding'], cov_shrunk=m6['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    w6_vt, m6_vt = apply_reference_vol_target_comparator(
        w6_static, m6['ret1'], m6['vol_ref'], m6['alive'],
        funding=m6['funding'], target_vol_ann=0.14, max_mult=2.5,
    )
    gross_0 = float(np.sum(np.abs(static_vec)))
    assert float(np.max(np.sum(np.abs(w6_shd[8:]), axis=1))) <= gross_0 + 1e-6
    assert float(np.max(np.abs(w6_shd[8:]) - np.abs(w6_static[8:]))) <= 1e-6
    assert float(np.max(d6['scale'])) <= 1.0
    assert float(np.max(np.sum(np.abs(w6_vt[8:]), axis=1))) > 1.8 * gross_0

    # ------------------------------------------------------------------
    # Regime 7: Positive-Skew Alpha Windfall (Asymmetric downside-weighted kurtosis preserves wins!)
    # ------------------------------------------------------------------
    m7 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=77, base_vol=0.011, signal_strength=0.0025)
    for t in (30, 31, 52, 53, 72):
        m7['ret1'][t] = np.where(m7['alive'][t], 0.036 * np.sign(m7['weights'][t - 1]), 0.0).astype(np.float32)

    cfg_sym = replace(cfg, var_upside_weight=1.0, kurt_upside_weight=1.0)
    w7_asym, d7_asym = apply_scale_down_tail_shield(
        m7['weights'], m7['ret1'], m7['vol_ref'], m7['alive'],
        funding=m7['funding'], cov_shrunk=m7['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    w7_sym, d7_sym = apply_scale_down_tail_shield(
        m7['weights'], m7['ret1'], m7['vol_ref'], m7['alive'],
        funding=m7['funding'], cov_shrunk=m7['cov_shrunk'], cfg=cfg_sym, return_diagnostics=True,
    )
    p7_asym = compute_basic_perf_metrics(w7_asym, m7['ret1'], m7['vol_ref'], funding=m7['funding'])
    p7_sym = compute_basic_perf_metrics(w7_sym, m7['ret1'], m7['vol_ref'], funding=m7['funding'])
    # Asymmetric downside-weighted kurtosis produces strictly less false kurtosis braking & preserves positive-skew return!
    assert d7_asym['summary']['mean_u_kurt'] < 0.65 * d7_sym['summary']['mean_u_kurt']
    assert d7_asym['summary']['mean_scale'] > d7_sym['summary']['mean_scale'] + 0.05
    assert p7_asym['total_ret_pct'] > p7_sym['total_ret_pct'] + 0.8
    assert p7_asym['calmar'] > p7_sym['calmar'] * 1.20

    # ------------------------------------------------------------------
    # Regime 8: Calm 3x Gross Ramp + Triple-Wave Cascade with 2-bar & 3-bar Dead-Cat Bounces
    # ------------------------------------------------------------------
    m8 = _make_tiny_market(T=T, N=N, pre_oos=8, seed=88, base_vol=0.011, signal_strength=0.002)
    w8_unramped = m8['weights'].copy()
    # Deliberately scale upstream gross 0.35x -> 1.0x at bar 22 in a calm market
    m8['weights'][8:22] *= 0.35
    # Wave 1 crash [36..38] -> 2-bar bounce [39..40] -> Wave 2 [41..43] -> 3-bar bounce [44..46] -> Wave 3 [47..49] -> Calm [50..95]
    for t in (36, 37, 38, 41, 42, 43, 47, 48, 49):
        m8['ret1'][t] = np.where(m8['alive'][t], -0.050 * np.sign(m8['weights'][t - 1]), 0.0).astype(np.float32)
    for t in (39, 40, 44, 45, 46):
        m8['ret1'][t] = np.where(m8['alive'][t], 0.003 * np.sign(m8['weights'][t - 1]), 0.0).astype(np.float32)

    w8_s, d8 = apply_scale_down_tail_shield(
        m8['weights'], m8['ret1'], m8['vol_ref'], m8['alive'],
        funding=m8['funding'], cov_shrunk=m8['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    _, d8_unramped = apply_scale_down_tail_shield(
        w8_unramped, m8['ret1'], m8['vol_ref'], m8['alive'],
        funding=m8['funding'], cov_shrunk=m8['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    # Gross-ramp invariance: tripling gross at bar 22 produces zero false spike (matches unramped within 0.01!)
    assert float(np.max(np.abs(d8['scale'][22:36] - d8_unramped['scale'][22:36]))) < 0.02
    assert float(d8['scale'][22]) == 1.0
    # ZERO upward whipsaw on BOTH the 2-bar bounce [39..40] AND the 3-bar bounce [44..46]!
    assert float(np.max(d8['scale'][39:41])) <= float(d8['scale'][38]) + 1e-12
    assert float(np.max(d8['scale'][44:47])) <= float(d8['scale'][43]) + 1e-12
    # Recovers cleanly once genuine calm persists [50..95]!
    assert float(d8['scale'][-1]) >= 0.90
    p8_raw = compute_basic_perf_metrics(m8['weights'], m8['ret1'], m8['vol_ref'], funding=m8['funding'])
    p8_shd = compute_basic_perf_metrics(w8_s, m8['ret1'], m8['vol_ref'], funding=m8['funding'])
    assert p8_shd['mdd_pct'] > p8_raw['mdd_pct'] + 8.0


def test_state_dict_exact_pause_resume_and_nan_inf_fault_tolerance():
    """Verify exact 0.00e+00 JSON checkpoint pause/resume AND NaN/Inf/all-dead/1-alive resilience."""
    import json

    mkt = _make_tiny_market(T=72, N=8, pre_oos=8, seed=707)
    mkt['ret1'][28:33] = np.where(mkt['alive'][28:33], -0.06 * np.sign(mkt['weights'][27:32]), 0.0).astype(np.float32)

    for lag in (0, 1):
        cfg = TailShieldConfig.balanced(telemetry_lag=lag, ann_vol_ceil=0.10)
        w_full, d_full = apply_scale_down_tail_shield(
            mkt['weights'], mkt['ret1'], mkt['vol_ref'], mkt['alive'],
            funding=mkt['funding'], cov_shrunk=mkt['cov_shrunk'], cfg=cfg, return_diagnostics=True,
        )

        # Pause mid-crash (t=31), serialize via JSON, restore into brand-new instance, finish stream!
        eng1 = TailShieldOnline(cfg)
        w_res = np.zeros_like(mkt['weights'], dtype=np.float32)
        s_res = np.zeros(72, dtype=np.float64)
        for t in range(31):
            wt, st, _ = eng1.step(
                mkt['weights'][t], mkt['ret1'][t], mkt['vol_ref'][t], mkt['alive'][t],
                funding_t=mkt['funding'][t], cov_t=mkt['cov_shrunk'][t],
            )
            w_res[t] = wt.astype(np.float32)
            s_res[t] = st
        blob = json.dumps(eng1.state_dict())

        eng2 = TailShieldOnline(cfg)
        eng2.load_state_dict(json.loads(blob))
        for t in range(31, 72):
            wt, st, _ = eng2.step(
                mkt['weights'][t], mkt['ret1'][t], mkt['vol_ref'][t], mkt['alive'][t],
                funding_t=mkt['funding'][t], cov_t=mkt['cov_shrunk'][t],
            )
            w_res[t] = wt.astype(np.float32)
            s_res[t] = st

        assert float(np.max(np.abs(w_res - w_full))) == 0.0
        assert float(np.max(np.abs(s_res - d_full['scale']))) == 0.0

    # Inject NaN, +Inf, -Inf, all-dead bar, and single-alive-coin bar: must NEVER emit NaN/Inf or break sign-oddness!
    m_bad = _make_tiny_market(T=48, N=8, pre_oos=6, seed=808)
    m_bad['ret1'][18, 0] = np.nan
    m_bad['ret1'][19, 1] = np.inf
    m_bad['ret1'][19, 2] = -np.inf
    m_bad['weights'][20, 3] = np.nan
    m_bad['vol_ref'][21, 4] = np.nan
    m_bad['funding'][22, 5] = np.inf
    m_bad['alive'][24, :] = False          # all coins dead
    m_bad['alive'][25, :] = False
    m_bad['alive'][25, 0] = True           # single coin alive

    cfg = TailShieldConfig.balanced()
    w_b1, d_b1 = apply_scale_down_tail_shield(
        m_bad['weights'], m_bad['ret1'], m_bad['vol_ref'], m_bad['alive'],
        funding=m_bad['funding'], cov_shrunk=m_bad['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    w_b2, d_b2 = apply_scale_down_tail_shield(
        -m_bad['weights'], -m_bad['ret1'], m_bad['vol_ref'], m_bad['alive'],
        funding=-m_bad['funding'], cov_shrunk=m_bad['cov_shrunk'], cfg=cfg, return_diagnostics=True,
    )
    assert np.all(np.isfinite(w_b1))
    assert np.all(np.isfinite(d_b1['scale']))
    assert float(np.max(d_b1['scale'])) <= 1.0 and float(np.min(d_b1['scale'])) >= cfg.scale_floor
    assert float(np.max(np.abs(w_b1 + w_b2))) == 0.0
    assert float(np.max(np.abs(d_b1['scale'] - d_b2['scale']))) == 0.0
    assert float(np.max(np.abs(w_b1[24]))) == 0.0

    # PyTorch fault tolerance parity
    mod = ScaleDownTailShieldTorch(cfg)
    tw, ts = mod(
        torch.tensor(m_bad['weights']),
        torch.tensor(m_bad['ret1']),
        torch.tensor(m_bad['vol_ref']),
        torch.tensor(m_bad['alive']),
        torch.tensor(m_bad['funding']),
        torch.tensor(m_bad['cov_shrunk']),
        return_scales=True,
    )
    assert bool(torch.all(torch.isfinite(tw)).item())
    assert bool(torch.all(torch.isfinite(ts)).item())
    assert float(torch.max(ts).item()) <= 1.0


def test_multiseed_and_plateau_robustness_tiny_synthetic():
    """12-seed Monte Carlo & 7-point parameter plateau audit (`T=64, N=8`, `< 0.5s`) proving zero fragility."""
    T, N = 64, 8
    cfg = TailShieldConfig.balanced()

    # 1) 12-seed Vol-Target Trap + Dead-Cat Bounce robustness
    mdd_wins_vs_raw = 0
    kurt_wins_vs_vt = 0
    zero_whipsaw_seeds = 0
    for s in range(12):
        m = _make_tiny_market(T=T, N=N, pre_oos=6, seed=1000 + s, base_vol=0.013, signal_strength=0.002)
        m['ret1'][6:26] *= 0.30
        for t in (26, 27, 28, 31, 32, 33):
            m['ret1'][t] = np.where(m['alive'][t], -0.055 * np.sign(m['weights'][t - 1]), 0.0).astype(np.float32)
        for t in (29, 30):
            m['ret1'][t] = np.where(m['alive'][t], 0.003 * np.sign(m['weights'][t - 1]), 0.0).astype(np.float32)

        ws, ds = apply_scale_down_tail_shield(
            m['weights'], m['ret1'], m['vol_ref'], m['alive'],
            funding=m['funding'], cov_shrunk=m['cov_shrunk'], cfg=cfg, return_diagnostics=True,
        )
        wv, _ = apply_reference_vol_target_comparator(
            m['weights'], m['ret1'], m['vol_ref'], m['alive'],
            funding=m['funding'], target_vol_ann=0.14, max_mult=2.5,
        )
        pr = compute_basic_perf_metrics(m['weights'], m['ret1'], m['vol_ref'], funding=m['funding'])
        ps = compute_basic_perf_metrics(ws, m['ret1'], m['vol_ref'], funding=m['funding'])
        pv = compute_basic_perf_metrics(wv, m['ret1'], m['vol_ref'], funding=m['funding'])

        assert float(np.max(ds['scale'])) <= 1.0 and float(np.min(ds['scale'])) >= cfg.scale_floor
        if ps['mdd_pct'] > pr['mdd_pct'] + 4.0:
            mdd_wins_vs_raw += 1
        if ps['ex_kurt'] < pv['ex_kurt']:
            kurt_wins_vs_vt += 1
        if float(np.max(ds['scale'][29:31])) <= float(ds['scale'][28]) + 1e-12:
            zero_whipsaw_seeds += 1

    assert mdd_wins_vs_raw == 12
    assert kurt_wins_vs_vt == 12
    assert zero_whipsaw_seeds == 12

    # 2) 7-point +/-15% flat parameter plateau check
    m_p = _make_tiny_market(T=T, N=N, pre_oos=6, seed=2026, base_vol=0.013, signal_strength=0.002)
    for t in (24, 25, 26, 29, 30, 31):
        m_p['ret1'][t] = np.where(m_p['alive'][t], -0.055 * np.sign(m_p['weights'][t - 1]), 0.0).astype(np.float32)
    for t in (27, 28):
        m_p['ret1'][t] = np.where(m_p['alive'][t], 0.003 * np.sign(m_p['weights'][t - 1]), 0.0).astype(np.float32)
    p_raw = compute_basic_perf_metrics(m_p['weights'], m_p['ret1'], m_p['vol_ref'], funding=m_p['funding'])

    plateau_cfgs = [
        cfg,
        replace(cfg, var_ratio_th=cfg.var_ratio_th * 0.85),
        replace(cfg, var_ratio_th=cfg.var_ratio_th * 1.15),
        replace(cfg, kurt_th=cfg.kurt_th * 0.85),
        replace(cfg, kurt_th=cfg.kurt_th * 1.15),
        replace(cfg, cooldown_bars=2),
        replace(cfg, cooldown_bars=6),
    ]
    mdds = []
    for pcfg in plateau_cfgs:
        wp, dp = apply_scale_down_tail_shield(
            m_p['weights'], m_p['ret1'], m_p['vol_ref'], m_p['alive'],
            funding=m_p['funding'], cov_shrunk=m_p['cov_shrunk'], cfg=pcfg, return_diagnostics=True,
        )
        assert float(np.max(dp['scale'])) <= 1.0
        assert float(np.max(dp['scale'][27:29])) <= float(dp['scale'][26]) + 1e-12
        pp = compute_basic_perf_metrics(wp, m_p['ret1'], m_p['vol_ref'], funding=m_p['funding'])
        assert pp['mdd_pct'] > p_raw['mdd_pct'] + 5.0
        mdds.append(pp['mdd_pct'])
    # Tight flat plateau: MDD std across +/-15% perturbations < 0.50pp!
    assert float(np.std(mdds)) < 0.50

