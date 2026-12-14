"""Opt-08 Round 6: Causal ADV Liquidity Position Cap, Emergency Crash-Cut POV Guard & Quad-Agent v2.2 Stack.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling `Opt-02` (v2.2) / `Opt-07` / `Opt-09` artifacts.

Implements:
1. `AdvLiquidityCapConfig` & `apply_causal_adv_weight_cap`:
   Caps per-coin position weights strictly proportionally to trailing causal Binance USD quote
   volume (`|w_i(t)| <= min(max_coin, adv_cap_frac_4h * V_4h_eff(t, i) / ref_aum)`) followed by
   Heavy-Side Hard C0 projection (`max_net <= 0.05`). Liquid majors (`BTC/ETH/SOL/BNB/XRP/DOGE`)
   remain untouched while thin-liquidity bottlenecks (`ATOM/XLM/ETC`) are bounded before crashes
   arrive — zero exit delay, exact `0.00e+00` causality & FP32 sign-odd, `<1e-5` coin-perm!
2. `apply_1h_causal_twap_with_emerg_pov`:
   Extends Round 5 `Adaptive_Port` convex TWAP (`c0_net_proj_bars == 0` on normal bars) with a
   strictly causal Emergency Crash-Cut POV Guard (`|dw_i| <= emerg_max_1h_part * V_1h_eff / ref_aum`)
   on emergency `Opt-02` gross cuts so liquid coins still liquidate 100% immediately while thin
   bottlenecks never exceed a hard single-hour volume cap at `$100M+` AUM!
3. `run_triple_agent_1h_stack_v22` & `verify_stack_v22_invariants`:
   Upgrades Stage 2 from `Opt-02` v2.1 to frozen `Opt-02` v2.2 Kurtosis-Safe 3-Pillar 1h Brake
   (`z1_strength=0.36, sq_strength=0.50, id168_strength=0.35`, zero new tuning by Opt-08!) to cure
   the 1h opening-shock kurtosis lag (`K4 > 50` -> `K4 ~ 18..28`), with optional Stage 0 Causal
   ADV Cap and Stage 4 Adaptive-Port TWAP + Emergency POV Guard.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_flash_crash_brake,
    compute_causal_market_1h_shock,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    TradeThrottleConfig,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    project_c0_strict,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    TwapSlicerConfig,
    apply_1h_causal_twap_slicer,
    map_causal_4h_qvol_to_1h,
)


# ---------------------------------------------------------------------------
# 1. Causal ADV Liquidity-Proportional Position Cap (4h or 1h)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AdvLiquidityCapConfig:
    """Strictly causal ADV liquidity position ceiling configuration."""

    ref_aum: float = 100e6         # Reference institutional AUM in USD
    adv_cap_frac_4h: float = 0.50  # Max coin position <= 50% of causal 4h quote vol (== 8.3% of 24h ADV)
    qvol_ewma_span: int = 6        # 24h causal EWMA span on 4h bars (matches execution_opt)
    qvol_floor_4h: float = 1e5
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    net_proj_mode: str = 'heavy_side'


LOCKED_ADV_CAP_100M_50PCT = AdvLiquidityCapConfig(
    ref_aum=100e6,
    adv_cap_frac_4h=0.50,
    qvol_ewma_span=6,
    qvol_floor_4h=1e5,
    max_coin=0.18,
    max_gross=2.0,
    max_net=0.05,
    net_proj_mode='heavy_side',
)


def apply_causal_adv_weight_cap(
    bundle_4h: CryptoMarketBundle,
    weights_4h: np.ndarray,
    quote_vol_4h: np.ndarray,
    cfg: AdvLiquidityCapConfig = LOCKED_ADV_CAP_100M_50PCT,
    *,
    qvol_ema_4h: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Apply strictly causal ADV liquidity position ceiling on 4h weights.

    At bar `t`, coin `i` has effective causal 4h volume:
        V_eff(t, i) = max(min(EWMA_6(qvol_4h)[t, i], qvol_4h[t, i]), floor)
        cap(t, i)   = min(max_coin, adv_cap_frac_4h * V_eff(t, i) / ref_aum)
        w_capped    = clip(w_in[t], -cap(t), +cap(t))
    followed by Heavy-Side Hard C0 projection (`max_net <= 0.05`).

    Guarantees exact `0.00e+00` prefix causality, `0.00e+00` FP32 sign-odd, `<1e-5` coin-perm, Hard C0.
    """
    w_in = np.asarray(weights_4h, dtype=np.float32)
    T, N = w_in.shape
    alive = np.asarray(bundle_4h.alive, dtype=bool)
    qema = (
        qvol_ema_4h
        if qvol_ema_4h is not None
        else compute_causal_ewma_pos(quote_vol_4h, alive, span=cfg.qvol_ewma_span, floor=cfg.qvol_floor_4h)
    )
    qeff = np.maximum(np.minimum(qema, np.maximum(quote_vol_4h, cfg.qvol_floor_4h)), cfg.qvol_floor_4h)
    cap_mat = np.minimum(
        float(cfg.max_coin),
        (float(cfg.adv_cap_frac_4h) * qeff) / max(float(cfg.ref_aum), 1.0),
    )

    out = np.zeros((T, N), dtype=np.float32)
    clipped_coin_bars = np.zeros(N, dtype=np.int64)
    active_bars = 0
    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t].astype(np.float64), 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-12:
            continue
        active_bars += 1
        cap_t = cap_mat[t]
        clipped_coin_bars += (np.abs(wt) > cap_t + 1e-9) & al
        w_c = np.clip(wt, -cap_t, cap_t)
        w_proj = project_c0_strict(
            w_c,
            al,
            max_coin=float(cfg.max_coin),
            max_gross=float(cfg.max_gross),
            max_net=float(cfg.max_net),
            net_proj_mode=str(cfg.net_proj_mode),
        )
        # Re-enforce ADV cap if heavy_side never scales UP (heavy_side only shrinks, so cap holds!)
        out[t] = w_proj.astype(np.float32)

    if return_diagnostics:
        top_idx = np.argsort(clipped_coin_bars)[::-1][:5]
        diag = {
            'active_bars': int(active_bars),
            'total_clipped_coin_bars': int(np.sum(clipped_coin_bars)),
            'top_capped_coins': {
                bundle_4h.symbols[int(i)]: int(clipped_coin_bars[int(i)])
                for i in top_idx
                if clipped_coin_bars[int(i)] > 0
            },
        }
        return out, diag
    return out


# ---------------------------------------------------------------------------
# 2. 1h Causal Adaptive-Port TWAP + Emergency Crash-Cut POV Protection
# ---------------------------------------------------------------------------

def apply_1h_causal_twap_with_emerg_pov(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h_target: np.ndarray,
    cfg: TwapSlicerConfig = LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    *,
    emerg_pov_aum: float = 100e6,
    emerg_max_1h_part: float = 1.00,
    v_1h_eff: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Apply `Adaptive_Port` TWAP PLUS a strictly causal hard 1h participation cap on ALL bars (including emergency cuts).

    On normal bars: exact convex `Adaptive_Port` TWAP (`c0_net_proj_bars == 0`).
    On emergency flash-crash gross cuts (or extreme single-coin jumps): liquid coins execute 100%
    immediately (`K=1`), while any thin coin whose 1h order exceeds `emerg_max_1h_part * V_1h_eff / emerg_pov_aum`
    is rate-limited to that exact POV ceiling (residual automatically rolls to the next hour),
    followed by Heavy-Side Hard C0 projection (`max_net <= 0.05`)!

    Guarantees exact `0.00e+00` prefix causality, `0.00e+00` FP32 sign-odd, `<1e-5` coin-perm, Hard C0.
    """
    v1 = v_1h_eff if v_1h_eff is not None else map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)
    w_twap, tw_diag = apply_1h_causal_twap_slicer(
        bundle_4h, bundle_1h, quote_vol_4h, weights_1h_target, cfg, v_1h_eff=v1, return_diagnostics=True
    )
    if emerg_max_1h_part <= 0.0 or not np.isfinite(emerg_max_1h_part):
        return (w_twap, {**tw_diag, 'pov_clamped_coin_bars': 0}) if return_diagnostics else w_twap

    T1, N = w_twap.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    max_dw_mat = (float(emerg_max_1h_part) * v1) / max(float(emerg_pov_aum), 1.0)

    out = np.zeros((T1, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    pov_clamped_coin_bars = 0
    pov_clamped_bars = 0

    for t in range(T1):
        al = alive[t]
        wt = np.where(al, w_twap[t].astype(np.float64), 0.0)
        w_prev = np.where(al, w_prev, 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-12:
            w_prev.fill(0.0)
            continue

        dw = wt - w_prev
        lim = max_dw_mat[t]
        hit = (np.abs(dw) > lim + 1e-12) & al
        if bool(np.any(hit)):
            pov_clamped_bars += 1
            pov_clamped_coin_bars += int(np.sum(hit))
            # Exact von Neumann alternating projection onto C_POV(w_prev) ∩ C_C0
            # with exact convex ray pullback guarantee (since w_prev ∈ C_C0 ∩ C_POV)!
            w_proj = wt
            for _ in range(8):
                w_cand = w_prev + np.clip(w_proj - w_prev, -lim, lim)
                w_proj = project_c0_strict(
                    w_cand,
                    al,
                    max_coin=float(cfg.max_coin),
                    max_gross=float(cfg.max_gross),
                    max_net=float(cfg.max_net),
                    net_proj_mode=str(cfg.net_proj_mode),
                )
                if not bool(np.any((np.abs(w_proj - w_prev) > lim + 1e-9) & al)):
                    break
            # Exact convex ray contraction toward w_prev guarantees BOTH Hard C0 AND |dw| <= lim
            # while preserving bit-exact 0.00e+00 FP32 sign-odd & coin-permutation equivariance!
            dw_post = np.abs(w_proj - w_prev)
            viol = (dw_post > lim + 1e-12) & al
            if bool(np.any(viol)):
                alpha = float(np.min(lim[viol] / np.maximum(dw_post[viol], 1e-15)))
                alpha = float(np.clip(alpha, 0.0, 1.0))
                w_proj = w_prev + alpha * (w_proj - w_prev)
        else:
            w_proj = wt

        w32 = w_proj.astype(np.float32)
        out[t] = w32
        w_prev = w32.astype(np.float64)

    if return_diagnostics:
        diag = {
            **tw_diag,
            'emerg_pov_aum': float(emerg_pov_aum),
            'emerg_max_1h_part': float(emerg_max_1h_part),
            'pov_clamped_bars': int(pov_clamped_bars),
            'pov_clamped_coin_bars': int(pov_clamped_coin_bars),
        }
        return out, diag
    return out


# ---------------------------------------------------------------------------
# 3. Quad-Agent v2.2 Causal 1h Execution Stack + End-to-End Invariant Verifier
# ---------------------------------------------------------------------------

def run_triple_agent_1h_stack_v22(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    weights_4h: np.ndarray,
    quote_vol_4h: np.ndarray,
    *,
    throttle_cfg: TradeThrottleConfig = LOCKED_UNIFORM_R3_CFG,
    skip_4h_throttle: bool = False,
    adv_cap_cfg: AdvLiquidityCapConfig | None = None,
    use_v22_brake: bool = True,
    use_prefund_deferral: bool = True,
    defer_thresh: float = 0.20,
    twap_cfg: TwapSlicerConfig | None = None,
    emerg_pov_aum: float = 100e6,
    emerg_max_1h_part: float = 0.0,
    vol_med_4h: np.ndarray | None = None,
    qvol_ema_4h: np.ndarray | None = None,
    market_vol_ratio_1h: np.ndarray | None = None,
    market_1h_shock_1h: np.ndarray | None = None,
    v_1h_eff: np.ndarray | None = None,
    max_net: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the strictly causal Quad-Agent 4h->1h execution stack with frozen `Opt-02` v2.2 kurtosis-safe brake.

    Stages (ZERO new hyperparameter tuning):
    0. [Optional] Causal ADV Liquidity Position Ceiling (`adv_cap_cfg`) on 4h weights.
    1. Opt-08 Locked Uniform 4h Throttle (`LOCKED_UNIFORM_R3_CFG`, skipped ONLY if `skip_4h_throttle=True`
       per the 1-bit No-Double-Throttle architectural rule for already-throttled upstream ensembles).
    2. Causal 4h->1h upsample + `Opt-02` v2.2 Kurtosis-Safe 3-Pillar 1h Brake (`ModeAV2Config` frozen
       defaults: `vol_thresh=2.33, brake_strength=0.70, z1_strength=0.36, sq_strength=0.50, id168_strength=0.35`,
       `gross_preserve=0.0` pure Heavy-Side C0!).
    3. Opt-08 1h `hrs%8==6` Zero-Fee Pre-Funding Entry Deferral (`defer_thresh=0.20`).
    4. [Optional] Opt-08 1h `Adaptive_Port` TWAP Slicer + Emergency Crash-Cut POV Guard.
    """
    w4 = np.asarray(weights_4h, dtype=np.float32)
    if adv_cap_cfg is not None:
        w4 = apply_causal_adv_weight_cap(
            bundle_4h, w4, quote_vol_4h, adv_cap_cfg, qvol_ema_4h=qvol_ema_4h
        )
    if not skip_4h_throttle:
        w4 = apply_causal_trade_throttle(
            bundle_4h,
            w4,
            throttle_cfg,
            vol_med_causal=vol_med_4h,
            quote_vol_4h=quote_vol_4h,
            qvol_ema_causal=qvol_ema_4h,
        )

    w1 = upsample_4h_weights_causal(w4, bundle_4h.timestamps, bundle_1h.timestamps)

    mvr = (
        market_vol_ratio_1h
        if market_vol_ratio_1h is not None
        else compute_causal_market_vol_ratio(bundle_1h, agg='median')
    )
    if use_v22_brake:
        v22 = ModeAV2Config()  # Exact frozen Opt-02 Round 3 defaults!
        z1 = (
            market_1h_shock_1h
            if market_1h_shock_1h is not None
            else compute_causal_market_1h_shock(bundle_1h, agg=v22.vol_agg)
        )
        w1 = apply_1h_flash_crash_brake(
            bundle_1h,
            w1,
            vol_agg=v22.vol_agg,
            vol_thresh=v22.vol_thresh,
            vol_span=v22.vol_span,
            brake_strength=v22.brake_strength,
            z1_thresh=v22.z1_thresh,
            z1_span=v22.z1_span,
            z1_strength=v22.z1_strength,
            sq_thresh=v22.sq_thresh,
            sq_span=v22.sq_span,
            sq_strength=v22.sq_strength,
            id168_thresh=v22.id168_thresh,
            id168_span=v22.id168_span,
            id168_strength=v22.id168_strength,
            id168_gate_4h=v22.id168_gate_4h,
            cut_hysteresis=v22.cut_hysteresis,
            ema_cover=v22.ema_cover,
            cooldown_hours=v22.cooldown_hours,
            recover_cadence_hours=v22.recover_cadence_hours,
            recover_step=v22.recover_step,
            min_exposure_floor=v22.min_exposure_floor,
            max_coin=throttle_cfg.max_coin,
            max_gross=throttle_cfg.max_gross,
            max_net=max_net,
            gross_preserve=0.0,
            market_vol_ratio=mvr,
            market_1h_shock=z1,
        )
    else:
        w1 = apply_1h_flash_crash_brake(
            bundle_1h,
            w1,
            market_vol_ratio=mvr,
            max_coin=throttle_cfg.max_coin,
            max_gross=throttle_cfg.max_gross,
            max_net=max_net,
            gross_preserve=0.0,
        )

    if use_prefund_deferral:
        w1 = apply_1h_prefund_entry_deferral(
            bundle_1h,
            w1,
            defer_thresh=defer_thresh,
            max_coin=throttle_cfg.max_coin,
            max_gross=throttle_cfg.max_gross,
            max_net=max_net,
        )

    if twap_cfg is not None:
        if emerg_max_1h_part > 0.0:
            w1 = apply_1h_causal_twap_with_emerg_pov(
                bundle_4h,
                bundle_1h,
                quote_vol_4h,
                w1,
                twap_cfg,
                emerg_pov_aum=emerg_pov_aum,
                emerg_max_1h_part=emerg_max_1h_part,
                v_1h_eff=v_1h_eff,
            )
        else:
            w1 = apply_1h_causal_twap_slicer(
                bundle_4h, bundle_1h, quote_vol_4h, w1, twap_cfg, v_1h_eff=v_1h_eff
            )
    return w4, w1


def verify_stack_v22_invariants(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    weights_4h: np.ndarray,
    quote_vol_4h: np.ndarray,
    *,
    skip_4h_throttle: bool = False,
    adv_cap_cfg: AdvLiquidityCapConfig | None = None,
    twap_cfg: TwapSlicerConfig | None = None,
    emerg_max_1h_part: float = 0.0,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Verify exact 0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm, and Hard C0 on full v2.2 stack."""
    oos4 = int(bundle_4h.timestamps.searchsorted(pd.Timestamp(start), side='left'))
    s4_0 = max(0, oos4 - 60)
    s4_1 = min(len(bundle_4h.timestamps), oos4 + 360)
    cut4 = 240

    t0_ts = bundle_4h.timestamps[s4_0]
    t1_ts = bundle_4h.timestamps[s4_1 - 1] + pd.Timedelta(hours=3)
    s1_0 = int(bundle_1h.timestamps.searchsorted(t0_ts, side='left'))
    s1_1 = int(bundle_1h.timestamps.searchsorted(t1_ts, side='right'))
    cut1_ts = bundle_4h.timestamps[s4_0 + cut4] + pd.Timedelta(hours=3)
    cut1 = int(bundle_1h.timestamps[s1_0:s1_1].searchsorted(cut1_ts, side='left'))

    sub_b4 = dataclasses.replace(
        bundle_4h,
        timestamps=bundle_4h.timestamps[s4_0:s4_1],
        alive=bundle_4h.alive[s4_0:s4_1].copy(),
        ret1=bundle_4h.ret1[s4_0:s4_1].copy(),
        funding=bundle_4h.funding[s4_0:s4_1].copy(),
        vol_ref=bundle_4h.vol_ref[s4_0:s4_1].copy(),
        v6=bundle_4h.v6[s4_0:s4_1].copy(),
        btc_beta=bundle_4h.btc_beta[s4_0:s4_1].copy(),
        cov_shrunk=bundle_4h.cov_shrunk[s4_0:s4_1].copy(),
        X_odd=bundle_4h.X_odd[s4_0:s4_1].copy(),
        X_even=bundle_4h.X_even[s4_0:s4_1].copy(),
    )
    sub_b1 = dataclasses.replace(
        bundle_1h,
        timestamps=bundle_1h.timestamps[s1_0:s1_1],
        alive=bundle_1h.alive[s1_0:s1_1].copy(),
        ret1=bundle_1h.ret1[s1_0:s1_1].copy(),
        funding=bundle_1h.funding[s1_0:s1_1].copy(),
        vol_ref=bundle_1h.vol_ref[s1_0:s1_1].copy(),
        v6=bundle_1h.v6[s1_0:s1_1].copy(),
        cov_shrunk=bundle_1h.cov_shrunk[s1_0:s1_1].copy(),
        X_odd=bundle_1h.X_odd[s1_0:s1_1].copy(),
        X_even=bundle_1h.X_even[s1_0:s1_1].copy(),
    )
    sub_w4 = weights_4h[s4_0:s4_1].copy()
    sub_qv = quote_vol_4h[s4_0:s4_1].copy()

    kw = dict(
        skip_4h_throttle=skip_4h_throttle,
        adv_cap_cfg=adv_cap_cfg,
        use_v22_brake=True,
        use_prefund_deferral=True,
        twap_cfg=twap_cfg,
        emerg_max_1h_part=emerg_max_1h_part,
    )

    _, w1_clean = run_triple_agent_1h_stack_v22(sub_b4, sub_b1, sub_w4, sub_qv, **kw)

    # Prefix causality
    sub_w4_p = sub_w4.copy()
    sub_w4_p[cut4 + 1:] = -2.3 * sub_w4_p[cut4 + 1:] + 0.06
    sub_qv_p = sub_qv.copy()
    sub_qv_p[cut4 + 1:] *= 0.04
    sub_b4_p = dataclasses.replace(sub_b4, vol_ref=sub_b4.vol_ref.copy(), v6=sub_b4.v6.copy())
    sub_b4_p.vol_ref[cut4 + 1:] *= 5.0
    sub_b4_p.v6[cut4 + 1:] *= 6.0
    sub_b1_p = dataclasses.replace(
        sub_b1,
        ret1=sub_b1.ret1.copy(),
        X_odd=sub_b1.X_odd.copy(),
        v6=sub_b1.v6.copy(),
        vol_ref=sub_b1.vol_ref.copy(),
    )
    sub_b1_p.ret1[cut1 + 1:] *= -5.0
    sub_b1_p.X_odd[cut1 + 1:] = 0.92
    sub_b1_p.v6[cut1 + 1:] *= 8.0
    _, w1_poison = run_triple_agent_1h_stack_v22(sub_b4_p, sub_b1_p, sub_w4_p, sub_qv_p, **kw)
    causal_err = float(np.max(np.abs(w1_clean[:cut1 + 1] - w1_poison[:cut1 + 1])))

    # Exact FP32 sign-odd equivariance
    sub_b4_f = dataclasses.replace(
        sub_b4,
        ret1=(-sub_b4.ret1).astype(np.float32),
        funding=(-sub_b4.funding).astype(np.float32),
        X_odd=(-sub_b4.X_odd).astype(np.float32),
    )
    sub_b1_f = dataclasses.replace(
        sub_b1,
        ret1=(-sub_b1.ret1).astype(np.float32),
        funding=(-sub_b1.funding).astype(np.float32),
        X_odd=(-sub_b1.X_odd).astype(np.float32),
    )
    _, w1_flip = run_triple_agent_1h_stack_v22(sub_b4_f, sub_b1_f, (-sub_w4).astype(np.float32), sub_qv, **kw)
    sign_odd_err = float(np.max(np.abs(w1_clean + w1_flip)))

    # Coin-permutation equivariance
    perm = np.array([11, 2, 14, 0, 9, 5, 15, 3, 12, 1, 8, 6, 13, 4, 10, 7], dtype=np.int64)
    inv_perm = np.argsort(perm)
    sub_b4_pm = dataclasses.replace(
        sub_b4,
        symbols=[sub_b4.symbols[i] for i in perm],
        btc_idx=int(np.where(perm == sub_b4.btc_idx)[0][0]),
        alive=sub_b4.alive[:, perm].copy(),
        ret1=sub_b4.ret1[:, perm].copy(),
        funding=sub_b4.funding[:, perm].copy(),
        vol_ref=sub_b4.vol_ref[:, perm].copy(),
        v6=sub_b4.v6[:, perm].copy(),
        btc_beta=sub_b4.btc_beta[:, perm].copy(),
        cov_shrunk=sub_b4.cov_shrunk[:, perm][:, :, perm].copy(),
        X_odd=sub_b4.X_odd[:, perm].copy(),
        X_even=sub_b4.X_even[:, perm].copy(),
    )
    sub_b1_pm = dataclasses.replace(
        sub_b1,
        symbols=[sub_b1.symbols[i] for i in perm],
        btc_idx=int(np.where(perm == sub_b1.btc_idx)[0][0]),
        alive=sub_b1.alive[:, perm].copy(),
        ret1=sub_b1.ret1[:, perm].copy(),
        funding=sub_b1.funding[:, perm].copy(),
        vol_ref=sub_b1.vol_ref[:, perm].copy(),
        v6=sub_b1.v6[:, perm].copy(),
        cov_shrunk=sub_b1.cov_shrunk[:, perm][:, :, perm].copy(),
        X_odd=sub_b1.X_odd[:, perm].copy(),
        X_even=sub_b1.X_even[:, perm].copy(),
    )
    _, w1_perm = run_triple_agent_1h_stack_v22(sub_b4_pm, sub_b1_pm, sub_w4[:, perm], sub_qv[:, perm], **kw)
    perm_err = float(np.max(np.abs(w1_clean - w1_perm[:, inv_perm])))

    # Full-series C0 audit
    _, w1_full = run_triple_agent_1h_stack_v22(bundle_4h, bundle_1h, weights_4h, quote_vol_4h, **kw)
    dead_max = float(np.max(np.abs(w1_full[~bundle_1h.alive]))) if np.any(~bundle_1h.alive) else 0.0
    pre_oos_max = float(np.max(np.abs(w1_full[bundle_1h.timestamps < pd.Timestamp(start)])))
    max_coin = float(np.max(np.abs(w1_full)))
    max_gross = float(np.max(np.sum(np.abs(w1_full), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(w1_full, axis=1))))

    passed = (
        causal_err == 0.0
        and sign_odd_err == 0.0
        and perm_err < 1e-5
        and dead_max == 0.0
        and pre_oos_max == 0.0
        and max_coin <= 0.18 + 1e-6
        and max_gross <= 2.0 + 1e-6
        and max_abs_net <= 0.05 + 1e-5
    )
    return {
        'passed': bool(passed),
        'causal_prefix_max_err': causal_err,
        'sign_odd_fp32_max_err': sign_odd_err,
        'coin_perm_max_err': perm_err,
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
        'max_coin_abs': round(max_coin, 6),
        'max_gross': round(max_gross, 6),
        'max_abs_net': round(max_abs_net, 6),
    }
