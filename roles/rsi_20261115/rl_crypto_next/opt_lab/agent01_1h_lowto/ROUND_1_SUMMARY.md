# Opt-01 Round 1 Summary — 1h Low-Turnover & Cost-Aware RL Architect (`Mode B v2`)

> Scope: Frozen `<= 2026-09-01` 1h bundle (`u16_binance_1h_bundle.npz`) & landed `H1_Fam1` / `H1_Fam2` / `V16_Fam1` checkpoints.
> Anti-Overfit Compliance (Supervisor 1): ALL feature autocorrelation/SNR diagnostics and Mode B v2 init-TO/brake calibration run strictly on **pre-2024 `train_2021_2023`**; post-processing sweep is diagnostic only.

## 1. Quantitative Root-Cause Dissection (`H1_Fam1`, `H1_Fam2` vs `V16_Fam1`)

| Model | 0x SR | 1x SR | 2x SR | 3x SR | BE | TO/yr | Gross | Vol% | MDD% | Reb TO% | Non-Reb TO% | ac6h | ac24h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H1_Fam1_ValGated` (reb=6h) | +0.488 | -0.458 | -1.403 | -2.345 | 0.52x | 73.3x | 0.264 | 3.25% | -6.22% | 79.1% | **20.9%** | 0.984 | 0.915 |
| `H1_Fam1_EqWeight` (reb=6h) | +0.545 | -0.617 | -1.777 | -2.933 | 0.47x | 68.3x | 0.189 | 2.46% | -5.90% | 79.4% | **20.6%** | 0.976 | 0.884 |
| `H1_Fam2_ValGated` (reb=4h) | +0.798 | -1.663 | -4.111 | -6.544 | 0.32x | **144.4x** | 0.190 | 2.49% | -11.33% | 91.7% | 8.3% | 0.906 | 0.651 |
| `V16_Fam1_w_step_1h` (4h->24h) | +2.541 | **+2.301** | +2.060 | +1.819 | 10.57x | **24.2x** | 0.315 | 4.26% | -2.53% | 100.0% | 0.0% | 0.996 | 0.983 |

### Six Root Causes Identified
1. **Off-Rebalance SqueezeBrake Churn Explosion (matching Opt-05)**: `_compute_1h_squeeze_trigger_torch` with `trig > 0.18` fires on **34.1%–40.0%** of off-rebalance hourly bars on `train_2022` (even `trig > 0.98` still fires on `13.93%` of bars!), leaking **20.9% (`15.3x/yr`)** of `H1_Fam1`'s turnover on non-rebalance hours and pushing untrained init TO to **`104.3x/yr`**.
2. **Short-Horizon 1h–6h Noise Contamination (`train_2021_2023` physics)**: High-frequency impulse channels (`p_ret1h ac6=0.00`, `p_mom3h ac6=-0.01`, `p_cs_rev3h ac6=-0.01`, `p_vwap_dev6h ac6=-0.04`, `c_basis_vel6h ac6=-0.45`, `c_basis_z168h ac6=0.27`) sit inside the same `enc_price`/`enc_carry` encoders as persistent `>= 24h` macro channels (`c_fund_168h ac6=1.00`, `c_basis_prem168h ac6=1.00`, `k_ls_glob ac6=0.99`, `p_mom504h ac6=0.98`). Under short `H=24h` rollouts, RL latches onto 1h–6h mean-reversion (`train 1h IC ~ 0.03–0.044`), driving `118–278x/yr` single-seed turnover.
3. **Free-Entry `h_step=0` Exploit + 12.7x Under-Exposure**: `H1_Fam1` runs `H=24h` (1 day vs V16's 4-day `24x4h` horizon) and starts `h_step=0` flat with `ema_alpha=1.0` and zero entry fee (`w_prev_rew = w_exec.detach()`), so the actor gets free entry to noisy 1h/6h signals with only 3 costly rebalances per rollout.
4. **Cliff Deadband + Global Zero-Center Leakage**: `torch.where(|dw|<db, w_prev, w_target)` jumps discontinuously at `db`, and subsequent global zero-centering shifts all 16 coins even when most coins are inside the no-trade band.
5. **Massive Cross-Seed Disagreement & Vol Collapse**: Pairwise seed weight cosine is only `0.1425` (`H1_Fam1`) and `0.2123` (`H1_Fam2`), cancelling ~50% of gross exposure (`ann_vol = 2.46–3.25%` vs `14%` target) and magnifying fee drag to `-0.95` to `-2.46` Sharpe units.
6. **Alpha Persistence Mismatch**: `H1_Fam1`'s own marginal gross alpha persists and strengthens out to `48h–168h` (`+0.0228 bps/bar` over `168h`, `+3.83 bps` cumulative), contradicting 4h/6h rebalancing.

## 2. Diagnostic Proof: Active-Set L1 Proximal >> Cliff Deadband / Naive Cadence

*(Diagnostic only on frozen `H1_Fam1` weights — NOT tuned/selected on OOS; `causal_err=0.00e+00`, `sign_odd_err=0.00e+00`, Hard C0 `True`.)*

- Naive `Cadence_24h`: `0x=-0.040, 1x=-0.519, TO=37.4x` (worse — still pays noisy full jumps).
- Hard cliff `HardDB_0.008_6h`: `0x=+0.060, 1x=-0.378, TO=32.6x`.
- **Active-Set Zero-Centered L1 Proximal** `L1Prox_0.010_6h`: `0x=+0.557, 1x=+0.363, 2x=+0.169, BE=2.87x, TO=14.2x, MDD=-4.12%, F+=4/6, C+=11/16`.
- Physics-derived `Combo_EMA0.04_L1Prox0.008_24h`: `0x=+0.596, 1x=+0.489, 2x=+0.382, 3x=+0.275, BE=5.57x, TO=8.0x, MDD=-4.82%, F+=5/6, C+=11/16` (**6/6 individual seeds improved**, mean single-seed 1x SR `-1.014 -> -0.087`, single-seed TO `133.2x -> 16.7x`).
- **Conclusion**: Post-processing proves the L1 proximal no-trade operator mathematically eliminates fee death, but cannot close the gross alpha gap (`+0.59` vs `V16_Fam1 +2.54`) -> **training-time Mode B v2** is essential.

## 3. Mode B v2 Architecture & Colab L4 Training Spec (`mode_b_v2_module.py`)

Implemented standalone in `opt_lab/agent01_1h_lowto/mode_b_v2_module.py` + `mode_b_v2_colab_spec.json`:
1. **`ModeBV2MacroMicroActor`**: Dynamic syntactic horizon split (`Macro >= 24h` 3-stream Stream-RMS-Locked Bipartite Simplex Anchor + amplitude-bounded `<= 0.16` 1h Micro Residual Head + sign-even contextual deadzone multiplier `tau_mult in [0.65, 1.35]`). Exact **`0.00e+00` FP32** sign-odd `mu`, sign-even `tau_mult`/critic, `< 1e-5` perm equivariance.
2. **`differentiable_l1_prox_step_torch`**: Exact `0.00e+00` FP32 sign-odd L1 proximal soft-thresholding (`dw * relu(|dw| - tau) / (|dw| + 1e-12)`) with hybrid STE gradient (`0.85` exact + `0.15` smooth), scale-invariant deadband (`fixed + vol_ref + gross/N`), **active-set zero-centering** (0.00 turnover on frozen coins!), and lazy C0 guard.
3. **Extreme-Tail Hysteresis Off-Rebalance Brake** (`_compute_1h_extreme_tail_trigger_torch`, `vr > 2.4`, `opp24 > 0.70`, `opp6 > 0.80`, 6h per-coin cooldown): slashes off-rebalance firing rate from **34.1%–43.8% -> `0.26%–0.69%`** (`< 3%` target!).
4. **Warm-Start Steady-State Training + Cost/Deadzone Curriculum + Multi-Day Horizon (`H=72h/96h`, `reb=12h/16h/24h`)**: Starts `h_step=0` from no-grad steady-state `w_prev(t_starts - reb)` (kills free-entry exploit!), ramps cost curriculum `0.85x -> 1.35x`, adds `w_cost_extra=2.25..2.50` + quadratic annual TO budget penalty (`to_budget_ann=16..22x/yr`), and snaps `H1V2_Fam3` training starts to `hour%8==6` pre-funding bars.

### Pre-2024 `train_2022` (2000h) Random-Init Calibration Proof
| Spec | Init TO/yr | Mean Gross | Off-Reb Brake Bar Frac | FP32 Odd/Even Err |
|---|---:|---:|---:|---:|
| Mode B v1 (`H1_Fam1` baseline) | `104.3x/yr` | `0.207` | `34.09%` | `0.00e+00` |
| `H1V2_Fam1_Macro24h_ProxL1_12hReb` | **`11.4x/yr`** | `0.298` | **`0.49%`** | **`0.00e+00`** |
| `H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO` | **`7.5x/yr`** | `0.248` | **`0.26%`** | **`0.00e+00`** |
| `H1V2_Fam3_BasisPrice_FundWin16h_ProxL1` | **`18.6x/yr`** | `0.183` | **`0.69%`** | **`0.00e+00`** |

## 4. Verification
- `pytest -v opt_lab/agent01_1h_lowto/test_mode_b_v2.py`: **8/8 PASSED** (`6.06s`) — dynamic partitioning, `0.00e+00` FP32 odd/even & `< 1e-5` perm across all 3 families, strict stream/micro sealing, active-set L1 prox gradients & 0.00 frozen-coin churn, `0.00e+00` 168-bar causal poison, 2-iter end-to-end training & Hard C0 across all 3 families, and real `train_2022` `< 20x/yr` init TO & `< 3%` off-reb brake.
- `allow_tf32=False` enforced on every entry point; zero core files touched; zero forbidden paths referenced.
