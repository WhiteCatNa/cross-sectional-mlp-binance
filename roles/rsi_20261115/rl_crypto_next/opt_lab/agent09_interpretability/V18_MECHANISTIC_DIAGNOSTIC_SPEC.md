# Opt-09 V18 Mechanistic Interpretability & Factor-Crash Diagnostic Specification (`v18.6`)

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Agent**: `Opt-09` (`Mechanistic Interpretability & Economic-Law Discovery Auditor`)  
> **Code**: `v18_factor_crash_diagnostics.py` | **Fast Synthetic Unit Tests**: `test_v18_factor_crash_diagnostics.py` (**12/12 PASS in ~3s**, `T <= 90, N <= 10`, zero disk bundle loads, live `Opt-16` firewall/symbol preflight)  
> **Colab CPU Manifest**: `colab_bench_spec.json` (`v18.6`, `Opt-16` firewall PASS, 10/10 symbols resolved, `15` frozen `<= 2026-09-01` 4h flagships + pre-2024 `U44 -> U16` transfer audit, `~30s` vectorized O(T) Colab CPU)

---

## 1. Cloud Rule V4 Compliance & Execution Architecture

- **Mac Local Scope (Zero Heavy Compute)**: Strictly code editing, math derivations, `py_compile`, and tiny synthetic tensor unit tests (`T <= 90, N <= 6`, `< 2s`, zero disk bundle loading).
- **Colab CPU Execution (`Opt-16`)**:
  ```bash
  PYTHONPATH=. python3 -W error::RuntimeWarning \
    -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.v18_factor_crash_diagnostics \
    --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/colab_bench_spec.json \
    --out-dir roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/colab_outputs
  ```
  Outputs BOTH machine-readable `COLAB_V18_DIAGNOSTICS_REPORT.json` and human-readable `COLAB_V18_DIAGNOSTICS_SUMMARY.md` (`~3 min` on Colab CPU, `requires_gpu=false`).

---

## 2. Five Mechanistic Diagnostic Pillars

### Pillar 1 — 3-Way Dynamic Timing vs Static Coin-Bias & Risk-Scaling Illusion (`diagnose_dynamic_vs_static_coin_bias`)
Strictly causal (`< t`) orthogonal 3-way decomposition preserving exact `0.00e+00` prefix causality and `0.00e+00` FP32 sign-odd equivariance:
$$W_t = \underbrace{\gamma^+_t W^{\text{static,causal}}_t}_{\text{Static Tilt} + \text{Pos Gross Scaling}} + \underbrace{\bigl(W_t - \gamma^+_t W^{\text{static,causal}}_t\bigr)}_{\text{Pure Orthogonal + Contrarian Timing } W^{\text{ortho}}_t}, \quad \gamma^+_t = \max\!\left(\frac{\langle W_t, W^{\text{static,causal}}_t\rangle}{\|W^{\text{static,causal}}_t\|_2^2},\, 0\right)$$
- Exact bar-by-bar Pythagorean energy split ($\|W^{\text{static-aligned}}_t\|_2^2 + \|W^{\text{ortho}}_t\|_2^2 = \|W_t\|_2^2$): contrarian flips ($\gamma_t < 0$) remain 100% inside pure dynamic timing, while positive vol-scaled static coin drift ($W_t = m_t c, m_t > 0$) puts 100% into static-aligned (`W_ortho == 0`, triggering `STATIC_SCALING_ILLUSION_ALERT`!).
- Verifies exact bar-by-bar gross PnL additivity, Newey-West HAC spanning (`Dynamic over Static` vs `Static over Dynamic`), causal C0-projected debiased counterfactual (`Dynamic_Debiased_C0`), and per-coin directional persistence `mean(w_j) / mean(|w_j|)`.

### Pillar 2 — Canonical 4-Law Factor Loadings, IdioMom-Overload & Crash Radar (`diagnose_4law_loadings_and_crash_risk`)
Decomposes any strategy in BOTH **weight space** and **return space (Newey-West HAC)** onto 4 orthogonal perpetual-futures economic laws + 3 contamination guards:
- **4 Core Laws**: `LAW_CARRY` (`-f_42_odd` cluster), `LAW_BASIS` (`-prem_e6` cluster), `LAW_CROWD` (`-top_pos` contrarian cluster), `LAW_IDIOMOM` (`+idio_42 / mom_126` cluster).
- **3 Contamination Guards**: `GUARD_REV24H` (`Micro4: ch 0,1,2,14`), `GUARD_BTC_MKT`, `GUARD_LOWVOL`.
- **Crash Concavity, Drawdown Attribution & Overload Detection**: Tracks full-window and O(T) vectorized causal rolling 30d `IdioMom` risk share (flags `> 55%` warn / `> 65%` critical), scale-invariant worst-10% momentum-crash drawdown `mom_crash10_z`, conditional crash vs calm $\beta_{\text{IdioMom}}$, **Worst-3 Non-Overlapping Drawdown Factor-Return Attribution** (`diagnose_drawdown_factor_attribution` pinning each drawdown to `LAW_CARRY/BASIS/CROWD/IDIOMOM/GUARD_REV24H/RESIDUAL_RL`), and head-to-head spanning (`RL > Lin4 t_NW`, Memmel `z`) against strictly causal matched-execution `Lin_Equal4Laws` across 6 regimes (`Bull`, `Bear`, `HighVol`, `MomCrash10%`, `BTCCrash10%`, `AltSqueeze10%`).

### Pillar 3 — Strictly Pre-2024 Seed-Selection vs Equal-Bagging Diagnostics (`diagnose_seed_selection_vs_bagging`)
Enforces a hard `< 2024-01-01` timestamp guard (`ValueError` on any timestamp `>= 2024-01-01`):
- Computes correlation-adjusted Intraclass Skill Reliability & **James-Stein Optimal Val-Gating Shrinkage**:
  $$\widehat{\text{SE}}_{\text{rel}}^2 = \frac{1 + \frac{1}{2}\overline{SR}^2}{T_{\text{val}}}(1 - \bar{\rho}_{ss'}), \qquad \lambda^*_{\text{JS}} = \operatorname{clip}\!\left(\frac{\max(0, \operatorname{Var}(\widehat{SR}) - \widehat{\text{SE}}_{\text{rel}}^2)}{\operatorname{Var}(\widehat{SR})},\, 0,\, 1\right)$$
- Calibrates left-tail degenerate-seed detection directly against `SE_rel_ann` (zero small-sample MAD false positives on equal-skill families, instant capture of collapsed seeds).
- Benchmarks `EqWt`, `ValGated_Softmax`, `ValGated_TopK`, `Shrink_JS`, and `TrimmedMean` on nested pre-2024 validation blocks to emit a deterministic policy (`USE_EQWT` / `USE_TRIMMED_MEAN` / `USE_SHRINK_JS` / `USE_VALGATED`).
- **Direct `Opt-11` Trainer Adapter (`audit_v18_trainer_pre2024_val_weights`)**: Accepts per-fold `[S, T_val, N]` pre-2024 validation weights directly from `train_v18_gpu.py`, enforces `max_ts < 2024-01-01` & `purge_bars >= 1`, evaluates costed 1x seed returns + inter-seed weight cosine diversity, and runs Pillar 3 in one call.
- **V18 vs Baseline Promotion Delta (`compare_v18_vs_v16_mechanistic_delta`)**: Computes exact blocker resolutions, regressions, and 11 mechanistic deltas (`PROMOTE_V18` / `HOLD_V18_NEUTRAL` / `REJECT_V18_BLOCKER`).

### Pillar 4 — FiLM Crash-Gating Probe & Causal 4-Law Factor-Budget Guard (`diagnose_film_crash_gating` & `apply_causal_4law_budget_guard`)
- **4A (FiLM Black-Box Probe)**: Projects `W_t` onto sign-odd bilinear `4-Law x 4-Even` (`E_VOL_ABS`, `E_LIQ_RANK`, `E_FUND_ABS`, `E_DISP_MOM`) + Stage-3 lag-1 MDP memory `W_{t-1}`. Flags pro-cyclical `IdioMom × Vol` crash amplifiers ($\gamma > +0.08$).
- **4B (Actionable Causal 4-Law Budget Guard)**: Maintains causal EWMA of **sign-even** `G = F^T F` and `c = F^T w`, computes **sign-even** `IdioMom` budget share `s_mom(t)`, and whenever `s_mom(t) > 0.55` softly trims ONLY excess `IdioMom` via **sign-odd** projection + Heavy-Side Hard C0 (`0.00e+00` causality, `0.00e+00` FP32 sign-odd, `< 1e-5` coin-perm, `0` intervention on balanced portfolios!).

### Pillar 5 — Pre-2024 Cross-Universe Transfer Sign-Stability & 8-Gate V18 Scorecard
- **5A (`diagnose_transfer_factor_sign_stability`)**: Strictly pre-2024 (`< 2024-01-01`) `U44 -> U16` multi-horizon (`H = 1, 6, 42` bars) IC sign-flip audit with `OVERPRUNING_TRAP_WARNING` against blind auto-masking of momentum channels.
- **5B (`evaluate_v18_mechanistic_gates`)**: 8 machine-readable Go/No-Go gates:
  - **5 Hard Blockers**: `M2_ZERO_NET_DRIFT_AND_C0`, `M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD`, `M4_MOM_CRASH_RESILIENCE`, `M5_CLEAN_FACTOR_HYGIENE`, `M7_NON_PROCYCLICAL_FILM`.
  - **3 Advisory Quality Gates**: `M1_DYNAMIC_DOMINANCE`, `M6_RL_BEATS_MATCHED_LIN4`, `M8_SINGLE_COIN_TILT_CAP`.

### Pillar 6 — Holding-Horizon Decay, Edge-per-Turn & OI-Feed Fragility (`diagnose_horizon_decay_and_oi_fragility`)
- Quantifies lag-1 position autocorrelation, effective holding hours, multi-lag (`0h, +4h, +8h, +12h, +24h, +48h`) execution-delay alpha decay & interpolated `alpha_halflife_hours`, `edge_per_turn_bps`, `breakeven_cost_mult`, and `oi_free_law_share_pct` (aligned with `Opt-13` missing-OI resilience).
- Flags `FAST_ALPHA_DECAY_FRAGILITY` (`halflife < 8h`), `LOW_EDGE_PER_TURN` (`< 10 bps`), and `HIGH_OI_FEED_DEPENDENCY` (`LAW_CROWD > 45%`).
