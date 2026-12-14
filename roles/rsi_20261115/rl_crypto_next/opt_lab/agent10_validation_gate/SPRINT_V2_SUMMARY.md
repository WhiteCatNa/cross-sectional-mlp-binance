# Opt-10 Anti-Overfitting Gatekeeper `v2.3` — Sprint Summary & Colab CPU Handoff

> **Author**: 安徽铁建工程有限公司 蒋志伟  
> **Isolation Scope**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent10_validation_gate/`  
> **Cloud Rule V4**: Strictly enforced — zero historical bundle/checkpoint evaluations on Mac; local validation restricted to `py_compile`, synthetic micro-tests (`T <= 64, K <= 6`, **13/13 PASS in 2.15s**), and pure-JSON read-only hygiene scanning (`< 0.5s`). Full Round 7 historical CSCV/SPA/RW/Gatekeeper execution exported in `colab_bench_spec.json` (`v2.3`) and verified against `Opt-16` (`14/14` CLI `--help` + firewall + symbol checks PASS).

---

## 1. All 5 Core Anti-Overfitting Upgrades + 4 Hardening Extensions (`v2.3`)

1. **Both Round 6 Live-Certifier Wrapper Bugs Fixed + Expanded Live Coverage**:
   - Fixed `compute_causal_rolling_median(..., window=1095)` + `compute_causal_ewma_pos(qv4, bundle_4h.alive, ...)` in `_certify_opt08_1h_npzs` and sign-even `_twap_transform` perturbation check (`b1.vol_ref` instead of `b1.ret1`).
   - Added live bit-for-bit certifiers for `Opt-07` R4 (`CvxGARCH`) & R5 (`apply_homothetic_convex_garch_overlay`), plus `Opt-08` R6/R7 (`QuadStack_v22_1h`, `Inst_v22_AdapTWAP_POV100`, `OrthoMeta_50_50`).
2. **Within-Cohort CSCV PBO & Quantified Median-Dilution Audit**:
   - Separately computes exact $S=16$ Bailey CSCV PBO (standard + purged) on `within_cohort_opt_lab_4h`, `within_cohort_opt_lab_prereg40f_4h`, `within_cohort_opt_lab_1h`, and `within_cohort_strict_pass_4hclock` alongside full pools, plus explicit `median_dilution_audit` flagging any dilution $\Delta\text{PBO} \ge 0.10$.
3. **True Cumulative Trial Ledger (`Tier A / Tier B / Tier C`) + Clone-Resistant `N_eff`**:
   - Recursive nested grid/sweep/ablation counter across `agent{01..20}_*`, strictly excluding runner infrastructure (`agent10`, `agent16`, mirrored `sibling_reports/`), spec/manifest JSONs, and synthetic stress micro-reports (`T <= 256`).
   - `compute_effective_trials_diagnostics` computes 4 clone-resistant estimators (`n_eff_mean_rho`, `n_eff_eigen_pr`, `n_eff_spectral_entropy`, and hierarchical average-linkage `n_eff_corr_clusters_085`).
4. **Mandatory UTC 4h-Compounded Sharpe Gate (`sr_1x_4h_equiv`) & VR Inflation Guard**:
   - Eliminates `sqrt(8760)` `VR > 1` 1h frequency inflation (`+0.08..+0.12 SR` on `StepHold` / 1h overlays): Gate 4 CBB 95% CIs, GMM-HAC DSR (`N ∈ {40, 150, 500, 1000, N_eff, N_nominal}`), and leaderboard `conservative_score` are strictly evaluated on the UTC 4h-compounded clock, with caution (`> +0.20 SR`) and hard reject (`> +0.40 SR`) VR guards.
5. **Strict Statistical Calibration (`Phipson–Smyth + Clopper–Pearson` & Separated Paired Inference)**:
   - Exact `phipson_smyth_p_and_cp_ci` `(k+1)/(B+1)` + exact Beta Clopper–Pearson 95% CIs wired into `calibrate_hansen_spa_result`, `compute_romano_wolf_stepm`, and `compare_strategies_paired_calibrated` (strictly separating paired circular block-bootstrap `boot_pos_diff_frac` / `ci95` from null-imposed Rademacher block-sign-flip permutation + Ledoit–Wolf HAC `z`).
6. **Additional Gate & Colab Hardening (`v2.1`–`v2.3`)**:
   - **Active-bar Static-Coin-Bias vs Dynamic-Timing Attribution** in Gate 8 (`max_static_pnl_share_caution=0.75`, `min_dynamic_sr_0x_caution=0.50`).
   - **Disjoint Cross-Universe (`u44`) Transfer Gate** (`evaluate_disjoint_universe_transfer`).
   - **Colab Isolated-Tar Self-Sufficiency**: `discover_live_v_gen_records` fallback (when `DEFAULT_SUMMARY_JSON` absent), frozen Mode A 18-trial floor (when `MODE_A_RESULTS_PATH` absent), guarded raw `data/` quote-vol loading in `_certify_opt08_npzs`, `_safe_certify` isolation, and machine-readable `[OPT10_V2_SUMMARY_JSON]` stdout summary.

---

## 2. Live Pre-Colab Pure-JSON Trial & Statistical Hygiene Audit (`PRE_COLAB_HYGIENE_LEDGER.json`)

- **Scanned**: `124` real sibling experiment JSONs (`3` synthetic stress JSONs cleanly excluded; zero historical bundles loaded).
- **Recursive Cumulative Trials**: `1,575` sibling trials (+4.36× vs Round 6 top-level `361`) -> **`N_nominal_total ≈ 1,761`** (`Tier A = 186` + `Tier B/C = 1,575`).
- **4 Live `[P2]` Statistical Hygiene Flags Caught**:
  1. `agent09_interpretability`: `dsr_n40` soft trial count (`N=40` vs `N_nominal ≈ 1,761`).
  2. `agent08_execution_stress`: `n_trials_dsr=28` (R1) & `45` (R2) soft trial counts vs `N_nominal ≈ 1,761`.
  3. `agent08_execution_stress`: `ROUND_5_REPORT.json` & `ROUND_6_REPORT.json` omit UTC 4h-compounded Sharpe on 1h metrics.
  4. `agent09_interpretability`: `ROUND_6_REPORT.json` & `ROUND_13_REPORT.json` omit UTC 4h-compounded Sharpe on 1h metrics.

---

## 3. Verification Artifacts

- [`promotion_gate.py`](./promotion_gate.py) (`opt10_promotion_gate_v2.3`)
- [`__init__.py`](./__init__.py)
- [`colab_bench_spec.json`](./colab_bench_spec.json) (`opt10_colab_bench_spec_v2.3` — `Opt-16` firewall/symbol/CLI verified; `ROUND_7_REPORT.json*` & `LEADERBOARD_ROUND_*.json*` mirrored back from Colab)
- [`test_promotion_gate_v2_lite.py`](./test_promotion_gate_v2_lite.py) (**13/13 PASS in 2.15s** on Mac, strictly synthetic)
- [`PRE_COLAB_HYGIENE_LEDGER.json`](./PRE_COLAB_HYGIENE_LEDGER.json)
