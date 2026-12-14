# Mode B v2.4 Production Handoff Blueprint (`Opt-01` -> Coordinator & `Opt-16`)

> **Workspace (Strictly Isolated)**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/`  
> **Live V17 API Freeze**: 100% honored — zero core repo edits, zero protected-file edits, bit-exact v2.2 & v2.3 checkpoint signature compatibility preserved when `--v24-preset` is omitted.  
> **Cloud Rule V4**: 100% honored — local Mac runs ONLY `py_compile` + synthetic `T<=64, N<=6` unit tests (`<4s`); all real-bundle verification & L4 GPU training live in `colab_bench_spec.json` for `Opt-16`.

---

## 1. Mode B Evolution Summary

| Stage | Architecture & Key Changes | Status / Verified Result |
|---|---|---|
| **Mode B v1** (Baseline) | `reb=4–12h`, `H=24h`, v1 SqueezeBrake (`34–44%` off-reb bars -> `104x` init TO), detached DD | Live L4 OOS: `1x=-0.72`, `TO=79.6x`, `BE=0.3–0.7x` |
| **Mode B v2.1** (Round 2 — Live L4!) | Macro-24h Anchor + L1 Proximal No-Trade + Extreme-Tail `<0.75%` Brake + Attached DD & 1x/2x/3x Stress + 4 Orthogonal Families (`36o/15e`) | **Live L4 OOS**: **`1x=+1.540 / 2x=+1.336 / 3x=+1.133 / BE=8.56x / TO=8.6x / MDD=-1.56% / K4=17.53`** (`+2.260 SR` vs v1! `4/4` families positive at 3x!) |
| **Mode B v2.2** (Round 3) | + Strictly causal `derived_physics_1h.py` (`44o/19e`: 8 pre-2024 macro laws + 4 even gates, 0 bundle SHA change) + `hard_mask_micro=True` on `Fam2/3/4` | Strictly Pre-2024 Fold-0: `Fam2 1x=+3.886 (3/3 seeds)`, `Eq4 1x=+3.584, 2x=+3.383, MDD2=-0.84%` |
| **Mode B v2.3** (Rounds 4–5) | + Unbiased **FirmBand (`firm_upper_mult=2.5`)** + Balanced Damping (`+28..+62%` gross, `<20x` init TO) + Opt-05 CrashGuard (`to_sq_exempt, RiskHHI, idio_tail4`) + Antithetic Envs + Bellman Step-Credit + Selective Cross-Coin V-REx + 50/50 Damped Seed Bagging | Pre-2024 Two-Regime (`2022H2 Bear + 2023H2 Bull`): unanimous CrashGuard dominance + `+0.64` Bear 2x Antithetic lift; `train_2022` all 4 `<20x` init TO |
| **Mode B v2.4** (Rounds 6–10 — Current!) | + **Strict `max_mult <= 1.0` Defensive Sizing** (`cap_mkt_mult_at_one=True` + convex vol-cluster ceiling + smooth DD cap, ZERO pro-cyclical leverage!) + **Anti-Squeeze Price Floor** (`min_price_share=0.28/0.55`) + **5th NoCrowd Anti-Squeeze Specialist (`Fam5`)** + **Heavy-Side Single-Coin Risk-Share Cap (`<=0.115/0.120`)** + **LOO Top-1 Dominance, Top-Day Concentration & Risk-Monotone Smooth Trajectory-Sortino (`w_traj_sortino=0.08`, exact Bellman)** + **Optional Pre-Funding `hr%8==7` Zero-Race Hold-Lock** + **Strictly Convex MTF 4h+1h Combiner** + **Apples-to-Apples UTC 4h-Compounded + Dual `funding_lag=1/2` + Lo-MacKinlay VR Reporting** | `16/16` fast synthetic invariants (`0.00e+00` FP32 sign-odd/even, `0.00e+00` causal prefix, `<1e-5` perm, Hard C0, strict `max_mult<=1.0`, `-29%` ETH crash + squeeze stress, Smooth Sortino monotonicity on `mu>0` & `mu<0`, `prefund_lock_hr7` `0.0` lag-2 delta & delist safety, `Opt-16` CPU/GPU parser parity, AST contract hygiene, CLI smoke) PASS in `5.16s`; **8 jobs (`v3`) ready in `colab_bench_spec.json` for `Opt-16`!** |

---

## 2. File Inventory (All Inside `opt_lab/agent01_1h_lowto/`)

- **`derived_physics_1h.py`**: Causal 1h native macro physics augmentation (`44o/19e`, zero bundle SHA change).
- **`mode_b_v24_defensive.py`**: `cap_ex_ante_risk_share_torch` (Heavy-Side zero-net), `compute_vol_cluster_defensive_mult_torch`, `apply_causal_1h_v24_defensive_overlay` (`max_mult <= 1.0`, optional `prefund_lock_hr7=True` for exact `0.0` lag-2 zero-race parity), `blend_mtf_4h_1h_defensive` (strictly convex `alpha_a + alpha_b == 1.0`).
- **`eval_1h_v24_metrics.py`**: Unified native 1h + canonical **UTC 4h-compounded** evaluator (`0x/1x/2x/3x` Sharpe, BE, HAC lag-6, Lo-MacKinlay `vr_4h_over_1h`, conservative `funding_lag2_4h_1x` / `funding_lag_delta_sr_4h`, `exK4h`, `exK1d`, Top-10-Day PnL Share & Ex-Top-10-Day SR, Ex-Top1/Ex-ETH/Ex-TRX 4h SR, Risk-Share Effective-N, `6/6` subperiods, Hard C0).
- **`mode_b_v2_module.py`**: Full Mode B v2.2 / v2.3 / v2.4 architecture (`with_v23_upgrades`, `with_v24_upgrades`, `MODE_B_V24_SQUEEZE_DEFENSE_FAM5`, `MODE_B_V24_EXTENDED_FAMILIES`).
- **`train_1h_v2_gpu.py`**: Drop-in Colab L4/T4 multi-GPU runner (`--v23-preset`, `--v24-preset`, `--include-fam5`, `--only-family`, `--assemble-from-ckpts`, automatic `metrics_v24_utc4h` + `MTF_4hModeA_1hModeBV24_DefensiveConvex`).
- **`colab_eval_v24_defensive.py`**: Standalone Colab CPU audit script (pre-2024 `train_2022` init-TO across all 5 v2.4 families + landed v2 checkpoints raw vs defensive overlay + convex MTF 4h+1h blends).
- **`colab_bench_spec.json`**: Machine-executable 8-job specification (`v3`, directly verified against `Opt-16`'s `_extract_cpu_cli_commands` parser: CPU runs ONLY `opt01_cpu_v24_defensive_mtf_and_utc4h_audit` + Phase-1 pytest; L4 GPU runs all 5 family training jobs + post-L4 assembly).
- **`test_mode_b_v24_fast.py`**: Ultra-fast synthetic-only (`T<=64, N<=6`, `<4s` on Mac) invariant suite covering every v2.4 mathematical property.

---

## 3. Recommended `Opt-16` Colab Execution Order

1. **Colab CPU Instant Audit (~55s total)**:
   - Run `opt01_cpu_full_pytest_and_init_to_audit` + `opt01_cpu_v24_defensive_mtf_and_utc4h_audit` from `colab_bench_spec.json`.
   - Inspect `colab_v24_defensive_audit.json`: verify all 5 v2.4 families pass `init_to_ann < 20.0`, `off_reb_brake_frac < 0.03`, `exact_fp32_zero == True`, and check raw vs defensive UTC 4h-compounded Sharpe / Top-10-Day / Ex-ETH / `26JulAug` on landed v2 checkpoints + MTF convex blends.
2. **Colab L4 GPU Pilot (Recommended Priority Order)**:
   - Launch `opt01_gpu_l4_mode_b_v24_fam4_squeeze_defense_nocrowd` (`Fam5` NoCrowd Anti-Squeeze) & `opt01_gpu_l4_mode_b_v24_fam0` (`Fam1`) first, followed by `fam1` (`Fam2`), `fam2` (`Fam3`), `fam3` (`Fam4`), and `opt01_gpu_l4_mode_b_v24_assemble_all5` (`allow_tf32=False` enforced in main + every worker).
