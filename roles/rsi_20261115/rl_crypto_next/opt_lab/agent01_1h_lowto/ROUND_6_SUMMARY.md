# Opt-01 Round 6 Summary (Sprint Cycle 1): Mode B v2.4 — Strictly Defensive `max_mult<=1.0`, Anti-Squeeze & Anti-Concentration Architecture + UTC 4h-Compounded Reporting

- **Agent**: `Opt-01` (`1h Low-Turnover & Cost-Aware RL Architect`)
- **Cloud Rule V4 Strictly Enforced**: Zero heavy local Mac runs; verified via `py_compile` + synthetic-only `test_mode_b_v24_fast.py` (`T=48, N=6`, **`6/6 PASSED` in `3.90s`**, `0` warnings, `0` forbidden hits). All real-bundle CPU & Colab L4 GPU benchmarks exported to [`colab_bench_spec.json`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/colab_bench_spec.json) for **`Opt-16`**.

## 1. Mode B v2.4 Upgrades (`--v24-preset`, 100% Bit-Exact v2.2/v2.3 Signature Compatibility)

1. **Fixing `26JulAug` Squeeze Vulnerability & Blocking Pro-Cyclical Leverage (`mode_b_v2_module.py`, `mode_b_v24_defensive.py`)**:
   - **Strict Defensive Ceiling (`cap_mkt_mult_at_one=True`, `max_total_mult<=1.0`)**: Hard-clamps `m_mkt_t <= 1.0` inside `project_weights_1h_v2_torch` AND enforces `mult_t in [0.25, 1.00]` in `apply_causal_1h_v24_defensive_overlay` — **zero pro-cyclical `> 1.0` leverage amplification**.
   - **Zero-Param Anti-Squeeze Price Anchor Floor (`min_price_share=0.28`)**: Prevents 3-stream actors (`Fam1/Fam2`) from hiding `82%` in ultra-slow Crowd+Carry (`18%` Price) as observed in live L4 v2.1, while keeping sealed `Fam3` PureBasis untouched (`Price=0.0`) and preserving bit-exact `0.00e+00` FP32 sign-even parity.
   - **Convex Volatility-Cluster Tail Ceiling (`vol_cluster_cap_th=1.50, k=1.60, floor=0.35`)**: Exact `1.00` on calm bars, smoothly de-levers ONLY during acute short-squeeze / volatility-cluster bursts.

2. **Slashing Single-Coin (`ETH`/`TRX`) & Top-10-Day Concentration**:
   - **Differentiable Ex-Ante Single-Coin Risk-Share Cap (`cap_ex_ante_risk_share_torch`, `max_risk_share_cap=0.120`)**: Uses **Heavy-Side Proportional Zero-Centering** (caught & fixed naive uniform zero-centering which could re-inflate a capped coin!) — preserves exact `net == 0.0` and bit-exact `0.00e+00` FP32 sign-oddness while capping any dominant coin's vol-weighted risk share.
   - **In-Training LOO Top-1 Dominance Penalty (`w_loo_dom=1.50, loo_risk_cap=0.115`) + Risk-Share Breadth Floor (`hhi_free_frac=0.78`)**: Directly penalizes single-coin risk dominance and pushes Effective-N toward `>= 12.5/16`.
   - **In-Training Top-Day Temporal Gain-Concentration Penalty (`w_topday_conc=2.00`)**: Penalizes single-bar/top-day lottery-ticket return spikes in `[B, H]` net returns, fully included in exact `<1e-5` Bellman step-credit allocation.

3. **Apples-to-Apples UTC 4h-Compounded Reporting (`eval_1h_v24_metrics.py`, wired into `train_1h_v2_gpu.py`)**:
   - Every family and ensemble now reports **`metrics_v24_utc4h`** alongside native 1h metrics: exact UTC 4h-compounded `0x/1x/2x/3x` Sharpe (`bars_per_year=2190`), BE, Calmar, MDD, Newey-West HAC (lag=6) Sharpe & t-stat, `exK4h`, `exK1d`, **Top-10-Day PnL Share & Ex-Top-10-Day Sharpe**, **Ex-Top1 / Ex-ETH / Ex-TRX 4h Sharpe**, **Risk-Share Effective-N & Max Risk Share**, and `6/6` subperiods (`24H1..26JulAug` + `25SepDec` Bear).

## 2. Deliverables & Immediate Sprint Cycle 2 Plan
- New modules: `eval_1h_v24_metrics.py`, `mode_b_v24_defensive.py`, `test_mode_b_v24_fast.py`, `colab_bench_spec.json`.
- Updated modules: `mode_b_v2_module.py`, `train_1h_v2_gpu.py`.
- **Proceeding immediately to Sprint Cycle 2 (Round 7)**: (a) Add clean Colab evaluation script `colab_eval_v24_defensive.py` (replacing inline python command in `colab_bench_spec.json`); (b) add strictly causal `max_mult<=1.0` Vol-Matched MTF 4h+1h Defensive Combiner (`blend_mtf_4h_1h_defensive`) + 5th orthogonal anti-squeeze specialist family (`H1V2_Fam5_SqueezeDefense_PriceBasis_12h`, zero Crowd stream!); (c) expand synthetic stress tests (`-30%` ETH blowup + crowded squeeze reversal + MTF combiner invariants, `<2s` on Mac!).
