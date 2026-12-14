# Opt-04 Round 14 Summary — `V18AdaptiveRegBudget`, Temporal Outage Masking & Live 67/42 `EquivariantV17GrandActor` Compatibility Proof

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Compliance**: 100% Cloud Rule V4 compliant (`10/10` pure synthetic tests `T<=48, N<=8` in `5.40s`, zero `.npz` loads on Mac), 100% Live V17 API-Freeze compliant (frozen V17 modules untouched), `CLEAN_ZERO_FORBIDDEN_MATCHES`.  
> **Artifacts**: [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py), [HANDOFF_V18_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V18_OPT04.md), [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py).

---

## 1. Round 14 Capabilities

1. **`V18AdaptiveRegBudget` (`v18_domain_generalization.py`)**:
   - Directly encodes the core empirical lesson from Rounds 5B/6/7C (never let stacked auxiliary penalties overwhelm low-LR `4.5e-4` primary CVaR-SHAC gradients!):
     - Linear `warmup_frac = 0.15` ramp (`0 -> 1`),
     - Detached EMA primary-loss scale tracking (`ema_beta = 0.85`, `primary_scale_floor = 0.05`),
     - Hard detached magnitude-ratio cap (`L_aux_eff <= 0.25 * primary_scale`) preserving exact gradient direction and exact `0.00e+00` FP32 sign-evenness with **zero extra backward passes**.
2. **`MissingOIStructuredModalityDropoutV2.apply_to_temporal_seq(...)`**:
   - Coherently masks temporal attention history `[B, L_seq, N, D]` using the exact same split `(lsr_keep, oi_keep)` & Markov mid-episode outage cut `h_step >= outage_cut_step`, preventing `EquivariantV17GrandActor`'s temporal attention from peeking at pre-outage OI/LSR bars.
3. **Live 67-Odd / 42-Even `EquivariantV17GrandActor` Compatibility Proven**:
   - New tiny synthetic test (`B=4, N=8, L_seq=6, use_temporal=True`) verified **bit-exact `0.00e+00` FP32 sign-odd/even parity** across BOTH snapshot `(so, se)` AND temporal sequence `(seq_o, seq_e)` AND `actor_v17` output `mu`, with finite gradients across all `EquivariantV17GrandActor` parameters through `V18AdaptiveRegBudget`!

---

## 2. Verification Summary

- `py_compile`: **PASSED** on all 4 Python files.
- `pytest -v test_v18_and_r9_tiny.py`: **10/10 PASSED in 5.40s** (pure synthetic, zero `.npz` loads).
- Lockbox & audit hygiene: **`CLEAN_ZERO_FORBIDDEN_MATCHES`**.
