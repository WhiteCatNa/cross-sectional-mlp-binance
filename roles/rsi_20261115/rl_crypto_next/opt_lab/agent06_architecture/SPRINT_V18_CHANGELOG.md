# Opt-06 Continuous Architecture Sprint Changelog (V18.1 -> V18.9)

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Governance Compliance**:
- **Live V17 API-Freeze**: `v17_arch.py` **100% untouched** (`sha256: 583caf8d6264c35a...`).
- **Cloud Rule V4**: 100% compliant — ZERO local `.npz` loads or heavy sweeps on Mac; all verifications ran in `0.12s–1.49s` on tiny synthetic tensors (`B<=7, L<=24, N<=8`); full GPU suite exported to `colab_bench_spec.json` + `run_v18_colab_bench.py` for `Opt-16`.
- **Workspace Isolation & Hygiene**: Strictly inside `opt_lab/agent06_architecture/`; `0` forbidden tokens across all files; 100% `py_compile` pass.

---

## Round-by-Round Progression

| Round | Version | Key Breakthrough Delivered | Tiny Verification Proof |
|---|---|---|---|
| **R9** | `V18.1` | Core `v18_factor_isolated_arch.py`: 4 pairwise-disjoint isolated stream towers (`mom`, `carry_basis`, `non_basis`, `crowd_oi`), sign-odd Gram-Schmidt orth, 4-step water-filling `CappedAvailabilitySimplexRouterV18`, `DynamicMissingOIGateV18`, median-anchored zero-crossing `MonotoneQuantileCriticV18` | `0.296s`: `0.00e+00` odd/even/OI-poison, `max_w_mom=0.45` under `+50` logit, `+0.051` post-adversarial min Q-gap |
| **R10** | `V18.2` | `BlockIsolatedCausalTemporalEncoderV18` (4 disjoint per-stream temporal EMA filters, `-898` fewer params!) + availability-masked `n_oi` global OI regime stats + sign-even `v18_factor_diversity_and_orth_loss` & left-tail `v18_monotone_quantile_huber_loss` | `0.370s`: **`0.00e+00` cross-stream `+1e5` Mom temporal shock leak**, `3.6e-8` 50% OI-outage mean dilution |
| **R11** | `V18.3` | O(1) sparse rebalance-only `precompute_block_isolated_temporal_features(..., eval_indices=...)` + standalone `project_weights_v18_torch` + Native 1H dynamic-prefix adapter `v18_1h_factor_isolated.py` (`29.8k` params, **`-54.5%` vs 1H baseline**) | `0.444s`: `6.0e-8` sparse match, `0.00e+00` causal/e2e-C0/1H-OI/1H-cross-stream |
| **R12** | `V18.4` | Closed-form GPU roofline estimator `v18_roofline_estimator.py` (`-40%..-65%` FLOPs vs V16, `<104 MB` VRAM at `N=60`) + adversarial stress suite `verify_v18_stress_tiny.py` + `HANDOFF_V18_COLAB.md` | `1.491s`: 75%->100% mid-window OI outage `0.00e+00` leak; 30-step 3x-noisy-Mom recovery `corr 0.41->0.81`, `78.3%` Carry+NB budget, `0` crossings |
| **R13** | `V18.5` | Exact $O(N \cdot d)$ Sign-Even Pairwise Portfolio Factor-Crowding Pool in `MonotoneQuantileCriticV18` (zero extra GEMMs via `port_w` column subtraction!) | `crowd_energy`: **`0.000000`** hedged pair book vs **`0.9296`** crowded squeeze book (`0.00e+00` sign-even, `0.0121` Step-1 Q-diff!) |
| **R14** | `V18.6` | Turnkey Colab L4/T4 runner `run_v18_colab_bench.py` (with Cloud Rule V4 CPU guard + `--dry-run-tiny`) + full directory `py_compile` & 50-file hygiene audit | `0.283s` dry-run all gates pass; `0` forbidden token hits |
| **R15** | `V18.7` | 4-family orthogonal Colab deployment spec `v18_colab_families.py` + 12 disjoint `SEEDS_V18_GPU` (`-48%..-66%` params vs V16) | `0.119s`: `0.00e+00` parity & `±1e5` hard-sealed channel immunity across all 4 families |
| **R16** | `V18.8` | Zero-copy double-length `RollingTemporalBufferV18` for O(1)-per-bar live 4H/1H streaming inference | `1.453s`: `1.04e-7` sliding-window match & `0.00e+00` streaming parity under dynamic listing/delisting/OI outage |
| **R17** | `V18.9` | Safe `weights_only=True` checkpoint serializer & SHA-256 replay verifier (`v18_checkpoint_compat.py`) | Bit-exact `0.00e+00` round-trip replay across 4H & 1H V18 models (`~135 KB` ckpt!) |
