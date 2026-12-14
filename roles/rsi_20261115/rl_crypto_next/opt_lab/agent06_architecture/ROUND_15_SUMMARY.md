# Opt-06 Round 15 Summary (Sprint Iter 7 / V18.7): 4-Family Orthogonal V18 Colab Portfolio Spec

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Cloud Rule V4**: 100% compliant — `verify_v18_families_tiny()` completed in **`0.119s`** (`B=2, L=8, N=6`, zero `.npz` loads).  
**Live V17 API-Freeze**: `v17_arch.py` **100% untouched**.

---

## 4-Family Orthogonal V18 Ensemble (`v18_colab_families.py`, `SEEDS_V18_GPU` Disjoint from V15/V16/V17!)

| Family | Transfer / Cadence | Hard Sealing | Total Params vs V16 (`64,992`) | Odd / Q-Even | Perm Err | `±1e5` Sealed Leak | Min Q-Gap |
|---|---|---|---:|---:|---:|---:|---:|
| `Fam0_V18_Grand4Stream_u60` | `u60 -> u16`, `24h` | All 4 isolated (`cap_mom=0.45`) | **`33,809` (`-48.0%`)** | `0.00e+00` | `6.0e-8` | `0.00e+00` | `+0.1788` |
| `Fam1_V18_MomSealed_BasisNB_u16` | `u16`, `24h` | **Momentum HARD-SEALED** | **`33,630` (`-48.3%`)** | `0.00e+00` | `4.8e-8` | **`0.00e+00`** | `+0.1741` |
| `Fam2_V18_CarrySealed_NBComp_u60` | `u60 -> u16`, `24h` | **Carry HARD-SEALED** (`cap_mom=0.35`, `d12`) | **`22,066` (`-66.1%`)** | `0.00e+00` | `1.19e-7` | **`0.00e+00`** | `+0.1733` |
| `Fam3_V18_OISealed_Slow36h_u16` | `u16`, `36h` (`g_max=0.45`) | **Crowd/OI HARD-SEALED** | **`33,633` (`-48.3%`)** | `0.00e+00` | `3.7e-8` | **`0.00e+00`** | `+0.1741` |
