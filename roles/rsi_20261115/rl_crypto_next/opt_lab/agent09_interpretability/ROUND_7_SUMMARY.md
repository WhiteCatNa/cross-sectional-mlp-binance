# Opt-09 Round 7: Cross-Universe Economic-Law Universality (`U16` vs Disjoint `U44` vs `U60`) & `u60 -> u16` Domain-Shift Audit

> Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` & `u60_binance_4h_bundle.npz`, Charter Rule 2 compliant). `U44_Disjoint = U60 \ U16` shares **ZERO coins** with `U16`!

## 1. Are These Universal Binance Perp Market Laws (or Just a 16-Coin Fluke)?

| Factor | U16 21–23 (0x/1x) | U44 21–23 (0x/1x) | U16 24–26 (0x/1x) | U44 24–26 (0x/1x) | U60 24–26 (0x/1x) | Corr(U16, U44) |
|---|---|---|---|---|---|---:|
| F_CARRY | +1.14/+0.95 | +0.81/+0.58 | +1.70/+1.41 | +0.56/+0.26 | +1.52/+1.19 | +0.047 |
| F_BASIS_REV | +2.67/+0.67 | +1.13/-1.59 | +0.61/-1.70 | +0.57/-2.19 | +1.27/-1.78 | +0.040 |
| F_REV_24H | -2.21/-4.58 | +1.53/-1.07 | -1.57/-4.37 | +2.18/-0.82 | +0.23/-3.09 | +0.162 |
| F_MOM_7D | +1.81/+0.83 | -0.75/-1.95 | +1.59/+0.45 | +0.14/-1.08 | +1.39/+0.04 | +0.104 |
| F_MOM_21D | +1.25/+0.66 | -0.91/-1.69 | +1.11/+0.38 | +0.04/-0.72 | +0.80/-0.04 | +0.161 |
| F_IDIO_MOM | +1.78/+0.81 | -0.92/-2.07 | +1.50/+0.42 | +0.19/-1.06 | +1.26/-0.09 | +0.173 |
| F_CROWD_OI | +1.36/+1.04 | +0.37/-0.48 | +1.31/+0.52 | +0.90/-0.20 | +1.19/+0.06 | +0.282 |
| F_LOW_VOL_BETA | +0.18/-0.10 | +0.81/+0.43 | +0.78/+0.56 | +0.49/+0.04 | +1.15/+0.87 | +0.558 |

## 2. Zero-Parameter `Lin_Equal4Laws_PreStag8p5` Executed Across Disjoint Universes (`2024-01 .. 2026-08`)

- Cross-universe daily return correlation between `U16` and completely disjoint `U44`: **`+0.239`**.

| Universe | 0x SR | 1x SR | 2x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | PosCoins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| U16 | 1.95 | 1.77 | 1.60 | 11.28 | +14.0 | -5.20 | 2.70 | 30.5 | 1.97 | -1.97 | 11/16 |
| U44_Disjoint | 1.93 | 1.74 | 1.55 | 10.15 | +12.8 | -3.31 | 3.85 | 31.1 | 1.48 | +0.16 | 23/44 |
| U60_Full | 2.45 | 2.26 | 2.07 | 12.79 | +20.0 | -4.91 | 4.07 | 36.9 | 2.18 | -0.45 | 33/60 |

## 3. `u60 -> u16` Feature Domain-Shift Forensics (40 `X_odd` Channels)

- **40-Channel Cross-Sectional IC Profile Correlation (`U16` vs `U44`)**: 4h = **`+0.267`**, 24h = **`+0.629`**, 7d = **`+0.773`**.
- **Universe Microstructure Shift**: `U16` median ann vol = `61.6%`, 3.5σ squeeze rate = `0.228%`, BTC corr = `0.7147`; `U44_Disjoint` median ann vol = `80.1%`, 3.5σ squeeze rate = `0.164%`, BTC corr = `0.6313`.
- **Transfer Tag Counts**: `{'UNIVERSAL_STRONG_LAW': 15, 'TRANSFER_CONSISTENT': 13, 'DOMAIN_SIGN_FLIP_24H': 4, 'DOMAIN_SIGN_FLIP_7D': 2, 'WEAK_OR_NOISY': 6}`.

### Top Domain-Shifted / Sign-Flipped Features (`|IC_U16 - IC_U44|` Largest at 24h)

| Feature | IC 4h (U16 / U44) | IC 24h (U16 / U44) | IC 7d (U16 / U44) | Gap 24h | Transfer Verdict |
|---|---|---|---|---:|---|
| f_168_odd | -0.0123 / +0.0022 | -0.0309 / +0.0037 | -0.0843 / +0.0097 | -0.0346 | DOMAIN_SIGN_FLIP_24H |
| mom_2 | -0.0060 / -0.0399 | -0.0016 / -0.0289 | +0.0081 / -0.0071 | +0.0273 | DOMAIN_SIGN_FLIP_7D |
| mom_1 | -0.0063 / -0.0343 | +0.0012 / -0.0241 | +0.0074 / -0.0061 | +0.0253 | DOMAIN_SIGN_FLIP_24H |
| rk_f168 | -0.0131 / -0.0015 | -0.0305 / -0.0053 | -0.0794 / -0.0115 | -0.0251 | TRANSFER_CONSISTENT |
| ls_top_pos | -0.0166 / -0.0083 | -0.0413 / -0.0188 | -0.1076 / -0.0340 | -0.0226 | UNIVERSAL_STRONG_LAW |
| f_42_odd | -0.0141 / -0.0040 | -0.0334 / -0.0116 | -0.0819 / -0.0312 | -0.0218 | UNIVERSAL_STRONG_LAW |
| rk_m6 | -0.0039 / -0.0301 | -0.0063 / -0.0268 | +0.0087 / -0.0012 | +0.0205 | WEAK_OR_NOISY |
| f_last_odd | -0.0091 / -0.0021 | -0.0270 / -0.0071 | -0.0631 / -0.0207 | -0.0199 | UNIVERSAL_STRONG_LAW |
| rk_ls_top | -0.0125 / -0.0057 | -0.0326 / -0.0134 | -0.0915 / -0.0200 | -0.0192 | UNIVERSAL_STRONG_LAW |
| f_18_odd | -0.0142 / -0.0054 | -0.0317 / -0.0125 | -0.0875 / -0.0338 | -0.0191 | UNIVERSAL_STRONG_LAW |
| rk_m126 | +0.0103 / -0.0034 | +0.0234 / +0.0055 | +0.0500 / +0.0081 | +0.0180 | TRANSFER_CONSISTENT |
| mom_6 | -0.0032 / -0.0318 | -0.0072 / -0.0251 | +0.0070 / -0.0008 | +0.0179 | WEAK_OR_NOISY |

### Strongest Universal Transfer-Invariant Laws (`UNIVERSAL_STRONG_LAW`, Ranked by `|IC_7d_U16| + |IC_7d_U44|`)

| Feature | IC 24h (U16 / U44) | IC 7d (U16 / U44) | Transfer Verdict |
|---|---|---|---|
| ls_top_pos | -0.0413 / -0.0188 | -0.1076 / -0.0340 | UNIVERSAL_STRONG_LAW |
| ls_global | -0.0360 / -0.0243 | -0.0886 / -0.0443 | UNIVERSAL_STRONG_LAW |
| rk_f42 | -0.0358 / -0.0217 | -0.0826 / -0.0483 | UNIVERSAL_STRONG_LAW |
| f_18_odd | -0.0317 / -0.0125 | -0.0875 / -0.0338 | UNIVERSAL_STRONG_LAW |
| f_42_odd | -0.0334 / -0.0116 | -0.0819 / -0.0312 | UNIVERSAL_STRONG_LAW |
| rk_ls_top | -0.0326 / -0.0134 | -0.0915 / -0.0200 | UNIVERSAL_STRONG_LAW |
| f_last_odd | -0.0270 / -0.0071 | -0.0631 / -0.0207 | UNIVERSAL_STRONG_LAW |
| macd_3 | +0.0244 / +0.0148 | +0.0625 / +0.0163 | UNIVERSAL_STRONG_LAW |
| macd_2 | +0.0201 / +0.0138 | +0.0527 / +0.0221 | UNIVERSAL_STRONG_LAW |
| rk_prem6 | -0.0200 / -0.0177 | -0.0326 / -0.0312 | UNIVERSAL_STRONG_LAW |
| f_acc_odd | -0.0099 / -0.0121 | -0.0208 / -0.0359 | UNIVERSAL_STRONG_LAW |
| rk_m42 | +0.0179 / +0.0015 | +0.0373 / +0.0165 | UNIVERSAL_STRONG_LAW |
