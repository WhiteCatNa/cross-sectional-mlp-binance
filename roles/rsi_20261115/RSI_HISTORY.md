# Recursive Self-Improvement (RSI) History

- **Updated**: 2026-11-21T22:54:11.965484+08:00
- **Current Champion**: `gen6_port_space_exec_rsi` (Neural M 1x: `1.8175`, Exec M 1x: `2.6571`)

## Diagnosed System Bottlenecks
- B1: Confounded ctx24 failure (rank_cost early stop vs F24_v2 features vs gamma=0.8 tail noise).
- B2: Slow ~60min blind TFT loop blocks rapid architecture/alpha search.
- B3: Pure neural sleeve is still 100% single-architecture TFT (14ch), leaving cross-coin attention and tabular cross-sectional trees/MLPs untapped.
- B4: Static equal weighting fails to adapt to regime skill shifts across 2024 vs 2025Sep_2026Aug; no causal online self-calibration or recursive error correction exists.

## Generation Ledger

| Gen | ID | Decision | Neural M 1x Sharpe (vs 1.673) | Neural M 2x | Subwindows (2024 / 25J-A / 25S-26A) | Exec M 1x (vhl15 / ms) | Bootstrap p (vs w16) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `gen0_diagnose` | **BASELINE_CALIBRATED** | 1.6734 | 1.5428 | 1.4073 / 2.8727 / 1.3038 | 2.5037 / 2.5468 | n/a |
| 1 | `gen1_mlp_and_blend` | **DISCARD** | 1.4165 | 1.2297 | 1.184 / 2.3298 / 1.0444 | 2.0143 / 2.0193 | 0.7635 |
| 2 | `gen2_causal_dual_scale_itransformer` | **DISCARD** | 1.4233 | 1.2997 | 1.3707 / 2.1003 / 1.0781 | 1.7486 / 1.6313 | 0.7785 |
| 3 | `gen3_online_meta_rsi` | **DISCARD** | 1.241 | 1.1008 | 1.2097 / 1.7762 / 0.9482 | 2.037 / 1.9403 | 0.891 |
| 4 | `gen4_smooth_itrans_rsi` | **DISCARD** | 1.4152 | 1.2819 | 1.2212 / 2.0761 / 1.2293 | 1.9362 / 1.9084 | 0.7605 |
| 5 | `gen5_self_gated_meta_rsi` | **DISCARD** | 1.3336 | 1.1686 | 1.3973 / 1.7481 / 1.0022 | 1.8282 / 1.8647 | 0.8835 |
| 6 | `gen6_port_space_exec_rsi` | **PROMOTE_CHAMPION** | 1.8175 | 1.7116 | 1.6783 / 2.586 / 1.2515 | 2.6571 / 2.6571 | 0.1835 |
| 7 | `gen7_smooth_mlp_port_rsi` | **KEEP_INSIGHT** | 1.7409 | 1.6437 | 1.588 / 2.6382 / 1.3246 | 2.4873 / 2.4873 | 0.3665 |
| 8 | `gen8_risk_throttled_port_rsi` | **KEEP_INSIGHT** | 1.8217 | 1.6992 | 1.7073 / 2.586 / 1.2196 | 2.6571 / 2.6571 | 0.1795 |
| 9 | `gen9_bear_neutral_risk_fix_rsi` | **KEEP_INSIGHT** | 1.8489 | 1.7425 | 1.4955 / 2.7763 / 1.465 | 2.3916 / 2.3916 | 0.2195 |
| 10 | `gen10_conviction_smooth_neutral_rsi` | **KEEP_INSIGHT** | 1.9881 | 1.8838 | 2.0458 / 2.5289 / 1.562 | 2.406 / 2.406 | 0.102 |
| 11 | `gen11_dual_universe_sleeve_rsi` | **KEEP_INSIGHT** | 1.9881 | 1.8838 | 2.0458 / 2.5289 / 1.562 | 2.43 / 2.43 | n/a |
| 12 | `gen12_sota_architecture_benchmark_rsi` | **KEEP_INSIGHT** | 1.5968 | 1.4763 | 0.0 / 0.0 / 0.0 | 2.4404 / 2.5182 | 0.5915 |
| 13 | `gen13_smooth_cross_mamba_rsi` | **KEEP_INSIGHT** | 1.4876 | 1.3809 | 1.4361 / 2.2859 / 0.9895 | 2.0528 / 2.0528 | 0.801 |
| 14 | `gen14_multi_arch_sota_portfolio_rsi` | **DISCARD** | 1.5897 | 1.512 | 1.2219 / 1.6652 / 1.8761 | 2.0177 / 2.0177 | 0.5855 |
| 15 | `gen15_unified_dual_universe_multi_arch_rsi` | **KEEP_INSIGHT** | 1.5897 | 1.512 | 1.2219 / 1.6652 / 1.8761 | 1.9135 / 1.9135 | n/a |
| 16 | `gen16_recursive_refinement_rsi` | **DISCARD** | 1.2723 | 1.1908 | 0.6935 / 1.3028 / 1.8342 | 1.5431 / 1.5431 | n/a |
| 17 | `gen17_pruned_orthogonal_ensemble_rsi` | **KEEP_INSIGHT** | 1.7071 | 1.6221 | 1.42 / 2.2578 / 1.4858 | 2.3511 / 2.3511 | n/a |

### Gen 0: `gen0_diagnose` (BASELINE_CALIBRATED)
- **Hypothesis**: Baseline calibration + isolated ctx24 gamma=1.0 vs 0.8 check.
- **Finding / Attribution**: width16 M 1x=1.6734, Iter7=2.5037, Iter8=2.5468. ctx24 g0.8=1.3585 vs g1.0=1.2952; 2025Sep_2026Aug tail gap confirmed (zscore=1.89 vs top3=1.42); resid_ir_1d vs width16=0.84.

### Gen 1: `gen1_mlp_and_blend` (DISCARD)
- **Hypothesis**: Fast CrossSectionalGatedMLP (X48) provides orthogonal tabular cross-sectional alpha.
- **Finding / Attribution**: MLP solo M 1x=0.9524 (trained in 176.3s); corr vs w16=0.821, resid_ir_1d=0.71; w16+MLP Neural M 1x=1.4165 (2025S-26A=1.0444), Exec MS=2.0193.

### Gen 2: `gen2_causal_dual_scale_itransformer` (DISCARD)
- **Hypothesis**: CausalDualScaleITransformer + 3-architecture cross-sectional blend breaks TFT ceiling.
- **Finding / Attribution**: iTrans solo M 1x=1.2996 (297.2s); corr vs w16=0.860, resid_ir_1d=0.77; w16+iTrans=1.4233; 3-arch blend=1.0885 (2025S-26A=0.4117, Exec MS=1.7456).

### Gen 3: `gen3_online_meta_rsi` (DISCARD)
- **Hypothesis**: Causal online meta-weighting + recursive residual correction improve regime adaptation.
- **Finding / Attribution**: Static4 M 1x=1.241 (MS=1.9403); OnlineMeta M 1x=1.2566 (MS=1.8619); OnlineMeta+Resid M 1x=1.2845 (MS=1.6856); weights={'w16': 0.4232, 'itrans': 0.2504, 'mlp': 0.1604, 'ctx24': 0.166}.

### Gen 4: `gen4_smooth_itrans_rsi` (DISCARD)
- **Hypothesis**: CausalSmoothITransformer cuts turnover toward <=0.08 while preserving complementary 2024 & 2025S-26A alpha.
- **Finding / Attribution**: SmoothITrans solo M 1x=1.0201 (MS=1.5335, top3_to=0.1164, autocorr=0.9940, resid_ir_1d=1.84, 503.7s); w16+Smooth blend M 1x=1.4152 (2025S-26A=1.2293, vhl15=1.9362, MS=1.9084, p_vs_w16=0.7605).

### Gen 5: `gen5_self_gated_meta_rsi` (DISCARD)
- **Hypothesis**: Anchor-preserving hybrid meta-RSI + IC self-gated residual corrector beat width16 without sacrificing 2025_JanAug.
- **Finding / Attribution**: Gen5 Meta M 1x=1.3336 (2025S-26A=1.0022, vhl15=1.8282, MS=1.8647); Gen5 Meta+SelfGatedResid M 1x=1.248 (2025S-26A=0.2508, vhl15=1.6729, MS=1.6011, p_vs_w16=0.894, p_vs_iter8=1.0); weights_M={'w16': 0.6587, 'smooth_itrans': 0.1397, 'itrans': 0.2015}.

### Gen 6: `gen6_port_space_exec_rsi` (PROMOTE_CHAMPION)
- **Hypothesis**: Portfolio-weight-space blending of w16 + EMA(MLP,0.35) + struct with vhl=15 maximizes Sharpe/Return and minimizes MDD.
- **Finding / Attribution**: PureNeural_PortMS M 1x=1.8175 (Ret=0.2824, MDD=-0.0376, 2x=1.7116, p_vs_w16=0.1835); Exec_Port(w16=0.8,MLP=0.2)_vhl15 M 1x=2.6571 (Ret=0.4534, MDD=-0.0261, 2x=2.4763, minSub=2.1075, p_vs_iter8=0.183, p_vs_iter7=0.149).

### Gen 7: `gen7_smooth_mlp_port_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Causally EWMA-smoothed X_sm72 GatedMLP with exec_loss_weight=0.40 reduces turnover and boosts portfolio-space Sharpe/MDD.
- **Finding / Attribution**: SmoothMLP solo M 1x=1.347 (top3_to=0.0664 vs Gen1 0.2094, autocorr=0.9987, 66.7s); w16+SmoothMLP Exec 1x=2.3514 (Ret=0.4097, MDD=-0.0273, 2x=2.175); w16+DualMLP Exec 1x=2.4873 (Ret=0.4267, MDD=-0.0284, 2x=2.3185, minSub=2.227, p_vs_iter8=0.6635); PN(w16+SmoothMLP)=1.7409.

### Gen 8: `gen8_risk_throttled_port_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Causal DD_Throttle & CorrThrottle cut drawdown while preserving/improving 1x & 2x Sharpe.
- **Finding / Attribution**: Base=gen6_w16_mlp, best=dd_plus_corr: PureNeural+DD 1x=1.8217 (MDD=-0.0403); dd_only 1x=2.6602/2x=2.494/MDD=-0.0258; corr_only 1x=2.6522/2x=2.482/MDD=-0.0249; dd+corr 1x=2.6571/2x=2.4752/MDD=-0.0245.

### Gen 9: `gen9_bear_neutral_risk_fix_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Causal BTC<MA50 dollar-neutral & vol-cut fix hidden +0.083 net-long bias and protect bear-market capital.
- **Finding / Attribution**: dollar_neutral (true market-neutral, mean_net=0.0187): M 1x=1.848/MDD=-0.0277; bear_dollar_neutral (BTC<MA50->net=0): M 1x=2.3916/Ret=0.3816/MDD=-0.0273; bear_vol_cut (BTC<MA50->net=0,vol=0.03): M 1x=2.3063/MDD=-0.0237.

### Gen 10: `gen10_conviction_smooth_neutral_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Zero-parameter no_reinflate / conviction_gate fix anti-conviction leverage blowup; dual_ma/cont_trend remove MA50 step cliff.
- **Finding / Attribution**: PN(w16_ms+DualMA+DD_Corr) M 1x=1.9881 (2x=1.8838, MDD=-0.0262, p_vs_w16=0.1020); unhedged_conv_gate=2.5713/2.3761 (MDD=-0.0264); cont_trend_conv_gate=2.406/MDD=-0.0234; cont_trend_no_reinflate=2.3839/MDD=-0.0211/minSub=1.891/TO=24.35x; dn_50_50_no_reinflate=1.9353/MDD=-0.0218.

### Gen 11: `gen11_dual_universe_sleeve_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Dual-Universe Sleeve Matching (w16@16c + struct@60c, survivorship-free, 9bps non-T1 slip) breaks 2.0+ true dollar-neutral Sharpe & cuts MDD below -1.8%.
- **Finding / Attribution**: du_20m_dn_conv_gate (TRUE DN, N=30.03): M 1x=2.0843/2x=1.903/MDD=-0.0219/TO=18.92x (p_vs_dn16=0.193); du_20m_dn_no_reinflate: 1x=2.0506/MDD=-0.0176/TO=13.32x; du_20m_dual_ma_no_reinflate: 1x=2.3021/MDD=-0.0186; du_50m_cont_conv_gate: 1x=2.43/2x=2.2524/Ret=0.3593.

### Gen 12: `gen12_sota_architecture_benchmark_rsi` (KEEP_INSIGHT)
- **Hypothesis**: 2024-2026 SOTA benchmark (TabM ICLR25, MASTER AAAI24, TimeMixer ICLR24, MambaStock 2026 SSM) vs w16/Iter8.
- **Finding / Attribution**: TimeMixer(ICLR24) best non-TFT SoloPN=1.5968/2x=1.4763 (4.6K params, corrW16=0.837); TabM(ICLR25) best M blend: ContCG=2.4404/MDD=-0.022, 16c DN=1.9997; MambaStock(2026 SSM) lowest corrW16=0.364 -> 16c DN=1.9658 AND ONLY positive bear model (SoloExCG +1.06%, BlendDN -0.16%, SoloPN -0.11%); MASTER(AAAI24) SoloPN=0.718 over-parameterized on N=16.

### Gen 13: `gen13_smooth_cross_mamba_rsi` (KEEP_INSIGHT)
- **Hypothesis**: F24_sm72 causal EWMA + zero-init CrossCoinAttn + smooth/cost loss slashes MambaStock turnover and improves 1x/2x & blend Sharpe.
- **Finding / Attribution**: SmoothCrossMamba solo PN 1x=0.4856/2x=0.1877/TO=45.41x (vs Gen12 MambaStock 0.9106/0.5353/64.16x), corr_w16=0.788, resid_ir_1d=-0.38, autocorr=0.9976, solo_exec_ms=1.3415, 25.0s; w16+Mamba blends: PN=1.4876, unhedged_vhl15=2.0528/2x=1.8745, cont_cg=1.9269, dn_nr=1.4066.

### Gen 14: `gen14_multi_arch_sota_portfolio_rsi` (DISCARD)
- **Hypothesis**: Portfolio-weight-space fusion of heterogeneous TFT + TabM + TimeMixer + SmoothCrossMamba + CausalRidge reduces variance and lifts PN/ContCG/DN.
- **Finding / Attribution**: Solos PN 1x: TabM=0.9879(corr=0.845), TimeMixer=1.4977(corr=0.872), Mamba=0.4856(corr=0.788), Ridge=1.2666(corr=0.659); PN_MultiArch(DualMA+DD_Corr)=1.5897/2x=1.512(MDD=-0.037); Unhedged_vhl15=2.0177/2x=1.855; ContCG=1.7583/MDD=-0.0533; DN_NR=1.2888/MDD=-0.0605; Ridge_DN_NR=1.1396/TO=11.58x.

### Gen 15: `gen15_unified_dual_universe_multi_arch_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Unified Gen11 Dual-Universe + Gen14 Multi-Arch Neural + Gen8 DD/Corr Throttle lifts True DN & all-weather Sharpe/MDD.
- **Finding / Attribution**: g15_du20m_dn_cg: 1x=1.4506/2x=1.3354/MDD=-0.0489/TO=14.98x (p_vs_g11=0.979); g15_du20m_dn_nr: 1x=1.5503/MDD=-0.0393; g15_du20m_dualma_nr: 1x=1.8739/MDD=-0.0281; g15_du50m_cont_cg: 1x=1.9135/2x=1.7642/MDD=-0.0379 (p_vs_g11=0.969).

### Gen 16: `gen16_recursive_refinement_rsi` (DISCARD)
- **Hypothesis**: Diagnostic-driven (subwindow_weakness) causal settled inv-vol + positive-skill portfolio weighting removes weak-model dilution in 2024.
- **Finding / Attribution**: Dynamic causal weights 2024={'w16': 0.238, 'w16_s': 0.1443, 'tabm': 0.1944, 'timemixer': 0.1367, 'mamba': 0.186, 'ridge': 0.1006} -> 25S-26A={'w16': 0.2783, 'w16_s': 0.2046, 'tabm': 0.1236, 'timemixer': 0.1347, 'mamba': 0.1112, 'ridge': 0.1476}; 16c PN=1.2723/2x=1.1908(MDD=-0.0544), 16c ContCG=1.5086(minSub=0.9951); DU20M_DN_CG=1.218(2024=0.4834, MDD=-0.0574); DU50M_ContCG=1.5431/2x=1.3925(minSub=0.5822, p_vs_g11=0.986).

### Gen 17: `gen17_pruned_orthogonal_ensemble_rsi` (KEEP_INSIGHT)
- **Hypothesis**: Pruned orthogonal trio (TimeMixer + EMA0.25(Ridge) + MambaStock12) at 30% with 70% w16 anchor lifts PN, DN & DU.
- **Finding / Attribution**: Ridge_ema25 corr=0.678/resid_ir=2.59; Mamba12 corr=0.652; 16c_PN=1.7071(MDD=-0.0363), 16c_U=2.3349/2x=2.1771, 16c_ContCG=2.073(minSub=1.8546); DU20M_DN_CG=1.6625(MDD=-0.0258, p_vs_g11=0.9765); DU20M_DN_NR=1.7735(MDD=-0.0167); DU50M_ContCG=2.3511/2x=2.201(p_vs_g11=0.6695).
