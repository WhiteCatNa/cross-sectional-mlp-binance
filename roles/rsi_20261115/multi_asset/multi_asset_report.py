"""Reproducible Multi-Asset Evolution Audit & Latest Flagship Portfolio Exporter.

Reads verified OOS benchmark JSON artifacts (V2-V28) under ``roles/rsi_20261115/runs/``,
runs quantitative integrity audits, summarizes the cross-version progression, and
exports consolidated JSON summary + flat CSV portfolio snapshots for production review.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

EVOLUTION_SPECS: list[tuple[str, str, str, str]] = [
    ("V2_Struct", "unified_98_v2_results.json", "1_Struct_Global98_RN", "0 (Rule)"),
    ("V3_Biased", "unified_98_v3_results.json", "3_V3_Neural_MacroTrend_98", "12K"),
    ("V4_OddSym", "unified_98_v4_results.json", "4_V4_OddSym_Neural_TS65_XS35", "12K"),
    ("V6_162A", "unified_162_v6_results.json", "4_Ens3Fam_NoCov_TS65", "5.3M"),
    ("V7_GlobalRN", "unified_120_v7_results.json", "8_Ens3Arch_Global120_RN", "5.35M"),
    ("V8_ClustMix", "unified_120_v8_results.json", "2_Fam2_ClusterMixer_850K", "1.11M"),
    ("V9_FiLM", "unified_120_v9_results.json", "2_FamB_FiLM_MacroAttn_1.6M", "1.80M"),
    ("V10_Ens3", "unified_120_v10_results.json", "7_Ens3Fam_V10_Master_45_45_10", "6.90M"),
    ("V10_GrandEns", "unified_120_v10_results.json", "10_GrandEns_V8_V9_V10_11M", "11.6M"),
    ("V11_RegimeMoE", "unified_120_v11_results.json", "3_Fam3_RegimeMoE_FiLM", "3.07M"),
    ("V11_Ens4", "unified_120_v11_results.json", "6_Ens4Fam_V11_Master_45_45", "11.2M"),
    ("V11_BetaCap18", "unified_120_v11_results.json", "8_Ens4Fam_V11_BetaCap18", "11.2M"),
    ("V11_MegaEns", "unified_120_v11_results.json", "9_MegaEns_V8_V11_18M", "18.0M+"),
    ("V12_CleanFiLM", "unified_120_v12_results.json", "1_Fam1_CleanFiLM", "2.63M"),
    ("V12_Ens4", "unified_120_v12_results.json", "7_Ens4Fam_V12_Master_45_45_10", "11.0M"),
    ("V12_TriStatMoE", "unified_120_v12_results.json", "3_Fam3_TriStat_MoE", "3.06M"),
    ("V13_SuperEns", "unified_120_v13_results.json", "10_SuperEns_V12_V13_20M", "20.0M+"),
    ("V13_HierTriStat", "unified_120_v13_results.json", "4_Fam4_HierTriStat", "2.82M"),
    ("V13_TriStatMoE", "unified_120_v13_results.json", "2_Fam2_TriStatMoE_Clean", "3.06M"),
    ("V15_HierTriMoE", "unified_120_v15_results.json", "2_Fam2_CleanHier_MoE", "3.35M"),
    ("V15_CausalMeta", "unified_120_v15_results.json", "13_Ens4Fam_V15_CausalMeta", "13.0M"),
    ("V15_HierTriMoE_EMA05", "unified_120_v15_results.json", "6_Fam2_EMA05", "3.35M"),
    ("V16_CausalMeta", "unified_120_v16_results.json", "15_Ens4_V16_CausalMeta_RiskBal_EMA045", "12.6M"),
    ("V16_Ens4_RiskBal", "unified_120_v16_results.json", "12_Ens4_V16_RiskBal_50_35_15_EMA05", "12.6M"),
    ("V16_HierTriMoE_EMA05", "unified_120_v16_results.json", "6_Fam2_HierTriMoE_EMA05", "3.35M"),
    ("V17_Ens4_EMA045", "unified_120_v17_results.json", "11_Ens4_V17_EMA045", "16.0M"),
    ("V17_SuperApex42S_Meta", "unified_120_v17_results.json", "22_Ens7_V16V17_SuperApex42S_CausalMeta_EMA05", "25.2M"),
    ("V17_HierTriAttnMoE_EMA05", "unified_120_v17_results.json", "2_FamB_HierTriAttnMoE_EMA05", "4.04M"),
    ("V18_Fam1_Disjoint", "unified_120_v18_results.json", "1_Fam1_HierTriAttnMoE_EMA05", "4.04M"),
    ("V18_ApexDuo_RiskBal", "unified_120_v18_results.json", "24_ApexDuo_V16F2_V17FB_RiskBal_EMA05", "7.39M"),
    ("V18_FamB1_12Seed", "unified_120_v18_results.json", "20_FamB1_12Seed_HierTriAttnMoE_EMA05", "4.04M"),
    ("V19_ApexQuad32S_FP32", "unified_120_v19_results.json", "24_ApexQuad_FP32_32S_EMA045", "16.3M"),
    ("V19_Fam1_RB_FP32", "unified_120_v19_results.json", "13_Fam1_RB_EMA05", "3.35M"),
    ("V20_Ens4_32S_EMA045", "unified_120_v20_results.json", "18_V20_Ens4_32S_EMA045", "14.1M"),
    ("V20_DualScaleIC_EMA045", "unified_120_v20_results.json", "15_Fam3_DualScaleIC_EMA045", "3.84M"),
    ("V20_RegimeGated_EMA045", "unified_120_v20_results.json", "14_Fam2_RegimeGated_EMA045", "3.52M"),
    ("V21_TokRegMix_EMA045", "unified_120_v21_results.json", "7_Fam3_TokRegMix_EMA045", "3.52M"),
    ("V21_RegGateDual_EMA045", "unified_120_v21_results.json", "6_Fam2_RegGateDual_EMA045", "4.10M"),
    ("V21_RegGateDual_CorrAdp", "unified_120_v21_results.json", "18_Fam2_RegGateDual_CorrAdp", "4.10M"),
    ("V22_WtEns_Elite11_88S", "unified_120_v22_results.json", "31_WtEns_Elite11_88S_Hyb7030", "15.2M (88S)"),
    ("V22_TokRegDual_EMA045", "unified_120_v22_results.json", "1_Fam1_TokRegDual_EMA045", "4.10M"),
    ("V22_TokRegDual_CorrAdp", "unified_120_v22_results.json", "5_Fam1_TokRegDual_CorrAdp", "4.10M"),
    ("V22_Core6_48S_CausalMeta", "unified_120_v22_results.json", "26_WtEns_Core6_48S_CausalMeta", "22.9M (48S)"),
    ("V23_TokRegDual_CorrAdp", "unified_120_v23_results.json", "5_Fam1_TokRegDual_Disj8_CorrAdp", "4.10M"),
    ("V23_TokRegDual_IC12_PilAdp", "unified_120_v23_results.json", "10_Fam2_TokRegDual_IC12_PilAdp", "4.10M"),
    ("V23_Elite15_120S_PilHybVol", "unified_120_v23_results.json", "39_WtEns_Elite15_120S_PilHyb6040_Vol", "16.7M (120S)"),
    ("V23_Elite15_120S_PilAdp", "unified_120_v23_results.json", "36_WtEns_Elite15_120S_PilAdp", "16.7M (120S)"),
    ("V24_WtEns_32S_ClustMeta", "unified_120_v24_results.json", "WtEns_V24_32S_ClustMeta", "16.4M (32S)"),
    ("V24_IC18_RegDrop_ClustAdp", "unified_120_v24_results.json", "Fam2_TokRegDual_IC18_RegDrop_ClustAdp", "4.10M"),
    ("V24_ClustSkip_ClustAdp", "unified_120_v24_results.json", "Fam4_TokRegDual_ClustSkip_IC12_ClustAdp", "4.12M"),
    ("V24_ClustSkip_ClustBlkCorr", "unified_120_v24_results.json", "Fam4_TokRegDual_ClustSkip_IC12_ClustBlockCorr", "4.12M"),
    ("V25_Fam1_RiskCost_PilNet", "unified_120_v25_results.json", "Fam1_TokRegDual_RiskCost_PilNet", "4.22M"),
    ("V25_Fam3_EvenFactorAttn_PilNet", "unified_120_v25_results.json", "Fam3_EvenFactorAttn_HierMix_PilNet", "4.14M"),
    ("V25_32S_PilNet", "unified_120_v25_results.json", "WtEns_V25_32S_PilNet", "16.74M (32S)"),
    ("V25_64S_Warm_PilNet", "unified_120_v25_results.json", "WtEns_AllWarm_64S_PilNet", "33.17M (64S)"),
    ("V26_32S_PilNet", "unified_120_v26_results.json", "WtEns_V26_32S_PilNet", "16.26M (32S)"),
    ("V26_32S_PilNet_BlkCorr", "unified_120_v26_results.json", "WtEns_V26_32S_PilNet_BlockCorr", "16.26M (32S)"),
    ("V26_32S_CausalMeta", "unified_120_v26_results.json", "WtEns_V26_32S_CausalMeta_PilNetBlk", "16.26M (32S)"),
    ("V26_EvenFactor_ClustSkip_PilNet", "unified_120_v26_results.json", "Fam2_EvenFactorAttn_ClustSkip_IC18_PilNet", "4.01M (8S)"),
    ("V26_EvenFactor_ClustSkip_BlkCorr", "unified_120_v26_results.json", "Fam2_EvenFactorAttn_ClustSkip_IC18_PilNet_BlockCorr", "4.01M (8S)"),
    ("V27_32S_PilNet", "unified_120_v27_results.json", "WtEns_V27_32S_PilNet", "17.17M (32S)"),
    ("V27_32S_PilNet_BlkCorr", "unified_120_v27_results.json", "WtEns_V27_32S_PilNet_BlockCorr", "17.17M (32S)"),
    ("V27_32S_PilNet_BlkDiag", "unified_120_v27_results.json", "WtEns_V27_32S_PilNet_BlockDiag", "17.17M (32S)"),
    ("V27_EvenFactorPool_48S_Meta", "unified_120_v27_results.json", "WtEns_EvenFactorPool_48S_CausalMeta_PilNetBlk", "25.19M (48S)"),
    ("V27_MultiResEvenFactor_BlkDiag", "unified_120_v27_results.json", "Fam3_MultiResEvenFactor_ClustSkip_PilNet_BlockDiag", "4.42M (8S)"),
    ("V27_MultiResEvenFactor_ClustBlkCorr", "unified_120_v27_results.json", "Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr", "4.42M (8S)"),
    ("V28_32S_PilNet", "unified_120_v28_results.json", "WtEns_V28_32S_PilNet", "18.53M (32S)"),
    ("V28_32S_ClustBlkDiag", "unified_120_v28_results.json", "WtEns_V28_32S_ClustBlockDiag", "18.53M (32S)"),
    ("V28_MultiRes40S_PilNet_BlkDiag", "unified_120_v28_results.json", "WtEns_MultiResPool_40S_PilNet_BlockDiag", "22.94M (40S)"),
    ("V28_MultiRes40S_Hyb6040", "unified_120_v28_results.json", "WtEns_MultiResPool_40S_Hyb6040_PilNet_ClustBlkDiag", "22.94M (40S)"),
    ("V28_MultiRes3L_PilNet_BlkDiag", "unified_120_v28_results.json", "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet_BlockDiag", "4.72M (8S)"),
    ("V28_MultiRes3L_PilNet", "unified_120_v28_results.json", "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet", "4.72M (8S)"),
]

FLAGSHIP_CANDIDATES: list[tuple[str, str, str]] = [
    ("V28_MultiRes3L_PilNet_4.7M", "unified_120_v28_results.json", "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet"),
    ("V28_MultiRes3L_BlkDiag_4.7M", "unified_120_v28_results.json", "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet_BlockDiag"),
    ("V28_MultiRes40S_Hyb6040", "unified_120_v28_results.json", "WtEns_MultiResPool_40S_Hyb6040_PilNet_ClustBlkDiag"),
    ("V28_WtEns_32S_ClustBlkDiag", "unified_120_v28_results.json", "WtEns_V28_32S_ClustBlockDiag"),
    ("V27_MultiResEvenFactor_ClustBlkCorr_4.4M", "unified_120_v27_results.json", "Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr"),
    ("V27_MultiResEvenFactor_BlkDiag_4.4M", "unified_120_v27_results.json", "Fam3_MultiResEvenFactor_ClustSkip_PilNet_BlockDiag"),
    ("V27_EvenFactorPool_48S_CausalMeta", "unified_120_v27_results.json", "WtEns_EvenFactorPool_48S_CausalMeta_PilNetBlk"),
    ("V27_WtEns_32S_PilNet", "unified_120_v27_results.json", "WtEns_V27_32S_PilNet"),
    ("V26_EvenFactor_ClustSkip_BlkCorr_4.0M", "unified_120_v26_results.json", "Fam2_EvenFactorAttn_ClustSkip_IC18_PilNet_BlockCorr"),
    ("V26_EvenFactor_ClustSkip_PilNet_4.0M", "unified_120_v26_results.json", "Fam2_EvenFactorAttn_ClustSkip_IC18_PilNet"),
    ("V26_WtEns_32S_PilNet", "unified_120_v26_results.json", "WtEns_V26_32S_PilNet"),
    ("V24_ClustSkip_ClustBlkCorr_4.1M", "unified_120_v24_results.json", "Fam4_TokRegDual_ClustSkip_IC12_ClustBlockCorr"),
    ("V24_IC18_RegDrop_ClustAdp_4.1M", "unified_120_v24_results.json", "Fam2_TokRegDual_IC18_RegDrop_ClustAdp"),
    ("V24_WtEns_32S_ClustMeta", "unified_120_v24_results.json", "WtEns_V24_32S_ClustMeta"),
    ("V23_Elite15_120S_PilAdp", "unified_120_v23_results.json", "36_WtEns_Elite15_120S_PilAdp"),
    ("V23_Elite15_120S_PilHybVol", "unified_120_v23_results.json", "39_WtEns_Elite15_120S_PilHyb6040_Vol"),
    ("V23_TokRegDual_CorrAdp_4.1M", "unified_120_v23_results.json", "5_Fam1_TokRegDual_Disj8_CorrAdp"),
    ("V22_Core6_48S_CausalMeta", "unified_120_v22_results.json", "26_WtEns_Core6_48S_CausalMeta"),
    ("V22_TokRegDual_4.1M", "unified_120_v22_results.json", "1_Fam1_TokRegDual_EMA045"),
    ("V22_Elite11_88S_Hyb7030", "unified_120_v22_results.json", "31_WtEns_Elite11_88S_Hyb7030"),
    ("V21_RegGateDual_CorrAdp_4.1M", "unified_120_v21_results.json", "18_Fam2_RegGateDual_CorrAdp"),
    ("V21_RegGateDual_EMA045_4.1M", "unified_120_v21_results.json", "6_Fam2_RegGateDual_EMA045"),
    ("V20_RegimeGated_3.52M", "unified_120_v20_results.json", "14_Fam2_RegimeGated_EMA045"),
    ("V20_DualScaleIC_3.84M", "unified_120_v20_results.json", "15_Fam3_DualScaleIC_EMA045"),
    ("V19_Fam1_RB_FP32_3.35M", "unified_120_v19_results.json", "13_Fam1_RB_EMA05"),
    ("V19_ApexQuad32S_FP32_16.3M", "unified_120_v19_results.json", "24_ApexQuad_FP32_32S_EMA045"),
    ("V18_FamB1_12Seed_4.0M", "unified_120_v18_results.json", "20_FamB1_12Seed_HierTriAttnMoE_EMA05"),
    ("V18_ApexDuo_RiskBal_7.4M", "unified_120_v18_results.json", "24_ApexDuo_V16F2_V17FB_RiskBal_EMA05"),
    ("V17_HierTriAttnMoE_4.0M", "unified_120_v17_results.json", "2_FamB_HierTriAttnMoE_EMA05"),
    ("V17_SuperApex42S_Meta_25.2M", "unified_120_v17_results.json", "22_Ens7_V16V17_SuperApex42S_CausalMeta_EMA05"),
    ("V16_HierTriMoE_EMA05_3.3M", "unified_120_v16_results.json", "6_Fam2_HierTriMoE_EMA05"),
    ("V16_Ens4_RiskBal_12.6M", "unified_120_v16_results.json", "12_Ens4_V16_RiskBal_50_35_15_EMA05"),
    ("V15_HierTriMoE_EMA05_3.3M", "unified_120_v15_results.json", "6_Fam2_EMA05"),
    ("V15_CausalMeta_13M", "unified_120_v15_results.json", "13_Ens4Fam_V15_CausalMeta"),
    ("V13_TriStatMoE_3.1M", "unified_120_v13_results.json", "2_Fam2_TriStatMoE_Clean"),
    ("V13_HierTriStat_2.8M", "unified_120_v13_results.json", "4_Fam4_HierTriStat"),
    ("V11_MegaEns_18M", "unified_120_v11_results.json", "9_MegaEns_V8_V11_18M"),
    ("V12_TriStatMoE_3.1M", "unified_120_v12_results.json", "3_Fam3_TriStat_MoE"),
    ("V11_RegimeMoE_3.1M", "unified_120_v11_results.json", "3_Fam3_RegimeMoE_FiLM"),
    ("V10_GrandEns_11.6M", "unified_120_v10_results.json", "10_GrandEns_V8_V9_V10_11M"),
    ("V9_FiLM_MacroAttn_1.8M", "unified_120_v9_results.json", "2_FamB_FiLM_MacroAttn_1.6M"),
]


def _load_json_cached(runs_dir: Path, cache: dict[str, dict[str, Any]], file_name: str) -> dict[str, Any]:
    if file_name not in cache:
        cache[file_name] = json.loads((runs_dir / file_name).read_text(encoding="utf-8"))
    return cache[file_name]


def _extract_row(stage: str, file_name: str, model_key: str, params_label: str, doc: dict[str, Any]) -> dict[str, Any]:
    model = doc["models"][model_key]
    c1 = model["cost1"]
    c2 = model["cost2"]
    sub = {k: float(v["sharpe"]) for k, v in c1.get("subwindows", {}).items()}
    yearly = {k: float(v["sharpe"]) for k, v in c1.get("yearly_sharpe", {}).items()}
    return {
        "stage": stage,
        "source_file": file_name,
        "model_key": model_key,
        "params_label": params_label,
        "n_assets": int(doc.get("n_assets", 0)),
        "sharpe_1x": float(c1["sharpe"]),
        "sharpe_2x": float(c2["sharpe"]),
        "alpha_sharpe_ex_spy": float(c1["alpha_sharpe_ex_spy"]) if c1.get("alpha_sharpe_ex_spy") is not None else None,
        "alpha_tstat_ex_spy": float(c1["alpha_tstat_ex_spy"]) if c1.get("alpha_tstat_ex_spy") is not None else None,
        "beta_spy": float(c1["beta_spy"]) if c1.get("beta_spy") is not None else None,
        "ann_ret_pct": float(c1["ann_ret_pct"]),
        "tot_ret_pct": float(c1["tot_ret_pct"]),
        "mdd_pct": float(c1["mdd_pct"]),
        "calmar": float(c1["calmar"]),
        "ann_to_x": float(c1["ann_to_x"]),
        "win_mo_pct": float(c1["win_mo_pct"]),
        "psr_gt0": float(c1["psr_gt0"]) if c1.get("psr_gt0") is not None else None,
        "boot_sr_ci95": [float(x) for x in c1["boot_sr_ci95"]] if c1.get("boot_sr_ci95") is not None else None,
        "subwindows": sub,
        "yearly_sharpe": yearly,
        "class_attr": model.get("class_attr", {}),
        "cluster_attr": model.get("cluster_attr", {}),
    }


def build_flagship_report(runs_dir: Path) -> dict[str, Any]:
    """Build V2-V28 evolution metrics, flagship portfolios, and integrity audit checks."""
    cache: dict[str, dict[str, Any]] = {}
    evolution: list[dict[str, Any]] = []
    for stage, file_name, model_key, params_label in EVOLUTION_SPECS:
        doc = _load_json_cached(runs_dir, cache, file_name)
        evolution.append(_extract_row(stage, file_name, model_key, params_label, doc))

    by_stage = {row["stage"]: row for row in evolution}
    flagship_portfolios: dict[str, dict[str, Any]] = {}
    max_abs_weight = 0.0
    for label, file_name, model_key in FLAGSHIP_CANDIDATES:
        doc = _load_json_cached(runs_dir, cache, file_name)
        model = doc["models"][model_key]
        longs = list(model.get("top_longs", []))
        shorts = list(model.get("top_shorts", []))
        for _, _, w in longs + shorts:
            max_abs_weight = max(max_abs_weight, abs(float(w)))
        flagship_portfolios[label] = {
            "source_file": file_name,
            "model_key": model_key,
            "latest_date": model.get("latest_date"),
            "sharpe_1x": float(model["cost1"]["sharpe"]),
            "sharpe_2x": float(model["cost2"]["sharpe"]),
            "alpha_sharpe_ex_spy": float(model["cost1"]["alpha_sharpe_ex_spy"]),
            "top_longs": longs,
            "top_shorts": shorts,
        }

    all_finite = all(
        math.isfinite(r["sharpe_1x"]) and math.isfinite(r["sharpe_2x"]) and math.isfinite(r["ann_ret_pct"])
        for r in evolution
    )
    cost_monotone = all(r["sharpe_2x"] <= r["sharpe_1x"] + 1e-9 for r in evolution)
    v9 = by_stage["V9_FiLM"]
    grand = by_stage["V10_GrandEns"]
    v11_mega = by_stage["V11_MegaEns"]
    v12_tri = by_stage["V12_TriStatMoE"]
    v13_tri = by_stage["V13_TriStatMoE"]
    v15_champ = by_stage["V15_HierTriMoE_EMA05"]
    v15_meta = by_stage["V15_CausalMeta"]
    v16_champ = by_stage["V16_HierTriMoE_EMA05"]
    v16_ens = by_stage["V16_Ens4_RiskBal"]
    v17_attn = by_stage["V17_HierTriAttnMoE_EMA05"]
    v17_meta = by_stage["V17_SuperApex42S_Meta"]
    v18_12s = by_stage["V18_FamB1_12Seed"]
    v18_duo = by_stage["V18_ApexDuo_RiskBal"]
    v19_f1 = by_stage["V19_Fam1_RB_FP32"]
    v19_q32 = by_stage["V19_ApexQuad32S_FP32"]
    v20_rg = by_stage["V20_RegimeGated_EMA045"]
    v20_ds = by_stage["V20_DualScaleIC_EMA045"]
    v21_rg = by_stage["V21_RegGateDual_EMA045"]
    v21_adp = by_stage["V21_RegGateDual_CorrAdp"]
    v22_trd = by_stage["V22_TokRegDual_EMA045"]
    v22_meta = by_stage["V22_Core6_48S_CausalMeta"]
    v22_e11 = by_stage["V22_WtEns_Elite11_88S"]
    v23_cal = by_stage["V23_TokRegDual_CorrAdp"]
    v23_hyb = by_stage["V23_Elite15_120S_PilHybVol"]
    v23_pil = by_stage["V23_Elite15_120S_PilAdp"]
    v24_meta = by_stage["V24_WtEns_32S_ClustMeta"]
    v24_ic18 = by_stage["V24_IC18_RegDrop_ClustAdp"]
    v24_skip = by_stage["V24_ClustSkip_ClustAdp"]
    v24_cbc = by_stage["V24_ClustSkip_ClustBlkCorr"]
    pilnet32 = by_stage["V26_32S_PilNet"]
    block32 = by_stage["V26_32S_PilNet_BlkCorr"]
    meta32 = by_stage["V26_32S_CausalMeta"]
    pilnet8 = by_stage["V26_EvenFactor_ClustSkip_PilNet"]
    block8 = by_stage["V26_EvenFactor_ClustSkip_BlkCorr"]
    v27_pil32 = by_stage["V27_32S_PilNet"]
    v27_blk32 = by_stage["V27_32S_PilNet_BlkCorr"]
    v27_diag32 = by_stage["V27_32S_PilNet_BlkDiag"]
    v27_ef48 = by_stage["V27_EvenFactorPool_48S_Meta"]
    v27_f3_diag = by_stage["V27_MultiResEvenFactor_BlkDiag"]
    v27_f3_cbc = by_stage["V27_MultiResEvenFactor_ClustBlkCorr"]
    v28_pil32 = by_stage["V28_32S_PilNet"]
    v28_cbd32 = by_stage["V28_32S_ClustBlkDiag"]
    v28_mr40_bd = by_stage["V28_MultiRes40S_PilNet_BlkDiag"]
    v28_mr40_hyb = by_stage["V28_MultiRes40S_Hyb6040"]
    v28_f2_bd = by_stage["V28_MultiRes3L_PilNet_BlkDiag"]
    v28_f2_pil = by_stage["V28_MultiRes3L_PilNet"]

    def positive_years(row):
        yearly = row["yearly_sharpe"]
        return len(yearly) == 8 and all(sr > 0 for sr in yearly.values())

    def positive_pillars(row):
        pillars = row["class_attr"]
        return pillars.keys() == {"global_futures", "us_equities", "global_etfs", "crypto_majors"} and all(
            pillar["tot_ret_pct"] > 0 for pillar in pillars.values()
        )

    audit_checks = {
        "all_evolution_rows_present": len(evolution) == len(EVOLUTION_SPECS),
        "all_metrics_finite": all_finite,
        "cost_2x_not_exceed_1x": cost_monotone,
        "v9_film_sharpe_gt_1_10": v9["sharpe_1x"] > 1.10,
        "v10_grand_sharpe_gt_1_10": grand["sharpe_1x"] > 1.10,
        "v10_grand_psr_gt_0_99": (grand["psr_gt0"] or 0.0) > 0.99,
        "v10_grand_alpha_tstat_gt_2": (grand["alpha_tstat_ex_spy"] or 0.0) > 2.0,
        "v11_mega_sharpe_gt_1_15": v11_mega["sharpe_1x"] > 1.15,
        "v11_mega_psr_gt_0_999": (v11_mega["psr_gt0"] or 0.0) > 0.999,
        "v11_mega_alpha_tstat_gt_2_3": (v11_mega["alpha_tstat_ex_spy"] or 0.0) > 2.3,
        "v12_tristat_moe_sharpe_gt_1_10": v12_tri["sharpe_1x"] > 1.10,
        "v12_tristat_moe_alpha_tstat_gt_2_2": (v12_tri["alpha_tstat_ex_spy"] or 0.0) > 2.2,
        "v13_tristat_moe_sharpe_gt_1_25": v13_tri["sharpe_1x"] > 1.25,
        "v13_tristat_moe_psr_gt_0_9995": (v13_tri["psr_gt0"] or 0.0) > 0.9995,
        "v13_tristat_moe_alpha_tstat_gt_2_8": (v13_tri["alpha_tstat_ex_spy"] or 0.0) > 2.8,
        "v15_tristat_ema05_sharpe_gt_1_28": v15_champ["sharpe_1x"] > 1.28,
        "v15_tristat_ema05_2x_sharpe_gt_1_23": v15_champ["sharpe_2x"] > 1.23,
        "v15_tristat_ema05_psr_gt_0_9995": (v15_champ["psr_gt0"] or 0.0) > 0.9995,
        "v15_causal_meta_calmar_gt_0_88": v15_meta["calmar"] > 0.88,
        "v16_champ_sharpe_gt_1_38": v16_champ["sharpe_1x"] > 1.38,
        "v16_champ_2x_sharpe_gt_1_33": v16_champ["sharpe_2x"] > 1.33,
        "v16_champ_alpha_tstat_gt_3": (v16_champ["alpha_tstat_ex_spy"] or 0.0) > 3.0,
        "v16_champ_calmar_gt_0_90": v16_champ["calmar"] > 0.90,
        "v16_ens4_riskbal_sharpe_gt_1_25": v16_ens["sharpe_1x"] > 1.25,
        "v17_attnm_sharpe_gt_1_38": v17_attn["sharpe_1x"] > 1.38,
        "v17_attnm_alpha_tstat_gt_3_1": (v17_attn["alpha_tstat_ex_spy"] or 0.0) > 3.1,
        "v17_attnm_calmar_gt_0_98": v17_attn["calmar"] > 0.98,
        "v17_attnm_all_4_pillars_pos": all(
            float(v.get("tot_ret_pct", 0.0)) > 0.0 for v in v17_attn["class_attr"].values()
        ),
        "v17_superapex42_meta_sharpe_gt_1_25": v17_meta["sharpe_1x"] > 1.25,
        "v18_12seed_sharpe_gt_1_28": v18_12s["sharpe_1x"] > 1.28,
        "v18_12seed_2x_sharpe_gt_1_22": v18_12s["sharpe_2x"] > 1.22,
        "v18_12seed_all_4_pillars_pos": all(
            float(v.get("tot_ret_pct", 0.0)) > 0.0 for v in v18_12s["class_attr"].values()
        ),
        "v18_apexduo_rb_bear_gt_2_2": (
            float(v18_duo["subwindows"]["2022_Bear"]) > 2.2
        ),
        "v19_fam1_rb_sharpe_gt_1_29": v19_f1["sharpe_1x"] > 1.29,
        "v19_fam1_rb_all_4_pillars_pos": all(
            float(v.get("tot_ret_pct", 0.0)) > 0.0 for v in v19_f1["class_attr"].values()
        ),
        "v19_fam1_rb_all_8_years_pos": (
            len(v19_f1["yearly_sharpe"]) == 8
            and all(float(v) > 0.0 for v in v19_f1["yearly_sharpe"].values())
        ),
        "v19_quad32_all_4_pillars_pos": all(
            float(v.get("tot_ret_pct", 0.0)) > 0.0 for v in v19_q32["class_attr"].values()
        ),
        "v20_reggated_sharpe_gt_1_32": v20_rg["sharpe_1x"] > 1.32,
        "v20_reggated_2x_sharpe_gt_1_28": v20_rg["sharpe_2x"] > 1.28,
        "v20_reggated_all_8_years_pos": (
            len(v20_rg["yearly_sharpe"]) == 8
            and all(float(v) > 0.0 for v in v20_rg["yearly_sharpe"].values())
        ),
        "v20_dualscale_all_4_pillars_pos": all(
            float(v.get("tot_ret_pct", 0.0)) > 0.0 for v in v20_ds["class_attr"].values()
        ),
        "v21_reggatedual_sharpe_gt_1_27": v21_rg["sharpe_1x"] > 1.27,
        "v21_reggatedual_all_8_years_pos": (
            len(v21_rg["yearly_sharpe"]) == 8
            and all(float(v) > 0.0 for v in v21_rg["yearly_sharpe"].values())
        ),
        "v21_corradp_calmar_gt_0_98": v21_adp["calmar"] > 0.98,
        "v21_corradp_mdd_gt_neg10": v21_adp["mdd_pct"] > -10.0,
        "v22_tokregdual_sharpe_gt_1_32": v22_trd["sharpe_1x"] > 1.32,
        "v22_tokregdual_asr_gt_1_02": (v22_trd["alpha_sharpe_ex_spy"] or 0.0) > 1.02,
        "v22_tokregdual_all_8_years_pos": (
            len(v22_trd["yearly_sharpe"]) == 8
            and all(float(v) > 0.0 for v in v22_trd["yearly_sharpe"].values())
        ),
        "v22_core6_meta_calmar_gt_1_01": v22_meta["calmar"] > 1.01,
        "v22_core6_meta_mdd_gt_neg10": v22_meta["mdd_pct"] > -10.0,
        "v22_wtens_elite11_sharpe_gt_1_29": v22_e11["sharpe_1x"] > 1.29,
        "v23_elite15_piladp_sharpe_gt_1_43": v23_pil["sharpe_1x"] > 1.43,
        "v23_elite15_piladp_2x_gt_1_38": v23_pil["sharpe_2x"] > 1.38,
        "v23_elite15_piladp_all_8_years_pos": (
            len(v23_pil["yearly_sharpe"]) == 8
            and all(float(v) > 0.0 for v in v23_pil["yearly_sharpe"].values())
        ),
        "v23_elite15_pilhyb_asr_gt_1_15": (v23_hyb["alpha_sharpe_ex_spy"] or 0.0) > 1.15,
        "v23_elite15_pilhyb_tstat_gt_3_2": (v23_hyb["alpha_tstat_ex_spy"] or 0.0) > 3.2,
        "v23_elite15_pilhyb_calmar_gt_1_03": v23_hyb["calmar"] > 1.03,
        "v23_corradp_calmar_gt_1_15": v23_cal["calmar"] > 1.15 and v23_cal["mdd_pct"] > -8.0,
        "v24_clustskip_cbc_calmar_gt_1_44": v24_cbc["calmar"] > 1.44 and v24_cbc["mdd_pct"] > -7.1,
        "v24_clustskip_cbc_asr_gt_1_14": (
            (v24_cbc["alpha_sharpe_ex_spy"] or 0.0) > 1.14 and (v24_cbc["alpha_tstat_ex_spy"] or 0.0) > 3.2
        ),
        "v24_clustskip_cbc_all_8_years_pos": (
            len(v24_cbc["yearly_sharpe"]) == 8 and all(v > 0 for v in v24_cbc["yearly_sharpe"].values())
        ),
        "v24_clustskip_cbc_futures_pos": v24_cbc["class_attr"]["global_futures"]["tot_ret_pct"] > 4.0,
        "v24_ic18_clustadp_sharpe_gt_1_38": v24_ic18["sharpe_1x"] > 1.38 and v24_ic18["sharpe_2x"] > 1.33,
        "v24_clustskip_clustadp_sharpe_gt_1_38": (
            v24_skip["sharpe_1x"] > 1.38 and v24_skip["sharpe_2x"] > 1.33
        ),
        "v24_wtens32_clustmeta_calmar_gt_1_14": (
            v24_meta["sharpe_1x"] > 1.33 and v24_meta["calmar"] > 1.14 and v24_meta["mdd_pct"] > -9.5
        ),
        "v26_32s_pilnet_sharpe_gt_1_33": pilnet32["sharpe_1x"] > 1.33 and pilnet32["sharpe_2x"] > 1.28,
        "v26_32s_pilnet_all_8_years_pos": positive_years(pilnet32),
        "v26_32s_blkcorr_all_4_pillars_pos": positive_pillars(block32) and block32["mdd_pct"] > -9.5,
        "v26_32s_causalmeta_sharpe_gt_1_35": meta32["sharpe_1x"] > 1.35 and (meta32["alpha_tstat_ex_spy"] or 0) > 3.0,
        "v26_fam2_pilnet_sharpe_gt_1_42": pilnet8["sharpe_1x"] > 1.42 and pilnet8["sharpe_2x"] > 1.37,
        "v26_fam2_pilnet_all_4_pillars_pos": positive_pillars(pilnet8) and positive_years(pilnet8),
        "v26_fam2_blkcorr_asr_gt_1_15": (
            (block8["alpha_sharpe_ex_spy"] or 0) > 1.15 and block8["calmar"] > 1.31 and block8["mdd_pct"] > -8.0
        ),
        "v26_fam2_blkcorr_all_4_pillars_pos": (
            positive_pillars(block8) and block8["class_attr"]["global_futures"]["tot_ret_pct"] > 4 and positive_years(block8)
        ),
        "flagship_weights_capped": max_abs_weight <= 0.056,
        "v27_32s_pilnet_sharpe_gt_1_33": (
            v27_pil32["sharpe_1x"] > 1.33
            and v27_pil32["sharpe_2x"] > 1.28
            and positive_years(v27_pil32)
        ),
        "v27_32s_blkcorr_all_4_pillars_pos": (
            positive_pillars(v27_blk32)
            and positive_years(v27_blk32)
            and v27_blk32["calmar"] > 1.05
            and v27_blk32["mdd_pct"] > -8.5
        ),
        "v27_32s_blkdiag_beats_blkcorr": (
            v27_diag32["sharpe_1x"] > v27_blk32["sharpe_1x"]
            and (v27_diag32["alpha_sharpe_ex_spy"] or 0) > (v27_blk32["alpha_sharpe_ex_spy"] or 0)
            and positive_pillars(v27_diag32)
        ),
        "v27_efpool48_meta_sharpe_gt_1_36": (
            v27_ef48["sharpe_1x"] > 1.36
            and (v27_ef48["alpha_tstat_ex_spy"] or 0) > 3.05
            and v27_ef48["calmar"] > 1.13
        ),
        "v27_efpool48_meta_all_4_pillars_pos": (
            positive_pillars(v27_ef48)
            and positive_years(v27_ef48)
        ),
        "v27_fam3_blkdiag_asr_gt_1_16": (
            (v27_f3_diag["alpha_sharpe_ex_spy"] or 0) > 1.16
            and positive_pillars(v27_f3_diag)
            and v27_f3_diag["class_attr"]["global_futures"]["tot_ret_pct"] > 10.0
        ),
        "v27_fam3_clustblkcorr_asr_gt_1_20": (
            v27_f3_cbc["sharpe_1x"] > 1.42
            and (v27_f3_cbc["alpha_sharpe_ex_spy"] or 0) > 1.20
            and (v27_f3_cbc["alpha_tstat_ex_spy"] or 0) > 3.39
        ),
        "v27_fam3_clustblkcorr_calmar_gt_1_42": (
            v27_f3_cbc["calmar"] > 1.42
            and v27_f3_cbc["mdd_pct"] > -7.5
            and positive_years(v27_f3_cbc)
        ),
        "v28_32s_pilnet_sharpe_gt_1_35": v28_pil32["sharpe_1x"] > 1.35 and v28_pil32["sharpe_2x"] > 1.31,
        "v28_32s_clustblkdiag_calmar_gt_1_22": (
            v28_cbd32["calmar"] > 1.22 and v28_cbd32["mdd_pct"] > -8.0 and positive_years(v28_cbd32)
        ),
        "v28_mr40_blkdiag_calmar_gt_1_34": (
            v28_mr40_bd["calmar"] > 1.34 and v28_mr40_bd["mdd_pct"] > -7.5 and positive_years(v28_mr40_bd)
        ),
        "v28_mr40_hyb_sharpe_gt_1_39": (
            v28_mr40_hyb["sharpe_1x"] > 1.39 and (v28_mr40_hyb["alpha_tstat_ex_spy"] or 0) > 3.1
        ),
        "v28_mr40_hyb_all_4_pillars_pos": positive_pillars(v28_mr40_hyb) and positive_years(v28_mr40_hyb),
        "v28_fam2_3l_blkdiag_calmar_gt_1_42": (
            v28_f2_bd["sharpe_1x"] > 1.41 and v28_f2_bd["calmar"] > 1.42 and positive_years(v28_f2_bd)
        ),
        "v28_fam2_3l_pilnet_record_1x_2x": v28_f2_pil["sharpe_1x"] > 1.45 and v28_f2_pil["sharpe_2x"] > 1.40,
        "v28_fam2_3l_pilnet_asr_gt_1_17": (
            (v28_f2_pil["alpha_sharpe_ex_spy"] or 0) > 1.17 and (v28_f2_pil["alpha_tstat_ex_spy"] or 0) > 3.29
        ),
    }

    return {
        "evolution": evolution,
        "flagship_portfolios": flagship_portfolios,
        "audit_checks": audit_checks,
    }


def export_report(report: dict[str, Any], out_json: Path, out_csv: Path) -> None:
    """Write consolidated summary JSON and flat top-holdings CSV for flagship models."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "as_of_date", "side", "rank", "ticker", "cluster", "weight"])
        for model_name, pdata in report["flagship_portfolios"].items():
            as_of = pdata.get("latest_date") or ""
            for side, key in (("LONG", "top_longs"), ("SHORT", "top_shorts")):
                for idx, (ticker, cluster, weight) in enumerate(pdata[key], start=1):
                    writer.writerow([model_name, as_of, side, idx, ticker, cluster, f"{float(weight):+.4f}"])


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format the V2-V28 evolution summary into a Markdown table."""
    lines = [
        "| Stage | Params | Assets | 1x SR | 2x SR | Ex-SPY aSR | Beta | AnnRet | TotRet | MDD | Calmar | TO | 2022 Bear |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["evolution"]:
        asr = f"{r['alpha_sharpe_ex_spy']:+.3f}" if r["alpha_sharpe_ex_spy"] is not None else "N/A"
        beta = f"{r['beta_spy']:+.3f}" if r["beta_spy"] is not None else "N/A"
        bear = r["subwindows"].get("2022_Bear")
        bear_s = f"{bear:+.3f}" if bear is not None else "N/A"
        lines.append(
            f"| {r['stage']} | {r['params_label']} | {r['n_assets']} | "
            f"{r['sharpe_1x']:+.3f} | {r['sharpe_2x']:+.3f} | {asr} | {beta} | "
            f"{r['ann_ret_pct']:+.2f}% | {r['tot_ret_pct']:+.2f}% | {r['mdd_pct']:.2f}% | "
            f"{r['calmar']:.3f} | {r['ann_to_x']:.2f}x | {bear_s} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export consolidated multi-asset V2-V28 audit summary & portfolio CSV.")
    parser.add_argument("--runs-dir", type=Path, default=Path("roles/rsi_20261115/runs"))
    parser.add_argument("--out-json", type=Path, default=Path("roles/rsi_20261115/runs/multi_asset_flagship_summary.json"))
    parser.add_argument("--out-csv", type=Path, default=Path("roles/rsi_20261115/runs/multi_asset_latest_portfolio.csv"))
    parser.add_argument("--print-table", action="store_true")
    args = parser.parse_args()

    report = build_flagship_report(args.runs_dir)
    export_report(report, args.out_json, args.out_csv)
    if args.print_table:
        print(format_markdown_table(report))
        print("\nAudit checks:", json.dumps(report["audit_checks"]))
    print(f"Exported summary JSON -> {args.out_json}")
    print(f"Exported latest portfolio CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
