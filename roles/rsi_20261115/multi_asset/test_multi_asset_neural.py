"""Fast CPU unit tests for unified multi-asset odd-symmetric neural architectures & portfolio simulator."""
import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.multi_asset import unified_120asset_v24_cluster_blockcorr_apex as v24
from roles.rsi_20261115.multi_asset import unified_120asset_v23_triscale_pillar_apex as v23
from roles.rsi_20261115.multi_asset import unified_120asset_v22_portweight_apex as v22
from roles.rsi_20261115.multi_asset import unified_120asset_v21_regime_gated_apex as v21
from roles.rsi_20261115.multi_asset import unified_120asset_v20_macro_evo as v20
from roles.rsi_20261115.multi_asset import unified_120asset_v19_fp32_apex as v19
from roles.rsi_20261115.multi_asset import unified_120asset_v18_attn_apex as v18
from roles.rsi_20261115.multi_asset import unified_120asset_v17_hiertri_apex_scaled as v17
from roles.rsi_20261115.multi_asset import unified_120asset_v16_apex_ensemble as v16
from roles.rsi_20261115.multi_asset import unified_120asset_v15_tristat_apex as v15
from roles.rsi_20261115.multi_asset import unified_120asset_v14_hier_tristat_moe as v14
from roles.rsi_20261115.multi_asset import unified_120asset_v13_tristat_champion as v13
from roles.rsi_20261115.multi_asset import unified_120asset_v12_regime_moe_flagship as v12
from roles.rsi_20261115.multi_asset import unified_120asset_v11_spatiotemporal as v11
from roles.rsi_20261115.multi_asset import unified_120asset_v10_grand_flagship as v10
from roles.rsi_20261115.multi_asset import unified_120asset_v9_macrofactor as v9
from roles.rsi_20261115.multi_asset import unified_120asset_v8_flagship as v8
from roles.rsi_20261115.multi_asset import unified_120asset_v7_ultimate as v7
from roles.rsi_20261115.multi_asset import unified_162asset_v6_flagship as v6
from roles.rsi_20261115.multi_asset import unified_98asset_v4_oddsym as v4


def test_v7_universe_deduplication_and_clusters():
    syms = [s for _, _, _, sl in v7.CLUSTERS for s in sl]
    assert len(syms) == 120
    assert len(set(syms)) == 120
    assert len(v7.CLUSTERS) == 9
    assert len(v7.ASSET_CLASSES) == 4
    overlap_etfs = {'SPY', 'QQQ', 'IWM', 'SHY', 'IEF', 'TLT', 'TIP', 'GLD', 'SLV', 'USO', 'DBA'}
    assert overlap_etfs.isdisjoint(set(syms))


def test_v7_architectures_exact_odd_symmetry_and_capacity():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v7.CLUSTERS) for _ in sl], dtype=torch.long)
    xo = torch.randn(2, 120, 104)
    xe = torch.randn(2, 120, 40)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False

    mods = [
        v7.Arch1_CrossClusterTrans(104, 40, 256, 8, 9, 0.30, 5),
        v7.Arch2_SwiGLUMacroGate(104, 40, 288, 384, 9, 0.30, 5),
        v7.Arch3_ClusterFactorMixer(104, 40, 256, 9, 0.30, 5),
    ]
    total_params = 0
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()))
            assert err < 1e-5, f'{type(mod).__name__} odd-symmetry err={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
    assert total_params > 4_500_000


def test_v4_and_v6_exact_odd_symmetry():
    with torch.no_grad():
        m4 = v4.UnifiedOddSymmetricNetV4(18, 6, 45, 32, 4, 0.0, 4).eval()
        xo4, xe4 = torch.randn(2, 12, 45, 18), torch.randn(2, 12, 45, 6)
        mk4 = torch.ones(2, 12, dtype=torch.bool)
        a4, b4 = m4(xo4, xe4, mk4)
        c4, d4 = m4(-xo4, xe4, mk4)
        assert max(float((a4 + c4).abs().max()), float((b4 + d4).abs().max())) < 1e-5

        m6 = v6.FamilyA_CrossTransformer(88, 40, 192, 8, 0.28, 5).eval()
        xo6, xe6 = torch.randn(2, 16, 88), torch.randn(2, 16, 40)
        mk6 = torch.ones(2, 16, dtype=torch.bool)
        a6, b6 = m6(xo6, xe6, mk6)
        c6, d6 = m6(-xo6, xe6, mk6)
        assert max(float((a6 + c6).abs().max()), float((b6 + d6).abs().max())) < 1e-5


def test_v7_sim_div_rp_and_erb_synthetic():
    rng = np.random.default_rng(42)
    T, N = 520, 120
    dates = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v7.CLUSTERS for s in sl]
    p_ids = np.array([pid for _, pid, _, sl in v7.CLUSTERS for _ in sl], dtype=np.int64)
    cl_ids = np.array([k for k, (_, _, _, sl) in enumerate(v7.CLUSTERS) for _ in sl], dtype=np.int64)
    costs = np.array([cb for _, _, cb, sl in v7.CLUSTERS for _ in sl], dtype=float)
    ret1 = rng.normal(0.0002, 0.012, size=(T, N))
    vol_rp = np.full((T, N), 0.012)
    mask = np.ones((T, N), dtype=bool)
    mask[:120] = False
    s_ts = rng.normal(0.0, 0.8, size=(T, N))
    s_xs = rng.normal(0.0, 0.8, size=(T, N))
    spy_r = rng.normal(0.0003, 0.010, size=T)
    d = {
        'dates': dates, 'symbols': syms, 'cls_ids': p_ids, 'cluster_ids': cl_ids,
        'cost_bps': costs, 'ret1': ret1, 'vol_rp': vol_rp, 'mask': mask, 'spy_r': spy_r,
    }
    for alloc in ('div_rp', 'erb'):
        res = v7.sim_v7(d, s_ts, s_xs, mode='ts65_xs25_wc10', alloc=alloc, sy=2019)
        assert np.isfinite(res['cost1']['sharpe'])
        assert np.isfinite(res['cost2']['sharpe'])
        assert set(res['class_attr'].keys()) == set(v7.ASSET_CLASSES)
        assert set(res['cluster_attr'].keys()) == set(v7.CLUSTER_NAMES)
        assert res['cost1']['mean_gross'] > 0.0


def test_v8_architectures_exact_odd_symmetry_and_sim():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v8.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    specs = [
        (v8.Fam1_SpatioTempTimeMixer(26, 10, 45, 128, 4, 9, 0.32, 4), (2, 120, 45, 26), (2, 120, 45, 10)),
        (v8.Fam2_ClusterFactorMixer(104, 40, 208, 9, 0.35, 4), (2, 120, 104), (2, 120, 40)),
        (v8.Fam3_RegCrossClusterTrans(104, 40, 160, 8, 9, 0.35, 4), (2, 120, 104), (2, 120, 40)),
    ]
    total_params = 0
    with torch.no_grad():
        for mod, s_o, s_e in specs:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            xo, xe = torch.randn(*s_o), torch.randn(*s_e)
            ts_p, xs_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n = mod(-xo, xe, mk, cl_t)
            assert max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max())) < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all()
    assert total_params > 2_000_000

    rng = np.random.default_rng(11)
    T, N = 400, 120
    d = {
        'dates': pd.bdate_range('2018-06-01', periods=T),
        'symbols': [s for _, _, _, sl in v8.CLUSTERS for s in sl],
        'cls_ids': np.array([pid for _, pid, _, sl in v8.CLUSTERS for _ in sl], np.int64),
        'cluster_ids': np.array([k for k, (_, _, _, sl) in enumerate(v8.CLUSTERS) for _ in sl], np.int64),
        'cost_bps': np.array([cb for _, _, cb, sl in v8.CLUSTERS for _ in sl], float),
        'ret1': rng.normal(0.0001, 0.012, (T, N)),
        'vol_rp': np.full((T, N), 0.012),
        'mask': np.ones((T, N), bool),
        'spy_r': rng.normal(0.0002, 0.01, T),
    }
    d['mask'][:120] = False
    res = v8.sim_v8(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), w_ts_wt=0.50, w_xs_wt=0.50)
    assert np.isfinite(res['cost1']['sharpe'])
    assert set(res['cluster_attr'].keys()) == set(v8.CLUSTER_NAMES)
    assert res['cost1']['mean_gross'] > 0.0


def test_v9_architectures_exact_odd_symmetry_and_sim():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v9.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 128), torch.randn(2, 120, 48)
    mods = [
        v9.FamA_TriStatClusterMixer(128, 48, 224, 9, 0.33, 4),
        v9.FamB_FiLM_MacroFactorAttn(128, 48, 224, 7, 9, 4, 0.33, 4),
        v9.FamC_SwiGLU_HierFactor(128, 48, 272, 416, 9, 4, 0.33, 4),
    ]
    total_params = 0
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n = mod(-xo, xe, mk, cl_t)
            assert max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max())) < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all()
    assert total_params > 5_000_000

    rng = np.random.default_rng(19)
    T, N = 400, 120
    d = {
        'dates': pd.bdate_range('2018-06-01', periods=T),
        'symbols': [s for _, _, _, sl in v9.CLUSTERS for s in sl],
        'cls_ids': np.array([pid for _, pid, _, sl in v9.CLUSTERS for _ in sl], np.int64),
        'cluster_ids': np.array([k for k, (_, _, _, sl) in enumerate(v9.CLUSTERS) for _ in sl], np.int64),
        'cost_bps': np.array([cb for _, _, cb, sl in v9.CLUSTERS for _ in sl], float),
        'ret1': rng.normal(0.0001, 0.012, (T, N)),
        'vol_rp': np.full((T, N), 0.012),
        'mask': np.ones((T, N), bool),
        'spy_r': rng.normal(0.0002, 0.01, T),
    }
    d['mask'][:120] = False
    res = v9.sim_v9(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), ema=(0.05, 0.10), beta_cap=0.18)
    assert np.isfinite(res['cost1']['sharpe'])
    assert set(res['cluster_attr'].keys()) == set(v9.CLUSTER_NAMES)
    assert res['cost1']['mean_gross'] > 0.0


def test_v10_architectures_exact_odd_symmetry_and_audit():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v10.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 128), torch.randn(2, 120, 48)
    mods = [
        v10.Fam1_DeepFiLM_MacroAttn(128, 48, 224, 8, 9, 6, 0.33, 4),
        v10.Fam2_PerceiverMacroNet(128, 48, 240, 8, 9, 6, 0.33, 4),
        v10.Fam3_TriStat_FiLM_Mixer(128, 48, 224, 9, 0.33, 4),
    ]
    total_params = 0
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n = mod(-xo, xe, mk, cl_t)
            assert max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max())) < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all()
    assert total_params > 6_500_000

    rng = np.random.default_rng(29)
    T, N = 400, 120
    d = {
        'dates': pd.bdate_range('2018-06-01', periods=T),
        'symbols': [s for _, _, _, sl in v10.CLUSTERS for s in sl],
        'cls_ids': np.array([pid for _, pid, _, sl in v10.CLUSTERS for _ in sl], np.int64),
        'cluster_ids': np.array([k for k, (_, _, _, sl) in enumerate(v10.CLUSTERS) for _ in sl], np.int64),
        'cost_bps': np.array([cb for _, _, cb, sl in v10.CLUSTERS for _ in sl], float),
        'ret1': rng.normal(0.0001, 0.012, (T, N)),
        'vol_rp': np.full((T, N), 0.012),
        'mask': np.ones((T, N), bool),
        'spy_r': rng.normal(0.0002, 0.01, T),
    }
    d['mask'][:120] = False
    res = v10.sim_v10(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), ema=(0.05, 0.10), beta_cap=0.20)
    c1 = res['cost1']
    assert np.isfinite(c1['sharpe'])
    assert '2019' in c1['yearly_sharpe']
    assert isinstance(c1['boot_sr_ci95'], list) and len(c1['boot_sr_ci95']) == 2
    assert 0.0 <= c1['psr_gt0'] <= 1.0
    assert np.isfinite(c1['alpha_tstat_ex_spy'])


def test_multi_asset_report_audit_and_exports(tmp_path):
    from pathlib import Path
    import csv
    import json
    import roles.rsi_20261115.multi_asset.multi_asset_report as mar

    runs_dir = Path("roles/rsi_20261115/runs")
    rep = mar.build_flagship_report(runs_dir)
    assert len(rep["evolution"]) == 72
    assert len(rep["audit_checks"]) == 90
    assert all(rep["audit_checks"].values()), f"Audit failures: {rep['audit_checks']}"
    assert len(rep["flagship_portfolios"]) == 41
    v24_stages = [
        "V24_WtEns_32S_ClustMeta",
        "V24_IC18_RegDrop_ClustAdp",
        "V24_ClustSkip_ClustAdp",
        "V24_ClustSkip_ClustBlkCorr",
    ]
    assert [row["stage"] for row in rep["evolution"][-25:-21]] == v24_stages
    assert [row["stage"] for row in rep["evolution"][-21:-17]] == [
        "V25_Fam1_RiskCost_PilNet",
        "V25_Fam3_EvenFactorAttn_PilNet",
        "V25_32S_PilNet",
        "V25_64S_Warm_PilNet",
    ]
    v26_stages = [
        "V26_32S_PilNet",
        "V26_32S_PilNet_BlkCorr",
        "V26_32S_CausalMeta",
        "V26_EvenFactor_ClustSkip_PilNet",
        "V26_EvenFactor_ClustSkip_BlkCorr",
    ]
    assert [row["stage"] for row in rep["evolution"][-17:-12]] == v26_stages
    v27_stages = [
        "V27_32S_PilNet",
        "V27_32S_PilNet_BlkCorr",
        "V27_32S_PilNet_BlkDiag",
        "V27_EvenFactorPool_48S_Meta",
        "V27_MultiResEvenFactor_BlkDiag",
        "V27_MultiResEvenFactor_ClustBlkCorr",
    ]
    assert [row["stage"] for row in rep["evolution"][-12:-6]] == v27_stages
    v28_stages = [
        "V28_32S_PilNet",
        "V28_32S_ClustBlkDiag",
        "V28_MultiRes40S_PilNet_BlkDiag",
        "V28_MultiRes40S_Hyb6040",
        "V28_MultiRes3L_PilNet_BlkDiag",
        "V28_MultiRes3L_PilNet",
    ]
    assert [row["stage"] for row in rep["evolution"][-6:]] == v28_stages
    assert list(rep["flagship_portfolios"])[:14] == [
        "V28_MultiRes3L_PilNet_4.7M",
        "V28_MultiRes3L_BlkDiag_4.7M",
        "V28_MultiRes40S_Hyb6040",
        "V28_WtEns_32S_ClustBlkDiag",
        "V27_MultiResEvenFactor_ClustBlkCorr_4.4M",
        "V27_MultiResEvenFactor_BlkDiag_4.4M",
        "V27_EvenFactorPool_48S_CausalMeta",
        "V27_WtEns_32S_PilNet",
        "V26_EvenFactor_ClustSkip_BlkCorr_4.0M",
        "V26_EvenFactor_ClustSkip_PilNet_4.0M",
        "V26_WtEns_32S_PilNet",
        "V24_ClustSkip_ClustBlkCorr_4.1M",
        "V24_IC18_RegDrop_ClustAdp_4.1M",
        "V24_WtEns_32S_ClustMeta",
    ]
    assert {name for name in rep["audit_checks"] if name.startswith("v24_")} == {
        "v24_clustskip_cbc_calmar_gt_1_44",
        "v24_clustskip_cbc_asr_gt_1_14",
        "v24_clustskip_cbc_all_8_years_pos",
        "v24_clustskip_cbc_futures_pos",
        "v24_ic18_clustadp_sharpe_gt_1_38",
        "v24_clustskip_clustadp_sharpe_gt_1_38",
        "v24_wtens32_clustmeta_calmar_gt_1_14",
    }
    assert {name for name in rep["audit_checks"] if name.startswith("v26_")} == {
        "v26_32s_pilnet_sharpe_gt_1_33",
        "v26_32s_pilnet_all_8_years_pos",
        "v26_32s_blkcorr_all_4_pillars_pos",
        "v26_32s_causalmeta_sharpe_gt_1_35",
        "v26_fam2_pilnet_sharpe_gt_1_42",
        "v26_fam2_pilnet_all_4_pillars_pos",
        "v26_fam2_blkcorr_asr_gt_1_15",
        "v26_fam2_blkcorr_all_4_pillars_pos",
    }
    assert {name for name in rep["audit_checks"] if name.startswith("v27_")} == {
        "v27_32s_pilnet_sharpe_gt_1_33",
        "v27_32s_blkcorr_all_4_pillars_pos",
        "v27_32s_blkdiag_beats_blkcorr",
        "v27_efpool48_meta_sharpe_gt_1_36",
        "v27_efpool48_meta_all_4_pillars_pos",
        "v27_fam3_blkdiag_asr_gt_1_16",
        "v27_fam3_clustblkcorr_asr_gt_1_20",
        "v27_fam3_clustblkcorr_calmar_gt_1_42",
    }
    assert {name for name in rep["audit_checks"] if name.startswith("v28_")} == {
        "v28_32s_pilnet_sharpe_gt_1_35",
        "v28_32s_clustblkdiag_calmar_gt_1_22",
        "v28_mr40_blkdiag_calmar_gt_1_34",
        "v28_mr40_hyb_sharpe_gt_1_39",
        "v28_mr40_hyb_all_4_pillars_pos",
        "v28_fam2_3l_blkdiag_calmar_gt_1_42",
        "v28_fam2_3l_pilnet_record_1x_2x",
        "v28_fam2_3l_pilnet_asr_gt_1_17",
    }

    out_json = tmp_path / "summary.json"
    out_csv = tmp_path / "portfolio.csv"
    mar.export_report(rep, out_json, out_csv)
    assert out_json.exists() and out_csv.exists()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["audit_checks"] == rep["audit_checks"]

    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 820
    assert {r["side"] for r in rows} == {"LONG", "SHORT"}

    md = mar.format_markdown_table(rep)
    assert all(stage in md for stage in v24_stages)
    assert all(stage in md for stage in v26_stages)
    assert all(stage in md for stage in v27_stages)
    assert all(stage in md for stage in v28_stages)
    assert "V9_FiLM" in md and "V10_GrandEns" in md and "V11_MegaEns" in md and "V12_TriStatMoE" in md and "V13_TriStatMoE" in md and "V15_HierTriMoE_EMA05" in md and "V16_HierTriMoE_EMA05" in md and "V17_HierTriAttnMoE_EMA05" in md and "V18_FamB1_12Seed" in md and "V19_Fam1_RB_FP32" in md and "V20_RegimeGated_EMA045" in md and "V21_RegGateDual_CorrAdp" in md and "V22_TokRegDual_EMA045" in md and "V22_Core6_48S_CausalMeta" in md
    assert "V23_Elite15_120S_PilAdp" in md and "V23_Elite15_120S_PilHybVol" in md

    v17_doc = json.loads((runs_dir / "unified_120_v17_results.json").read_text(encoding="utf-8"))
    assert v17_doc["n_assets"] == 120
    assert v17_doc["total_params"] == 15967050
    assert len(v17_doc["models"]) == 24
    assert v17_doc["v16_crossgen_loaded"] == ["Fam1", "Fam2", "Fam3"]

    v18_doc = json.loads((runs_dir / "unified_120_v18_results.json").read_text(encoding="utf-8"))
    assert v18_doc["n_assets"] == 120
    assert v18_doc["total_params"] == 17110368
    assert len(v18_doc["models"]) == 30
    assert v18_doc["crossgen_loaded"] == ["V16_Fam2", "V17_FamB"]
    assert v18_doc["best_model"] == "20_FamB1_12Seed_HierTriAttnMoE_EMA05"

    v19_doc = json.loads((runs_dir / "unified_120_v19_results.json").read_text(encoding="utf-8"))
    assert v19_doc["n_assets"] == 120
    assert v19_doc["total_params"] == 16313164
    assert len(v19_doc["models"]) == 31
    assert v19_doc["precision"] == "fp32"
    assert v19_doc["best_model"] == "13_Fam1_RB_EMA05"

    v20_doc = json.loads((runs_dir / "unified_120_v20_results.json").read_text(encoding="utf-8"))
    assert v20_doc["n_assets"] == 120
    assert v20_doc["total_params"] == 14055912
    assert len(v20_doc["models"]) == 34
    assert v20_doc["crossgen_loaded"] == ["V19_Fam1_FP32"]
    assert v20_doc["best_model"] == "14_Fam2_RegimeGated_EMA045"
    v21_doc = json.loads((runs_dir / "unified_120_v21_results.json").read_text(encoding="utf-8"))
    assert v21_doc["n_assets"] == 120
    assert v21_doc["total_params"] == 15195280
    assert len(v21_doc["models"]) == 38
    assert v21_doc["crossgen_loaded"] == ["V19_Fam1", "V20_Fam1", "V20_Fam2", "V20_Fam3"]
    assert v21_doc["best_model"] == "6_Fam2_RegGateDual_EMA045"
    v22_doc = json.loads((runs_dir / "unified_120_v22_results.json").read_text(encoding="utf-8"))
    assert v22_doc["n_assets"] == 120
    assert v22_doc["total_params"] == 15249348
    assert len(v22_doc["models"]) == 36
    assert len(v22_doc["crossgen_loaded"]) == 7
    assert v22_doc["best_model"] == "1_Fam1_TokRegDual_EMA045"
    assert v22_doc["best_calmar_model"] == "26_WtEns_Core6_48S_CausalMeta"

    v23_doc = json.loads((runs_dir / "unified_120_v23_results.json").read_text(encoding="utf-8"))
    assert v23_doc["n_assets"] == 120
    assert v23_doc["total_params"] == 16666533
    assert len(v23_doc["models"]) == 42
    assert len(v23_doc["crossgen_loaded"]) == 11
    assert v23_doc["best_model"] == "36_WtEns_Elite15_120S_PilAdp"
    assert v23_doc["best_calmar_model"] == "5_Fam1_TokRegDual_Disj8_CorrAdp"


def test_v26_verified_results_and_primary_dsr():
    import hashlib
    import json
    from pathlib import Path

    artifact = Path(__file__).resolve().parents[1] / "runs" / "unified_120_v26_results.json"
    payload = artifact.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "a9ca1c8835eb474a84c535038b9c886c27a59ce91de0902f13db3a537b9222eb"
    doc = json.loads(payload)
    primaries = ["WtEns_V26_32S_PilNet", "WtEns_V26_32S_PilNet_BlockCorr"]
    assert doc["pre_registered_primaries"] == primaries
    assert [doc["models"][name]["pre_registered_primary"] for name in primaries] == ["PRIMARY_SR", "PRIMARY_CALMAR"]
    assert doc["evidence_level"] == "descriptive"
    assert doc["dsr_evidence_level"] == "statistical sensitivity analysis"
    assert set(doc["dsr_audit"]) == set(primaries)
    assert set(primaries) <= set(doc["dsr_trial_universe"])
    for name, recent in zip(primaries, [75.1, 66.5]):
        audit = doc["dsr_audit"][name]
        assert round(100 * audit["full"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == 98.5
        assert round(100 * audit["2025_2026"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == recent


def test_v27_verified_results_and_primary_dsr():
    import hashlib
    import json
    from pathlib import Path

    artifact = Path(__file__).resolve().parents[1] / "runs" / "unified_120_v27_results.json"
    payload = artifact.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "b6d0a4c5ce34b8562b1ce20fa2fe042c192a3078bba73bbcc86fed244a3d8979"
    doc = json.loads(payload)
    assert doc["total_params"] == 17_173_066
    assert doc["precision"] == "fp32"
    assert doc["n_assets"] == 120
    assert doc["best_model"] == "Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr"
    assert doc["best_calmar_model"] == "Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr"
    assert len(doc["crossgen_loaded"]) == 8

    primaries = ["WtEns_V27_32S_PilNet", "WtEns_V27_32S_PilNet_BlockCorr"]
    assert doc["pre_registered_primaries"] == primaries
    assert doc["evidence_level"] == "descriptive"
    assert doc["dsr_evidence_level"] == "statistical sensitivity analysis"
    for name, recent in zip(primaries, [61.2, 46.2]):
        audit = doc["dsr_audit"][name]
        assert round(100 * audit["full"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == 98.4
        assert round(100 * audit["2025_2026"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == recent


def test_v28_verified_results_and_primary_dsr():
    import hashlib
    import json
    from pathlib import Path

    artifact = Path(__file__).resolve().parents[1] / "runs" / "unified_120_v28_results.json"
    payload = artifact.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "3ee466a2aa51bb71abdc6804e0ad4c6acb2a4186316b0bd0280f9ee959ecf877"
    doc = json.loads(payload)
    assert doc["total_params"] == 18_525_863
    assert doc["precision"] == "fp32"
    assert doc["n_assets"] == 120
    assert doc["best_model"] == "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet"
    assert doc["best_calmar_model"] == "Fam2_MultiResEvenFactor3L_ClustSkip_PilNet_BlockDiag"
    assert len(doc["crossgen_loaded"]) == 12

    primaries = ["WtEns_V28_32S_PilNet", "WtEns_V28_32S_ClustBlockDiag"]
    assert doc["pre_registered_primaries"] == primaries
    for name, full, recent in zip(primaries, [98.8, 99.0], [84.9, 80.5]):
        audit = doc["dsr_audit"][name]
        assert round(100 * audit["full"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == full
        assert round(100 * audit["2025_2026"]["ex_spy"]["n_eff"]["150"]["dsr"], 1) == recent


def test_v11_spatiotemporal_odd_symmetry_and_sim():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v11.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo_m, xe_m = torch.randn(2, 120, 160), torch.randn(2, 120, 96)
    xo_q, xe_q = torch.randn(2, 120, 6, 40), torch.randn(2, 120, 6, 24)
    mods = [
        v11.Fam1_TemporalFiLM_MacroAttn(),
        v11.Fam2_TriStat_TempFiLM_Mixer(),
        v11.Fam3_RegimeMoE_MacroFiLM(),
        v11.Fam4_HierPillar_CrossAttn(),
    ]
    total_params = 0
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p, wc_p = mod(xo_m, xe_m, xo_q, xe_q, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo_m, xe_m, -xo_q, xe_q, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
    assert total_params > 9_000_000

    rng = np.random.default_rng(31)
    T, N = 420, 120
    dts = pd.bdate_range('2018-06-01', periods=T)
    syms = [s for _, _, _, sl in v11.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v11.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v11.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v11.CLUSTERS for _ in sl]
    rets = rng.normal(0.0001, 0.012, (T, N))
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dts, columns=syms)
    high_df = close_df * 1.006
    low_df = close_df * 0.994
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v11.build_v11_tensors_from_ohlc(close_df, high_df, low_df, spy_s, syms, p_ids, cl_ids, costs)
    assert d['X_odd'].shape == (T, N, 40) and d['X_even'].shape == (T, N, 24)
    assert d['MS_odd'].shape == (T, N, 160) and d['MS_even'].shape == (T, N, 96)
    assert d['Y_wc'].shape == (T, N, 5)
    assert np.isfinite(d['MS_odd']).all() and np.isfinite(d['MS_even']).all()

    r_std = v11.sim_v11(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), adaptive_er=False)
    r_adp = v11.sim_v11(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), ema=(0.05, 0.14), adaptive_er=True)
    for res in (r_std, r_adp):
        c1 = res['cost1']
        assert np.isfinite(c1['sharpe'])
        assert isinstance(c1['boot_sr_ci95'], list) and len(c1['boot_sr_ci95']) == 2
        assert 0.0 <= c1['psr_gt0'] <= 1.0


def test_v12_clean_regime_moe_odd_symmetry_and_sim():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v12.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)
    mods = [
        v12.Fam1_CleanFiLM_MacroAttn(),
        v12.Fam2_CleanFiLM_RegimeMoE(),
        v12.Fam3_TriStat_RegimeMoE_Mixer(),
        v12.Fam4_DynamicFactorGraph_FiLM(),
    ]
    total_params = 0
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
    assert total_params > 7_500_000

    rng = np.random.default_rng(37)
    T, N = 420, 120
    dts = pd.bdate_range('2018-06-01', periods=T)
    syms = [s for _, _, _, sl in v12.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v12.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v12.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v12.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v12.build_v12_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)
    assert d['MS_odd'].shape == (T, N, 144) and d['MS_even'].shape == (T, N, 96)
    assert d['Y_wc'].shape == (T, N, 4)
    assert np.isfinite(d['MS_odd']).all() and np.isfinite(d['MS_even']).all()

    r_std = v12.sim_v12(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)))
    r_cap = v12.sim_v12(d, rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), beta_cap=0.15)
    for res in (r_std, r_cap):
        c1 = res['cost1']
        assert np.isfinite(c1['sharpe'])
        assert isinstance(c1['boot_sr_ci95'], list) and len(c1['boot_sr_ci95']) == 2
        assert 0.0 <= c1['psr_gt0'] <= 1.0


def test_v13_tristat_champion_odd_symmetry_and_causal_meta():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v13.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False

    m1 = v13.Fam1_V9Pure_FiLM_MacroAttn().eval()
    xo9, xe9 = torch.randn(2, 120, 128), torch.randn(2, 120, 48)
    with torch.no_grad():
        tp, xp, wp = m1(xo9, xe9, mk, cl_t)
        tn, xn, wn = m1(-xo9, xe9, mk, cl_t)
        assert max(float((tp + tn).abs().max()), float((xp + xn).abs().max()), float((wp + wn).abs().max())) < 1e-5
    total_params = sum(p.numel() for p in m1.parameters())

    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)
    mods = [
        v13.Fam2_TriStat_RegimeMoE_Clean(),
        v13.Fam3_Hybrid_FiLM_TriStat_MoE(),
        v13.Fam4_HierTriStat_Mixer(),
    ]
    with torch.no_grad():
        for mod in mods:
            mod.eval()
            total_params += sum(p.numel() for p in mod.parameters())
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
    assert total_params > 8_500_000

    # Verify _causal_ema_conv strict causality: perturbing future rows changes past rows by 0.0
    w_a = torch.randn(24, 120)
    w_b = w_a.clone()
    w_b[12:] += 5.0
    sm_a = v13._causal_ema_conv(w_a, alpha=0.20, klen=20)
    sm_b = v13._causal_ema_conv(w_b, alpha=0.20, klen=20)
    assert float((sm_a[:12] - sm_b[:12]).abs().max()) == 0.0

    rng = np.random.default_rng(43)
    T, N = 450, 120
    dts = pd.bdate_range('2018-05-01', periods=T)
    syms = [s for _, _, _, sl in v13.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v13.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v13.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v13.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v13.build_v13_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)
    assert d['MS_odd'].shape == (T, N, 144) and d['MS_even'].shape == (T, N, 96)
    assert d['MS_odd_v9'].shape == (T, N, 128) and d['MS_even_v9'].shape == (T, N, 48)
    assert d['r_5d_risk'].shape == (T, N)
    assert np.isfinite(d['MS_odd']).all() and np.isfinite(d['MS_odd_v9']).all()

    p1 = (rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)))
    p2 = (rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)), rng.normal(0, 0.8, (T, N)))
    bts, bxs, bwc = v13.causal_meta_blend(d, [p1, p2])
    res = v13.sim_v13(d, bts, bxs, bwc)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v14_hier_tristat_moe_odd_symmetry_and_smoke(monkeypatch):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v14.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v14.Fam1_HierTriStat_RegimeMoE(),
        v14.Fam2_DualStage_TriStat_MoE(),
        v14.Fam3_QuadStat_HierMoE(),
        v14.Fam4_MultiRes_TriStat_MoE6(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 10_000_000 <= total_params <= 15_000_000, f'Unexpected V14 total_params={total_params}'

    # Verify float16 forward pass produces finite outputs (for Colab Tesla T4 AMP safety)
    with torch.no_grad():
        xo16, xe16 = xo.half(), xe.half()
        for mod in mods:
            m16 = mod.eval().half()
            a1, a2, a3 = m16(xo16, xe16, mk, cl_t)
            assert torch.isfinite(a1).all() and torch.isfinite(a2).all() and torch.isfinite(a3).all()
            mod.float()

    # 1-epoch synthetic CPU smoke run of train_v14_gpu + sim_v14
    rng = np.random.default_rng(140)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v14.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v14.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v14.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v14.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v14.build_v14_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)
    monkeypatch.setattr(v14, 'SEEDS', (101,))
    s1_ts, s1_xs, s1_wc, _ = v14.train_v14_gpu('Smoke_Fam1', lambda: v14.Fam1_HierTriStat_RegimeMoE(), d, [2020], epochs=1, bsz=32)
    s4_ts, s4_xs, s4_wc, _ = v14.train_v14_gpu('Smoke_Fam4', lambda: v14.Fam4_MultiRes_TriStat_MoE6(), d, [2020], epochs=1, bsz=32)
    res = v14.sim_v14(d, 0.5 * (s1_ts + s4_ts), 0.5 * (s1_xs + s4_xs), 0.5 * (s1_wc + s4_wc), sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v15_tristat_apex_odd_symmetry_and_smoke():
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v15.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v15.Fam1_V13Apex_TriStatMoE(),
        v15.Fam2_CleanHierTriStat_MoE(),
        v15.Fam3_CleanHierTriStat_Wide_SlowEMA(),
        v15.Fam4_PreFiLM_TriStatMoE_SlowEMA(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 10_000_000 <= total_params <= 15_000_000, f'Unexpected V15 total_params={total_params}'

    with torch.no_grad():
        xo16, xe16 = xo.half(), xe.half()
        for mod in mods:
            m16 = mod.eval().half()
            a1, a2, a3 = m16(xo16, xe16, mk, cl_t)
            assert torch.isfinite(a1).all() and torch.isfinite(a2).all() and torch.isfinite(a3).all()
            mod.float()

    rng = np.random.default_rng(150)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v15.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v15.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v15.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v15.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v15.build_v15_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)
    assert d['r_10d_risk'].shape == (T, N) and np.isfinite(d['r_10d_risk']).all()

    s1_ts, s1_xs, s1_wc, _ = v15.train_v15_gpu('Smoke_V15_Fam1', lambda: v15.Fam1_V13Apex_TriStatMoE(), d, [2020], ema_alpha=0.20, use_10d=False, seeds=(101,), epochs=1, bsz=32)
    s3_ts, s3_xs, s3_wc, _ = v15.train_v15_gpu('Smoke_V15_Fam3', lambda: v15.Fam3_CleanHierTriStat_Wide_SlowEMA(), d, [2020], ema_alpha=0.12, use_10d=True, seeds=(101,), epochs=1, bsz=32)
    s4_ts, s4_xs, s4_wc, _ = v15.train_v15_gpu('Smoke_V15_Fam4', lambda: v15.Fam4_PreFiLM_TriStatMoE_SlowEMA(), d, [2020], ema_alpha=0.14, use_10d=True, seeds=(101,), epochs=1, bsz=32)
    res = v15.sim_v15(d, (s1_ts + s3_ts + s4_ts) / 3.0, (s1_xs + s3_xs + s4_xs) / 3.0, (s1_wc + s3_wc + s4_wc) / 3.0, ema=0.05, sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v16_apex_ensemble_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v16.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -4:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v16.Fam1_TriStatMoE_10Tok(),
        v16.Fam2_HierTriStatMoE_14Tok(),
        v16.Fam3_HierTriStat_SwiGLU_Pure(),
        v16.Fam4_PreFiLM_HierTriStatMoE(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 10_000_000 <= total_params <= 15_000_000, f'Unexpected V16 total_params={total_params}'

    with torch.no_grad():
        xo16, xe16 = xo.half(), xe.half()
        for mod in mods:
            m16 = mod.eval().half()
            a1, a2, a3 = m16(xo16, xe16, mk, cl_t)
            assert torch.isfinite(a1).all() and torch.isfinite(a2).all() and torch.isfinite(a3).all()
            mod.float()

    rng = np.random.default_rng(160)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v16.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v16.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v16.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v16.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v16.build_v16_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s2_ts, s2_xs, s2_wc, _ = v16.train_v16_gpu('Smoke_V16_Fam2', lambda: v16.Fam2_HierTriStatMoE_14Tok(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    assert (tmp_path / 'Smoke_V16_Fam2_preds.npz').is_file()
    r2_ts, r2_xs, r2_wc, _ = v16.train_v16_gpu('Smoke_V16_Fam2', lambda: v16.Fam2_HierTriStatMoE_14Tok(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    assert np.allclose(s2_ts, r2_ts, equal_nan=True)

    s4_ts, s4_xs, s4_wc, _ = v16.train_v16_gpu('Smoke_V16_Fam4', lambda: v16.Fam4_PreFiLM_HierTriStatMoE(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    bts, bxs, bwc = v16.causal_meta_blend(d, [(s2_ts, s2_xs, s2_wc), (s4_ts, s4_xs, s4_wc)], w_ts_wt=0.50, w_xs_wt=0.35, w_wc_wt=0.15, ema=0.045, sy=2020)
    res = v16.sim_v16(d, bts, bxs, bwc, w_ts_wt=0.50, w_xs_wt=0.35, w_wc_wt=0.15, ema=0.045, sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v17_apex_scaled_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v17.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[:, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v17.FamA_HierTriMoE_14Tok(),
        v17.FamB_HierTriAttnMoE_14Tok(),
        v17.FamC_HierTriMoE6_DualCtx(),
        v17.FamD_HierTriMoE_WideSlow(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert total_params > 14_000_000, f'Unexpected V17 total_params={total_params}'

    with torch.no_grad():
        xo16, xe16 = xo.half(), xe.half()
        for mod in mods:
            m16 = mod.eval().half()
            a1, a2, a3 = m16(xo16, xe16, mk, cl_t)
            assert torch.isfinite(a1).all() and torch.isfinite(a2).all() and torch.isfinite(a3).all()
            mod.float()

    rng = np.random.default_rng(170)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v17.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v17.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v17.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v17.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v17.build_v17_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    sb_ts, sb_xs, sb_wc, mb = v17.train_v17_gpu('Smoke_V17_FamB', lambda: v17.FamB_HierTriAttnMoE_14Tok(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    assert (tmp_path / 'Smoke_V17_FamB_preds.npz').is_file()
    assert mb['seed_list'] == [101]
    rb_ts, rb_xs, rb_wc, _ = v17.train_v17_gpu('Smoke_V17_FamB', lambda: v17.FamB_HierTriAttnMoE_14Tok(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    assert np.allclose(sb_ts, rb_ts, equal_nan=True)

    sc_ts, sc_xs, sc_wc, _ = v17.train_v17_gpu('Smoke_V17_FamC', lambda: v17.FamC_HierTriMoE6_DualCtx(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    sd_ts, sd_xs, sd_wc, _ = v17.train_v17_gpu(
        'Smoke_V17_FamD', lambda: v17.FamD_HierTriMoE_WideSlow(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32,
        ema_alpha=0.12, ema_klen=30, ss_w=(0.55, 0.45), wj_w=(0.50, 0.35, 0.15),
    )
    bts, bxs, bwc = v17.causal_meta_blend(d, [(sb_ts, sb_xs, sb_wc), (sc_ts, sc_xs, sc_wc), (sd_ts, sd_xs, sd_wc)], w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.05, sy=2020)
    res = v17.sim_v17(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=(0.035, 0.075), sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v18_attn_apex_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v18.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[:, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v18.Fam1_HierTriAttnMoE_14Tok(),
        v18.Fam2_PureHierAttn4_TokEmb(),
        v18.Fam3_RegimeAttnHierMoE(),
        v18.Fam4_HierCrossAttnMoE(),
        v18.Ref_V16_Fam2_HierTriMoE(),
    ]
    total_params = 0
    for idx, mod in enumerate(mods):
        mod.eval()
        if idx < 4:
            total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert total_params > 15_000_000, f'Unexpected V18 total_params={total_params}'

    with torch.no_grad():
        xo16, xe16 = xo.half(), xe.half()
        for mod in mods:
            m16 = mod.eval().half()
            a1, a2, a3 = m16(xo16, xe16, mk, cl_t)
            assert torch.isfinite(a1).all() and torch.isfinite(a2).all() and torch.isfinite(a3).all()
            mod.float()

    rng = np.random.default_rng(180)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v18.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v18.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v18.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v18.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v18.build_v18_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s2_ts, s2_xs, s2_wc, m2 = v18.train_v18_gpu(
        'Smoke_V18_Fam2_MP', lambda: v18.Fam2_PureHierAttn4_TokEmb(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam2_PureHierAttn4_TokEmb', tensor_cache=tmp_path / '_d_smoke.pt',
    )
    assert (tmp_path / 'Smoke_V18_Fam2_MP_preds.npz').is_file()
    assert m2['seed_list'] == [101, 202]
    r2_ts, r2_xs, r2_wc, _ = v18.train_v18_gpu(
        'Smoke_V18_Fam2_MP', lambda: v18.Fam2_PureHierAttn4_TokEmb(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam2_PureHierAttn4_TokEmb', tensor_cache=tmp_path / '_d_smoke.pt',
    )
    assert np.allclose(s2_ts, r2_ts, equal_nan=True)

    s3_ts, s3_xs, s3_wc, _ = v18.train_v18_gpu('Smoke_V18_Fam3', lambda: v18.Fam3_RegimeAttnHierMoE(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    s4_ts, s4_xs, s4_wc, _ = v18.train_v18_gpu('Smoke_V18_Fam4', lambda: v18.Fam4_HierCrossAttnMoE(), d, [2020], seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32)
    bts, bxs, bwc = v18.causal_meta_blend(d, [(s2_ts, s2_xs, s2_wc), (s3_ts, s3_xs, s3_wc), (s4_ts, s4_xs, s4_wc)], w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.05, temp=2.5, sy=2020)
    res = v18.sim_v18(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v19_fp32_apex_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v19.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v19.Fam1_V16Apex_HierTriMoE_FP32(),
        v19.Fam2_V17Apex_HierTriAttnMoE_FP32(),
        v19.Fam3_DeepHierTriAttnMoE_5L(),
        v19.Fam4_WideSwiHierAttnMoE_Ema10(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
            assert float(wc_p[0, -5:].abs().max()) == 0.0
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 15_000_000 < total_params < 19_000_000, f'Unexpected V19 total_params={total_params}'

    rng = np.random.default_rng(190)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v19.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v19.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v19.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v19.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v19.build_v19_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    ctx = v19._build_ctx(d, precision='fp32')
    assert ctx['use_amp'] is False and ctx['amp_dtype'] == torch.float32

    s3_ts, s3_xs, s3_wc, m3 = v19.train_v19_gpu(
        'Smoke_V19_Fam3_MP', lambda: v19.Fam3_DeepHierTriAttnMoE_5L(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_DeepHierTriAttnMoE_5L', tensor_cache=tmp_path / '_d_v19_smoke.pt',
        precision='fp32',
    )
    assert (tmp_path / 'Smoke_V19_Fam3_MP_preds.npz').is_file()
    assert m3['seed_list'] == [101, 202]
    r3_ts, r3_xs, r3_wc, _ = v19.train_v19_gpu(
        'Smoke_V19_Fam3_MP', lambda: v19.Fam3_DeepHierTriAttnMoE_5L(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_DeepHierTriAttnMoE_5L', tensor_cache=tmp_path / '_d_v19_smoke.pt',
        precision='fp32',
    )
    assert np.allclose(s3_ts, r3_ts, equal_nan=True)

    s4_ts, s4_xs, s4_wc, _ = v19.train_v19_gpu(
        'Smoke_V19_Fam4', lambda: v19.Fam4_WideSwiHierAttnMoE_Ema10(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32, ema_alpha=0.10, ema_klen=32, precision='fp32',
    )
    bts, bxs, bwc = v19.causal_meta_blend(d, [(s3_ts, s3_xs, s3_wc), (s4_ts, s4_xs, s4_wc)], w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.05, temp=2.5, sy=2020)
    res = v19.sim_v19(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=(0.04, 0.08), sy=2020)
    assert np.isfinite(res['cost1']['sharpe'])
    assert 0.0 <= res['cost1']['psr_gt0'] <= 1.0


def test_v20_macro_evo_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v20.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v20.Fam1_V16Apex_HierTriMoE_Disj(),
        v20.Fam2_RegimeGatedMacroMix_MoE(),
        v20.Fam3_DualScaleMacroMix_IC(),
        v20.Fam4_HierTriMoE_RiskBalIC(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
            assert float(wc_p[0, -5:].abs().max()) == 0.0
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 13_000_000 < total_params < 17_000_000, f'Unexpected V20 total_params={total_params}'

    rng = np.random.default_rng(200)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v20.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v20.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v20.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v20.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v20.build_v20_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s3_ts, s3_xs, s3_wc, m3 = v20.train_v20_gpu(
        'Smoke_V20_Fam3_IC_MP', lambda: v20.Fam3_DualScaleMacroMix_IC(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_DualScaleMacroMix_IC', tensor_cache=tmp_path / '_d_v20_smoke.pt',
        precision='fp32', mse_w=0.20, ic_w=0.25,
    )
    assert (tmp_path / 'Smoke_V20_Fam3_IC_MP_preds.npz').is_file()
    assert m3['seed_list'] == [101, 202]
    r3_ts, r3_xs, r3_wc, _ = v20.train_v20_gpu(
        'Smoke_V20_Fam3_IC_MP', lambda: v20.Fam3_DualScaleMacroMix_IC(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_DualScaleMacroMix_IC', tensor_cache=tmp_path / '_d_v20_smoke.pt',
        precision='fp32', mse_w=0.20, ic_w=0.25,
    )
    assert np.allclose(s3_ts, r3_ts, equal_nan=True)

    s2_ts, s2_xs, s2_wc, _ = v20.train_v20_gpu(
        'Smoke_V20_Fam2_RG', lambda: v20.Fam2_RegimeGatedMacroMix_MoE(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32, precision='fp32',
    )
    bts, bxs, bwc = v20.causal_meta_blend(d, [(s2_ts, s2_xs, s2_wc), (s3_ts, s3_xs, s3_wc)], w_ts_wt=0.50, w_xs_wt=0.35, w_wc_wt=0.15, ema=0.05, temp=2.5, sy=2020)
    res_std = v20.sim_v20(d, bts, bxs, bwc, w_ts_wt=0.50, w_xs_wt=0.35, w_wc_wt=0.15, ema=0.05, corr_lam=None, sy=2020)
    res_dc = v20.sim_v20(d, bts, bxs, bwc, w_ts_wt=0.50, w_xs_wt=0.35, w_wc_wt=0.15, ema=0.05, corr_lam=0.55, sy=2020)
    assert np.isfinite(res_std['cost1']['sharpe']) and 0.0 <= res_std['cost1']['psr_gt0'] <= 1.0
    assert np.isfinite(res_dc['cost1']['sharpe']) and 0.0 <= res_dc['cost1']['psr_gt0'] <= 1.0


def test_v21_regime_gated_apex_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v21.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v21.Fam1_RegimeGated_Disj8(),
        v21.Fam2_RegimeGated_DualScale_MoE(),
        v21.Fam3_TokenRegimeMacroMix_MoE(),
        v21.Fam4_RegimeGated_Wide256_MoE(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
            assert float(wc_p[0, -5:].abs().max()) == 0.0
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 14_000_000 < total_params < 18_000_000, f'Unexpected V21 total_params={total_params}'

    rng = np.random.default_rng(210)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v21.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v21.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v21.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v21.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v21.build_v21_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s3_ts, s3_xs, s3_wc, m3 = v21.train_v21_gpu(
        'Smoke_V21_TokReg_MP', lambda: v21.Fam3_TokenRegimeMacroMix_MoE(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_TokenRegimeMacroMix_MoE', tensor_cache=tmp_path / '_d_v21_smoke.pt',
        precision='fp32',
    )
    assert (tmp_path / 'Smoke_V21_TokReg_MP_preds.npz').is_file()
    assert m3['seed_list'] == [101, 202]
    r3_ts, r3_xs, r3_wc, _ = v21.train_v21_gpu(
        'Smoke_V21_TokReg_MP', lambda: v21.Fam3_TokenRegimeMacroMix_MoE(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_TokenRegimeMacroMix_MoE', tensor_cache=tmp_path / '_d_v21_smoke.pt',
        precision='fp32',
    )
    assert np.allclose(s3_ts, r3_ts, equal_nan=True)

    s2_ts, s2_xs, s2_wc, _ = v21.train_v21_gpu(
        'Smoke_V21_RGDual', lambda: v21.Fam2_RegimeGated_DualScale_MoE(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32, precision='fp32',
    )
    bts, bxs, bwc = v21.causal_meta_blend(d, [(s2_ts, s2_xs, s2_wc), (s3_ts, s3_xs, s3_wc)], w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, temp=2.5, sy=2020)
    res_std = v21.sim_v21(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, corr_lam=None, sy=2020)
    res_88 = v21.sim_v21(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, corr_lam=0.88, sy=2020)
    res_adp = v21.sim_v21(d, bts, bxs, bwc, w_ts_wt=0.45, w_xs_wt=0.45, w_wc_wt=0.10, ema=0.045, corr_lam='adaptive', sy=2020)
    assert np.isfinite(res_std['cost1']['sharpe']) and 0.0 <= res_std['cost1']['psr_gt0'] <= 1.0
    assert np.isfinite(res_88['cost1']['sharpe']) and 0.0 <= res_88['cost1']['psr_gt0'] <= 1.0
    assert np.isfinite(res_adp['cost1']['sharpe']) and 0.0 <= res_adp['cost1']['psr_gt0'] <= 1.0


def test_v22_portweight_apex_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v22.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v22.Fam1_TokRegDual_MoE(),
        v22.Fam2_RegGateDual_Disj8(),
        v22.Fam3_TokRegMix_Disj8(),
        v22.Fam4_RegimeGated_RegDrop_MoE(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
            assert float(wc_p[0, -5:].abs().max()) == 0.0
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 14_000_000 < total_params < 17_000_000, f'Unexpected V22 total_params={total_params}'

    rng = np.random.default_rng(220)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v22.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v22.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v22.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v22.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v22.build_v22_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s1_ts, s1_xs, s1_wc, m1 = v22.train_v22_gpu(
        'Smoke_V22_TokRegDual_MP', lambda: v22.Fam1_TokRegDual_MoE(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32, weight_decay=3.5e-2,
        workers=2, model_key='Fam1_TokRegDual_MoE', tensor_cache=tmp_path / '_d_v22_smoke.pt',
        precision='fp32',
    )
    assert (tmp_path / 'Smoke_V22_TokRegDual_MP_preds.npz').is_file()
    assert m1['seed_list'] == [101, 202]
    r1_ts, r1_xs, r1_wc, _ = v22.train_v22_gpu(
        'Smoke_V22_TokRegDual_MP', lambda: v22.Fam1_TokRegDual_MoE(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam1_TokRegDual_MoE', tensor_cache=tmp_path / '_d_v22_smoke.pt',
        precision='fp32',
    )
    assert np.allclose(s1_ts, r1_ts, equal_nan=True)

    s4_ts, s4_xs, s4_wc, _ = v22.train_v22_gpu(
        'Smoke_V22_RegDrop', lambda: v22.Fam4_RegimeGated_RegDrop_MoE(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32, weight_decay=4.0e-2, precision='fp32',
    )
    res_s1, wh_s1 = v22.sim_v22(d, s1_ts, s1_xs, s1_wc, ema=0.045, corr_lam=None, sy=2020, return_weights=True)
    res_a4, wh_a4 = v22.sim_v22(d, s4_ts, s4_xs, s4_wc, ema=0.045, corr_lam='adaptive', sy=2020, return_weights=True)
    res_eval = v22.eval_weight_matrix(d, wh_s1, sy=2020)
    assert abs(res_s1['cost1']['sharpe'] - res_eval['cost1']['sharpe']) < 1e-9
    res_blend, wh_blend = v22.blend_weight_matrices(d, [wh_s1, wh_a4], [0.60, 0.40], sy=2020, scale_gross=1.15, return_weights=True)
    assert float(np.abs(wh_blend).max()) <= 0.055 + 1e-9
    assert float(np.sum(np.abs(wh_blend), axis=1).max()) <= 2.2 + 1e-9
    res_meta = v22.causal_meta_weight_blend(d, [wh_s1, wh_a4], sy=2020, temp=2.5)
    assert np.isfinite(res_blend['cost1']['sharpe']) and 0.0 <= res_blend['cost1']['psr_gt0'] <= 1.0
    assert np.isfinite(res_meta['cost1']['sharpe']) and 0.0 <= res_meta['cost1']['psr_gt0'] <= 1.0


def test_v23_triscale_pillar_apex_odd_symmetry_and_smoke(tmp_path):
    cl_t = torch.tensor([k for k, (_, _, _, sl) in enumerate(v23.CLUSTERS) for _ in sl], dtype=torch.long)
    mk = torch.ones(2, 120, dtype=torch.bool)
    mk[0, -5:] = False
    xo, xe = torch.randn(2, 120, 144), torch.randn(2, 120, 96)

    mods = [
        v23.Fam1_TokRegDual_Disj8(),
        v23.Fam2_TokRegDual_IC12(),
        v23.Fam3_TokRegDual_PillarBal(),
        v23.Fam4_TokRegTriScale_MoE(),
    ]
    total_params = 0
    for mod in mods:
        mod.eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            ts_p, xs_p, wc_p = mod(xo, xe, mk, cl_t)
            ts_n, xs_n, wc_n = mod(-xo, xe, mk, cl_t)
            err = max(float((ts_p + ts_n).abs().max()), float((xs_p + xs_n).abs().max()), float((wc_p + wc_n).abs().max()))
            assert err < 1e-5, f'{mod.__class__.__name__} OddSym={err}'
            assert torch.isfinite(ts_p).all() and torch.isfinite(xs_p).all() and torch.isfinite(wc_p).all()
            assert float(ts_p[0, -5:].abs().max()) == 0.0
            assert float(xs_p[0, -5:].abs().max()) == 0.0
            assert float(wc_p[0, -5:].abs().max()) == 0.0
        mod.train()
        mod.zero_grad()
        t_out, x_out, w_out = mod(xo, xe, mk, cl_t)
        loss = (t_out.pow(2).mean() + x_out.pow(2).mean() + w_out.pow(2).mean())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    assert 15_000_000 < total_params < 18_000_000, f'Unexpected V23 total_params={total_params}'

    rng = np.random.default_rng(230)
    T, N = 580, 120
    dts = pd.bdate_range('2018-01-01', periods=T)
    syms = [s for _, _, _, sl in v23.CLUSTERS for s in sl]
    p_ids = [pid for _, pid, _, sl in v23.CLUSTERS for _ in sl]
    cl_ids = [k for k, (_, _, _, sl) in enumerate(v23.CLUSTERS) for _ in sl]
    costs = [cb for _, _, cb, sl in v23.CLUSTERS for _ in sl]
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dts, columns=syms)
    spy_s = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dts)
    d = v23.build_v23_tensors_from_ohlc(close_df, close_df * 1.006, close_df * 0.994, spy_s, syms, p_ids, cl_ids, costs)

    s3_ts, s3_xs, s3_wc, m3 = v23.train_v23_gpu(
        'Smoke_V23_PilBal_MP', lambda: v23.Fam3_TokRegDual_PillarBal(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32, ic_w=0.05, pillar_w=0.15,
        workers=2, model_key='Fam3_TokRegDual_PillarBal', tensor_cache=tmp_path / '_d_v23_smoke.pt',
        precision='fp32',
    )
    assert (tmp_path / 'Smoke_V23_PilBal_MP_preds.npz').is_file()
    assert m3['seed_list'] == [101, 202]
    r3_ts, r3_xs, r3_wc, _ = v23.train_v23_gpu(
        'Smoke_V23_PilBal_MP', lambda: v23.Fam3_TokRegDual_PillarBal(), d, [2020],
        seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32,
        workers=2, model_key='Fam3_TokRegDual_PillarBal', tensor_cache=tmp_path / '_d_v23_smoke.pt',
        precision='fp32',
    )
    assert np.allclose(s3_ts, r3_ts, equal_nan=True)

    s4_ts, s4_xs, s4_wc, _ = v23.train_v23_gpu(
        'Smoke_V23_TriScale', lambda: v23.Fam4_TokRegTriScale_MoE(), d, [2020],
        seeds=(101,), ckpt_dir=tmp_path, epochs=1, bsz=32, ic_w=0.08, pillar_w=0.10, precision='fp32',
    )
    res_std, wh_std = v23.sim_v23(d, s3_ts, s3_xs, s3_wc, ema=0.045, pillar_adapt=False, sy=2020, return_weights=True)
    res_pa, wh_pa = v23.sim_v23(d, s4_ts, s4_xs, s4_wc, ema=0.045, corr_lam='adaptive', pillar_adapt=True, sy=2020, return_weights=True)
    res_vt, wh_vt = v23.blend_weight_matrices(d, [wh_std, wh_pa], [0.60, 0.40], sy=2020, vol_retarget=True, return_weights=True)
    assert float(np.abs(wh_vt).max()) <= 0.055 + 1e-9
    assert float(np.sum(np.abs(wh_vt), axis=1).max()) <= 2.2 + 1e-9
    res_meta, wh_meta = v23.causal_meta_weight_blend(d, [wh_std, wh_pa], sy=2020, temp=2.5, vol_retarget=True, return_weights=True)
    assert np.isfinite(res_vt['cost1']['sharpe']) and 0.0 <= res_vt['cost1']['psr_gt0'] <= 1.0
    assert np.isfinite(res_meta['cost1']['sharpe']) and 0.0 <= res_meta['cost1']['psr_gt0'] <= 1.0








def test_v24_cluster_blockcorr_apex_odd_symmetry_and_smoke(tmp_path):
    syms = [sym for _, _, _, members in v24.CLUSTERS for sym in members]
    p_ids = [pid for _, pid, _, members in v24.CLUSTERS for _ in members]
    cl_ids = [k for k, (_, _, _, members) in enumerate(v24.CLUSTERS) for _ in members]
    costs = [cost for _, _, cost, members in v24.CLUSTERS for _ in members]
    T, N = 580, 120
    assert v24.PURGE == 65 > max(v24.HORIZONS) == 63
    cl_t = torch.tensor(cl_ids, dtype=torch.long)
    mk = torch.ones(2, N, dtype=torch.bool)
    mk[0, -5:] = False
    g = torch.Generator().manual_seed(240)
    xo = torch.randn(2, N, 144, generator=g)
    xe = torch.randn(2, N, 96, generator=g)
    total_params = 0
    for factory in (
        v24.Fam1_TokRegDual_IC12_Disj8, v24.Fam2_TokRegDual_IC18_RegDrop,
        v24.Fam3_TokRegDual_IC12_Reb5Match, v24.Fam4_TokRegDual_ClustSkip_IC12,
    ):
        mod = factory().eval()
        total_params += sum(p.numel() for p in mod.parameters())
        with torch.no_grad():
            if factory is v24.Fam4_TokRegDual_ClustSkip_IC12:
                assert mod.cl_skip_gate[-1].weight.abs().max() == 0
                assert mod.cl_skip_gate[-1].bias.abs().max() == 0
                assert mod.cl_skip_gate(xe[:, :9]).abs().max() == 0
                # Exact symmetry must also hold once the gate is active.
                mod.cl_skip_gate[-1].bias.fill_(0.1)
            for p, n in zip(mod(xo, xe, mk, cl_t), mod(-xo, xe, mk, cl_t)):
                err = float((p + n).abs().max())
                assert err == 0.0, f'{factory.__name__} OddSym={err:.2e}'
                assert torch.isfinite(p).all() and torch.isfinite(n).all()
                assert p[0, -5:].abs().max() == n[0, -5:].abs().max() == 0
        train_outputs = mod.train()(xo, xe, mk, cl_t)
        assert all(torch.isfinite(out).all() for out in train_outputs)
        sum(out.square().mean() for out in train_outputs).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())
    assert 15_000_000 < total_params < 18_000_000, f'Unexpected V24 total_params={total_params}'

    rng = np.random.default_rng(240)
    # Leave at least 126 OOS rows after the first eligible fold begins.
    dates = pd.bdate_range(end='2019-12-31', periods=445).append(pd.bdate_range('2020-01-01', periods=T - 445))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, (T, N)), axis=0)), index=dates, columns=syms)
    spy = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, T))), index=dates)
    d = v24.build_v24_tensors_from_ohlc(close, close * 1.006, close * 0.994, spy, syms, p_ids, cl_ids, costs)

    factory = v24.Fam4_TokRegDual_ClustSkip_IC12
    name = 'Smoke_V24_ClustSkip_MP'
    options = dict(seeds=(101, 202), ckpt_dir=tmp_path, epochs=1, bsz=32, ic_w=0.12,
                   workers=2, model_key=factory.__name__, tensor_cache=tmp_path / '_d_v24_smoke.pt')
    ts, xs, wc, meta = v24.train_v24_gpu(name, factory, d, [2020], **options)
    assert (tmp_path / f'{name}_preds.npz').is_file() and options['tensor_cache'].is_file()
    assert meta['seed_list'] == [101, 202]
    assert all(np.isnan(scores[:445]).all() and np.isfinite(scores[445:]).all() for scores in (ts, xs, wc))

    def unexpected_training():
        raise AssertionError('Cache reload instantiated the model')

    ts_cached, xs_cached, wc_cached, meta_cached = v24.train_v24_gpu(name, unexpected_training, d, [2020], **options)
    for got, expected in zip((ts_cached, xs_cached, wc_cached), (ts, xs, wc)):
        np.testing.assert_array_equal(got, expected)
    assert meta_cached == meta

    standalone = dict(cluster_adapt=True, sy=2020, return_weights=True)
    res_ca, wh_ca = v24.sim_v24(d, ts, xs, wc, corr_lam=None, **standalone)
    res_cb, wh_cb = v24.sim_v24(d, ts, xs, wc, corr_lam='block_adaptive', **standalone)
    assert np.isfinite(wh_ca).all() and np.isfinite(wh_cb).all()
    assert np.any(wh_ca != wh_cb)
    wh_unadapted = v24.compute_weights_v24(d, ts, xs, wc, sy=2020)
    np.testing.assert_array_equal(wh_ca[:445 + 125], wh_unadapted[:445 + 125])
    assert np.any(wh_ca[445 + 125:] != wh_unadapted[445 + 125:])

    res_vt, wh_vt = v24.blend_weight_matrices(d, [wh_ca, wh_cb], [0.60, 0.40],
                                            sy=2020, vol_retarget=True, return_weights=True)
    assert np.abs(wh_vt).max() <= 0.055 + 1e-9
    assert np.abs(wh_vt).sum(axis=1).max() <= 2.2 + 1e-9
    res_meta, wh_meta = v24.causal_meta_weight_blend(d, [wh_ca, wh_cb], sy=2020, return_weights=True)
    assert np.isfinite(wh_meta).all()
    for res in (res_ca, res_cb, res_vt, res_meta):
        assert np.isfinite(res['cost1']['sharpe']) and 0 <= res['cost1']['psr_gt0'] <= 1

    # Perturb returns at a volatility-scale update and check the decision's cutoff.
    cutoff = 445 + 126
    perturbed = dict(d, ret1=d['ret1'].copy())
    perturbed['ret1'][cutoff:] *= -1
    wh_cb_future = v24.compute_weights_v24(perturbed, ts, xs, wc, cluster_adapt=True, corr_lam='block_adaptive', sy=2020)
    np.testing.assert_array_equal(wh_cb_future[:cutoff], wh_cb[:cutoff])
    wh_raw = 0.60 * wh_ca + 0.40 * wh_cb
    wh_vt_future = v24.vol_retarget_weights(perturbed, wh_raw, sy=2020)
    np.testing.assert_array_equal(wh_vt_future[:cutoff + 1], wh_vt[:cutoff + 1])
    # The meta sleeve first updates on OOS day index 130.
    cutoff = 445 + 130
    perturbed['ret1'] = d['ret1'].copy()
    perturbed['ret1'][cutoff:] *= -1
    _, wh_meta_future = v24.causal_meta_weight_blend(perturbed, [wh_ca, wh_cb], sy=2020, return_weights=True)
    np.testing.assert_array_equal(wh_meta_future[:cutoff + 1], wh_meta[:cutoff + 1])
