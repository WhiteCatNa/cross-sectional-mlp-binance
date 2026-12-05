"""Render the six ESWA figures from frozen ledgers and archived scores."""

import hashlib
import inspect
import json
import os
import shutil
import sys
from datetime import date
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
REPO = HERE.parents[2]
BRAIN = Path("/Users/jiangzhiwei/.gemini/antigravity/brain/9cff7981-919b-416e-a290-6e395de91f2b")
SCRATCH = BRAIN / "scratch"
FIGURES = HERE / "figures"
PREVIEWS = BRAIN / "paper_eswa_figs"
DPI = 300

# Keep bytecode and Matplotlib caches out of the input trees.
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))
with TemporaryDirectory(prefix=".mpl-", dir=HERE) as config:
    previous_config = os.environ.get("MPLCONFIGDIR")
    os.environ["MPLCONFIGDIR"] = config
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
        from matplotlib.patches import FancyBboxPatch, Patch
        from matplotlib.text import Annotation, Text
        from matplotlib.ticker import FixedLocator

        # Instantiate font manager while the scoped cache directory exists.
        from matplotlib import font_manager as _font_manager
    finally:
        if previous_config is None:
            del os.environ["MPLCONFIGDIR"]
        else:
            os.environ["MPLCONFIGDIR"] = previous_config

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from roles.rsi_20261115.multi_asset import paper_external_baselines as external
from roles.rsi_20261115.multi_asset import unified_120asset_v28_multires_apex as v28

NAVY, RED, GREEN, AMBER, PURPLE, SLATE, SKY = (
    "#1e3a8a", "#b91c1c", "#047857", "#b45309", "#6d28d9", "#475569", "#0284c7"
)
INK, MUTED = "#182334", "#475569"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#64748b",
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,
})

EXT1 = "Ext1_EqualWeight_120"
EXT2 = "Ext2_RiskParity_120"
RIDGE = "Ext5_Ridge_240d"
LGB = "Ext6_LightGBM_240d"
GRN = "Ext7_UnconstrainedGRN_240d"
EMA, PIL, BD, CBD, CBC = "_EMA045", "_PilNet", "_PilNet_BlockDiag", "_ClustBlockDiag", "_ClustBlockCorr"
F24 = "Fam4_TokRegDual_ClustSkip_IC12"
F26 = "Fam2_EvenFactorAttn_ClustSkip_IC18"
F27_1 = "Fam1_EvenFactorAttn_ClustSkip_Disj8"
F27 = "Fam3_MultiResEvenFactor_ClustSkip"
F28_1 = "Fam1_MultiResEvenFactor_Disj8"
F28 = "Fam2_MultiResEvenFactor3L_ClustSkip"
E27, E28, E40, E72 = "WtEns_V27_32S", "WtEns_V28_32S", "WtEns_MultiResPool_40S", "WtEns_CleanEvenFactorPool_72S"
HYB = "_Hyb6040_PilNet_ClustBlkDiag"

SCORES = {
    RIDGE: ("paper_baselines", RIDGE),
    LGB: ("paper_baselines", LGB),
    GRN: ("paper_baselines", GRN),
    "V24_Fam4": ("multi_asset_v24", F24),
    "V26_Fam2": ("multi_asset_v26", F26),
    "V27_Fam1": ("multi_asset_v27", F27_1),
    "V27_Fam3": ("multi_asset_v27", F27),
    "V28_Fam1": ("multi_asset_v28", F28_1),
    "V28_Fam2": ("multi_asset_v28", F28),
}
DRIFT = (
    (RIDGE, "Ridge", RIDGE + EMA, None),
    (LGB, "LightGBM", LGB + EMA, LGB + CBD),
    (GRN, "Unconstrained GRN", GRN + PIL, GRN + BD),
    ("V24_Fam4", "V24 F4", F24 + "_PilAdp", F24 + CBC),
    ("V26_Fam2", "V26 F2", F26 + PIL, F26 + "_PilNet_BlockCorr"),
    ("V27_Fam3", "V27 F3", F27 + PIL, F27 + CBC),
    ("V28_Fam1", "V28 F1", F28_1 + PIL, F28_1 + CBD),
    ("V28_Fam2", "V28 F2", F28 + PIL, F28 + BD),
)
SLEEVES = {
    "V24_Fam4": "V24 F4\nStatic\nClustSkip",
    "V26_Fam2": "V26 F2\nSingle-Res\nEF",
    "V27_Fam1": "V27 F1\nEF Disj8",
    "V27_Fam3": "V27 F3\nMultiRes",
    "V28_Fam1": "V28 F1\nMultiRes\nDisj8",
    "V28_Fam2": "V28 F2\nMultiRes 3L",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results():
    external_path = RUNS / "paper_external_baselines_results.json"
    evolution_path = RUNS / "multi_asset_flagship_summary.json"
    paths = {v: RUNS / f"unified_120_v{v}_results.json" for v in (24, 26, 27, 28)}
    benchmark = json.loads(external_path.read_text())
    versions = {v: json.loads(path.read_text()) for v, path in paths.items()}
    evolution = {row["stage"]: row for row in json.loads(evolution_path.read_text())["evolution"]}
    models = dict(benchmark["models"])
    for result in versions.values():
        if models.keys() & result["models"].keys():
            raise ValueError("Portfolio identifiers must be unique across source ledgers")
        models.update(result["models"])
    return (benchmark, versions, evolution, models,
            {path.name: digest(path) for path in (external_path, evolution_path, *paths.values())})


def load_scores(key, shapes, data_id, cache_hashes, benchmark, versions):
    folder, model = SCORES[key]
    path = SCRATCH / "colab_ckpts" / folder / f"{model}_preds.npz"
    payload = path.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    receipt = path.with_suffix(".npz.sha256")
    if receipt.exists() and receipt.read_text().split() != [sha, path.name]:
        raise ValueError(f"{path}: checkpoint checksum mismatch")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        scores = tuple(archive[head] for head in ("ts", "xs", "wc"))
        meta = json.loads(str(archive["meta"]))
    if any(score.shape != shapes or np.isinf(score).any() for score in scores):
        raise ValueError(f"{path}: incompatible score panel")
    if "data_sha256" in meta and meta["data_sha256"] != data_id:
        raise ValueError(f"{path}: mismatched panel identity")
    if "cache_sha256" in meta and meta["cache_sha256"] != cache_hashes:
        raise ValueError(f"{path}: mismatched raw cache identity")
    if folder == "paper_baselines":
        expected = benchmark["training"][model]
    else:
        version = int(folder.rsplit("v", 1)[1])
        expected = versions[version]["families"][key.split("_")[-1] if version == 24 else model]
    if meta != expected:
        raise ValueError(f"{path}: metadata differs from the saved results")
    return scores, {"path": str(path.relative_to(SCRATCH)), "sha256": sha, "seed_list": meta["seed_list"]}


def auxiliary_metrics(benchmark, versions, input_hashes):
    protocol = benchmark["protocol"]
    cache = SCRATCH / "u120_cache"
    cache_hashes = {name: digest(cache / name) for name in protocol["cache_sha256"]}
    if cache_hashes != protocol["cache_sha256"]:
        raise ValueError("Frozen market cache differs from the external baseline ledger")
    panel = external._load_frozen_panel(cache)
    data_id = external.v26._data_id(panel)
    if data_id != protocol["data_sha256"]:
        raise ValueError("Rebuilt market panel differs from the archived panel")

    dates = panel["dates"]
    oos = np.isin(dates.year, protocol["years"])
    equity = panel["cls_ids"] == v28.ASSET_CLASSES.index("us_equities")
    active = oos[:, None] & equity[None, :] & panel["mask"].astype(bool)
    sleeve_names = ("TS", "XS", "WC")
    long_fractions, sleeve_sharpe, checkpoints = {}, {}, {}
    for key in SCORES:
        scores, checkpoints[key] = load_scores(
            key, panel["mask"].shape, data_id, cache_hashes, benchmark, versions
        )
        if key in {entry[0] for entry in DRIFT}:
            ts = scores[0]
            valid = active & np.isfinite(ts)
            positive = int(np.count_nonzero(valid & (ts > 0)))
            denominator = int(np.count_nonzero(valid))
            if denominator == 0:
                raise ValueError(f"{key}: no eligible finite OOS equity scores")
            long_fractions[key] = {
                "positive_asset_days": positive,
                "eligible_finite_asset_days": denominator,
                "positive_pct": 100 * positive / denominator,
            }
        if key in SLEEVES:
            sleeve_sharpe[key] = {}
            for head, mix in zip(sleeve_names, np.eye(3)):
                result = v28.sim_v28(panel, *scores, ema=0.045,
                                     w_ts_wt=mix[0], w_xs_wt=mix[1], w_wc_wt=mix[2])
                sleeve_sharpe[key][head] = result["cost1"]["sharpe"]
            print(f"Replayed TS, XS and WC for {key}", flush=True)
    return {
        "evidence_level": "descriptive",
        "oos_dates": [str(dates[oos][idx].date()) for idx in (0, -1)],
        "oos_years": protocol["years"],
        "long_score_definition": "Raw TS > 0 among active, finite US-equity OOS asset-days.",
        "us_equity_long_score_fraction": long_fractions,
        "passive_long_only_reference_pct": 100,
        "sleeve_definition": "V28 sim_v28, one-hot sleeve weights, EMA 0.045, signed annualized 1x cost Sharpe.",
        "sleeve_sharpe_1x": sleeve_sharpe,
        "checkpoint_sources": checkpoints,
        "cache_sha256": cache_hashes,
        "panel_sha256": data_id,
        "result_sources_sha256": input_hashes,
        "protocol_sha256": digest(HERE / "paper_figures_protocol.md"),
    }


def panel_title(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontsize=12, fontweight="bold", pad=15)


def paired(size, title, subtitle, left, right, bottom=0.17, top=0.79):
    fig = plt.figure(figsize=size)
    fig.text(0.035, 0.956, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.035, 0.891, subtitle, fontsize=9, color=MUTED, va="top")
    a_left, a_right = left
    b_left, b_right = right
    return fig, (
        fig.add_axes((a_left, bottom, a_right - a_left, top - bottom)),
        fig.add_axes((b_left, bottom, b_right - b_left, top - bottom)),
    )


def grid(ax, axis="y"):
    ax.grid(axis=axis, linestyle="--", color="#94a3b8", alpha=0.25)
    ax.tick_params(length=3, width=0.8)


def footnote(fig, text):
    fig.text(0.035, 0.026, text, color=MUTED, fontsize=8.2, va="bottom")


def cost1(model, metric):
    return model["cost1"][metric]


def architecture(benchmark, v28_result):
    fig = plt.figure(figsize=(13.5, 6.4))
    fig.text(0.035, 0.951, "Odd-symmetric multi-resolution latent factor network",
             fontsize=18, fontweight="bold", va="top")
    fig.text(0.035, 0.885, "MultiResEvenFactor3L-ClustSkip and the causal intra-pillar portfolio pipeline",
             fontsize=10, color=MUTED, va="top")
    ax = fig.add_axes((0.035, 0.055, 0.93, 0.77))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = v28.Fam2_MultiResEvenFactor3L_ClustSkip().eval()
    n = benchmark["protocol"]["n_assets"]
    dim = model.fnm.normalized_shape[0]
    even = model.coarse.norm.normalized_shape[0]
    odd = dim - even
    cluster_count = len(v28.CLUSTER_NAMES)
    pillars = len(v28.ASSET_CLASSES)
    # Reproduce the architecture-only V28 initialization check in FP32.
    generator = torch.Generator().manual_seed(1)
    xo = torch.randn(2, n, odd, generator=generator)
    xe = torch.randn(2, n, even, generator=generator)
    available = torch.ones(2, n, dtype=torch.bool)
    available[0, -5:] = False
    cluster_ids = torch.tensor([
        idx for idx, name in enumerate(v28.CLUSTER_NAMES)
        for _ in range(v28_result["cluster_counts"][name])
    ])
    with torch.no_grad():
        positive = model(xo, xe, available, cluster_ids)
        negative = model(-xo, xe, available, cluster_ids)
    symmetry_error = max((a + b).abs().max().item() for a, b in zip(positive, negative))
    if symmetry_error != 0:
        raise ValueError(f"V28 architecture odd-symmetry check failed: {symmetry_error}")
    params = inspect.signature(v28.v27._compute_block_diag_weights).parameters
    target_vol, gross = params["tv"].default, params["mg"].default
    # The final asset cap is also declared in the saved-baseline implementation.
    cap = external.ASSET_CAP

    def box(x, y, w, h, label, body, color, fill, size=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.6",
                                    fc=fill, ec=color, linewidth=1.05, zorder=2))
        ax.text(x + w / 2, y + h - 4, label, color=color, weight="bold", ha="center", va="top", fontsize=10)
        ax.text(x + w / 2, y + (h - 6) / 2, body, ha="center", va="center",
                fontsize=size, linespacing=1.47)

    def arrow(start, end, color=MUTED):
        ax.annotate("", xy=end, xytext=start, zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, shrinkA=1, shrinkB=1))

    def factor(stream):
        return f"K = {stream.key.out_features}, τ = {stream.temperature:g}, {len(stream.blocks)} blocks"

    for start, end in [
        ((15, 63), (18, 63)), ((35, 63), (39, 82)), ((35, 63), (39, 48)),
        ((63, 82), (67, 66)), ((63, 48), (67, 61)), ((81.5, 63), (85, 63)),
        ((92.5, 46), (92.5, 29)), ((80.4, 17), (76.4, 17)), ((47.6, 17), (43.5, 17)),
    ]:
        arrow(start, end)
    box(0.5, 46, 14.5, 34, "Inputs",
        rf"$X_{{\rm odd}}\in\mathbb{{R}}^{{{n}\times{odd}}}$" + "\nReturns and momentum\n\n"
        + rf"$X_{{\rm even}}\in\mathbb{{R}}^{{{n}\times{even}}}$" + "\nVolatility, dispersion, regime",
        NAVY, "#eff6ff", 8.6)
    box(18, 46, 17, 34, "Twin branches",
        r"$g(X_{\rm odd},X_{\rm even})$" + "\n" + r"$g(-X_{\rm odd},X_{\rm even})$"
        + f"\nShared GRN encoder\n{dim} → {dim}  ·  g1, g2",
        NAVY, "#eff6ff")
    box(39, 70, 24, 26, "Static hierarchy",
        f"{cluster_count + pillars + 1} tokens • {cluster_count} clusters / {pillars} pillars / 1 global\n"
        f"{len(model.static)}-block TokenRegime MacroMix\nZero-init even cl_skip_gate", GREEN, "#ecfdf5", 8.7)
    box(39, 32, 24, 33, "Dual-resolution latent factors",
        "Routing from even inputs only\n" + f"Coarse  {factor(model.coarse)}\n"
        f"Fine       {factor(model.fine)}\nZero-init fine_skip_gate\nEven per-asset res_gate blend",
        PURPLE, "#f5f3ff", 8.6)
    experts = model.moe.n_exp
    box(67, 46, 14.5, 34, "Context fusion",
        "FiLM using pooled context\nEven-routed SwiGLU\n"
        f"RegimeMoE · {experts} experts\nTS, XS and WC heads", AMBER, "#fffbeb", 8.2)
    box(85, 46, 14.5, 34, "Odd projection",
        r"$f=s(X_{\rm even})\,\frac{g_+-g_-}{2}$"
        + f"\nEven head scale s\nOddSym err = {symmetry_error:.2e}\n"
        + rf"$f: {len(positive)}\times({n}\times{positive[0].shape[-1]})$",
        RED, "#fef2f2", 8.7)
    ax.text(0.5, 22, "Causal portfolio layer", fontsize=11, weight="bold", color=SLATE)
    ax.text(0.5, 15.3, "Variant weights are averaged\nwithin the weight-level ensemble.",
            fontsize=8.7, color=MUTED, va="top", linespacing=1.45)
    box(80.4, 4, 19.1, 24, "Portfolio mapping",
        "TS / XS / WC sleeve weights\nTrailing risk estimates", NAVY, "#eff6ff")
    box(47.6, 4, 28.8, 24, "Intra-pillar risk and constraints",
        r"BlockDiag / ClustBlockDiag  ·  $\Sigma_{\rm cross\!\!-\!\!pillar}=0$" + "\n"
        f"Dual-vol target {target_vol:.0%}  ·  Gross {gross:g}×  ·  Asset {cap:.1%}", GREEN, "#ecfdf5")
    box(26, 4, 17.5, 24, "WtEns",
        "Weight-level ensemble\nFinal portfolio weights", SLATE, "#f1f5f9")
    return fig


def external_benchmarks(benchmark, models, auxiliary):
    protocol = benchmark["protocol"]
    fig, (a, b) = paired(
        (14.5, 6.2), "External benchmarks and the symmetry–drift trade-off",
        f"Historical walk-forward comparisons · {protocol['n_assets']} assets · "
        f"{protocol['years'][0]}–{protocol['years'][-1]} · {protocol['purge']}-day purge",
        (0.214, 0.512), (0.575, 0.974), bottom=0.21, top=0.79,
    )
    panel_title(a, "a", "Benchmark Sharpe and Ex-SPY alpha")
    rows = [
        ("Ext1 Equal-Weight (120)", EXT1),
        ("Ext2 Risk Parity (1/σ)", EXT2),
        ("Ext3 TSMOM (MOP 2012)", external.TSMOM + EMA),
        ("Ext4 CSMOM (AMP 2013)", external.CSMOM + EMA),
        ("Ext5 Ridge (240d, EMA045)", RIDGE + EMA),
        ("Ext6 LightGBM (240d, ClustBlkDiag)", LGB + CBD),
        ("Ext7 Unconstrained GRN (PilNet)", GRN + PIL),
        ("Ext7 Unconstrained GRN (BlkDiag)", GRN + BD),
        ("V27 Fam3 MultiRes (ClustBlkCorr)", F27 + CBC),
        ("V28 32S Primary (ClustBlkDiag)", E28 + CBD),
        ("V28 40S MultiRes (Hyb6040)", E40 + HYB),
        ("V28 Fam2 MultiRes3L (PilNet)", F28 + PIL),
    ]
    y = np.arange(len(rows))
    sr = [cost1(models[key], "sharpe") for _, key in rows]
    alpha = [cost1(models[key], "alpha_sharpe_ex_spy") for _, key in rows]
    a.barh(y - 0.17, sr, height=0.30, color=NAVY, label="1× OOS Sharpe")
    a.barh(y + 0.17, alpha, height=0.30, color=GREEN, label="Ex-SPY alpha Sharpe")
    a.set_yticks(y, [label for label, _ in rows], fontsize=8.6)
    a.invert_yaxis()
    a.axvline(0, lw=0.8, color=MUTED)
    a.set_xlabel("Annualized Sharpe ratio")
    a.set_xlim(min(0, *sr, *alpha) - 0.13, max(sr + alpha) + 0.22)
    grid(a, "x")
    a.tick_params(axis="y", length=0)
    a.legend(loc="upper center", bbox_to_anchor=(0.52, -0.16), ncol=2, frameon=False, fontsize=8.5)
    refs = benchmark["newey_west_ex_spy_references"]
    for i, (_, key) in enumerate(rows):
        inference = models[key].get("newey_west_ex_spy", refs.get(key, {}))
        p = inference.get("p_alpha_nw")
        glyph = "†" if p is None else "*" * sum(p < threshold for threshold in (0.05, 0.01, 0.001))
        if glyph:
            a.annotate(glyph, (alpha[i], i + 0.17), xytext=(4 if alpha[i] >= 0 else -4, 0),
                       textcoords="offset points", ha="left" if alpha[i] >= 0 else "right",
                       va="center", color=GREEN, fontsize=9)

    panel_title(b, "b", "Equity long-score fraction and 2022 Sharpe")
    grid(b)
    b.axhline(0, lw=0.8, color=MUTED)
    reference = auxiliary["passive_long_only_reference_pct"]
    b.axvline(reference, color="#94a3b8", lw=1, ls="--")
    b.set(xlim=(68, 104), ylim=(-2.63, 3.02), xlabel="Positive US-equity TS scores (% of OOS asset-days)",
          ylabel="2022 bear-market Sharpe (1× cost)")
    b.yaxis.set_label_coords(-0.063, 0.5)
    # Reserve separate callout lanes for the tightly grouped odd models and external models.
    slots = {
        "V28_Fam1": (71, 2.59), "V24_Fam4": (71, 2.15), "V26_Fam2": (71, 1.71),
        "V27_Fam3": (71, 1.27), "V28_Fam2": (71, 0.83),
        RIDGE: (74.5, -1.55), LGB: (78.5, -2.30), GRN: (89.0, 0.40),
    }
    for key, label, base, block in DRIFT:
        x = auxiliary["us_equity_long_score_fraction"][key]["positive_pct"]
        y = cost1(models[base], "subwindows")["2022_Bear"]["sharpe"]
        color = GREEN if key.startswith("V") else RED
        if block:
            y_block = cost1(models[block], "subwindows")["2022_Bear"]["sharpe"]
            b.plot([x, x], [y, y_block], color=color, lw=0.9, alpha=0.55, zorder=2)
            b.scatter(x, y_block, s=35, marker="D", fc="white", ec=color, linewidth=1, zorder=3)
        b.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=0.6, zorder=4)
        b.annotate(f"{label}  {x:.1f}%", (x, y), xytext=slots[key], fontsize=8, color=color,
                   va="center", arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkB=4))
    for key, label, y_text in ((EXT1, "Equal weight", -0.58), (EXT2, "Risk parity", -0.97)):
        y = cost1(models[key], "subwindows")["2022_Bear"]["sharpe"]
        b.scatter(reference, y, marker="s", color=SLATE, s=29, edgecolor="white", linewidth=0.5, zorder=5)
        b.annotate(label, (reference, y), (92.8, y_text), ha="right", va="center", color=SLATE, fontsize=8,
                   arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7, shrinkB=4))
    b.plot([], [], marker="o", ls="", color=SLATE, label="EMA045 / PilNet / PilAdp")
    b.plot([], [], marker="D", ls="", mfc="white", mec=SLATE, label="Block variant")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)
    footnote(fig, "Newey–West alpha inference  * p < 0.05    ** p < 0.01    *** p < 0.001    † model-level test unavailable")
    return fig


MILESTONES = [
    ("V2 Struct", "V2_Struct"), ("V3 Biased", "V3_Biased"), ("V4 OddSym", "V4_OddSym"),
    ("V8 ClustMix", "V8_ClustMix"), ("V9 FiLM", "V9_FiLM"), ("V13 TriStatMoE", "V13_TriStatMoE"),
    ("V16 HierTriMoE", "V16_HierTriMoE_EMA05"), ("V17 HierTriAttnMoE", "V17_HierTriAttnMoE_EMA05"),
    ("V20 RegimeGated", "V20_RegimeGated_EMA045"), ("V22 Core6 Meta", "V22_Core6_48S_CausalMeta"),
    ("V23 Elite15 PilAdp", "V23_Elite15_120S_PilAdp"), ("V24 ClustSkip CBC", "V24_ClustSkip_ClustBlkCorr"),
    ("V25 32S PilNet", "V25_32S_PilNet"), ("V26 EvenFactor BC", "V26_EvenFactor_ClustSkip_BlkCorr"),
    ("V27 MultiRes CBC", "V27_MultiResEvenFactor_ClustBlkCorr"), ("V28 32S PilNet", "V28_32S_PilNet"),
    ("V28 40S Hyb6040", "V28_MultiRes40S_Hyb6040"), ("V28 3L PilNet", "V28_MultiRes3L_PilNet"),
]


def evolution_and_wealth(models, evolution, years):
    fig, (a, b) = paired(
        (14.5, 5.8), "Walk-forward progression and cumulative wealth",
        "Selected V2–V28 milestones and saved monthly net returns · historical descriptive evidence",
        (0.075, 0.488), (0.555, 0.974), bottom=0.35, top=0.77,
    )
    # The wealth panel needs less room for tick labels and uses it for the series key.
    b.set_position([0.555, 0.31, 0.419, 0.46])
    panel_title(a, "a", "Architecture and portfolio ablation ladder")
    grid(a)
    x = np.arange(len(MILESTONES))
    for key, label, color, marker, line in (
        ("sharpe_1x", "1× Sharpe", NAVY, "o", "-"),
        ("sharpe_2x", "2× Sharpe", SKY, "s", "--"),
        ("alpha_sharpe_ex_spy", "Ex-SPY alpha Sharpe", GREEN, "^", ":"),
    ):
        a.plot(x, [evolution[stage][key] for _, stage in MILESTONES],
               marker=marker, ms=3.6, lw=1.5, ls=line, color=color, label=label)
    a.axhline(0, color="#94a3b8", lw=0.7)
    a.set_xticks(x, [row[0] for row in MILESTONES], rotation=90, fontsize=8)
    a.set_ylabel("Annualized Sharpe ratio")
    a.margins(y=0.13)
    v25_idx = [i for i, row in enumerate(MILESTONES) if row[1] == "V25_32S_PilNet"][0]
    a.axvspan(v25_idx - 0.35, v25_idx + 0.35, color=RED, alpha=0.10, lw=0)
    a.get_xticklabels()[v25_idx].set_color(RED)
    a.legend(loc="lower right", ncol=3, frameon=False, fontsize=8)
    fig.text(0.075, 0.064, "Red column marks the V25 negative ablation.", color=RED, fontsize=8.2)

    panel_title(b, "b", "Monthly wealth from an initial $1.00")
    grid(b)
    bear = date(2022, 1, 1), date(2023, 1, 1)
    b.axvspan(*bear, color=RED, alpha=0.08, lw=0)
    series = [
        ("Ext1 Equal-Weight", EXT1, SLATE, "--"), ("Ext2 Risk Parity", EXT2, "#64748b", ":"),
        ("Ext6 LightGBM CBD", LGB + CBD, AMBER, "-."),
        ("V24 ClustSkip CBC", F24 + CBC, GREEN, "-"),
        ("V28 32S CBD (primary)", E28 + CBD, NAVY, "--"),
        ("V28 40S MultiRes Hyb6040", E40 + HYB, SKY, "-."),
        ("V28 Fam2 MultiRes3L PilNet", F28 + PIL, PURPLE, "-"),
    ]
    for label, key, color, line in series:
        monthly = models[key]["monthly_rets_1x"]
        months = sorted(monthly)
        closing = [date.fromisoformat(f"{month}-01") for month in months]
        # Use the next month boundary as the close of each return interval.
        closing = [date(day.year + (day.month == 12), day.month % 12 + 1, 1) for day in closing]
        closing[-1] = date.fromisoformat(models[key]["latest_date"])
        timeline = [date.fromisoformat(f"{months[0]}-01"), *closing]
        wealth = np.r_[1.0, np.cumprod(1 + np.array([monthly[month] for month in months]) / 100)]
        b.plot(timeline, wealth, color=color, ls=line, lw=1.7, label=label)
        if key == F28 + PIL:
            peak_idx = int(np.argmax(wealth))
            peak = timeline[peak_idx], wealth[peak_idx]
            b.scatter(*peak, color=PURPLE, s=23, zorder=4)
            b.annotate(f"Monthly peak ${peak[1]:.2f}", peak,
                       xytext=(-7, 5), textcoords="offset points", ha="right", va="bottom",
                       color=PURPLE, fontsize=8.5, weight="bold")
    b.set_xticks([date(year, 1, 1) for year in years])
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    b.set_xlim(date(years[0], 1, 1), date(years[-1] + 1, 2, 1))
    b.set_ylabel("Net wealth (USD, 1× cost)")
    b.margins(y=0.14)
    handles, labels = b.get_legend_handles_labels()
    b.legend([*handles, Patch(fc=RED, alpha=0.08)], [*labels, "2022 bear market"],
             loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, frameon=False)
    return fig


def tail_risk_and_pillars(benchmark, versions, models, evolution):
    fig, (a, b) = paired(
        (14.5, 5.8), "Tail risk and four-pillar return attribution",
        "Historical comparison of drawdown, risk-adjusted return and cumulative net pillar contributions",
        (0.072, 0.48), (0.59, 0.975), bottom=0.23, top=0.79,
    )
    panel_title(a, "a", "Drawdown–Calmar frontier")
    panel_title(b, "b", "Cumulative net return by pillar")
    grid(a, "both")
    ext = [(cost1(m, "mdd_pct"), cost1(m, "calmar")) for m in benchmark["models"].values()]
    history = {(row["mdd_pct"], row["calmar"]) for stage, row in evolution.items()
               if 15 <= int(stage.split("_")[0][1:]) <= 28}
    history.update((cost1(m, "mdd_pct"), cost1(m, "calmar"))
                   for result in versions.values() for key, m in result["models"].items()
                   if not key.startswith("0_"))
    a.scatter(*zip(*sorted(history)), s=16, c="#bac9df", edgecolors="white", linewidth=0.3, label="V15–V28")
    a.scatter(*zip(*ext), s=21, marker="s", c="#64748b", edgecolors="white", linewidth=0.3, label="External")
    points = set(ext) | history
    frontier = sorted((x, y) for x, y in points if not any(
        ox >= x and oy >= y and (ox > x or oy > y) for ox, oy in points
    ))
    a.plot(*zip(*frontier), c=GREEN, lw=1.0, marker="o", mfc="white", ms=4, label="Efficient frontier")
    highlights = [
        ("V24 ClustSkip CBC", F24 + CBC, NAVY),
        ("V27 Fam3 CBC", F27 + CBC, SKY),
        ("V28 Fam2 3L BD", F28 + BD, PURPLE),
        ("V28 40S BD", E40 + BD, GREEN),
        ("V28 32S CBD", E28 + CBD, NAVY),
        ("Ext6 LightGBM CBD", LGB + CBD, AMBER),
        ("Ext1 Equal-Weight", EXT1, SLATE),
    ]
    # A right-side callout lane preserves every named point in the dense region.
    a.set_xlim(min(x for x, _ in points) - 1.2, max(x for x, _ in points) + 2.0)
    a.margins(y=0.12)
    for idx, (label, key, color) in enumerate(highlights):
        model = models[key]
        x, y = cost1(model, "mdd_pct"), cost1(model, "calmar")
        a.scatter(x, y, s=96, marker="*", color=color, edgecolor="white", linewidth=0.6, zorder=5)
        a.annotate(f"{label}\n{y:.3f}  /  {x:.2f}%", (x, y),
                   xytext=(1.027, 0.96 - idx * 0.127), textcoords="axes fraction",
                   ha="left", va="center", color=color, fontsize=7.5, linespacing=1.16,
                   arrowprops=dict(arrowstyle="-", color=color, lw=0.65, shrinkB=5), zorder=6)
    # Leave the callout lane between panels rather than obscuring the observations.
    a.set_position([0.067, 0.23, 0.375, 0.56])
    a.set(xlabel="Maximum drawdown (%)", ylabel="Calmar ratio")
    a.legend(loc="lower left", ncol=1, fontsize=7.9, frameon=False)
    comparators = [
        ("Ext6 LGB\nCBD", LGB + CBD), ("Ext7 GRN\nPilNet BD", GRN + BD),
        ("V24 ClustSkip\nCBC", F24 + CBC), ("V27 Fam3\nPilNet BD", F27 + BD),
        ("V28 40S\nHyb6040", E40 + HYB), ("V28 72S\nCleanEF CBD", E72 + CBD),
    ]
    pillars = [
        ("US Equities", "us_equities", NAVY), ("Global ETFs", "global_etfs", AMBER),
        ("Global Futures", "global_futures", GREEN), ("Crypto Majors", "crypto_majors", PURPLE),
    ]
    x = np.arange(len(comparators))
    grid(b)
    b.axhline(0, color=MUTED, lw=0.75)
    width = 0.19
    values = np.array([[models[key]["class_attr"][pillar]["tot_ret_pct"] for _, key in comparators]
                       for _, pillar, _ in pillars])
    for i, (label, _, color) in enumerate(pillars):
        b.bar(x + (i - 1.5) * width, values[i], width=width * 0.90, color=color, label=label)
    for pillar, index in ((1, 1), (2, 3)):
        y = values[pillar, index]
        b.annotate(f"{y:+.1f}%", (x[index] + (pillar - 1.5) * width, y),
                   xytext=(12, 26) if y > 0 else (0, -4), textcoords="offset points",
                   ha="center", va="bottom" if y > 0 else "top", fontsize=8.2,
                   color=pillars[pillar][2], weight="bold",
                   arrowprops=dict(arrowstyle="-", lw=0.7, color=pillars[pillar][2]) if y > 0 else None)
    ticklabels = [
        f"{label}\n{np.count_nonzero(values[:, i] > 0)}/{len(pillars)} positive"
        for i, (label, _) in enumerate(comparators)
    ]
    b.set_xticks(x, ticklabels, fontsize=7.9)
    b.set_ylabel("Cumulative net return (%)")
    b.yaxis.set_label_coords(-0.045, 0.5)
    b.set_ylim(min(-2, values.min() - 5), values.max() + 6)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.205), ncol=2, frameon=False, fontsize=8.3)
    footnote(fig, "Stars highlight named comparators. The frontier uses all displayed variants. BD = BlockDiag, CBD = ClustBlockDiag, CBC = ClustBlockCorr.")
    return fig


def yearly_and_sleeves(models, auxiliary, years):
    fig, (a, b) = paired(
        (14.5, 5.8), "Calendar-year regimes and sleeve decomposition",
        "Annualized net Sharpe at 1× cost · sleeves replayed independently from frozen scores",
        (0.185, 0.48), (0.593, 0.973), bottom=0.235, top=0.795,
    )
    panel_title(a, "a", "Calendar-year Sharpe")
    panel_title(b, "b", "Single-sleeve Sharpe by architecture")
    rows = [
        ("Ext1 Equal-Weight", EXT1), ("Ext2 Risk Parity", EXT2), ("Ext5 Ridge (EMA045)", RIDGE + EMA),
        ("Ext6 LightGBM (ClustBlkDiag)", LGB + CBD), ("Ext7 Unconstrained (PilNet)", GRN + PIL),
        ("Ext7 Unconstrained (BlkDiag)", GRN + BD), ("V24 ClustSkip (ClustBlkCorr)", F24 + CBC),
        ("V27 Fam3 (ClustBlkCorr)", F27 + CBC), ("V28 32S (ClustBlkDiag)", E28 + CBD),
        ("V28 40S (Hyb6040)", E40 + HYB), ("V28 Fam2 3L (BlkDiag)", F28 + BD),
    ]
    values = np.array([[cost1(models[key], "yearly_sharpe")[str(year)]["sharpe"] for year in years]
                       for _, key in rows])
    limit = np.ceil(np.abs(values).max())
    img = a.pcolormesh(np.arange(len(years) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5,
                       values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                       linewidth=0.5, edgecolors="white", rasterized=False)
    a.invert_yaxis()
    a.set_yticks(np.arange(len(rows)), [label for label, _ in rows], fontsize=8.4)
    a.set_xticks(np.arange(len(years)), years)
    a.tick_params(length=0)
    for spine in a.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        rgb = np.array(img.cmap(img.norm(value))[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        lum = linear @ [0.2126, 0.7152, 0.0722]
        a.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=7.8,
               color="black" if lum > 0.179 else "white")
    bar = fig.colorbar(img, cax=fig.add_axes((0.49, 0.235, 0.010, 0.56)))
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=8, length=2)
    bar.set_ticks(np.linspace(-limit, limit, 5))
    grid(b)
    b.axhline(0, color=MUTED, lw=0.75)
    x = np.arange(len(SLEEVES))
    width = 0.23
    replay = auxiliary["sleeve_sharpe_1x"]
    for i, (head, color) in enumerate(zip(("TS", "XS", "WC"), (NAVY, GREEN, AMBER))):
        b.bar(x + (i - 1) * width, [replay[key][head] for key in SLEEVES],
              width=width * 0.9, color=color, label=head)
    b.set_xticks(x, SLEEVES.values(), fontsize=8.1)
    b.set_ylabel("Annualized Sharpe ratio")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.205), ncol=3, frameon=False, fontsize=8.8)
    footnote(fig, "TS = time series. XS = cross section. WC = within class. Each replay uses a single sleeve with EMA 0.045.")
    return fig


def dsr_and_replication(versions, models):
    fig, (a, b) = paired(
        (14.5, 5.6), "Deflated Sharpe sensitivity and block-diagonal replication",
        "Pre-registered primary portfolios · Ex-SPY statistical sensitivity and descriptive Calmar comparisons",
        (0.074, 0.48), (0.655, 0.951), bottom=0.23, top=0.78,
    )
    panel_title(a, "a", "Ex-SPY DSR at 150 effective trials")
    panel_title(b, "b", "Calmar before and after preconditioning")
    windows = ("full", "2019_2022", "2023_2026", "2025_2026")
    x = np.arange(len(windows))
    grid(a)
    curves = {}
    for version, color in ((26, SLATE), (27, SKY), (28, PURPLE)):
        d = versions[version]
        for index, primary in enumerate(d["pre_registered_primaries"]):
            audit = d["dsr_audit"][primary]
            y = [100 * audit[w]["ex_spy"]["n_eff"]["150"]["dsr"] for w in windows]
            curves[version, index] = y
            label = primary.split("32S_", 1)[1].replace("PilNet_BlockCorr", "BlockCorr")
            a.plot(x, y, color=color, lw=1.7, marker=("o", "s")[index], ms=4.6,
                   ls=("-", "--")[index], label=f"V{version} {label}")
    a.set_xticks(x, ("Full 2019–26", "2019–2022", "2023–2026", "2025–2026"), fontsize=8.5)
    a.set(xlim=(-0.16, 4.0), ylim=(40, 105), ylabel="Deflated Sharpe probability (%)")
    a.annotate(f"{max(curves[28, 0][0], curves[28, 1][0]):.1f}% full-period peak",
               (0, curves[28, 1][0]), xytext=(0.24, 102.4), color=PURPLE, fontsize=8.5,
               arrowprops=dict(arrowstyle="-", lw=0.7, color=PURPLE), va="center")
    for index in range(2):
        final = curves[28, index][-1]
        delta = final - curves[27, index][-1]
        a.annotate(f"{final:.1f}%\n{delta:+.1f} pp",
                   (3, final), xytext=(3.29, 88.2 - index * 11), ha="left", va="center",
                   color=PURPLE, fontsize=8.2, linespacing=1.12,
                   arrowprops=dict(arrowstyle="-", lw=0.75, color=PURPLE))
    a.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=False)
    pairs = [
        ("Ext6 LightGBM", LGB + EMA, LGB + CBD),
        ("Ext7 Unconstrained", GRN + PIL, GRN + BD),
        ("V27 32S", E27 + PIL, E27 + BD),
        ("V27 Fam3", F27 + PIL, F27 + BD),
        ("V28 32S", E28 + PIL, E28 + CBD),
        ("V28 40S MultiRes", E40 + PIL, E40 + BD),
        ("V28 Fam2 3L", F28 + PIL, F28 + BD),
    ]
    grid(b, "x")
    b.set_yticks(np.arange(len(pairs)), [label for label, _, _ in pairs], fontsize=8.5)
    max_after = 0
    for i, (_, base, block) in enumerate(pairs):
        before, after = (cost1(models[key], "calmar") for key in (base, block))
        max_after = max(max_after, after)
        b.plot([before, after], [i, i], lw=1.7, color="#94a3b8")
        b.scatter(before, i, s=38, color=SLATE, edgecolor="white", linewidth=0.5, zorder=3)
        b.scatter(after, i, s=52, color=GREEN, marker="D", edgecolor="white", linewidth=0.5, zorder=3)
        b.annotate(f"{after - before:+.3f}", (after, i), xytext=(7, 0), textcoords="offset points",
                   va="center", color=GREEN, fontsize=8.2)
    b.set_xlim(0.35, max_after + 0.23)
    b.set_ylim(len(pairs) - 0.5, -0.5)
    b.set_xlabel("Calmar ratio (1× cost)")
    b.plot([], [], "o", ls="", color=SLATE, label="PilNet / EMA045")
    b.plot([], [], "D", ls="", color=GREEN, label="BlockDiag / ClustBlockDiag")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.1)
    footnote(fig, "DSR labels show V28 changes versus the corresponding V27 primary slot. Calmar labels show within-family differences.")
    return fig


def check_text(fig, index):
    """Assert nonintersection using the reference plot's label-only extents."""
    # Matplotlib locators may create candidate ticks just outside the view.
    # Freeze the in-range tick locations so the text walk sees rendered ticks only.
    for ax in fig.axes:
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lower, upper = sorted(axis.get_view_interval())
            ticks = axis.get_majorticklocs()
            if any(not lower <= tick <= upper for tick in ticks):
                axis.set_major_locator(FixedLocator([tick for tick in ticks if lower <= tick <= upper]))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for label in fig.findobj(Text):
        if not label.get_visible() or not label.get_text():
            continue
        patch = label.get_bbox_patch() if isinstance(label, Annotation) else None
        box = patch.get_window_extent(renderer) if patch else Text.get_window_extent(label, renderer)
        if box.width > 0 and box.height > 0 and fig.bbox.overlaps(box):
            if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
                raise AssertionError(f"Fig {index}: label extends outside the canvas: {label.get_text()!r}")
            boxes.append((label.get_text(), box))
    overlaps = [(first, second) for (first, a), (second, b) in combinations(boxes, 2) if a.overlaps(b)]
    if overlaps:
        raise AssertionError(f"Fig {index}: overlapping text labels: {overlaps}")
    print(f"Fig {index}: checked {len(boxes)} text boxes, 0 overlaps", flush=True)


def main():
    benchmark, versions, evolution, models, input_hashes = load_results()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        auxiliary = auxiliary_metrics(benchmark, versions, input_hashes)
    years = benchmark["protocol"]["years"]
    outputs = (
        ("fig1_architecture", architecture(benchmark, versions[28])),
        ("fig2_external_benchmarks", external_benchmarks(benchmark, models, auxiliary)),
        ("fig3_evolution_and_wealth", evolution_and_wealth(models, evolution, years)),
        ("fig4_tail_risk_and_pillars", tail_risk_and_pillars(benchmark, versions, models, evolution)),
        ("fig5_yearly_and_sleeves", yearly_and_sleeves(models, auxiliary, years)),
        ("fig6_dsr_and_replication", dsr_and_replication(versions, models)),
    )
    for index, (_, fig) in enumerate(outputs, start=1):
        check_text(fig, index)

    FIGURES.mkdir(exist_ok=True)
    PREVIEWS.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=HERE) as temp:
        stage = Path(temp)
        metrics = "paper_auxiliary_metrics.json"
        (stage / metrics).write_text(json.dumps(auxiliary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        for stem, fig in outputs:
            fig.savefig(stage / f"{stem}.pdf", dpi=DPI, metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(stage / f"{stem}.png", dpi=DPI)
            plt.close(fig)
        paths = [HERE / metrics, Path(__file__), HERE / "paper_figures_protocol.md"]
        (stage / metrics).replace(paths[0])
        for stem, _ in outputs:
            for suffix in (".pdf", ".png"):
                target = FIGURES / (stem + suffix)
                (stage / target.name).replace(target)
                paths.append(target)
            shutil.copyfile(target, PREVIEWS / target.name)
        (stage / "paper_figures.sha256").write_text(
            "".join(f"{digest(path)}  {path.relative_to(HERE)}\n" for path in paths)
        )
        (stage / "paper_figures.sha256").replace(HERE / "paper_figures.sha256")
    print(f"Saved {len(outputs)} PDF/PNG pairs at {DPI} DPI, metrics, SHA-256 receipts and preview copies.")


if __name__ == "__main__":
    main()
