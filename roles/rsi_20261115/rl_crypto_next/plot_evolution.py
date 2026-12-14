"""Publication-grade 4-panel (300 DPI) RL Crypto Next (V1–V16) Evolution, Pareto & Rigor Plotter."""
from __future__ import annotations

import argparse
import json
import math
import shutil
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, eval_crypto_weight_matrix, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.evolution_report import DEFAULT_SUMMARY_JSON, build_evolution_report

DEFAULT_FIG_PATH = PKG_DIR / 'rl_crypto_next_evolution.png'
DEFAULT_RUNS_FIG_COPY = NEXT_RUNS_DIR / 'rl_crypto_next_evolution.png'
DEFAULT_BRAIN_COPY = Path(
    '/Users/jiangzhiwei/.gemini/antigravity/brain/9cff7981-919b-416e-a290-6e395de91f2b/rl_crypto_next_evolution.png'
)
MIN_PT = 8.0

OI = {
    'black': '#0F172A',
    'orange': '#E69F00',
    'sky': '#56B4E9',
    'green': '#009E73',
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'purple': '#7C3AED',
    'teal': '#0D9488',
    'crimson': '#DC2626',
    'grey': '#64748B',
    'light_grey': '#94A3B8',
}


def check_text(fig: plt.Figure, min_pt: float = MIN_PT) -> dict:
    """Assert typography readability & zero pairwise overlaps across every visible label."""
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
    boxes: list[tuple[str, object]] = []
    min_seen = 999.0

    for label in fig.findobj(Text):
        if not label.get_visible() or not label.get_text().strip():
            continue
        patch = label.get_bbox_patch() if isinstance(label, Annotation) else None
        box = patch.get_window_extent(renderer) if patch else Text.get_window_extent(label, renderer)
        if box.width > 0 and box.height > 0 and fig.bbox.overlaps(box):
            fs = float(label.get_fontsize())
            min_seen = min(min_seen, fs)
            if fs < min_pt - 1e-6:
                raise AssertionError(f'Text below {min_pt}pt ({fs:.1f}pt): {label.get_text()!r}')
            if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
                raise AssertionError(f'Text outside canvas: {label.get_text()!r}')
            boxes.append((label.get_text(), box))

    overlaps = [(t1, t2) for (t1, b1), (t2, b2) in combinations(boxes, 2) if b1.overlaps(b2)]
    if overlaps:
        raise AssertionError(f'Overlapping text labels ({len(overlaps)}): {overlaps[:6]}')
    return {'n_labels_checked': len(boxes), 'min_fontsize_pt': round(min_seen, 2), 'n_overlaps': 0}


def place_annotations_collision_free(fig: plt.Figure, ax: plt.Axes, items: list[dict], *, pad_pt: float = 2.5) -> list[Annotation]:
    """Deterministic greedy collision-free annotation placer (0 overlaps guaranteed)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.get_dpi()
    pad_px = pad_pt * dpi / 72.0
    ax_box = ax.get_window_extent(renderer)
    inner = Bbox.from_extents(ax_box.x0 + 3.0, ax_box.y0 + 3.0, ax_box.x1 - 3.0, ax_box.y1 - 3.0)
    occupied: list[Bbox] = []
    for lbl in fig.findobj(Text):
        if lbl.get_visible() and lbl.get_text().strip():
            patch = lbl.get_bbox_patch() if isinstance(lbl, Annotation) else None
            occupied.append(patch.get_window_extent(renderer) if patch else Text.get_window_extent(lbl, renderer))
    if ax.get_legend() is not None and ax.get_legend().get_visible():
        occupied.append(ax.get_legend().get_window_extent(renderer))

    slots_base = [
        (0, 18), (38, 14), (-38, 14), (48, 0), (-48, 0), (38, -16), (-38, -16), (0, -20),
        (58, 22), (-58, 22), (58, -22), (-58, -22), (0, 30), (0, -32), (76, 8), (-76, 8),
        (74, 30), (-74, 30), (74, -30), (-74, -30), (96, -8), (-96, -8), (30, 38), (-30, 38),
        (30, -38), (-30, -38), (112, 16), (-112, 16), (112, -18), (-112, -18), (0, 46), (0, -46),
    ]
    placed: list[Annotation] = []
    for it in items:
        slots = ([it['preferred']] if it.get('preferred') else []) + slots_base
        chosen = None
        for dx, dy in slots:
            ann = ax.annotate(
                it['text'],
                xy=it['xy'],
                xytext=(dx, dy),
                textcoords='offset points',
                ha='center',
                va='center',
                fontsize=it.get('fontsize', 8.0),
                fontweight=it.get('fontweight', 'normal'),
                color=it.get('text_color', OI['black']),
                bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor=it['color'], lw=0.75, alpha=0.94),
                arrowprops=dict(arrowstyle='-', color=it.get('arrow_color', '#94A3B8'), lw=0.75, shrinkA=1, shrinkB=4),
                zorder=8,
            )
            ann.update_positions(renderer)
            tb = Text.get_window_extent(ann, renderer)
            margin = 0.20 * float(ann.get_fontsize()) * dpi / 72.0 + 1.5
            b = Bbox.from_extents(tb.x0 - margin, tb.y0 - margin, tb.x1 + margin, tb.y1 + margin)
            bp = Bbox.from_extents(b.x0 - pad_px, b.y0 - pad_px, b.x1 + pad_px, b.y1 + pad_px)
            if (
                b.x0 >= inner.x0 and b.x1 <= inner.x1 and b.y0 >= inner.y0 and b.y1 <= inner.y1
                and not any(bp.overlaps(ob) for ob in occupied)
            ):
                chosen = (ann, b)
                break
            ann.remove()
        if chosen is not None:
            occupied.append(chosen[1])
            placed.append(chosen[0])
    return placed


def _compute_wealth_and_dd(bundle, w_mat: np.ndarray, start: str = '2024-01-01', end: str = '2026-09-01') -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(w_mat[prev_idx], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    nr = np.sum(we * bundle.ret1[oix] - we * bundle.funding[oix], axis=1) - (
        0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(bundle.vol_ref[prev_idx] * (dw ** 1.5), axis=1)
    )
    eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd_pct = (eq / pk - 1.0) * 100.0
    return ts[oix], eq, dd_pct


def _load_ckpt_weights(ckpt_root: Path, gen: int, model_name: str) -> np.ndarray | None:
    p = ckpt_root / f'v{gen}' / f'{model_name}_oos.npz'
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        if 'weights_4h' in z:
            return np.asarray(z['weights_4h'], dtype=np.float32)
        if 'val_gated_weights' in z:
            return np.asarray(z['val_gated_weights'], dtype=np.float32)
        if 'seed_weights' in z:
            return np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
    return None


def _est_ann_ret(rec: dict) -> float:
    if rec.get('ann_ret_pct') is not None:
        return float(rec['ann_ret_pct'])
    return float(rec['calmar']) * abs(float(rec['mdd_pct']))


def _pick_pillars(records: list[dict]) -> list[tuple[dict, str]]:
    by_model = {r['model']: r for r in records}
    pillars: list[tuple[dict, str]] = []
    for m, short in [
        ('RL_Crypto_V1_OddSymPPO_CryptoReward', 'V1'),
        ('V2_WtEns_OddSym_12S', 'V2'),
        ('V4_WtEns_16S_CorrRetarget', 'V4'),
        ('V5_WtEns_16S_Raw', 'V5'),
        ('V2V3V4V5_GrandRL_WtEns_CorrRetarget', 'V5\n60S'),
    ]:
        if m in by_model:
            pillars.append((by_model[m], short))

    for g, short in [
        (7, 'V7'),
        (9, 'V9'),
        (11, 'V11'),
        (12, 'V12'),
        (13, 'V13\nFiLM'),
        (14, 'V14\nMultiA'),
        (15, 'V15\nW4Law'),
        (16, 'V16\nPure'),
    ]:
        pure_cands = [r for r in records if r['gen_num'] == g and not r.get('is_anchor') and r['model'].startswith(f'V{g}_')]
        if pure_cands:
            pillars.append((max(pure_cands, key=lambda r: r['sr_1x']), short))

    prereg = [r for r in records if not r.get('is_anchor') and 'PreReg_AllInclusive' in r['model']]
    if prereg:
        pillars.append((max(prereg, key=lambda r: (r['gen_num'], r['sr_1x'])), 'PreReg\nAll'))

    apex_cands = [
        r for r in records
        if not r.get('is_anchor') and any(tok in r['model'] for tok in ('Hier2L_PreStagV6_Balanced', 'Hier2L_PreStagV6_Growth', 'GrandApex', '2LevelApex'))
    ]
    if apex_cands:
        pillars.append((max(apex_cands, key=lambda r: (r['sr_2x'], r['sr_1x'])), 'Grand\nApex'))
    return pillars


def _pick_key_live_models(records: list[dict]) -> dict[str, dict]:
    live = [r for r in records if not r.get('is_anchor')]
    picked: dict[str, dict] = {}
    if not live:
        return picked
    top_gen = max(r['gen_num'] for r in live)
    top_live = [r for r in live if r['gen_num'] == top_gen]

    def _best(cands, key=lambda r: (r['sr_2x'], r['sr_1x'])):
        return max(cands, key=key) if cands else None

    for k, pred, key_fn in [
        ('v13_pure', lambda r: r['gen_num'] == 13 and r['model'].startswith('V13_'), lambda r: r['sr_1x']),
        ('v15_pure', lambda r: r['gen_num'] == 15 and r['model'].startswith('V15_'), lambda r: r['sr_1x']),
        ('v16_pure', lambda r: r['gen_num'] == 16 and r['model'].startswith('V16_'), lambda r: r['sr_1x']),
        ('prereg', lambda r: 'PreReg_AllInclusive' in r['model'], lambda r: (r['gen_num'], r['sr_1x'])),
        ('hier_un', lambda r: 'Hier2L_Unscaled' in r['model'], lambda r: (r['gen_num'], r['sr_1x'])),
        ('hier_bal', lambda r: 'Hier2L_PreStagV6_Balanced' in r['model'], lambda r: (r['gen_num'], r['sr_1x'])),
        ('hier_gro', lambda r: 'Hier2L_PreStagV6_Growth' in r['model'], lambda r: (r['gen_num'], r['sr_1x'])),
        ('stag_cons', lambda r: 'Stag12_DVolCorr_Cons' in r['model'], lambda r: (r['gen_num'], r['calmar'])),
        ('stag_bal', lambda r: 'Stag12_DVolCorr_Bal' in r['model'] or 'Stag12_DVolCorr_Balanced' in r['model'], lambda r: (r['gen_num'], r['calmar'])),
        ('stag_gro', lambda r: 'Stag12_DVolCorr_Grow' in r['model'] or 'Stag12_DVolCorr_Growth' in r['model'], lambda r: (r['gen_num'], r['calmar'])),
    ]:
        hit = _best([r for r in live if pred(r)], key_fn)
        if hit is not None:
            picked[k] = hit

    if 'hier_bal' not in picked:
        hit = _best(top_live, lambda r: (r['sr_2x'], r['sr_1x']))
        if hit is not None:
            picked['best_top'] = hit
    return picked


def render_evolution_figure(
    report: dict,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    out_path: Path = DEFAULT_FIG_PATH,
    brain_copy_path: Path | None = DEFAULT_BRAIN_COPY,
    dpi: int = 300,
) -> dict:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9.0,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.2,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.2,
        'legend.fontsize': 8.0,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.8,
        'grid.color': '#E2E8F0',
        'grid.linewidth': 0.65,
    })

    records = report['records']
    pillars = _pick_pillars(records)
    live_gens = report.get('live_generations', [])
    top_gen = live_gens[-1] if live_gens else 'V6'
    key_live = _pick_key_live_models(records)

    fig = plt.figure(figsize=(22.0, 13.4), dpi=dpi, facecolor='white')
    outer = gridspec.GridSpec(2, 2, left=0.048, right=0.968, top=0.908, bottom=0.062, wspace=0.22, hspace=0.33)
    fig.suptitle(
        f'RL Crypto Evolution (V1–{top_gen}): Odd-Symmetric CVaR-SHAC, 60-Agent Physics Laws & Pareto Risk Frontier (16 Binance Perps)',
        fontsize=13.0, fontweight='bold', color=OI['black'], y=0.968,
    )

    # =========================================================================
    # Panel (a): V1..TopGen Progression (1x/2x/Ex-BTC aSR bars + Calmar right axis)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    xs = np.arange(len(pillars), dtype=np.float64)
    bw = 0.25
    sr1 = [float(p[0]['sr_1x']) for p in pillars]
    sr2 = [float(p[0]['sr_2x']) for p in pillars]
    asr = [float(p[0]['ex_btc_asr']) for p in pillars]
    cal = [float(p[0]['calmar']) for p in pillars]

    ax_a.bar(xs - bw, sr1, width=bw, color=OI['blue'], label='1x Net SR', zorder=3)
    ax_a.bar(xs, sr2, width=bw, color=OI['sky'], label='2x Stress SR', zorder=3)
    ax_a.bar(xs + bw, asr, width=bw, color=OI['green'], label='Ex-BTC Alpha SR', zorder=3)
    ax_a.axhline(0.0, color=OI['grey'], lw=0.8, ls='--')

    sr_lo = min(min(sr1 + sr2 + asr) - 0.35, -0.45)
    sr_hi = max(max(sr1 + sr2 + asr) + 0.65, 2.65)
    ax_a.set_ylim(sr_lo, sr_hi)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([p[1] for p in pillars])
    ax_a.set_ylabel('Annualized Sharpe Ratio')
    ax_a.set_title(f'(a) V1–{top_gen} Trajectory: Net Sharpe, 2x Stress & Calmar Ratio', fontweight='bold', pad=8)
    ax_a.grid(axis='y', zorder=0)
    ax_a.spines['top'].set_visible(False)

    ax_a2 = ax_a.twinx()
    cal_hi = max(max(cal) + 0.85, 3.2)
    cal_lo = cal_hi * (sr_lo / sr_hi)
    ax_a2.plot(xs, cal, color=OI['crimson'], marker='D', lw=1.9, markersize=5.2, label='Calmar (right)', zorder=5)
    ax_a2.set_ylim(cal_lo, cal_hi)
    ax_a2.set_ylabel('Calmar Ratio (1x Cost)', color=OI['crimson'])
    ax_a2.tick_params(axis='y', colors=OI['crimson'])
    ax_a2.spines['top'].set_visible(False)

    # Combine legend cleanly at upper left
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc='upper left', frameon=True, facecolor='white', framealpha=0.94, ncol=2)

    # Highlight only top 2 milestone endpoints via collision-free labels
    a_items = []
    best_sr_idx = int(np.argmax(sr1))
    a_items.append({
        'text': f'1x {sr1[best_sr_idx]:+.2f} | 2x {sr2[best_sr_idx]:+.2f}',
        'xy': (xs[best_sr_idx] - bw, sr1[best_sr_idx]),
        'color': OI['blue'], 'fontweight': 'bold', 'preferred': (-36, 18),
    })
    best_cal_idx = int(np.argmax(cal))
    if best_cal_idx != best_sr_idx or True:
        # Place calmar callout on ax_a2 coordinates by mapping to ax_a y-space
        cal_mapped = cal[best_cal_idx] * (sr_hi / cal_hi)
        a_items.append({
            'text': f'Calmar {cal[best_cal_idx]:.2f}',
            'xy': (xs[best_cal_idx], cal_mapped),
            'color': OI['crimson'], 'fontweight': 'bold', 'preferred': (-42, 22),
        })
    place_annotations_collision_free(fig, ax_a, a_items)

    # =========================================================================
    # Panel (b): Risk-Return & Small-MDD Pareto Frontier (Log |MDD| vs AnnRet)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    ax_b.set_xscale('log')

    u16_path = bundle_dir / 'u16_binance_4h_bundle.npz'
    b16 = load_crypto_bundle(cache_path=u16_path) if u16_path.is_file() else None
    btc_ref = None
    ew_ref = None
    if b16 is not None:
        T_b, N_b = b16.alive.shape
        btc_w = np.zeros((T_b, N_b), dtype=np.float32); btc_w[:, b16.btc_idx] = 1.0; btc_w *= b16.alive.astype(np.float32)
        eq_w = b16.alive.astype(np.float32) / np.maximum(b16.alive.sum(axis=1, keepdims=True), 1.0)
        m_btc = eval_crypto_weight_matrix(b16, btc_w)['cost1']
        m_ew = eval_crypto_weight_matrix(b16, eq_w)['cost1']
        btc_ref = (abs(float(m_btc['mdd_pct'])), float(m_btc['ann_ret_pct']), float(m_btc['calmar']))
        ew_ref = (abs(float(m_ew['mdd_pct'])), float(m_ew['ann_ret_pct']), float(m_ew['calmar']))

    # Calmar iso-contours
    x_grid = np.geomspace(1.2, 92.0, 200)
    for iso_c in (1.0, 2.0, 3.0, 4.0, 5.0):
        ax_b.plot(x_grid, iso_c * x_grid, ls=':', lw=0.85, color='#CBD5E1', zorder=1)

    # Scatter all records softly as background cloud
    for r in records:
        mx = max(abs(float(r['mdd_pct'])), 1.25)
        ry = _est_ann_ret(r)
        col = '#CBD5E1' if r.get('is_anchor') else ('#93C5FD' if r.get('kind') == 'family' else '#86EFAC')
        ax_b.scatter(mx, ry, color=col, s=26, alpha=0.55, edgecolors='none', zorder=2)

    b_items: list[dict] = []
    # Highlight key milestones + Pareto frontier
    highlight_specs: list[tuple[str, dict, str, str, int, tuple[int, int]]] = []
    by_m = {r['model']: r for r in records}
    if 'RL_Crypto_V1_OddSymPPO_CryptoReward' in by_m:
        highlight_specs.append(('V1 PPO', by_m['RL_Crypto_V1_OddSymPPO_CryptoReward'], OI['grey'], 'x', 55, (-28, -22)))
    if 'V5_WtEns_16S_Raw' in by_m:
        highlight_specs.append(('V5 16S', by_m['V5_WtEns_16S_Raw'], OI['orange'], 's', 55, (32, -16)))
    if 'v13_pure' in key_live:
        highlight_specs.append(('V13 Pure', key_live['v13_pure'], OI['purple'], 'o', 62, (42, -14)))
    if 'v15_pure' in key_live:
        highlight_specs.append(('V15 Pure', key_live['v15_pure'], OI['teal'], 'P', 78, (-46, 16)))
    if 'prereg' in key_live:
        highlight_specs.append(('PreReg All', key_live['prereg'], OI['blue'], '^', 72, (42, 16)))
    if 'hier_un' in key_live:
        highlight_specs.append(('UltraLowMDD', key_live['hier_un'], OI['green'], 'D', 72, (-12, -26)))
    if 'hier_bal' in key_live:
        highlight_specs.append(('Balanced 8.5%', key_live['hier_bal'], OI['vermilion'], '*', 135, (48, 8)))
    if 'hier_gro' in key_live:
        highlight_specs.append(('Growth 12%', key_live['hier_gro'], OI['crimson'], '*', 155, (48, 12)))
    if 'stag_gro' in key_live:
        highlight_specs.append(('Stag12 Grow', key_live['stag_gro'], OI['black'], 'D', 82, (-54, 18)))

    pareto_pts = []
    for tag, rec, col, mk, sz, pref in highlight_specs:
        mx = max(abs(float(rec['mdd_pct'])), 1.25)
        ry = _est_ann_ret(rec)
        sc_kw = {'linewidths': 1.4} if mk == 'x' else {'edgecolors': 'white', 'linewidths': 0.7}
        ax_b.scatter(mx, ry, color=col, marker=mk, s=sz, zorder=5, label=tag, **sc_kw)
        b_items.append({
            'text': f'{tag}\n{ry:+.1f}% / -{mx:.1f}% (C={rec["calmar"]:.2f})',
            'xy': (mx, ry), 'color': col,
            'fontweight': 'bold' if tag in ('Balanced 8.5%', 'Growth 12%', 'Stag12 Grow', 'V15 Pure') else 'normal',
            'preferred': pref,
        })
        if tag in ('UltraLowMDD', 'Stag12 Grow', 'Balanced 8.5%', 'Growth 12%'):
            pareto_pts.append((mx, ry))

    if len(pareto_pts) >= 2:
        pareto_pts.sort(key=lambda t: t[0])
        ax_b.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], color=OI['crimson'], lw=1.6, ls='--', zorder=4, label='Pareto Frontier')

    if btc_ref is not None and ew_ref is not None:
        ax_b.scatter(btc_ref[0], btc_ref[1], color=OI['grey'], marker='v', s=65, zorder=5)
        ax_b.scatter(ew_ref[0], ew_ref[1], color=OI['sky'], marker='v', s=65, zorder=5)
        b_items.append({'text': f'BTC ({btc_ref[1]:+.1f}% / -{btc_ref[0]:.0f}%)', 'xy': (btc_ref[0], btc_ref[1]), 'color': OI['grey'], 'preferred': (-48, 14)})
        b_items.append({'text': f'EW16 ({ew_ref[1]:+.1f}% / -{ew_ref[0]:.0f}%)', 'xy': (ew_ref[0], ew_ref[1]), 'color': OI['sky'], 'preferred': (-46, 18)})

    ax_b.axhline(0.0, color=OI['grey'], lw=0.8, ls='--')
    y_vals_b = [_est_ann_ret(r) for _, r, _, _, _, _ in highlight_specs] + ([btc_ref[1], ew_ref[1]] if btc_ref else [])
    y_min_b = min(min(y_vals_b + [-4.0]) - 5.0, -8.0)
    y_max_b = max(max(y_vals_b + [22.0]) + 7.0, 26.0)
    ax_b.set_xlim(1.2, 95.0)
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_b.set_xticks([1.5, 2, 3, 5, 8, 12, 20, 35, 60, 85])
    ax_b.set_xticklabels(['1.5%', '2%', '3%', '5%', '8%', '12%', '20%', '35%', '60%', '85%'])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel('Max Drawdown |MDD| (1x Cost, Log Scale — Smaller is Left)')
    ax_b.set_ylabel('Annualized Net Return (%, 1x Cost)')
    ax_b.set_title('(b) Risk-Return & Small-MDD Pareto Frontier (Calmar Iso-Contours 1–5)', fontweight='bold', pad=8)
    ax_b.grid(True, which='major', zorder=0)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    place_annotations_collision_free(fig, ax_b, b_items)

    # =========================================================================
    # Panel (c): Dual Stacked Daily OOS Wealth (Log) + Underwater Drawdown (%)
    # =========================================================================
    wealth_curves: list[tuple[str, pd.DatetimeIndex, np.ndarray, np.ndarray, str, str, float]] = []
    if b16 is not None and key_live:
        T_b, N_b = b16.alive.shape
        btc_w = np.zeros((T_b, N_b), dtype=np.float32); btc_w[:, b16.btc_idx] = 1.0; btc_w *= b16.alive.astype(np.float32)
        eq_w = b16.alive.astype(np.float32) / np.maximum(b16.alive.sum(axis=1, keepdims=True), 1.0)
        ts_b, w_b, dd_b = _compute_wealth_and_dd(b16, btc_w)
        ts_e, w_e, dd_e = _compute_wealth_and_dd(b16, eq_w)
        wealth_curves.append(('BTC Buy-Hold', ts_b, w_b, dd_b, OI['grey'], ':', 1.3))
        wealth_curves.append(('EW-16 Index', ts_e, w_e, dd_e, OI['sky'], '--', 1.3))

        curve_plan = [
            ('v13_pure', 'V13 Pure', OI['purple'], '-.', 1.6),
            ('v15_pure', 'V15 Pure', OI['teal'], '-', 1.9),
            ('prereg', 'PreReg All', OI['blue'], '--', 1.8),
            ('hier_bal', 'Hier2L Bal 8.5%', OI['vermilion'], '-', 2.1),
            ('stag_gro', 'Stag12 Grow', OI['black'], '-.', 2.0),
            ('hier_gro', 'Hier2L Grow 12%', OI['crimson'], '-', 2.4),
        ]
        for k, short_lbl, col, ls, lw in curve_plan:
            if k not in key_live:
                continue
            rec = key_live[k]
            wm = _load_ckpt_weights(ckpt_root, rec['gen_num'], rec['model'])
            if wm is not None:
                ts_g, wg, ddg = _compute_wealth_and_dd(b16, wm)
                wealth_curves.append((f'{short_lbl} ({(wg[-1]-1)*100:+.1f}%)', ts_g, wg, ddg, col, ls, lw))

    if len(wealth_curves) > 2:
        gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[2.25, 1.0], hspace=0.08)
        ax_ct = fig.add_subplot(gs_c[0])
        ax_cb = fig.add_subplot(gs_c[1], sharex=ax_ct)

        for lbl, ts_idx, w_arr, dd_arr, col, ls, lw in wealth_curves:
            s_w = pd.Series(w_arr, index=ts_idx).resample('1D').last().dropna()
            s_dd = pd.Series(dd_arr, index=ts_idx).resample('1D').min().dropna()
            ax_ct.plot(s_w.index, s_w.values, label=lbl, color=col, linestyle=ls, lw=lw, zorder=3)
            ax_cb.plot(s_dd.index, s_dd.values, color=col, linestyle=ls, lw=max(lw - 0.3, 1.1), zorder=3)

        for ax_sub in (ax_ct, ax_cb):
            ax_sub.axvspan(pd.Timestamp('2025-09-01'), pd.Timestamp('2026-09-01'), color='#FEE2E2', alpha=0.42, zorder=1)
            ax_sub.axvspan(pd.Timestamp('2026-07-01'), pd.Timestamp('2026-09-01'), color='#FCA5A5', alpha=0.35, zorder=1)
            ax_sub.grid(True, zorder=0)
            ax_sub.spines['top'].set_visible(False)
            ax_sub.spines['right'].set_visible(False)

        ax_ct.set_yscale('log')
        ax_ct.set_ylim(0.32, 2.95)
        ax_ct.set_yticks([0.4, 0.7, 1.0, 1.4, 2.0, 2.6])
        ax_ct.set_yticklabels(['0.4x', '0.7x', '1.0x', '1.4x', '2.0x', '2.6x'])
        ax_ct.yaxis.set_minor_formatter(NullFormatter())
        ax_ct.axhline(1.0, color=OI['grey'], lw=0.8, ls=':')
        ax_ct.set_ylabel('Net Wealth (1x, Log)')
        ax_ct.set_title('(c) Daily OOS Net Wealth (Log) & Underwater Drawdown (2024–2026)', fontweight='bold', pad=8)
        ax_ct.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, ncol=2)
        plt.setp(ax_ct.get_xticklabels(), visible=False)

        ax_cb.set_yscale('symlog', linthresh=12.0, linscale=1.3)
        ax_cb.set_ylim(-85.0, 1.5)
        ax_cb.set_yticks([0, -4, -10, -25, -65])
        ax_cb.set_yticklabels(['0%', '-4%', '-10%', '-25%', '-65%'])
        ax_cb.yaxis.set_minor_formatter(NullFormatter())
        ax_cb.axhline(-5.0, color=OI['crimson'], lw=0.75, ls=':')
        ax_cb.set_ylabel('Drawdown')
        ax_cb.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax_cb.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    else:
        ax_c = fig.add_subplot(outer[1, 0])
        xs_c = np.arange(len(pillars), dtype=np.float64)
        mdds = [abs(float(p[0]['mdd_pct'])) for p in pillars]
        ax_c.bar(xs_c, mdds, width=0.52, color=OI['vermilion'], zorder=3)
        ax_c.set_xticks(xs_c)
        ax_c.set_xticklabels([p[1] for p in pillars])
        ax_c.set_ylabel('|Max Drawdown| (%)')
        ax_c.set_title('(c) Max Drawdown Compression Across Generations', fontweight='bold', pad=8)
        ax_c.grid(axis='y', zorder=0)
        ax_c.spines['top'].set_visible(False)
        ax_c.spines['right'].set_visible(False)

    # =========================================================================
    # Panel (d): Split 16-Coin Net PnL Breadth + HAC-DSR & 42-Bar MBB Forest Plot
    # =========================================================================
    stat_rigor = report.get('statistical_rigor') or {}
    dsr_models = (report.get('cumulative_dsr_sensitivity') or {}).get('models') or {}
    boot_models = ((stat_rigor.get('circular_block_bootstrap_95ci') or {}).get('models')) or {}

    if b16 is not None and stat_rigor.get('enabled') and boot_models:
        gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[0.95, 1.25], wspace=0.38)
        ax_d1 = fig.add_subplot(gs_d[0])
        ax_d2 = fig.add_subplot(gs_d[1])

        # d1: 16-Coin PnL attribution comparing best pure vs best apex
        apex_rec = key_live.get('hier_bal') or key_live.get('hier_gro') or key_live.get('best_top') or max([r for r in records if not r.get('is_anchor')], key=lambda r: r['sr_1x'])
        pure_rec = key_live.get('v16_pure') or key_live.get('v15_pure') or key_live.get('v13_pure')
        w_ap = _load_ckpt_weights(ckpt_root, apex_rec['gen_num'], apex_rec['model'])
        w_pu = _load_ckpt_weights(ckpt_root, pure_rec['gen_num'], pure_rec['model']) if pure_rec else None

        def _coin_pnls(w_mat: np.ndarray) -> dict[str, float]:
            ev = eval_crypto_weight_matrix(b16, w_mat)
            per_c = ev.get('per_coin_pnl_1x_pct') or {}
            if per_c:
                return {str(k).replace('USDT', ''): float(v) for k, v in per_c.items()}
            ts = b16.timestamps
            oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
            prev_ix = np.maximum(oix - 1, 0)
            we = np.asarray(w_mat[prev_ix], dtype=np.float64)
            wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
            dw = np.abs(we - wp)
            cp = np.sum(we * b16.ret1[oix] - we * b16.funding[oix] - 0.0004 * dw - 0.025 * b16.vol_ref[prev_ix] * (dw ** 1.5), axis=0) * 100.0
            return {s.replace('USDT', ''): float(cp[i]) for i, s in enumerate(b16.symbols)}

        pnl_ap = _coin_pnls(w_ap) if w_ap is not None else {}
        pnl_pu = _coin_pnls(w_pu) if w_pu is not None else {}
        coins_sorted = sorted(pnl_ap.keys(), key=lambda c: pnl_ap[c])
        ys_c = np.arange(len(coins_sorted), dtype=np.float64)
        vals_ap = [pnl_ap[c] for c in coins_sorted]
        cols_bar = [OI['green'] if v >= 0 else OI['vermilion'] for v in vals_ap]
        ax_d1.barh(ys_c, vals_ap, height=0.68, color=cols_bar, alpha=0.85, label='Apex Bal', zorder=3)
        if pnl_pu:
            ax_d1.scatter([pnl_pu.get(c, 0.0) for c in coins_sorted], ys_c, color=OI['black'], marker='D', s=24, label=f'V{pure_rec["gen_num"]} Pure', zorder=5)
        ax_d1.axvline(0.0, color=OI['grey'], lw=0.85, ls='--')
        ax_d1.set_yticks(ys_c)
        ax_d1.set_yticklabels(coins_sorted)
        ax_d1.set_xlabel('Cumulative 1x Net PnL (%)')
        ax_d1.set_title('(d1) 16-Coin Alpha Breadth', fontweight='bold', pad=8)
        ax_d1.grid(axis='x', zorder=0)
        ax_d1.spines['top'].set_visible(False)
        ax_d1.spines['right'].set_visible(False)
        ax_d1.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.92)

        # d2: 42-bar circular block bootstrap 95% CI forest plot + HAC-DSR(N=150)
        forest_rows: list[tuple[str, dict]] = []
        for k, short in [
            ('v13_pure', 'V13 Pure'),
            ('v15_pure', 'V15 Pure'),
            ('v16_pure', 'V16 Pure'),
            ('prereg', 'PreReg All'),
            ('hier_un', 'Hier2L LowMDD'),
            ('stag_bal', 'Stag12 Bal'),
            ('stag_gro', 'Stag12 Grow'),
            ('hier_bal', 'Hier2L Bal'),
            ('hier_gro', 'Hier2L Grow'),
        ]:
            if k in key_live and key_live[k]['model'] in boot_models:
                forest_rows.append((short, key_live[k]))
        if not forest_rows:
            for r in sorted([x for x in records if x['model'] in boot_models], key=lambda x: x['sr_1x'])[-7:]:
                forest_rows.append((r['model'][:14], r))

        ys_f = np.arange(len(forest_rows), dtype=np.float64)
        for i, (lbl, rec) in enumerate(forest_rows):
            bm = boot_models[rec['model']]
            ci1 = bm['sr_1x']['ci95']
            ci2 = bm['sr_2x']['ci95']
            ax_d2.plot(ci1, [ys_f[i] + 0.14, ys_f[i] + 0.14], color=OI['blue'], lw=2.2, zorder=3)
            ax_d2.scatter(rec['sr_1x'], ys_f[i] + 0.14, color=OI['blue'], s=34, zorder=4, label='1x SR 95% CI' if i == 0 else None)
            ax_d2.plot(ci2, [ys_f[i] - 0.14, ys_f[i] - 0.14], color=OI['orange'], lw=2.0, zorder=3)
            ax_d2.scatter(rec['sr_2x'], ys_f[i] - 0.14, color=OI['orange'], marker='s', s=28, zorder=4, label='2x SR 95% CI' if i == 0 else None)
            d_info = dsr_models.get(rec['model']) or {}
            hac_map = d_info.get('hac_dsr_by_n_eff') or d_info.get('dsr_by_n_eff') or {}
            d150 = hac_map.get('150', 0.0)
            ax_d2.text(3.62, ys_f[i], f'{d150:.3f}', va='center', ha='left', fontsize=8.0, fontweight='bold', color=OI['green'] if d150 >= 0.95 else OI['black'])

        ax_d2.axvline(0.0, color=OI['grey'], lw=0.9, ls='--')
        ax_d2.axvline(3.52, color='#CBD5E1', lw=0.8, ls=':')
        ax_d2.text(3.60, len(forest_rows) - 0.35, 'HAC-DSR\n(N=150)', va='bottom', ha='left', fontsize=8.0, fontweight='bold', color=OI['black'])
        ax_d2.set_yticks(ys_f)
        ax_d2.set_yticklabels([x[0] for x in forest_rows])
        ax_d2.set_xlim(-0.55, 4.65)
        ax_d2.set_ylim(-0.65, len(forest_rows) + 0.55)
        ax_d2.set_xlabel('OOS Sharpe (42-Bar Block Bootstrap 95% CI)')
        spa_1x = ((stat_rigor.get('white_rc_hansen_spa') or {}).get('all_live') or {}).get('1x') or {}
        spa_txt = f' | SPA p={spa_1x.get("p_spa_consistent", 0.0):.4f}' if spa_1x else ''
        ax_d2.set_title(f'(d2) Bootstrap CIs & HAC-DSR{spa_txt}', fontweight='bold', pad=8)
        ax_d2.grid(axis='x', zorder=0)
        ax_d2.spines['top'].set_visible(False)
        ax_d2.spines['right'].set_visible(False)
        ax_d2.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.94)
    else:
        # Clean anchor-only fallback for unit tests
        ax_d = fig.add_subplot(outer[1, 1])
        algo_stats = report['algorithm_stability']
        xs_d = np.arange(len(algo_stats), dtype=np.float64)
        ax_d.errorbar(
            xs_d,
            [float(x['mean']) for x in algo_stats],
            yerr=[float(x['std']) for x in algo_stats],
            fmt='D', color=OI['blue'], ecolor=OI['blue'], elinewidth=2.0, capsize=4.5, markersize=6.0, zorder=4,
        )
        ax_d.axhline(0.0, color=OI['grey'], lw=0.8, ls='--')
        ax_d.set_xticks(xs_d)
        ax_d.set_xticklabels([x['label'] for x in algo_stats])
        ax_d.set_ylabel('Single-Seed 1x Net Sharpe')
        ax_d.set_title('(d) Single-Seed Stability Across RL Regimes', fontweight='bold', pad=8)
        ax_d.grid(axis='y', zorder=0)
        ax_d.spines['top'].set_visible(False)
        ax_d.spines['right'].set_visible(False)

    audit = check_text(fig, min_pt=MIN_PT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if brain_copy_path is not None and brain_copy_path.resolve() != out_path.resolve():
        brain_copy_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, brain_copy_path)
    plt.close(fig)
    return {'out_path': str(out_path), 'dpi': dpi, 'text_audit': audit}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Render RL Crypto Next 300 DPI Figure')
    parser.add_argument('--runs-dir', type=Path, default=NEXT_RUNS_DIR)
    parser.add_argument('--summary-json', type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument('--out-path', type=Path, default=DEFAULT_FIG_PATH)
    parser.add_argument('--runs-copy', type=Path, default=DEFAULT_RUNS_FIG_COPY)
    parser.add_argument('--brain-copy', type=Path, default=DEFAULT_BRAIN_COPY)
    args = parser.parse_args(argv)
    rep = build_evolution_report(runs_dir=args.runs_dir, out_json=args.summary_json)
    info = render_evolution_figure(rep, out_path=args.out_path, brain_copy_path=args.brain_copy, dpi=300)
    if args.runs_copy is not None and args.runs_copy.resolve() != args.out_path.resolve():
        args.runs_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out_path, args.runs_copy)
    print(f'Rendered {info["out_path"]} (check_text={info["text_audit"]})')
    return info


if __name__ == '__main__':
    main()
