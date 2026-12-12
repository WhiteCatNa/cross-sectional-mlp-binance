"""Leak-proof causal market construction, panel cache, and prefix-invariance verification."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from roles.rsi_20261115 import FROZEN_ROOT, REFITS, ROOT, RSI_DIR, SEEDS

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import universe
from data_loader import load_funding_rate, load_klines
from nn_core import split_rows
from tft_ablation_data import _load_causal_funding, enhanced_features, enhanced_features_v2, strict_path_targets
from universe import DynamicMarket
import xs_features as xsf
import xs_seq


def sha256_file(path: Path) -> str:
    """Compute SHA256 digest for a file without mutating caches."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json_write(path: Path, obj: dict | list) -> None:
    """Write strict JSON atomically with allow_nan=False."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False, prefix=f'.{path.name}.') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, path)


def protocol_metadata() -> dict:
    """Load canonical 60-symbol training and 16-symbol execution lists."""
    return json.loads((ROOT / 'docs/tft_ablation_20261108/protocol.json').read_text(encoding='utf-8'))


class CausalDynamicMarket(DynamicMarket):
    """DynamicMarket repaired against future last-observation trimming and lag=0 leaks.

    Root ``universe.DynamicMarket`` trims forward-filled close prices using ``last[s]``
    from the end of the dataset, altering historical prices/features if ``end`` moves.
    This wrapper repairs ``close`` using only bounded past carry (``limit=MAX_GAP``)
    from ``first[s]`` onward and enforces ``extras_lag_days=2`` when extras are loaded.
    """

    def __init__(self, symbols=None, data_dir=None, start=None, end=None,
                 extras=False, extras_lag_days=2):
        lag = 2 if extras_lag_days is None else int(extras_lag_days)
        if extras and lag != 2:
            raise ValueError(f'causal mode requires extras_lag_days=2, got {lag}')
        super().__init__(symbols=symbols, data_dir=data_dir, start=start, end=end,
                         extras=extras, extras_lag_days=lag)
        # Reconstruct raw closes purely from alive & settle_close so no extra CSV pass is needed.
        raw_df = pd.DataFrame(np.where(self.alive, self.settle_close, np.nan),
                              index=self.index, columns=self.symbols)
        filled = raw_df.ffill(limit=universe.MAX_GAP)
        for j in range(len(self.symbols)):
            fi = int(self.first_idx[j])
            if fi > 0:
                filled.iloc[:fi, j] = np.nan
        self.close = filled.to_numpy(float, copy=True)


def build_causal_panel(symbols: list[str], data_dir: Path, end_exclusive: str, *, use_causal_funding: bool = True):
    """Build causal DynamicMarket + XS Panel up to ``end_exclusive`` (4h exclusive)."""
    end_bar = str(pd.Timestamp(end_exclusive) - pd.Timedelta(hours=4))
    market = CausalDynamicMarket(symbols, data_dir=data_dir, extras=True, extras_lag_days=2, end=end_bar)
    if use_causal_funding:
        market.funding = _load_causal_funding(market, data_dir)
    panel = xsf.build_panel(market)
    return market, panel


def load_execution_market(trading_symbols: list[str], data_dir: Path, end_exclusive: str):
    """Load 16-symbol execution market and per-coin klines+funding for institutional_execution.replay."""
    market = CausalDynamicMarket(trading_symbols, data_dir=data_dir, extras=True,
                                 extras_lag_days=2, end=str(pd.Timestamp(end_exclusive)))
    data = {}
    for s in market.symbols:
        k = load_klines(s, data_dir)
        funding = load_funding_rate(s, data_dir)
        k.attrs['funding_events'] = funding.attrs['funding_events']
        data[s] = k
    return market, data


_CACHE_ARRAYS = (
    'F14', 'F24_v1', 'F24_v2', 'X38', 'Yz', 'fwd1', 'fwd7', 'cost',
    'mask', 'exec_mask', 'timestamps_ns', 'label_end1_ns', 'label_end7_ns',
)


def _open_cache(folder: Path) -> dict:
    meta = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, digest in meta['files'].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f'RSI cache hash mismatch on {folder / name}')
    out = {name: np.load(folder / f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in _CACHE_ARRAYS}
    out['meta'] = meta
    out['cache_identity'] = sha256_file(folder / 'manifest.json')
    ts = pd.DatetimeIndex(pd.to_datetime(out['timestamps_ns']))
    out['timestamps'] = ts
    out['panel_view'] = SimpleNamespace(
        timestamps=ts,
        symbols=meta['training_symbols'],
        mask=out['mask'],
        X=out['X38'],
        cost=out['cost'],
        fwd={1: out['fwd1'], 7: out['fwd7']},
        label_end={
            1: pd.DatetimeIndex(pd.to_datetime(out['label_end1_ns'])),
            7: pd.DatetimeIndex(pd.to_datetime(out['label_end7_ns'])),
        },
    )
    return out


def build_or_load_cache(*, forward: bool = False, force: bool = False) -> dict:
    """Build or load verified causal RSI panel cache (M up to 2026-09-01 or forward up to 2026-11-14)."""
    folder = RSI_DIR / ('cache_forward' if forward else 'cache_m')
    if not force and (folder / 'manifest.json').is_file():
        return _open_cache(folder)
    if folder.exists():
        import shutil
        shutil.rmtree(folder)
    proto = protocol_metadata()
    train_syms = list(proto['training_symbols'])
    trade_syms = list(proto['trading_symbols'])
    data_dir = ROOT / ('data_live' if forward else 'data')
    end_exclusive = '2026-11-14' if forward else '2026-09-01'

    market, panel = build_causal_panel(train_syms, data_dir, end_exclusive, use_causal_funding=True)
    f14 = xs_seq.step_features(panel).astype(np.float32)
    f24_v1 = enhanced_features(panel, f14).astype(np.float32)
    f24_v2 = enhanced_features_v2(panel, f14).astype(np.float32)
    yz, label_audit = strict_path_targets(market, panel)
    exec_mask = np.zeros_like(panel.mask, dtype=bool)
    cols = [panel.symbols.index(s) for s in trade_syms]
    exec_mask[:, cols] = panel.mask[:, cols]

    # Cross-check exact causal parity with model_opt_causal_20261115_01/features{,_forward} if present.
    ref_dir = ROOT / 'roles/model_opt_causal_20261115_01' / ('features_forward' if forward else 'features')
    ref_parity = False
    if (ref_dir / 'enhanced_v2.npy').is_file():
        ref_f24 = np.load(ref_dir / 'enhanced_v2.npy', mmap_mode='r', allow_pickle=False)
        ref_mask = np.load(ref_dir / 'mask.npy', mmap_mode='r', allow_pickle=False)
        if not np.array_equal(f24_v2, ref_f24) or not np.array_equal(panel.mask, ref_mask):
            raise AssertionError(f'Causal cache diverged from reference causal cache in {ref_dir}')
        ref_parity = True

    arrays = {
        'F14': f14,
        'F24_v1': f24_v1,
        'F24_v2': f24_v2,
        'X38': np.asarray(panel.X, dtype=np.float32),
        'Yz': np.asarray(yz, dtype=np.float32),
        'fwd1': np.asarray(panel.fwd[1], dtype=np.float32),
        'fwd7': np.asarray(panel.fwd[7], dtype=np.float32),
        'cost': np.asarray(panel.cost, dtype=np.float32),
        'mask': np.asarray(panel.mask, dtype=bool),
        'exec_mask': np.asarray(exec_mask, dtype=bool),
        'timestamps_ns': panel.timestamps.as_unit('ns').asi8,
        'label_end1_ns': pd.DatetimeIndex(panel.label_end[1]).as_unit('ns').asi8,
        'label_end7_ns': pd.DatetimeIndex(panel.label_end[7]).as_unit('ns').asi8,
    }
    stage = Path(tempfile.mkdtemp(prefix=f'.{folder.name}-', dir=RSI_DIR))
    for name, arr in arrays.items():
        np.save(stage / f'{name}.npy', np.asarray(arr), allow_pickle=False)
    manifest = {
        'scope': 'forward_oos_up_to_2026-11-14' if forward else 'M_up_to_2026-09-01',
        'data_dir': str(data_dir),
        'end_exclusive': end_exclusive,
        'training_symbols': train_syms,
        'trading_symbols': trade_syms,
        'shape_days': int(panel.mask.shape[0]),
        'shape_coins': int(panel.mask.shape[1]),
        'ref_causal_parity': ref_parity,
        'label_audit': label_audit,
        'files': {f.name: sha256_file(f) for f in sorted(stage.iterdir()) if f.is_file()},
    }
    atomic_json_write(stage / 'manifest.json', manifest)
    os.rename(stage, folder)
    return _open_cache(folder)


def refit_split_rows(cache: dict, refit: str, horizon: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return purged (tr_rows, va_rows, pred_rows) aligned with canonical walk-forward refits."""
    pv = cache['panel_view']
    cut = pd.Timestamp(refit)
    tr, va = split_rows(pv, cut, horizon)
    end_idx = pv.label_end[horizon]
    tr = np.asarray(tr)[end_idx[tr] < cut]
    va = np.asarray(va)[end_idx[va] < cut]
    idx = REFITS.index(refit)
    stop_str = REFITS[idx + 1] if idx + 1 < len(REFITS) else cache['meta']['end_exclusive']
    stop = pd.Timestamp(stop_str)
    pred = np.flatnonzero((pv.timestamps >= cut) & (pv.timestamps < stop))
    if np.any(end_idx[np.r_[tr, va]] >= cut) or np.any(end_idx[tr] > pv.timestamps[va[0]]):
        raise AssertionError(f'Leakage detected in split for refit {refit}')
    return tr.astype(int), va.astype(int), pred.astype(int)


def map_panel_to_exec(panel_timestamps: pd.DatetimeIndex, training_symbols: list[str],
                      exec_market, panel_score_2d: np.ndarray) -> np.ndarray:
    """Map [T_days, 60] daily panel scores onto [T_4h, 16] execution market clock."""
    cols = [training_symbols.index(s) for s in exec_market.symbols]
    offsets = exec_market.index.get_indexer(panel_timestamps)
    if np.any(offsets < 0):
        raise ValueError('Panel timestamps missing in execution market clock')
    out = np.full((len(exec_market.index), len(cols)), np.nan, dtype=float)
    out[offsets] = panel_score_2d[:, cols]
    return out


def reconstruct_width16_paths(cache: dict | None = None, weights_dir: Path | None = None) -> np.ndarray:
    """Reconstruct frozen width16 (v000) 7-day seed paths [3, T_days, 60, 7] on F24_v1."""
    import torch
    import institutional_execution as ie
    from xs_models import ensemble_scores
    from xs_seq import HORIZON
    from xs_seq_models import build, predict_with

    if cache is None:
        cache = build_or_load_cache(forward=False)
    w_dir = Path(weights_dir) if weights_dir is not None else (RSI_DIR / 'runs' / 'frozen_w16_v000' / 'weights')
    if not w_dir.is_dir():
        raise FileNotFoundError(f'Missing frozen width16 weights directory: {w_dir}')

    f24_v1 = np.asarray(cache['F24_v1'], dtype=np.float32)
    mask = np.asarray(cache['mask'], dtype=bool)
    paths = np.full((len(SEEDS), mask.shape[0], mask.shape[1], HORIZON), np.nan, dtype=np.float32)

    for refit in REFITS:
        _, _, pred = refit_split_rows(cache, refit)
        for s_idx, seed in enumerate(SEEDS):
            cand = w_dir / refit / f'seed_{seed}.pt'
            if not cand.is_file():
                cand = w_dir / refit / f'seed_{seed}' / 'state_dict.pt'
            if not cand.is_file():
                raise FileNotFoundError(f'Missing width16 checkpoint for {refit} seed={seed} under {w_dir}')
            state = torch.load(cand, map_location='cpu', weights_only=True)
            model = build('tft', f24_v1.shape[2], mask.shape[1], d=16)
            model.load_state_dict(state, strict=True)
            _, p = predict_with(model, f24_v1, mask, pred, return_path=True)
            paths[s_idx, pred] = p.astype(np.float32)

    scores_dir = RSI_DIR / 'runs' / 'scores'
    scores_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(scores_dir / 'width16_seed_paths.npz', seed_paths=paths)
    for gamma, tag in ((1.0, 'g10'), (0.80, 'g08')):
        per_seed = [ie.horizon_weighted_scores(paths[s], gamma=gamma) for s in range(len(SEEDS))]
        ens = ensemble_scores(per_seed).astype(np.float32)
        np.save(scores_dir / f'width16_{tag}.npy', ens, allow_pickle=False)
    return paths


def load_width16_paths(*, include_forward: bool = False) -> np.ndarray:
    """Load frozen baseline width16 seed paths [3, T_days, 60, 7] without touching weights."""
    legacy_path = ROOT / 'roles/strategy_optimization_20261114/width16_seed_paths.npz'
    local_path = RSI_DIR / 'runs/scores/width16_seed_paths.npz'
    if legacy_path.is_file():
        hist = np.load(legacy_path, allow_pickle=False)['seed_paths']
    elif local_path.is_file():
        hist = np.load(local_path, allow_pickle=False)['seed_paths']
    else:
        hist = reconstruct_width16_paths()
    if not include_forward:
        return hist
    fwd_path = ROOT / 'roles/forward_oos_20261114/artifacts/forward_paths.npy'
    if not fwd_path.is_file():
        raise FileNotFoundError(
            f'Missing forward_oos width16 paths ({fwd_path}); set include_forward=False when running M-only evaluation.'
        )
    fwd = np.load(fwd_path, allow_pickle=False)
    out = np.full((3, hist.shape[1] + fwd.shape[1], hist.shape[2], hist.shape[3]), np.nan, dtype=float)
    out[:, :hist.shape[1]] = hist
    out[:, hist.shape[1]:] = fwd
    return out


def load_ctx24_causal_panel_scores(cache: dict) -> np.ndarray:
    """Load verified ctx24_causal scores from roles/model_opt_causal_20261115_01."""
    from xs_models import ensemble_scores
    jobs_root = ROOT / 'roles/model_opt_causal_20261115_01/runs/formal/jobs'
    full = np.full(cache['mask'].shape, np.nan, dtype=float)
    for refit in REFITS:
        _, _, pred = refit_split_rows(cache, refit)
        seed_arrs = [np.load(jobs_root / refit / f'seed_{s}/scores.npy', allow_pickle=False) for s in SEEDS]
        full[pred] = ensemble_scores(seed_arrs)
    return full


def load_ctx24_causal_paths(cache: dict) -> np.ndarray:
    """Re-evaluate saved CPU checkpoints of ctx24_causal on cache to expose all 7 daily horizon paths."""
    import torch
    from xs_seq import HORIZON
    from xs_seq_models import build, predict_with

    jobs_root = ROOT / 'roles/model_opt_causal_20261115_01/runs/formal/jobs'
    f24 = np.asarray(cache['F24_v2'], dtype=np.float32)
    mask = np.asarray(cache['mask'], dtype=bool)
    paths = np.full((len(SEEDS), mask.shape[0], mask.shape[1], HORIZON), np.nan, dtype=np.float32)
    for refit in REFITS:
        _, _, pred = refit_split_rows(cache, refit)
        for s_idx, seed in enumerate(SEEDS):
            state = torch.load(jobs_root / refit / f'seed_{seed}/state_dict.pt', map_location='cpu', weights_only=True)
            d_model = int(state['h_emb'].shape[1])
            d_var = int(state['vsn.emb_w'].shape[1])
            model = build('tft_ctx_bn', 24, mask.shape[1], d=d_model, d_var=d_var)
            model.load_state_dict(state, strict=True)
            _, p = predict_with(model, f24, mask, pred, return_path=True)
            paths[s_idx, pred] = p.astype(np.float32)
    return paths


def verify_prefix_invariance() -> dict:
    """Prove truncation at 2022-12-25 (CVC gap) and 2024-01-01 preserves exact prefixes."""
    proto = protocol_metadata()
    syms = list(proto['training_symbols'])
    m_full, p_full = build_causal_panel(syms, ROOT / 'data', '2026-09-01')
    f24_full = enhanced_features_v2(p_full, xs_seq.step_features(p_full))

    checks = []
    for cut in ('2022-12-25', '2024-01-01'):
        m_sub, p_sub = build_causal_panel(syms, ROOT / 'data', cut)
        f24_sub = enhanced_features_v2(p_sub, xs_seq.step_features(p_sub))
        t_4h = len(m_sub.index)
        t_day = len(p_sub.timestamps)
        if not np.array_equal(m_sub.index, m_full.index[:t_4h]):
            raise AssertionError(f'4h index mismatch at {cut}')
        for attr in ('alive', 'close', 'funding', 'oi_value', 'premium'):
            if not np.array_equal(getattr(m_sub, attr), getattr(m_full, attr)[:t_4h], equal_nan=True):
                raise AssertionError(f'Market prefix leak in {attr} at cut={cut}')
        if not np.array_equal(p_sub.X, p_full.X[:t_day], equal_nan=True):
            raise AssertionError(f'Panel X prefix leak at cut={cut}')
        if not np.array_equal(f24_sub, f24_full[:t_day]):
            raise AssertionError(f'enhanced_v2 prefix leak at cut={cut}')
        if not np.array_equal(p_sub.mask, p_full.mask[:t_day]):
            raise AssertionError(f'Panel mask prefix leak at cut={cut}')
        checks.append({'cut': cut, 'bars_4h': t_4h, 'days': t_day, 'exact': True})
    return {'status': 'passed', 'checks': checks}
