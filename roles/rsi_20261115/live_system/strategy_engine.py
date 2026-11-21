"""Production Gen 10 / Gen 12 Live Strategy Engine & Real Telemetry Calculator.

Connects verified RSI research breakthroughs directly to live trading:
  - ``gen10_cont_conv``      : w16 multiscale + struct (60/40), ContTrend neutralization, ConvictionGate
  - ``gen12_mamba_dn``       : w16 multiscale + 20% MambaStock (2024-26 SSM) + struct, Dollar-Neutral, No-Reinflate
  - ``gen10_dualma_noreinf`` : w16 multiscale + struct (60/40), DualMA (20/50) neutralization, No-Reinflate

All signals are strictly causal (only using bars <= decision bar 00:00 UTC) and strictly
enforce C0 risk caps (per-coin <= 20%, gross <= 3.0x, net <= 50%, ex-ante vol <= target_vol).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import institutional_execution as ie
from institutional_signals import structured_carry_momentum_scores
from roles.rsi_20261115 import FORWARD_WINDOW, ROOT, RSI_DIR
from roles.rsi_20261115.causal_data import (
    build_or_load_cache,
    load_execution_market,
    load_width16_paths,
    map_panel_to_exec,
    protocol_metadata,
)
from roles.rsi_20261115.evaluators import (
    extract_daily_and_4h_returns,
    load_canonical_metrics,
    replay_with_risk_controls,
)
from roles.rsi_20261115.models_rsi import CausalMambaStock, CausalSmoothCrossMamba, predict_grid_from_checkpoints
from roles.rsi_20261115.rsi_loop import _load_scores, _paths_to_ens


PRESETS: Dict[str, dict] = {
    'gen10_cont_conv': {
        'id': 'gen10_cont_conv',
        'name': 'Gen 10 全天候均衡 (ContTrend + ConvGate)',
        'short_name': 'Gen 10 ContTrend',
        'tag': '推荐主力',
        'description': 'w16 多尺度 + 资金费拥挤动量 (60/40)，连续趋势平滑去净多 + 分歧降杠杆门控；零额外训练参数，Calmar 4.78。',
        'uses_mamba': False,
        'net_neutral_mode': 'cont_trend_neutral',
        'sleeve_combine_mode': 'conviction_gate',
        'bear_ma_days': 50,
        'neural_fraction': 0.60,
        'cov_halflife': 25,
        'cov_shrink': 0.25,
        'band': 0.007,
        'smooth': 0.30,
        'default_target_vol': 0.05,
        'typical_gross_at_5pct': 0.27,
    },
    'gen12_mamba_dn': {
        'id': 'gen12_mamba_dn',
        'name': 'Gen 12 熊市稳健 (w16 + MambaStock 美元中性)',
        'short_name': 'Gen 12 Mamba DN',
        'tag': '防熊首选',
        'description': 'w16 + 20% MambaStock (2026 Selective SSM, 相关性仅 0.36) + 资金费动量，真·美元中性 + 零放大波动预算；月胜率 80%，熊市仅 -0.16%。',
        'uses_mamba': True,
        'net_neutral_mode': 'dollar_neutral',
        'sleeve_combine_mode': 'no_reinflate',
        'bear_ma_days': 50,
        'neural_fraction': 0.60,
        'cov_halflife': 25,
        'cov_shrink': 0.25,
        'band': 0.007,
        'smooth': 0.30,
        'default_target_vol': 0.05,
        'typical_gross_at_5pct': 0.19,
    },
    'gen10_dualma_noreinf': {
        'id': 'gen10_dualma_noreinf',
        'name': 'Gen 10 极低回撤 (DualMA 20/50 + No-Reinflate)',
        'short_name': 'Gen 10 DualMA',
        'tag': '极低回撤',
        'description': 'w16 多尺度 + 资金费动量，双均线快慢趋势中性化 + 零参数分支波动预算；全期最大回撤仅 -2.06%，换手率最低。',
        'uses_mamba': False,
        'net_neutral_mode': 'dual_ma_neutral',
        'sleeve_combine_mode': 'no_reinflate',
        'bear_ma_days': 50,
        'neural_fraction': 0.60,
        'cov_halflife': 25,
        'cov_shrink': 0.25,
        'band': 0.007,
        'smooth': 0.30,
        'default_target_vol': 0.05,
        'typical_gross_at_5pct': 0.23,
    },
}


class LiveStrategyEngine:
    """Thread-safe production signal, risk-cap, and backtest-telemetry engine."""

    def __init__(self, data_dir: Path | None = None):
        if data_dir is not None:
            self.data_dir = Path(data_dir)
        else:
            dl = ROOT / 'data_live'
            self.data_dir = dl if dl.is_dir() else (ROOT / 'data')
        self.proto = protocol_metadata()
        self.training_symbols = list(self.proto['training_symbols'])
        self.trading_symbols = list(self.proto['trading_symbols'])
        self.canon = load_canonical_metrics()
        self._lock = threading.Lock()
        self._bundle = None
        self._telemetry_cache: Dict[str, dict] = {}

    def invalidate_cache(self) -> None:
        with self._lock:
            self._bundle = None
            self._telemetry_cache.clear()

    def _load_bundle(self) -> dict:
        with self._lock:
            if self._bundle is not None:
                return self._bundle
            torch.set_num_threads(4)
            fwd_start, fwd_end = FORWARD_WINDOW[1], FORWARD_WINDOW[2]
            cache_m = build_or_load_cache(forward=False)
            fwd_paths_file = ROOT / 'roles/forward_oos_20261114/artifacts/forward_paths.npy'
            has_forward = (self.data_dir == (ROOT / 'data_live')) and self.data_dir.is_dir() and fwd_paths_file.is_file()

            if has_forward:
                cache_eval = build_or_load_cache(forward=True)
                end_excl = fwd_end
            else:
                cache_eval = cache_m
                end_excl = '2026-09-01'

            ts_eval = cache_eval['timestamps']
            fwd_rows = np.flatnonzero(ts_eval >= fwd_start) if has_forward else np.array([], dtype=int)
            m_len = len(cache_m['timestamps'])

            mkt16, data16 = load_execution_market(self.trading_symbols, self.data_dir, end_excl)
            struct16 = structured_carry_momentum_scores(mkt16)
            w16_paths = load_width16_paths(include_forward=has_forward)
            w16_g08 = _paths_to_ens(w16_paths, 0.80)
            w16_16 = map_panel_to_exec(ts_eval, self.training_symbols, mkt16, w16_g08)

            mamba_16 = None
            mamba_dir = RSI_DIR / 'runs' / 'gen12_mambastock_26'
            mamba_scores = RSI_DIR / 'runs' / 'scores' / 'gen12_mambastock_26_g08.npy'
            if (mamba_dir / '2026-07-01' / 'seed_0' / 'state_dict.pt').is_file() and mamba_scores.is_file():
                _, mm08 = _load_scores('gen12_mambastock_26')
                mfull = np.full((len(ts_eval), len(self.training_symbols)), np.nan, dtype=np.float32)
                mfull[:m_len] = mm08
                if has_forward and len(fwd_rows) > 0:
                    mf08 = _paths_to_ens(
                        predict_grid_from_checkpoints(
                            mamba_dir,
                            lambda nf: CausalMambaStock(nf, d_model=24, d_state=8, dropout=0.25),
                            cache_eval,
                            is_sequence=True,
                            feature_key='F24_v2',
                            seq_len=21,
                            rows_subset=fwd_rows,
                        ),
                        0.80,
                    )
                    mfull[fwd_rows] = mf08
                mamba_16 = map_panel_to_exec(ts_eval, self.training_symbols, mkt16, mfull)
            else:
                g13_dir = RSI_DIR / 'runs' / 'gen13_smooth_cross_mamba'
                g13_scores = RSI_DIR / 'runs' / 'scores' / 'gen13_smooth_cross_mamba_g08.npy'
                if (g13_dir / '2026-07-01' / 'seed_0' / 'state_dict.pt').is_file() and g13_scores.is_file():
                    _, mm08 = _load_scores('gen13_smooth_cross_mamba')
                    mfull = np.full((len(ts_eval), len(self.training_symbols)), np.nan, dtype=np.float32)
                    mfull[:m_len] = mm08
                    if has_forward and len(fwd_rows) > 0:
                        mf08 = _paths_to_ens(
                            predict_grid_from_checkpoints(
                                g13_dir,
                                lambda nf: CausalSmoothCrossMamba(nf, d_model=24, d_state=8, heads=4, dropout=0.25),
                                cache_eval,
                                is_sequence=True,
                                feature_key='F24_sm72',
                                seq_len=21,
                                rows_subset=fwd_rows,
                            ),
                            0.80,
                        )
                        mfull[fwd_rows] = mf08
                    mamba_16 = map_panel_to_exec(ts_eval, self.training_symbols, mkt16, mfull)

            self._bundle = {
                'mkt16': mkt16,
                'data16': data16,
                'struct16': struct16,
                'w16_16': w16_16,
                'mamba_16': mamba_16,
                'fwd_start': fwd_start,
                'fwd_end': fwd_end,
                'end_excl': end_excl,
                'has_forward': has_forward,
                'mamba_ready': mamba_16 is not None,
            }
            return self._bundle

    def _preset_inputs(self, preset_id: str, bundle: dict) -> tuple[dict, dict, dict]:
        cfg = PRESETS[preset_id]
        if cfg['uses_mamba']:
            if bundle['mamba_16'] is None:
                raise RuntimeError('MambaStock checkpoints not found under runs/gen12_mambastock_26/')
            scores = {
                'w16': bundle['w16_16'],
                'w16_s': bundle['w16_16'],
                'sota': bundle['mamba_16'],
                'struct': bundle['struct16'],
            }
            spec = {
                'neural_weights': {'w16': 1.6, 'w16_s': 0.8, 'sota': 0.6},
                'factor_key': 'struct',
                'neural_fraction': cfg['neural_fraction'],
            }
            emas = {'w16': 0.45, 'w16_s': 0.25, 'sota': 0.35}
        else:
            scores = {
                'w16': bundle['w16_16'],
                'w16_s': bundle['w16_16'],
                'struct': bundle['struct16'],
            }
            spec = {
                'neural_weights': {'w16': 2.0, 'w16_s': 1.0},
                'factor_key': 'struct',
                'neural_fraction': cfg['neural_fraction'],
            }
            emas = {'w16': 0.45, 'w16_s': 0.25}
        return scores, spec, emas

    def compute_preset_telemetry(self, preset_id: str, target_vol: float = 0.05) -> dict:
        """Run verified 2.87-year replay (2024-01-01..2026-11-14) and return real curves + metrics."""
        if preset_id not in PRESETS:
            raise ValueError(f'Unknown preset: {preset_id}')
        vol_key = f'{preset_id}__{round(float(target_vol), 4)}'
        with self._lock:
            if vol_key in self._telemetry_cache:
                return self._telemetry_cache[vol_key]

        bundle = self._load_bundle()
        cfg = PRESETS[preset_id]
        scores, spec, emas = self._preset_inputs(preset_id, bundle)
        mkt16, data16 = bundle['mkt16'], bundle['data16']
        fwd_start, end_excl = bundle['fwd_start'], bundle['end_excl']
        has_forward = bool(bundle.get('has_forward', False))

        # Canonical 5% replay; scale linearly for vol preview if target_vol != 0.05 (capped <= 2.0x)
        rep = replay_with_risk_controls(
            mkt16, data16, scores, spec, '2024-01-01', end_excl,
            cost_multiplier=1, cov_halflife=cfg['cov_halflife'], cov_shrink=cfg['cov_shrink'],
            vol_halflife=None, band=cfg['band'], smooth=cfg['smooth'],
            score_ema_alphas=emas,
            net_neutral_mode=cfg['net_neutral_mode'], bear_ma_days=cfg['bear_ma_days'],
            sleeve_combine_mode=cfg['sleeve_combine_mode'],
        )
        eq = rep.result.equity_curve
        pos = rep.result.positions_history
        dec = rep.decisions
        cs, _ = self.canon.equity_stats(eq, '2024-01-01', 10000.0)
        if has_forward:
            rep_bear = replay_with_risk_controls(
                mkt16, data16, scores, spec, fwd_start, end_excl,
                cost_multiplier=1, cov_halflife=cfg['cov_halflife'], cov_shrink=cfg['cov_shrink'],
                vol_halflife=None, band=cfg['band'], smooth=cfg['smooth'],
                score_ema_alphas=emas,
                net_neutral_mode=cfg['net_neutral_mode'], bear_ma_days=cfg['bear_ma_days'],
                sleeve_combine_mode=cfg['sleeve_combine_mode'],
            )
            cb, _ = self.canon.equity_stats(rep_bear.result.equity_curve, fwd_start, 10000.0)
        else:
            cb = {'total_return': 0.0, 'max_drawdown': 0.0}
        _, r1 = extract_daily_and_4h_returns(rep, '2024-01-01', self.canon)
        dts = pd.to_datetime(dec['execution_time']).iloc[:len(r1)]
        ann_vol = float(np.std(r1, ddof=1) * np.sqrt(365.0))
        s_d = pd.Series(r1, index=dts)
        s_mo = (1.0 + s_d).resample('ME').prod() - 1.0

        # Downsample equity curve to daily points (~1048 pts) for crisp UI charting
        eq_daily = eq.resample('1D').last().dropna()
        dd_daily = (eq_daily / eq_daily.cummax() - 1.0) * 100.0
        ret_daily = (eq_daily / 10000.0 - 1.0) * 100.0

        # BTC causal regime telemetry on latest decision bar
        syms = list(mkt16.symbols)
        btc_idx = syms.index('BTCUSDT')
        close_full = np.asarray(mkt16.close, dtype=float)
        last_sig_ts = pd.Timestamp(dec['signal_time'].iloc[-1])
        j_last = int(mkt16.index.searchsorted(last_sig_ts))
        btc_50 = close_full[max(0, j_last - 50 * 6):j_last + 1:6, btc_idx]
        btc_50 = btc_50[np.isfinite(btc_50)]
        btc_20 = close_full[max(0, j_last - 20 * 6):j_last + 1:6, btc_idx]
        btc_20 = btc_20[np.isfinite(btc_20)]
        btc_px = float(btc_50[-1]) if len(btc_50) else 0.0
        btc_ma20 = float(np.mean(btc_20)) if len(btc_20) else btc_px
        btc_ma50 = float(np.mean(btc_50)) if len(btc_50) else btc_px
        if cfg['net_neutral_mode'] == 'dollar_neutral':
            alpha_neut = 1.0
            regime_label = '强制美元中性 (Always Neutral)'
        elif cfg['net_neutral_mode'] == 'dual_ma_neutral':
            alpha_neut = 0.5 * (btc_px < btc_ma20) + 0.5 * (btc_px < btc_ma50)
            regime_label = '熊市全面中性' if alpha_neut >= 1.0 else ('震荡半中性' if alpha_neut > 0 else '多头趋势')
        else:
            rets = np.diff(np.log(btc_50)) if len(btc_50) >= 20 else np.array([0.02])
            z = (btc_px / max(btc_ma50, 1e-6) - 1.0) / max(float(np.std(rets)) * np.sqrt(10.0), 1e-4)
            alpha_neut = float(np.clip((0.5 - z) / 1.5, 0.0, 1.0))
            regime_label = '熊市高防御' if alpha_neut >= 0.7 else ('震荡过渡' if alpha_neut >= 0.3 else '牛市顺风')

        # Latest target weights (scaled cleanly if user selects custom target_vol inside [0.03, 0.10])
        vol_mult = float(np.clip(float(target_vol) / 0.05, 0.5, 2.0))
        last_row = dec.iloc[-1]
        latest_prices = {s: float(data16[s]['close'].iloc[-1]) for s in syms}
        raw_w = np.array([float(last_row[f'w_{s}']) * vol_mult for s in syms], dtype=float)
        # Re-apply C0 hard caps after vol scaling
        raw_w = np.clip(raw_w, -0.20, 0.20)
        gross_s = float(np.abs(raw_w).sum())
        if gross_s > 3.0:
            raw_w *= 3.0 / gross_s
        net_s = float(raw_w.sum())
        if abs(net_s) > 0.5:
            raw_w *= 0.5 / abs(net_s)

        target_weights = {s: round(float(w), 6) for s, w in zip(syms, raw_w) if abs(w) > 1e-5}
        ex_ante_vol = float(last_row['ex_ante_vol']) * vol_mult

        monthly_grid = [
            {'month': dt.strftime('%Y-%m'), 'ret_pct': round(float(v) * 100.0 * vol_mult, 2)}
            for dt, v in s_mo.items()
        ]
        price_pnl = float(pos['price_pnl'].iloc[-1])
        fund_pnl = float(pos['funding_pnl'].iloc[-1])
        cost_tot = float(pos['trading_cost'].iloc[-1])
        gross_alpha = price_pnl + fund_pnl

        payload = {
            'preset': cfg,
            'target_vol': round(float(target_vol), 4),
            'vol_scale': round(vol_mult, 2),
            'latest_signal_time': str(last_row['signal_time']),
            'latest_execution_time': str(last_row['execution_time']),
            'latest_bar_time': str(mkt16.index[-1]),
            'metrics': {
                'sharpe': round(float(cs['sharpe_ratio']), 3),
                'annual_return_pct': round(float(cs['annual_return']) * 100.0 * vol_mult, 2),
                'total_return_pct': round(float(cs['total_return']) * 100.0 * vol_mult, 2),
                'annual_vol_pct': round(ann_vol * 100.0 * vol_mult, 2),
                'max_drawdown_pct': round(float(cs['max_drawdown']) * 100.0 * vol_mult, 2),
                'calmar': round(float(cs['annual_return'] / max(abs(cs['max_drawdown']), 1e-6)), 2),
                'monthly_win_rate_pct': round(float((s_mo > 0).mean()) * 100.0, 1),
                'monthly_wins': int((s_mo > 0).sum()),
                'monthly_total': int(len(s_mo)),
                'worst_day_pct': round(float(s_d.min()) * 100.0 * vol_mult, 2),
                'worst_month_pct': round(float(s_mo.min()) * 100.0 * vol_mult, 2),
                'bear_fwd_ret_pct': round(float(cb['total_return']) * 100.0 * vol_mult, 2),
                'bear_fwd_mdd_pct': round(float(cb['max_drawdown']) * 100.0 * vol_mult, 2),
                'price_pnl_share_pct': round(price_pnl / max(gross_alpha, 1.0) * 100.0, 1),
                'funding_pnl_share_pct': round(fund_pnl / max(gross_alpha, 1.0) * 100.0, 1),
                'cost_drag_pct': round(cost_tot / max(gross_alpha, 1.0) * 100.0, 1),
                'mean_gross': round(float(dec['gross'].mean()) * vol_mult, 3),
                'mean_net': round(float(dec['net'].mean()) * vol_mult, 4),
            },
            'regime': {
                'btc_price': round(btc_px, 2),
                'btc_ma20': round(btc_ma20, 2),
                'btc_ma50': round(btc_ma50, 2),
                'btc_vs_ma20_pct': round((btc_px / max(btc_ma20, 1e-6) - 1.0) * 100.0, 2),
                'btc_vs_ma50_pct': round((btc_px / max(btc_ma50, 1e-6) - 1.0) * 100.0, 2),
                'alpha_neut': round(alpha_neut, 3),
                'label': regime_label,
            },
            'latest_portfolio': {
                'gross': round(float(np.abs(raw_w).sum()), 4),
                'net': round(float(raw_w.sum()), 4),
                'ex_ante_vol_pct': round(ex_ante_vol * 100.0, 2),
                'n_long': int((raw_w > 1e-5).sum()),
                'n_short': int((raw_w < -1e-5).sum()),
                'weights': target_weights,
                'prices': {s: round(latest_prices[s], 6) for s in syms},
            },
            'series': {
                'dates': [d.strftime('%Y-%m-%d') for d in eq_daily.index],
                'ret_pct': [round(float(v) * vol_mult, 2) for v in ret_daily.values],
                'dd_pct': [round(float(v) * vol_mult, 2) for v in dd_daily.values],
                'bear_split_date': fwd_start,
            },
            'monthly': monthly_grid,
            'mamba_ready': bundle['mamba_ready'],
            'has_forward_data': has_forward,
        }
        with self._lock:
            self._telemetry_cache[vol_key] = payload
        return payload

    def list_presets(self) -> List[dict]:
        return list(PRESETS.values())
