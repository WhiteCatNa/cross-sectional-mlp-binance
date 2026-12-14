"""Independent verification of roles/forward_oos_20261114 ledgers from raw prices, funding, and saved decisions.

Follows collab/codex/HANDOFF.md item 1 and risk_estimator_02/independent_verification.json format.
Does NOT import institutional_execution, backtest, accounting, or pipeline.
Runs single-threaded on CPU with network access denied.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import traceback
from pathlib import Path
from unittest.mock import patch

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FWD_DIR = ROOT / 'roles/forward_oos_20261114'
DATA_FROZEN = ROOT / 'data'
DATA_LIVE = ROOT / 'data_live'
BAR = pd.Timedelta(hours=4)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stable_sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


@contextlib.contextmanager
def deny_network(record: list):
    def _deny(*args, **kwargs):
        record.append(traceback.format_stack(limit=3)[-3].strip())
        raise RuntimeError('network access forbidden during independent verification')

    with contextlib.ExitStack() as stack:
        for target in ('socket.socket.connect', 'socket.socket.connect_ex', 'socket.create_connection'):
            stack.enter_context(patch(target, side_effect=_deny))
        yield


def load_raw_data_live(symbols: list[str]):
    prices, events = {}, {}
    for sym in symbols:
        kp = DATA_LIVE / f'{sym}_klines.csv.gz'
        fp = DATA_LIVE / f'{sym}_funding.csv.gz'
        k = pd.read_csv(kp, usecols=['open_time', 'open', 'close'])
        k.index = pd.to_datetime(k.open_time, unit='ms')
        if k.index.has_duplicates or not k.index.is_monotonic_increasing:
            k = k.sort_index()
            if k.index.has_duplicates:
                raise ValueError(f'{sym}: duplicate kline open_time')
        prices[sym] = k
        f = pd.read_csv(fp, usecols=['calc_time', 'last_funding_rate'])
        events[sym] = pd.DataFrame({
            'timestamp': pd.to_datetime(f.calc_time, unit='ms'),
            'rate': f.last_funding_rate.to_numpy(dtype=float),
        })
    return prices, events


def independent_reconstruct(opens: pd.DataFrame, closes: pd.DataFrame, decisions: pd.DataFrame,
                            events: dict[str, pd.DataFrame], cost_rate: float, initial: float = 10000.0):
    index = opens.index
    symbols = list(opens.columns)
    op = opens.to_numpy(dtype=float)
    cl = closes.to_numpy(dtype=float)
    dec = decisions.copy()
    dec['signal_time'] = pd.to_datetime(dec['signal_time'])
    dec['execution_time'] = pd.to_datetime(dec['execution_time'])
    if not ((dec['execution_time'] - dec['signal_time']) == BAR).all():
        raise ValueError('execution delay != 4h')
    desired = dec.set_index('execution_time')[[f'w_{s}' for s in symbols]]

    event_rows = {}
    event_counts = {'input_in_window': 0, 'exact_open': 0, 'intrabar': 0}
    for j, s in enumerate(symbols):
        ev = events[s]
        sub = ev[(ev['timestamp'] >= index[0]) & (ev['timestamp'] < index[-1] + BAR)]
        for row in sub.itertuples(index=False):
            anchor = row.timestamp.floor('4h')
            if anchor not in index:
                raise ValueError(f'{s}: funding event {row.timestamp} outside bar grid')
            exact = row.timestamp == anchor
            event_rows.setdefault((anchor, exact), []).append((j, row.timestamp, float(row.rate)))
            event_counts['input_in_window'] += 1
            event_counts['exact_open' if exact else 'intrabar'] += 1

    units = np.zeros(len(symbols), dtype=float)
    capital = float(initial)
    cum_price = 0.0
    cum_funding = 0.0
    cum_cost = 0.0
    positions = []
    trades = []
    executions = []
    max_cost_eq_err = 0.0
    last = op[0].copy()
    active_funding_settlements = 0

    def settle(ts, exact, ref_prices):
        nonlocal capital, cum_funding, active_funding_settlements
        # Group by symbol within the same bucket (exact open vs intrabar) as Backtester does
        by_sym = {}
        for j, _, rate in event_rows.get((ts, exact), []):
            by_sym[j] = by_sym.get(j, 0.0) + rate
        for j, rate_sum in by_sym.items():
            if abs(units[j]) > 0.0 and rate_sum != 0.0:
                pnl = -float(units[j]) * float(ref_prices[j]) * float(rate_sum)
                capital += pnl
                cum_funding += pnl
                active_funding_settlements += 1

    for i, ts in enumerate(index):
        pnl_open = float(np.dot(units, op[i] - last))
        capital += pnl_open
        cum_price += pnl_open
        settle(ts, True, op[i])
        if ts in desired.index:
            w = desired.loc[ts].to_numpy(dtype=float)
            current = units * op[i]
            before = capital
            post = before
            for _ in range(100):
                nxt = before - cost_rate * float(np.abs(w * post - current).sum())
                if abs(nxt - post) < 1e-12:
                    post = nxt
                    break
                post = nxt
            new_units = w * post / op[i]
            new_units[np.abs(new_units) < 1e-12] = 0.0
            delta = new_units - units
            vals = np.abs(delta) * op[i]
            costs = vals * cost_rate
            capital -= float(costs.sum())
            cum_cost += float(costs.sum())
            max_cost_eq_err = max(max_cost_eq_err, abs(capital - post))
            for j in np.flatnonzero(vals > 1e-12):
                trades.append({
                    'timestamp': ts,
                    'symbol': symbols[j],
                    'units_change': float(delta[j]),
                    'value': float(vals[j]),
                    'cost': float(costs[j]),
                })
            units = new_units
            executions.append({
                'timestamp': ts,
                **{f'w_{s}': float(units[j] * op[i, j] / capital) for j, s in enumerate(symbols)},
            })
        settle(ts, False, op[i])
        pnl_close = float(np.dot(units, cl[i] - op[i]))
        capital += pnl_close
        cum_price += pnl_close
        if i == len(index) - 1:
            for j in np.flatnonzero(units):
                val = abs(float(units[j])) * float(cl[i, j])
                cost = val * cost_rate
                trades.append({
                    'timestamp': ts + BAR,
                    'symbol': symbols[j],
                    'units_change': -float(units[j]),
                    'value': val,
                    'cost': cost,
                })
                capital -= cost
                cum_cost += cost
            units[:] = 0.0
        positions.append({
            'timestamp': ts + BAR,
            'equity': capital,
            'price_pnl': cum_price,
            'funding_pnl': cum_funding,
            'trading_cost': cum_cost,
        })
        last = cl[i]

    return {
        'positions': pd.DataFrame(positions),
        'trades': pd.DataFrame(trades),
        'executions': pd.DataFrame(executions),
        'event_counts': event_counts,
        'active_funding_settlements': active_funding_settlements,
        'max_cost_equation_error': max_cost_eq_err,
    }


def independent_equity_metrics(eq_df: pd.DataFrame, start: str, initial: float = 10000.0):
    s = pd.Series(eq_df['equity'].to_numpy(dtype=float), index=pd.to_datetime(eq_df['timestamp']))
    s0 = pd.concat([pd.Series([float(initial)], index=[pd.Timestamp(start)]), s])
    rets_4h = s0.pct_change().iloc[1:]
    std_4h = float(rets_4h.std(ddof=1))
    years = (s0.index[-1] - s0.index[0]).total_seconds() / (365.0 * 86400.0)
    total_ret = float(s0.iloc[-1] / initial - 1.0)
    ann_ret = float((s0.iloc[-1] / initial) ** (1.0 / years) - 1.0)
    vol = float(std_4h * np.sqrt(365.0 * 6.0))
    sharpe = float((rets_4h.mean() / std_4h) * np.sqrt(365.0 * 6.0)) if std_4h else 0.0
    vals = s0.to_numpy(dtype=float)
    running_max = np.maximum.accumulate(vals)
    max_dd = float((vals / running_max - 1.0).min())
    daily = s0.resample('1D').last().dropna().pct_change().dropna()
    daily_sharpe = float((daily.mean() / daily.std(ddof=1)) * np.sqrt(365.0))
    return {
        'total_return': total_ret,
        'annual_return': ann_ret,
        'volatility': vol,
        'sharpe_ratio': sharpe,
        'daily_resampled_sharpe_ratio': daily_sharpe,
        'max_drawdown': max_dd,
        'final_equity': float(s0.iloc[-1]),
    }


def independent_risk_check(decisions: pd.DataFrame, prices: dict[str, pd.DataFrame],
                           symbols: list[str], cov_halflife, cov_shrink: float):
    max_reported_err = 0.0
    c0_risks = []
    cfg_risks = []
    for row in decisions.itertuples(index=False):
        sig = pd.Timestamp(row.signal_time)
        dates = pd.date_range(end=sig, periods=61, freq='D')
        el = [s for s in symbols if getattr(row, f'E_{s}')]
        w = np.array([getattr(row, f'w_{s}') for s in el], dtype=float)
        hist = np.column_stack([prices[s]['close'].reindex(dates).to_numpy(dtype=float) for s in el])
        r = np.diff(np.log(hist), axis=0)
        c0_vol = float(np.std(r @ w, ddof=1) * np.sqrt(365.0)) if len(el) > 1 else float(abs(w[0]) * 0.01)
        c0_risks.append(c0_vol)
        if cov_halflife is None and cov_shrink == 0.0:
            cfg_vol = c0_vol
        else:
            lam = np.exp(-np.log(2.0) / float(cov_halflife))
            wc = lam ** np.arange(len(r) - 1, -1, -1)
            wc /= wc.sum()
            mc = (wc[:, None] * r).sum(axis=0)
            dc = r - mc
            cov = (dc.T @ (wc[:, None] * dc)) / (1.0 - float((wc ** 2).sum())) * 365.0
            n = cov.shape[0]
            std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            outer = np.outer(std, std)
            corr = np.clip(cov / outer, -1.0, 1.0)
            avg_corr = (corr.sum() - n) / max(n * (n - 1), 1)
            cc = avg_corr * outer
            np.fill_diagonal(cc, np.diag(cov))
            cov_s = (1.0 - cov_shrink) * cov + cov_shrink * cc
            cfg_vol = float(np.sqrt(max(float(w @ cov_s @ w), 0.0)))
        cfg_risks.append(cfg_vol)
        max_reported_err = max(max_reported_err, abs(cfg_vol - float(row.ex_ante_vol)))
    c0_arr = np.asarray(c0_risks)
    cfg_arr = np.asarray(cfg_risks)
    return {
        'max_reported_ex_ante_vol_error': float(max_reported_err),
        'max_configured_ex_ante_vol': float(cfg_arr.max()),
        'days_over_configured_5pct_budget': int((cfg_arr > 0.05 + 1e-9).sum()),
        'max_c0_ex_ante_vol': float(c0_arr.max()),
        'days_over_c0_5pct_budget': int((c0_arr > 0.05 + 1e-9).sum()),
    }


def main():
    net_attempts = []
    with deny_network(net_attempts):
        manifest = json.loads((FWD_DIR / 'manifest.json').read_text(encoding='utf-8'))
        protocol = json.loads((FWD_DIR / 'protocol.json').read_text(encoding='utf-8'))
        summary_df = pd.read_csv(FWD_DIR / 'summary.csv')
        summary_json = json.loads((FWD_DIR / 'summary.json').read_text(encoding='utf-8'))
        before_snap = json.loads((FWD_DIR / 'artifacts/data_snapshot_before.json').read_text(encoding='utf-8'))
        after_snap = json.loads((FWD_DIR / 'artifacts/data_snapshot_after.json').read_text(encoding='utf-8'))

        # 1. Verify frozen data/ is untouched now
        frozen_files = sorted(DATA_FROZEN.glob('*.gz'))
        now_snap = {p.name: {'sha256': sha(p), 'size': p.stat().st_size} for p in frozen_files}
        now_combined = stable_sha(now_snap)
        assert len(frozen_files) == 282
        assert before_snap['combined_sha256'] == after_snap['combined_sha256'] == now_combined

        # 2. Verify manifest ledger hashes
        ledger_hashes_checked = 0
        for case_name, file_map in manifest['ledgers'].items():
            for fname, expected_hash in file_map.items():
                actual_hash = sha(FWD_DIR / 'ledgers' / case_name / fname)
                assert actual_hash == expected_hash, f'hash mismatch on {case_name}/{fname}'
                ledger_hashes_checked += 1

        # 3. Load raw klines and funding from data_live
        abl_proto = json.loads(
            Path('/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/docs/tft_ablation_20261108/protocol.json')
            .read_text(encoding='utf-8')
        )
        symbols = list(abl_proto['trading_symbols'])
        assert len(symbols) == 16
        prices, events = load_raw_data_live(symbols)

        start = protocol['window']['start'].replace('Z', '')
        end = protocol['window']['end'].replace('Z', '')
        bar_index = pd.date_range(start, pd.Timestamp(end) - BAR, freq='4h')
        assert len(bar_index) == 444
        opens = pd.DataFrame({s: prices[s]['open'].reindex(bar_index) for s in symbols})
        closes = pd.DataFrame({s: prices[s]['close'].reindex(bar_index) for s in symbols})

        max_equity_err = 0.0
        max_weight_err = 0.0
        max_cash_id_err = 0.0
        max_sharpe_err = 0.0
        max_return_err = 0.0
        max_dd_err = 0.0
        max_turnover_err = 0.0
        max_risk_err = 0.0
        bars_checked = 0
        decisions_checked = 0
        e_cols = [f'E_{s}' for s in symbols]
        w_cols = [f'w_{s}' for s in symbols]
        ref_e_grid = None
        per_case = []

        for _, srow in summary_df.iterrows():
            cfg_id = str(srow['config'])
            cost = int(srow['cost_multiplier'])
            case_name = f'{cfg_id}__cost{cost}'
            folder = FWD_DIR / 'ledgers' / case_name
            saved_eq = pd.read_csv(folder / 'equity.csv.gz', parse_dates=['timestamp'])
            saved_dec = pd.read_csv(folder / 'decisions.csv.gz', parse_dates=['signal_time', 'execution_time'])
            saved_metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))

            assert len(saved_eq) == 444
            assert len(saved_dec) == 74
            e_grid = saved_dec[e_cols].to_numpy(dtype=bool)
            if ref_e_grid is None:
                ref_e_grid = e_grid
            else:
                assert np.array_equal(ref_e_grid, e_grid), f'eligibility mask differs in {case_name}'

            rec = independent_reconstruct(opens, closes, saved_dec, events, 0.0009 * cost)
            pos = rec['positions']
            assert pos['timestamp'].equals(saved_eq['timestamp'])

            eq_err = float(np.abs(pos['equity'] - saved_eq['equity']).max())
            exec_df = rec['executions'].set_index('timestamp')
            w_err = float(np.abs(exec_df[w_cols].to_numpy(dtype=float) - saved_dec[w_cols].to_numpy(dtype=float)).max())
            cash_err = float(np.abs(
                pos['equity'] - (10000.0 + pos['price_pnl'] + pos['funding_pnl'] - pos['trading_cost'])
            ).max())

            ind_m = independent_equity_metrics(pos, start, 10000.0)
            turnover_mult = float(rec['trades']['value'].sum() / 10000.0)
            sharpe_err = abs(ind_m['sharpe_ratio'] - float(saved_metrics['sharpe_ratio']))
            ret_err = abs(ind_m['total_return'] - float(saved_metrics['total_return']))
            dd_err = abs(ind_m['max_drawdown'] - float(saved_metrics['max_drawdown']))
            to_err = abs(turnover_mult - float(saved_metrics['turnover_multiple']))

            cfg_spec = protocol['configs'][cfg_id]
            risk_chk = independent_risk_check(
                saved_dec, prices, symbols, cfg_spec['cov_halflife'], float(cfg_spec['cov_shrink'])
            )

            assert eq_err <= 1e-6, f'{case_name} equity error {eq_err}'
            assert w_err <= 1e-10, f'{case_name} weight error {w_err}'
            assert cash_err <= 1e-6, f'{case_name} cash identity error {cash_err}'
            assert sharpe_err <= 1e-9, f'{case_name} sharpe error {sharpe_err}'
            assert ret_err <= 1e-12, f'{case_name} return error {ret_err}'
            assert dd_err <= 1e-12, f'{case_name} drawdown error {dd_err}'
            assert to_err <= 1e-9, f'{case_name} turnover error {to_err}'
            assert risk_chk['max_reported_ex_ante_vol_error'] <= 1e-10

            max_equity_err = max(max_equity_err, eq_err)
            max_weight_err = max(max_weight_err, w_err)
            max_cash_id_err = max(max_cash_id_err, cash_err)
            max_sharpe_err = max(max_sharpe_err, sharpe_err)
            max_return_err = max(max_return_err, ret_err)
            max_dd_err = max(max_dd_err, dd_err)
            max_turnover_err = max(max_turnover_err, to_err)
            max_risk_err = max(max_risk_err, risk_chk['max_reported_ex_ante_vol_error'])
            bars_checked += len(pos)
            decisions_checked += len(saved_dec)

            per_case.append({
                'case': case_name,
                'decision_days': int(len(saved_dec)),
                'equity_bars': int(len(pos)),
                'reconstructed_sharpe': round(ind_m['sharpe_ratio'], 6),
                'reported_sharpe': round(float(saved_metrics['sharpe_ratio']), 6),
                'reconstructed_daily_resampled_sharpe': round(ind_m['daily_resampled_sharpe_ratio'], 6),
                'reconstructed_total_return_pct': round(ind_m['total_return'] * 100.0, 4),
                'reconstructed_max_drawdown_pct': round(ind_m['max_drawdown'] * 100.0, 4),
                'reconstructed_turnover_multiple': round(turnover_mult, 4),
                'reconstructed_final_equity': round(ind_m['final_equity'], 4),
                'reconstructed_price_pnl': round(float(pos['price_pnl'].iloc[-1]), 4),
                'reconstructed_funding_pnl': round(float(pos['funding_pnl'].iloc[-1]), 4),
                'reconstructed_trading_cost': round(float(pos['trading_cost'].iloc[-1]), 4),
                'max_bar_equity_error': eq_err,
                'max_weight_error': w_err,
                'max_cash_identity_error': cash_err,
                'risk_verification': risk_chk,
            })

    assert not net_attempts
    out = {
        'status': 'passed',
        'plan_id': protocol['plan_id'],
        'protocol_sha256': sha(FWD_DIR / 'protocol.json'),
        'manifest_sha256': sha(FWD_DIR / 'manifest.json'),
        'data_frozen_combined_sha256': now_combined,
        'data_frozen_unchanged': True,
        'cases_checked': len(per_case),
        'ledger_files_hash_verified': ledger_hashes_checked,
        'equity_bars_checked': bars_checked,
        'decision_records_checked': decisions_checked,
        'common_eligibility_cells_checked': int(decisions_checked * len(symbols)),
        'max_bar_equity_error': max_equity_err,
        'max_post_cost_weight_error': max_weight_err,
        'max_cash_identity_error': max_cash_id_err,
        'max_sharpe_error': max_sharpe_err,
        'max_total_return_error': max_return_err,
        'max_drawdown_error': max_dd_err,
        'max_turnover_error': max_turnover_err,
        'max_ex_ante_vol_error': max_risk_err,
        'per_case_summary': per_case,
        'method': (
            'independent raw-price and raw-funding cashflow reconstruction from data_live CSVs '
            'and saved decisions.csv.gz without importing project backtester/execution modules; '
            'direct scalar/matrix 60-day covariance projection check (both configured covariance and C0 baseline)'
        ),
        'verifier_sha256': sha(Path(__file__)),
        'network_attempts': len(net_attempts),
        'new_training_jobs': 0,
        'strategy_replays': 0,
    }
    out_path = HERE / 'forward_oos_independent_verification.json'
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k != 'per_case_summary'}, indent=2))


if __name__ == '__main__':
    main()
