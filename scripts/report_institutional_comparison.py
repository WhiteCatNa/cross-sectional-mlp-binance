#!/usr/bin/env python3
"""Report the full frozen institutional comparison without selecting winners.

Usage: python scripts/report_institutional_comparison.py RUN_DIR --out REPORT_DIR
Both inputs are read only; REPORT_DIR must be new or empty. An incomplete or
invalid matrix still produces a visibly incomplete report and exits nonzero.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/institutional_20261108/protocol.json'
ALIASES = {
    'variant': ('variant', 'arm'), 'window': ('window', 'fold'),
    'cost_multiplier': ('cost_multiplier', 'cost_mult'),
    'total_return': ('total_return',), 'annual_return': ('annual_return',),
    'sharpe_ratio': ('sharpe_ratio', 'sharpe'), 'max_drawdown': ('max_drawdown', 'mdd'),
    'final_equity': ('final_equity',), 'price_pnl': ('price_pnl',),
    'funding_pnl': ('funding_pnl',), 'trading_cost': ('trading_cost',),
    'traded_notional': ('traded_notional',), 'turnover': ('turnover',),
    'mean_gross': ('mean_gross', 'avg_gross'), 'mean_net': ('mean_net',),
    'mean_abs_net': ('mean_abs_net',), 'max_gross': ('max_gross',),
    'max_abs_net': ('max_abs_net',), 'max_abs_coin': ('max_abs_coin',),
    'max_execution_gross': ('max_execution_gross',),
    'max_execution_abs_net': ('max_execution_abs_net',),
    'max_execution_abs_coin': ('max_execution_abs_coin',),
    'volatility': ('volatility', 'realized_volatility'),
    'max_ex_ante_vol': ('max_ex_ante_vol', 'max_ex_ante_volatility'),
    'risk_violation_count': ('risk_violation_count',),
    'status': ('status',), 'error': ('error',),
}
KEYS = ['variant', 'window', 'cost_multiplier']
REQUIRED = ['total_return', 'sharpe_ratio', 'max_drawdown', 'final_equity',
            'price_pnl', 'funding_pnl', 'trading_cost', 'traded_notional', 'turnover',
            'mean_gross', 'mean_net', 'mean_abs_net', 'max_gross', 'max_abs_net',
            'max_abs_coin', 'max_execution_gross', 'max_execution_abs_net', 'max_execution_abs_coin', 'volatility', 'max_ex_ante_vol']
NUMERIC = [x for x in ALIASES if x not in KEYS + ['status', 'error']]
SUCCESS = {'ok', 'success', 'completed', 'complete'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_specs(path):
    # The signal module is authoritative for frozen arm identities and weights.
    sys.path.insert(0, str(ROOT))
    module_spec = importlib.util.spec_from_file_location('_report_institutional_signals', path)
    if module_spec is None or module_spec.loader is None:
        raise ValueError(f'Cannot load variant specifications: {path}')
    module = importlib.util.module_from_spec(module_spec)
    old_bytecode_setting = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        module_spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_bytecode_setting
    specs = module.variant_specs()
    if not isinstance(specs, dict) or len(specs) != 11:
        raise ValueError('variant_specs() must provide exactly 11 named fixed variants')
    return specs


def normalize(df):
    rename = {}
    for canonical, names in ALIASES.items():
        present = [n for n in names if n in df.columns]
        if len(present) > 1:
            raise ValueError(f'Ambiguous aliases for {canonical}: {present}')
        if present:
            rename[present[0]] = canonical
    df = df.rename(columns=rename)
    missing = [k for k in KEYS if k not in df.columns]
    if missing:
        raise ValueError(f'Missing identifier columns: {missing}')
    for col in ALIASES:
        if col not in df:
            df[col] = np.nan
    df['cost_multiplier'] = pd.to_numeric(df['cost_multiplier'], errors='coerce')
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError('Null or duplicate experiment identifiers in comparison.csv')
    return df


def enrich_from_run_files(df, run, initial, symbols=None):
    """Use documented ledger files only when the corresponding aggregate is absent."""
    used = []
    for index, row in df.iterrows():
        tag = f"{row['window']}__cost{int(row['cost_multiplier'])}__{row['variant']}"
        folder = run / 'runs' / tag
        positions = folder / 'positions.csv'
        if positions.is_file():
            used.append(positions)
            try:
                pos = pd.read_csv(positions)
                if len(pos) and {'leverage', 'net_exposure'} <= set(pos.columns):
                    gross = pd.to_numeric(pos.leverage, errors='coerce')
                    net = pd.to_numeric(pos.net_exposure, errors='coerce')
                    if gross.notna().all() and net.notna().all():
                        values = {'mean_gross': gross.mean(), 'mean_net': net.mean(),
                                  'mean_abs_net': net.abs().mean(), 'max_gross': gross.max(),
                                  'max_abs_net': net.abs().max()}
                        if symbols and all(s in pos for s in symbols):
                            coin = pos[symbols].apply(pd.to_numeric, errors='coerce')
                            if coin.notna().all().all():
                                values['max_abs_coin'] = float(coin.abs().to_numpy().max())
                        for key, value in values.items():
                            if pd.isna(df.at[index, key]):
                                df.at[index, key] = float(value)
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                pass
        trades = folder / 'trades.csv'
        if trades.is_file():
            used.append(trades)
            try:
                data = pd.read_csv(trades)
                if 'value' in data:
                    values = pd.to_numeric(data['value'], errors='coerce')
                    traded = float(values.sum()) if values.notna().all() and (values >= 0).all() else np.nan
                else:
                    traded = np.nan
            except pd.errors.EmptyDataError:
                traded = 0.0  # An existing empty trade file denotes an empty trade list.
            except pd.errors.ParserError:
                traded = np.nan
            if pd.isna(df.at[index, 'traded_notional']):
                df.at[index, 'traded_notional'] = traded
            # This specific derivation is cumulative gross traded value / starting capital.
            if pd.isna(df.at[index, 'turnover']) and pd.notna(traded):
                df.at[index, 'turnover'] = traded / initial
        decisions = folder / 'decisions.csv'
        if decisions.is_file():
            used.append(decisions)
            try:
                data = pd.read_csv(decisions)
                decision_cols = {'gross': 'max_execution_gross', 'net': 'max_execution_abs_net'}
                for source, target in decision_cols.items():
                    if source in data and len(data) and pd.isna(df.at[index, target]):
                        vals = pd.to_numeric(data[source], errors='coerce')
                        if vals.notna().all():
                            df.at[index, target] = float(vals.abs().max())
                weight_cols = [f'w_{s}' for s in (symbols or [])]
                if weight_cols and all(c in data for c in weight_cols) and len(data) and pd.isna(df.at[index, 'max_execution_abs_coin']):
                    vals = data[weight_cols].apply(pd.to_numeric, errors='coerce')
                    if vals.notna().all().all():
                        df.at[index, 'max_execution_abs_coin'] = float(vals.abs().to_numpy().max())
                if 'ex_ante_vol' in data and len(data):
                    values = pd.to_numeric(data['ex_ante_vol'], errors='coerce')
                    if values.notna().all() and pd.isna(df.at[index, 'max_ex_ante_vol']):
                        df.at[index, 'max_ex_ante_vol'] = float(values.max())
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                pass
    return df, used


def normalized_weights(spec):
    weights = spec.get('neural_weights', {})
    total = sum(float(v) for v in weights.values())
    if not total:
        return ()
    return tuple(sorted((k, round(float(v) / total, 12)) for k, v in weights.items() if v))


def baselines(specs):
    base = {}
    for name, spec in specs.items():
        if spec.get('factor_key') is None and float(spec.get('neural_fraction', -1)) == 1:
            key = normalized_weights(spec)
            if not key or key in base:
                raise ValueError('Ambiguous or empty neural baseline specification')
            base[key] = name
    if len(base) != 3:
        raise ValueError('Expected three distinct neural baselines in variant_specs()')
    pairs = {}
    for name, spec in specs.items():
        if spec.get('factor_key') is not None and float(spec.get('neural_fraction', -1)) == .5:
            key = normalized_weights(spec)
            if key not in base:
                raise ValueError(f'No matching neural baseline for {name}')
            pairs[name] = base[key]
    if len(pairs) != 6:
        raise ValueError('Expected six neural/factor combinations')
    return pairs


def matrix(df, specs, protocol):
    windows = [w[0] for w in protocol['windows']]
    costs = protocol['costs']['multipliers']
    if len(windows) != 3 or sorted(costs) != [1, 2]:
        raise ValueError('Protocol must define the frozen three windows and two costs')
    index = pd.MultiIndex.from_product([list(specs), windows, costs], names=KEYS)
    actual = pd.MultiIndex.from_frame(df[KEYS])
    extra = actual.difference(index)
    if len(extra):
        raise ValueError(f'Unexpected experiment identifiers: {list(extra)}')
    present = df.assign(_present=True).set_index(KEYS)
    result = present.reindex(index).reset_index()
    initial = float(protocol['initial_capital'])
    records = []
    for _, row in result.iterrows():
        issues = []
        if pd.isna(row['_present']):
            issues.append('missing_row')
        else:
            status = str(row['status']).strip().lower() if pd.notna(row['status']) else ''
            if status and status not in SUCCESS:
                issues.append('runner_status:' + status)
            missing = [col for col in REQUIRED if pd.isna(row[col])]
            if missing:
                issues.append('missing_metrics:' + ','.join(missing))
            if pd.notna(row['trading_cost']) and row['trading_cost'] < 0:
                issues.append('negative_trading_cost')
            if pd.notna(row['max_drawdown']) and row['max_drawdown'] > 1e-10:
                issues.append('drawdown_sign_unrecognized')
            vals = [row[c] for c in ['final_equity', 'price_pnl', 'funding_pnl', 'trading_cost']]
            if all(pd.notna(x) for x in vals):
                residual = vals[0] - (initial + vals[1] + vals[2] - vals[3])
                if not np.isclose(residual, 0, rtol=0, atol=1e-6):
                    issues.append('accounting_mismatch')
                if pd.notna(row['total_return']) and not np.isclose(row['total_return'], vals[0] / initial - 1, rtol=0, atol=1e-8):
                    issues.append('return_equity_mismatch')
        records.append('; '.join(issues))
    result['report_issues'] = records
    result['report_status'] = np.where(result['report_issues'].eq(''), 'ok', 'incomplete_or_failed')
    risk_fields = ['max_execution_gross', 'max_execution_abs_net', 'max_execution_abs_coin', 'max_ex_ante_vol']
    limits = [protocol['max_gross'], protocol['max_net'], protocol['max_coin'], protocol['target_vol']]
    measured = result[risk_fields].notna().all(axis=1)
    breached = (result[risk_fields] > np.asarray(limits) + 1e-9).any(axis=1)
    result['execution_constraint_check'] = np.where(~measured, 'unavailable', np.where(breached, 'breach', 'pass'))
    result['absolute_profit'] = pd.Series([bool(r.total_return > 0) if r.report_status == 'ok' else None for r in result.itertuples()], dtype=object)
    return result.drop(columns='_present')


def paired_deltas(table, pairs):
    metrics = ['total_return', 'sharpe_ratio', 'max_drawdown', 'price_pnl', 'funding_pnl',
               'trading_cost', 'traded_notional', 'mean_gross', 'mean_abs_net',
               'volatility', 'max_ex_ante_vol']
    lookup = table.set_index(KEYS)
    rows = []
    for variant, baseline in pairs.items():
        for row in table[table.variant == variant].itertuples(index=False):
            a = lookup.loc[(variant, row.window, row.cost_multiplier)]
            b = lookup.loc[(baseline, row.window, row.cost_multiplier)]
            valid = a.report_status == 'ok' and b.report_status == 'ok'
            rec = dict(variant=variant, baseline=baseline, window=row.window,
                       cost_multiplier=row.cost_multiplier, pair_valid=valid,
                       variant_absolute_profit=a.absolute_profit,
                       baseline_absolute_profit=b.absolute_profit)
            for metric in metrics:
                rec['delta_' + metric] = float(a[metric] - b[metric]) if valid else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def cell(value, kind):
    if pd.isna(value):
        return '—'
    if kind == 'pct':
        return f'{value * 100:.2f}%'
    if kind == 'pp':
        return f'{value * 100:+.2f} pp'
    if kind == 'money':
        return f'{value:,.0f}'
    return f'{value:.3f}'


def draw_page(rows, window, cost, columns, title, path, pdf, subtitle):
    fig, ax = plt.subplots(figsize=(16.54, 11.69))
    ax.axis('off')
    fig.suptitle(f'{title} | {window} | cost ×{int(cost)}', fontsize=17, y=.97)
    ax.text(0, .94, subtitle, transform=ax.transAxes, fontsize=10, va='top')
    cells = [[str(r['variant']), {'ok': 'OK', 'breach': 'BREACH'}.get(r['report_status'], 'INCOMPLETE')] +
             [cell(r[c], kind) for c, _, kind in columns] for _, r in rows.iterrows()]
    labels = ['Fixed arm', 'Status'] + [label for _, label, _ in columns]
    table = ax.table(cellText=cells, colLabels=labels, cellLoc='center', loc='center',
                     colWidths=[.22, .09] + [.69 / len(columns)] * len(columns), bbox=[0, .28, 1, .58])
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    for (r, _), item in table.get_celld().items():
        if r == 0:
            item.set_facecolor('#c9d9e8')
            item.set_text_props(weight='bold')
        elif rows.iloc[r - 1]['report_status'] != 'ok':
            item.set_facecolor('#fff0d6')
    foot = ('Source: run summary, per-run ledgers and protocol/variant specs; see report_summary.json for filenames and SHA-256.\n'
            'Common 16-symbol replay of models originally trained with 60-symbol context; not native 60-symbol results. '
            'Scores already seed-aggregated; one curve per arm, no seed significance.\n'
            'All history previously inspected; cache alone cannot establish training chronology. Funding uses open-price proxy; '
            'execution assumes next open. Annualized ex-ante estimate is not realized volatility.\n'
            'Factors ranked on fixed 16 before common eligibility; sleeves mixed then normalized to 5%. Stable ties follow symbol order.\n'
            'Missing values are shown as —; incomplete/failed rows remain visible. Amounts use account currency; '
            'exposures are ratios to equity. Turnover: cumulative traded value / starting equity if derived; see notes.')
    ax.text(0, .20, foot, transform=ax.transAxes, fontsize=9, va='top', linespacing=1.55)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run_dir.resolve(), args.out.resolve()
    if out == run or out in (ROOT, ROOT / 'scripts'):
        parser.error('Report output must be a distinct directory')
    if out.exists() and any(out.iterdir()):
        parser.error('Report output directory must be empty')
    comp = run / 'comparison.csv'
    if not comp.is_file():
        comp = run / 'summary.csv'
    summary = run / 'summary.json'
    manifest = run / 'manifest.json'
    frozen = run / 'frozen_source'
    signals = frozen / 'institutional_signals.py' if (frozen / 'institutional_signals.py').is_file() else ROOT / 'institutional_signals.py'
    protocol_path = frozen / 'docs/institutional_20261108/protocol.json' if (frozen / 'docs/institutional_20261108/protocol.json').is_file() else PROTOCOL
    for path in (comp, signals, protocol_path):
        if not path.is_file():
            parser.error(f'Required input does not exist: {path}')
    try:
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        source_summary = json.loads(summary.read_text(encoding='utf-8')) if summary.is_file() else {}
        if not isinstance(source_summary, dict):
            raise ValueError('summary.json must be a JSON object')
        if manifest.is_file():
            frozen_manifest = json.loads(manifest.read_text(encoding='utf-8'))
            for path, name in [(signals, 'institutional_signals.py'), (protocol_path, 'docs/institutional_20261108/protocol.json')]:
                if frozen_manifest.get(name, {}).get('sha256') != sha(path):
                    raise ValueError(f'Frozen manifest hash mismatch: {name}')
        specs = load_specs(signals)
        pairs = baselines(specs)
        normalized = normalize(pd.read_csv(comp))
        normalized, details = enrich_from_run_files(normalized, run, float(protocol['initial_capital']), protocol['symbols'])
        table = matrix(normalized, specs, protocol)
        deltas = paired_deltas(table, pairs)
    except (ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'all_66.csv', index=False)
    deltas.to_csv(out / 'paired_increment.csv', index=False)
    issues = table.loc[table.report_status != 'ok', KEYS + ['report_issues', 'error']]
    issues.to_csv(out / 'issues.csv', index=False)
    meta = dict(created_utc=datetime.now(timezone.utc).isoformat(), input_directory=str(run),
                sources={str(p): sha(p) for p in [comp, signals, protocol_path] + ([summary] if summary.is_file() else []) + ([manifest] if manifest.is_file() else []) + details},
                result_count=len(table), valid_count=int((table.report_status == 'ok').sum()),
                incomplete_count=len(issues), execution_constraint_breaches=int((table.execution_constraint_check == 'breach').sum()),
                status='complete' if issues.empty else 'incomplete',
                variant_specs=specs, baseline_pairs=pairs,
                specification_provenance=('Source hashes verified against manifest; frozen copies used when present.' if manifest.is_file() else 'No manifest: current source hash recorded; pre-result freeze not established.'),
                risk_interpretation='Ex-ante max is an estimate at runner measurement times; realized volatility and intraperiod exposure can differ. Missing metrics are not zero.',
                turnover_interpretation='If derived from per-run trades: sum of traded value / initial capital, cumulative for the interval, not annualized. Otherwise runner must specify its own definition.',
                sampling='Derived gross and net: recorded end-of-bar actual weights; ex-ante max: post-rebalance decision-time estimate. Neither certifies continuous intrabar caps.',
                limitations=protocol['historical_limitations'], source_summary=source_summary)
    (out / 'report_summary.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    performance = [('total_return','Net return','pct'), ('sharpe_ratio','Sharpe','ratio'),
                   ('max_drawdown','Max DD','pct'), ('price_pnl','Price PnL','money'),
                   ('funding_pnl','Funding','money'), ('trading_cost','Cost','money'), ('final_equity','Final equity','money')]
    risk = [('traded_notional','Traded value','money'), ('turnover','Turnover*','ratio'), ('mean_gross','Mean gross','ratio'),
            ('mean_net','Mean net','ratio'), ('mean_abs_net','Mean |net|','ratio'), ('max_gross','Max gross','ratio'),
            ('max_abs_net','Max |net|','ratio'), ('volatility','Realized vol','pct'),
            ('max_ex_ante_vol','Max ex-ante','pct')]
    constraints = [('max_execution_gross','Exec gross','ratio'), ('max_execution_abs_net','Exec |net|','ratio'),
                   ('max_execution_abs_coin','Exec |coin|','ratio'), ('max_ex_ante_vol','Exec ex-ante','pct'),
                   ('max_gross','Close gross','ratio'), ('max_abs_net','Close |net|','ratio'),
                   ('max_abs_coin','Close |coin|','ratio'), ('volatility','Realized vol','pct')]
    with PdfPages(out / 'comparison.pdf') as pdf:
        for window, start, end in protocol['windows']:
            for cost in protocol['costs']['multipliers']:
                rows = table[(table.window == window) & (table.cost_multiplier == cost)]
                subtitle = (f'UTC {start} inclusive to {end} exclusive | initial capital {protocol["initial_capital"]:,.0f} | '
                            f'target ex-ante vol {protocol["target_vol"] * 100:.1f}% | '
                            + ('DATA COMPLETE' if issues.empty else 'INCOMPLETE: see issues.csv'))
                for tag, columns in [('performance', performance), ('risk', risk), ('constraints', constraints)]:
                    page_rows = rows.copy()
                    if tag == 'constraints':
                        page_rows.loc[(page_rows.report_status == 'ok') & (page_rows.execution_constraint_check == 'breach'), 'report_status'] = 'breach'
                    draw_page(page_rows, window, cost, columns, tag.title(), out / f'{window}_cost{cost}_{tag}.png', pdf,
                              subtitle + (f' | post-trade caps: gross {protocol["max_gross"]}, |net| {protocol["max_net"]}, |coin| {protocol["max_coin"]}' if tag == 'constraints' else ''))
                pair_rows = deltas[(deltas.window == window) & (deltas.cost_multiplier == cost)].copy()
                pair_rows['variant'] = pair_rows['variant'] + ' vs ' + pair_rows['baseline']
                pair_rows['report_status'] = np.where(pair_rows.pair_valid, 'ok', 'incomplete_or_failed')
                for col in ['total_return', 'sharpe_ratio', 'max_drawdown', 'price_pnl', 'funding_pnl', 'trading_cost']:
                    pair_rows[col] = pair_rows['delta_' + col]
                delta_cols = [('total_return','Δ Net return','pp'), ('sharpe_ratio','Δ Sharpe','ratio'),
                              ('max_drawdown','Δ Max DD','pp'), ('price_pnl','Δ Price PnL','money'),
                              ('funding_pnl','Δ Funding','money'), ('trading_cost','Δ Cost','money')]
                draw_page(pair_rows, window, cost, delta_cols, 'Fixed-pair increment (arm minus baseline)',
                          out / f'{window}_cost{cost}_increment.png', pdf, subtitle + ' | Absolute results on performance page')
    print(f'Report: {out} | valid {len(table)-len(issues)}/66')
    return 0 if issues.empty else 2


if __name__ == '__main__':
    sys.exit(main())
