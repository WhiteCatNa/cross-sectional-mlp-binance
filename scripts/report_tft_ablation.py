#!/usr/bin/env python3
"""Report the fixed TFT ablation after a completed 18-cell institutional replay.

Run: python scripts/report_tft_ablation.py RUN_DIR --out NEW_REPORT_DIR
Inputs are read-only. A failed or missing cell remains visible and prevents
acceptance; a missing completion marker prevents any performance analysis.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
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
PROTOCOL = ROOT / 'docs/tft_ablation_20261108/protocol.json'
KEYS = ['variant', 'window', 'cost_multiplier']
ARMS = ['tft_original', 'tft_rank_cost', 'tft_rank_cost_state']
PAIRS = [('B-A', ARMS[1], ARMS[0]), ('C-B', ARMS[2], ARMS[1]), ('C-A', ARMS[2], ARMS[0])]
ALIASES = {
    'variant': ('variant', 'arm'), 'window': ('window', 'fold'),
    'cost_multiplier': ('cost_multiplier', 'cost_mult'),
    'status': ('status',), 'error': ('error',),
    'total_return': ('total_return',), 'sharpe_ratio': ('sharpe_ratio', 'sharpe'),
    'max_drawdown': ('max_drawdown', 'mdd'), 'final_equity': ('final_equity',),
    'price_pnl': ('price_pnl',), 'funding_pnl': ('funding_pnl',),
    'trading_cost': ('trading_cost',), 'traded_notional': ('traded_notional',),
    'turnover': ('turnover',), 'volatility': ('volatility', 'realized_volatility'),
    'mean_gross': ('mean_gross', 'avg_gross'), 'mean_net': ('mean_net',),
    'mean_abs_net': ('mean_abs_net',), 'max_gross': ('max_gross',),
    'max_abs_net': ('max_abs_net',), 'max_abs_coin': ('max_abs_coin',),
    'max_execution_gross': ('max_execution_gross',),
    'max_execution_abs_net': ('max_execution_abs_net',),
    'max_execution_abs_coin': ('max_execution_abs_coin',),
    'max_ex_ante_vol': ('max_ex_ante_vol', 'max_ex_ante_volatility'),
}
METRICS = [k for k in ALIASES if k not in KEYS + ['status', 'error']]
REQUIRED = ['total_return', 'sharpe_ratio', 'max_drawdown', 'final_equity', 'price_pnl',
            'funding_pnl', 'trading_cost', 'traded_notional', 'turnover', 'volatility',
            'mean_gross', 'mean_net', 'mean_abs_net', 'max_gross', 'max_abs_net', 'max_abs_coin',
            'max_execution_gross', 'max_execution_abs_net', 'max_execution_abs_coin', 'max_ex_ante_vol']
DELTA_METRICS = ['total_return', 'sharpe_ratio', 'max_drawdown', 'price_pnl', 'funding_pnl',
                 'trading_cost', 'turnover', 'volatility', 'mean_gross', 'mean_net', 'mean_abs_net',
                 'max_gross', 'max_abs_net', 'max_ex_ante_vol']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(df):
    rename = {}
    for name, aliases in ALIASES.items():
        found = [key for key in aliases if key in df.columns]
        if len(found) > 1:
            raise ValueError(f'ambiguous aliases for {name}: {found}')
        if found:
            rename[found[0]] = name
    df = df.rename(columns=rename).copy()
    missing = [key for key in KEYS if key not in df]
    if missing:
        raise ValueError(f'missing identifiers: {missing}')
    for name in ALIASES:
        if name not in df:
            df[name] = np.nan
    df['cost_multiplier'] = pd.to_numeric(df.cost_multiplier, errors='coerce')
    for name in METRICS:
        df[name] = pd.to_numeric(df[name], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError('null or duplicate identifiers')
    return df


def ledger_path(folder, name):
    compressed = folder / f'{name}.csv.gz'
    plain = folder / f'{name}.csv'
    if compressed.is_file() and plain.is_file():
        raise ValueError(f'ambiguous compressed and uncompressed ledger: {folder}/{name}')
    return compressed if compressed.is_file() else plain if plain.is_file() else None


def summarize_ledger(folder, initial, symbols):
    """Recompute aggregate metrics from supplied records, preserving absent values."""
    derived, issues, sources = {}, [], []
    contents = {}
    for name in ('equity', 'positions', 'trades', 'funding', 'decisions'):
        path = ledger_path(folder, name)
        if path is None:
            issues.append(f'missing_{name}_ledger')
            continue
        sources.append(path)
        try:
            contents[name] = pd.read_csv(path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, EOFError, ValueError) as exc:
            issues.append(f'invalid_{name}_ledger:{type(exc).__name__}')
    eq = contents.get('equity')
    if eq is not None:
        if 'equity' not in eq or not len(eq):
            issues.append('invalid_equity_values')
        else:
            values = pd.to_numeric(eq.equity, errors='coerce').to_numpy(float)
            if np.isfinite(values).all() and np.all(values > 0):
                v = np.r_[initial, values]
                returns = v[1:] / v[:-1] - 1
                vol = returns.std(ddof=1) if len(returns) > 1 else np.nan
                derived.update(final_equity=values[-1], total_return=values[-1] / initial - 1,
                               max_drawdown=float((v / np.maximum.accumulate(v) - 1).min()),
                               volatility=vol * np.sqrt(365 * 6),
                               sharpe_ratio=returns.mean() / vol * np.sqrt(365 * 6) if vol > 0 else 0.)
            else:
                issues.append('invalid_equity_values')
    trades = contents.get('trades')
    if trades is not None:
        if {'value', 'cost'} <= set(trades):
            value = pd.to_numeric(trades['value'], errors='coerce')
            cost = pd.to_numeric(trades.cost, errors='coerce')
            if value.notna().all() and cost.notna().all() and (value >= 0).all() and (cost >= 0).all():
                derived.update(traded_notional=float(value.sum()), trading_cost=float(cost.sum()),
                               turnover=float(value.sum() / initial))
            else:
                issues.append('invalid_trade_values')
        else:
            issues.append('missing_trade_columns')
    funding = contents.get('funding')
    if funding is not None:
        if 'pnl' in funding:
            pnl = pd.to_numeric(funding.pnl, errors='coerce')
            if pnl.notna().all():
                derived['funding_pnl'] = float(pnl.sum())
            else:
                issues.append('invalid_funding_values')
        else:
            issues.append('missing_funding_pnl')
    pos = contents.get('positions')
    if pos is not None:
        if {'leverage', 'net_exposure', 'price_pnl'} <= set(pos) and len(pos):
            gross = pd.to_numeric(pos.leverage, errors='coerce')
            net = pd.to_numeric(pos.net_exposure, errors='coerce')
            price = pd.to_numeric(pos.price_pnl, errors='coerce')
            if gross.notna().all() and net.notna().all() and price.notna().all():
                derived.update(mean_gross=float(gross.mean()), max_gross=float(gross.max()),
                               mean_net=float(net.mean()), mean_abs_net=float(net.abs().mean()),
                               max_abs_net=float(net.abs().max()), price_pnl=float(price.iloc[-1]))
            else:
                issues.append('invalid_positions_values')
            if symbols and all(s in pos for s in symbols):
                weights = pos[symbols].apply(pd.to_numeric, errors='coerce')
                if weights.notna().all().all():
                    derived['max_abs_coin'] = float(weights.abs().to_numpy().max())
                    if not np.allclose(weights.abs().sum(axis=1), gross, rtol=0, atol=1e-8) or not np.allclose(weights.sum(axis=1), net, rtol=0, atol=1e-8):
                        issues.append('positions_weight_exposure_mismatch')
        else:
            issues.append('missing_positions_columns')
    decisions = contents.get('decisions')
    if decisions is not None:
        if 'ex_ante_vol' in decisions and len(decisions):
            risk = pd.to_numeric(decisions.ex_ante_vol, errors='coerce')
            if risk.notna().all():
                derived['max_ex_ante_vol'] = float(risk.max())
            else:
                issues.append('invalid_ex_ante_values')
        else:
            issues.append('missing_ex_ante_values')
        for col, target in [('gross', 'max_execution_gross'), ('net', 'max_execution_abs_net')]:
            if col in decisions and len(decisions):
                values = pd.to_numeric(decisions[col], errors='coerce')
                if values.notna().all():
                    derived[target] = float(values.abs().max())
        columns = ['w_' + s for s in symbols]
        if columns and all(c in decisions for c in columns) and len(decisions):
            weights = decisions[columns].apply(pd.to_numeric, errors='coerce')
            if weights.notna().all().all():
                derived['max_execution_abs_coin'] = float(weights.abs().to_numpy().max())
                if {'gross', 'net'} <= set(decisions):
                    gross = pd.to_numeric(decisions.gross, errors='coerce')
                    net = pd.to_numeric(decisions.net, errors='coerce')
                    if not np.allclose(weights.abs().sum(axis=1), gross, rtol=0, atol=1e-8) or not np.allclose(weights.sum(axis=1), net, rtol=0, atol=1e-8):
                        issues.append('decision_weight_exposure_mismatch')
    return derived, issues, sources


def enrich(df, run, protocol):
    issues_by_key, sources = {}, []
    initial = float(protocol['execution']['initial_capital'])
    symbols = protocol['trading_symbols']
    for idx, row in df.iterrows():
        key = (row.variant, row.window, row.cost_multiplier)
        if pd.notna(row.status) and str(row.status).strip().lower() not in {'ok', 'success', 'complete', 'completed'}:
            continue
        folder = run / 'evaluation' / 'runs' / f'{row.window}__cost{int(row.cost_multiplier)}__{row.variant}'
        derived, issues, used = summarize_ledger(folder, initial, symbols)
        sources += used
        receipt = folder / 'metrics.json'
        if receipt.is_file():
            sources.append(receipt)
            try:
                metric_receipt = json.loads(receipt.read_text(encoding='utf-8'))
                for name in METRICS:
                    if name in metric_receipt and pd.notna(df.at[idx, name]):
                        value = float(metric_receipt[name])
                        if not np.isfinite(value) or not np.isclose(value, df.at[idx, name], rtol=0, atol=1e-6):
                            issues.append('metrics_json_mismatch:' + name)
            except (ValueError, TypeError, json.JSONDecodeError):
                issues.append('invalid_metrics_json')
        else:
            issues.append('missing_metrics_json')
        for name, value in derived.items():
            if pd.isna(df.at[idx, name]):
                df.at[idx, name] = value
            elif not np.isclose(float(df.at[idx, name]), value, rtol=0, atol=1e-6):
                issues.append('ledger_mismatch:' + name)
        issues_by_key[key] = issues
    return df, issues_by_key, sources


def matrix(df, protocol, ledger_issues=None):
    if protocol['arms'] != ARMS or len(protocol['windows']) != 3 or sorted(protocol['execution']['cost_multipliers']) != [1, 2]:
        raise ValueError('protocol does not contain the declared fixed 3 × 3 × 2 design')
    idx = pd.MultiIndex.from_product([ARMS, [w[0] for w in protocol['windows']], [1, 2]], names=KEYS)
    extra = pd.MultiIndex.from_frame(df[KEYS]).difference(idx)
    if len(extra):
        raise ValueError(f'unexpected cells: {list(extra)}')
    result = df.assign(_present=True).set_index(KEYS).reindex(idx).reset_index()
    initial = float(protocol['execution']['initial_capital'])
    out = []
    for _, row in result.iterrows():
        issues = []
        if pd.isna(row['_present']):
            issues.append('missing_row')
        else:
            if pd.notna(row.status) and str(row.status).strip().lower() not in {'ok', 'success', 'complete', 'completed'}:
                issues.append('runner_status:' + str(row.status))
            missing = [name for name in REQUIRED if pd.isna(row[name])]
            if missing:
                issues.append('missing_metrics:' + ','.join(missing))
            if pd.notna(row.trading_cost) and row.trading_cost < 0:
                issues.append('negative_cost')
            if pd.notna(row.max_drawdown) and row.max_drawdown > 1e-10:
                issues.append('unrecognized_drawdown_sign')
            vals = [row[name] for name in ('final_equity', 'price_pnl', 'funding_pnl', 'trading_cost')]
            if all(pd.notna(x) for x in vals):
                if not np.isclose(vals[0], initial + vals[1] + vals[2] - vals[3], rtol=0, atol=1e-6):
                    issues.append('ledger_identity_mismatch')
                if pd.notna(row.total_return) and not np.isclose(row.total_return, vals[0] / initial - 1, rtol=0, atol=1e-8):
                    issues.append('return_equity_mismatch')
            issues += (ledger_issues or {}).get((row.variant, row.window, row.cost_multiplier), [])
        out.append('; '.join(issues))
    result['report_issues'] = out
    result['report_status'] = np.where(result.report_issues.eq(''), 'ok', 'incomplete_or_failed')
    risk_cols = ['max_execution_gross', 'max_execution_abs_net', 'max_execution_abs_coin', 'max_ex_ante_vol']
    limits = [protocol['execution']['max_gross'], protocol['execution']['max_net'], protocol['execution']['max_coin'], protocol['execution']['target_vol']]
    measured = result[risk_cols].notna().all(axis=1)
    breached = (result[risk_cols] > np.asarray(limits) + 1e-9).any(axis=1)
    result['execution_constraint_status'] = np.where(~measured, 'unavailable', np.where(breached, 'breach', 'pass'))
    result['absolute_profit'] = [bool(row.total_return > 0) if row.report_status == 'ok' else None for row in result.itertuples()]
    return result.drop(columns='_present')


def pairwise(frame, protocol):
    lookup = frame.set_index(KEYS)
    rows = []
    for label, a, b in PAIRS:
        for window, _, _ in protocol['windows']:
            for cost in [1, 2]:
                x, y = lookup.loc[(a, window, cost)], lookup.loc[(b, window, cost)]
                valid = x.report_status == 'ok' and y.report_status == 'ok'
                row = dict(pair=label, arm=a, reference=b, window=window, cost_multiplier=cost,
                           pair_valid=valid, arm_absolute_profit=x.absolute_profit,
                           reference_absolute_profit=y.absolute_profit)
                for metric in DELTA_METRICS:
                    row['delta_' + metric] = float(x[metric] - y[metric]) if valid else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def fmt(v, typ):
    if pd.isna(v):
        return '—'
    if typ == 'pct':
        return f'{100*v:.2f}%'
    if typ == 'pp':
        return f'{100*v:+.2f} pp'
    if typ == 'money':
        return f'{v:,.0f}'
    return f'{v:.3f}'


def table(ax, data, labels, bbox, widths):
    obj = ax.table(cellText=data, colLabels=labels, cellLoc='center', bbox=bbox, colWidths=widths)
    obj.auto_set_font_size(False)
    obj.set_fontsize(8)
    for (row, col), cell in obj.get_celld().items():
        if row == 0:
            cell.set_facecolor('#d4e2ef')
            cell.set_text_props(weight='bold')
        elif col == 1 and data[row - 1][col] != 'OK':
            cell.set_facecolor('#ffe5c7')


def render_page(frame, pairs, window, start, end, cost, protocol, output, pdf, incomplete):
    fig, ax = plt.subplots(figsize=(16.54, 11.69))
    ax.set_axis_off()
    fig.suptitle(f'TFT ablation | {window} | transaction cost ×{cost}', fontsize=16, y=.97)
    ax.text(0, .96, f'UTC {start} inclusive to {end} exclusive | initial 10,000 USDT | '
            + ('INCOMPLETE: see issues.csv and report_summary.json' if incomplete else 'DATA COMPLETE'), transform=ax.transAxes, fontsize=10, va='top')
    rows = frame[(frame.window == window) & (frame.cost_multiplier == cost)]
    abs_cols = [('total_return','Net return','pct'), ('sharpe_ratio','Sharpe','n'),
                ('max_drawdown','Max DD','pct'), ('price_pnl','Price PnL','money'),
                ('funding_pnl','Funding','money'), ('trading_cost','Cost','money'), ('turnover','Turnover','n')]
    display = [[f'{chr(65+i)}: {row.variant}', 'OK' if row.report_status == 'ok' else 'INCOMPLETE'] +
               [fmt(row[c], t) for c, _, t in abs_cols] for i, (_, row) in enumerate(rows.iterrows())]
    table(ax, display, ['Arm','Status'] + [v[1] for v in abs_cols], [.0,.68,1,.19], [.23,.09]+[.68/len(abs_cols)]*len(abs_cols))
    risk_cols = [('volatility','Realized vol','pct'), ('mean_gross','Mean gross','n'), ('mean_net','Mean net','n'),
                 ('mean_abs_net','Mean |net|','n'), ('max_gross','Max gross','n'),
                 ('max_abs_net','Max |net|','n'), ('max_ex_ante_vol','Max ex-ante','pct')]
    display = [[chr(65+i), ('INCOMPLETE' if row.report_status != 'ok' else 'BREACH' if row.execution_constraint_status == 'breach' else 'OK' if row.execution_constraint_status == 'pass' else 'UNCHECKED')] +
               [fmt(row[c], t) for c, _, t in risk_cols] for i, (_, row) in enumerate(rows.iterrows())]
    table(ax, display, ['Arm','Status'] + [v[1] for v in risk_cols], [.0,.46,1,.19], [.12,.10]+[.78/len(risk_cols)]*len(risk_cols))
    compared = pairs[(pairs.window == window) & (pairs.cost_multiplier == cost)]
    delta_cols = [('total_return','Δ return','pp'), ('sharpe_ratio','Δ Sharpe','n'),
                  ('max_drawdown','Δ max DD','pp'), ('funding_pnl','Δ funding','money'),
                  ('trading_cost','Δ cost','money'), ('turnover','Δ turnover','n'), ('volatility','Δ vol','pp')]
    display = [[r['pair'], 'OK' if r.pair_valid else 'INCOMPLETE'] +
               [fmt(r['delta_'+c], t) for c, _, t in delta_cols] for _, r in compared.iterrows()]
    table(ax, display, ['Pair','Status'] + [v[1] for v in delta_cols], [.0,.24,1,.19], [.12,.10]+[.78/len(delta_cols)]*len(delta_cols))
    foot = ('Source: comparison.csv and per-arm run ledgers; exact filenames and SHA-256 in report_summary.json.\n'
            'A=original TFT; B=rank + cost; C=rank + cost + state. Differences are left minus right, not relative percent.\n'
            'All models train in the same 60-symbol context; replay trades 16. Seeds are aggregated; no per-seed replay is assumed.\n'
            'Protocol: MPS training/validation, best state and predictions on CPU; no CPU/GPU performance selection.\n'
            'Training cost: differentiable gross-1 proxy; formal replay: institutional 5% ex-ante risk, next open, funding open-price proxy.\n'
            'History was previously inspected (not pristine OOS); 2024 H1, 2025 Jan and full-2025 previews were viewed.\n'
            'No retuning was reported after previews; seeds share one market. Older cached runs have different seeds/batching.\n'
            'Turnover = total traded notional / initial capital, not annualized; exposure is actual recorded bar-close weight. '
            'Risk status checks post-trade caps; ex-ante vol is an estimate, not guaranteed realized vol.')
    ax.text(0, .205, foot, transform=ax.transAxes, fontsize=8.3, va='top', linespacing=1.4)
    fig.savefig(output, dpi=100, bbox_inches='tight')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def verify_completion(run):
    marker = run / 'COMPLETE.json'
    if not marker.is_file():
        raise ValueError('formal COMPLETE.json is required before performance analysis')
    try:
        complete = json.loads(marker.read_text(encoding='utf-8'))
        manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        core = {k: manifest[k] for k in ('experiment', 'mode', 'inputs')}
        if (complete.get('mode') != 'formal' or manifest.get('mode') != 'formal' or
                complete.get('jobs') != 54 or complete.get('replays') != 18 or
                complete.get('manifest_identity') != manifest.get('identity') or
                stable_hash(core) != manifest.get('identity')):
            raise ValueError('completion/manifest is not the fixed formal 54-job, 18-replay run')
        artifacts = run / 'evaluation' / 'artifacts.json'
        if not artifacts.is_file() or sha(artifacts) != complete.get('evaluation_artifacts_sha256'):
            raise ValueError('evaluation artifacts manifest mismatch')
        files = json.loads(artifacts.read_text(encoding='utf-8'))
        if not isinstance(files, dict) or not files:
            raise ValueError('evaluation artifacts manifest is empty')
        for name, digest in files.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('unsafe artifact path in manifest')
            path = run / 'evaluation' / relative
            if not path.is_file() or sha(path) != digest:
                raise ValueError(f'evaluation artifact hash mismatch: {name}')
        for name in ('comparison.csv', 'summary.json'):
            root_copy = run / name
            if name not in files or not root_copy.is_file() or sha(root_copy) != files[name]:
                raise ValueError(f'root {name} missing or inconsistent with evaluation artifacts')
        return complete, manifest, artifacts, files
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid completion metadata: {exc}') from exc


def audit_seed_receipts(run, protocol, manifest):
    """Check actual job artifacts; no seed-level PnL can be inferred here."""
    records, errors, sources = [], [], []
    for variant in protocol['arms']:
        for refit in protocol['refits']:
            for seed in protocol['seeds']:
                folder = run / 'jobs' / variant / refit / f'seed_{seed}'
                item = dict(variant=variant, refit=refit, seed=seed, status='failed',
                            epochs=None, seconds=None, prediction_rows=None, finite_fraction=None, error='')
                try:
                    jobfile = folder / 'job.json'
                    job = json.loads(jobfile.read_text(encoding='utf-8'))
                    plan = job['plan']
                    if (plan.get('manifest_identity') != manifest['identity'] or plan.get('variant') != variant or
                            plan.get('refit') != refit or plan.get('seed') != seed):
                        raise ValueError('plan identity mismatch')
                    for name in ('scores.npy', 'state_dict.pt'):
                        path = folder / name
                        if sha(path) != job['files'][name]:
                            raise ValueError(f'artifact hash mismatch: {name}')
                        sources.append(path)
                    scores = np.load(folder / 'scores.npy', mmap_mode='r', allow_pickle=False)
                    expected = (len(plan['prediction_rows']), len(protocol['training_symbols']))
                    if scores.shape != expected or np.isinf(scores).any():
                        raise ValueError('prediction shape or finiteness invalid')
                    finite = np.isfinite(scores)
                    if not finite.any():
                        raise ValueError('no finite predictions')
                    epochs = int(job['epochs'])
                    if not 1 <= epochs <= int(plan['max_epochs']):
                        raise ValueError('invalid epoch count')
                    sources.append(jobfile)
                    item.update(status='ok', epochs=epochs, seconds=float(job['seconds']),
                                prediction_rows=expected[0], finite_fraction=float(finite.mean()))
                except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    item['error'] = str(exc)
                    errors.append(f'{variant}/{refit}/seed_{seed}: {exc}')
                records.append(item)
    return pd.DataFrame(records), errors, sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    run, out = args.run_dir.resolve(), args.out.resolve()
    if run == (ROOT / 'local_runs/tft_ablation_20261108_01').resolve():
        parser.error('Prior interrupted CPU run 01 is outside this report; await formal 02 completion')
    try:
        complete, manifest_data, artifacts, artifact_hashes = verify_completion(run)
    except ValueError as exc:
        parser.error(str(exc))
    if out == run or out in (ROOT, ROOT / 'scripts') or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error('Output must be a distinct, new or empty directory')
    comp = run / 'comparison.csv'
    frozen = run / 'frozen_source/docs/tft_ablation_20261108/protocol.json'
    manifest = run / 'manifest.json'
    source_summary = run / 'summary.json'
    if not comp.is_file() or not frozen.is_file():
        parser.error('Missing comparison.csv or frozen protocol')
    try:
        protocol = json.loads(frozen.read_text(encoding='utf-8'))
        if protocol.get('training_device') != 'mps' or protocol.get('prediction_device') != 'cpu':
            raise ValueError('frozen protocol must specify MPS training and CPU prediction')
        entry = manifest_data['inputs']['docs/tft_ablation_20261108/protocol.json']
        if entry.get('sha256') != sha(frozen):
            raise ValueError('frozen protocol hash mismatch')
        if len(protocol['training_symbols']) != 60 or len(protocol['trading_symbols']) != 16 or len(protocol['refits']) != 6 or protocol['seeds'] != [0, 1, 2]:
            raise ValueError('protocol universe, refits or seeds do not match fixed design')
        df, ledger_issues, detail_sources = enrich(normalize(pd.read_csv(comp)), run, protocol)
        for path in detail_sources:
            relative = path.relative_to(run / 'evaluation').as_posix()
            if relative not in artifact_hashes:
                raise ValueError(f'ledger not included in evaluation artifact manifest: {relative}')
        result = matrix(df, protocol, ledger_issues)
        deltas = pairwise(result, protocol)
        receipts, receipt_errors, receipt_sources = audit_seed_receipts(run, protocol, manifest_data)
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / 'all_18.csv', index=False)
    deltas.to_csv(out / 'paired_deltas.csv', index=False)
    receipts.to_csv(out / 'seed_receipts.csv', index=False)
    risk_rows = []
    for arm in ARMS:
        for cost in [1, 2]:
            subset = result[(result.variant == arm) & (result.cost_multiplier == cost)]
            valid = len(subset) == 3 and subset.report_status.eq('ok').all()
            risk_rows.append(dict(variant=arm, cost_multiplier=cost, all_windows_valid=valid,
                                  worst_window_drawdown=float(subset.max_drawdown.min()) if valid else np.nan,
                                  lowest_window_sharpe=float(subset.sharpe_ratio.min()) if valid else np.nan,
                                  lowest_window_net_return=float(subset.total_return.min()) if valid else np.nan))
    pd.DataFrame(risk_rows).to_csv(out / 'window_risk_summary.csv', index=False)
    issues = result[result.report_status != 'ok'][KEYS + ['report_issues', 'error']]
    issues.to_csv(out / 'issues.csv', index=False)
    source_files = [comp, frozen, run / 'COMPLETE.json', artifacts] + detail_sources + receipt_sources
    source_files += [p for p in (manifest, source_summary) if p.is_file()]
    meta = dict(created_utc=datetime.now(timezone.utc).isoformat(), input_directory=str(run),
                status='complete' if issues.empty and not receipt_errors else 'incomplete', row_count=len(result),
                valid_count=int((result.report_status == 'ok').sum()), incomplete_count=len(issues),
                pair_count=len(deltas), receipt_count=len(receipts), receipt_valid_count=int((receipts.status == 'ok').sum()),
                receipt_errors=receipt_errors,
                execution_constraint_breaches=int((result.execution_constraint_status == 'breach').sum()),
                execution_constraint_unavailable=int((result.execution_constraint_status == 'unavailable').sum()), source_hashes={str(p): sha(p) for p in source_files},
                protocol_provenance='frozen protocol hash verified against run manifest; original pre-result timing not independently proven here',
                device_declaration={'training_and_validation': 'mps', 'prediction': 'cpu',
                                    'evidence': 'frozen protocol; training receipts do not independently attest actual devices',
                                    'selection': 'no CPU/GPU performance selection'},
                previews_disclosure='User viewed 2024 H1, 2025 January and full calendar 2025 interim previews; coordinator reports no post-preview changes to the frozen model, objective, input or training rules.',
                seed_stability='Three seed scores are aggregated; per-seed net-return stability cannot be inferred from the aggregated replay. No per-seed backtests ingested.',
                constraints='5% is the ex-ante risk target at execution, not a realized-volatility guarantee; exposure samples are recorded bar-close weights.',
                limitations=['60-symbol model context, 16 traded symbols', 'three seeds share the same market and are not independent market samples',
                    'gross-one differentiable turnover-cost proxy differs from 5% institutional replay',
                    'all history previously inspected, not pristine out of sample',
                    'older cached experiment has different training seeds and batching; no direct splicing'])
    (out / 'report_summary.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PdfPages(out / 'comparison.pdf') as pdf:
        for window, start, end in protocol['windows']:
            for cost in [1, 2]:
                render_page(result, deltas, window, start, end, cost, protocol,
                            out / f'{window}_cost{cost}.png', pdf, not issues.empty or bool(receipt_errors))
    print(f'Report: {out} | valid {len(result)-len(issues)}/18')
    return 0 if issues.empty and not receipt_errors else 2


if __name__ == '__main__':
    sys.exit(main())
