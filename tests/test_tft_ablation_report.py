"""Synthetic interface tests, never real TFT ablation results."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT_SCRIPT = ROOT / 'scripts/report_tft_ablation.py'
if not REPORT_SCRIPT.is_file():
    pytest.skip('scripts/report_tft_ablation.py is not present in checkout', allow_module_level=True)
spec = importlib.util.spec_from_file_location('tft_ablation_report', REPORT_SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
protocol = json.loads(report.PROTOCOL.read_text())


def row(variant, ret=.01):
    return dict(variant=variant, window='2024', cost_multiplier=1, status='ok',
                total_return=ret, final_equity=10000 * (1 + ret),
                price_pnl=10000 * ret, funding_pnl=0., trading_cost=0., traded_notional=0.,
                turnover=0., sharpe_ratio=1., max_drawdown=-.03, volatility=.05,
                mean_gross=.3, mean_net=.01, mean_abs_net=.03, max_gross=.5,
                max_abs_net=.06, max_abs_coin=.1, max_execution_gross=.5,
                max_execution_abs_net=.06, max_execution_abs_coin=.1, max_ex_ante_vol=.05)


def test_pair_deltas_are_percentage_points_and_missing_cannot_be_profit():
    frame = report.normalize(pd.DataFrame([row(report.ARMS[0], .01), row(report.ARMS[1], .035), row(report.ARMS[2], -.02)]))
    all_rows = report.matrix(frame, protocol)
    pairs = report.pairwise(all_rows, protocol)
    p = pairs[(pairs.window == '2024') & (pairs.cost_multiplier == 1)].set_index('pair')
    assert len(all_rows) == 18 and len(pairs) == 18
    assert report.fmt(p.loc['B-A', 'delta_total_return'], 'pp') == '+2.50 pp'
    assert report.fmt(p.loc['C-B', 'delta_total_return'], 'pp') == '-5.50 pp'
    assert report.fmt(p.loc['C-A', 'delta_total_return'], 'pp') == '-3.00 pp'
    assert all_rows.report_issues.str.contains('missing_row').sum() == 15
    assert all_rows.loc[all_rows.report_status != 'ok', 'absolute_profit'].isna().all()
    assert pairs.loc[~pairs.pair_valid, 'delta_total_return'].isna().all()


def test_duplicates_extra_and_accounting_mismatch():
    one = pd.DataFrame([row(report.ARMS[0])])
    with pytest.raises(ValueError, match='duplicate'):
        report.normalize(pd.concat([one, one]))
    extra = one.copy()
    extra.loc[0, 'variant'] = 'extra'
    with pytest.raises(ValueError, match='unexpected'):
        report.matrix(report.normalize(extra), protocol)
    bad = one.copy()
    bad.loc[0, 'funding_pnl'] = 3
    result = report.matrix(report.normalize(bad), protocol)
    assert result.report_issues.str.contains('ledger_identity_mismatch').sum() == 1


def test_no_analysis_before_complete_marker(tmp_path):
    run, out = tmp_path / 'run', tmp_path / 'out'
    run.mkdir()
    result = subprocess.run([sys.executable, str(ROOT/'scripts/report_tft_ablation.py'), str(run), '--out', str(out)], capture_output=True, text=True)
    assert result.returncode == 2 and 'COMPLETE' in result.stderr and not out.exists()


def test_compressed_ledgers_and_missing_protection(tmp_path):
    p = tmp_path / 'ledger'
    p.mkdir()
    pd.DataFrame({'equity':[10000., 10100., 10100.]}).to_csv(p/'equity.csv.gz', index=False)
    pd.DataFrame({'leverage':[.3,.4,.2], 'net_exposure':[-.1, .2, 0], 'price_pnl':[0.,100.,100.]}).to_csv(p/'positions.csv.gz', index=False)
    pd.DataFrame({'value':[100.,200.], 'cost':[.1,.2]}).to_csv(p/'trades.csv.gz', index=False)
    pd.DataFrame({'pnl':[.4,-.1]}).to_csv(p/'funding.csv.gz', index=False)
    pd.DataFrame({'ex_ante_vol':[.04,.05], 'gross':[.3,.4], 'net':[-.1,.2]}).to_csv(p/'decisions.csv.gz', index=False)
    values, issues, used = report.summarize_ledger(p, 10000., [])
    assert not issues and len(used) == 5
    assert values['turnover'] == .03 and np.isclose(values['trading_cost'],.3)
    assert np.isclose(values['funding_pnl'], .3) and values['max_ex_ante_vol'] == .05
    (p/'decisions.csv.gz').unlink()
    _, issues, _ = report.summarize_ledger(p, 10000., [])
    assert 'missing_decisions_ledger' in issues


def test_synthetic_formal_layout_end_to_end(tmp_path):
    """Exercises only tiny fabricated ledgers and receipts in pytest's temp directory."""
    run, out = tmp_path/'formal', tmp_path/'report'
    evaluation = run/'evaluation'
    evaluation.mkdir(parents=True)
    frozen = run/'frozen_source/docs/tft_ablation_20261108/protocol.json'
    frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps(protocol))
    inputs = {'docs/tft_ablation_20261108/protocol.json': {'sha256': report.sha(frozen)}}
    core = {'experiment':protocol['experiment'], 'mode':'formal', 'inputs':inputs}
    identity = report.stable_hash(core)
    (run/'manifest.json').write_text(json.dumps({**core, 'identity':identity}))
    for arm in protocol['arms']:
        for refit in protocol['refits']:
            for seed in protocol['seeds']:
                dest=run/'jobs'/arm/refit/f'seed_{seed}'
                dest.mkdir(parents=True)
                np.save(dest/'scores.npy', np.ones((3, 60)))
                (dest/'state_dict.pt').write_bytes(b'synthetic checkpoint')
                job={'plan': {'manifest_identity':identity,'variant':arm,'refit':refit,'seed':seed,
                              'prediction_rows':[0,1,2], 'max_epochs':40},
                     'epochs':2, 'seconds':1.,
                     'files':{k:report.sha(dest/k) for k in ('scores.npy','state_dict.pt')}}
                (dest/'job.json').write_text(json.dumps(job))
    rows=[]
    for arm in protocol['arms']:
        for window,_,_ in protocol['windows']:
            for cost in [1,2]:
                dest=evaluation/'runs'/f'{window}__cost{cost}__{arm}'
                dest.mkdir(parents=True)
                pd.DataFrame({'equity':[10000.,10100.,10100.]}).to_csv(dest/'equity.csv.gz',index=False)
                pos={'leverage':[.3,.4,.2], 'net_exposure':[-.1,.2,0], 'price_pnl':[0.,100.,100.]}
                for symbol in protocol['trading_symbols']:pos[symbol]=[0.,0.,0.]
                pos['BTCUSDT']=[.1,.3,.1]; pos['ETHUSDT']=[-.2,-.1,-.1]
                pd.DataFrame(pos).to_csv(dest/'positions.csv.gz',index=False)
                pd.DataFrame({'value':[], 'cost':[]}).to_csv(dest/'trades.csv.gz',index=False)
                pd.DataFrame({'pnl':[]}).to_csv(dest/'funding.csv.gz',index=False)
                dec={'ex_ante_vol':[.04,.05], 'gross':[.3,.2], 'net':[-.1,0.]}
                for symbol in protocol['trading_symbols']:dec['w_'+symbol]=[0.,0.]
                dec['w_BTCUSDT']=[.1,.1]; dec['w_ETHUSDT']=[-.2,-.1]
                pd.DataFrame(dec).to_csv(dest/'decisions.csv.gz',index=False)
                data=dict(variant=arm,window=window,cost_multiplier=cost,status='ok',
                          total_return=.01,final_equity=10100.,price_pnl=100.,funding_pnl=0.,trading_cost=0.)
                (dest/'metrics.json').write_text(json.dumps(data))
                rows.append(data)
    pd.DataFrame(rows).to_csv(evaluation/'comparison.csv',index=False)
    (evaluation/'summary.json').write_text(json.dumps({'status':'complete','replays':18}))
    (run/'comparison.csv').write_bytes((evaluation/'comparison.csv').read_bytes())
    (run/'summary.json').write_bytes((evaluation/'summary.json').read_bytes())
    files={f.relative_to(evaluation).as_posix():report.sha(f) for f in evaluation.rglob('*') if f.is_file()}
    (evaluation/'artifacts.json').write_text(json.dumps(files))
    complete=dict(mode='formal', jobs=54, replays=18, manifest_identity=identity,
                  evaluation_artifacts_sha256=report.sha(evaluation/'artifacts.json'))
    (run/'COMPLETE.json').write_text(json.dumps(complete))
    result=subprocess.run([sys.executable,str(ROOT/'scripts/report_tft_ablation.py'),str(run),'--out',str(out)],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    meta=json.loads((out/'report_summary.json').read_text())
    assert meta['valid_count']==18 and meta['receipt_valid_count']==54
    assert len(list(out.glob('*.png')))==6
    assert sum(f.stat().st_size for f in out.iterdir()) < 20*1024**2
    assert len(pd.read_csv(out/'paired_deltas.csv'))==18
    (run/'comparison.csv').write_text('tampered')
    with pytest.raises(ValueError, match='root comparison.csv'):
        report.verify_completion(run)


def test_failed_arm_retained_but_never_forms_valid_pair():
    failed = row(report.ARMS[1], .035)
    failed.update(status='failed', error='synthetic interruption')
    df = report.normalize(pd.DataFrame([row(report.ARMS[0], .01), failed, row(report.ARMS[2], .02)]))
    all_rows = report.matrix(df, protocol)
    arm = all_rows[(all_rows.variant == report.ARMS[1]) & (all_rows.window == '2024') & (all_rows.cost_multiplier == 1)].iloc[0]
    assert arm['status'] == 'failed' and arm['error'] == 'synthetic interruption'
    assert pd.isna(arm.absolute_profit)
    pairs = report.pairwise(all_rows, protocol)
    same = pairs[(pairs.window == '2024') & (pairs.cost_multiplier == 1)].set_index('pair')
    assert not same.loc['B-A','pair_valid'] and not same.loc['C-B','pair_valid']
    assert same.loc['C-A','pair_valid']


def test_interrupted_cpu_run_01_rejected_before_any_read(tmp_path):
    with pytest.raises(SystemExit) as exc:
        report.main([str(ROOT / 'local_runs/tft_ablation_20261108_01'), '--out', str(tmp_path / 'out')])
    assert exc.value.code == 2
    assert not (tmp_path / 'out').exists()
