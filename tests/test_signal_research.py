"""Causality and frozen-selection checks for local factor research."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from signal_research import rank_scores,blend_scores,select_training_candidate,passes_gate
from xs_features import raw_features


def test_rank_does_not_impute_missing_or_use_future():
    x=pd.DataFrame(np.tile(np.arange(10.),(5,1)))
    x.iloc[1,0]=np.nan
    a=rank_scores(x)
    assert np.isnan(a.iloc[1,0])
    x.iloc[3:]=999
    pd.testing.assert_frame_equal(a.iloc[:3],rank_scores(x).iloc[:3])
    assert a.iloc[0,0]==-1 and a.iloc[0,-1]==1


def test_blend_has_fixed_weights_and_requires_both_scores():
    a=pd.DataFrame([np.arange(10.)]);b=a.copy()
    b.iloc[0,0]=np.nan
    r=blend_scores(a,b)
    assert np.isnan(r.iloc[0,0])
    pd.testing.assert_frame_equal(r,(rank_scores(a)+rank_scores(b))/2)


def test_training_selection_ignores_doubled_cost_for_ranking_and_filters_coverage():
    rows=[dict(factor='a',sign=1,cost_multiplier=1,coverage=1.,active_days=365,total_trades=100,sharpe_ratio=.8,total_return=.1),
          dict(factor='b',sign=-1,cost_multiplier=1,coverage=1.,active_days=365,total_trades=100,sharpe_ratio=1.,total_return=.12),
          dict(factor='c',sign=1,cost_multiplier=1,coverage=.2,active_days=50,total_trades=100,sharpe_ratio=5.,total_return=1.)]
    assert select_training_candidate(rows)['factor']=='b'
    rows.append({**rows[0],'cost_multiplier':2,'sharpe_ratio':999})
    assert select_training_candidate(rows)['factor']=='b'


def test_gate_rejects_cost_fragile_candidate():
    ok=[dict(cost_multiplier=1,total_return=.1,coverage=1.,sharpe_ratio=.8),
        dict(cost_multiplier=2,total_return=.02,coverage=1.,sharpe_ratio=.2)]
    assert passes_gate(ok,ok)
    assert not passes_gate(ok,[ok[0],{**ok[1],'total_return':-.01}])


def test_all_existing_raw_features_are_causal_at_prefix():
    rng=np.random.default_rng(42);n=420*6;k=10
    close=np.exp(np.cumsum(rng.normal(0,.005,(n,k)),axis=0))*100
    m=SimpleNamespace(index=pd.date_range('2021-01-01',periods=n,freq='4h'),close=close,
       quote_vol=np.full((n,k),1e8),funding=np.full((n,k),.00001),first_idx=np.zeros(k),
       symbols=[str(i) for i in range(k)],N=k)
    bars=np.arange(0,n,6)
    before=raw_features(m,bars)
    cut=350*6
    m.close[cut:]*=4;m.funding[cut:]=.5;m.quote_vol[cut:]*=100
    after=raw_features(m,bars)
    for f in before:
        pd.testing.assert_frame_equal(before[f].iloc[:350],after[f].iloc[:350])


def test_unavailable_factor_exits_stale_positions(tmp_path,monkeypatch):
    import config
    from signal_research import evaluate
    symbols=[str(i) for i in range(10)]
    monkeypatch.setattr(config,'SYMBOLS',symbols)
    index=pd.date_range('2022-12-31 20:00',periods=25,freq='4h')
    data={s:pd.DataFrame({'open':100.,'close':100.,'volatility':.01,'funding_settle':0.},index=index)
          for s in symbols}
    scores=pd.DataFrame(np.nan,index=index,columns=symbols)
    scores.loc['2023-01-01 00:00']=np.arange(10.)
    evaluate(data,scores,'2023-01-01','2023-01-05',save_prefix=tmp_path/'check')
    trades=pd.read_csv(tmp_path/'check_trades.csv')
    assert pd.to_datetime(trades.timestamp).max()==pd.Timestamp('2023-01-02 04:00')
    assert trades.iloc[-1].reason=='rebalance'
    positions=pd.read_csv(tmp_path/'check_positions.csv')
    assert positions.iloc[-1].leverage==0


def test_cached_torch_prediction_dtype_roundtrip(tmp_path):
    original=pd.DataFrame(np.random.default_rng(7).normal(0,.001,(20,10)).astype(np.float32))
    path=tmp_path/'predictions.csv'
    original.to_csv(path)
    restored=pd.read_csv(path,index_col=0).astype(np.float32)
    np.testing.assert_array_equal(original.to_numpy(),restored.to_numpy())
