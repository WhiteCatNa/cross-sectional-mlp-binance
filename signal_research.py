"""Causal local-factor screening on the corrected MLP execution engine.

P2 (2026-11-15): this screening path is NOT the institutional replay.
``backtest.Backtester`` applies a fixed 3% single-coin stop loss (``config.STOP_LOSS_PCT``) and has
no ``eligible`` / ``min_dqv`` mask, while ``institutional_execution.replay`` has neither.  Every
metric dict returned by :func:`evaluate` therefore carries ``engine_provenance`` and
``comparable_to_institutional_replay = False``; do not put its Sharpe next to 1.673 / 2.504.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import config
from backtest import Backtester
from data_loader import load_all_data, align_dataframes, calculate_returns
from features import build_feature_matrix
from universe import DynamicMarket
from xs_features import FEATURES, raw_features

FACTORS = [f for f in FEATURES if f != 'age']  # constant in this fixed 16-symbol universe
POLICY = dict(retain_rank=8, no_trade_band=.005, liquidate_at_end=True, decision_hour=0,
              enable_stop_loss=False)  # P2: align with institutional_execution.replay (no stop loss)

ENGINE_PROVENANCE = {
    'engine': 'backtest.Backtester',
    'stop_loss_pct': None,
    'eligibility_mask': False,
    'execution_delay_hours': 4,
    'reference_engine': 'institutional_execution.replay',
    'comparable_to_institutional_replay': False,
    'reason': ('no stop loss since 2026-11-15 (P2), but still no eligible/min_dqv mask and a '
               'different sizing path; its Sharpe is not comparable to the frozen 1.673/2.504 ledgers'),
}


def annotate_engine(metrics, eligibility_mask=False):
    """Attach provenance so a screening Sharpe cannot be mistaken for a protocol-ledger Sharpe."""
    out = dict(metrics)
    prov = dict(ENGINE_PROVENANCE)
    prov['eligibility_mask'] = bool(eligibility_mask)
    if eligibility_mask:
        prov['reason'] = ('no stop loss and the eligible/min_dqv mask is applied; sizing and rebalance '
                          'schedule still differ from the institutional replay, so the Sharpe is not identical')
    out['engine_provenance'] = prov
    out['comparable_to_institutional_replay'] = False
    return out


def rank_scores(frame):
    """Contemporaneous rank in [-1,1]; never backfill missing observations."""
    n = frame.notna().sum(axis=1)
    score = 2 * frame.rank(axis=1).sub(1).div(n.sub(1), axis=0) - 1
    return score.where(frame.notna()).where(n.ge(8), axis=0)


def blend_scores(mlp, factor):
    """Fixed 50:50 cross-sectional ranks, only where both are observed."""
    a = rank_scores(mlp)
    b = rank_scores(factor.reindex(index=a.index, columns=a.columns))
    return (a + b) / 2


def apply_eligibility(scores, market, min_dqv=50e6):
    """Blank cells the frozen execution engine would never trade (not eligible or too thin).

    P2 follow-up: opt-in. Callers that pass a market to evaluate() get the same
    eligible/min_dqv universe the institutional replay uses; default callers are unchanged.
    """
    out = scores.copy()
    cols = [c for c in out.columns if c in list(market.symbols)]
    if not cols:
        return out
    for t in out.index:
        if t not in market.index:
            continue
        eligible = pd.Series(np.asarray(market.eligible(t), dtype=bool), index=list(market.symbols))
        dqv = pd.Series(np.asarray(market.daily_quote_volume(t), dtype=float), index=list(market.symbols))
        keep = (eligible & (dqv >= min_dqv)).reindex(cols).fillna(False).to_numpy()
        out.loc[t, cols] = out.loc[t, cols].where(keep)
    return out


def load_inputs(end_exclusive, data_dir=None):
    end = pd.Timestamp(end_exclusive)
    if data_dir is None:
        raw = load_all_data()
        data_dir = config.DATA_DIR
    else:
        # Explicit per-file paths, avoiding changing shared config defaults.
        from data_loader import load_klines, load_funding_rate
        raw = {}
        for s in config.SYMBOLS:
            bars = load_klines(s, Path(data_dir))
            funding = load_funding_rate(s, Path(data_dir))
            if bars.empty or funding.empty:
                raise ValueError(f'{s}: missing input')
            bars = bars.join(funding, how='left')
            bars['funding_rate'] = bars.funding_rate.ffill()
            bars['funding_settle'] = bars.funding_settle.fillna(0)
            bars.attrs['funding_events'] = funding.attrs['funding_events']
            raw[s] = bars
    data = align_dataframes({s: f.loc[f.index < end].copy() for s, f in raw.items()})
    data = build_feature_matrix(calculate_returns(data))
    market = DynamicMarket(list(data), data_dir=Path(data_dir), end=str(end-pd.Timedelta(hours=4)),
                           extras=True, extras_lag_days=2)
    bars = np.flatnonzero(market.index.hour == 0)
    factors = raw_features(market, bars)
    return data, {f: rank_scores(factors[f]) for f in FACTORS}


def evaluate(data, scores, start, end_exclusive, cost_multiplier=1, save_prefix=None, market=None):
    start, end = pd.Timestamp(start), pd.Timestamp(end_exclusive)
    if market is not None:
        scores = apply_eligibility(scores, market)
    index = next(iter(data.values())).index
    cutoff = index[index < start][-1]
    book = {s: df.loc[(df.index >= cutoff) & (df.index < end)].copy() for s, df in data.items()}
    prediction_frame = scores.reindex(index=next(iter(book.values())).index, columns=list(book))
    # At a decision with no usable signal, explicitly exit instead of letting
    # Backtester silently carry stale holdings. Coverage still uses raw scores.
    missing_all = prediction_frame.notna().sum(axis=1).eq(0)
    prediction_frame.loc[missing_all] = 0.0
    predictions = {s: prediction_frame[s] for s in book}
    # The input has already had its historical warm-up; restore config after run.
    old = config.LOOKBACK_BARS
    try:
        config.LOOKBACK_BARS = 0
        result = Backtester(trading_fee=config.TRADING_FEE*cost_multiplier,
                            slippage=config.SLIPPAGE*cost_multiplier, **POLICY).run(book,predictions,start=cutoff)
    finally:
        config.LOOKBACK_BARS = old
    m = dict(result.metrics)
    assert np.isfinite(list(m.values())).all()
    assert abs(m['final_equity'] - (10000+m['price_pnl']+m['funding_pnl']-m['trading_cost'])) < 1e-6
    positions = result.positions_history
    trades = pd.DataFrame(result.trades)
    decision_scores = scores.loc[(scores.index >= start) & (scores.index < end)]
    decision_scores = decision_scores.loc[decision_scores.index.hour == 0]
    m.update(mean_gross=float(positions.leverage.mean()),
             mean_abs_net=float(positions.net_exposure.abs().mean()),
             traded_notional=float(trades.value.sum()) if len(trades) else 0,
             coverage=float(decision_scores.notna().sum(axis=1).ge(8).mean()),
             active_days=int(decision_scores.notna().sum(axis=1).ge(8).sum()),
             evaluation_bars=len(result.equity_curve))
    if save_prefix is not None:
        path=Path(save_prefix)
        result.equity_curve.to_csv(str(path)+'_equity.csv')
        trades.to_csv(str(path)+'_trades.csv',index=False)
        positions.to_csv(str(path)+'_positions.csv',index=False)
        result.funding_history.to_csv(str(path)+'_funding.csv',index=False)
    return annotate_engine(m, eligibility_mask=market is not None)


def select_training_candidate(rows):
    """Selection takes TRAINING rows only; validation cannot change the winner."""
    df=pd.DataFrame(rows)
    eligible=df[(df.cost_multiplier==1)&(df.coverage>=.9)&(df.active_days>=200)&(df.total_trades>0)]
    if eligible.empty:
        raise ValueError('No factor has sufficient training coverage')
    winner=eligible.sort_values(['sharpe_ratio','factor','sign'],ascending=[False,True,False]).iloc[0]
    return {'factor':str(winner.factor),'sign':int(winner.sign),
            'training_sharpe':float(winner.sharpe_ratio),'training_return':float(winner.total_return)}


def passes_gate(training, validation):
    """Fixed exploratory gate, not a significance claim after multiple trials."""
    return (all(r['total_return']>0 and r['coverage']>=.9 for r in training+validation)
            and all(r['sharpe_ratio']>=.5 for r in training+validation if r['cost_multiplier']==1))
