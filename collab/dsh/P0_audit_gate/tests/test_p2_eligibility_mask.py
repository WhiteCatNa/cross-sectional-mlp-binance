"""P2 follow-up: opt-in eligible/min_dqv masking for the screening engine."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


class StubMarket:
    def __init__(self):
        self.index = pd.DatetimeIndex(pd.date_range('2024-01-01', periods=3, freq='4h'))
        self.symbols = ['AAA', 'BBB', 'CCC']

    def eligible(self, t):
        return np.array([True, False, True])

    def daily_quote_volume(self, t):
        return np.array([1e8, 1e8, 1e6])  # CCC too thin


def test_mask_blanks_ineligible_and_thin_cells():
    import signal_research as sr

    idx = pd.DatetimeIndex(pd.date_range('2024-01-01', periods=3, freq='4h'))
    scores = pd.DataFrame(1.0, index=idx, columns=['AAA', 'BBB', 'CCC'])
    masked = sr.apply_eligibility(scores, StubMarket())
    assert masked.loc[idx[0], 'AAA'] == 1.0
    assert np.isnan(masked.loc[idx[0], 'BBB'])
    assert np.isnan(masked.loc[idx[0], 'CCC'])
    # untouched columns and rows outside the market index pass through
    extra = scores.copy(); extra['DDD'] = 2.0
    assert sr.apply_eligibility(extra, StubMarket()).loc[idx[0], 'DDD'] == 2.0


def test_provenance_reports_mask_flag():
    import signal_research as sr

    m0 = sr.annotate_engine({'sharpe_ratio': 1.0})
    m1 = sr.annotate_engine({'sharpe_ratio': 1.0}, eligibility_mask=True)
    assert m0['engine_provenance']['eligibility_mask'] is False
    assert m1['engine_provenance']['eligibility_mask'] is True
    assert 'mask is applied' in m1['engine_provenance']['reason']
    assert m1['comparable_to_institutional_replay'] is False
