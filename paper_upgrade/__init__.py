"""Paper-grade statistical, cross-market, and theoretical validation suite.

Addresses the four key publication-tier gaps:
  1. Multiple-testing correction (PSR, DSR, White's Reality Check, Hansen's SPA, MCS).
  2. Cross-market external validity (10-year US cross-asset ETF panel, Binance Tier-1/Tier-2
     and TradFi perpetual stratification, plus controlled-SNR Monte Carlo validation).
  3. Multi-dimensional structural significance (Ledoit-Wolf HAC Sharpe test + paired block
     bootstrap on 1x/2x Sharpe, MDD reduction, Calmar, Sortino, turnover, and net bias).
  4. Formal theoretical propositions verified directly against empirical and simulated numbers.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'results' / 'paper_upgrade'
EXTERNAL_DATA_DIR = OUT_DIR / 'external_data'
DEFAULT_SEED = 20261121
