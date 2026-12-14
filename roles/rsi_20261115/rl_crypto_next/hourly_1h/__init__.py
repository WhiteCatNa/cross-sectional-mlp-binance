"""Strictly isolated 1-Hour (1h) Binance Perpetual Futures module for RL Crypto Next.

Provides:
- `data_1h.py`: Exact 1h Binance Vision dataset downloader, causal bundle builder (`HourlyMarketBundle`),
  double-purged 1h walk-forward splits, and canonical 1h OOS evaluator.
- `mode_a_hybrid.py`: Causal 4h->1h upsampling and 1h execution/risk hybrid overlays (Mode A1/A2/A3).
"""
from __future__ import annotations

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, NEXT_RUNS_DIR

HOURLY_CKPT_DIR = NEXT_CKPT_ROOT / 'hourly_1h'
HOURLY_RAW_CACHE_DIR = HOURLY_CKPT_DIR / 'raw_cache'
DEFAULT_1H_BUNDLE_PATH = HOURLY_CKPT_DIR / 'u16_binance_1h_bundle.npz'
MODE_A_RESULTS_PATH = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_a_results.json'

__all__ = [
    'HOURLY_CKPT_DIR',
    'HOURLY_RAW_CACHE_DIR',
    'DEFAULT_1H_BUNDLE_PATH',
    'MODE_A_RESULTS_PATH',
]
