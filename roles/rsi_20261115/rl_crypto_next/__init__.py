"""RL Crypto Next (V7+): Recursive Self-Improving Deep RL for Binance Perpetual Futures."""
from __future__ import annotations

from pathlib import Path

from roles.rsi_20261115 import ROOT, RSI_DIR

PKG_DIR = Path(__file__).resolve().parent
NEXT_CKPT_ROOT = ROOT / 'checkpoints' / 'rl_crypto_next'
BUNDLE_CACHE_DIR = NEXT_CKPT_ROOT / 'bundles'
NEXT_RUNS_DIR = RSI_DIR / 'runs'
