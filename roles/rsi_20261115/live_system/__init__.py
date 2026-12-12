"""Production-grade RSI Live Trading System (Gen 10 / Gen 12) + Institutional Web Terminal."""
from pathlib import Path

LIVE_SYS_DIR = Path(__file__).resolve().parent
RSI_DIR = LIVE_SYS_DIR.parent
ROOT = RSI_DIR.parent.parent
DEFAULT_STATE_DIR = RSI_DIR / 'live_state'
