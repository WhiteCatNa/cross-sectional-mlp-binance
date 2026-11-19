"""Recursive Self-Improvement (RSI) Engine for Cross-Sectional Crypto Alpha."""
from pathlib import Path

RSI_DIR = Path(__file__).resolve().parent
ROOT = RSI_DIR.parents[1]
FROZEN_ROOT = Path('/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance')

WINDOWS_M = (
    ('continuous', '2024-01-01', '2026-09-01'),
    ('2024', '2024-01-01', '2025-01-01'),
    ('2025_JanAug', '2025-01-01', '2025-09-01'),
    ('2025Sep_2026Aug', '2025-09-01', '2026-09-01'),
)
FORWARD_WINDOW = ('forward_oos', '2026-09-01', '2026-11-14')
REFITS = ('2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01')
SEEDS = (0, 1, 2)
COST_MULTIPLIERS = (1, 2)
