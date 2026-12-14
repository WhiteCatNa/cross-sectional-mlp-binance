"""Strictly isolated True Blind Out-of-Time (2026-09..2026-12) + Unseen-16 Stress-Test Audit."""
from __future__ import annotations

from pathlib import Path

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, NEXT_RUNS_DIR

BLIND_AUDIT_PKG_DIR: Path = Path(__file__).resolve().parent
BLIND_AUDIT_CKPT_DIR: Path = NEXT_CKPT_ROOT / 'blind_oos_audit'
BLIND_DL_CACHE_DIR: Path = BLIND_AUDIT_CKPT_DIR / 'dl_cache'
RAW_U16_EXT_DIR: Path = BLIND_AUDIT_CKPT_DIR / 'raw_u16_ext'
RAW_UNSEEN16_DIR: Path = BLIND_AUDIT_CKPT_DIR / 'raw_unseen16'

U16_FORWARD_BUNDLE_PATH: Path = BLIND_AUDIT_CKPT_DIR / 'u16_4h_blind_forward_202612.npz'
UNSEEN16_BUNDLE_PATH: Path = BLIND_AUDIT_CKPT_DIR / 'unseen16_4h_blind_bundle.npz'
BLIND_RESULTS_JSON: Path = NEXT_RUNS_DIR / 'rl_crypto_blind_oos_audit_results.json'

DEFAULT_PROXY = 'http://127.0.0.1:7890'
BLIND_FORWARD_START = '2026-09-01'

# First 16 high-liquidity Binance USDT perpetuals verified absent from BOTH u60 and u16,
# with continuous 4h klines + premium + funding from 2023-06 through 2026-12-11.
UNSEEN16_CANDIDATE_POOL: tuple[str, ...] = (
    'SUIUSDT', 'ARBUSDT', 'OPUSDT', 'APTUSDT', 'INJUSDT', 'STXUSDT', 'IMXUSDT', 'LDOUSDT',
    'GMXUSDT', 'CFXUSDT', 'FETUSDT', 'GALAUSDT', 'APEUSDT', 'GMTUSDT', 'MASKUSDT', 'BLURUSDT',
    'DYDXUSDT', 'QNTUSDT', 'ARUSDT', 'MINAUSDT', 'ENSUSDT', 'FLOWUSDT', 'HBARUSDT', 'ICPUSDT',
    'MANAUSDT', 'SANDUSDT', '1000SHIBUSDT', '1000PEPEUSDT',
)
