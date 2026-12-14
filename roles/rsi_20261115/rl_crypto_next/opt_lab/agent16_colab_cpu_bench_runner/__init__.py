"""Opt-16: Colab Cloud Benchmark & Regression Harness for `opt_lab/agent{01..18}_*/`.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent16_colab_cpu_bench_runner/`.
Enforces:
  - Cloud Rule V4: ZERO heavy backtests or full pytest runs locally on Mac.
  - Strict positive allowlist + <= 2026-09-01 date ceiling on all packaged bundles & specs.
  - Isolated `/tmp` `CLEAN_IMPORT_CLOSURE_OK` + `compile()` preflight for both `include_data=True/False`.
  - Chunked 3 MB Colab upload, `colab exec -s <sess> -f <script>`, `--reuse-session`,
    SHA-256 verified chunked output download, automatic `/tmp` cleanup, and immediate session release.
"""
from __future__ import annotations

import re
from pathlib import Path

AGENT16_DIR = Path(__file__).resolve().parent
OPT_LAB_ROOT = AGENT16_DIR.parent

MAX_ALLOWED_DATE_ISO = '2026-09-01'
AGENT_DIR_RE = re.compile(r'^agent(0[1-9]|1[0-8])_[A-Za-z0-9_-]+$')

# Strictly allowlisted <= 2026-09-01 frozen market bundles (u60_4h also yields disjoint u44)
ALLOWED_FROZEN_BUNDLES: dict[str, str] = {
    'u16_4h': 'checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz',
    'u60_4h': 'checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz',
    'u16_1h': 'checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz',
}

ALLOWED_CKPT_GEN_DIRS: tuple[str, ...] = tuple(f'v{g}' for g in range(7, 17))
REPORT_JSON_NAME = 'OPTLAB_COLAB_BENCH_REPORT.json'
REPORT_SHA256_NAME = 'OPTLAB_COLAB_BENCH_REPORT.json.sha256'
