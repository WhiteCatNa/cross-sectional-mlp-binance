"""Hard C0 Validator Unit Tests for Opt-09 Round 15 (`mech_audit_r15.py`)."""
from __future__ import annotations

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r15 import (
    check_c0_pass,
)


def test_check_c0_pass_strict_enforcement() -> None:
    clean = {
        'max_coin_abs': 0.15,
        'max_gross': 1.20,
        'max_abs_net': 0.0500,
        'dead_coin_max_abs_w': 0.0,
        'pre_oos_max_abs_w': 0.0,
    }
    ok, fails = check_c0_pass(clean)
    assert ok is True and fails == []

    for field, bad_val in (
        ('max_coin_abs', 0.19),
        ('max_gross', 2.10),
        ('max_abs_net', 0.086),
        ('dead_coin_max_abs_w', 1e-4),
        ('pre_oos_max_abs_w', 1e-4),
    ):
        bad = {**clean, field: bad_val}
        ok_b, fails_b = check_c0_pass(bad)
        assert ok_b is False and len(fails_b) == 1
