"""P2: Backtester can disable the 3% single-coin stop (screening alignment), default unchanged."""
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def test_stop_loss_switch_skips_the_hook():
    import test_mlp_execution as t

    index, frames, pp = t.book()
    with patch("backtest.stop_loss_triggered", side_effect=AssertionError("stop loss called")):
        res = t.run(frames, pp, enable_stop_loss=False)
    assert res.metrics["final_equity"] > 0


def test_default_still_calls_the_hook():
    import test_mlp_execution as t

    index, frames, pp = t.book()
    with patch("backtest.stop_loss_triggered", return_value=[]) as hook:
        t.run(frames, pp)
    assert hook.called
