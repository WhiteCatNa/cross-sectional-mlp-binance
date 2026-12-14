"""P2: screening metrics must carry engine provenance and not claim protocol comparability."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_signal_research_annotates_engine():
    sys.path.insert(0, str(ROOT))
    import signal_research as sr

    m = sr.annotate_engine({"sharpe_ratio": 1.2, "coverage": 0.95})
    assert m["sharpe_ratio"] == 1.2 and m["coverage"] == 0.95
    assert m["comparable_to_institutional_replay"] is False
    assert m["engine_provenance"]["engine"] == "backtest.Backtester"
    assert m["engine_provenance"]["stop_loss_pct"] is None
    assert "no stop loss" in m["engine_provenance"]["reason"]
    assert m["engine_provenance"]["eligibility_mask"] is False
