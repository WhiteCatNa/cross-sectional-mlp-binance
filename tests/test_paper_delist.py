"""Delisted coins settle at the last price; a market-wide hole is refused.

The delist case reads the committed CSV fixture under tests/fixtures/paper_mark/
through DynamicMarket. Nothing is monkeypatched, and nothing under data/ or
data_live/ is read.

On 62a46c2 the delist run returns missing_mark and never writes the close.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paper_trade  # noqa: E402
from universe import MAX_GAP, DynamicMarket  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "paper_mark"
HELD = {"BTCUSDT": 0.10, "ETHUSDT": -0.10}


def _paths(base: Path) -> dict:
    return dict(data_dir=base / "data", state_path=base / "state.json",
                orders_path=base / "orders.csv", log_file=base / "log.txt")


def _seed_held(state_path: Path) -> dict:
    state = json.loads(state_path.read_text())
    state["positions"] = dict(HELD)
    state["equity"] = 1.0
    state["peak_equity"] = 1.0
    state["kill_switch_active"] = False
    state_path.write_text(json.dumps(state))
    return state


class TestDelistedCoinSettles(unittest.TestCase):
    """Several days pass between runs and the held coin never prints again.

    That is both the skipped-run delist and the gap that does not come back:
    the other coin is priced through the dataset's last bar, and this coin's
    last print is more than MAX_GAP bars before the segment being marked.
    """

    def test_skipped_days_settle_at_last_price_and_write_the_close(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = _paths(base)
            shutil.copytree(FIXTURE / "before", paths["data_dir"])
            before = DynamicMarket(["BTCUSDT", "ETHUSDT"], data_dir=paths["data_dir"])
            first = paper_trade.run_once(**paths, skip_update=True,
                                          now=before.index[-1] + pd.Timedelta(hours=2))
            self.assertEqual(first["status"], "ok", first.get("status"))
            seeded = _seed_held(paths["state_path"])
            checkpoint = seeded["last_decision_time"]

            shutil.rmtree(paths["data_dir"])
            shutil.copytree(FIXTURE / "after", paths["data_dir"])
            after = DynamicMarket(["BTCUSDT", "ETHUSDT"], data_dir=paths["data_dir"])
            btc = after.symbols.index("BTCUSDT")
            eth = after.symbols.index("ETHUSDT")
            self.assertGreater(int(after.last_idx[eth]) - int(after.last_idx[btc]), MAX_GAP)
            last_btc = int(np.flatnonzero(np.isfinite(after.close[:, btc]))[-1])
            last_px = float(after.settle_close[last_btc, btc])

            second = paper_trade.run_once(**paths, skip_update=True,
                                           now=after.index[-1] + pd.Timedelta(hours=2))
            self.assertEqual(second["status"], "ok", second.get("error", second["status"]))
            t_star = int(second["decision"]["t_star"])
            self.assertGreater(t_star, last_btc)
            self.assertFalse(np.isfinite(after.close[t_star, btc]))
            self.assertAlmostEqual(float(after.settle_close[t_star, btc]), last_px, places=8)

            drifted = second["positions_before"]
            self.assertGreater(abs(float(drifted[btc])), 1e-4, "delisted coin must still be on the book until the close order")
            orders = pd.read_csv(paths["orders_path"])
            row = orders.set_index("symbol").loc["BTCUSDT"]
            self.assertAlmostEqual(float(row["target_weight"]), 0.0, places=8)
            self.assertAlmostEqual(float(row["delta_weight"]), -float(drifted[btc]), places=8)
            saved = json.loads(paths["state_path"].read_text())
            self.assertAlmostEqual(saved["positions"]["BTCUSDT"], 0.0, places=8)
            self.assertNotEqual(saved["last_decision_time"], checkpoint)

            # Independent of mark_account_hold: the close price is the last print, not 0.
            t_from = int(after.index.get_loc(pd.Timestamp(checkpoint)))
            self.assertAlmostEqual(float(after.settle_close[t_star, btc]) / float(after.close[t_from, btc]) - 1.0,
                                   float(after.settle_close[t_star, btc]) / last_px - 1.0 if False else
                                   float(after.close[last_btc, btc]) / float(after.close[t_from, btc]) - 1.0,
                                   places=8)


class TestTemporaryMarketGap(unittest.TestCase):
    def _write(self, data_dir: Path, n_days: int, drop: range) -> pd.DatetimeIndex:
        idx = helpers.bar_index(n_days)
        keep = np.ones(len(idx), dtype=bool)
        keep[list(drop)] = False
        for i, sym in enumerate(["BTCUSDT", "ETHUSDT"]):
            close = helpers.deterministic_close(len(idx), drift=0.00015 * (1 - 2 * i), phase=0.4 * i)
            kl = helpers.klines_frame(idx[keep], close[keep], 2e8)
            fu = helpers.standard_funding(idx, 0.0001 * (i + 1))
            helpers.write_symbol(data_dir, sym, kl, fu)
        return idx

    def test_gap_that_comes_back_is_refused_then_marks(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = _paths(base)
            paths["data_dir"].mkdir()
            idx200 = self._write(paths["data_dir"], 200, range(0))
            first = paper_trade.run_once(**paths, skip_update=True,
                                          now=idx200[-1] + pd.Timedelta(hours=2))
            self.assertEqual(first["status"], "ok")
            _seed_held(paths["state_path"])
            snapshot = paths["state_path"].read_text()
            orders_snapshot = paths["orders_path"].read_text()
            held = json.loads(snapshot)

            # 24 bars missing, then the series resumes. Forward-fill covers 6; the rest stay NaN for every coin.
            hole = range(200 * helpers.BARS_PER_DAY, 200 * helpers.BARS_PER_DAY + 24)
            idx210 = self._write(paths["data_dir"], 210, hole)
            now = idx210[-1] + pd.Timedelta(hours=2)
            count_path = paper_trade.refusal_count_path(paths["state_path"])
            alert_path = paper_trade.alert_file_path(paths["state_path"])

            refused = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(refused["status"], "missing_mark")
            self.assertEqual(refused["consecutive_refusals"], 1)
            self.assertFalse(alert_path.exists())
            self.assertEqual(paths["state_path"].read_text(), snapshot)
            self.assertEqual(json.loads(snapshot)["positions"], held["positions"])
            self.assertEqual(json.loads(snapshot)["equity"], held["equity"])

            self._write(paths["data_dir"], 210, range(0))
            marked = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(marked["status"], "ok")
            self.assertEqual(paper_trade.read_refusal_count(count_path), 0)
            self.assertFalse(alert_path.exists())
            saved = json.loads(paths["state_path"].read_text())
            self.assertNotEqual(saved["last_decision_time"], held["last_decision_time"])
            self.assertNotEqual(paths["orders_path"].read_text(), orders_snapshot)

    def test_fourth_refusal_alerts_and_a_later_mark_resets_the_counter(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = _paths(base)
            paths["data_dir"].mkdir()
            idx200 = self._write(paths["data_dir"], 200, range(0))
            first = paper_trade.run_once(**paths, skip_update=True,
                                          now=idx200[-1] + pd.Timedelta(hours=2))
            self.assertEqual(first["status"], "ok")
            _seed_held(paths["state_path"])
            snapshot = json.loads(paths["state_path"].read_text())

            hole = range(200 * helpers.BARS_PER_DAY, 200 * helpers.BARS_PER_DAY + 24)
            idx210 = self._write(paths["data_dir"], 210, hole)
            now = idx210[-1] + pd.Timedelta(hours=2)
            count_path = paper_trade.refusal_count_path(paths["state_path"])
            alert_path = paper_trade.alert_file_path(paths["state_path"])

            for n in (1, 2, 3):
                result = paper_trade.run_once(**paths, skip_update=True, now=now)
                self.assertEqual(result["status"], "missing_mark")
                self.assertEqual(result["consecutive_refusals"], n)
                self.assertEqual(paper_trade.read_refusal_count(count_path), n)
                self.assertFalse(alert_path.exists())
                state = json.loads(paths["state_path"].read_text())
                self.assertEqual(state["positions"], snapshot["positions"])
                self.assertEqual(state["equity"], snapshot["equity"])
                self.assertEqual(state["last_decision_time"], snapshot["last_decision_time"])
                self.assertNotIn("consecutive_refusals", state)

            with self.assertRaises(SystemExit) as caught:
                paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(caught.exception.code, paper_trade.EXIT_MISSING_MARK_ALERT)
            self.assertEqual(paper_trade.read_refusal_count(count_path), 4)
            state = json.loads(paths["state_path"].read_text())
            self.assertEqual(state["positions"], snapshot["positions"])
            self.assertEqual(state["equity"], snapshot["equity"])
            self.assertEqual(state["last_decision_time"], snapshot["last_decision_time"])
            log = paths["log_file"].read_text()
            self.assertIn("ERROR:", log)
            alert = json.loads(alert_path.read_text())
            self.assertEqual(alert["level"], "ERROR")
            self.assertEqual(alert["status"], "missing_mark_alert")
            self.assertEqual(alert["consecutive_refusals"], 4)
            self.assertEqual(alert["alert_after"], 3)
            self.assertIn("BTCUSDT", alert["coins"])
            self.assertEqual(alert["last_marked_decision_time"], snapshot["last_decision_time"])
            self.assertIn("interval_start", alert)
            self.assertIn("interval_end", alert)
            self.assertIn("message", alert)
            self.assertIn("raised_at", alert)

            self._write(paths["data_dir"], 210, range(0))
            marked = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(marked["status"], "ok")
            self.assertEqual(paper_trade.read_refusal_count(count_path), 0)
            self.assertFalse(alert_path.exists())
