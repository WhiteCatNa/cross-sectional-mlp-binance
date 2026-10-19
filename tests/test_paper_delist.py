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

            # The settle price at the decision is the last print, not 0.
            t_from = int(after.index.get_loc(pd.Timestamp(checkpoint)))
            self.assertAlmostEqual(float(after.settle_close[t_star, btc]) / float(after.close[t_from, btc]) - 1.0,
                                   float(after.close[last_btc, btc]) / float(after.close[t_from, btc]) - 1.0,
                                   places=8)


class TestTemporaryMarketGap(unittest.TestCase):
    def _lagging_hole(self, n_days: int) -> range:
        """Bars removed so the decision we would mark to, t_to, has no price.

        The last kline is kept. That holds the 4h grid open through t_to, but
        t_to itself is past MAX_GAP from the previous print, so the market is
        lagging and the mark must be refused. Filling those rows is the run
        where the data has come back.
        """
        n_bars = n_days * helpers.BARS_PER_DAY
        # bar 0 is midnight and decisions step by one day, so the last grid
        # point strictly inside the series is the largest multiple of that stride.
        t_to = ((n_bars - 1) // helpers.BARS_PER_DAY) * helpers.BARS_PER_DAY
        return range(200 * helpers.BARS_PER_DAY, t_to + 1)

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

            # The destination bar has no price yet. Forward-fill cannot cover it.
            # Writing the full series afterwards is the run where the data has come back.
            hole = self._lagging_hole(210)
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

            hole = self._lagging_hole(210)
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


def _path_skipping_the_gap(ens, t_from: int, t_to: int, weights: np.ndarray):
    """Same hold, but a segment is not started on a bar where nobody has a close.

    The previous segment runs through to the next priced bar (or to t_to).
    A flat forward-filled hole adds nothing, so this equity matches stepping
    through the hole with settle as the start price.
    """
    w = np.asarray(weights, dtype=float).copy()
    multiple = 1.0
    t = int(t_from)
    t_to = int(t_to)
    while t < t_to:
        nxt = min(t + paper_trade.H, t_to)
        while nxt < t_to and not np.isfinite(ens.close[nxt]).any():
            nxt = min(nxt + paper_trade.H, t_to)
        held = np.abs(w) > paper_trade.HELD_WEIGHT_EPS
        ar = np.zeros(len(w), dtype=float)
        for j in np.flatnonzero(held):
            start = ens.close[t, j]
            if not np.isfinite(start):
                start = ens.settle[t, j]
            ar[j] = ens.settle[nxt, j] / start - 1.0
        fund = np.asarray(ens.funding[t + 1:nxt + 1].sum(axis=0), dtype=float)
        net = float(w @ ar - w @ fund)
        multiple *= 1.0 + net
        w = w * (1.0 + ar) / max(1.0 + net, 1e-6)
        t = nxt
    return w, multiple


class TestHistoricalTwelveBarGap(unittest.TestCase):
    """Whole-market 12-bar hole that is never backfilled, like 2022-04-02.

    Prices exist before the hole and after it. Marking from a checkpoint on the
    near side to a decision on the far side must succeed, and the equity must
    match the path that does not start a segment inside the hole (settle carries
    the last print across it). On 6d9c0cb this run returns missing_mark.
    """

    def test_marking_across_the_unfilled_hole_matches_the_settle_path(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = _paths(base)
            shutil.copytree(FIXTURE / "gap12", paths["data_dir"])
            market = DynamicMarket(["BTCUSDT", "ETHUSDT"], data_dir=paths["data_dir"])
            gap = range(200 * helpers.BARS_PER_DAY, 200 * helpers.BARS_PER_DAY + 12)
            self.assertEqual(len(gap), 12)
            # Raw prints are absent for all 12 bars. Forward-fill covers the first MAX_GAP; the rest stay NaN.
            self.assertFalse(market.alive[list(gap)].any())
            self.assertTrue(np.isfinite(market.close[list(range(gap.start, gap.start + MAX_GAP))]).all())
            self.assertTrue(np.isnan(market.close[list(range(gap.start + MAX_GAP, gap.stop))]).all())
            self.assertGreater(int(np.flatnonzero(np.isfinite(market.close[:, 0]))[-1]), gap[-1])

            checkpoint = 200 * helpers.BARS_PER_DAY - helpers.BARS_PER_DAY
            self.assertTrue(np.isfinite(market.close[checkpoint]).all())
            self.assertTrue(np.isnan(market.close[checkpoint + 2 * helpers.BARS_PER_DAY]).all())
            state = {
                "paper_start": str(market.index[checkpoint]),
                "last_decision_bar": checkpoint,
                "last_decision_time": str(market.index[checkpoint]),
                "positions": dict(HELD),
                "target_weights": dict(HELD),
                "equity": 1.0,
                "peak_equity": 1.0,
                "kill_switch_active": False,
                "updated_at": None,
            }
            paths["state_path"].write_text(json.dumps(state))

            now = market.index[-1] + pd.Timedelta(hours=2)
            result = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(result["status"], "ok", result.get("error", result["status"]))
            t_star = int(result["decision"]["t_star"])
            self.assertGreater(t_star, gap[-1])
            self.assertTrue(np.isfinite(market.close[t_star]).all())

            ens = paper_trade.build_ensemble(market)
            w0 = paper_trade.confirmed_weights(state, market.symbols)
            drifted, multiple = paper_trade.mark_account_hold(ens, checkpoint, t_star, w0)
            ref_w, ref_m = _path_skipping_the_gap(ens, checkpoint, t_star, w0)
            np.testing.assert_allclose(drifted, ref_w, atol=1e-12)
            self.assertAlmostEqual(multiple, ref_m, places=12)

            saved = json.loads(paths["state_path"].read_text())
            target = np.array([saved["positions"][s] for s in market.symbols], dtype=float)
            cost_rate = ens.cost_rate(t_star)
            trade_cost = float(np.abs(target - drifted) @ cost_rate)
            self.assertAlmostEqual(saved["equity"], 1.0 * multiple * (1.0 - trade_cost), places=10)
            self.assertNotEqual(saved["last_decision_time"], state["last_decision_time"])
