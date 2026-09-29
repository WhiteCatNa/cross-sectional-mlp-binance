"""Hermetic tests for the NEW production-kit files themselves: risk.py and
paper_trade.py. Same rules as test_strategy.py: only synthetic data, no
network, no project data/data_live, no project script run as __main__.

paper_trade.py's build_market()/build_ensemble() hard-code download.SYMBOLS
(the real dyn60 universe) as the candidate list, but universe.DynamicMarket
silently skips any symbol whose klines file is missing -- so a synthetic
tests using just 3 of those real symbol names (BTCUSDT/ETHUSDT/XRPUSDT) is
enough to exercise the real import/config chain end-to-end without needing
data for the other 57 dyn60 symbols.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parent.parent  # paper_trade.py / risk.py live in the project root
sys.path.insert(0, str(_PROJECT_ROOT))

import config_rl as config  # noqa: E402
from universe import DynamicMarket  # noqa: E402
from ensemble_strategy import Ensemble, H  # noqa: E402

import risk  # noqa: E402
import paper_trade  # noqa: E402

REAL_DYN60_SYMBOLS = ["BTCUSDT", "ETHUSDT", "XRPUSDT"]  # real names from download.SYMBOLS


def build_synthetic_data_dir(tmp: Path, n_days: int = 300) -> pd.Timestamp:
    """Returns the timestamp of the last bar written, so callers can pass a
    matching ``now=`` to run_once (the synthetic data is anchored at
    helpers.DEFAULT_START, not at the real wall clock)."""
    idx = None
    for i, sym in enumerate(REAL_DYN60_SYMBOLS):
        idx = helpers.simple_symbol(tmp, sym, n_days=n_days, phase=1.3 * i, drift=0.0002 * (i - 1),
                                    quote_volume=2e8, funding_rate=0.0001 * (i + 1))
    return idx[-1]


# ===========================================================================
# risk.py
# ===========================================================================
class TestStaleness(unittest.TestCase):
    def test_fresh_vs_stale(self):
        last = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
        fresh = risk.check_staleness(last, last + pd.Timedelta(hours=10))
        stale = risk.check_staleness(last, last + pd.Timedelta(hours=40))
        self.assertFalse(fresh["stale"])
        self.assertTrue(stale["stale"])
        self.assertAlmostEqual(fresh["age_hours"], 10.0, places=6)
        self.assertAlmostEqual(stale["age_hours"], 40.0, places=6)


class TestKillSwitchLatch(unittest.TestCase):
    def test_latches_and_requires_manual_reset(self):
        not_yet = risk.check_drawdown_kill_switch(equity=0.95, peak_equity=1.0, currently_active=False, threshold=0.20)
        self.assertFalse(not_yet["active"])
        self.assertAlmostEqual(not_yet["drawdown"], -0.05, places=9)

        triggers = risk.check_drawdown_kill_switch(equity=0.75, peak_equity=1.0, currently_active=False, threshold=0.20)
        self.assertTrue(triggers["active"])
        self.assertAlmostEqual(triggers["drawdown"], -0.25, places=9)

        # even if equity fully recovers, an already-active latch stays active until manually reset
        still_active = risk.check_drawdown_kill_switch(equity=1.50, peak_equity=1.50, currently_active=True, threshold=0.20)
        self.assertTrue(still_active["active"])

        reset = risk.check_drawdown_kill_switch(equity=1.50, peak_equity=1.50, currently_active=False, threshold=0.20)
        self.assertFalse(reset["active"])


class TestCaps(unittest.TestCase):
    def test_per_coin(self):
        np.testing.assert_allclose(risk.cap_per_coin(np.array([0.5, -0.5, 0.1]), 0.2), [0.2, -0.2, 0.1])

    def test_gross(self):
        w = np.array([0.5, 0.5, -0.5])  # gross 1.5
        capped = risk.cap_gross(w, 0.6)
        self.assertAlmostEqual(np.abs(capped).sum(), 0.6, places=9)
        np.testing.assert_allclose(capped, w * 0.4, atol=1e-12)
        np.testing.assert_allclose(risk.cap_gross(w, 10.0), w)  # no-op when within bounds
        np.testing.assert_allclose(risk.cap_gross(w, None), w)  # no-op when disabled

    def test_net_matches_ensemble_cap_net_exactly(self):
        """risk.cap_net must be numerically identical to Ensemble.cap_net for arbitrary inputs."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "AAAUSDT", n_days=200)
            helpers.simple_symbol(d, "BBBUSDT", n_days=200, phase=1.0)
            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)
        rng = np.random.default_rng(0)
        for _ in range(20):
            max_net = float(rng.uniform(0.05, 1.0))
            ens = Ensemble(market, max_net=max_net)
            w = rng.uniform(-1.5, 1.5, size=5)
            np.testing.assert_allclose(risk.cap_net(w.copy(), max_net), ens.cap_net(w.copy()), atol=1e-12)
        np.testing.assert_allclose(risk.cap_net(np.array([1.0, -2.0]), None), [1.0, -2.0])

    def test_apply_position_caps_order(self):
        w = np.array([0.5, 0.5, -0.05])
        out = risk.apply_position_caps(w, per_coin_cap=0.3, gross_cap=None, net_cap=0.4)
        self.assertTrue(np.all(np.abs(out) <= 0.3 + 1e-9))
        self.assertLessEqual(out.sum(), 0.4 + 1e-9)


class TestSanityCheck(unittest.TestCase):
    def test_ok_and_not_ok(self):
        ok = risk.sanity_check_gross(np.array([0.3, 0.3]), typical_gross=1.0, max_multiple=2.0)
        bad = risk.sanity_check_gross(np.array([1.5, 1.5]), typical_gross=1.0, max_multiple=2.0)
        self.assertTrue(ok["ok"])
        self.assertFalse(bad["ok"])
        self.assertAlmostEqual(bad["limit"], 2.0, places=9)


# ===========================================================================
# paper_trade.py building blocks
# ===========================================================================
class TestBuildOrders(unittest.TestCase):
    def test_side_and_filtering(self):
        symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
        before = np.array([0.10, -0.10, 0.0, 0.0])
        after = np.array([0.15, -0.10, 0.05, 0.0])
        df = paper_trade.build_orders(symbols, before, after)
        got = dict(zip(df["symbol"], df["side"]))
        self.assertEqual(got["AAAUSDT"], "BUY")
        self.assertEqual(got["BBBUSDT"], "FLAT")   # unchanged but still held -> reported, not dropped
        self.assertEqual(got["CCCUSDT"], "BUY")    # opened from 0
        self.assertNotIn("DDDUSDT", got)           # zero before and after -> dropped
        np.testing.assert_allclose(df.set_index("symbol").loc["AAAUSDT", "delta_weight"], 0.05)


class TestStateIO(unittest.TestCase):
    def test_missing_file_gives_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            state = paper_trade.load_state(Path(d) / "nope.json")
            self.assertEqual(state, paper_trade.DEFAULT_STATE)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            s = {**paper_trade.DEFAULT_STATE, "positions": {"BTCUSDT": 0.1}, "equity": 1.23}
            paper_trade.save_state(s, p)
            back = paper_trade.load_state(p)
            self.assertEqual(back["positions"], {"BTCUSDT": 0.1})
            self.assertAlmostEqual(back["equity"], 1.23)


class TestLatestGridDecision(unittest.TestCase):
    def test_on_grid_and_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            build_synthetic_data_dir(d, n_days=300)
            market = paper_trade.build_market(data_dir=d)
            self.assertEqual(sorted(market.symbols), sorted(REAL_DYN60_SYMBOLS))

            ens1 = paper_trade.build_ensemble(market)
            dec1 = paper_trade.latest_grid_decision(ens1)

            lo, T = config.LOOKBACK_BARS, market.T
            expected_t_star = lo + H * ((T - 1 - lo) // H)
            self.assertEqual(dec1["t_star"], expected_t_star)
            self.assertLessEqual(dec1["t_star"], T - 1)
            self.assertGreater(dec1["t_star"] + H, T - 1, "t_star must be the LATEST grid bar <= T-1")
            self.assertEqual(dec1["weights"].shape, (market.N,))

            # deterministic: a second, independent Ensemble on the same market reproduces it exactly
            ens2 = paper_trade.build_ensemble(market)
            dec2 = paper_trade.latest_grid_decision(ens2)
            self.assertEqual(dec2["t_star"], dec1["t_star"])
            np.testing.assert_allclose(dec2["weights"], dec1["weights"], atol=1e-12)

    def test_matches_ensemble_run_bookkeeping_for_a_completed_bar(self):
        """The 'one extra manual step' helper must reproduce what Ensemble.run itself
        would have computed, for a bar where run() CAN complete (cross-check)."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            build_synthetic_data_dir(d, n_days=300)
            market = paper_trade.build_market(data_dir=d)
            ens_full = paper_trade.build_ensemble(market)
            dec = paper_trade.latest_grid_decision(ens_full)
            full_df = dec["full_df"]
            self.assertGreater(len(full_df), 5, "sanity: should have several completed decisions")
            t_check = int(market.index.get_loc(full_df["timestamp"].iloc[-2]))  # a normal, completed bar

            ens_a = paper_trade.build_ensemble(market)
            ens_a.run((None, market.index[t_check]))  # state entering t_check
            prev_w, pos = ens_a.last_weights, ens_a.last_positions

            target, E = ens_full.target_weights(t_check)
            expected = 0.5 * np.nan_to_num(target) + 0.5 * prev_w
            keep = np.abs(expected - pos) < ens_full.band
            expected = np.where(keep, pos, expected)
            expected[~E] = 0.0

            ens_b = paper_trade.build_ensemble(market)
            ens_b.run((None, market.index[t_check + H]))
            np.testing.assert_allclose(ens_b.last_weights, expected, atol=1e-9)


# ===========================================================================
# paper_trade.run_once end to end
# ===========================================================================
class TestRunOnceEndToEnd(unittest.TestCase):
    def _paths(self, base: Path):
        return dict(data_dir=base / "data_live", state_path=base / "state.json",
                   orders_path=base / "orders.csv", log_file=base / "log.txt")

    def test_first_run_then_idempotent_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = self._paths(base)
            last_bar = build_synthetic_data_dir(paths["data_dir"], n_days=300)
            now = last_bar + pd.Timedelta(hours=2)  # fresh relative to the synthetic (not real-clock) data

            r1 = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(r1["status"], "ok")
            self.assertTrue(paths["orders_path"].exists())
            self.assertTrue(paths["state_path"].exists())
            orders = pd.read_csv(paths["orders_path"])
            self.assertEqual(list(orders.columns), ["symbol", "side", "target_weight", "delta_weight"])
            state_after_1 = json.loads(paths["state_path"].read_text())
            self.assertIsNotNone(state_after_1["last_decision_time"])
            mtime_1 = paths["state_path"].stat().st_mtime_ns

            # no new bars appended -> same decision bar -> must be a no-op (idempotent)
            r2 = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(r2["status"], "no_new_decision")
            state_after_2 = json.loads(paths["state_path"].read_text())
            self.assertEqual(state_after_1, state_after_2)
            self.assertEqual(paths["state_path"].stat().st_mtime_ns, mtime_1, "state file must not be rewritten")

    def test_kill_switch_forces_flat_and_manual_reset_clears_it(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = self._paths(base)
            last_bar = build_synthetic_data_dir(paths["data_dir"], n_days=300)
            now = last_bar + pd.Timedelta(hours=2)

            r1 = paper_trade.run_once(**paths, skip_update=True, now=now)
            self.assertEqual(r1["status"], "ok")
            decision_time = json.loads(paths["state_path"].read_text())["last_decision_time"]

            # simulate the latch already being active (e.g. tripped on a prior, harsher run)
            state = json.loads(paths["state_path"].read_text())
            state["kill_switch_active"] = True
            paths["state_path"].write_text(json.dumps(state))

            # same data/decision bar as before (this alone would be a "no_new_decision" no-op) --
            # but a manual reset must still be persisted even on that early-return path.
            r2 = paper_trade.run_once(**paths, skip_update=True, now=now, reset_kill_switch=True)
            self.assertEqual(r2["status"], "no_new_decision")
            self.assertFalse(json.loads(paths["state_path"].read_text())["kill_switch_active"])

            # now re-activate the latch and add one more day of bars so there IS a new decision;
            # the new target must come back all-zero (forced flat) despite non-trivial alpha.
            state = json.loads(paths["state_path"].read_text())
            state["kill_switch_active"] = True
            state["last_decision_time"] = decision_time
            paths["state_path"].write_text(json.dumps(state))
            last_bar2 = build_synthetic_data_dir(paths["data_dir"], n_days=301)  # regenerate, 1 extra day
            now2 = last_bar2 + pd.Timedelta(hours=2)

            r3 = paper_trade.run_once(**paths, skip_update=True, now=now2)
            self.assertEqual(r3["status"], "ok")
            orders3 = pd.read_csv(paths["orders_path"])
            # target is forced flat, but any pre-existing position still needs a closing order:
            # rows are exactly "reduce to zero", never a request to hold or open a new position.
            self.assertTrue((orders3["target_weight"].abs() < 1e-9).all(),
                            "kill-switch active -> every reported target must be flat")
            self.assertTrue((orders3["side"].isin(["BUY", "SELL"])).all())
            self.assertTrue(json.loads(paths["state_path"].read_text())["kill_switch_active"])


if __name__ == "__main__":
    unittest.main()
