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


class TestAccountMark(unittest.TestCase):
    def _book(self, t_rows: int):
        close = np.ones((t_rows, 2)) * np.array([100.0, 50.0])
        close[-1] = np.array([130.0, 40.0])
        if t_rows > H + 1:
            close[H] = np.array([110.0, 45.0])
        funding = np.zeros((t_rows, 2))
        funding[1:, 0] = 0.001
        return type("E", (), {"close": close, "settle": close.copy(), "funding": funding})()

    def test_flat_weights_ignore_price_and_funding(self):
        ens = self._book(H + 1)
        drifted, mult = paper_trade.mark_account_hold(ens, 0, H, np.zeros(2))
        np.testing.assert_allclose(drifted, 0.0, atol=0.0)
        self.assertEqual(mult, 1.0)

    def test_one_step_drift_matches_price_and_funding(self):
        ens = self._book(H + 1)
        w = np.array([0.25, -0.10])
        drifted, mult = paper_trade.mark_account_hold(ens, 0, H, w)
        ar = ens.close[H] / ens.close[0] - 1.0
        fund = ens.funding[1:H + 1].sum(axis=0)
        net = float(w @ ar - w @ fund)
        np.testing.assert_allclose(drifted, w * (1.0 + ar) / max(1.0 + net, 1e-6), atol=1e-12)
        self.assertAlmostEqual(mult, 1.0 + net, places=12)

    def test_multi_step_compounds_drifted_weights(self):
        ens = self._book(2 * H + 1)
        w = np.array([0.20, -0.05])
        drifted, mult = paper_trade.mark_account_hold(ens, 0, 2 * H, w)
        w1, m1 = paper_trade.mark_account_hold(ens, 0, H, w)
        w2, m2 = paper_trade.mark_account_hold(ens, H, 2 * H, w1)
        np.testing.assert_allclose(drifted, w2, atol=1e-12)
        self.assertAlmostEqual(mult, m1 * m2, places=12)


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
            held_before = json.loads(paths["state_path"].read_text())
            last_bar2 = build_synthetic_data_dir(paths["data_dir"], n_days=301)  # regenerate, 1 extra day
            now2 = last_bar2 + pd.Timedelta(hours=2)

            r3 = paper_trade.run_once(**paths, skip_update=True, now=now2)
            self.assertEqual(r3["status"], "ok")
            orders3 = pd.read_csv(paths["orders_path"])
            self.assertTrue((orders3["target_weight"].abs() < 1e-9).all(),
                            "kill-switch active -> every reported target must be flat")
            # Closing deltas are the account's drifted holdings, not the
            # unconstrained backtest book. "target is 0 but side is BUY/SELL"
            # is only correct when those holdings are actually non-zero.
            market = paper_trade.build_market(paths["data_dir"])
            ens = paper_trade.build_ensemble(market)
            t_from = int(market.index.get_loc(pd.Timestamp(held_before["last_decision_time"])))
            held = paper_trade.confirmed_weights(held_before, market.symbols)
            drifted, _mult = paper_trade.mark_account_hold(
                ens, t_from, int(r3["decision"]["t_star"]), held)
            expected = paper_trade.build_orders(market.symbols, drifted, np.zeros(market.N))
            self.assertGreater(len(expected), 0, "account still holds risk, so the flatten must trade")
            self.assertEqual(list(orders3["symbol"]), list(expected["symbol"]))
            np.testing.assert_allclose(orders3["target_weight"], expected["target_weight"], atol=1e-8)
            np.testing.assert_allclose(orders3["delta_weight"], expected["delta_weight"], atol=1e-8)
            self.assertFalse(
                np.allclose(drifted, r3["decision"]["positions"], atol=1e-3),
                "paper holdings and the ghost book must differ in this fixture",
            )
            self.assertTrue(json.loads(paths["state_path"].read_text())["kill_switch_active"])

    def test_reset_rebases_peak_so_the_latch_does_not_retrigger(self):
        """issue #12：熔断后空仓、权益不再变化；复位必须把峰值重置为当前权益，否则同一次运行就再次触发"""
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = self._paths(base)
            build_synthetic_data_dir(paths["data_dir"], n_days=300)
            r1 = paper_trade.run_once(**paths, skip_update=True, now=build_synthetic_data_dir(paths["data_dir"], 300)
                                      + pd.Timedelta(hours=2))
            self.assertEqual(r1["status"], "ok")
            state = json.loads(paths["state_path"].read_text())
            state.update(kill_switch_active=True, equity=0.85, peak_equity=1.0,       # 回撤 15%，已空仓
                         positions={s: 0.0 for s in state["positions"]})
            paths["state_path"].write_text(json.dumps(state))
            last_bar2 = build_synthetic_data_dir(paths["data_dir"], n_days=301)
            r2 = paper_trade.run_once(**paths, skip_update=True, now=last_bar2 + pd.Timedelta(hours=2),
                                      reset_kill_switch=True)
            self.assertEqual(r2["status"], "ok")
            after = json.loads(paths["state_path"].read_text())
            self.assertFalse(after["kill_switch_active"])
            self.assertAlmostEqual(after["peak_equity"], 0.85, delta=0.01)
            self.assertGreater(sum(abs(v) for v in after["target_weights"].values()), 0.0,
                               "after a reset the account must trade again")

    def test_kill_threshold_leaves_room_below_the_10pct_limit(self):
        """issue #19：每天收盘才检查一次，阈值要比 10% 的上限早"""
        self.assertLess(risk.DRAWDOWN_KILL_THRESHOLD, 0.10)
        self.assertTrue(risk.check_drawdown_kill_switch(0.915, 1.0, False)["active"])

    def test_second_kill_switch_day_stays_flat_no_ghost_orders(self):
        """Two consecutive circuit-breaker days. Day two the account is already
        flat: no orders (a ghost book would open the opposite side) and equity
        unchanged while flat.

        Fixed synthetic prices (three names, 180 days from 2021-01-04). No
        downloaded history and nothing after the research validation window.
        """
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = self._paths(base)
            data_dir = paths["data_dir"]
            last = build_synthetic_data_dir(data_dir, n_days=180)
            paper_trade.save_state({
                **paper_trade.DEFAULT_STATE,
                "kill_switch_active": True,
                "equity": 1.0,
                "peak_equity": 1.0,
            }, paths["state_path"])

            r1 = paper_trade.run_once(**paths, skip_update=True, now=last + pd.Timedelta(hours=2))
            self.assertEqual(r1["status"], "ok")
            state1 = json.loads(paths["state_path"].read_text())
            self.assertTrue(state1["kill_switch_active"])
            self.assertTrue(all(abs(v) < 1e-12 for v in state1["positions"].values()))

            last2 = build_synthetic_data_dir(data_dir, n_days=181)
            r2 = paper_trade.run_once(**paths, skip_update=True, now=last2 + pd.Timedelta(hours=2))
            self.assertEqual(r2["status"], "ok")
            ghost = np.asarray(r2["decision"]["positions"], dtype=float)
            self.assertGreater(float(np.abs(ghost).sum()), 1e-3,
                               "fixture must have a live unconstrained book, or the regression is vacuous")
            orders2 = pd.read_csv(paths["orders_path"])
            self.assertEqual(
                len(orders2), 0,
                "day 2 of a latched circuit breaker: the paper account is already flat, "
                "so there must be no orders. Deltas from decision['positions'] would open "
                "the opposite side of the unconstrained book.\n" + orders2.to_string(index=False),
            )
            state2 = json.loads(paths["state_path"].read_text())
            self.assertEqual(state2["equity"], state1["equity"],
                             "equity must not move with the strategy while the account is flat")
            self.assertTrue(all(abs(v) < 1e-12 for v in state2["positions"].values()))
            self.assertTrue(state2["kill_switch_active"])

    def test_rejected_order_next_decision_uses_account_not_ghost(self):
        """A rejected order leaves the last confirmed holdings in place. The next
        decision's deltas start from those holdings drifted across the gap."""
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            paths = self._paths(base)
            last = build_synthetic_data_dir(paths["data_dir"], n_days=220)
            r0 = paper_trade.run_once(**paths, skip_update=True, now=last + pd.Timedelta(hours=2))
            self.assertEqual(r0["status"], "ok")
            confirmed = json.loads(paths["state_path"].read_text())

            last1 = build_synthetic_data_dir(paths["data_dir"], n_days=221)
            real_check = risk.sanity_check_gross
            risk.sanity_check_gross = lambda *a, **k: {"ok": False, "gross": 99.0, "limit": 1.0}
            try:
                rejected = paper_trade.run_once(**paths, skip_update=True,
                                                now=last1 + pd.Timedelta(hours=2))
            finally:
                risk.sanity_check_gross = real_check
            self.assertEqual(rejected["status"], "sanity_failed")
            after_reject = json.loads(paths["state_path"].read_text())
            self.assertEqual(after_reject["positions"], confirmed["positions"])
            self.assertEqual(after_reject["last_decision_time"], confirmed["last_decision_time"])
            self.assertEqual(after_reject["equity"], confirmed["equity"])

            last2 = build_synthetic_data_dir(paths["data_dir"], n_days=222)
            r2 = paper_trade.run_once(**paths, skip_update=True, now=last2 + pd.Timedelta(hours=2))
            self.assertEqual(r2["status"], "ok")
            market = paper_trade.build_market(paths["data_dir"])
            ens = paper_trade.build_ensemble(market)
            t_from = int(market.index.get_loc(pd.Timestamp(confirmed["last_decision_time"])))
            held = paper_trade.confirmed_weights(confirmed, market.symbols)
            drifted, _mult = paper_trade.mark_account_hold(
                ens, t_from, int(r2["decision"]["t_star"]), held)
            target = risk.apply_position_caps(
                r2["decision"]["weights"].copy(), per_coin_cap=risk.PER_COIN_CAP,
                gross_cap=config.MAX_LEVERAGE, net_cap=paper_trade.DEFAULT_CONFIG["max_net"])
            expected = paper_trade.build_orders(market.symbols, drifted, target)
            orders = pd.read_csv(paths["orders_path"])
            self.assertEqual(list(orders["symbol"]), list(expected["symbol"]))
            np.testing.assert_allclose(orders["delta_weight"], expected["delta_weight"], atol=1e-8)
            np.testing.assert_allclose(orders["target_weight"], expected["target_weight"], atol=1e-8)
            self.assertFalse(np.allclose(drifted, r2["decision"]["positions"], atol=1e-3))


if __name__ == "__main__":
    unittest.main()
