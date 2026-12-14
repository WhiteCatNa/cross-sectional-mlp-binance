"""Hermetic tests for universe.DynamicMarket / ensemble_strategy.Ensemble.

Everything here runs against small, fully-synthetic data directories built by
``tests/helpers.py`` — nothing under the real project's ``data/`` or
``data_live/`` is ever read, and no project script is invoked as ``__main__``
(only classes/functions are imported and called directly).

Recommended invocation (see integration notes for why ``-m`` matters):

    cd <project_root> && python3 -m pytest -q tests
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `import helpers` under any runner
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for the project modules below
import config_rl as config  # noqa: E402
from universe import DynamicMarket, MAX_GAP  # noqa: E402
from ensemble_strategy import Ensemble, metrics, H  # noqa: E402

LOOKBACK = config.LOOKBACK_BARS  # 180


# ===========================================================================
# 1. No look-ahead
# ===========================================================================
class TestNoLookahead(unittest.TestCase):
    """target_weights(t) must depend only on data at or before bar t."""

    def test_target_weights_unaffected_by_future_data(self):
        n_days = 300
        symbols = ["AAAUSDT", "BBBUSDT"]
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            d1, d2 = Path(d1), Path(d2)
            idx = None
            for i, sym in enumerate(symbols):
                idx = helpers.simple_symbol(d1, sym, n_days=n_days, phase=1.7 * i,
                                            drift=0.0002 * (1 - 2 * i), funding_rate=0.0001 * (1 + i))
            t = 6 * 200  # day 200: well past the 150-day eligibility floor, far from either end
            cutoff_ms = int((idx[t] - pd.Timestamp(0)) // pd.Timedelta("1ms"))

            for sym in symbols:  # start from an identical copy, then corrupt only the future
                k = pd.read_csv(d1 / f"{sym}_klines.csv.gz")
                future_k = k["open_time"] > cutoff_ms
                k.loc[future_k, ["open", "high", "low", "close"]] *= 7.3
                k.loc[future_k, "quote_volume"] *= 11.0
                (d2 / f"{sym}_klines.csv.gz").parent.mkdir(parents=True, exist_ok=True)
                k.to_csv(d2 / f"{sym}_klines.csv.gz", index=False)

                f = pd.read_csv(d1 / f"{sym}_funding.csv.gz")
                future_f = f["calc_time"] > cutoff_ms
                f.loc[future_f, "last_funding_rate"] += 0.05
                f.to_csv(d2 / f"{sym}_funding.csv.gz", index=False)

            m1 = DynamicMarket(symbols, data_dir=d1)
            m2 = DynamicMarket(symbols, data_dir=d2)
            self.assertTrue((m1.index == m2.index).all(), "corrupting only future rows must not shift the grid")

            kw = dict(cost="tiered", min_dqv=50e6, band=0.005, target_vol=0.20, smooth=0.5, max_net=0.5)
            w1, E1 = Ensemble(m1, **kw).target_weights(t)
            w2, E2 = Ensemble(m2, **kw).target_weights(t)
            np.testing.assert_array_equal(E1, E2)
            np.testing.assert_allclose(w1, w2, atol=1e-12)
            self.assertGreater(np.abs(w1).sum(), 0.0, "sanity: the decision should be non-trivial")


# ===========================================================================
# 2. Accounting identity
# ===========================================================================
class TestAccountingIdentity(unittest.TestCase):
    """net (as reported by Ensemble.run) must equal w.ret - w.funding - turnover*cost,
    for weights obtained independently through the public API."""

    def setUp(self):
        self.n_days = 270  # >= ~260 days per the task's guidance (150d eligibility + 60d context + margin)
        self.idx = helpers.bar_index(self.n_days)
        self.close = {
            "AAAUSDT": helpers.deterministic_close(len(self.idx), level=100, drift=0.0002, wiggle=0.02, phase=0.0),
            "BBBUSDT": helpers.deterministic_close(len(self.idx), level=50, drift=-0.00015, wiggle=0.025, phase=2.1),
            "CCCUSDT": helpers.deterministic_close(len(self.idx), level=25, drift=0.0001, wiggle=0.018, phase=1.1),
        }
        # Time-varying deterministic funding across mixed 8h / 4h cadences (Issue #13):
        # non-constant per-settlement rates ensure any 1-bar window shift changes the expected sum.
        self.funding_spec = {
            "AAAUSDT": (8, 0.00012, 0.00009, 0.3, 1.5e-7),
            "BBBUSDT": (8, -0.00008, 0.00007, 1.7, -1.2e-7),
            "CCCUSDT": (4, 0.00005, 0.00006, 2.9, 1.0e-7),
        }
        self.tmpdir = tempfile.TemporaryDirectory()
        d = Path(self.tmpdir.name)
        for sym, c in self.close.items():
            kl = helpers.klines_frame(self.idx, c, 1e8)
            every_h = self.funding_spec[sym][0]
            step = every_h // helpers.BAR_HOURS
            bars = np.arange(0, len(self.idx), step)
            rates = np.array([self._settlement_rate(sym, int(i)) for i in bars], dtype=float)
            fu = helpers.standard_funding(self.idx, lambda _sub, r=rates: r, every_hours=every_h)
            helpers.write_symbol(d, sym, kl, fu)
        self.market = DynamicMarket(list(self.close), data_dir=d)
        self.symbols = self.market.symbols
        self.kw = dict(cost="flat", band=0.0, target_vol=0.20, smooth=0.5, max_net=None)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _settlement_rate(self, sym: str, bar_i: int) -> float:
        _, base, amp, phase, slope = self.funding_spec[sym]
        return float(base + amp * np.sin(bar_i / 11.0 + phase) + slope * bar_i)

    def _expected_fund(self, t, lo_offset: int = 1):
        """Sum of funding settlements landing on bars t+lo_offset .. t+lo_offset+H-1."""
        out = np.zeros(len(self.symbols))
        for j, sym in enumerate(self.symbols):
            step = self.funding_spec[sym][0] // helpers.BAR_HOURS
            for i in range(t + lo_offset, t + lo_offset + H):
                if i % step == 0:
                    out[j] += self._settlement_rate(sym, i)
        return out

    def _expected_ret(self, t):
        return np.array([self.close[sym][t + H] / self.close[sym][t] - 1 for sym in self.symbols])

    def _check_row(self, ens, t, w, pos, net, turnover, cost):
        dw = np.abs(w - pos)
        self.assertAlmostEqual(turnover, dw.sum(), places=9)
        fee_vec = ens.cost_rate(t)
        self.assertAlmostEqual(cost, float(dw @ fee_vec), places=9)
        expected_fund = self._expected_fund(t, lo_offset=1)
        shifted_left = self._expected_fund(t, lo_offset=0)
        self.assertFalse(
            np.allclose(expected_fund, shifted_left, atol=1e-9),
            "sanity: time-varying funding must distinguish [t+1..t+H] from shifted [t..t+H-1]",
        )
        expected_net = float(w @ self._expected_ret(t) - w @ expected_fund - cost)
        self.assertAlmostEqual(net, expected_net, places=9)

    def test_first_decision_no_smoothing_no_prior_position(self):
        """The very first decision Ensemble.run ever makes (prev_w=None, pos=0)."""
        ens = Ensemble(self.market, **self.kw)
        t0 = 900  # exactly the 150-day eligibility boundary for both (common) start date
        self.assertEqual((t0 - LOOKBACK) % H, 0, "t0 must sit on the run() decision grid")
        df = ens.run((self.idx[t0 - 1], self.idx[t0 + H]))
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        w = ens.last_weights
        self.assertTrue(np.any(w != 0), "sanity: first-ever decision should not be degenerate")
        self._check_row(ens, t0, w, np.zeros(len(self.symbols)), row["net"], row["turnover"], row["cost"])

    def test_mid_history_decision_with_smoothing_and_drifted_position(self):
        """A later, 'ordinary' decision: smoothing active and a realistically-drifted prior position."""
        t2 = 900 + H * 10
        self.assertEqual((t2 - LOOKBACK) % H, 0)
        ens_a = Ensemble(self.market, **self.kw)
        ens_a.run((None, self.idx[t2 + H - 1]))          # state entering t2 (pos drifted by realized returns)
        prev_w, pos = ens_a.last_weights, ens_a.last_positions

        ens_b = Ensemble(self.market, **self.kw)
        df_b = ens_b.run((None, self.idx[t2 + 2 * H - 1]))  # completes t2's own holding period too
        w2 = ens_b.last_weights
        row = df_b.iloc[-1]
        self.assertAlmostEqual(row["timestamp"], self.market.index[t2])
        self.assertTrue(np.any(pos != 0), "sanity: there should be a real prior position to drift")
        self._check_row(ens_b, t2, w2, pos, row["net"], row["turnover"], row["cost"])
        # and the smoothing formula itself, independently:
        target, E = ens_b.target_weights(t2)
        expected_w2 = 0.5 * np.nan_to_num(target) + 0.5 * prev_w
        expected_w2[~E] = 0.0
        np.testing.assert_allclose(w2, expected_w2, atol=1e-9)

    def test_funding_window_excludes_entry_bar_t_and_includes_exit_bar_t_plus_H(self):
        """Explicitly verify boundary settlements at t (excluded), t+H (included), and t+H+1 (excluded)
        across both 8h and 4h funding cadences."""
        t0 = 900
        self.assertEqual((t0 - LOOKBACK) % H, 0)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sym, every_h, spike_t, spike_end, spike_after in (
                ("AAAUSDT", 8, 0.050, 0.0031, 0.070),
                ("CCCUSDT", 4, 0.040, 0.0023, 0.060),
            ):
                kl = helpers.klines_frame(self.idx, self.close[sym], 1e8)
                step = every_h // helpers.BAR_HOURS
                bars = np.arange(0, len(self.idx), step)
                rates = np.zeros(len(bars), dtype=float)
                pos_map = {int(b): k for k, b in enumerate(bars)}
                rates[pos_map[t0]] = spike_t
                rates[pos_map[t0 + H]] = spike_end
                # Post-exit boundary: t0+H+1 for 4h cadence, t0+H+2 for 8h cadence
                after_bar = t0 + H + step
                rates[pos_map[after_bar]] = spike_after
                fu = helpers.standard_funding(self.idx, lambda _sub, r=rates: r, every_hours=every_h)
                helpers.write_symbol(d, sym, kl, fu)

            m = DynamicMarket(["AAAUSDT", "CCCUSDT"], data_dir=d)
            ens = Ensemble(m, cost="flat", band=0.0, target_vol=0.20, smooth=1.0, max_net=None, budget={"trend": 1})
            captured = []
            df = ens.run((self.idx[t0 - 1], self.idx[t0 + H]), on_step=lambda **kw: captured.append(kw))
            self.assertEqual(len(df), 1)
            self.assertEqual(len(captured), 1)
            step_rec = captured[0]
            self.assertEqual(step_rec["t"], t0)
            # Only the exit-bar settlement (t0 + H) should be included; t0 and post-exit spikes must be excluded
            np.testing.assert_allclose(step_rec["fund"], [0.0031, 0.0023], atol=1e-12)
            expected_ret = np.array([self.close[s][t0 + H] / self.close[s][t0] - 1 for s in m.symbols])
            w = step_rec["w"]
            self.assertTrue(np.any(w != 0), "sanity: non-zero weights required to verify funding impact on net")
            cost = float(np.abs(w) @ ens.cost_rate(t0))
            expected_net = float(w @ expected_ret - w @ np.array([0.0031, 0.0023]) - cost)
            self.assertAlmostEqual(df["net"].iloc[0], expected_net, places=9)


# ===========================================================================
# 3. Delisting: closed after the last bar, never re-entered
# ===========================================================================
class TestDelisting(unittest.TestCase):
    def test_delisted_coin_forced_flat_and_never_reentered(self):
        n_days_full, delist_day, zombie_days = 400, 250, 15
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "AAAUSDT", n_days=n_days_full, drift=0.00003, wiggle=0.01)
            idx_full = helpers.bar_index(n_days_full)
            n_real = delist_day * helpers.BARS_PER_DAY
            bbb_close_real = helpers.deterministic_close(n_real, level=100, drift=0.0007, wiggle=0.01)
            n_zombie = zombie_days * helpers.BARS_PER_DAY
            bbb_close = np.concatenate([bbb_close_real, np.full(n_zombie, bbb_close_real[-1])])
            bbb_qv = np.concatenate([np.full(n_real, 1e8), np.zeros(n_zombie)])  # trailing zombie K-lines
            bbb_idx = idx_full[: n_real + n_zombie]
            kl = helpers.klines_frame(bbb_idx, bbb_close, bbb_qv)
            fu = helpers.standard_funding(bbb_idx, 0.0001)
            helpers.write_symbol(d, "BBBUSDT", kl, fu)

            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)
            bbb = market.symbols.index("BBBUSDT")
            last_alive = int(np.flatnonzero(market.alive[:, bbb])[-1])
            self.assertEqual(last_alive, n_real - 1, "zombie (zero-volume) rows must not count as alive")

            n_before = (last_alive - LOOKBACK) // H
            t_pre = LOOKBACK + H * n_before
            t_post = [t_pre + H, t_pre + 2 * H, t_pre + 3 * H]

            ens = Ensemble(market, cost="tiered", min_dqv=50e6, band=0.0, smooth=0.5,
                           target_vol=0.20, max_net=None, budget={"trend": 1})

            def state_through(t_incl):
                # end must be >= index[t_incl + H] for run()'s (hi = searchsorted(end,'right') - H)
                # to land in (t_incl, t_incl + H], so that t_incl itself is the last processed row.
                ens.run((None, market.index[t_incl + H]))
                return ens.last_weights.copy(), ens.last_positions.copy()

            w_pre, _ = state_through(t_pre)
            _, E_pre = ens.target_weights(t_pre)
            self.assertTrue(E_pre[bbb])
            self.assertGreater(abs(w_pre[bbb]), 0.03, "BBB should hold a meaningful position before delisting")

            for t in t_post:
                w, pos = state_through(t)
                _, E = ens.target_weights(t)
                self.assertFalse(E[bbb], f"BBB must be ineligible at bar {t}")
                self.assertEqual(w[bbb], 0.0, f"BBB weight must be forced flat at bar {t} despite smoothing")
                self.assertEqual(pos[bbb], 0.0)

            t, T = t_post[-1], market.T
            checked = 0
            while t + H <= T - 1:
                _, E_t = ens.target_weights(t)
                self.assertFalse(E_t[bbb], f"BBB re-entered eligibility at bar {t}")
                t += H
                checked += 1
            self.assertGreater(checked, 10, "sanity: should have scanned well past delisting")


# ===========================================================================
# 4. Zero-volume bars treated as missing (not as flat real trading)
# ===========================================================================
class TestZeroVolumeMissing(unittest.TestCase):
    def test_zero_volume_gap_is_missing_not_flat(self):
        n_days = 300
        idx = helpers.bar_index(n_days)
        close_a = helpers.deterministic_close(len(idx), drift=0.0002, wiggle=0.02)
        qv_a = np.full(len(idx), 1e8)
        short_start, short_len = 6 * 200, 3   # < MAX_GAP: should be forward-filled
        long_start, long_len = 6 * 220, 10    # > MAX_GAP: fill runs out partway through
        qv_a[short_start: short_start + short_len] = 0.0
        qv_a[long_start: long_start + long_len] = 0.0

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.write_symbol(d, "AAAUSDT", helpers.klines_frame(idx, close_a, qv_a),
                                 helpers.standard_funding(idx, 0.0001))
            helpers.simple_symbol(d, "BBBUSDT", n_days=n_days, phase=1.0)  # healthy companion
            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)
            a = market.symbols.index("AAAUSDT")

            for i in range(short_start, short_start + short_len):
                self.assertFalse(market.alive[i, a], f"zero-volume bar {i} must not be alive")
                self.assertFalse(market.eligible(i)[a])
            for i in range(long_start, long_start + long_len):
                self.assertFalse(market.alive[i, a])
                self.assertFalse(market.eligible(i)[a])

            last_good = close_a[short_start - 1]
            for i in range(short_start, short_start + short_len):
                self.assertAlmostEqual(market.close[i, a], last_good, places=9,
                                       msg="a short gap must be forward-filled, not left at the (missing) raw price")

            resume = short_start + short_len
            self.assertTrue(market.alive[resume, a])
            self.assertTrue(market.eligible(resume)[a], "eligibility must recover once trading resumes (unlike delisting)")

            for i in range(long_start, long_start + MAX_GAP):
                self.assertFalse(np.isnan(market.close[i, a]), f"bar {i} is within MAX_GAP and must be filled")
            for i in range(long_start + MAX_GAP, long_start + long_len):
                self.assertTrue(np.isnan(market.close[i, a]), f"bar {i} exceeds MAX_GAP and must be NaN")
            resume2 = long_start + long_len
            self.assertTrue(market.alive[resume2, a])
            self.assertFalse(np.isnan(market.close[resume2, a]))

            # the short gap must not corrupt the 60-day momentum window shortly after it heals
            ens = Ensemble(market, cost="tiered", min_dqv=50e6)
            t_check = resume + 6 * 5
            c = ens.context(t_check)
            self.assertIn(a, c["idx"], "a healed short gap should not permanently exclude the symbol")


# ===========================================================================
# 5. 2h funding settlements summed into 4h buckets
# ===========================================================================
class TestFundingBuckets(unittest.TestCase):
    def test_two_settlements_in_one_4h_bucket_are_summed(self):
        idx = helpers.bar_index(60)
        close = helpers.deterministic_close(len(idx))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            calc_times = pd.DatetimeIndex([idx[100], idx[100] + pd.Timedelta("2h"), idx[101]])
            fu = helpers.funding_frame(helpers.to_ms(calc_times), [0.0001, 0.00015, 0.0002])
            helpers.write_symbol(d, "AAAUSDT", helpers.klines_frame(idx, close, 1e8), fu)
            market = DynamicMarket(["AAAUSDT"], data_dir=d)

            self.assertAlmostEqual(market.funding[100, 0], 0.00025, places=12,
                                   msg="two 2h settlements inside bar 100's bucket must be SUMMED")
            self.assertAlmostEqual(market.funding[101, 0], 0.0002, places=12)
            # 没有覆盖的桶保持 NaN，不再整列填 0。最后一笔结算之后不足 8h 的那根（bar 102）仍是合法的 0。
            self.assertEqual(market.funding[102, 0], 0.0)
            self.assertTrue(np.isnan(market.funding[99, 0]))
            self.assertTrue(np.isnan(market.funding[103, 0]))


# ===========================================================================
# 6. Band no-trade logic
# ===========================================================================
class TestBandLogic(unittest.TestCase):
    def test_small_changes_kept_large_changes_traded(self):
        n_days = 60
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # flat price + no funding => ar=0, fund=0 exactly; cost_rate is also monkeypatched to 0,
            # so pos drifts EXACTLY to the previous w (no arithmetic noise to reason about).
            idx = helpers.bar_index(n_days)
            flat = np.full(len(idx), 100.0)
            helpers.write_symbol(d, "AAAUSDT", helpers.klines_frame(idx, flat, 1e8))
            helpers.write_symbol(d, "BBBUSDT", helpers.klines_frame(idx, flat, 1e8))
            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)

            ens = Ensemble(market, cost="flat", smooth=1.0, band=0.02, max_net=None, target_vol=0.20)
            ens.cost_rate = lambda t: np.zeros(ens.N)
            targets = [np.array([0.10, -0.10]), np.array([0.101, -0.099]),
                      np.array([0.14, -0.06]), np.array([0.141, -0.061])]
            E_all = np.array([True, True])
            state = {"i": 0}

            def fake_target_weights(t):
                i = state["i"]
                state["i"] += 1
                return targets[i].copy(), E_all.copy()

            ens.target_weights = fake_target_weights
            lo = LOOKBACK
            df = ens.run((None, market.index[lo + 4 * H]))  # exactly 4 decisions: lo, lo+H, lo+2H, lo+3H
            self.assertEqual(len(df), 4)

            self.assertAlmostEqual(df["turnover"].iloc[0], 0.20, places=9)   # 0 -> (0.10,-0.10): full trade
            self.assertAlmostEqual(df["turnover"].iloc[1], 0.0, places=9)   # delta 0.001 < band: no trade
            self.assertAlmostEqual(df["turnover"].iloc[2], 0.08, places=9)   # delta 0.04 >= band: full trade
            self.assertAlmostEqual(df["turnover"].iloc[3], 0.0, places=9)   # delta 0.001 < band: no trade
            self.assertTrue(np.allclose(ens.last_positions, [0.14, -0.06]))


# ===========================================================================
# 7. cap_net keeps |net| <= max_net
# ===========================================================================
class TestCapNet(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "AAAUSDT", n_days=200)
            helpers.simple_symbol(d, "BBBUSDT", n_days=200, phase=1.0)
            self.market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)

    def test_long_side_scaled_down_to_the_cap(self):
        ens = Ensemble(self.market, max_net=0.3)
        w = np.array([0.5, 0.5, -0.1])
        capped = ens.cap_net(w.copy())
        np.testing.assert_allclose(capped, [0.2, 0.2, -0.1], atol=1e-12)
        self.assertAlmostEqual(capped.sum(), 0.3, places=12)

    def test_short_side_scaled_down_to_the_cap(self):
        ens = Ensemble(self.market, max_net=0.3)
        w = np.array([-0.5, -0.5, 0.1])
        capped = ens.cap_net(w.copy())
        np.testing.assert_allclose(capped, [-0.2, -0.2, 0.1], atol=1e-12)
        self.assertAlmostEqual(capped.sum(), -0.3, places=12)

    def test_within_cap_is_a_no_op(self):
        ens = Ensemble(self.market, max_net=0.5)
        w = np.array([0.1, -0.2, 0.05])
        np.testing.assert_allclose(ens.cap_net(w.copy()), w, atol=1e-12)

    def test_max_net_none_is_a_no_op(self):
        ens = Ensemble(self.market, max_net=None)
        w = np.array([2.0, -0.1, 5.0])
        np.testing.assert_allclose(ens.cap_net(w.copy()), w, atol=1e-12)


# ===========================================================================
# 8. eligible() rejects < 150 days history OR low liquidity
# ===========================================================================
class TestEligibility(unittest.TestCase):
    def test_history_and_liquidity_thresholds(self):
        n_days = 260  # >= ~260 days per the task's guidance (150d eligibility + 60d context + margin)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "HIQUSDT", n_days=n_days, quote_volume=1e8)   # ample liquidity
            helpers.simple_symbol(d, "LOQUSDT", n_days=n_days, quote_volume=1e5)   # far below the lowest tier
            market = DynamicMarket(["HIQUSDT", "LOQUSDT"], data_dir=d)
            hiq, loq = market.symbols.index("HIQUSDT"), market.symbols.index("LOQUSDT")

            self.assertFalse(market.eligible(6 * 100)[hiq], "< 150 days history must be ineligible even with ample liquidity")
            self.assertFalse(market.eligible(6 * 150 - 1)[hiq], "one bar short of 150 days must still be ineligible")
            self.assertTrue(market.eligible(6 * 150)[hiq], "exactly 150 days history must be eligible (ample liquidity)")

            t_late = 6 * 230
            self.assertTrue(market.eligible(t_late)[hiq], "ample history + ample liquidity -> eligible")
            self.assertFalse(market.eligible(t_late)[loq], "ample history but liquidity far below the lowest tier -> ineligible")
            self.assertTrue(np.isnan(market.slippage(t_late)[loq]))


# ===========================================================================
# 9. metrics() annualisation
# ===========================================================================
class TestMetricsAnnualisation(unittest.TestCase):
    def test_constant_positive_return_series(self):
        r, n = 0.001, 100
        ppy = 365 * 6 / H
        net = np.full(n, r)
        df = pd.DataFrame({"net": net, "turnover": np.zeros(n), "cost": np.zeros(n),
                           "gross": np.ones(n), "n_eligible": np.full(n, 5), "n_held": np.full(n, 2)})
        m = metrics(df)
        eq_last = (1 + r) ** n
        years = n / ppy
        # NOTE (observed, not idealised): np.full(n, r).std() is generally NOT bit-exact 0.0 even
        # though every element is bit-identical, because mean() of n identical floats need not equal
        # that float exactly (summation rounding) -- e.g. np.full(100, 0.001).std() == 2.17e-19 here.
        # metrics()'s `sd > 0` guard therefore does not always treat a constant series as degenerate;
        # we assert against whichever branch the current code actually takes, not an idealised one.
        sd = net.std()
        self.assertLess(sd, 1e-15, "sanity: residual std of a bit-identical series must be at float noise level")
        self.assertAlmostEqual(m["total_return"], eq_last - 1, places=9)
        self.assertAlmostEqual(m["annual_return"], eq_last ** (1 / years) - 1, places=9)
        if sd > 0:
            self.assertAlmostEqual(m["sharpe_ratio"], net.mean() / sd * np.sqrt(ppy), places=6)
        else:
            self.assertEqual(m["sharpe_ratio"], 0.0)
        self.assertEqual(m["max_drawdown"], 0.0, "equity is non-decreasing: running peak == equity throughout")
        self.assertAlmostEqual(m["volatility"], sd * np.sqrt(ppy), places=9)
        self.assertEqual(m["calmar"], 0.0, "mdd == 0 (not < 0) must hit the explicit zero-guard")
        self.assertAlmostEqual(m["avg_turnover"], 0.0, places=12)
        self.assertAlmostEqual(m["avg_gross"], 1.0, places=12)

    def test_constant_negative_return_series(self):
        r, n = -0.001, 80
        ppy = 365 * 6 / H
        df = pd.DataFrame({"net": np.full(n, r), "turnover": np.zeros(n), "cost": np.zeros(n),
                           "gross": np.ones(n), "n_eligible": np.full(n, 5), "n_held": np.full(n, 2)})
        m = metrics(df)
        eq = np.cumprod(1 + df["net"].values)
        expected_mdd = eq[-1] - 1  # monotonically declining -> the running peak is always 1.0
        self.assertAlmostEqual(m["max_drawdown"], expected_mdd, places=9)
        self.assertLess(m["max_drawdown"], 0.0)
        expected_calmar = m["annual_return"] / abs(expected_mdd)
        self.assertAlmostEqual(m["calmar"], expected_calmar, places=9)


if __name__ == "__main__":
    unittest.main()
