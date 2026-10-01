"""update_data 的溢价指数 / 持仓量增量更新（合成文件 + 假的下载函数，不联网）"""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import update_data  # noqa: E402
from download_extra import PCOLS  # noqa: E402


def premium_day_csv(day: str) -> bytes:
    idx = pd.date_range(day, periods=6, freq="4h")
    df = pd.DataFrame({"open_time": helpers.to_ms(idx)})
    for c in PCOLS[1:]:
        df[c] = 0.0001
    df["premium_close"] = [0.0001 * (i + 1) for i in range(6)]
    return df[PCOLS].to_csv(index=False, header=False).encode()


def metrics_day_csv(day: str) -> bytes:
    t = pd.date_range(day, periods=288, freq="5min")
    df = pd.DataFrame({"create_time": t.strftime("%Y-%m-%d %H:%M:%S"), "symbol": "AAAUSDT",
                       "sum_open_interest": range(288), "sum_open_interest_value": [10.0 * i for i in range(288)],
                       "count_toptrader_long_short_ratio": 1.5, "sum_toptrader_long_short_ratio": 1.2,
                       "count_long_short_ratio": 1.1, "sum_taker_long_short_vol_ratio": 0.9})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


class TestExtrasUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.old_dst = update_data.DST
        update_data.DST = self.d
        idx = helpers.bar_index(10, "2026-09-01")                 # 历史数据到 9 月 10 日
        helpers.write_symbol(self.d, "AAAUSDT", helpers.klines_frame(idx, 100.0),
                             premium=helpers.premium_frame(idx[:30], 0.0), metrics=helpers.metrics_frame(idx[:30]))
        self.today, self.ref = pd.Timestamp("2026-09-08"), idx[-1]

    def tearDown(self):
        update_data.DST = self.old_dst
        self.tmp.cleanup()

    def test_premium_appends_days_until_yesterday(self):
        asked = []
        fetch = lambda url: asked.append(url) or premium_day_csv(url.rsplit("-4h-", 1)[1][:10])
        added = update_data.update_premium("AAAUSDT", self.today, self.ref, fetch=fetch)
        out = pd.read_csv(self.d / "AAAUSDT_premium.csv.gz")
        # 原有 30 根到 9 月 5 日 20:00；从 9 月 5 日重下到 9 月 7 日（昨天），新增 2 天 12 根
        self.assertEqual(added, 12)
        self.assertEqual(len(asked), 3)
        self.assertEqual(pd.to_datetime(out["open_time"].max(), unit="ms"), pd.Timestamp("2026-09-07 20:00"))
        self.assertTrue(out["open_time"].is_unique and out["open_time"].is_monotonic_increasing)
        self.assertEqual(list(out.columns), ["open_time", "premium_open", "premium_high", "premium_low", "premium_close"])

    def test_metrics_bucketed_like_download_extra(self):
        fetch = lambda url: metrics_day_csv(url.rsplit("-metrics-", 1)[1][:10])
        update_data.update_metrics("AAAUSDT", self.today, self.ref, fetch=fetch)
        out = pd.read_csv(self.d / "AAAUSDT_metrics4h.csv.gz")
        out.index = pd.to_datetime(out["open_time"], unit="ms")
        row = out.loc["2026-09-07 04:00"]
        self.assertEqual(row["oi"], 95)                         # 桶内最后一条：04:00 + 47×5min
        self.assertEqual(row["n_obs"], 48)
        self.assertAlmostEqual(row["taker_ls_vol"], 0.9)

    def test_missing_day_and_delisted_symbol(self):
        added = update_data.update_premium("AAAUSDT", self.today, self.ref, fetch=lambda url: None)
        self.assertEqual(added, 0)                              # 每日文件尚未发布：不改文件
        far_ref = self.ref + pd.Timedelta(days=update_data.STALE_DAYS + 1)
        calls = []
        update_data.update_premium("AAAUSDT", self.today, far_ref, fetch=lambda url: calls.append(url))
        self.assertEqual(calls, [])                             # K 线早已截止：视为下架，不下载


if __name__ == "__main__":
    unittest.main()
