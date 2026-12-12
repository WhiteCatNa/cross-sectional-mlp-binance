"""backfill_archive：只用归档文件补缺口 / 补到最新（合成文件 + 假的下载函数，不联网）"""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backfill_archive as ba  # noqa: E402
from download import KCOLS  # noqa: E402


def kline_day_csv(day: str) -> bytes:
    idx = pd.date_range(day, periods=6, freq="4h")
    return helpers.klines_frame(idx, 100.0)[KCOLS].to_csv(index=False, header=False).encode()


def funding_month_csv(month: str) -> bytes:
    t = pd.date_range(month, pd.Period(month).end_time, freq="8h")
    df = pd.DataFrame({"calc_time": helpers.to_ms(t), "funding_interval_hours": 8, "last_funding_rate": 0.0001})
    return df.to_csv(index=False).encode()


class TestBackfillArchive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        idx = helpers.bar_index(10, "2026-08-01")
        hole = (idx >= "2026-08-04") & (idx < "2026-08-06")             # 缺两天
        k = helpers.klines_frame(idx, 100.0)[~hole]
        fr = helpers.standard_funding(idx)
        helpers.write_symbol(self.d, "AAAUSDT", k, funding=fr)
        self.k, self.fr = self.d / "AAAUSDT_klines.csv.gz", self.d / "AAAUSDT_funding.csv.gz"
        self.ref = idx[-1]

    def tearDown(self):
        self.tmp.cleanup()

    def test_fills_gap_from_daily_files(self):
        asked, log = [], []
        fetch = lambda url: asked.append(url) or kline_day_csv(url.rsplit("-4h-", 1)[1][:10])
        ba.fill_gaps(self.k, "AAAUSDT", ba.kline_url, KCOLS, "quote_volume", log, fetch)
        t = pd.to_datetime(pd.read_csv(self.k)["open_time"], unit="ms")
        self.assertEqual(len(t), 60)
        self.assertTrue(t.is_monotonic_increasing)
        self.assertEqual([r["filled"] for r in log], [12])
        self.assertTrue(all("data.binance.vision" in u and "/daily/klines/" in u for u in asked))

    def test_missing_archive_day_is_logged_not_invented(self):
        log = []
        ba.fill_gaps(self.k, "AAAUSDT", ba.kline_url, KCOLS, "quote_volume", log, lambda url: None)
        self.assertEqual(len(pd.read_csv(self.k)), 48)
        self.assertEqual((log[0]["missing"], log[0]["filled"]), (12, 0))

    def test_extend_to_yesterday_and_funding_to_last_full_month(self):
        today = pd.Timestamp("2026-09-03")
        n = ba.extend_klines(self.k, "AAAUSDT", today, self.ref,
                             lambda url: kline_day_csv(url.rsplit("-4h-", 1)[1][:10]))
        last = pd.to_datetime(pd.read_csv(self.k)["open_time"].max(), unit="ms")
        self.assertEqual(last, pd.Timestamp("2026-09-02 20:00"))
        self.assertGreater(n, 0)
        months = []
        ba.extend_funding(self.fr, "AAAUSDT", today, self.ref,
                          lambda url: months.append(url[-11:-4]) or funding_month_csv(url[-11:-4]))
        self.assertEqual(months, ["2026-08"])                            # 9 月还没有月度文件
        last = pd.to_datetime(pd.read_csv(self.fr)["calc_time"].max(), unit="ms")
        self.assertEqual(last, pd.Timestamp("2026-08-31 16:00"))

    def test_delisted_symbol_not_extended(self):
        far = self.ref + pd.Timedelta(days=30)
        self.assertEqual(ba.extend_klines(self.k, "AAAUSDT", far, far, lambda url: 1 / 0), 0)


if __name__ == "__main__":
    unittest.main()
