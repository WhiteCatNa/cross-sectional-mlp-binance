"""universe_rule：每月名单只用月初之前的数据、上市天数门槛、已下架的币下架前照常参与"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import universe_rule as ur  # noqa: E402


class TestUniverseRule(unittest.TestCase):
    def setUp(self):
        days = pd.date_range("2021-01-01", "2021-12-31", freq="D")
        d = pd.DataFrame(index=days, dtype=float)
        d["OLD"] = 100.0                                   # 全年都在，成交额最低
        d["BIG"] = np.where(days < "2021-06-15", 1000.0, np.nan)     # 6 月中下架
        d["NEW"] = np.where(days >= "2021-03-01", 500.0, np.nan)     # 3 月才上市
        d.loc[days >= "2021-10-01", "OLD"] = 10_000.0      # 10 月起成交额暴增：只能影响 11 月的名单
        self.d = d

    def test_monthly_members(self):
        m = ur.monthly_members(self.d, top=2, min_days=30, start="2021-02")
        get = lambda mth: m[m.month == mth].sort_values("rank").symbol.tolist()
        self.assertEqual(get("2021-03"), ["BIG", "OLD"])            # NEW 上市不满 30 天
        self.assertEqual(get("2021-05"), ["BIG", "NEW"])
        self.assertEqual(get("2021-07"), ["NEW", "OLD"])            # BIG 已下架，自然退出
        self.assertEqual(get("2021-10"), ["NEW", "OLD"])            # 10 月的成交额还看不到
        self.assertEqual(get("2021-11")[0], "OLD")

    def test_member_mask(self):
        m = ur.monthly_members(self.d, top=2, min_days=30, start="2021-02")
        idx = pd.date_range("2021-05-31 20:00", "2022-01-01 04:00", freq="4h")
        mask = ur.member_mask(m, idx, ["OLD", "BIG", "NEW"])
        self.assertEqual(mask[0].tolist(), [False, True, True])     # 5 月最后一根
        self.assertEqual(mask[-1].tolist(), mask[-7].tolist())       # 名单之后沿用最后一个月


if __name__ == "__main__":
    unittest.main()
