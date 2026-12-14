"""Tests for the P3 missing-day / retry fix in update_data.py (data_live lane only)."""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def _load():
    spec = importlib.util.spec_from_file_location("update_data_under_test", ROOT / "update_data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["update_data_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeResponse:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content


def _zip_bytes(name: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, payload)
    return buf.getvalue()


def test_fetch_daily_retries_then_succeeds():
    mod = _load()
    calls = {"n": 0}
    good = _zip_bytes("x.csv", b"open_time\n1\n")

    def fake_get(url, params=None, retries=4):
        calls["n"] += 1
        return None if calls["n"] < 3 else FakeResponse(200, good)

    mod._get = fake_get
    mod.time.sleep = lambda s: None
    data, status = mod._fetch_daily("http://example/x.zip", attempts=3)
    assert status == "ok" and data == b"open_time\n1\n"
    assert calls["n"] == 3


def test_fetch_daily_404_is_absent_not_retried():
    mod = _load()
    calls = {"n": 0}

    def fake_get(url, params=None, retries=4):
        calls["n"] += 1
        return FakeResponse(404)

    mod._get = fake_get
    data, status = mod._fetch_daily("http://example/x.zip", attempts=3)
    assert data is None and status == "absent" and calls["n"] == 1


def _make_klines(tmp_path: Path) -> pd.Timestamp:
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    last = pd.Timestamp("2026-11-10 00:00:00")
    rows = []
    for i in range(4):
        t = last - pd.Timedelta(hours=4 * (3 - i))
        rows.append([int(t.value // 10**6), 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0])
    df = pd.DataFrame(rows, columns=cols)
    with gzip.open(tmp_path / "BTCUSDT_klines.csv.gz", "wt") as f:
        df.to_csv(f, index=False)
    return last


def test_update_klines_records_failures(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "DST", tmp_path)
    last = _make_klines(tmp_path)
    mod._MISSING.clear()
    monkeypatch.setattr(mod, "_fetch_daily", lambda url, attempts=3: (None, "failed:http_500"))
    monkeypatch.setattr(mod, "_recent_klines", lambda sym, t: [])
    added = mod.update_klines("BTCUSDT", last + pd.Timedelta(days=3), last)
    assert added == 0
    assert mod._MISSING and all(m["kind"] == "klines" for m in mod._MISSING)
    assert {m["reason"] for m in mod._MISSING} == {"failed:http_500"}


def test_update_klines_absent_is_not_recorded(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "DST", tmp_path)
    last = _make_klines(tmp_path)
    mod._MISSING.clear()
    monkeypatch.setattr(mod, "_fetch_daily", lambda url, attempts=3: (None, "absent"))
    monkeypatch.setattr(mod, "_recent_klines", lambda sym, t: [])
    mod.update_klines("BTCUSDT", last + pd.Timedelta(days=3), last)
    assert mod._MISSING == []


def test_append_daily_writes_missing_report(tmp_path, monkeypatch):
    mod = _load()
    # a funding file with a last row two days before "today"
    last = pd.Timestamp("2026-11-10 00:00:00")
    with gzip.open(tmp_path / "BTCUSDT_funding.csv.gz", "wt") as f:
        pd.DataFrame({"open_time": [int(last.value // 10**6)], "funding_rate": [0.0]}).to_csv(f, index=False)
    with gzip.open(tmp_path / "BTCUSDT_klines.csv.gz", "wt") as f:
        pd.DataFrame({"open_time": [int(last.value // 10**6)]}).to_csv(f, index=False)
    mod._MISSING.clear()
    n = mod._append_daily(tmp_path / "BTCUSDT_funding.csv.gz", today=last + pd.Timedelta(days=3), ref=last,
                          url_of=lambda d: "x", parse=lambda raw: pd.DataFrame({"open_time": [1], "funding_rate": [0.0]}),
                          fetch=lambda url: None)
    assert n == 0
    assert len(mod._MISSING) == 3 and {m["kind"] for m in mod._MISSING} == {"funding"}
