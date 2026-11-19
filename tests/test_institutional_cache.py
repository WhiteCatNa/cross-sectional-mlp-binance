from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from institutional_cache import MODELS, audit_cache, load_cached_scores


def make_caches(root: Path):
    research = root / "results/xs_moo/seeds"
    holdout = root / "results/xs_moo/holdout_lag2"
    research.mkdir(parents=True)
    holdout.mkdir(parents=True)
    # Wrong-side nonmissing values test that the splice, not availability, governs selection.
    dates = pd.to_datetime(["2025-08-30", "2025-08-31", "2025-09-01", "2025-09-02"])
    for i, model in enumerate(MODELS):
        a = pd.DataFrame({"A": [1+i, np.nan, 99, 99], "B": [2, 3, 99, 99], "C": [1]*4}, index=dates)
        b = pd.DataFrame({"C": [2]*4, "B": [88, 88, 4, np.nan], "A": [88, 88, 5+i, 6+i]}, index=dates)
        a.to_csv(research / f"scores_{model}_s0-4_lag2.csv.gz")
        b.to_csv(holdout / f"scores_{model}.csv.gz")


@pytest.fixture
def cache(tmp_path):
    make_caches(tmp_path)
    return tmp_path


def test_splice_column_order_and_no_fill(cache):
    idx = pd.date_range("2025-08-31", "2025-09-02", freq="4h", tz="UTC")
    scores = load_cached_scores(cache, ["B", "A"], idx)
    assert list(scores) == list(MODELS)
    for i, model in enumerate(MODELS):
        arr = scores[model]
        assert arr.shape == (13, 2)
        np.testing.assert_allclose(arr[0], [3, np.nan], equal_nan=True)
        assert np.isnan(arr[1:6]).all()
        np.testing.assert_allclose(arr[6], [4, 5+i])
        assert np.isnan(arr[7:12]).all()
        np.testing.assert_allclose(arr[12], [np.nan, 6+i], equal_nan=True)
    # An equivalent non-UTC timezone and naive UTC give the same scores.
    other = load_cached_scores(cache, ["B", "A"], idx.tz_convert("Asia/Shanghai"))
    naive = load_cached_scores(cache, ["B", "A"], idx.tz_localize(None))
    np.testing.assert_allclose(scores["tft"], other["tft"], equal_nan=True)
    np.testing.assert_allclose(scores["tft"], naive["tft"], equal_nan=True)


@pytest.mark.parametrize("idx", [
    pd.DatetimeIndex(["2025-09-01", "2025-09-01"]),
    pd.DatetimeIndex(["2025-09-01 04:00", "2025-09-01"]),
    pd.DatetimeIndex(["2025-09-01", "2025-09-01 08:00"]),
    pd.DatetimeIndex(["2025-09-01 01:00"]),
    pd.DatetimeIndex(["2025-09-01", None]),
])
def test_reject_invalid_grid(cache, idx):
    with pytest.raises(ValueError):
        load_cached_scores(cache, ["A"], idx)


def test_reject_bad_inputs_and_corrupt_sources(cache):
    idx = pd.date_range("2025-09-01", periods=1, freq="4h")
    with pytest.raises(ValueError, match="unique"):
        load_cached_scores(cache, ["A", "A"], idx)
    with pytest.raises(ValueError, match="missing symbols"):
        load_cached_scores(cache, ["Z"], idx)
    path = cache / "results/xs_moo/seeds/scores_tft_s0-4_lag2.csv.gz"
    df = pd.read_csv(path, index_col=0)
    pd.concat([df, df.iloc[:1]]).to_csv(path)
    with pytest.raises(ValueError, match="unique"):
        load_cached_scores(cache, ["A"], idx)
    report = audit_cache(cache, ["A"])
    assert not report["ok"]
    assert report["files"]["tft/research"]["error"]
    assert len(report["files"]) == 10


def test_audit_hash_and_coverage(cache):
    report = audit_cache(cache, ["B", "A"])
    assert report["ok"] and len(report["files"]) == 10
    item = report["files"]["tft/holdout"]
    assert len(item["sha256"]) == 64
    assert item["column_count"] == 3
    stats = item["windows"]["2025Sep_2026Aug"]
    assert stats["expected_days"] == 365
    assert stats["source_rows_present"] == 2
    assert stats["finite_cells"] == 3
    assert stats["missing_by_symbol"] == {"B": 364, "A": 363}
    assert len(stats["source_dates_missing"]) == 363


def test_reject_duplicate_header_and_non_midnight(cache):
    path = cache / "results/xs_moo/holdout_lag2/scores_stec_tft.csv.gz"
    import gzip
    with gzip.open(path, "wt") as stream:
        stream.write(",A,A\n2025-09-01,1,2\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_cached_scores(cache, ["A"], pd.date_range("2025-09-01", periods=1))
    with gzip.open(path, "wt") as stream:
        stream.write(",A\n2025-09-01 04:00,1\n")
    with pytest.raises(ValueError, match="00:00"):
        load_cached_scores(cache, ["A"], pd.date_range("2025-09-01", periods=1))


def test_missing_cache_is_error_not_retraining(cache):
    path = cache / "results/xs_moo/holdout_lag2/scores_tft.csv.gz"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load_cached_scores(cache, ["A"], pd.date_range("2025-08-31", periods=1))
    report = audit_cache(cache, ["A"])
    assert not report["ok"]
    assert report["errors"][0]["file"] == "tft/holdout"
