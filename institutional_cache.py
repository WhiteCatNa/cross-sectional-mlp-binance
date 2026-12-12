"""Load and audit the frozen lag-2 model-score caches for the institutional replay.

Timestamps without a timezone are interpreted as UTC. Source files are daily
00:00 UTC scores; no values are interpolated or carried between bars.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("stec_tft", "tft", "listnet_h7", "attn_listnet_h1", "sharpe_net_h1")
BOUNDARY = pd.Timestamp("2025-09-01", tz="UTC")
WINDOWS = (("2024", "2024-01-01", "2025-01-01"),
           ("2025_JanAug", "2025-01-01", "2025-09-01"),
           ("2025Sep_2026Aug", "2025-09-01", "2026-09-01"))


def _path(root: Path, model: str, kind: str) -> Path:
    base = Path(root) / "results" / "xs_moo"
    if kind == "research":
        return base / "seeds" / f"scores_{model}_s0-4_lag2.csv.gz"
    return base / "holdout_lag2" / f"scores_{model}.csv.gz"


def _symbols(symbols: list[str]) -> list[str]:
    symbols = list(symbols)
    if not symbols or any(not isinstance(s, str) or not s for s in symbols):
        raise ValueError("symbols must be a nonempty list of nonempty strings")
    if len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be unique")
    return symbols


def _utc_index(index: pd.DatetimeIndex, *, grid: bool) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("index must contain unique, ordered, non-NaT timestamps")
    utc = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    if grid and len(utc):
        hour = pd.Timedelta(hours=4).value
        ns = utc.as_unit("ns").asi8
        if np.any(ns % hour) or (len(ns) > 1 and np.any(np.diff(ns) != hour)):
            raise ValueError("index must be a contiguous UTC-aligned 4-hour grid")
    return utc


def _read(path: Path, symbols: list[str]) -> pd.DataFrame:
    # pandas disambiguates duplicate column names silently, so inspect first.
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    if len(header) < 2 or len(set(header[1:])) != len(header[1:]):
        raise ValueError(f"{path}: duplicate or missing score columns")
    missing = sorted(set(symbols).difference(header[1:]))
    if missing:
        raise ValueError(f"{path}: missing symbols: {missing}")
    df = pd.read_csv(path, index_col=0)
    try:
        dt = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid timestamps") from exc
    dt = _utc_index(dt, grid=False)
    if np.any(dt != dt.normalize()):
        raise ValueError(f"{path}: source timestamps must be 00:00 UTC")
    df.index = dt
    try:
        df = df.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: nonnumeric score") from exc
    if np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError(f"{path}: infinite score")
    return df


def load_cached_scores(root: Path, symbols: list[str], index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Return model arrays in requested order, with NaN outside available daily scores."""
    symbols = _symbols(symbols)
    utc = _utc_index(index, grid=True)
    before = utc < BOUNDARY
    result = {}
    for model in MODELS:
        # Both files are required even if this particular index covers one side.
        research = _read(_path(root, model, "research"), symbols)
        holdout = _read(_path(root, model, "holdout"), symbols)
        arr = np.full((len(utc), len(symbols)), np.nan)
        for use, frame in ((before, research), (~before, holdout)):
            arr[use] = frame.reindex(index=utc[use], columns=symbols).to_numpy(dtype=float)
        result[model] = arr
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coverage(frame: pd.DataFrame, symbols: list[str], start: str, end: str) -> dict:
    expected = pd.date_range(start, end, freq="D", inclusive="left", tz="UTC")
    values = frame.reindex(index=expected, columns=symbols)
    ok = np.isfinite(values.to_numpy(dtype=float))
    present = expected.isin(frame.index)
    return {
        "start_inclusive_utc": start, "end_exclusive_utc": end,
        "expected_days": len(expected), "source_rows_present": int(present.sum()),
        "source_dates_missing": [str(d.date()) for d in expected[~present]],
        "finite_cells": int(ok.sum()), "missing_cells": int(ok.size - ok.sum()),
        "days_all_requested_symbols_finite": int(ok.all(axis=1).sum()),
        "missing_by_symbol": {s: int((~ok[:, i]).sum()) for i, s in enumerate(symbols)},
    }


def _configured_universe(root: Path) -> list[str] | None:
    """Read the literal source definition without importing the downloader."""
    try:
        tree = ast.parse((root / "download.py").read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SYMBOLS" for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                if isinstance(value, list) and all(isinstance(x, str) for x in value):
                    return value
    except (OSError, SyntaxError, ValueError):
        pass
    return None


def audit_cache(root: Path, symbols: list[str]) -> dict:
    """Audit all ten files; malformed or absent files are reported individually."""
    root, symbols = Path(root), _symbols(symbols)
    universe = _configured_universe(root)
    report = {
        "ok_definition": "All ten files were readable and passed structural checks; this does not assert full score coverage or historical provenance.",
        "configured_universe_count": len(universe) if universe is not None else None,
        "boundary_utc": BOUNDARY.isoformat(), "symbols_order": symbols,
        "files": {}, "errors": [],
        "aggregation_evidence": {
            "research": "xs_moo_seeds.py specifies seeds 0-4 for these filenames and uses xs_models.ensemble_scores",
            "holdout": "nn_ew_holdout_lag.py invokes xs_moo_holdout.py with lag 2; SEEDS=range(10), using xs_models.ensemble_scores",
            "method": "xs_models.ensemble_scores cross-sectionally z-scores each seed at each time and takes a NaN-aware mean, retaining the first seed's finite mask",
            "caveat": "Generator code and filenames document intended provenance; aggregate scores alone cannot establish seed identities, training chronology, or historical point-in-time availability.",
        },
        "training_context": "Generator prepare() uses download.SYMBOLS; that source lists 60 symbols. Cache columns corroborate the panel, but do not independently prove the actual training inputs. This replay selects requested columns after scoring, not a native 60-symbol portfolio.",
        "limitations": ["History has previously been inspected; this is not a fresh untouched holdout.",
                        "No per-seed predictions are present in these aggregate score files; no seed replications or statistical significance can be inferred.",
                        "Scores and current code alone cannot prove that training preceded each historical prediction."],
        "evidence_files": {},
    }
    for name in ("xs_moo_seeds.py", "nn_ew_holdout_lag.py", "xs_moo_holdout.py", "xs_models.py", "xs_seq_study.py", "xs_nn_study.py", "nn_core.py", "download.py"):
        p = root / name
        report["evidence_files"][name] = {"sha256": _sha256(p)} if p.is_file() else {"missing": True}
    for model in MODELS:
        for kind in ("research", "holdout"):
            path = _path(root, model, kind)
            key = f"{model}/{kind}"
            entry = {"path": str(path.relative_to(root)), "model": model, "kind": kind}
            report["files"][key] = entry
            try:
                entry["sha256"] = _sha256(path)
                entry["size_bytes"] = path.stat().st_size
                frame = _read(path, symbols)
                entry.update({"rows": len(frame), "column_count": len(frame.columns),
                              "columns": list(frame.columns),
                              "first_timestamp_utc": frame.index[0].isoformat() if len(frame) else None,
                              "last_timestamp_utc": frame.index[-1].isoformat() if len(frame) else None})
                entry["columns_match_configured_universe_in_order"] = (list(frame.columns) == universe if universe is not None else None)
                entry["windows"] = {label: _coverage(frame, symbols, lo, hi)
                                    for label, lo, hi in WINDOWS
                                    if (kind == "research") == (pd.Timestamp(lo, tz="UTC") < BOUNDARY)}
                cp_dir = path.parent
                pattern = (f"ckpt_{model}_*_s0-4_lag2.npy" if kind == "research"
                           else f"ckpt_{model}_*.npy")
                entry["matching_checkpoint_files"] = sorted(p.name for p in cp_dir.glob(pattern))
            except (OSError, ValueError, TypeError, EOFError, StopIteration) as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                report["errors"].append({"file": key, "error": entry["error"]})
    report["ok"] = not report["errors"]
    return report
