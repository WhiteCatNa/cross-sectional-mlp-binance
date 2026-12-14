"""Small, offline smoke of the original MLP pipeline using real local bars."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end-exclusive", default="2025-01-01")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        parser.error("output already contains a completed run; choose a new directory")

    import numpy as np
    import pandas as pd
    import torch
    import config

    config.DATA_DIR = args.data_dir.resolve()
    config.MLP_EPOCHS = args.epochs
    # Set DATA_DIR before importing functions with path defaults.
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix
    from model import MLPRegressor, apply_scaler, predict, prepare_training_data, time_split_mask
    from strategy import CrossSectionalMLPStrategy

    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    started = time.perf_counter()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end_exclusive)
    if start >= end:
        parser.error("--start must precede --end-exclusive")

    print("[1/6] Reading local K-lines and funding", flush=True)
    raw = load_all_data()
    assert set(raw) == set(config.SYMBOLS), "Missing configured symbols"
    inventory = []
    for symbol, frame in raw.items():
        assert frame.index.is_unique and frame.index.is_monotonic_increasing, symbol
        assert np.isfinite(frame[["open", "high", "low", "close", "volume"]]).all().all(), symbol
        assert (frame[["open", "high", "low", "close"]] > 0).all().all(), symbol
        entry = {"symbol": symbol, "rows": len(frame), "first_utc": str(frame.index.min()),
                 "last_utc": str(frame.index.max()),
                 "non_4h_intervals": int((frame.index.to_series().diff().dropna() != pd.Timedelta(hours=4)).sum()),
                 "source_files": []}
        for kind in ("klines", "funding"):
            path = config.DATA_DIR / f"{symbol}_{kind}.csv.gz"
            assert path.is_file(), str(path)
            entry["source_files"].append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        inventory.append(entry)
    # Slice before engineering features or labels; no later observations enter this run.
    data = {s: df.loc[(df.index >= start) & (df.index < end)].copy() for s, df in raw.items()}
    data = align_dataframes(data)
    index = next(iter(data.values())).index
    assert len(index) >= 600, "Need at least 600 aligned bars for this smoke"
    assert (index.to_series().diff().dropna() == pd.Timedelta(hours=4)).all(), "Smoke window has gaps"

    print("[2/6] Engineering features and chronological splits", flush=True)
    data = build_feature_matrix(calculate_returns(data))
    cutoff = index[int(len(index) * 0.8)]
    strategy = CrossSectionalMLPStrategy(model_type="mlp")
    training = {s: df.loc[:cutoff].iloc[:-strategy.horizon] for s, df in data.items()}
    X, y, _, timestamps = prepare_training_data(training, strategy.feature_cols)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    mask = time_split_mask(timestamps, config.TRAIN_TEST_SPLIT)
    assert timestamps[mask].max() < timestamps[~mask].min()
    assert timestamps.max() < cutoff

    print(f"[3/6] Training MLP for {args.epochs} epochs on {len(config.SYMBOLS)} symbols", flush=True)
    outcome = strategy.backtest(data, train_end_date=cutoff)
    result, predictions = outcome["result"], outcome["predictions"]
    print("[4/6] Checking predictions and held-out backtest", flush=True)
    assert set(predictions) == set(data)
    assert all(len(p) and np.isfinite(p).all() for p in predictions.values())
    assert len(result.equity_curve) >= 100
    assert result.equity_curve.index.min() >= cutoff
    assert np.isfinite(result.equity_curve).all() and (result.equity_curve > 0).all()
    assert result.trades, "Smoke must exercise trade accounting"
    assert all(t["cost"] >= 0 and t["timestamp"] >= cutoff for t in result.trades)
    assert np.isfinite(list(result.metrics.values())).all()

    print("[5/6] Saving and reloading trained model", flush=True)
    checkpoint = out / "model.pt"
    torch.save({"model_state": strategy.model.state_dict(), "X_mean": torch.from_numpy(strategy.X_mean),
                "X_std": torch.from_numpy(strategy.X_std), "feature_cols": strategy.feature_cols}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = MLPRegressor(len(saved["feature_cols"]))
    restored.load_state_dict(saved["model_state"])
    sample = next(iter(data.values()))[strategy.feature_cols].dropna().iloc[:128]
    scaled = apply_scaler(sample.to_numpy(dtype=float), saved["X_mean"].numpy(), saved["X_std"].numpy())
    np.testing.assert_allclose(predict(strategy.model, scaled), predict(restored, scaled), rtol=0, atol=1e-7)

    print("[6/6] Writing isolated smoke artifacts", flush=True)
    result.equity_curve.to_csv(out / "equity_curve.csv")
    result.positions_history.to_csv(out / "positions.csv", index=False)
    pd.DataFrame(result.trades).to_csv(out / "trades.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv")
    (out / "data_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = {"status": "passed", "scope": "offline integration smoke; not a strategy performance assessment",
               "commit": commit, "python": sys.executable,
               "versions": {"numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__},
               "device": str(next(strategy.model.parameters()).device), "seed": 42,
               "data_dir": str(config.DATA_DIR), "symbols": config.SYMBOLS,
               "window_start_utc": str(index[0]), "window_end_utc": str(index[-1]),
               "aligned_bars_per_symbol": len(index), "feature_count": len(strategy.feature_cols),
               "epochs": args.epochs, "training_rows": int(mask.sum()), "early_stop_validation_rows": int((~mask).sum()),
               "train_last_feature_utc": str(timestamps[mask].max()),
               "early_stop_validation_first_utc": str(timestamps[~mask].min()),
               "held_out_first_utc": str(result.equity_curve.index.min()),
               "held_out_bars": len(result.equity_curve), "prediction_count": sum(map(len, predictions.values())),
               "checkpoint_roundtrip": "passed", "metrics": result.metrics,
               "elapsed_seconds": round(time.perf_counter() - started, 3)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
