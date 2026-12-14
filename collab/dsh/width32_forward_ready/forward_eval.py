"""One-shot forward evaluation of the frozen width32 candidate, per the sealed protocol.

Protocol: roles/tft_width32_20261114/protocol_forward_20261115.json (registered 2026-11-15 00:35,
sha256 6af4b68bafbefa2dd66c8014b79cc997982734b5ec434cac0fdd3b43d3a27aac). The protocol says: wait
for 18/18 jobs, use the 2026-07-01 refit's three seeds, evaluate 2026-09-01..2026-11-14 once, and
report the result whatever it is.

Modes
-----
  python3 forward_eval.py --check   # readiness only; no inference, no replay
  python3 forward_eval.py --run     # one-shot evaluation; refuses unless --check is ready

Read-only with respect to data/, the running training process and all existing ledgers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "roles/forward_oos_20261114"))

import pipeline as P  # noqa: E402

PROTOCOL = ROOT / "roles/tft_width32_20261114/protocol_forward_20261115.json"
PROTOCOL_SHA = "6af4b68bafbefa2dd66c8014b79cc997982734b5ec434cac0fdd3b43d3a27aac"
RUN_DIR = ROOT / "roles/tft_width32_20261114/runs/formal_01"
REFIT = "2026-07-01"
SEEDS = (0, 1, 2)
EXPECTED_JOBS = 18
PARAMS = 183009


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def job_folders() -> list[Path]:
    base = RUN_DIR / "jobs/tft_rank_cost_state"
    if not base.is_dir():
        return []
    return sorted([d for d in base.glob("*/seed_*") if d.is_dir() and not d.name.startswith(".")])


def check() -> dict:
    rel = {"protocol": str(PROTOCOL), "protocol_sha256": sha(PROTOCOL),
           "protocol_sha_matches": sha(PROTOCOL) == PROTOCOL_SHA}
    jobs = job_folders()
    complete = [d for d in jobs if all((d / n).exists() for n in ("job.json", "scores.npy", "state_dict.pt"))]
    refit_folders = [d for d in complete if d.parent.name == REFIT]
    feats = np.load(P.ART / "extended_features.npz", allow_pickle=True)
    ts = pd.DatetimeIndex(pd.to_datetime(feats["timestamps_ns"]))
    fwd_rows = np.flatnonzero((ts >= pd.Timestamp(P.START)) & (ts < pd.Timestamp(P.FWD_LAST_ROW)))
    inf = read_json(P.ART / "inference_receipt.json") if (P.ART / "inference_receipt.json").exists() else {}
    ready = (rel["protocol_sha_matches"] and len(complete) == EXPECTED_JOBS and len(refit_folders) == 3
             and len(fwd_rows) == 74 and bool(inf.get("status") == "passed"))
    return {"ready": ready, **rel,
            "jobs_complete": len(complete), "jobs_expected": EXPECTED_JOBS,
            "refit_folders": [d.name for d in refit_folders],
            "forward_rows": int(len(fwd_rows)),
            "width16_gate_receipt": inf.get("status"),
            "missing": ([] if ready else
                        [x for x in [
                            None if len(complete) == EXPECTED_JOBS else f"{EXPECTED_JOBS - len(complete)} width32 jobs incomplete",
                            None if len(refit_folders) == 3 else f"{REFIT} seeds missing",
                            None if len(fwd_rows) == 74 else f"forward rows {len(fwd_rows)} != 74",
                            None if inf.get("status") == "passed" else "width16 inference gate receipt missing",
                        ] if x])}


def read_json(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def run() -> dict:
    status = check()
    if not status["ready"]:
        raise SystemExit(json.dumps({"refused": status}, ensure_ascii=False, indent=2))
    import institutional_execution as ie
    import torch
    from data_loader import load_funding_rate, load_klines
    from universe import DynamicMarket
    from xs_models import ensemble_scores
    from xs_seq_models import TFT, predict_with

    P.frozen_cache()  # sets torch threads consistently with the validated width16 path
    torch.set_num_threads(1)

    abl = P.ablation_protocol()
    training_symbols = abl["training_symbols"]
    feats = np.load(P.ART / "extended_features.npz", allow_pickle=True)
    ts = pd.DatetimeIndex(pd.to_datetime(feats["timestamps_ns"]))
    mask = np.asarray(feats["mask"], dtype=bool)
    fwd_rows = np.flatnonzero((ts >= pd.Timestamp(P.START)) & (ts < pd.Timestamp(P.FWD_LAST_ROW)))
    paths = np.full((len(SEEDS), len(fwd_rows), mask.shape[1], 7), np.nan, dtype=float)
    parity = {}
    t0 = time.time()
    for si, seed in enumerate(SEEDS):
        folder = RUN_DIR / "jobs/tft_rank_cost_state" / REFIT / f"seed_{seed}"
        meta = read_json(folder / "job.json")
        for name in ("scores.npy", "state_dict.pt"):
            if sha(folder / name) != meta["files"][name]:
                raise ValueError(f"frozen width32 artifact changed: {folder / name}")
        model = TFT(24, d=32, n_nodes=60)
        state = torch.load(folder / "state_dict.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if sum(x.numel() for x in model.parameters()) != PARAMS:
            raise ValueError("unexpected width32 parameter count")
        # gate B: reproduce the saved scores on the designed prediction rows
        job_rows = np.asarray(meta["plan"]["prediction_rows"], dtype=int)
        got = np.full((len(job_rows), mask.shape[1], 7), np.nan)
        for i, row in enumerate(job_rows):
            _, path = predict_with(model, feats["enhanced"], mask, np.asarray([row]), return_path=True)
            got[i] = path[0]
        saved = np.load(folder / "scores.npy", allow_pickle=False).astype(float)
        err = float(np.nanmax(np.abs(np.nansum(got, axis=-1) - saved)))
        if not np.isfinite(err) or err > 1e-6:
            raise ValueError(f"width32 gate B failed on seed {seed}: {err}")
        parity[str(seed)] = {"rows": int(len(job_rows)), "max_abs_error": err}
        for i, row in enumerate(fwd_rows):
            _, path = predict_with(model, feats["enhanced"], mask, np.asarray([row]), return_path=True)
            paths[si, i] = path[0]
        del model, state, got
    infer_seconds = time.time() - t0

    canon = P.load_canonical_metrics()
    market = DynamicMarket(list(abl["trading_symbols"]), data_dir=P.DATA_LIVE, extras=True,
                           extras_lag_days=2, end=P.MARKET_END)
    data = {}
    for s in market.symbols:
        k = load_klines(s, P.DATA_LIVE)
        k.attrs["funding_events"] = load_funding_rate(s, P.DATA_LIVE).attrs["funding_events"]
        data[s] = k
    per_seed = [ie.horizon_weighted_scores(paths[i], gamma=1.0) for i in range(len(SEEDS))]
    ens = ensemble_scores(per_seed)
    grid = np.full((len(ts), 60), np.nan)
    grid[fwd_rows] = ens
    exec_scores = P.map_panel_to_exec(ts, training_symbols, market, grid)
    spec = {"neural_weights": {"tft": 1.0}, "factor_key": None, "neural_fraction": 1.0}
    rows = []
    for cost in (1, 2):
        rep = ie.replay(market, data, {"tft": exec_scores}, spec, P.START, P.FWD_LAST_ROW,
                        cost_multiplier=cost, band=0.005)
        common, _ = canon.equity_stats(rep.result.equity_curve, P.START, 10000.0)
        ledger = HERE / "results" / f"ledger__cost{cost}"
        ledger.mkdir(parents=True, exist_ok=True)
        rep.result.equity_curve.to_csv(ledger / "equity.csv.gz", compression="gzip")
        rep.decisions.to_csv(ledger / "decisions.csv.gz", index=False, compression="gzip")
        rows.append({"config": "width32_baseline_postproc", "cost_multiplier": cost,
                     "decision_days": int(len(rep.decisions)),
                     "sharpe": common["sharpe_ratio"], "total_return_pct": common["total_return"] * 100,
                     "annual_return_pct": common["annual_return"] * 100, "annual_vol_pct": common["volatility"] * 100,
                     "max_drawdown_pct": common["max_drawdown"] * 100,
                     "turnover_multiple": float(sum(t["value"] for t in rep.result.trades) / 10000.0)})
    out = {"protocol": str(PROTOCOL), "protocol_sha256": PROTOCOL_SHA, "refit": REFIT,
           "window": [P.START, P.FWD_LAST_ROW], "parity": parity, "infer_seconds": round(infer_seconds, 1),
           "rows": rows, "note": "one-shot; report regardless of sign"}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    pd.DataFrame(rows).to_csv(HERE / "results" / "summary.csv", index=False)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.run:
        run()
    else:
        print(json.dumps(check(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
