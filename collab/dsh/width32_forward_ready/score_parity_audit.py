"""Independent score-parity audit for every completed width32 job (read-only).

For each job: load the frozen checkpoint into TFT(24, d=32, 60) on CPU, re-run inference on its
plan.prediction_rows, sum the 7 horizons, and compare with the saved scores.npy. This is the same
check performed for 2024-01-01 in parity_check.py, extended to the whole completed matrix so the
frozen comparison cannot rest on an unverified cache.

No training, no network, no replay. One CPU thread, nice.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "roles/forward_oos_20261114"))

import pipeline as P  # noqa: E402
import torch  # noqa: E402
from xs_seq_models import TFT, predict_with  # noqa: E402

BASE = ROOT / "roles/tft_width32_20261114/runs/formal_01/jobs/tft_rank_cost_state"
PARAMS = 183009
LIMIT = None  # set to an int to sample jobs while iterating


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    _, _, cache = P.frozen_cache()  # loads features and sets torch threads
    torch.set_num_threads(1)
    jobs = sorted([d for d in BASE.glob("*/seed_*") if (d / "job.json").exists()])
    if LIMIT:
        jobs = jobs[:LIMIT]
    results, bad = [], []
    for folder in jobs:
        meta = json.loads((folder / "job.json").read_text())
        for name, expected in meta["files"].items():
            if sha(folder / name) != expected:
                raise ValueError(f"frozen artifact changed: {folder / name}")
        rows = np.asarray(meta["plan"]["prediction_rows"], dtype=int)
        model = TFT(24, d=32, n_nodes=60)
        model.load_state_dict(torch.load(folder / "state_dict.pt", map_location="cpu", weights_only=True))
        if sum(x.numel() for x in model.parameters()) != PARAMS:
            raise ValueError("parameter count mismatch")
        got = np.full((len(rows), cache["mask"].shape[1], 7), np.nan, dtype=float)
        for i, row in enumerate(rows):
            _, path = predict_with(model, cache["enhanced"], cache["mask"], np.asarray([row]), return_path=True)
            got[i] = path[0]
        saved = np.load(folder / "scores.npy", allow_pickle=False).astype(float)
        finite_ok = np.array_equal(np.isfinite(got).all(axis=-1), np.isfinite(saved))
        delta = np.abs(np.nansum(got, axis=-1) - saved)
        err = float(np.nanmax(delta)) if np.any(np.isfinite(delta)) else float("nan")
        rec = {"job": f"{folder.parent.name}/seed_{folder.name.split('_')[1]}",
               "rows": int(len(rows)), "max_abs_error": err, "finite_mask_equal": bool(finite_ok),
               "checkpoint_sha256": sha(folder / "state_dict.pt"), "scores_sha256": sha(folder / "scores.npy")}
        results.append(rec)
        if (not np.isfinite(err)) or err > 1e-6 or not finite_ok:
            bad.append(rec)
        print(f"{rec['job']}: rows={rec['rows']} err={err:.3g} mask_ok={finite_ok}", flush=True)
        del model, got
    out = {"jobs": len(results), "ok": len(results) - len(bad), "bad": bad,
           "threshold": 1e-6, "parameter_count": PARAMS, "results": results}
    (HERE / "score_parity_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: out[k] for k in ("jobs", "ok", "bad")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
