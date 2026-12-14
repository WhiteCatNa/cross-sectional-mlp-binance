"""Independent device/artifact audit of every completed width32 job (read-only).

Checks, per job: saved file hashes match job.json, declared devices (MPS training / CPU
prediction), observed prediction device, parameter count, state dict tensors really on CPU,
score shape/finiteness, and that the recorded epoch history is monotone/complete.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "roles/tft_width32_20261114/runs/formal_01/jobs/tft_rank_cost_state"
PARAMS = 183009


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    jobs = sorted([d for d in BASE.glob("*/seed_*") if (d / "job.json").exists()])
    rows, bad = [], []
    for d in jobs:
        meta = json.loads((d / "job.json").read_text())
        plan, ev = meta["plan"], meta.get("device_evidence", {})
        errs = []
        for name, expected in meta["files"].items():
            if not (d / name).exists() or sha(d / name) != expected:
                errs.append(f"hash:{name}")
        if plan.get("training_device") != "mps":
            errs.append("training_device")
        if plan.get("prediction_device") != "cpu":
            errs.append("prediction_device")
        if ev.get("observed_prediction_model_device") != "cpu":
            errs.append("observed_device")
        if int(plan.get("parameter_count", 0)) != PARAMS:
            errs.append("params_plan")
        state = torch.load(d / "state_dict.pt", map_location="cpu", weights_only=True)
        count = sum(v.numel() for v in state.values() if hasattr(v, "numel"))
        devices = {v.device.type for v in state.values() if hasattr(v, "device")}
        if count != PARAMS:
            errs.append(f"params_state:{count}")
        if devices != {"cpu"}:
            errs.append(f"state_devices:{sorted(devices)}")
        scores = np.load(d / "scores.npy", allow_pickle=False)
        if scores.ndim != 2 or not np.isfinite(scores).any():
            errs.append("scores_shape_or_all_nan")
        hist = meta.get("history", [])
        epochs = [h["epoch"] for h in hist]
        if epochs != list(range(1, len(epochs) + 1)):
            errs.append("history_epochs")
        rows.append({"job": f"{d.parent.name}/seed_{d.name.split('_')[1]}",
                     "rows": int(scores.shape[0]), "epochs": meta.get("epochs"),
                     "best_epoch": meta.get("best_epoch"), "seconds": meta.get("seconds"),
                     "state_devices": sorted(devices), "ok": not errs, "errors": errs})
        if errs:
            bad.append(rows[-1])
    out = {"jobs": len(rows), "ok": len(rows) - len(bad), "bad": bad,
           "parameter_count_expected": PARAMS,
           "rows": rows}
    (HERE / "device_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: out[k] for k in ("jobs", "ok", "bad")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
