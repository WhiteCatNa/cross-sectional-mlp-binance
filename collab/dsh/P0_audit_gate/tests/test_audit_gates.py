"""Tests for the P0 audit-gate fixes (2026-11-15).

Run: python3 -m pytest -q roles/code_audit_20261114/tests/test_audit_gates.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def evp():
    sys.path.insert(0, str(ROOT / "roles/strategy_optimization_20261114"))
    return _load("evp_under_test", "roles/strategy_optimization_20261114/evaluate_and_plot.py")


def _make_case(tmp_path: Path, *, error: float = 1e-9, drop_receipt: bool = False,
               hash_mismatch: bool = False):
    frozen = tmp_path / "frozen"
    job = frozen / "jobs/tft_rank_cost_state/R/seed_0"
    job.mkdir(parents=True)
    np.save(job / "scores.npy", np.zeros((2, 3), dtype=float))
    (job / "state_dict.pt").write_bytes(b"weights")
    scores_sha = _sha(job / "scores.npy")
    state_sha = _sha(job / "state_dict.pt")
    (job / "job.json").write_text(json.dumps({
        "files": {"scores.npy": scores_sha, "state_dict.pt": state_sha},
        "plan": {"prediction_rows": [0, 1]},
    }))

    root = tmp_path / "root"
    shared = root / "roles/sharpe22_collaboration_20261114/horizon_ic_01/shared/R/seed_0"
    shared.mkdir(parents=True)
    if not drop_receipt:
        (shared / "receipt.json").write_text(json.dumps({
            "plan": {"refit": "R", "seed": 0,
                     "checkpoint_sha256": ("deadbeef" if hash_mismatch else state_sha)},
            "sample_max_abs_error": error,
        }))

    out = tmp_path / "out"
    out.mkdir()
    np.savez(out / "width16_seed_paths.npz", seed_paths=np.zeros((1, 2, 3, 7), dtype=float))
    return {"frozen": frozen, "root": root, "out": out,
            "protocol": {"refits": ["R"], "seeds": [0]}}


def test_provenance_passes_on_clean_case(evp, tmp_path, monkeypatch):
    case = _make_case(tmp_path)
    monkeypatch.setattr(evp, "FROZEN_ABLATION", case["frozen"])
    monkeypatch.setattr(evp, "ROOT", case["root"])
    monkeypatch.setattr(evp, "OUT_DIR", case["out"])
    seed_paths = np.zeros((1, 2, 3, 7))
    result = evp.verify_cache_provenance(seed_paths, case["protocol"])
    assert result["status"] == "passed"
    assert result["verified_per_horizon_cpu_receipts"] == 1


def test_provenance_raises_when_receipt_missing(evp, tmp_path, monkeypatch):
    case = _make_case(tmp_path, drop_receipt=True)
    monkeypatch.setattr(evp, "FROZEN_ABLATION", case["frozen"])
    monkeypatch.setattr(evp, "ROOT", case["root"])
    monkeypatch.setattr(evp, "OUT_DIR", case["out"])
    with pytest.raises(ValueError, match="receipt missing"):
        evp.verify_cache_provenance(np.zeros((1, 2, 3, 7)), case["protocol"])


def test_provenance_raises_on_receipt_error(evp, tmp_path, monkeypatch):
    case = _make_case(tmp_path, error=1e-3)
    monkeypatch.setattr(evp, "FROZEN_ABLATION", case["frozen"])
    monkeypatch.setattr(evp, "ROOT", case["root"])
    monkeypatch.setattr(evp, "OUT_DIR", case["out"])
    with pytest.raises(ValueError, match="exceeds 1e-6"):
        evp.verify_cache_provenance(np.zeros((1, 2, 3, 7)), case["protocol"])


def test_provenance_raises_on_checkpoint_hash_mismatch(evp, tmp_path, monkeypatch):
    case = _make_case(tmp_path, hash_mismatch=True)
    monkeypatch.setattr(evp, "FROZEN_ABLATION", case["frozen"])
    monkeypatch.setattr(evp, "ROOT", case["root"])
    monkeypatch.setattr(evp, "OUT_DIR", case["out"])
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        evp.verify_cache_provenance(np.zeros((1, 2, 3, 7)), case["protocol"])


def test_classify_risk_separates_cash_from_risk_model():
    sys.path.insert(0, str(ROOT / "roles/sharpe22_collaboration_20261114/candidate_audit_01"))
    mod = _load("run_audit_under_test",
                "roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py")
    assert mod.classify_risk("baseline_16w", {}, True)["risk_model_reproduced"] == "passed"
    assert mod.classify_risk("opt_frozen_risk_control", {}, False)["risk_model_reproduced"] == "failed"
    v7 = mod.classify_risk("opt_pre24_structural_ema_vhl15", {}, False)
    assert v7 == {"risk_estimator": "ewma_invvol_15", "risk_model_reproduced": "not_applicable"}
    v8 = mod.classify_risk("opt_pre24_structural_multiscale_ema", {}, False)
    assert v8["risk_model_reproduced"] == "not_applicable"
