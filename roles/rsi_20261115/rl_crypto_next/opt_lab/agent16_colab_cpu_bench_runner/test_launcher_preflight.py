"""Lightweight (<5s, Cloud-Rule-V4 Compliant) Preflight & Unit Tests for Opt-16 Colab Harness.

ZERO heavy backtests, ZERO real bundle loads, ZERO real Colab CLI invocations!
Verifies:
  1. `compile()` preflight for launcher, remote runner, and BOTH `include_data=True` & `include_data=False` bootstraps.
  2. Strict auto-discovery across `opt_lab/agent{01..18}_*/` + `<= 2026-09-01` lockbox/credential firewall.
  3. Minimal code tar (`include_data=False`) isolated `/tmp` `CLEAN_IMPORT_CLOSURE_OK` preflight + auto cleanup.
  4. Mocked Colab CLI transport: `colab exec -s <sess> -f <script>`, 3 MB chunked upload, `--reuse-session`,
     SHA-256 verified chunked download + tamper rejection, automatic `/tmp` cleanup, and immediate session release.
  5. Synthetic 96h x 4-coin mathematical verification of UTC 4h-compounded Sharpe & atomic JSON + SHA-256 report.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115 import ROOT
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner import (
    ALLOWED_FROZEN_BUNDLES,
    MAX_ALLOWED_DATE_ISO,
    REPORT_JSON_NAME,
    REPORT_SHA256_NAME,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.colab_optlab_verify_launcher import (
    OUT_REPORT_REL,
    REMOTE_DONE_SENTINEL,
    TempFileTracker,
    build_remote_optlab_bootstrap_script,
    download_file_chunked_verified,
    plan_optlab_tar_members,
    run_colab_optlab_verify,
    run_local_preflight,
    upload_file_chunked,
    validate_arcname,
    verify_downloaded_optlab_report,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
    _extract_cpu_cli_commands,
    atomic_write_json_with_sha256,
    audit_spec_data_firewall,
    compound_returns_to_utc_freq,
    compute_1h_and_utc_4h_compounded_metrics,
    discover_optlab_assets,
    run_optlab_spec_suite,
)


def test_compile_preflight_both_include_data_modes() -> None:
    """Both `include_data=False` and `include_data=True` remote bootstrap scripts must compile cleanly."""
    for inc in (False, True):
        src = build_remote_optlab_bootstrap_script(
            archive_name='optlab_data.tar.gz' if inc else 'optlab_code.tar.gz',
            out_tar_name='optlab_outputs.tar.gz',
            include_data=inc,
            agents_csv='agent04,agent05',
        )
        code_obj = compile(src, f'<remote_optlab_include_data_{inc}>', 'exec')
        assert code_obj is not None
        assert REMOTE_DONE_SENTINEL in src
        assert f'INCLUDE_DATA = {inc!r}' in src


def test_auto_discovery_and_spec_firewall() -> None:
    """Auto-discovery finds sibling `agent{01..18}_*/` specs & tests and enforces `<= 2026-09-01` firewall."""
    disc = discover_optlab_assets(ROOT)
    assert len(disc['agents']) >= 10
    assert len(disc['test_files']) >= 10
    assert any(a['agent'] == 'agent16_colab_cpu_bench_runner' for a in disc['agents'])
    for sp in disc['specs']:
        assert sp['valid_json'] is True, f"Invalid spec JSON: {sp}"
        assert sp['firewall_ok'] is True, f"Spec failed firewall: {sp}"


def test_strict_allowlist_and_date_ceiling_firewall_rejects_violations() -> None:
    """Positive allowlist & date ceiling must reject dates > 2026-09-01, .git, creds, traversal, and rogue npzs."""
    # Allowed canonical <= 2026-09-01 bundles pass when include_data=True, fail when include_data=False
    for bkey, arc in ALLOWED_FROZEN_BUNDLES.items():
        assert validate_arcname(arc, include_data=True) == [], f'Allowed bundle rejected: {bkey} -> {arc}'
        assert len(validate_arcname(arc, include_data=False)) > 0, f'Code-only allowed npz: {arc}'

    # Reject forbidden paths in BOTH modes
    bad_paths = [
        '.git/config',
        'roles/rsi_20261115/.env',
        'roles/rsi_20261115/client_secret.json',
        'roles/rsi_20261115/id_rsa',
        '../outside.py',
        '/etc/passwd',
        'roles/rsi_20261115/rl_crypto_next/rogue_audit/leak.py',
        'checkpoints/rl_crypto_next/bundles/future_2026_10_bundle.npz',
        'checkpoints/rl_crypto_next/bundles/u16_future_202701_bundle.npz',
        'roles/rsi_20261115/rl_crypto_next/opt_lab/agent99_bad/x.py',
        'roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/__pycache__/x.pyc',
    ]
    for bp in bad_paths:
        assert len(validate_arcname(bp, include_data=False)) > 0, f'Failed to reject (code): {bp}'
        assert len(validate_arcname(bp, include_data=True)) > 0, f'Failed to reject (data): {bp}'

    # Spec firewall rejects post-2026-09-01 date or rogue npz or credential path
    bad_spec_date = {'data_scope_strict': {'max_date_inclusive': '2026-10-15'}}
    assert audit_spec_data_firewall(bad_spec_date, 'test_spec.json')['ok'] is False

    bad_spec_npz = {'bundle_path': 'checkpoints/rl_crypto_next/extra_holdout/foo.npz'}
    assert audit_spec_data_firewall(bad_spec_npz, 'test_spec.json')['ok'] is False

    bad_spec_cred = {'cmd': 'cat ~/.ssh/id_rsa'}
    assert audit_spec_data_firewall(bad_spec_cred, 'test_spec.json')['ok'] is False

    good_spec = {
        'data_scope_strict': {
            'max_date_inclusive': MAX_ALLOWED_DATE_ISO,
            'allowed_bundles': list(ALLOWED_FROZEN_BUNDLES.values()),
        },
        'oos_start': '2024-01-01',
        'oos_end': MAX_ALLOWED_DATE_ISO,
    }
    assert audit_spec_data_firewall(good_spec, 'good_spec.json')['ok'] is True


def test_isolated_tmp_clean_import_closure_ok_and_auto_cleanup() -> None:
    """Real minimal code tar extracts into isolated `/tmp`, prints `CLEAN_IMPORT_CLOSURE_OK`, and cleans `/tmp`."""
    before_tmp = set(Path('/tmp').glob('optlab_clean_closure_*'))
    # Allow sibling WIP syntax warnings in unit test so Agent-16's own closure stays verifiable while still reporting them
    res = run_local_preflight(root=ROOT, verify_full_data_plan=True, strict_sibling_syntax=False)
    after_tmp = set(Path('/tmp').glob('optlab_clean_closure_*'))

    assert res['preflight_ok'] is True
    assert res['sentinel'] == 'CLEAN_IMPORT_CLOSURE_OK'
    assert res['code_tar_audit']['security_ok'] is True
    assert res['code_tar_audit']['npz_count'] == 0
    assert res['isolated_closure_stats']['py_checked'] >= 10
    assert res['include_data_plan']['verified'] is True
    assert set(res['include_data_plan']['selected_bundles']) == {'u16_4h', 'u60_4h', 'u16_1h'}
    assert after_tmp - before_tmp == set(), f'Orphaned /tmp closure dirs: {after_tmp - before_tmp}'


def test_mocked_colab_3mb_chunk_upload_and_f_script_exec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3 MB chunked upload splits 7.5 MB into 3 chunks and uses `colab exec -s <sess> -f <script>`."""
    payload = tmp_path / 'sample_7p5mb.tar.gz'
    payload.write_bytes(b'A' * (3 * 1024 * 1024) + b'B' * (3 * 1024 * 1024) + b'C' * (1536 * 1024))

    recorded: list[list[str]] = []
    uploaded_sizes: list[int] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if cmd[1] == 'exec':
            assert '-f' in cmd, f'Must use `colab exec -s <sess> -f <script>`, got {cmd}'
            assert '-c' not in cmd
            script_p = Path(cmd[cmd.index('-f') + 1])
            assert script_p.is_file()
        elif cmd[1] == 'upload':
            local_p = Path(cmd[4])
            assert local_p.is_file()
            uploaded_sizes.append(local_p.stat().st_size)
        return subprocess.CompletedProcess(cmd, 0, stdout='OK', stderr='')

    monkeypatch.setattr(subprocess, 'run', _fake_run)
    parts = upload_file_chunked(
        'quant-opt-cpu', payload, '/content/sample_7p5mb.tar.gz',
        chunk_mb=3, colab_bin=Path('/fake/colab'),
    )
    assert len(parts) == 3
    assert parts == [
        '/content/sample_7p5mb.tar.gz.part_00000',
        '/content/sample_7p5mb.tar.gz.part_00001',
        '/content/sample_7p5mb.tar.gz.part_00002',
    ]
    assert uploaded_sizes == [3 * 1024 * 1024, 3 * 1024 * 1024, 1536 * 1024]
    assert any(c[1] == 'exec' and '-f' in c for c in recorded)


def test_mocked_sha256_chunked_download_and_tamper_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chunked download checks per-part & full SHA-256, cleans parts, and rejects corrupted chunks."""
    # Build a tiny real tar.gz on the "remote" side
    remote_dir = tmp_path / 'remote'
    remote_dir.mkdir()
    src_file = remote_dir / 'hello.txt'
    src_file.write_text('opt16 verified payload\n' * 100, encoding='utf-8')
    src_tar = remote_dir / 'out.tar.gz'
    with tarfile.open(src_tar, 'w:gz') as tf:
        tf.add(src_file, arcname='hello.txt')

    raw = src_tar.read_bytes()
    mid = len(raw) // 2
    p0, p1 = raw[:mid], raw[mid:]
    (remote_dir / 'out.tar.gz.dlpart_00000').write_bytes(p0)
    (remote_dir / 'out.tar.gz.dlpart_00001').write_bytes(p1)
    manifest = {
        'archive': 'out.tar.gz',
        'total_bytes': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'chunk_bytes': mid,
        'parts': [
            {'name': 'out.tar.gz.dlpart_00000', 'bytes': len(p0), 'sha256': hashlib.sha256(p0).hexdigest()},
            {'name': 'out.tar.gz.dlpart_00001', 'bytes': len(p1), 'sha256': hashlib.sha256(p1).hexdigest()},
        ],
    }
    (remote_dir / 'out.tar.gz.manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    tamper = {'enabled': False}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[1] == 'download'
        rname = Path(cmd[4]).name
        dst = Path(cmd[5])
        data = (remote_dir / rname).read_bytes()
        if tamper['enabled'] and rname.endswith('.dlpart_00001'):
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        dst.write_bytes(data)
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

    monkeypatch.setattr(subprocess, 'run', _fake_run)
    local_out = tmp_path / 'local' / 'out.tar.gz'
    got_sha = download_file_chunked_verified(
        'quant-opt-cpu', '/content/out.tar.gz', local_out, retries=2, colab_bin=Path('/fake/colab')
    )
    assert got_sha == manifest['sha256']
    assert local_out.is_file()
    assert list((tmp_path / 'local').glob('.*_dlparts_*')) == []

    # Tampered chunk MUST be rejected!
    tamper['enabled'] = True
    monkeypatch.setattr('time.sleep', lambda _s: None)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        download_file_chunked_verified(
            'quant-opt-cpu', '/content/out.tar.gz', tmp_path / 'local' / 'tampered.tar.gz',
            retries=1, colab_bin=Path('/fake/colab'),
        )


def test_mocked_reuse_session_and_immediate_release_on_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--reuse-session` uploads code-only tar, runs `-f` exec, verifies SHA-256, cleans `/tmp`, and calls `colab stop`."""
    fake_colab = tmp_path / 'colab'
    fake_colab.write_text('#!/bin/sh\n', encoding='utf-8')
    fake_colab.chmod(0o755)

    # Create a tiny valid output tar containing OPTLAB_COLAB_BENCH_REPORT.json + .sha256
    fake_repo_out = tmp_path / 'fake_root'
    report_payload = {
        'report_schema': 'opt16_colab_optlab_bench_v1',
        'data_ceiling_iso': MAX_ALLOWED_DATE_ISO,
        'runtime': {'allow_tf32_disabled': True, 'gpu_name': 'CPU'},
        'discovery': {'all_spec_firewalls_ok': True, 'agent_count': 11, 'spec_count': 5},
        'unit_tests': {'total_passed': 42, 'total_failed': 0, 'all_passed': True},
        'colab_bench_specs': {'total_specs': 5, 'all_ok': True},
        'overall_pass': True,
    }
    stage_dir = tmp_path / 'stage'
    rep_p, sha_p, _ = atomic_write_json_with_sha256(stage_dir / OUT_REPORT_REL, report_payload)
    out_tar_bytes_path = tmp_path / 'remote_out.tar.gz'
    with tarfile.open(out_tar_bytes_path, 'w:gz') as tf:
        tf.add(rep_p, arcname=OUT_REPORT_REL)
        tf.add(sha_p, arcname=OUT_REPORT_REL + '.sha256')
    raw_out_tar = out_tar_bytes_path.read_bytes()
    out_sha = hashlib.sha256(raw_out_tar).hexdigest()

    # Build minimal fake repo tree for packaging in tmp_path
    (fake_repo_out / 'roles' / 'rsi_20261115' / 'rl_crypto_next' / 'opt_lab' / 'agent16_colab_cpu_bench_runner').mkdir(parents=True)
    (fake_repo_out / 'roles' / '__init__.py').write_text('', encoding='utf-8')
    (fake_repo_out / 'roles' / 'rsi_20261115' / 'rl_crypto_next' / 'opt_lab' / 'agent16_colab_cpu_bench_runner' / '__init__.py').write_text('', encoding='utf-8')

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == 'download':
            rpath = cmd[4]
            lpath = Path(cmd[5])
            if rpath.endswith('.log'):
                lpath.write_text(f'[Remote OptLab] ok\n{REMOTE_DONE_SENTINEL} ok\n', encoding='utf-8')
            elif rpath.endswith('.manifest.json'):
                m = {
                    'archive': Path(rpath).name.replace('.manifest.json', ''),
                    'total_bytes': len(raw_out_tar),
                    'sha256': out_sha,
                    'chunk_bytes': len(raw_out_tar),
                    'parts': [{'name': 'part0.dlpart_00000', 'bytes': len(raw_out_tar), 'sha256': out_sha}],
                }
                lpath.write_text(json.dumps(m), encoding='utf-8')
            elif rpath.endswith('.dlpart_00000'):
                lpath.write_bytes(raw_out_tar)
        return subprocess.CompletedProcess(cmd, 0, stdout='OK', stderr='')

    monkeypatch.setattr(subprocess, 'run', _fake_run)
    monkeypatch.setattr('time.sleep', lambda _s: None)

    before_launch_tmp = set(Path('/tmp').glob('optlab_launch_*'))
    res = run_colab_optlab_verify(
        session='quant-opt-cpu',
        reuse_session=True,
        keep_session=False,
        skip_preflight=True,
        root=fake_repo_out,
        colab_bin=fake_colab,
    )
    after_launch_tmp = set(Path('/tmp').glob('optlab_launch_*'))

    assert res['include_data'] is False
    assert res['overall_pass'] is True
    assert not any(c[1] == 'new' for c in seen_cmds), 'Should NOT call `colab new` under --reuse-session'
    assert any(c[1] == 'exec' and '-f' in c for c in seen_cmds)
    assert any(c[1] == 'stop' and 'quant-opt-cpu' in c for c in seen_cmds), 'Must release session immediately on success!'
    assert after_launch_tmp - before_launch_tmp == set(), 'Scratch /tmp dir was not automatically cleaned up!'
    verified = verify_downloaded_optlab_report(fake_repo_out / Path(OUT_REPORT_REL).parent)
    assert verified['overall_pass'] is True


def test_synthetic_utc_4h_compounded_parity_and_atomic_report(tmp_path: Path) -> None:
    """Verify exact UTC 4h compounding (`prod(1+r_1h)-1`) & atomic JSON + `.sha256` sidecar (<0.1s)."""
    ts_1h = pd.date_range('2024-01-01 00:00:00', periods=96, freq='1h')
    rng = np.random.default_rng(16)
    T, N = 96, 4
    ret1 = rng.normal(0.0005, 0.004, size=(T, N)).astype(np.float32)
    funding = np.zeros((T, N), dtype=np.float32)
    vol_ref = np.full((T, N), 0.005, dtype=np.float32)
    alive = np.ones((T, N), dtype=bool)
    w = np.tile(np.array([[0.10, -0.10, 0.05, -0.05]], dtype=np.float32), (T, 1))

    # Direct compounding check against explicit 4-bar product in float64
    r_1h = np.sum(w.astype(np.float64) * ret1.astype(np.float64), axis=1)
    r_4h, ts_4h = compound_returns_to_utc_freq(r_1h, ts_1h, freq='4h')
    assert len(r_4h) == 24
    expected_b0 = float(np.prod(1.0 + r_1h[:4]) - 1.0)
    assert abs(float(r_4h[0]) - expected_b0) < 1e-14

    fake_bundle = SimpleNamespace(
        timestamps=ts_1h, symbols=['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT'],
        ret1=ret1, funding=funding, vol_ref=vol_ref, alive=alive,
    )
    metrics = compute_1h_and_utc_4h_compounded_metrics(fake_bundle, w, start='2024-01-01', end='2024-01-05')
    assert metrics['utc_4h_compounded']['cost1']['bars'] == 24
    assert metrics['native_1h']['cost1']['bars'] == 96
    assert metrics['c0_audit']['dead_coin_max_abs_w'] == 0.0

    rep_p, sha_p, digest = atomic_write_json_with_sha256(tmp_path / REPORT_JSON_NAME, {'metrics': metrics})
    assert rep_p.is_file() and sha_p.is_file()
    assert sha_p.name == REPORT_SHA256_NAME
    assert hashlib.sha256(rep_p.read_bytes()).hexdigest() == digest


def test_temp_file_tracker_cleans_files_and_dirs(tmp_path: Path) -> None:
    f1 = tmp_path / 'a.tmp'
    d1 = tmp_path / 'sub_dir'
    f1.write_text('x', encoding='utf-8')
    d1.mkdir()
    (d1 / 'nested.txt').write_text('y', encoding='utf-8')
    with TempFileTracker() as tr:
        tr.track(f1)
        tr.track(d1)
    assert not f1.exists() and not d1.exists()


def test_all_sibling_specs_symbol_resolution_and_cpu_filtering() -> None:
    """Every healthy `colab_bench_spec.json` resolves 100% of symbols, surfaces sibling SyntaxErrors clearly, and filters GPU-only jobs on CPU."""
    disc = discover_optlab_assets(ROOT)
    rep = run_optlab_spec_suite(ROOT, disc['specs'], cuda_available=False, execute_cpu_specs=False)
    ok_specs = [s for s in rep['specs'] if s['symbols_all_ok']]
    failed_specs = [s for s in rep['specs'] if not s['symbols_all_ok']]
    assert len(ok_specs) >= 16, f'Too few healthy specs ({len(ok_specs)}/{len(rep["specs"])}): {failed_specs}'
    # Any failed sibling spec must be an authentic upstream sibling SyntaxError (never a harness parser bug!)
    for fs in failed_specs:
        bad = [c for c in fs['symbol_checks'] if not c['ok']]
        assert all('SyntaxError' in c['detail'] for c in bad), f"Non-SyntaxError symbol resolution failure in {fs['agent']}: {bad}"
    for s in rep['specs']:
        sp_data = json.loads((ROOT / s['rel_path']).read_text(encoding='utf-8'))
        for lbl, cmd in _extract_cpu_cli_commands(sp_data, cuda_available=False):
            assert '--device cuda' not in cmd.lower(), f'CUDA command leaked onto CPU: {s["agent"]}/{lbl}'
            assert '--assemble-from-ckpts' not in cmd, f'GPU-dependent assembler leaked onto CPU: {s["agent"]}/{lbl}'
            assert '_gpu_' not in lbl.lower(), f'GPU-tagged job leaked onto CPU: {s["agent"]}/{lbl}'


def test_code_vs_data_tar_plan_isolation() -> None:
    """`include_data=False` packs ZERO `.npz`/MANIFESTs; `include_data=True` packs frozen bundles + opt_lab candidates."""
    p_code = plan_optlab_tar_members(root=ROOT, include_data=False)
    code_arcs = [arc for _, arc in p_code['members']]
    assert not any(a.endswith('.npz') for a in code_arcs)
    assert not any(a.endswith('MANIFEST.json') for a in code_arcs)

    p_data = plan_optlab_tar_members(root=ROOT, include_data=True, include_ckpts=True)
    data_arcs = [arc for _, arc in p_data['members']]
    for b_arc in ALLOWED_FROZEN_BUNDLES.values():
        assert b_arc in data_arcs
    assert any(a.endswith('agent02_mode_a_v2/candidates/MANIFEST.json') for a in data_arcs)
    assert sum(1 for a in data_arcs if '/opt_lab/' in a and a.endswith('.npz')) >= 100


