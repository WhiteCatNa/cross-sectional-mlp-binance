"""Clean-room Google Colab Standard CPU launcher for Quant Overfitting Audit
Reproducibility & Regression Verification (`overfit_audit/`).

Strict compliance with Cloud Rule V3 (`dispatch.md` v3):
- Uses Standard CPU ONLY (zero GPU allocation, zero new compute purchases).
- Uploads ONLY minimal frozen code, checkpoints, and bundles required by
  `prosecutor1_stat_placebo.py`, `prosecutor2_blind_liedetector.py`, and
  `test_overfit_audit_repro.py` (ZERO `.git`, ZERO credentials/tokens, ZERO personal files).
- Runs cleanly inside isolated `/content/quant_audit_work`, verifies SHA-256 on download,
  extracts verified v2 audit outputs back into `overfit_audit/`, cleans `/tmp` temporary
  tarballs, and releases `quant-audit-cpu` immediately upon completion (never touches
  other external Colab sessions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from roles.rsi_20261115.rl_crypto_next.overfit_audit.audit_stats_utils import (
    FROZEN_GIT_HEAD_DEFAULT,
    FROZEN_GIT_LOG1_DEFAULT,
    resolve_git_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
AUDIT_DIR = Path(__file__).resolve().parent
COLAB_BIN = Path('/Users/jiangzhiwei/.local/bin/colab')
DEFAULT_PROXY = 'http://127.0.0.1:7890'


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault('HTTPS_PROXY', DEFAULT_PROXY)
    env.setdefault('HTTP_PROXY', DEFAULT_PROXY)
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(cmd: list[str], *, timeout: int = 180, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=_colab_env(), text=True, capture_output=True, timeout=timeout, check=check)


def _upload_with_retries(session: str, local_path: Path, remote_path: str, retries: int = 6) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = _run_cmd([str(COLAB_BIN), 'upload', '-s', session, str(local_path), remote_path], timeout=180, check=False)
            if p.returncode == 0:
                return
            last_err = RuntimeError(f'rc={p.returncode}: {(p.stderr or p.stdout).strip()[:300]}')
        except Exception as exc:
            last_err = exc
        wait = min(3 * attempt, 15)
        print(f'[Colab:{session}] upload retry {attempt}/{retries} for {local_path.name} after {wait}s ({last_err})', flush=True)
        time.sleep(wait)
    raise RuntimeError(f'Failed upload {local_path} -> {remote_path}: {last_err}')


def _upload_chunked(session: str, local_path: Path, remote_path: str, chunk_mb: int = 3) -> None:
    size = local_path.stat().st_size
    chunk_bytes = int(chunk_mb) * 1024 * 1024
    if size <= chunk_bytes:
        _upload_with_retries(session, local_path, remote_path)
        return
    n_parts = (size + chunk_bytes - 1) // chunk_bytes
    print(f'[Colab:{session}] Chunked upload {local_path.name} ({size / 1e6:.1f} MB) in {n_parts} x {chunk_mb}MB parts...', flush=True)
    t0 = time.perf_counter()
    with local_path.open('rb') as src:
        for idx in range(n_parts):
            buf = src.read(chunk_bytes)
            part_local = Path(f'/tmp/{local_path.name}.part_{idx:05d}')
            part_local.write_bytes(buf)
            try:
                _upload_with_retries(session, part_local, f'{remote_path}.part_{idx:05d}')
            finally:
                part_local.unlink(missing_ok=True)
            if (idx + 1) % 10 == 0 or (idx + 1) == n_parts:
                elapsed = time.perf_counter() - t0
                print(f'  uploaded {idx + 1}/{n_parts} parts ({elapsed:.1f}s)', flush=True)


def _download_with_retries(session: str, remote_path: str, local_path: Path, retries: int = 6) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = _run_cmd([str(COLAB_BIN), 'download', '-s', session, remote_path, str(local_path)], timeout=180, check=False)
            if p.returncode == 0 and local_path.is_file():
                return
            last_err = RuntimeError(f'rc={p.returncode}: {(p.stderr or p.stdout).strip()[:300]}')
        except Exception as exc:
            last_err = exc
        time.sleep(min(3 * attempt, 12))
    raise RuntimeError(f'Failed download {remote_path}: {last_err}')


def _exec_py(session: str, script_path: Path, timeout: int = 90, retries: int = 4) -> str:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = _run_cmd(
                [str(COLAB_BIN), 'exec', '-s', session, '-f', str(script_path), '--timeout', str(timeout)],
                timeout=timeout + 30,
                check=False,
            )
            if p.returncode == 0:
                return p.stdout
            last_err = RuntimeError(f'rc={p.returncode}: {(p.stderr or p.stdout).strip()[:300]}')
        except Exception as exc:
            last_err = exc
        time.sleep(min(3 * attempt, 12))
    raise RuntimeError(f'Failed colab exec {script_path.name}: {last_err}')


def pack_minimal_code_tar(out_tar: Path) -> Path:
    """Pack ONLY minimal Python code, audit markdowns, v1 baseline archive JSONs & run JSONs."""
    with tarfile.open(out_tar, 'w:gz') as tf:
        def _add(rel: str) -> None:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel)

        # Minimal package roots, causal_data & exact pure-data root import closure (zero live/credential scripts)
        for rel in (
            'accounting.py',
            'config.py',
            'config_rl.py',
            'data_loader.py',
            'features.py',
            'nn_core.py',
            'tft_ablation_data.py',
            'universe.py',
            'xs_features.py',
            'xs_seq.py',
            'roles/__init__.py',
        ):
            _add(rel)
        for p in sorted((REPO_ROOT / 'roles/rsi_20261115').glob('*.py')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        for p in sorted((REPO_ROOT / 'roles/rsi_20261115/multi_asset').glob('*.py')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

        # rl_crypto_next core .py + hourly_1h .py + blind_oos_audit .py
        rl_root = REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next'
        for p in sorted(rl_root.glob('*.py')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        for sub in ('hourly_1h', 'blind_oos_audit'):
            for p in sorted((rl_root / sub).glob('*.py')):
                tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

        # overfit_audit code, calibrated .md reports, and v1 baseline archive JSONs
        oa = rl_root / 'overfit_audit'
        for p in sorted(oa.glob('*.py')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        for p in sorted(oa.glob('*.md')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        v1 = oa / 'v1_baseline_archive'
        for p in sorted(v1.glob('*.json')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

        # Frozen opt_lab (code + reports + candidate npzs needed by P1 trial ledger & pool corr)
        for p in sorted((rl_root / 'opt_lab').rglob('*')):
            if not p.is_file():
                continue
            if '__pycache__' in p.parts or p.suffix in ('.pyc', '.png', '.log'):
                continue
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

        # Frozen rl_crypto_* run JSONs ONLY
        for p in sorted((REPO_ROOT / 'roles/rsi_20261115/runs').glob('rl_crypto_*.json')):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

    print(f'[Pack Code] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def pack_minimal_data_tar(out_tar: Path) -> Path:
    """Pack ONLY minimal frozen market bundles, klines csv.gz, and checkpoint .npz files."""
    with tarfile.open(out_tar, 'w:gz', compresslevel=3) as tf:
        def _add_path(p: Path) -> None:
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))

        ckpt = REPO_ROOT / 'checkpoints/rl_crypto_next'
        # Frozen 4h bundles (u16 + u60) & 1h u16 bundle
        _add_path(ckpt / 'bundles/u16_binance_4h_bundle.npz')
        _add_path(ckpt / 'bundles/u60_binance_4h_bundle.npz')
        _add_path(ckpt / 'hourly_1h/u16_binance_1h_bundle.npz')
        # Mode B v2 checkpoints
        for p in sorted((ckpt / 'hourly_1h_v2').glob('*_oos.npz')):
            _add_path(p)
        # V7..V16 checkpoints (needed for P1 live pool corr & P2 warm stitching)
        for ver in range(7, 17):
            vdir = ckpt / f'v{ver}'
            if vdir.is_dir():
                for p in sorted(vdir.glob('*.npz')):
                    _add_path(p)
        # Blind lockbox bundles + blind oos npzs + klines only (NO dl_cache!)
        bdir = ckpt / 'blind_oos_audit'
        for p in sorted(bdir.glob('*.npz')):
            _add_path(p)
        for p in sorted(bdir.glob('*.meta.json')):
            _add_path(p)
        for raw_sub in ('raw_u16_ext', 'raw_unseen16'):
            rdir = bdir / raw_sub
            if rdir.is_dir():
                for p in sorted(rdir.glob('*_klines.csv.gz')):
                    _add_path(p)
        # Minimal klines only from data/ for load_causal_4h_quote_vol
        for p in sorted((REPO_ROOT / 'data').glob('*_klines.csv.gz')):
            _add_path(p)

    print(f'[Pack Data] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def build_remote_runner(git_head: str, git_log1: str, *, include_data: bool) -> str:
    data_block = (
        "data_tar = Path('/content/quant_audit_data.tar.gz')\n"
        "d_parts = sorted(Path('/content').glob('quant_audit_data.tar.gz.part_*'))\n"
        "if d_parts:\n"
        "    with data_tar.open('wb') as dst:\n"
        "        for p in d_parts:\n"
        "            dst.write(p.read_bytes())\n"
        "            p.unlink()\n"
        "    print(f'[Colab Audit] Reassembled {len(d_parts)} data chunks -> {data_tar.stat().st_size/1e6:.2f} MB', flush=True)\n"
        "if data_tar.is_file():\n"
        "    with tarfile.open(data_tar, 'r:gz') as tf:\n"
        "        tf.extractall(work)\n"
        "    data_tar.unlink(missing_ok=True)\n"
    ) if include_data else ""

    src = f"""
import hashlib, json, os, platform, subprocess, sys, tarfile, time
from pathlib import Path

work = Path('/content/quant_audit_work')
work.mkdir(parents=True, exist_ok=True)
os.environ['QUANT_FROZEN_GIT_HEAD'] = {git_head!r}
os.environ['QUANT_FROZEN_GIT_LOG1'] = {git_log1!r}
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONPATH'] = str(work)

t0 = time.perf_counter()
{data_block}
code_tar = Path('/content/quant_audit_code.tar.gz')
c_parts = sorted(Path('/content').glob('quant_audit_code.tar.gz.part_*'))
if c_parts:
    with code_tar.open('wb') as dst:
        for p in c_parts:
            dst.write(p.read_bytes())
            p.unlink()
if code_tar.is_file():
    with tarfile.open(code_tar, 'r:gz') as tf:
        tf.extractall(work)
    code_tar.unlink(missing_ok=True)

os.chdir(work)
ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
print(f'[Colab Audit] host={{platform.platform()}} | py={{sys.version.split()[0]}} | cpus={{os.cpu_count()}} | ram={{ram_gb:.1f}}GB | extract={{time.perf_counter()-t0:.1f}}s', flush=True)

def _run(label, cmd):
    ts = time.perf_counter()
    print(f'\\n=== [Colab Audit] START {{label}} ===', flush=True)
    p = subprocess.run(cmd, cwd=work, env=os.environ.copy(), text=True, capture_output=False)
    print(f'=== [Colab Audit] END {{label}} rc={{p.returncode}} elapsed={{time.perf_counter()-ts:.1f}}s ===', flush=True)
    return int(p.returncode)

rc1 = _run('Prosecutor-1 (Stat & Placebo)', [sys.executable, '-u', '-m', 'roles.rsi_20261115.rl_crypto_next.overfit_audit.prosecutor1_stat_placebo'])
rc2 = _run('Prosecutor-2 (Blind Lie-Detector)', [sys.executable, '-u', 'roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor2_blind_liedetector.py'])
rc3 = _run('Pytest Reproducibility & Calibration Suite', [sys.executable, '-m', 'pytest', '-vv', 'roles/rsi_20261115/rl_crypto_next/overfit_audit/test_overfit_audit_repro.py'])

meta = {{
    'platform': platform.platform(),
    'python': sys.version.split()[0],
    'cpus': os.cpu_count(),
    'ram_gb': round(ram_gb, 2),
    'rc_prosecutor1': rc1,
    'rc_prosecutor2': rc2,
    'rc_pytest': rc3,
    'total_elapsed_sec': round(time.perf_counter() - t0, 2),
}}
meta_path = work / 'roles/rsi_20261115/rl_crypto_next/overfit_audit/COLAB_REPRO_RUN_META.json'
meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')

out_tar = Path('/content/quant_audit_outputs.tar.gz')
with tarfile.open(out_tar, 'w:gz') as tf:
    for rel in (
        'roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.json',
        'roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.json.sha256',
        'roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_2_BLIND_LIE_DETECTOR.json',
        'roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_2_BLIND_LIE_DETECTOR.json.sha256',
        'roles/rsi_20261115/rl_crypto_next/overfit_audit/COLAB_REPRO_RUN_META.json',
    ):
        p = work / rel
        if p.is_file():
            tf.add(p, arcname=rel)

h = hashlib.sha256(out_tar.read_bytes()).hexdigest()
Path('/content/quant_audit_outputs.tar.gz.sha256').write_text(f'{{h}}  quant_audit_outputs.tar.gz\\n', encoding='utf-8')
print(f'[Colab Audit ALL DONE] rc=({{rc1}},{{rc2}},{{rc3}}) out_tar={{out_tar.stat().st_size/1e6:.2f}}MB sha={{h[:16]}}', flush=True)
if rc1 != 0 or rc2 != 0 or rc3 != 0:
    sys.exit(1)
""".strip() + '\n'
    compile(src, '<quant_audit_remote_exec>', 'exec')
    return src


def run_detached_and_poll(session: str, remote_py: str, poll_sec: int = 20) -> str:
    log_remote = '/content/quant_audit_run.log'
    done_flag = '/content/quant_audit_done.flag'
    err_flag = '/content/quant_audit_err.flag'
    launch_py = Path(f'/tmp/quant_audit_launch_{os.getpid()}.py')
    launch_py.write_text(
        f"""
import os, subprocess
for f in ({log_remote!r}, {done_flag!r}, {err_flag!r}):
    if os.path.exists(f):
        os.remove(f)
cmd = "python3 -u {remote_py} > {log_remote} 2>&1 && touch {done_flag} || touch {err_flag}"
subprocess.Popen(['bash', '-lc', cmd], start_new_session=True)
print('DETACHED_LAUNCH_OK')
""".strip() + '\n',
        encoding='utf-8',
    )
    try:
        out = _exec_py(session, launch_py, timeout=45)
        assert 'DETACHED_LAUNCH_OK' in out, f'Launch failed: {out}'
    finally:
        launch_py.unlink(missing_ok=True)

    poll_py = Path(f'/tmp/quant_audit_poll_{os.getpid()}.py')
    poll_py.write_text(
        f"""
import os
from pathlib import Path
p = Path({log_remote!r})
txt = p.read_text(encoding='utf-8', errors='replace') if p.is_file() else ''
lines = txt.splitlines()
tail = '\\n'.join(lines[-25:])
done = os.path.exists({done_flag!r})
err = os.path.exists({err_flag!r})
print(f'STATUS done={{done}} err={{err}} lines={{len(lines)}}')
print('---TAIL---')
print(tail)
""".strip() + '\n',
        encoding='utf-8',
    )
    t0 = time.perf_counter()
    try:
        while True:
            time.sleep(poll_sec)
            out = _exec_py(session, poll_py, timeout=45, retries=5)
            first = out.splitlines()[0] if out.splitlines() else ''
            print(f'[Poll +{time.perf_counter()-t0:.0f}s] {first}', flush=True)
            if 'done=True' in first:
                return out
            if 'err=True' in first:
                print(out, flush=True)
                raise RuntimeError('Remote Colab audit run exited non-zero!')
            if time.perf_counter() - t0 > 1800:
                raise TimeoutError('Remote Colab audit run exceeded 30 min timeout')
    finally:
        poll_py.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Colab Standard CPU Reproducibility Verifier for Quant Overfit Audits')
    parser.add_argument('--session', type=str, default='quant-audit-cpu')
    parser.add_argument('--reuse-session', action='store_true', help='Reuse warm session & uploaded data (upload code only)')
    parser.add_argument('--keep-session', action='store_true', help='Keep session alive after completion')
    parser.add_argument('--chunk-mb', type=int, default=3)
    parser.add_argument('--alloc-retry-sec', type=int, default=45, help='Staggered backoff between CPU alloc attempts')
    parser.add_argument('--max-alloc-wait-sec', type=int, default=600, help='Max wait for a free Colab CPU slot')
    args = parser.parse_args(argv)

    git_head, git_log1 = resolve_git_metadata(REPO_ROOT, fallback_head=FROZEN_GIT_HEAD_DEFAULT, fallback_log1=FROZEN_GIT_LOG1_DEFAULT)
    code_tar = Path('/tmp/quant_audit_code.tar.gz')
    data_tar = Path('/tmp/quant_audit_data.tar.gz')
    remote_py = Path('/tmp/quant_audit_remote_exec.py')
    out_tar = Path('/tmp/quant_audit_outputs.tar.gz')
    out_sha_file = Path('/tmp/quant_audit_outputs.tar.gz.sha256')
    remote_log = Path('/tmp/quant_audit_run.log')

    pack_minimal_code_tar(code_tar)
    if not args.reuse_session:
        pack_minimal_data_tar(data_tar)
    remote_py.write_text(build_remote_runner(git_head, git_log1, include_data=True), encoding='utf-8')
    succeeded = False

    try:
        if not args.reuse_session:
            alloc_t0 = time.perf_counter()
            attempt = 0
            while True:
                attempt += 1
                print(f'[Colab:{args.session}] Checking existing sessions (attempt {attempt}) before allocating Standard CPU...', flush=True)
                p_sess = _run_cmd([str(COLAB_BIN), 'sessions'], timeout=30, check=False)
                print(p_sess.stdout.strip(), flush=True)
                _run_cmd([str(COLAB_BIN), 'stop', '-s', args.session], timeout=30, check=False)
                print(f'[Colab:{args.session}] Allocating Standard CPU session (NO GPU; never touching external sessions)...', flush=True)
                p_new = _run_cmd([str(COLAB_BIN), 'new', '-s', args.session], timeout=90, check=False)
                if p_new.returncode == 0:
                    print(p_new.stdout.strip(), flush=True)
                    break
                err_txt = (p_new.stderr or p_new.stdout).strip()
                elapsed_wait = time.perf_counter() - alloc_t0
                if elapsed_wait + args.alloc_retry_sec > args.max_alloc_wait_sec:
                    raise RuntimeError(f'Colab CPU allocation timed out after {elapsed_wait:.0f}s (queued; no Mac fallback): {err_txt}')
                print(f'[Colab:{args.session}] Slot busy ({err_txt[:160]}); backing off {args.alloc_retry_sec}s per dispatch.md v3...', flush=True)
                time.sleep(args.alloc_retry_sec)

        if not args.reuse_session:
            _upload_chunked(args.session, data_tar, '/content/quant_audit_data.tar.gz', chunk_mb=args.chunk_mb)
        _upload_chunked(args.session, code_tar, '/content/quant_audit_code.tar.gz', chunk_mb=args.chunk_mb)
        _upload_with_retries(args.session, remote_py, '/content/quant_audit_remote_exec.py')

        try:
            tail_out = run_detached_and_poll(args.session, '/content/quant_audit_remote_exec.py', poll_sec=20)
            print(tail_out, flush=True)
        except Exception:
            try:
                _download_with_retries(args.session, '/content/quant_audit_run.log', remote_log, retries=3)
                (AUDIT_DIR / 'COLAB_REPRO_VERIFICATION.log').write_text(
                    remote_log.read_text(encoding='utf-8', errors='replace'), encoding='utf-8'
                )
                print(f'[Colab:{args.session}] Saved failure log to {AUDIT_DIR / "COLAB_REPRO_VERIFICATION.log"}', flush=True)
            except Exception as dl_exc:
                print(f'[Colab:{args.session}] Could not fetch failure log: {dl_exc}', flush=True)
            raise

        _download_with_retries(args.session, '/content/quant_audit_outputs.tar.gz', out_tar)
        _download_with_retries(args.session, '/content/quant_audit_outputs.tar.gz.sha256', out_sha_file)
        _download_with_retries(args.session, '/content/quant_audit_run.log', remote_log)

        exp_sha = out_sha_file.read_text(encoding='utf-8').strip().split()[0]
        got_sha = _sha256_file(out_tar)
        assert got_sha == exp_sha, f'Output tar SHA mismatch: {got_sha} != {exp_sha}'
        print(f'[Colab:{args.session}] Verified output tar SHA-256 = {got_sha[:16]}... ({out_tar.stat().st_size/1e6:.2f} MB)', flush=True)

        with tarfile.open(out_tar, 'r:gz') as tf:
            tf.extractall(REPO_ROOT)

        # Save clean copy of remote verification log into overfit_audit/
        (AUDIT_DIR / 'COLAB_REPRO_VERIFICATION.log').write_text(
            remote_log.read_text(encoding='utf-8', errors='replace'), encoding='utf-8'
        )
        print(f'[Colab:{args.session}] Extracted verified v2 audit JSONs + log into {AUDIT_DIR}', flush=True)
        succeeded = True
    finally:
        for tmp_p in (code_tar, data_tar, remote_py, out_tar, out_sha_file, remote_log):
            tmp_p.unlink(missing_ok=True)
        if succeeded or not args.keep_session:
            print(f'[Colab:{args.session}] Releasing Standard CPU session...', flush=True)
            _run_cmd([str(COLAB_BIN), 'stop', '-s', args.session], timeout=30, check=False)
            p_s = _run_cmd([str(COLAB_BIN), 'sessions'], timeout=30, check=False)
            print('[Colab Sessions After Release]\n' + p_s.stdout.strip(), flush=True)


if __name__ == '__main__':
    main()
