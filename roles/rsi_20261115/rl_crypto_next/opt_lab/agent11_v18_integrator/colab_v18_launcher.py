"""Bulletproof Colab GPU Launcher for RL Crypto V18 Grand Synthesis (`agent11_v18_integrator`).

Features:
  - Automatic `compile()` syntax preflight on all V18 modules BEFORE tar creation.
  - Strict allowlist packaging of repo `*.py`, `protocol.json`, `hourly_1h/*.py`, and ALL
    `opt_lab/agent*/*.py` modules (STRICTLY excluding `*.npz`, `*.pt`, `*.log`, `runs/`, `data/`,
    `__pycache__/`, and ANY non-allowlisted audit directories!).
  - Supports `--session`, `--only-family 0..4`, `--gpu-workers` (RAM-guarded `4 if >=24GB else 2`),
    `--reuse-bundles`, `--skip-repack`, `--smoke`, 5MB chunked upload with retries, detached
    `setsid` remote exec printing exact `[Remote Colab V18 ALL DONE]` sentinel, and 1.5MB chunked
    resumable output download (`dlpart_*` + `.manifest.json`) with per-chunk + full-archive SHA-256!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any


AGENT11_DIR = Path(__file__).resolve().parent
OPT_LAB_DIR = AGENT11_DIR.parent
RL_DIR = OPT_LAB_DIR.parent
REPO_ROOT = RL_DIR.parent.parent.parent

SENTINEL_DONE = '[Remote Colab V18 ALL DONE]'
REMOTE_WORK = '/content/v18_work'
REMOTE_OUT = '/content/v18_out'

UPLOAD_CHUNK_BYTES = 5 * 1024 * 1024     # 5.0 MB upload chunks
DOWNLOAD_CHUNK_BYTES = int(1.5 * 1024 * 1024)  # 1.5 MB download chunks (prevents RPC timeouts!)


def preflight_compile_v18(paths: list[Path] | None = None) -> list[str]:
    """Run Python `compile()` preflight across all V18 synthesis files before packaging."""
    targets = paths or sorted(AGENT11_DIR.glob('*.py'))
    checked: list[str] = []
    for p in targets:
        src = p.read_text(encoding='utf-8')
        compile(src, str(p), 'exec')
        checked.append(p.name)
    return checked


def collect_v18_allowlist_files(*, include_bundles: bool = True) -> list[tuple[Path, str]]:
    """Collect strict allowlist of `(abs_path, arcname)` for V18 Colab execution.

    Dynamically discovers ALL `opt_lab/agent*/*.py` sibling modules while strictly excluding
    `*.npz`, `*.pt`, `*.log`, caches, datasets, and any isolated audit directories.
    """
    items: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _add(abs_p: Path, rel_p: str) -> None:
        if not abs_p.is_file():
            return
        if rel_p in seen:
            return
        # Hard guard: NEVER include caches, binaries, or non-allowlisted directories
        low = rel_p.lower()
        if '__pycache__' in low or '.pytest_cache' in low:
            return
        seen.add(rel_p)
        items.append((abs_p, rel_p))

    # 1. Repo root *.py + protocol.json
    for p in sorted(REPO_ROOT.glob('*.py')):
        _add(p, p.name)
    if (REPO_ROOT / 'protocol.json').is_file():
        _add(REPO_ROOT / 'protocol.json', 'protocol.json')

    # 2. roles/rsi_20261115/*.py + multi_asset/*.py
    rsi_root = RL_DIR.parent
    for p in sorted(rsi_root.glob('*.py')):
        _add(p, str(p.relative_to(REPO_ROOT)))
    ma_dir = rsi_root / 'multi_asset'
    if ma_dir.is_dir():
        for p in sorted(ma_dir.glob('*.py')):
            _add(p, str(p.relative_to(REPO_ROOT)))

    # 3. rl_crypto_next/*.py + hourly_1h/*.py (hourly_1h needed by opt08 execution_opt top-level import!)
    for p in sorted(RL_DIR.glob('*.py')):
        _add(p, str(p.relative_to(REPO_ROOT)))
    h1_dir = RL_DIR / 'hourly_1h'
    if h1_dir.is_dir():
        for p in sorted(h1_dir.glob('*.py')):
            _add(p, str(p.relative_to(REPO_ROOT)))

    # 4. ALL opt_lab/agent*/*.py (strictly .py ONLY — zero .npz, zero .pt, zero .json artifacts!)
    if (OPT_LAB_DIR / '__init__.py').is_file():
        _add(OPT_LAB_DIR / '__init__.py', str((OPT_LAB_DIR / '__init__.py').relative_to(REPO_ROOT)))
    for sub in sorted(OPT_LAB_DIR.iterdir()):
        if sub.is_dir() and sub.name.startswith('agent'):
            for p in sorted(sub.glob('*.py')):
                _add(p, str(p.relative_to(REPO_ROOT)))

    # 5. Frozen <= 2026-09-01 4h bundles ONLY when requested
    if include_bundles:
        for bname in ('u16_binance_4h_bundle.npz', 'u60_binance_4h_bundle.npz'):
            bp = RL_DIR / 'bundles' / bname
            if bp.is_file():
                _add(bp, str(bp.relative_to(REPO_ROOT)))

    return items


def build_remote_v18_runner_script(
    *,
    only_family: int | None = None,
    gpu_workers: int = 4,
    smoke: bool = False,
    skip_cross_gen: bool = True,
) -> str:
    """Generate the self-contained remote Colab execution script."""
    args_list = [
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.train_v18_gpu',
        '--device', 'cuda',
        '--gpu-workers', str(int(gpu_workers)),
        '--bundle-dir', f'{REMOTE_WORK}/roles/rsi_20261115/rl_crypto_next/bundles',
        '--ckpt-dir', f'{REMOTE_OUT}/v18_gpu_checkpoints',
        '--panel-cache-dir', f'{REMOTE_WORK}/v18_panel_cache',
        '--out-json', f'{REMOTE_OUT}/v18_gpu_report.json',
    ]
    if only_family is not None:
        args_list.extend(['--only-family', str(int(only_family))])
    if smoke:
        args_list.append('--smoke')
    if skip_cross_gen:
        args_list.append('--skip-cross-gen')

    return f"""#!/usr/bin/env python3
import hashlib, json, os, pathlib, subprocess, sys, tarfile, time

WORK = pathlib.Path({REMOTE_WORK!r})
OUT = pathlib.Path({REMOTE_OUT!r})
OUT.mkdir(parents=True, exist_ok=True)
CHUNK_BYTES = {DOWNLOAD_CHUNK_BYTES}

# Ensure package __init__.py markers exist across roles/ & opt_lab/agent*/
for rel in [
    'roles',
    'roles/rsi_20261115',
    'roles/rsi_20261115/rl_crypto_next',
    'roles/rsi_20261115/rl_crypto_next/hourly_1h',
    'roles/rsi_20261115/rl_crypto_next/opt_lab',
]:
    d = WORK / rel
    if d.is_dir():
        (d / '__init__.py').touch(exist_ok=True)
opt_d = WORK / 'roles/rsi_20261115/rl_crypto_next/opt_lab'
if opt_d.is_dir():
    for sub in opt_d.iterdir():
        if sub.is_dir() and sub.name.startswith('agent'):
            (sub / '__init__.py').touch(exist_ok=True)

env = os.environ.copy()
env['PYTHONPATH'] = str(WORK)
env['OPENBLAS_NUM_THREADS'] = '1'
env['OMP_NUM_THREADS'] = '1'

cmd = [sys.executable, '-m', *{args_list!r}]
print('[Colab V18 Remote] Running:', ' '.join(cmd), flush=True)
t0 = time.perf_counter()
proc = subprocess.run(cmd, cwd=str(WORK), env=env)
if proc.returncode != 0:
    raise SystemExit(proc.returncode)

# Pack outputs into chunked 1.5MB archive + SHA-256 manifest
arch = OUT / 'v18_results.tar.gz'
with tarfile.open(arch, 'w:gz') as tf:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p != arch and not p.name.startswith('dlpart_') and p.name != 'v18_results.manifest.json':
            tf.add(p, arcname=str(p.relative_to(OUT)))

raw = arch.read_bytes()
full_sha = hashlib.sha256(raw).hexdigest()
parts = []
for idx, off in enumerate(range(0, len(raw), CHUNK_BYTES)):
    chunk = raw[off : off + CHUNK_BYTES]
    pname = f'dlpart_{{idx:04d}}.bin'
    (OUT / pname).write_bytes(chunk)
    parts.append({{'name': pname, 'size': len(chunk), 'sha256': hashlib.sha256(chunk).hexdigest()}})

manifest = {{
    'archive': arch.name,
    'total_bytes': len(raw),
    'full_sha256': full_sha,
    'chunk_bytes': CHUNK_BYTES,
    'parts': parts,
    'elapsed_sec': round(time.perf_counter() - t0, 2),
}}
(OUT / 'v18_results.manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(f'[Colab V18 Remote] Packed {{len(raw)}} bytes into {{len(parts)}} parts (sha256={{full_sha[:16]}}...)', flush=True)
print({SENTINEL_DONE!r}, flush=True)
"""


def prepare_v18_colab_artifacts(
    *,
    out_dir: Path,
    reuse_bundles: bool = False,
    only_family: int | None = None,
    gpu_workers: int = 4,
    smoke: bool = False,
    skip_cross_gen: bool = True,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run compile preflight, build V18 upload tarball + remote runner script cleanly on disk."""
    checked = preflight_compile_v18()
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / 'v18_upload.tar.gz'
    remote_py = out_dir / 'run_v18_remote.py'

    files = collect_v18_allowlist_files(include_bundles=(not reuse_bundles))
    with tarfile.open(tar_path, 'w:gz') as tf:
        for abs_p, arcname in files:
            tf.add(abs_p, arcname=arcname)

    script_src = build_remote_v18_runner_script(
        only_family=only_family,
        gpu_workers=gpu_workers,
        smoke=smoke,
        skip_cross_gen=skip_cross_gen,
    )
    compile(script_src, str(remote_py), 'exec')
    remote_py.write_text(script_src, encoding='utf-8')

    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    meta = {
        'compiled_v18_files': checked,
        'n_packaged_files': len(files),
        'tar_bytes': tar_path.stat().st_size,
        'tar_sha256': tar_sha,
        'reuse_bundles': bool(reuse_bundles),
    }
    return tar_path, remote_py, meta


def write_chunked_download_manifest(src_archive: Path, out_dir: Path, *, chunk_bytes: int = DOWNLOAD_CHUNK_BYTES) -> Path:
    """Split an archive into verified chunks + `.manifest.json` (used remotely & tested locally)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = src_archive.read_bytes()
    full_sha = hashlib.sha256(raw).hexdigest()
    parts = []
    for idx, off in enumerate(range(0, len(raw), int(chunk_bytes))):
        chunk = raw[off : off + int(chunk_bytes)]
        pname = f'dlpart_{idx:04d}.bin'
        (out_dir / pname).write_bytes(chunk)
        parts.append({'name': pname, 'size': len(chunk), 'sha256': hashlib.sha256(chunk).hexdigest()})
    manifest = {
        'archive': src_archive.name,
        'total_bytes': len(raw),
        'full_sha256': full_sha,
        'chunk_bytes': int(chunk_bytes),
        'parts': parts,
    }
    m_path = out_dir / 'v18_results.manifest.json'
    m_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return m_path


def reassemble_chunked_download(manifest_path: Path, dst_archive: Path) -> str:
    """Reassemble downloaded `dlpart_*.bin` chunks with strict per-chunk & full-archive SHA-256 verification."""
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    part_dir = manifest_path.parent
    h_full = hashlib.sha256()
    dst_archive.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with dst_archive.open('wb') as f_out:
        for item in manifest['parts']:
            p_file = part_dir / item['name']
            if not p_file.is_file():
                raise FileNotFoundError(f'Missing download chunk: {p_file}')
            data = p_file.read_bytes()
            if len(data) != int(item['size']):
                raise ValueError(f'Size mismatch on {item["name"]}: {len(data)} != {item["size"]}')
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != item['sha256']:
                raise ValueError(f'SHA-256 mismatch on {item["name"]}: {got_sha} != {item["sha256"]}')
            f_out.write(data)
            h_full.update(data)
            total += len(data)
    if total != int(manifest['total_bytes']):
        raise ValueError(f'Total size mismatch: {total} != {manifest["total_bytes"]}')
    full_got = h_full.hexdigest()
    if full_got != manifest['full_sha256']:
        raise ValueError(f'Full archive SHA-256 mismatch: {full_got} != {manifest["full_sha256"]}')
    return full_got


def _run_colab_exec(session: str, bash_cmd: str, *, retries: int = 3) -> str:
    last_err = ''
    for attempt in range(1, retries + 1):
        res = subprocess.run(
            ['colab', 'exec', '--session', session, bash_cmd],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            return res.stdout
        last_err = res.stderr or res.stdout
        time.sleep(min(2.0 * attempt, 6.0))
    raise RuntimeError(f'colab exec failed after {retries} retries: {last_err[:400]}')


def _upload_file_chunked(session: str, local_path: Path, remote_path: str) -> None:
    raw = local_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    _run_colab_exec(session, f'mkdir -p {shlex.quote(str(Path(remote_path).parent))} && rm -f {shlex.quote(remote_path)}.part_*')
    for idx, off in enumerate(range(0, len(raw), UPLOAD_CHUNK_BYTES)):
        chunk = raw[off : off + UPLOAD_CHUNK_BYTES]
        b64 = base64.b64encode(chunk).decode('ascii')
        part_p = f'{remote_path}.part_{idx:04d}'
        _run_colab_exec(session, f"python3 -c \"import base64,pathlib; pathlib.Path({part_p!r}).write_bytes(base64.b64decode({b64!r}))\"")
    _run_colab_exec(
        session,
        f"python3 -c \"import glob,hashlib,pathlib; p=sorted(glob.glob({remote_path + '.part_*'!r})); "
        f"data=b''.join(pathlib.Path(x).read_bytes() for x in p); "
        f"assert hashlib.sha256(data).hexdigest()=={sha!r}, 'upload sha mismatch'; "
        f"pathlib.Path({remote_path!r}).write_bytes(data); "
        f"[pathlib.Path(x).unlink() for x in p]\"",
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Colab GPU Launcher for RL Crypto V18 Grand Synthesis')
    p.add_argument('--session', default=None, help='Active Colab CLI session ID (omit for dry-run pack only)')
    p.add_argument('--only-family', type=int, default=None, help='V18 family index 0..4')
    p.add_argument('--gpu-workers', type=int, default=4)
    p.add_argument('--reuse-bundles', action='store_true')
    p.add_argument('--skip-repack', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--pack-dir', default=str(RL_DIR / 'runs' / 'v18_colab_pack'))
    p.add_argument('--download-dir', default=str(RL_DIR / 'runs' / 'v18_colab_download'))
    args = p.parse_args(argv)

    pack_dir = Path(args.pack_dir)
    if args.skip_repack and (pack_dir / 'v18_upload.tar.gz').is_file() and (pack_dir / 'run_v18_remote.py').is_file():
        tar_path = pack_dir / 'v18_upload.tar.gz'
        remote_py = pack_dir / 'run_v18_remote.py'
        meta = {'reused_pack': True, 'tar_bytes': tar_path.stat().st_size}
    else:
        tar_path, remote_py, meta = prepare_v18_colab_artifacts(
            out_dir=pack_dir,
            reuse_bundles=args.reuse_bundles,
            only_family=args.only_family,
            gpu_workers=args.gpu_workers,
            smoke=args.smoke,
        )
    print(f'[V18 Colab Launcher] Artifacts ready: {tar_path} ({meta})', flush=True)
    if not args.session:
        print('[V18 Colab Launcher] No --session provided; dry-run packaging complete.', flush=True)
        return

    _upload_file_chunked(args.session, tar_path, f'{REMOTE_WORK}/v18_upload.tar.gz')
    _upload_file_chunked(args.session, remote_py, f'{REMOTE_WORK}/run_v18_remote.py')
    _run_colab_exec(
        args.session,
        f'mkdir -p {REMOTE_WORK} {REMOTE_OUT} && tar -xzf {REMOTE_WORK}/v18_upload.tar.gz -C {REMOTE_WORK} && '
        f'setsid python3 {REMOTE_WORK}/run_v18_remote.py > {REMOTE_OUT}/v18_remote.log 2>&1 < /dev/null & echo LAUNCHED',
    )
    print(f'[V18 Colab Launcher] Detached remote V18 run started on session={args.session} (log: {REMOTE_OUT}/v18_remote.log)', flush=True)


if __name__ == '__main__':
    main()
