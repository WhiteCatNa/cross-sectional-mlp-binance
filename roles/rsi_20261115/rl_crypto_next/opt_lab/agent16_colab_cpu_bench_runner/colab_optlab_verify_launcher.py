"""Opt-16 Bulletproof Colab CPU/GPU Verification & Benchmark Launcher for `opt_lab/agent{01..18}_*/`.

Strict Compliance Guarantees:
  1. Cloud Rule V4: Local Mac runs ONLY lightweight packaging, `compile()` preflight, and isolated
     `/tmp` `CLEAN_IMPORT_CLOSURE_OK` verification. Heavy unit tests & benchmarks run ONLY on Colab.
  2. Strict Positive Allowlist + `<= 2026-09-01` Data Ceiling:
     - Allowed frozen bundles ONLY: `u16_4h`, `u60_4h` (also yields disjoint `u44`), `u16_1h`.
     - ZERO `.git`, ZERO credentials/secrets/dotfiles, ZERO non-allowlisted directories, ZERO symlinks.
  3. Transport Hardening:
     - ALWAYS uses `colab exec -s <sess> -f <script>` (never `-c`).
     - Chunked 3 MB upload with remote stale-part cleanup & jittered retries.
     - Supports `--reuse-session` (code-only upload into warm `/content/optlab_work`) and `--existing-session`.
     - Detached remote execution under `setsid` + HTTPS log polling + `[Remote OptLab ALL DONE]` sentinel.
     - Resumable 1.5 MB chunked output download with per-part & full-archive SHA-256 verification
       plus `OPTLAB_COLAB_BENCH_REPORT.json` vs `.sha256` verification.
     - Automatic `/tmp` cleanup and immediate `colab stop -s <sess>` release on success!
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from roles.rsi_20261115 import ROOT, RSI_DIR
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner import (
    AGENT16_DIR,
    AGENT_DIR_RE,
    ALLOWED_CKPT_GEN_DIRS,
    ALLOWED_FROZEN_BUNDLES,
    MAX_ALLOWED_DATE_ISO,
    REPORT_JSON_NAME,
    REPORT_SHA256_NAME,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
    audit_spec_data_firewall,
    check_text_data_ceiling,
    discover_optlab_assets,
)

COLAB_BIN = Path('/Users/jiangzhiwei/.local/bin/colab')
COLAB_PYTHON = Path('/Users/jiangzhiwei/.local/share/uv/tools/google-colab-cli/bin/python')
DEFAULT_SESSION = 'quant-opt-cpu'
DEFAULT_UPLOAD_CHUNK_MB = 3
DEFAULT_DOWNLOAD_CHUNK_MB = 1.5
REMOTE_WORK_DIR = '/content/optlab_work'
REMOTE_DONE_SENTINEL = '[Remote OptLab ALL DONE]'
OUT_REPORT_REL = (
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent16_colab_cpu_bench_runner/colab_outputs/'
    + REPORT_JSON_NAME
)

_SESSION_LINE_RE = re.compile(r'^\[([^\]]+)\]\s+((?:gpu|cpu|tpu)-[A-Za-z0-9_-]+)\s+\|', re.M)

# Strict positive allowlist regexes for EVERY tar archive member
_ALLOWLIST_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'^[A-Za-z0-9_-]+\.py$'),
    re.compile(r'^docs/tft_ablation_20261108/protocol\.json$'),
    re.compile(r'^roles/__init__\.py$'),
    re.compile(r'^roles/rsi_20261115/[A-Za-z0-9_-]+\.py$'),
    re.compile(r'^roles/rsi_20261115/multi_asset/[A-Za-z0-9_-]+\.py$'),
    re.compile(r'^roles/rsi_20261115/rl_crypto_next/[A-Za-z0-9_-]+\.py$'),
    re.compile(r'^roles/rsi_20261115/rl_crypto_next/hourly_1h/[A-Za-z0-9_-]+\.py$'),
    re.compile(r'^roles/rsi_20261115/rl_crypto_next/opt_lab/__init__\.py$'),
    re.compile(
        r'^roles/rsi_20261115/rl_crypto_next/opt_lab/'
        r'agent(0[1-9]|1[0-8])_[A-Za-z0-9_-]+/'
        r'(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py$'
    ),
    re.compile(
        r'^roles/rsi_20261115/rl_crypto_next/opt_lab/'
        r'agent(0[1-9]|1[0-8])_[A-Za-z0-9_-]+/'
        r'(?:colab_bench_spec|[A-Za-z0-9_-]+_colab_spec)\.json$'
    ),
)

_ALLOWLIST_DATA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'^checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/v(?:[7-9]|1[0-6])/[A-Za-z0-9._-]+_oos\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/hourly_1h/[A-Za-z0-9._-]+_oos\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/hourly_1h/mode_a_weights/[A-Za-z0-9._-]+\.npz$'),
    re.compile(r'^checkpoints/rl_crypto_next/hourly_1h_v2/[A-Za-z0-9._-]+_oos\.npz$'),
    re.compile(
        r'^roles/rsi_20261115/rl_crypto_next/opt_lab/'
        r'agent(0[1-9]|1[0-8])_[A-Za-z0-9_-]+/'
        r'(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9._-]+\.npz$'
    ),
    re.compile(
        r'^roles/rsi_20261115/rl_crypto_next/opt_lab/'
        r'agent(0[1-9]|1[0-8])_[A-Za-z0-9_-]+/'
        r'(?:[A-Za-z0-9_-]+/)*MANIFEST\.json$'
    ),
)


class TempFileTracker:
    """Automatic scoped `/tmp` cleaner guaranteeing zero leftover scratch artifacts."""

    def __init__(self) -> None:
        self._paths: list[Path] = []

    def track(self, path: Path) -> Path:
        p = Path(path)
        self._paths.append(p)
        return p

    def cleanup(self) -> list[str]:
        removed: list[str] = []
        for p in reversed(self._paths):
            try:
                if p.is_symlink() or p.is_file():
                    p.unlink(missing_ok=True)
                    removed.append(str(p))
                elif p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                    removed.append(str(p))
            except OSError:
                pass
        self._paths.clear()
        return removed

    def __enter__(self) -> 'TempFileTracker':
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


@contextlib.contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _jittered_delay(attempt: int, *, base: float = 2.0, cap: float = 40.0) -> float:
    return min(cap, base * (2 ** max(0, attempt - 1))) * random.uniform(0.75, 1.25)


def _is_permanent_colab_error(text: str) -> bool:
    low = (text or '').lower()
    return any(
        tok in low
        for tok in (
            '401 unauthorized',
            '404 not found',
            'not found in local',
            'no active session named',
            'session not found',
            '412 precondition',
        )
    )


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault('COLAB_CLI_REQUEST_TIMEOUT', '90')
    env.setdefault('COLAB_CLI_ASSIGN_RETRIES', '1')
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Strict Positive Allowlist & Tar Security Verification
# ==============================================================================
def validate_arcname(arcname: str, *, include_data: bool) -> list[str]:
    """Validate a single tar member arcname against the strict positive allowlist and <= 2026-09-01 ceiling."""
    issues: list[str] = []
    if not arcname or arcname.startswith('/') or '\\' in arcname:
        issues.append(f'invalid_path_root: {arcname!r}')
        return issues
    parts = arcname.split('/')
    if any(p in ('', '.', '..') for p in parts):
        issues.append(f'path_traversal_or_empty_segment: {arcname!r}')
    if any(p.startswith('.') for p in parts):
        issues.append(f'hidden_dot_segment: {arcname!r}')
    if '__pycache__' in parts or '.pytest_cache' in parts:
        issues.append(f'cache_dir_forbidden: {arcname!r}')

    issues.extend(check_text_data_ceiling(arcname, context='tar_member'))

    patterns = _ALLOWLIST_CODE_PATTERNS + (_ALLOWLIST_DATA_PATTERNS if include_data else ())
    if not any(pat.match(arcname) for pat in patterns):
        issues.append(f'outside_strict_allowlist(include_data={include_data}): {arcname!r}')
    return issues


def _build_compact_4h_bundle_cached(src_npz: Path, cache_path: Path) -> Path:
    """Create/reuse compact 4h bundle omitting `cov_shrunk` (reconstructed causally by `load_crypto_bundle`)."""
    import numpy as np

    with _file_lock(Path('/tmp/colab_optlab_compact.lock')):
        if cache_path.is_file() and cache_path.stat().st_mtime >= src_npz.stat().st_mtime:
            return cache_path
        with np.load(src_npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != 'cov_shrunk'}
        tmp_p = cache_path.with_name(f'.{cache_path.name}.tmp.{os.getpid()}')
        try:
            with tmp_p.open('wb') as f:
                np.savez_compressed(f, **arrays)
            os.replace(tmp_p, cache_path)
        finally:
            tmp_p.unlink(missing_ok=True)
    return cache_path


def _collect_spec_referenced_optlab_npzs(root: Path, discovered_specs: list[dict[str, Any]]) -> list[tuple[Path, str]]:
    """Collect validated small `<= 2026-09-01` `.npz` candidate files inside `opt_lab/` referenced by specs."""
    out: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for sm in discovered_specs:
        if not sm.get('valid_json') or not sm.get('firewall_ok'):
            continue
        sp = root / sm['rel_path']
        try:
            data = json.loads(sp.read_text(encoding='utf-8'))
        except Exception:
            continue

        def _scan(node: Any) -> None:
            if isinstance(node, dict):
                for v in node.values():
                    _scan(v)
            elif isinstance(node, list):
                for item in node:
                    _scan(item)
            elif isinstance(node, str) and node.endswith('.npz'):
                norm = node.replace('\\', '/').lstrip('./')
                if norm.startswith('roles/rsi_20261115/rl_crypto_next/opt_lab/agent') and norm not in seen:
                    p = root / norm
                    if p.is_file() and not p.is_symlink() and not validate_arcname(norm, include_data=True):
                        seen.add(norm)
                        out.append((p, norm))

        _scan(data)
    return sorted(out, key=lambda x: x[1])


def plan_optlab_tar_members(
    *,
    root: Path = ROOT,
    include_data: bool = False,
    bundles: tuple[str, ...] = ('u16_4h', 'u60_4h', 'u16_1h'),
    include_ckpts: bool = True,
    compact_4h: bool = True,
) -> dict[str, Any]:
    """Deterministically plan all files to pack (strict positive allowlist, zero hidden/git/cred files)."""
    root = Path(root).resolve()
    rsi_dir = root / 'roles' / 'rsi_20261115'
    pkg_dir = rsi_dir / 'rl_crypto_next'
    opt_root = pkg_dir / 'opt_lab'

    files: list[tuple[Path | None, str]] = []  # (None => auto-generated __init__.py)
    seen_arc: set[str] = set()

    def _add(src: Path | None, arcname: str) -> None:
        if arcname in seen_arc:
            return
        if src is not None:
            if src.is_symlink() or not src.is_file():
                raise ValueError(f'Refusing non-regular or symlinked file: {src}')
        errs = validate_arcname(arcname, include_data=include_data)
        if errs:
            raise ValueError(f'Tar allowlist firewall rejected {arcname}: {errs}')
        seen_arc.add(arcname)
        files.append((src, arcname))

    # 1. Core Python closure
    for py_f in sorted(root.glob('*.py')):
        if not py_f.is_symlink() and py_f.is_file() and not py_f.name.startswith('.'):
            _add(py_f, py_f.name)

    proto_f = root / 'docs' / 'tft_ablation_20261108' / 'protocol.json'
    if proto_f.is_file() and not proto_f.is_symlink():
        _add(proto_f, 'docs/tft_ablation_20261108/protocol.json')

    roles_init = root / 'roles' / '__init__.py'
    _add(roles_init if (roles_init.is_file() and not roles_init.is_symlink()) else None, 'roles/__init__.py')

    for py_f in sorted(rsi_dir.glob('*.py')):
        if not py_f.is_symlink() and py_f.is_file():
            _add(py_f, f'roles/rsi_20261115/{py_f.name}')

    for sub in ('multi_asset', 'rl_crypto_next'):
        sdir = rsi_dir / sub
        if sdir.is_dir():
            for py_f in sorted(sdir.glob('*.py')):
                if not py_f.is_symlink() and py_f.is_file():
                    _add(py_f, f'roles/rsi_20261115/{sub}/{py_f.name}')

    h1_dir = pkg_dir / 'hourly_1h'
    if h1_dir.is_dir():
        for py_f in sorted(h1_dir.glob('*.py')):
            if not py_f.is_symlink() and py_f.is_file():
                _add(py_f, f'roles/rsi_20261115/rl_crypto_next/hourly_1h/{py_f.name}')

    # 2. Auto-discovered opt_lab/agent{01..18}_*/ Python & validated colab_bench_spec.json ONLY
    discovery = discover_optlab_assets(root)
    opt_init = opt_root / '__init__.py'
    _add(
        opt_init if (opt_init.is_file() and not opt_init.is_symlink()) else None,
        'roles/rsi_20261115/rl_crypto_next/opt_lab/__init__.py',
    )

    for ag in discovery['agents']:
        adir = root / ag['rel_dir']
        ainit = adir / '__init__.py'
        _add(
            ainit if (ainit.is_file() and not ainit.is_symlink()) else None,
            f"roles/rsi_20261115/rl_crypto_next/opt_lab/{ag['agent']}/__init__.py",
        )
        # Walk non-hidden Python subpackages cleanly (skipping __pycache__, .pytest_cache, symlinks)
        for p in sorted(adir.rglob('*.py')):
            if p.is_symlink() or not p.is_file():
                continue
            rel_p = str(p.relative_to(root)).replace('\\', '/')
            if any(seg.startswith('.') or seg in ('__pycache__', '.pytest_cache') for seg in rel_p.split('/')):
                continue
            _add(p, rel_p)
        # Include validated colab_bench_spec.json & *_colab_spec.json
        for sp_name in sorted(adir.glob('*spec*.json')):
            if sp_name.is_symlink() or not sp_name.is_file():
                continue
            if not (sp_name.name == 'colab_bench_spec.json' or sp_name.name.endswith('_colab_spec.json')):
                continue
            rel_s = str(sp_name.relative_to(root)).replace('\\', '/')
            parsed = json.loads(sp_name.read_text(encoding='utf-8'))
            fw = audit_spec_data_firewall(parsed, rel_s)
            if not fw['ok']:
                raise ValueError(f'Refusing spec that failed <= {MAX_ALLOWED_DATE_ISO} firewall ({rel_s}): {fw["issues"]}')
            _add(sp_name, rel_s)

    # 3. Optional strictly allowlisted <= 2026-09-01 frozen bundles & checkpoints
    selected_bundles: list[str] = []
    if include_data:
        for bkey in bundles:
            if bkey not in ALLOWED_FROZEN_BUNDLES:
                raise ValueError(f'Bundle key {bkey!r} not in strict allowlist {sorted(ALLOWED_FROZEN_BUNDLES)}')
            arc = ALLOWED_FROZEN_BUNDLES[bkey]
            src = root / arc
            if not src.is_file():
                raise FileNotFoundError(f'Missing required <= {MAX_ALLOWED_DATE_ISO} frozen bundle: {src}')
            selected_bundles.append(bkey)
            # Note: compact_4h caching happens at actual packaging time, plan records canonical source
            _add(src, arc)

        if include_ckpts:
            ckpt_root = root / 'checkpoints' / 'rl_crypto_next'
            for gen_dir in ALLOWED_CKPT_GEN_DIRS:
                gpath = ckpt_root / gen_dir
                if gpath.is_dir():
                    for npz_p in sorted(gpath.glob('*_oos.npz')):
                        if not npz_p.is_symlink() and npz_p.is_file():
                            _add(npz_p, f'checkpoints/rl_crypto_next/{gen_dir}/{npz_p.name}')
            for h_sub in ('hourly_1h', 'hourly_1h_v2'):
                hpath = ckpt_root / h_sub
                if hpath.is_dir():
                    for npz_p in sorted(hpath.glob('*_oos.npz')):
                        if not npz_p.is_symlink() and npz_p.is_file():
                            _add(npz_p, f'checkpoints/rl_crypto_next/{h_sub}/{npz_p.name}')
            ma_dir = ckpt_root / 'hourly_1h' / 'mode_a_weights'
            if ma_dir.is_dir():
                for npz_p in sorted(ma_dir.glob('*.npz')):
                    if not npz_p.is_symlink() and npz_p.is_file():
                        _add(npz_p, f'checkpoints/rl_crypto_next/hourly_1h/mode_a_weights/{npz_p.name}')

            for cand_src, cand_arc in _collect_spec_referenced_optlab_npzs(root, discovery['specs']):
                _add(cand_src, cand_arc)

            # Include all allowlisted <= 2026-09-01 opt_lab candidate .npz & MANIFEST.json fixtures (~17.7 MB total)
            for ag in discovery['agents']:
                adir = root / ag['rel_dir']
                for pat in ('*.npz', 'MANIFEST.json'):
                    for fp in sorted(adir.rglob(pat)):
                        if fp.is_symlink() or not fp.is_file():
                            continue
                        rel_f = str(fp.relative_to(root)).replace('\\', '/')
                        if any(seg.startswith('.') or seg in ('__pycache__', '.pytest_cache') for seg in rel_f.split('/')):
                            continue
                        if not validate_arcname(rel_f, include_data=True):
                            _add(fp, rel_f)

    return {
        'include_data': include_data,
        'compact_4h': compact_4h,
        'selected_bundles': selected_bundles,
        'agent_dirs': [a['agent'] for a in discovery['agents']],
        'specs': discovery['specs'],
        'test_files': discovery['test_files'],
        'member_count': len(files),
        'members': files,
    }


def verify_tar_security_and_manifest(tar_path: Path, *, include_data: bool) -> dict[str, Any]:
    """Post-pack hard audit of EVERY tar member: allowlist, zero symlinks/git/creds, date ceiling."""
    tar_path = Path(tar_path)
    issues: list[str] = []
    member_names: list[str] = []
    npz_members: list[str] = []
    spec_members: list[str] = []
    py_members: list[str] = []

    with tarfile.open(tar_path, 'r:gz') as tf:
        for m in tf.getmembers():
            if not m.isfile():
                issues.append(f'non_regular_member(type={m.type!r}): {m.name!r}')
                continue
            member_names.append(m.name)
            issues.extend(validate_arcname(m.name, include_data=include_data))
            if m.name.endswith('.npz'):
                npz_members.append(m.name)
            elif m.name.endswith('colab_bench_spec.json'):
                spec_members.append(m.name)
            elif m.name.endswith('.py'):
                py_members.append(m.name)

    if not include_data and npz_members:
        issues.append(f'code_only_tar_contains_npz: {npz_members[:5]}')

    if issues:
        raise AssertionError(f'Tar security verification FAILED for {tar_path}: {issues[:10]}')

    return {
        'tar_path': str(tar_path),
        'size_bytes': int(tar_path.stat().st_size),
        'sha256': _sha256_file(tar_path),
        'include_data': include_data,
        'total_members': len(member_names),
        'py_count': len(py_members),
        'spec_count': len(spec_members),
        'npz_count': len(npz_members),
        'security_ok': True,
    }


def package_optlab_tar(
    out_tar: Path,
    *,
    root: Path = ROOT,
    include_data: bool = False,
    bundles: tuple[str, ...] = ('u16_4h', 'u60_4h', 'u16_1h'),
    include_ckpts: bool = True,
    compact_4h: bool = True,
) -> dict[str, Any]:
    """Atomically pack minimal code tar (or full allowlisted data tar) and verify security invariants."""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    plan = plan_optlab_tar_members(
        root=root,
        include_data=include_data,
        bundles=bundles,
        include_ckpts=include_ckpts,
        compact_4h=compact_4h,
    )

    compact_map: dict[str, Path] = {}
    if include_data and compact_4h:
        if 'u16_4h' in plan['selected_bundles']:
            compact_map[ALLOWED_FROZEN_BUNDLES['u16_4h']] = _build_compact_4h_bundle_cached(
                Path(root) / ALLOWED_FROZEN_BUNDLES['u16_4h'],
                Path('/tmp/u16_compact_binance_4h_bundle.npz'),
            )
        if 'u60_4h' in plan['selected_bundles']:
            compact_map[ALLOWED_FROZEN_BUNDLES['u60_4h']] = _build_compact_4h_bundle_cached(
                Path(root) / ALLOWED_FROZEN_BUNDLES['u60_4h'],
                Path('/tmp/u60_compact_binance_4h_bundle.npz'),
            )

    with _file_lock(Path('/tmp/colab_optlab_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with TemporaryDirectory(prefix='optlab_pack_init_') as td:
                empty_init = Path(td) / '__init__.py'
                empty_init.write_text('# Auto-generated package marker for Colab OptLab.\n', encoding='utf-8')
                gz_level = 1 if include_data else 6
                with tarfile.open(tmp_tar, 'w:gz', compresslevel=gz_level) as tf:
                    for src, arcname in plan['members']:
                        actual_src = compact_map.get(arcname, src) if src is not None else empty_init
                        tf.add(actual_src, arcname=arcname, recursive=False)
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)

    audit = verify_tar_security_and_manifest(out_tar, include_data=include_data)
    audit['agent_dirs'] = plan['agent_dirs']
    audit['selected_bundles'] = plan['selected_bundles']
    print(
        f"[OptLab Pack] {out_tar.name} = {audit['size_bytes'] / 1e6:.2f} MB "
        f"(include_data={include_data} | py={audit['py_count']} specs={audit['spec_count']} npz={audit['npz_count']})",
        flush=True,
    )
    return audit


# ==============================================================================
# Remote Colab Bootstrap Script Generator (Verified by `compile()` for BOTH modes!)
# ==============================================================================
def build_remote_optlab_bootstrap_script(
    *,
    archive_name: str,
    out_tar_name: str,
    include_data: bool,
    agents_csv: str = '',
    skip_tests: bool = False,
    skip_specs: bool = False,
    skip_cold_bench: bool = False,
    skip_parity: bool = False,
    validate_specs_only: bool = False,
    per_file_timeout: int = 240,
    spec_cmd_timeout: int = 360,
    dl_chunk_mb: float = DEFAULT_DOWNLOAD_CHUNK_MB,
) -> str:
    """Build self-contained remote Colab runner script with chunk reassembly, suite execution, and SHA-256 chunked outputs."""
    dl_chunk_bytes = max(int(round(float(dl_chunk_mb) * 1024 * 1024)), 262144)

    cli_args: list[str] = [
        '--work-root', REMOTE_WORK_DIR,
        '--out-json', f'{REMOTE_WORK_DIR}/{OUT_REPORT_REL}',
        '--per-file-timeout', str(int(per_file_timeout)),
        '--spec-cmd-timeout', str(int(spec_cmd_timeout)),
    ]
    if agents_csv.strip():
        cli_args.extend(['--agents', agents_csv.strip()])
    if skip_tests:
        cli_args.append('--skip-tests')
    if skip_specs:
        cli_args.append('--skip-specs')
    if skip_cold_bench:
        cli_args.append('--skip-cold-bench')
    if skip_parity:
        cli_args.append('--skip-parity')
    if validate_specs_only:
        cli_args.append('--validate-specs-only')

    # When include_data=False (code-only --reuse-session), preserve /content/optlab_work/checkpoints!
    # Always refresh `roles` so stale deleted agent files never linger across iterations.
    clean_code_block = (
        "    for _sub in ('roles', 'docs'):\n"
        "        _sp = work / _sub\n"
        "        if _sp.exists():\n"
        "            shutil.rmtree(_sp)\n"
    )

    return f"""import glob, hashlib, json, os, shutil, sys, tarfile, time
from pathlib import Path

WORK = Path({REMOTE_WORK_DIR!r})
INCLUDE_DATA = {bool(include_data)!r}
ARCHIVE_NAME = {archive_name!r}
OUT_TAR_NAME = {out_tar_name!r}
OUT_REPORT_REL = {OUT_REPORT_REL!r}
SUITE_ARGV = {cli_args!r}
DL_CHUNK_BYTES = {dl_chunk_bytes}

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['OPTLAB_REMOTE_COLAB'] = '1'


def _safe_extract_tar(tar_path: Path, dst: Path) -> None:
    dst_res = dst.resolve()
    with tarfile.open(tar_path, 'r:gz') as tf:
        for member in tf.getmembers():
            if not member.isfile():
                raise ValueError(f'Unexpected non-file tar member: {{member.name}}')
            target = (dst_res / member.name).resolve()
            if not str(target).startswith(str(dst_res) + os.sep):
                raise ValueError(f'Path traversal blocked: {{member.name}}')
        tf.extractall(dst_res)


def _run_main() -> None:
    t0 = time.perf_counter()
    work = WORK
    work.mkdir(parents=True, exist_ok=True)
{clean_code_block}
    archive_path = Path('/content') / ARCHIVE_NAME
    parts = sorted(Path('/content').glob(ARCHIVE_NAME + '.part_*'))
    if parts:
        with archive_path.open('wb') as dst:
            for p in parts:
                dst.write(p.read_bytes())
                p.unlink()
        print(
            f'[Remote OptLab] reassembled {{len(parts)}} upload chunks -> {{archive_path.stat().st_size / 1e6:.2f}} MB',
            flush=True,
        )

    _safe_extract_tar(archive_path, work)
    try:
        archive_path.unlink(missing_ok=True)
    except OSError:
        pass

    if str(work) not in sys.path:
        sys.path.insert(0, str(work))
    os.chdir(work)

    try:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    print(
        f'[Remote OptLab] extract={{time.perf_counter() - t0:.1f}}s | include_data={{INCLUDE_DATA}} | cwd={{work}}',
        flush=True,
    )

    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
        main as suite_main,
    )

    report = suite_main(SUITE_ARGV)

    out_tar = Path('/content') / OUT_TAR_NAME
    for stale in glob.glob(str(out_tar) + '.dlpart_*'):
        try:
            os.remove(stale)
        except OSError:
            pass

    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in (OUT_REPORT_REL, OUT_REPORT_REL + '.sha256'):
            p = work / rel
            if p.is_file():
                tf.add(p, arcname=rel, recursive=False)
        # Mirror any sibling JSON outputs strictly inside agent16 colab_outputs/sibling_reports/<agent>/
        opt_root = work / 'roles/rsi_20261115/rl_crypto_next/opt_lab'
        sib_prefix = 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent16_colab_cpu_bench_runner/colab_outputs/sibling_reports'
        if opt_root.is_dir():
            seen_sib: set[str] = set()
            for pat in (
                'agent*/colab_outputs/*.json*',
                'agent*/colab_*.json*',
                'agent*/COLAB_BENCH_RESULTS*.json*',
                'agent*/*COLAB_REPORT*.json*',
                'agent*/V18_COLAB*.json*',
                'agent*/*_colab_report*.json*',
                'agent*/LEADERBOARD_ROUND_*.json*',
                'agent10_validation_gate/ROUND_7_REPORT.json*',
            ):
                for jp in sorted(opt_root.glob(pat)):
                    if jp.name == 'colab_bench_spec.json' or jp.name.endswith('_colab_spec.json'):
                        continue
                    if jp.is_file() and jp.stat().st_size <= 16 * 1024 * 1024:
                        rel_j = str(jp.relative_to(work))
                        if rel_j in (OUT_REPORT_REL, OUT_REPORT_REL + '.sha256') or rel_j in seen_sib:
                            continue
                        seen_sib.add(rel_j)
                        ag_name = jp.relative_to(opt_root).parts[0]
                        tf.add(jp, arcname=f'{{sib_prefix}}/{{ag_name}}/{{jp.name}}', recursive=False)

    full_h = hashlib.sha256()
    parts_meta = []
    total_bytes = 0
    with out_tar.open('rb') as src:
        idx = 0
        while True:
            buf = src.read(DL_CHUNK_BYTES)
            if not buf:
                break
            full_h.update(buf)
            part_name = f'{{out_tar.name}}.dlpart_{{idx:05d}}'
            part_path = out_tar.parent / part_name
            part_path.write_bytes(buf)
            parts_meta.append({{
                'name': part_name,
                'bytes': len(buf),
                'sha256': hashlib.sha256(buf).hexdigest(),
            }})
            total_bytes += len(buf)
            idx += 1

    full_sha = full_h.hexdigest()
    manifest = {{
        'archive': out_tar.name,
        'total_bytes': total_bytes,
        'sha256': full_sha,
        'chunk_bytes': DL_CHUNK_BYTES,
        'overall_pass': bool(report.get('overall_pass', False)),
        'parts': parts_meta,
    }}
    Path(str(out_tar) + '.manifest.json').write_text(json.dumps(manifest, indent=2) + '\\n', encoding='utf-8')
    print(
        f'{REMOTE_DONE_SENTINEL} archive={{out_tar}} ({{total_bytes / 1e6:.2f}} MB) '
        f'parts={{len(parts_meta)}} sha256={{full_sha[:16]}} overall_pass={{manifest["overall_pass"]}}',
        flush=True,
    )


if __name__ == '__main__':
    _run_main()
"""


# ==============================================================================
# Isolated `/tmp` `CLEAN_IMPORT_CLOSURE_OK` + `compile()` Preflight
# ==============================================================================
def run_local_preflight(
    *,
    root: Path = ROOT,
    bundles: tuple[str, ...] = ('u16_4h', 'u60_4h', 'u16_1h'),
    verify_full_data_plan: bool = True,
    strict_sibling_syntax: bool = True,
) -> dict[str, Any]:
    """Mac-safe lightweight preflight:
      1. `compile()` check on local launcher, remote runner, AND generated bootstrap scripts
         for BOTH `include_data=True` and `include_data=False`.
      2. Build minimal code tar (`include_data=False`), verify strict allowlist security, extract into
         an isolated `/tmp/optlab_clean_closure_*` directory, and run clean subprocess import & py_compile
         verification asserting exact `CLEAN_IMPORT_CLOSURE_OK` sentinel.
      3. Verify `include_data=True` member plan & <= 2026-09-01 bundle existence/allowlist.
      4. Automatic `/tmp` cleanup.
    """
    t0 = time.perf_counter()
    root = Path(root).resolve()

    # 1. `compile()` preflight for launcher, remote runner, AND BOTH include_data=True & include_data=False bootstraps
    compile_targets: list[tuple[str, str]] = [
        ('colab_optlab_verify_launcher.py', (AGENT16_DIR / 'colab_optlab_verify_launcher.py').read_text(encoding='utf-8')),
        ('remote_optlab_suite.py', (AGENT16_DIR / 'remote_optlab_suite.py').read_text(encoding='utf-8')),
    ]
    for inc_flag in (False, True):
        src = build_remote_optlab_bootstrap_script(
            archive_name='optlab_data.tar.gz' if inc_flag else 'optlab_code.tar.gz',
            out_tar_name='optlab_outputs.tar.gz',
            include_data=inc_flag,
        )
        compile_targets.append((f'remote_bootstrap_include_data_{inc_flag}.py', src))

    compiled_names: list[str] = []
    for fname, source_text in compile_targets:
        compile(source_text, fname, 'exec')
        compiled_names.append(fname)

    # 2. Pack minimal code tar & run isolated `/tmp` CLEAN_IMPORT_CLOSURE_OK check
    with TemporaryDirectory(prefix='optlab_clean_closure_', dir='/tmp') as td:
        td_path = Path(td).resolve()
        code_tar = td_path / 'optlab_code_preflight.tar.gz'
        code_audit = package_optlab_tar(code_tar, root=root, include_data=False)

        extract_dir = (td_path / 'isolated_repo').resolve()
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(code_tar, 'r:gz') as tf:
            tf.extractall(extract_dir)

        probe_script = td_path / 'closure_probe.py'
        probe_script.write_text(
            """import importlib, json, py_compile, sys
from pathlib import Path

iso = Path(sys.argv[1]).resolve()
resolved_sys_path = [str(Path(p).resolve()) for p in sys.path if p]
assert str(iso) in resolved_sys_path, f'Isolated root missing from sys.path: {iso} not in {resolved_sys_path[:5]}'

# Verify critical core + opt16 import closure strictly inside isolated /tmp extraction
required_mods = [
    'roles.rsi_20261115.causal_data',
    'roles.rsi_20261115.evaluators',
    'roles.rsi_20261115.rl_crypto_next.core_env',
    'roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h',
    'roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid',
    'roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite',
    'roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.colab_optlab_verify_launcher',
]
for mname in required_mods:
    mod = importlib.import_module(mname)
    mfile = Path(getattr(mod, '__file__', '')).resolve()
    assert str(mfile).startswith(str(iso)), f'Module leaked outside isolated /tmp: {mname} -> {mfile}'

# py_compile every packaged opt_lab/agent*/*.py inside isolated extraction
opt_root = iso / 'roles/rsi_20261115/rl_crypto_next/opt_lab'
py_checked = 0
sibling_syntax_errors = []
for py_p in sorted(opt_root.rglob('*.py')):
    rel_py = str(py_p.relative_to(iso))
    try:
        py_compile.compile(str(py_p), doraise=True)
        py_checked += 1
    except py_compile.PyCompileError as exc:
        if 'agent16_colab_cpu_bench_runner' in rel_py:
            raise
        sibling_syntax_errors.append({'file': rel_py, 'error': str(exc).strip()})

# Verify auto-discovery & spec firewalls inside isolated extraction
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
    discover_optlab_assets,
)
disc = discover_optlab_assets(iso)
assert all(s['firewall_ok'] for s in disc['specs']), f'Firewall failed: {disc["specs"]}'
print(json.dumps({
    'py_checked': py_checked,
    'sibling_syntax_errors': sibling_syntax_errors,
    'agents': len(disc['agents']),
    'specs': len(disc['specs']),
    'tests': len(disc['test_files']),
}))
print('CLEAN_IMPORT_CLOSURE_OK')
""",
            encoding='utf-8',
        )

        # Strictly scrub real repo from PYTHONPATH so zero accidental host-repo imports can hide missing files!
        clean_env = {
            'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
            'HOME': os.environ.get('HOME', '/tmp'),
            'PYTHONPATH': str(extract_dir),
            'PYTHONDONTWRITEBYTECODE': '1',
        }
        proc = subprocess.run(
            [sys.executable, '-s', str(probe_script), str(extract_dir)],
            cwd=str(extract_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        combined = (proc.stdout or '') + '\n' + (proc.stderr or '')
        if proc.returncode != 0 or 'CLEAN_IMPORT_CLOSURE_OK' not in combined:
            raise AssertionError(f'Isolated /tmp closure preflight FAILED (rc={proc.returncode}):\n{combined}')

        closure_stats: dict[str, Any] = {}
        for ln in (proc.stdout or '').splitlines():
            ln_s = ln.strip()
            if ln_s.startswith('{') and ln_s.endswith('}'):
                closure_stats = json.loads(ln_s)

        sib_errs = closure_stats.get('sibling_syntax_errors') or []
        if strict_sibling_syntax and sib_errs:
            raise AssertionError(
                f'Isolated /tmp closure preflight found {len(sib_errs)} sibling syntax error(s) '
                f'(pass --allow-sibling-syntax-warnings to proceed for healthy agents): {sib_errs}'
            )

    # 3. Validate include_data=True member plan & bundle allowlist
    data_plan_summary: dict[str, Any] = {'verified': False}
    if verify_full_data_plan:
        data_plan = plan_optlab_tar_members(root=root, include_data=True, bundles=bundles, include_ckpts=True)
        data_plan_summary = {
            'verified': True,
            'member_count': data_plan['member_count'],
            'selected_bundles': data_plan['selected_bundles'],
            'agent_count': len(data_plan['agent_dirs']),
            'spec_count': len(data_plan['specs']),
            'test_file_count': len(data_plan['test_files']),
        }

    result = {
        'preflight_ok': True,
        'sentinel': 'CLEAN_IMPORT_CLOSURE_OK',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'compiled_targets': compiled_names,
        'code_tar_audit': code_audit,
        'isolated_closure_stats': closure_stats,
        'include_data_plan': data_plan_summary,
    }
    print(
        f"[OptLab Preflight] CLEAN_IMPORT_CLOSURE_OK | compiled={len(compiled_names)} "
        f"| py={closure_stats.get('py_checked')} | agents={closure_stats.get('agents')} "
        f"| specs={closure_stats.get('specs')} | tests={closure_stats.get('tests')} "
        f"| elapsed={result['elapsed_sec']}s",
        flush=True,
    )
    return result


# ==============================================================================
# Bulletproof Colab CLI Transport (ALWAYS `colab exec -s <sess> -f <script>`)
# ==============================================================================
def _list_server_sessions(*, colab_bin: Path = COLAB_BIN, retries: int = 5) -> dict[str, str]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = subprocess.run(
                [str(colab_bin), 'sessions'],
                capture_output=True, text=True, check=True, timeout=35, env=_colab_env(),
            )
            txt = (p.stdout or '') + '\n' + (p.stderr or '')
            return {ep: name.strip() for name, ep in _SESSION_LINE_RE.findall(txt)}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(_jittered_delay(attempt, base=2.0, cap=20.0))
    assert last_err is not None
    raise last_err


def _unassign_endpoint(endpoint: str) -> None:
    if not COLAB_PYTHON.is_file():
        return
    for attempt in range(1, 4):
        p = subprocess.run(
            [str(COLAB_PYTHON), '-c', f'from colab_cli.common import state; state.client.unassign({endpoint!r})'],
            capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
        )
        if p.returncode == 0:
            return
        time.sleep(_jittered_delay(attempt, base=2.0, cap=12.0))


def exec_script_with_retries(
    session: str,
    script_path: Path,
    *,
    colab_bin: Path = COLAB_BIN,
    timeout: float = 45.0,
    retries: int = 5,
) -> subprocess.CompletedProcess[str]:
    """Execute a local Python file on Colab strictly via `colab exec -s <sess> -f <script>`."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return subprocess.run(
                [str(colab_bin), 'exec', '-s', session, '--timeout', str(timeout), '-f', str(script_path)],
                capture_output=True,
                text=True,
                check=True,
                timeout=max(int(timeout) + 30, 60) if timeout > 0 else None,
                env=_colab_env(),
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_err = exc
            err_txt = (getattr(exc, 'stderr', '') or '') + '\n' + (getattr(exc, 'stdout', '') or '')
            if _is_permanent_colab_error(err_txt):
                raise
            wait_s = _jittered_delay(attempt, base=2.5, cap=25.0)
            print(f'[OptLab Exec Retry {attempt}/{retries}] {script_path.name} failed; sleeping {wait_s:.1f}s...', flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _upload_with_retries(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    colab_bin: Path = COLAB_BIN,
    retries: int = 7,
    timeout: float = 180.0,
) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(colab_bin), 'upload', '-s', session, str(local_path), remote_path],
                capture_output=True, text=True, check=True, timeout=timeout, env=_colab_env(),
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_err = exc
            err_txt = (getattr(exc, 'stderr', '') or '') + '\n' + (getattr(exc, 'stdout', '') or '')
            if _is_permanent_colab_error(err_txt):
                raise
            wait_s = _jittered_delay(attempt, base=3.0, cap=40.0)
            print(f'[OptLab Upload Retry {attempt}/{retries}] {local_path.name} failed; sleeping {wait_s:.1f}s...', flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _download_with_retries(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    colab_bin: Path = COLAB_BIN,
    retries: int = 7,
    timeout: float = 120.0,
    expected_sha256: str | None = None,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_name(f'.{local_path.name}.tmp.{os.getpid()}')
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            tmp.unlink(missing_ok=True)
            subprocess.run(
                [str(colab_bin), 'download', '-s', session, remote_path, str(tmp)],
                capture_output=True, text=True, check=True, timeout=timeout, env=_colab_env(),
            )
            if expected_sha256 is not None:
                got = _sha256_file(tmp)
                if got != expected_sha256:
                    raise ValueError(f'Chunk SHA-256 mismatch for {remote_path}: {got} != {expected_sha256}')
            os.replace(tmp, local_path)
            return
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
            err_txt = (getattr(exc, 'stderr', '') or '') + '\n' + (getattr(exc, 'stdout', '') or '')
            if _is_permanent_colab_error(err_txt):
                raise
            wait_s = _jittered_delay(attempt, base=2.5, cap=40.0)
            print(f'[OptLab Download Retry {attempt}/{retries}] {remote_path} failed ({type(exc).__name__}); sleeping {wait_s:.1f}s...', flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = DEFAULT_UPLOAD_CHUNK_MB,
    retries: int = 7,
    colab_bin: Path = COLAB_BIN,
) -> list[str]:
    """Upload archive in 3 MB chunks (default) with stale remote part cleanup via `colab exec -s <sess> -f <script>`."""
    size = local_path.stat().st_size
    chunk_bytes = max(int(chunk_mb), 1) * 1024 * 1024

    with TemporaryDirectory(prefix='optlab_up_clean_') as td:
        clean_py = Path(td) / f'clean_parts_{session}_{os.getpid()}.py'
        clean_py.write_text(
            f"import glob, os\n"
            f"for p in glob.glob({remote_path!r} + '.part_*'):\n"
            f"    try: os.remove(p)\n"
            f"    except OSError: pass\n",
            encoding='utf-8',
        )
        exec_script_with_retries(session, clean_py, colab_bin=colab_bin, timeout=25.0, retries=3)

    if size <= chunk_bytes:
        _upload_with_retries(session, local_path, remote_path, colab_bin=colab_bin, retries=retries)
        return [remote_path]

    remote_parts: list[str] = []
    n_parts = (size + chunk_bytes - 1) // chunk_bytes
    print(f'[OptLab Chunked Upload] {local_path.name} ({size / 1e6:.2f} MB) -> {n_parts} x {chunk_mb} MB chunks', flush=True)
    with TemporaryDirectory(prefix='optlab_up_parts_') as td:
        td_p = Path(td)
        with local_path.open('rb') as src:
            for idx in range(n_parts):
                buf = src.read(chunk_bytes)
                part_local = td_p / f'{local_path.name}.part_{idx:05d}'
                part_local.write_bytes(buf)
                part_remote = f'{remote_path}.part_{idx:05d}'
                _upload_with_retries(session, part_local, part_remote, colab_bin=colab_bin, retries=retries)
                remote_parts.append(part_remote)
                part_local.unlink(missing_ok=True)
                if (idx + 1) % 5 == 0 or (idx + 1) == n_parts:
                    print(f'  [OptLab Chunked Upload] {idx + 1}/{n_parts} chunks uploaded', flush=True)
    return remote_parts


def download_file_chunked_verified(
    session: str,
    remote_tar_path: str,
    local_tar_path: Path,
    *,
    retries: int = 7,
    colab_bin: Path = COLAB_BIN,
) -> str:
    """Download remote output tarball in SHA-256 verified chunks and verify full archive SHA-256 + tar integrity."""
    local_tar_path.parent.mkdir(parents=True, exist_ok=True)
    part_dir = local_tar_path.parent / f'.{local_tar_path.name}_dlparts_{os.getpid()}'
    part_dir.mkdir(parents=True, exist_ok=True)
    tmp_tar = local_tar_path.with_name(f'.{local_tar_path.name}.tmp.{os.getpid()}')

    try:
        manifest_remote = f'{remote_tar_path}.manifest.json'
        manifest_local = part_dir / 'manifest.json'
        _download_with_retries(session, manifest_remote, manifest_local, colab_bin=colab_bin, retries=retries, timeout=60.0)
        manifest = json.loads(manifest_local.read_text(encoding='utf-8'))
        parts = manifest['parts']
        expected_full_sha = str(manifest['sha256'])
        total_mb = float(manifest['total_bytes']) / 1e6
        print(
            f'[OptLab Chunked Download] {manifest["archive"]} ({total_mb:.2f} MB) -> {len(parts)} chunks (SHA-256 verified)',
            flush=True,
        )

        remote_dir = str(Path(remote_tar_path).parent)
        local_parts: list[Path] = []
        for idx, pmeta in enumerate(parts):
            pname = str(pmeta['name'])
            psha = str(pmeta['sha256'])
            plocal = part_dir / pname
            if plocal.is_file() and _sha256_file(plocal) == psha:
                local_parts.append(plocal)
                continue
            _download_with_retries(
                session, f'{remote_dir}/{pname}', plocal,
                colab_bin=colab_bin, retries=retries, timeout=120.0, expected_sha256=psha,
            )
            local_parts.append(plocal)

        full_h = hashlib.sha256()
        with tmp_tar.open('wb') as dst:
            for pl in local_parts:
                data = pl.read_bytes()
                full_h.update(data)
                dst.write(data)
        actual_sha = full_h.hexdigest()
        if actual_sha != expected_full_sha:
            raise AssertionError(f'Reassembled output tar SHA-256 mismatch: {actual_sha} != {expected_full_sha}')
        with tarfile.open(tmp_tar, 'r:gz') as tf:
            tf.getmembers()
        os.replace(tmp_tar, local_tar_path)
        print(f'[OptLab Chunked Download OK] {local_tar_path.name} sha256={expected_full_sha[:16]}...', flush=True)
        return expected_full_sha
    finally:
        tmp_tar.unlink(missing_ok=True)
        shutil.rmtree(part_dir, ignore_errors=True)


def poll_remote_optlab_log(
    session: str,
    *,
    poll_sec: int = 20,
    keepalive_every_sec: int = 180,
    max_wait_sec: int = 3600,
    log_tag: str = 'suite',
    colab_bin: Path = COLAB_BIN,
) -> str:
    """Poll detached remote OptLab log via HTTPS download + `-f` keepalive until sentinel."""
    log_remote = f'/content/optlab_{log_tag}.log'
    err_remote = f'/content/optlab_{log_tag}_err.flag'

    with TemporaryDirectory(prefix=f'optlab_poll_{session}_') as td:
        td_p = Path(td)
        local_log = td_p / 'remote.log'
        local_log_tmp = td_p / 'remote.log.tmp'
        ka_py = td_p / 'keepalive.py'
        ka_py.write_text("import time; print('OPT16_KA', int(time.time()))\n", encoding='utf-8')

        printed_bytes = 0
        t0 = time.monotonic()
        last_ka = t0
        consec_dl_fail = 0

        while True:
            now = time.monotonic()
            if (now - last_ka) >= keepalive_every_sec:
                try:
                    subprocess.run(
                        [str(colab_bin), 'exec', '-s', session, '--timeout', '15', '-f', str(ka_py)],
                        capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
                    )
                except Exception:
                    pass
                last_ka = time.monotonic()

            try:
                local_log_tmp.unlink(missing_ok=True)
                p_dl = subprocess.run(
                    [str(colab_bin), 'download', '-s', session, log_remote, str(local_log_tmp)],
                    capture_output=True, text=True, check=False, timeout=45, env=_colab_env(),
                )
                dl_ok = (p_dl.returncode == 0) and local_log_tmp.is_file()
                dl_err = (p_dl.stderr or '').strip()
            except subprocess.TimeoutExpired:
                dl_ok = False
                dl_err = 'download poll timed out after 45s'

            if dl_ok:
                os.replace(local_log_tmp, local_log)
                consec_dl_fail = 0
                raw = local_log.read_bytes()
                if len(raw) > printed_bytes:
                    print(raw[printed_bytes:].decode('utf-8', errors='replace'), end='', flush=True)
                    printed_bytes = len(raw)
                txt = raw.decode('utf-8', errors='replace')
                if REMOTE_DONE_SENTINEL in txt:
                    return txt
                if 'Traceback (most recent call last):' in txt:
                    err_local = td_p / 'err.flag'
                    p_err = subprocess.run(
                        [str(colab_bin), 'download', '-s', session, err_remote, str(err_local)],
                        capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
                    )
                    if p_err.returncode == 0:
                        raise RuntimeError(f'Remote OptLab suite failed on `{session}`:\n{txt[-2500:]}')
            else:
                local_log_tmp.unlink(missing_ok=True)
                consec_dl_fail += 1
                if _is_permanent_colab_error(dl_err):
                    raise RuntimeError(f'Colab session `{session}` lost permanently: {dl_err}')
                if consec_dl_fail >= 16:
                    raise RuntimeError(f'Lost contact with `{session}` ({consec_dl_fail} failed polls): {dl_err}')

            if (time.monotonic() - t0) > max_wait_sec:
                raise TimeoutError(f'Remote OptLab suite exceeded {max_wait_sec}s on `{session}`')
            time.sleep(poll_sec * random.uniform(0.85, 1.15))


def run_remote_optlab_detached_and_poll(
    session: str,
    remote_script_path: str,
    *,
    poll_sec: int = 20,
    max_wait_sec: int = 3600,
    log_tag: str = 'suite',
    colab_bin: Path = COLAB_BIN,
) -> str:
    """Launch detached OptLab runner under `setsid` via `colab exec -s <sess> -f <script>` and poll HTTPS log."""
    run_id = uuid.uuid4().hex[:12]
    log_remote = f'/content/optlab_{log_tag}.log'
    done_remote = f'/content/optlab_{log_tag}_done.flag'
    err_remote = f'/content/optlab_{log_tag}_err.flag'
    pid_remote = f'/content/optlab_{log_tag}.pid'
    rid_remote = f'/content/optlab_{log_tag}_run.id'
    lock_remote = f'/content/optlab_{log_tag}_launch.lock'

    with TemporaryDirectory(prefix='optlab_bg_launch_') as td:
        launcher_local = Path(td) / f'launch_optlab_{session}_{run_id}.py'
        launcher_local.write_text(
            f"import fcntl, os, signal, subprocess, time\n"
            f"with open({lock_remote!r}, 'a+') as lf:\n"
            f"    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
            f"    if os.path.exists({rid_remote!r}) and open({rid_remote!r}).read().strip() == {run_id!r}:\n"
            f"        print('ALREADY_LAUNCHED', {run_id!r}, flush=True)\n"
            f"    else:\n"
            f"        if os.path.exists({pid_remote!r}):\n"
            f"            try:\n"
            f"                old_pid = int(open({pid_remote!r}).read().strip())\n"
            f"                os.killpg(old_pid, signal.SIGTERM)\n"
            f"                time.sleep(1.0)\n"
            f"                os.killpg(old_pid, signal.SIGKILL)\n"
            f"            except Exception:\n"
            f"                pass\n"
            f"        for p in ({log_remote!r}, {done_remote!r}, {err_remote!r}, {pid_remote!r}):\n"
            f"            if os.path.exists(p): os.remove(p)\n"
            f"        cmd = 'python3 -u {remote_script_path} > {log_remote} 2>&1 && echo OK > {done_remote} || echo FAIL > {err_remote}'\n"
            f"        p = subprocess.Popen(['bash', '-lc', cmd], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"        open({pid_remote!r}, 'w').write(str(p.pid))\n"
            f"        open({rid_remote!r}, 'w').write({run_id!r})\n"
            f"        print('LAUNCHED_OPTLAB_PID', p.pid, {run_id!r}, flush=True)\n",
            encoding='utf-8',
        )
        exec_script_with_retries(session, launcher_local, colab_bin=colab_bin, timeout=30.0, retries=5)

    return poll_remote_optlab_log(session, poll_sec=poll_sec, max_wait_sec=max_wait_sec, log_tag=log_tag, colab_bin=colab_bin)


def verify_downloaded_optlab_report(
    out_dir: Path = AGENT16_DIR / 'colab_outputs',
) -> dict[str, Any]:
    """Verify `OPTLAB_COLAB_BENCH_REPORT.json` against its `.sha256` sidecar and core invariants."""
    rep_path = Path(out_dir) / REPORT_JSON_NAME
    sha_path = Path(out_dir) / REPORT_SHA256_NAME
    if not rep_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError(f'Missing downloaded report or sha256 sidecar under {out_dir}')
    actual_sha = hashlib.sha256(rep_path.read_bytes()).hexdigest()
    expected_sha = sha_path.read_text(encoding='utf-8').strip().split()[0]
    if actual_sha != expected_sha:
        raise AssertionError(f'SHA-256 mismatch for {rep_path.name}: {actual_sha} != {expected_sha}')

    rep = json.loads(rep_path.read_text(encoding='utf-8'))
    if rep.get('data_ceiling_iso') != MAX_ALLOWED_DATE_ISO:
        raise AssertionError(f'Unexpected data_ceiling_iso: {rep.get("data_ceiling_iso")}')
    if (rep.get('runtime') or {}).get('allow_tf32_disabled') is not True:
        raise AssertionError('Expected allow_tf32_disabled == True in remote report')
    if not (rep.get('discovery') or {}).get('all_spec_firewalls_ok'):
        raise AssertionError('One or more discovered specs failed firewall audit')

    print(
        f"[OptLab Audit OK] sha256={actual_sha[:16]}... | overall_pass={rep.get('overall_pass')} "
        f"| tests_pass={(rep.get('unit_tests') or {}).get('total_passed', 0)} "
        f"| specs={(rep.get('colab_bench_specs') or {}).get('total_specs', 0)}",
        flush=True,
    )
    return rep


def _extract_verified_outputs_only(output_tar: Path, root: Path) -> list[str]:
    """Safely extract ONLY agent16 `colab_outputs/` JSON & SHA-256 artifacts (100% write-isolated!)."""
    extracted: list[str] = []
    root_res = Path(root).resolve()
    allowed_out_re = re.compile(
        r'^roles/rsi_20261115/rl_crypto_next/opt_lab/agent16_colab_cpu_bench_runner/colab_outputs/'
        r'(?:sibling_reports/agent(?:0[1-9]|1[0-8])_[A-Za-z0-9_-]+/)?'
        r'[A-Za-z0-9._-]+\.json(?:\.sha256)?$'
    )
    with tarfile.open(output_tar, 'r:gz') as tf:
        for member in tf.getmembers():
            if not member.isfile():
                raise ValueError(f'Refusing non-file member in output tar: {member.name}')
            if not allowed_out_re.match(member.name):
                raise ValueError(f'Refusing unexpected output tar member outside colab_outputs: {member.name}')
            target = (root_res / member.name).resolve()
            if not str(target).startswith(str(root_res) + os.sep):
                raise ValueError(f'Output tar path traversal blocked: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            assert src_f is not None
            tmp_dst = target.with_name(f'.{target.name}.tmp.{os.getpid()}')
            try:
                tmp_dst.write_bytes(src_f.read())
                os.replace(tmp_dst, target)
            finally:
                tmp_dst.unlink(missing_ok=True)
            extracted.append(member.name)
    return extracted


def _allocate_colab_session(
    session: str,
    *,
    runtime: str = 'cpu',
    high_mem: bool = False,
    preferred_gpus: tuple[str, ...] = ('L4', 'T4'),
    alloc_timeout_sec: int = 60,
    colab_bin: Path = COLAB_BIN,
) -> str:
    """Allocate a fresh Colab CPU (or GPU) session with orphan-endpoint cleanup."""
    with _file_lock(Path('/tmp/colab_optlab_alloc.lock')):
        subprocess.run([str(colab_bin), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
        before_eps = set(_list_server_sessions(colab_bin=colab_bin))

        if runtime == 'cpu':
            cmd_variants = [
                [str(colab_bin), 'new', '-s', session] + (['--high-mem'] if high_mem else []),
                [str(colab_bin), 'new', '-s', session],
            ]
            for cmd in cmd_variants:
                try:
                    p = subprocess.run(cmd, text=True, timeout=alloc_timeout_sec, env=_colab_env())
                    if p.returncode == 0:
                        return 'CPU_HIGHMEM' if '--high-mem' in cmd else 'CPU'
                except subprocess.TimeoutExpired:
                    pass
                subprocess.run([str(colab_bin), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                try:
                    for orphan, label in sorted(_list_server_sessions(colab_bin=colab_bin).items()):
                        if label == '?' and orphan not in before_eps:
                            _unassign_endpoint(orphan)
                except Exception:
                    pass
            raise RuntimeError(f'Failed to allocate Colab CPU session `{session}`')

        for gpu in preferred_gpus:
            for _try in (1, 2):
                try:
                    p = subprocess.run(
                        [str(colab_bin), 'new', '--gpu', gpu, '-s', session],
                        text=True, timeout=alloc_timeout_sec, env=_colab_env(),
                    )
                    if p.returncode == 0:
                        return gpu
                except subprocess.TimeoutExpired:
                    pass
                subprocess.run([str(colab_bin), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                try:
                    for orphan, label in sorted(_list_server_sessions(colab_bin=colab_bin).items()):
                        if label == '?' and orphan not in before_eps:
                            _unassign_endpoint(orphan)
                except Exception:
                    pass
                time.sleep(2.0)
        raise RuntimeError(f'Failed to allocate Colab GPU from {preferred_gpus}')


def run_colab_optlab_verify(
    *,
    session: str = DEFAULT_SESSION,
    runtime: str = 'cpu',
    high_mem: bool = False,
    preferred_gpus: tuple[str, ...] = ('L4', 'T4'),
    reuse_session: bool = False,
    existing_session: bool = False,
    include_data: bool | None = None,
    bundles: tuple[str, ...] = ('u16_4h', 'u60_4h', 'u16_1h'),
    include_ckpts: bool = True,
    chunk_mb: int = DEFAULT_UPLOAD_CHUNK_MB,
    dl_chunk_mb: float = DEFAULT_DOWNLOAD_CHUNK_MB,
    agents_csv: str = '',
    skip_tests: bool = False,
    skip_specs: bool = False,
    skip_cold_bench: bool = False,
    skip_parity: bool = False,
    validate_specs_only: bool = False,
    per_file_timeout: int = 240,
    spec_cmd_timeout: int = 360,
    keep_session: bool = False,
    skip_preflight: bool = False,
    allow_sibling_syntax_warnings: bool = False,
    root: Path = ROOT,
    colab_bin: Path = COLAB_BIN,
) -> dict[str, Any]:
    """End-to-end Colab OptLab verification pipeline with preflight, 3MB chunk upload, SHA-256 download,
    automatic `/tmp` cleanup, and immediate session release on success.
    """
    if not colab_bin.is_file():
        raise FileNotFoundError(f'colab CLI not found at {colab_bin}')
    https_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''
    ssl_cert = os.environ.get('SSL_CERT_FILE') or ''
    if ('127.0.0.1:' in https_proxy) and ('proxy_cert_' in ssl_cert):
        raise RuntimeError('Detected WebSocket-blocking sandbox proxy; execute from standard macOS Terminal.')

    eff_include_data = (not reuse_session) if include_data is None else bool(include_data)
    if not skip_preflight:
        run_local_preflight(
            root=root,
            bundles=bundles,
            verify_full_data_plan=eff_include_data,
            strict_sibling_syntax=not allow_sibling_syntax_warnings,
        )

    run_tag = uuid.uuid4().hex[:8]
    archive_name = f'optlab_verify_{"data" if eff_include_data else "code"}_{run_tag}.tar.gz'
    out_tar_name = f'optlab_verify_outputs_{run_tag}.tar.gz'

    failed = False
    remote_done = False
    chosen_runtime = 'REUSED' if (reuse_session or existing_session) else runtime

    with TempFileTracker() as tracker:
        scratch_dir = tracker.track(Path(tempfile.mkdtemp(prefix=f'optlab_launch_{run_tag}_')))
        upload_tar = scratch_dir / archive_name
        remote_py = scratch_dir / f'optlab_remote_exec_{run_tag}.py'
        probe_py = scratch_dir / f'optlab_probe_{run_tag}.py'
        output_tar = scratch_dir / out_tar_name

        package_optlab_tar(
            upload_tar,
            root=root,
            include_data=eff_include_data,
            bundles=bundles,
            include_ckpts=include_ckpts,
        )
        remote_src = build_remote_optlab_bootstrap_script(
            archive_name=archive_name,
            out_tar_name=out_tar_name,
            include_data=eff_include_data,
            agents_csv=agents_csv,
            skip_tests=skip_tests,
            skip_specs=skip_specs,
            skip_cold_bench=skip_cold_bench,
            skip_parity=skip_parity,
            validate_specs_only=validate_specs_only,
            per_file_timeout=per_file_timeout,
            spec_cmd_timeout=spec_cmd_timeout,
            dl_chunk_mb=dl_chunk_mb,
        )
        compile(remote_src, remote_py.name, 'exec')
        remote_py.write_text(remote_src.strip() + '\n', encoding='utf-8')
        probe_py.write_text(
            "import os, platform; print('OPTLAB_COLAB_PROBE_OK', platform.python_version(), os.cpu_count())\n",
            encoding='utf-8',
        )

        try:
            if not (reuse_session or existing_session):
                chosen_runtime = _allocate_colab_session(
                    session,
                    runtime=runtime,
                    high_mem=high_mem,
                    preferred_gpus=preferred_gpus,
                    colab_bin=colab_bin,
                )

            exec_script_with_retries(session, probe_py, colab_bin=colab_bin, timeout=30.0, retries=5)
            upload_file_chunked(
                session, upload_tar, f'/content/{archive_name}',
                chunk_mb=chunk_mb, retries=7, colab_bin=colab_bin,
            )
            _upload_with_retries(
                session, remote_py, f'/content/{remote_py.name}',
                colab_bin=colab_bin, retries=7,
            )

            print(f'[OptLab:{session}] Launching detached OptLab suite & polling HTTPS log...', flush=True)
            run_remote_optlab_detached_and_poll(
                session, f'/content/{remote_py.name}',
                poll_sec=20, log_tag=run_tag, colab_bin=colab_bin,
            )
            remote_done = True

            dl_sha = download_file_chunked_verified(
                session, f'/content/{out_tar_name}', output_tar,
                retries=7, colab_bin=colab_bin,
            )
            extracted = _extract_verified_outputs_only(output_tar, root)
            report = verify_downloaded_optlab_report(
                out_dir=Path(root) / Path(OUT_REPORT_REL).parent,
            )
            return {
                'session': session,
                'runtime': chosen_runtime,
                'include_data': eff_include_data,
                'output_tar_sha256': dl_sha,
                'extracted_files': extracted,
                'overall_pass': bool(report.get('overall_pass', False)),
                'report_path': str(Path(root) / OUT_REPORT_REL),
            }
        except Exception:
            failed = True
            raise
        finally:
            if failed and remote_done:
                print(
                    f'[OptLab:{session}] WARNING: Post-run download/verify failed; keeping `{session}` alive '
                    f'for recovery (`--attach-poll --session {session} --log-tag {run_tag} --out-tar-name {out_tar_name}`).',
                    flush=True,
                )
            elif not keep_session:
                # Immediate session release on success (or pre-completion failure)!
                subprocess.run([str(colab_bin), 'stop', '-s', session], check=False, env=_colab_env())


def attach_poll_and_download_optlab(
    *,
    session: str = DEFAULT_SESSION,
    log_tag: str,
    out_tar_name: str,
    keep_session: bool = False,
    root: Path = ROOT,
    colab_bin: Path = COLAB_BIN,
) -> dict[str, Any]:
    """Attach to an already-running remote OptLab suite, poll to completion, verify SHA-256, and release session."""
    failed = False
    remote_done = False
    with TempFileTracker() as tracker:
        scratch_dir = tracker.track(Path(tempfile.mkdtemp(prefix=f'optlab_attach_{log_tag}_')))
        output_tar = scratch_dir / out_tar_name
        try:
            poll_remote_optlab_log(session, poll_sec=20, log_tag=log_tag, colab_bin=colab_bin)
            remote_done = True
            dl_sha = download_file_chunked_verified(
                session, f'/content/{out_tar_name}', output_tar, retries=7, colab_bin=colab_bin,
            )
            extracted = _extract_verified_outputs_only(output_tar, root)
            report = verify_downloaded_optlab_report(out_dir=Path(root) / Path(OUT_REPORT_REL).parent)
            return {
                'session': session,
                'output_tar_sha256': dl_sha,
                'extracted_files': extracted,
                'overall_pass': bool(report.get('overall_pass', False)),
                'report_path': str(Path(root) / OUT_REPORT_REL),
            }
        except Exception:
            failed = True
            raise
        finally:
            if not (failed and remote_done) and not keep_session:
                subprocess.run([str(colab_bin), 'stop', '-s', session], check=False, env=_colab_env())


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-16 Colab OptLab Verification & Benchmark Launcher')
    parser.add_argument('--session', type=str, default=DEFAULT_SESSION)
    parser.add_argument('--runtime', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--high-mem', action='store_true', default=False, help='Request Colab high-RAM CPU shape')
    parser.add_argument('--no-high-mem', dest='high_mem', action='store_false')
    parser.add_argument('--gpu', type=str, default='L4,T4', help='GPU fallback list when --runtime gpu')
    parser.add_argument('--reuse-session', action='store_true', help='Reuse warm session & /content/optlab_work data (code-only tar)')
    parser.add_argument('--existing-session', action='store_true', help='Use existing live session with full upload')
    parser.add_argument('--include-data', dest='include_data', action='store_true', default=None)
    parser.add_argument('--code-only', dest='include_data', action='store_false')
    parser.add_argument('--bundles', type=str, default='u16_4h,u60_4h,u16_1h')
    parser.add_argument('--no-ckpts', action='store_true', help='Exclude frozen <=2026-09-01 v7..v16/1h checkpoints')
    parser.add_argument('--chunk-mb', type=int, default=DEFAULT_UPLOAD_CHUNK_MB)
    parser.add_argument('--dl-chunk-mb', type=float, default=DEFAULT_DOWNLOAD_CHUNK_MB)
    parser.add_argument('--agents', type=str, default='')
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--skip-specs', action='store_true')
    parser.add_argument('--skip-cold-bench', action='store_true')
    parser.add_argument('--skip-parity', action='store_true')
    parser.add_argument('--validate-specs-only', action='store_true')
    parser.add_argument('--per-file-timeout', type=int, default=240)
    parser.add_argument('--spec-cmd-timeout', type=int, default=360)
    parser.add_argument('--keep-session', action='store_true', help='Do NOT stop session on success')
    parser.add_argument('--allow-sibling-syntax-warnings', action='store_true', help='Report broken sibling .py syntax as warnings instead of aborting preflight')
    parser.add_argument('--preflight-only', action='store_true', help='Run local compile() + isolated /tmp CLEAN_IMPORT_CLOSURE_OK preflight only')
    parser.add_argument('--pack-only', action='store_true', help='Build upload tar + remote script into /tmp without invoking Colab')
    parser.add_argument('--out-tar', type=Path, default=None)
    parser.add_argument('--discover-only', action='store_true', help='Print auto-discovered agent{01..18} specs & tests JSON')
    parser.add_argument('--attach-poll', action='store_true', help='Attach to running remote OptLab job, download & verify')
    parser.add_argument('--log-tag', type=str, default='suite', help='Log tag for --attach-poll recovery')
    parser.add_argument('--out-tar-name', type=str, default='optlab_verify_outputs.tar.gz', help='Output tar name for --attach-poll')
    args = parser.parse_args(argv)

    bundle_tuple = tuple(b.strip() for b in args.bundles.split(',') if b.strip())
    gpus = tuple(g.strip().upper() for g in args.gpu.split(',') if g.strip())

    if args.discover_only:
        disc = discover_optlab_assets(ROOT)
        print(json.dumps(disc, indent=2))
        return disc

    if args.attach_poll:
        return attach_poll_and_download_optlab(
            session=args.session,
            log_tag=args.log_tag,
            out_tar_name=args.out_tar_name,
            keep_session=args.keep_session,
            root=ROOT,
        )

    if args.preflight_only:
        res = run_local_preflight(
            root=ROOT,
            bundles=bundle_tuple,
            verify_full_data_plan=True,
            strict_sibling_syntax=not args.allow_sibling_syntax_warnings,
        )
        print(json.dumps(res, indent=2))
        return res

    if args.pack_only:
        inc = (not args.reuse_session) if args.include_data is None else bool(args.include_data)
        out_tar = args.out_tar or Path(f'/tmp/optlab_verify_{"data" if inc else "code"}.tar.gz')
        audit = package_optlab_tar(
            out_tar,
            root=ROOT,
            include_data=inc,
            bundles=bundle_tuple,
            include_ckpts=not args.no_ckpts,
        )
        remote_src = build_remote_optlab_bootstrap_script(
            archive_name=out_tar.name,
            out_tar_name='optlab_verify_outputs.tar.gz',
            include_data=inc,
            agents_csv=args.agents,
            skip_tests=args.skip_tests,
            skip_specs=args.skip_specs,
            skip_cold_bench=args.skip_cold_bench,
            skip_parity=args.skip_parity,
            validate_specs_only=args.validate_specs_only,
            per_file_timeout=args.per_file_timeout,
            spec_cmd_timeout=args.spec_cmd_timeout,
            dl_chunk_mb=args.dl_chunk_mb,
        )
        compile(remote_src, 'remote_optlab_bootstrap.py', 'exec')
        remote_py = out_tar.with_suffix('').with_suffix('.remote_exec.py')
        remote_py.write_text(remote_src.strip() + '\n', encoding='utf-8')
        res = {'tar_audit': audit, 'remote_script': str(remote_py)}
        print(json.dumps(res, indent=2))
        return res

    return run_colab_optlab_verify(
        session=args.session,
        runtime=args.runtime,
        high_mem=args.high_mem,
        preferred_gpus=gpus,
        reuse_session=args.reuse_session,
        existing_session=args.existing_session,
        include_data=args.include_data,
        bundles=bundle_tuple,
        include_ckpts=not args.no_ckpts,
        chunk_mb=args.chunk_mb,
        dl_chunk_mb=args.dl_chunk_mb,
        agents_csv=args.agents,
        skip_tests=args.skip_tests,
        skip_specs=args.skip_specs,
        skip_cold_bench=args.skip_cold_bench,
        skip_parity=args.skip_parity,
        validate_specs_only=args.validate_specs_only,
        per_file_timeout=args.per_file_timeout,
        spec_cmd_timeout=args.spec_cmd_timeout,
        keep_session=args.keep_session,
        allow_sibling_syntax_warnings=args.allow_sibling_syntax_warnings,
    )


if __name__ == '__main__':
    main()
