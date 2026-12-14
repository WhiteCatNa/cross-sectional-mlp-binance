"""Opt-16 Remote Colab Benchmark, Unit-Test & UTC 4h-Compounded Parity Suite.

Designed to execute inside Colab (`/content/optlab_work`) via `colab_optlab_verify_launcher.py`.
DO NOT execute heavy phases locally on Mac (Cloud Rule V4).

Phases executed on Colab:
  1. Runtime & Firewall Audit: hardware, TF32=False enforcement, strict <= 2026-09-01 bundle ceiling.
  2. Auto-Discovered `opt_lab/agent{01..18}_*/` Unit Test Suite (per-file isolated pytest subprocesses).
  3. Auto-Discovered `opt_lab/agent{01..18}_*/colab_bench_spec.json` Validation & CPU-Eligible Execution.
  4. Canonical `u16_4h` & `u60_4h` / Disjoint `u44` Cold Benchmarks (`<= 2026-09-01` frozen bundles only).
  5. Canonical UTC 4h-Compounded Sharpe Parity Report (`u16_1h` vs `u16_4h`, `bars_per_year=2190`).
  6. Atomic `OPTLAB_COLAB_BENCH_REPORT.json` + `OPTLAB_COLAB_BENCH_REPORT.json.sha256` output.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner import (
    AGENT_DIR_RE,
    ALLOWED_FROZEN_BUNDLES,
    MAX_ALLOWED_DATE_ISO,
    REPORT_JSON_NAME,
    REPORT_SHA256_NAME,
)

BARS_PER_YEAR_4H = 2190
BARS_PER_YEAR_1H = 8760
BARS_PER_YEAR_1D = 365

# Matches explicit ISO dates (YYYY-MM-DD / YYYY-MM) or YYYYMM suffixes attached to bundle/data tokens
_ISO_DATE_RE = re.compile(r'(?<!\d)(20\d{2})[-_/]?(0[1-9]|1[0-2])(?:[-_/]?([0-3]\d))?(?!\d)')
_SUSPICIOUS_CRED_RE = re.compile(
    r'(^|/)\.git(/|$)|(^|/)\.env($|\.)|\.pem$|\.key$|id_rsa|client_secret|oauth_token|\.netrc|(^|/)\.ssh(/|$)',
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json_with_sha256(out_json: Path, payload: dict[str, Any]) -> tuple[Path, Path, str]:
    """Atomically write JSON report and its `<sha256>  <filename>` sidecar."""
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=False, default=str) + '\n').encode('utf-8')
    digest = hashlib.sha256(raw).hexdigest()

    tmp_json = out_json.with_name(f'.{out_json.name}.tmp.{os.getpid()}')
    sha_path = out_json.with_name(f'{out_json.name}.sha256')
    tmp_sha = sha_path.with_name(f'.{sha_path.name}.tmp.{os.getpid()}')
    try:
        tmp_json.write_bytes(raw)
        os.replace(tmp_json, out_json)
        tmp_sha.write_text(f'{digest}  {out_json.name}\n', encoding='utf-8')
        os.replace(tmp_sha, sha_path)
    finally:
        tmp_json.unlink(missing_ok=True)
        tmp_sha.unlink(missing_ok=True)
    return out_json, sha_path, digest


def _is_date_above_ceiling(year: int, month: int, day: int | None = None) -> bool:
    """Strictly enforce <= 2026-09-01 data ceiling."""
    if year > 2026:
        return True
    if year == 2026 and month > 9:
        return True
    if year == 2026 and month == 9 and day is not None and day > 1:
        return True
    return False


def check_text_data_ceiling(text: str, *, context: str = '') -> list[str]:
    """Check a path or date/scope string for dates strictly beyond 2026-09-01 or credential patterns."""
    issues: list[str] = []
    if _SUSPICIOUS_CRED_RE.search(text):
        issues.append(f'forbidden_cred_or_git_pattern({context}): {text!r}')

    # Ignore fixed repo/package identifiers and CLI RNG seed flags (`--seed 20261115`)
    scrubbed = text.replace('rsi_20261115', 'rsi_PKG').replace('20261108', 'PROTO').replace('20261114', 'REPO')
    scrubbed = re.sub(r'--seed\s+\d+', '--seed SEED', scrubbed)
    for m in _ISO_DATE_RE.finditer(scrubbed):
        yr = int(m.group(1))
        mo = int(m.group(2))
        dy = int(m.group(3)) if m.group(3) else None
        if dy is not None and (dy < 1 or dy > 31):
            continue
        if _is_date_above_ceiling(yr, mo, dy):
            issues.append(f'date_exceeds_2026_09_01({context}): token={m.group(0)!r} in {text!r}')
    return issues


def audit_spec_data_firewall(spec_data: Any, spec_rel_path: str) -> dict[str, Any]:
    """Audit a parsed `colab_bench_spec.json` for <= 2026-09-01 compliance and zero cred/lockbox leakage."""
    issues: list[str] = []
    if not isinstance(spec_data, dict):
        return {'ok': False, 'issues': [f'spec root must be JSON object: {spec_rel_path}']}

    def _walk(node: Any, key_path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f'{key_path}.{k}' if key_path else str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f'{key_path}[{idx}]')
        elif isinstance(node, str):
            low_k = key_path.lower()
            # Prohibition/denylist metadata fields declare what is FORBIDDEN, not requested data
            is_denylist_meta = any(
                tok in low_k
                for tok in ('forbidden', 'prohibited', 'excluded', 'disallowed', 'blocked', 'denied')
            )
            if is_denylist_meta:
                return
            is_path_or_date = (
                '.npz' in node.lower()
                or 'bundle' in low_k
                or 'date' in low_k
                or 'oos' in low_k
                or 'window' in low_k
                or 'scope' in low_k
                or 'dataset' in low_k
                or 'path' in low_k
                or 'cmd' in low_k
                or 'command' in low_k
                or 'ckpt' in low_k
            )
            if is_path_or_date:
                issues.extend(check_text_data_ceiling(node, context=key_path))
                # Strict check on referenced .npz bundle/checkpoint file paths (glob patterns allowed if clean)
                if node.lower().endswith('.npz'):
                    norm = node.replace('\\', '/').lstrip('./')
                    is_safe_glob = ('glob' in low_k or '*' in norm) and ('..' not in norm) and (not norm.startswith('/'))
                    bname = Path(norm).name
                    allowed_bundle_names = {
                        'u16_binance_4h_bundle.npz',
                        'u60_binance_4h_bundle.npz',
                        'u44_binance_4h_bundle.npz',
                        'u16_binance_1h_bundle.npz',
                    }
                    is_allowed_bundle = bname in allowed_bundle_names
                    is_allowed_ckpt = (
                        'checkpoints/v' in norm
                        or 'checkpoints/rl_crypto_next/v' in norm
                        or 'checkpoints/rl_crypto_next/hourly_1h' in norm
                        or 'opt_lab/agent' in norm
                    )
                    if not (is_safe_glob or is_allowed_bundle or is_allowed_ckpt):
                        issues.append(f'unallowlisted_npz_reference({key_path}): {node!r}')

    _walk(spec_data, '')
    return {'ok': len(issues) == 0, 'issues': issues}


def discover_optlab_assets(work_root: Path) -> dict[str, Any]:
    """Auto-discover every `opt_lab/agent{01..18}_*/` dir, `colab_bench_spec.json`, and unit test file."""
    opt_root = Path(work_root) / 'roles' / 'rsi_20261115' / 'rl_crypto_next' / 'opt_lab'
    agents: list[dict[str, Any]] = []
    specs: list[dict[str, Any]] = []
    test_files: list[dict[str, Any]] = []

    if not opt_root.is_dir():
        return {'opt_lab_root': str(opt_root), 'agents': [], 'specs': [], 'test_files': []}

    for adir in sorted(opt_root.iterdir(), key=lambda p: p.name):
        if not adir.is_dir() or adir.is_symlink():
            continue
        if not AGENT_DIR_RE.match(adir.name):
            continue

        rel_dir = str(adir.relative_to(work_root))
        spec_file = adir / 'colab_bench_spec.json'
        agent_tests: list[str] = []
        for p in sorted(adir.glob('*.py')):
            if p.is_symlink() or not p.is_file():
                continue
            if p.name.startswith('test_') or p.name.endswith('_test.py'):
                rel_t = str(p.relative_to(work_root))
                agent_tests.append(rel_t)
                test_files.append({'agent': adir.name, 'rel_path': rel_t, 'name': p.name})

        spec_meta: dict[str, Any] | None = None
        if spec_file.is_file() and not spec_file.is_symlink():
            rel_s = str(spec_file.relative_to(work_root))
            try:
                parsed = json.loads(spec_file.read_text(encoding='utf-8'))
                fw = audit_spec_data_firewall(parsed, rel_s)
                spec_meta = {
                    'agent': adir.name,
                    'rel_path': rel_s,
                    'valid_json': True,
                    'firewall_ok': fw['ok'],
                    'firewall_issues': fw['issues'],
                    'spec_version': parsed.get('spec_version'),
                    'owner': parsed.get('owner') or parsed.get('owner_agent') or parsed.get('agent'),
                }
            except Exception as exc:
                spec_meta = {
                    'agent': adir.name,
                    'rel_path': rel_s,
                    'valid_json': False,
                    'firewall_ok': False,
                    'firewall_issues': [f'json_parse_error: {exc}'],
                }
            specs.append(spec_meta)

        agents.append({
            'agent': adir.name,
            'rel_dir': rel_dir,
            'has_colab_bench_spec': spec_meta is not None,
            'test_count': len(agent_tests),
            'tests': agent_tests,
        })

    return {
        'opt_lab_root': str(opt_root),
        'agents': agents,
        'specs': specs,
        'test_files': test_files,
    }


def enforce_exact_fp32_remote() -> dict[str, Any]:
    """Disable TF32 unconditionally and capture runtime hardware telemetry."""
    info: dict[str, Any] = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': int(os.cpu_count() or 1),
        'cuda_available': False,
        'gpu_name': 'CPU',
        'allow_tf32_disabled': True,
    }
    try:
        page_sz = os.sysconf('SC_PAGE_SIZE')
        phys_pg = os.sysconf('SC_PHYS_PAGES')
        info['ram_gb'] = round((page_sz * phys_pg) / (1024.0 ** 3), 2)
    except Exception:
        info['ram_gb'] = None

    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info['torch_version'] = str(torch.__version__)
        info['cuda_available'] = bool(torch.cuda.is_available())
        info['gpu_name'] = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else 'CPU'
        info['allow_tf32_disabled'] = bool(
            (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
        )
    except Exception as exc:
        info['torch_error'] = str(exc)
    return info


def prepare_colab_compat_links(work_root: Path) -> list[str]:
    """Create workspace-local compatibility symlinks so sibling specs resolve bundle/checkpoint aliases."""
    created: list[str] = []
    work_root = Path(work_root).resolve()
    bundles_target = work_root / 'checkpoints' / 'rl_crypto_next' / 'bundles'
    ckpts_target = work_root / 'checkpoints' / 'rl_crypto_next'
    pkg_dir = work_root / 'roles' / 'rsi_20261115' / 'rl_crypto_next'

    link_specs = [
        (work_root / 'bundles', bundles_target),
        (pkg_dir / 'bundles', bundles_target),
        (pkg_dir / 'cache', bundles_target),
        (pkg_dir / 'checkpoints', ckpts_target),
    ]
    for link_path, target in link_specs:
        if not target.exists():
            continue
        if link_path.exists() or link_path.is_symlink():
            continue
        try:
            link_path.parent.mkdir(parents=True, exist_ok=True)
            link_path.symlink_to(target)
            created.append(f'{link_path.relative_to(work_root)} -> {target.relative_to(work_root)}')
        except OSError:
            pass
    return created


# ==============================================================================
# Phase 1: Per-File Isolated Pytest Runner
# ==============================================================================
_PYTEST_COUNT_RE = re.compile(r'(\d+)\s+(passed|failed|skipped|error|errors|xfailed|xpassed)')


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {'passed': 0, 'failed': 0, 'skipped': 0, 'errors': 0}
    lines = [ln.strip() for ln in (output or '').splitlines() if ln.strip()]
    summary_line = ''
    for ln in reversed(lines):
        if _PYTEST_COUNT_RE.search(ln):
            summary_line = ln
            break
    for num_s, kind in _PYTEST_COUNT_RE.findall(summary_line):
        n = int(num_s)
        if kind == 'passed':
            counts['passed'] += n
        elif kind == 'failed':
            counts['failed'] += n
        elif kind == 'skipped':
            counts['skipped'] += n
        elif kind in ('error', 'errors'):
            counts['errors'] += n
    return counts


def run_optlab_unit_tests(
    work_root: Path,
    discovered_tests: list[dict[str, Any]],
    *,
    agent_filter: set[str] | None = None,
    per_file_timeout_sec: int = 240,
    exclude_self_preflight: bool = False,
) -> dict[str, Any]:
    """Run every discovered `opt_lab/agent{01..18}_*/` test file in an isolated subprocess."""
    env = dict(os.environ)
    env['PYTHONPATH'] = str(work_root)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    env['OPTLAB_REMOTE_COLAB'] = '1'

    results: list[dict[str, Any]] = []
    by_agent: dict[str, dict[str, Any]] = {}
    t_suite0 = time.perf_counter()

    for item in discovered_tests:
        agent = item['agent']
        rel_path = item['rel_path']
        if agent_filter and not any(agent.startswith(af) or agent == af for af in agent_filter):
            continue
        if exclude_self_preflight and rel_path.endswith('agent16_colab_cpu_bench_runner/test_launcher_preflight.py'):
            continue

        t0 = time.perf_counter()
        cmd = [sys.executable, '-m', 'pytest', '-q', '--tb=short', '--no-header', rel_path]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(work_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=per_file_timeout_sec,
            )
            dur = round(time.perf_counter() - t0, 3)
            combined = ((proc.stdout or '') + '\n' + (proc.stderr or '')).strip()
            counts = _parse_pytest_counts(combined)
            if proc.returncode == 0:
                status = 'passed'
            elif proc.returncode == 5:
                status = 'no_tests_collected'
            else:
                status = 'failed'
            tail_lines = combined.splitlines()[-25:] if status == 'failed' else combined.splitlines()[-3:]
            rec = {
                'agent': agent,
                'rel_path': rel_path,
                'status': status,
                'returncode': int(proc.returncode),
                'duration_sec': dur,
                **counts,
                'tail': '\n'.join(tail_lines)[-2000:],
            }
        except subprocess.TimeoutExpired as exc:
            dur = round(time.perf_counter() - t0, 3)
            out_s = (exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or ''))
            rec = {
                'agent': agent,
                'rel_path': rel_path,
                'status': 'timeout',
                'returncode': -1,
                'duration_sec': dur,
                'passed': 0,
                'failed': 1,
                'skipped': 0,
                'errors': 0,
                'tail': f'Timed out after {per_file_timeout_sec}s\n' + out_s[-1000:],
            }

        results.append(rec)
        ag = by_agent.setdefault(
            agent,
            {'files': 0, 'files_passed': 0, 'files_failed': 0, 'files_no_tests': 0,
             'passed': 0, 'failed': 0, 'skipped': 0, 'errors': 0, 'duration_sec': 0.0},
        )
        ag['files'] += 1
        ag['duration_sec'] = round(ag['duration_sec'] + rec['duration_sec'], 3)
        ag['passed'] += rec['passed']
        ag['failed'] += rec['failed']
        ag['skipped'] += rec['skipped']
        ag['errors'] += rec['errors']
        if rec['status'] == 'passed':
            ag['files_passed'] += 1
        elif rec['status'] == 'no_tests_collected':
            ag['files_no_tests'] += 1
        else:
            ag['files_failed'] += 1

        print(
            f"[OptLab Test] {rel_path}: {rec['status'].upper()} "
            f"(p={rec['passed']} f={rec['failed']} s={rec['skipped']} e={rec['errors']} {rec['duration_sec']:.1f}s)",
            flush=True,
        )

    total_passed = sum(r['passed'] for r in results)
    total_failed = sum(r['failed'] for r in results)
    total_errors = sum(r['errors'] for r in results)
    total_skipped = sum(r['skipped'] for r in results)
    files_failed = sum(1 for r in results if r['status'] not in ('passed', 'no_tests_collected'))
    return {
        'elapsed_sec': round(time.perf_counter() - t_suite0, 2),
        'total_files': len(results),
        'files_passed': sum(1 for r in results if r['status'] == 'passed'),
        'files_no_tests': sum(1 for r in results if r['status'] == 'no_tests_collected'),
        'files_failed': files_failed,
        'total_passed': total_passed,
        'total_failed': total_failed,
        'total_errors': total_errors,
        'total_skipped': total_skipped,
        'all_passed': (files_failed == 0),
        'by_agent': by_agent,
        'files': results,
    }


# ==============================================================================
# Phase 2: Auto-Discovered `colab_bench_spec.json` Validation & CPU Execution
# ==============================================================================
def _resolve_dotted_ref(agent_dir_name: str, ref: str) -> tuple[bool, str]:
    """Verify a module or module.attr string referenced inside an agent's `colab_bench_spec.json`."""
    ref = ref.strip()
    if not ref:
        return True, 'empty'

    # Handle relative `.py` file paths
    if ref.endswith('.py'):
        mod_path = ref[:-3].replace('/', '.')
        try:
            importlib.import_module(mod_path)
            return True, f'imported:{mod_path}'
        except Exception as exc:
            return False, f'import_failed({mod_path}): {type(exc).__name__}: {exc}'

    pkg_prefix = f'roles.rsi_20261115.rl_crypto_next.opt_lab.{agent_dir_name}'
    rl_prefix = 'roles.rsi_20261115.rl_crypto_next'
    candidates = [ref]
    if not ref.startswith('roles.'):
        candidates.append(f'{pkg_prefix}.{ref}')
        candidates.append(f'{rl_prefix}.{ref}')

    last_err = ''
    for cand in candidates:
        # Try importing as full module first
        try:
            importlib.import_module(cand)
            return True, f'module:{cand}'
        except SyntaxError as se:
            return False, f'SyntaxError({cand}): {se}'
        except Exception as e1:
            last_err = f'{type(e1).__name__}: {e1}'
        # Try splitting module + nested attribute(s) (e.g. mod.Cls.method)
        parts = cand.split('.')
        for split_i in range(len(parts) - 1, 0, -1):
            mod_name = '.'.join(parts[:split_i])
            attr_chain = parts[split_i:]
            try:
                obj: Any = importlib.import_module(mod_name)
                for attr in attr_chain:
                    obj = getattr(obj, attr)
                return True, f'symbol:{mod_name}:{".".join(attr_chain)}'
            except SyntaxError as se:
                return False, f'SyntaxError({mod_name}): {se}'
            except Exception as e2:
                if 'SyntaxError' not in last_err:
                    last_err = f'{type(e2).__name__}: {e2}'
    return False, f'unresolved({ref}): {last_err}'


def _extract_spec_symbol_refs(spec: dict[str, Any]) -> list[str]:
    """Collect module / entrypoint / adapter / config_factory references declared in a spec."""
    refs: list[str] = []
    for k in ('module', 'module_path', 'module_under_test', 'actor_module_under_test', 'runner_module'):
        if isinstance(spec.get(k), str):
            refs.append(spec[k])
    mods_field = spec.get('modules')
    if isinstance(mods_field, dict):
        for mv in mods_field.values():
            if isinstance(mv, str):
                refs.append(mv)
    elif isinstance(mods_field, list):
        for mv in mods_field:
            if isinstance(mv, str):
                refs.append(mv)
    ep = spec.get('entrypoint')
    if isinstance(ep, dict) and isinstance(ep.get('module'), str):
        refs.append(ep['module'])
        fn = ep.get('function') or ep.get('callable')
        if isinstance(fn, str):
            refs.append(f"{ep['module']}.{fn}")
    fp = spec.get('fp32_policy')
    if isinstance(fp, dict) and isinstance(fp.get('enforce_fn'), str):
        base_mp = spec.get('module_path')
        if isinstance(base_mp, str):
            refs.append(f"{base_mp}.{fp['enforce_fn']}")
        elif isinstance(mods_field, dict) and mods_field:
            first_m = next((v for v in mods_field.values() if isinstance(v, str)), None)
            if first_m:
                refs.append(f"{first_m}.{fp['enforce_fn']}")
    freeze = spec.get('live_v17_api_freeze')
    if isinstance(freeze, dict):
        for list_k in ('frozen_modules', 'new_v18_modules'):
            vals = freeze.get(list_k)
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, str):
                        refs.append(v)

    benches = spec.get('benchmarks')
    if isinstance(benches, list):
        for b in benches:
            if not isinstance(b, dict):
                continue
            mod = b.get('module') or b.get('module_path')
            if isinstance(mod, str):
                refs.append(mod)
                if isinstance(b.get('entrypoint'), str):
                    refs.append(f"{mod}.{b['entrypoint']}")
            variants = b.get('variants')
            if isinstance(variants, list):
                for v in variants:
                    if not isinstance(v, dict):
                        continue
                    vmod = v.get('module')
                    if isinstance(vmod, str):
                        refs.append(vmod)
                    cf = v.get('config_factory')
                    if isinstance(cf, str):
                        if isinstance(vmod, str) and not cf.startswith(vmod) and (
                            '.' not in cf or cf[0].isupper()
                        ):
                            refs.append(f'{vmod}.{cf}')
                        else:
                            refs.append(cf)
                    for vk in ('adapter', 'val_gating', 'reward', 'brake'):
                        vv = v.get(vk)
                        if isinstance(vv, str):
                            if '.' in vv and not vv[0].isupper():
                                refs.append(vv)
                            elif isinstance(vmod, str):
                                refs.append(f'{vmod}.{vv}')
                            else:
                                refs.append(vv)

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for r in refs:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def _is_gpu_only_hint(text: str, requires_gpu: Any = None) -> bool:
    if requires_gpu is True:
        return True
    low = (text or '').lower()
    if '--device cuda' in low:
        return True
    if any(tok in low for tok in ('l4', 'a100', 'h100', 't4', 'gpu')) and 'cpu' not in low:
        return True
    return False


def _extract_cpu_cli_commands(spec: dict[str, Any], *, cuda_available: bool) -> list[tuple[str, str]]:
    """Extract safe CPU-eligible CLI commands from all sibling `colab_bench_spec.json` schema dialects."""
    cmds: list[tuple[str, str]] = []
    target_str = str(
        spec.get('execution_target')
        or spec.get('compute_target')
        or spec.get('compute_tier')
        or spec.get('target_runner')
        or ''
    )
    top_gpu_only = _is_gpu_only_hint(target_str, spec.get('requires_gpu'))

    if not top_gpu_only or cuda_available:
        for key in (
            'entrypoint_cmd', 'cli_entrypoint', 'cli_command',
            'cli_command_u16', 'cli_command_u44', 'cli_command_u60', 'cpu_command', 'command',
        ):
            val = spec.get(key)
            if isinstance(val, str) and val.strip():
                if not _is_gpu_only_hint(val) or cuda_available:
                    cmds.append((key, val.strip()))

        ep = spec.get('entrypoint')
        if isinstance(ep, dict):
            for ek in ('colab_cpu_command', 'colab_command', 'command'):
                ev = ep.get(ek)
                if isinstance(ev, str) and ev.strip():
                    if not _is_gpu_only_hint(ev) or cuda_available:
                        cmds.append((f'entrypoint.{ek}', ev.strip()))

        cli_runner = spec.get('cli_runner')
        if isinstance(cli_runner, str) and cli_runner.strip():
            if not _is_gpu_only_hint(cli_runner) or cuda_available:
                cmds.append(('cli_runner', cli_runner.strip()))

    for list_key in ('jobs', 'benchmarks'):
        items = spec.get(list_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            tier_hint = str(
                item.get('compute_tier')
                or item.get('compute_target')
                or item.get('gpu_tier')
                or item.get('gpu_target')
                or ''
            )
            bid = str(item.get('id') or item.get('job_id') or '')
            if _is_gpu_only_hint(tier_hint, item.get('requires_gpu')) and not cuda_available:
                continue
            if not cuda_available and ('_gpu_' in bid.lower() or bid.lower().startswith('gpu_')):
                continue
            for bk in ('entrypoint_cmd', 'cli_command', 'command'):
                bv = item.get(bk)
                if isinstance(bv, str) and bv.strip():
                    if _is_gpu_only_hint(bv) and not cuda_available:
                        continue
                    if not cuda_available and '--assemble-from-ckpts' in bv:
                        continue
                    # Skip duplicate pytest commands since Phase 1 already runs every opt_lab test file
                    if ' -m pytest ' in f' {bv} ' or re.search(r'(^|\s)pytest(\s|$)', bv):
                        continue
                    cmds.append((bid or bk, bv.strip()))
    return cmds


def _extract_cpu_python_callables(spec: dict[str, Any], *, cuda_available: bool) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Extract structured dict entrypoints (`entrypoint: {module, function, args}`) for direct invocation."""
    out: list[tuple[str, str, str, dict[str, Any]]] = []
    target_str = str(spec.get('execution_target') or spec.get('compute_target') or '')
    if _is_gpu_only_hint(target_str, spec.get('requires_gpu')) and not cuda_available:
        return out
    ep = spec.get('entrypoint')
    if isinstance(ep, dict) and isinstance(ep.get('module'), str) and isinstance(ep.get('function'), str):
        args = ep.get('args') if isinstance(ep.get('args'), dict) else {}
        out.append(('entrypoint.callable', ep['module'], ep['function'], args))
    return out


def _rewrite_python_cmd(raw_cmd: str) -> list[str]:
    """Normalize `PYTHONPATH=. python3 ...` into safe argv using current `sys.executable` (no shell)."""
    tokens = shlex.split(raw_cmd)
    while tokens and '=' in tokens[0] and not tokens[0].startswith('-'):
        tokens.pop(0)
    if not tokens:
        raise ValueError(f'Empty CLI command: {raw_cmd!r}')
    if tokens[0] in ('python', 'python3'):
        tokens[0] = sys.executable
    elif tokens[0] != sys.executable:
        raise ValueError(f'Disallowed executable in spec CLI command (must be python3): {tokens[0]!r}')
    return tokens


def run_optlab_spec_suite(
    work_root: Path,
    discovered_specs: list[dict[str, Any]],
    *,
    cuda_available: bool = False,
    execute_cpu_specs: bool = True,
    spec_cmd_timeout_sec: int = 360,
    agent_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Validate every discovered `colab_bench_spec.json` and execute CPU-eligible CLI benchmarks."""
    t0 = time.perf_counter()
    env = dict(os.environ)
    env['PYTHONPATH'] = str(work_root)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    env['OPTLAB_REMOTE_COLAB'] = '1'

    spec_reports: list[dict[str, Any]] = []
    for sm in discovered_specs:
        agent = sm['agent']
        if agent_filter and not any(agent.startswith(af) or agent == af for af in agent_filter):
            continue
        rel_path = sm['rel_path']
        spec_path = work_root / rel_path
        entry: dict[str, Any] = {
            'agent': agent,
            'rel_path': rel_path,
            'valid_json': sm.get('valid_json', False),
            'firewall_ok': sm.get('firewall_ok', False),
            'firewall_issues': sm.get('firewall_issues', []),
            'symbol_checks': [],
            'symbols_all_ok': True,
            'commands_run': [],
            'status': 'validated',
        }
        if not sm.get('valid_json') or not sm.get('firewall_ok'):
            entry['status'] = 'firewall_or_json_failed'
            spec_reports.append(entry)
            continue

        spec_data = json.loads(spec_path.read_text(encoding='utf-8'))
        entry['spec_version'] = spec_data.get('spec_version')
        entry['owner'] = spec_data.get('owner') or spec_data.get('owner_agent') or spec_data.get('agent')
        entry['benchmark_ids'] = [
            str(b.get('id') or b.get('name'))
            for b in (spec_data.get('benchmarks') or [])
            if isinstance(b, dict)
        ]

        # 1. Resolve all referenced Python modules & callables
        for ref in _extract_spec_symbol_refs(spec_data):
            ok, detail = _resolve_dotted_ref(agent, ref)
            entry['symbol_checks'].append({'ref': ref, 'ok': ok, 'detail': detail})
            if not ok:
                entry['symbols_all_ok'] = False

        # 2. Execute CPU-eligible CLI commands & structured Python entrypoints declared by the spec
        cpu_cmds = _extract_cpu_cli_commands(spec_data, cuda_available=cuda_available)
        cpu_callables = _extract_cpu_python_callables(spec_data, cuda_available=cuda_available)
        if execute_cpu_specs and (cpu_cmds or cpu_callables):
            any_cmd_failed = False
            for label, raw_cmd in cpu_cmds:
                # Re-check firewall on command string
                cmd_issues = check_text_data_ceiling(raw_cmd, context=f'{agent}:{label}')
                if cmd_issues:
                    entry['commands_run'].append({
                        'label': label,
                        'status': 'firewall_rejected',
                        'issues': cmd_issues,
                    })
                    any_cmd_failed = True
                    continue
                t_c0 = time.perf_counter()
                try:
                    argv = _rewrite_python_cmd(raw_cmd)
                    proc = subprocess.run(
                        argv,
                        cwd=str(work_root),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=spec_cmd_timeout_sec,
                    )
                    dur = round(time.perf_counter() - t_c0, 3)
                    out_tail = ((proc.stdout or '') + '\n' + (proc.stderr or '')).strip()[-1800:]
                    cmd_ok = (proc.returncode == 0)
                    if not cmd_ok:
                        any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': label,
                        'status': 'passed' if cmd_ok else 'failed',
                        'returncode': int(proc.returncode),
                        'duration_sec': dur,
                        'tail': out_tail,
                    })
                    print(f"[OptLab Spec] {agent}/{label}: {'PASS' if cmd_ok else 'FAIL'} ({dur:.1f}s)", flush=True)
                except subprocess.TimeoutExpired:
                    any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': label,
                        'status': 'timeout',
                        'duration_sec': round(time.perf_counter() - t_c0, 3),
                    })
                except Exception as exc:
                    any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': label,
                        'status': 'error',
                        'error': f'{type(exc).__name__}: {exc}',
                    })

            for label, mod_name, fn_name, kwargs in cpu_callables:
                t_c0 = time.perf_counter()
                runner_code = (
                    f"import importlib\n"
                    f"m = importlib.import_module({mod_name!r})\n"
                    f"fn = getattr(m, {fn_name!r})\n"
                    f"res = fn(**{kwargs!r})\n"
                    f"print('OPTLAB_CALLABLE_OK', type(res).__name__)\n"
                )
                try:
                    proc = subprocess.run(
                        [sys.executable, '-c', runner_code],
                        cwd=str(work_root),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=spec_cmd_timeout_sec,
                    )
                    dur = round(time.perf_counter() - t_c0, 3)
                    out_tail = ((proc.stdout or '') + '\n' + (proc.stderr or '')).strip()[-1800:]
                    cmd_ok = (proc.returncode == 0)
                    if not cmd_ok:
                        any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': f'{label}:{fn_name}',
                        'status': 'passed' if cmd_ok else 'failed',
                        'returncode': int(proc.returncode),
                        'duration_sec': dur,
                        'tail': out_tail,
                    })
                    print(f"[OptLab Spec] {agent}/{fn_name}: {'PASS' if cmd_ok else 'FAIL'} ({dur:.1f}s)", flush=True)
                except subprocess.TimeoutExpired:
                    any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': f'{label}:{fn_name}',
                        'status': 'timeout',
                        'duration_sec': round(time.perf_counter() - t_c0, 3),
                    })
                except Exception as exc:
                    any_cmd_failed = True
                    entry['commands_run'].append({
                        'label': f'{label}:{fn_name}',
                        'status': 'error',
                        'error': f'{type(exc).__name__}: {exc}',
                    })

            if not entry['symbols_all_ok'] or any_cmd_failed:
                entry['status'] = 'failed'
            else:
                entry['status'] = 'executed_passed'
        else:
            if not entry['symbols_all_ok']:
                entry['status'] = 'symbol_check_failed'
            elif not cuda_available and (
                spec_data.get('benchmarks') or 'gpu' in str(spec_data.get('target_runner', '')).lower()
            ):
                entry['status'] = 'gpu_deferred_validated'
            else:
                entry['status'] = 'validated'

        spec_reports.append(entry)

    all_ok = all(r['status'] in ('validated', 'executed_passed', 'gpu_deferred_validated') for r in spec_reports)
    return {
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'total_specs': len(spec_reports),
        'all_ok': all_ok,
        'specs': spec_reports,
    }


# ==============================================================================
# Phase 3: Canonical `u16_4h` & `u60_4h` / Disjoint `u44` Cold Benchmarks
# ==============================================================================
def _verify_bundle_date_ceiling(timestamps: Any, label: str) -> dict[str, Any]:
    import pandas as pd

    ts = pd.DatetimeIndex(timestamps)
    max_ts = ts.max()
    min_ts = ts.min()
    cutoff = pd.Timestamp(MAX_ALLOWED_DATE_ISO, tz=max_ts.tz) if max_ts.tz is not None else pd.Timestamp(MAX_ALLOWED_DATE_ISO)
    if max_ts >= cutoff:
        raise AssertionError(f'LOCKBOX FIREWALL VIOLATION in {label}: max_ts={max_ts} >= {cutoff}')
    return {
        'min_ts': str(min_ts),
        'max_ts': str(max_ts),
        'bars': int(len(ts)),
        'date_ceiling_ok': True,
    }


def _save_crypto_bundle_npz(bundle: Any, dst_path: Path) -> None:
    import numpy as np

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f'.{dst_path.name}.tmp.{os.getpid()}')
    try:
        with tmp_path.open('wb') as f:
            np.savez_compressed(
                f,
                timestamps_ns=bundle.timestamps.asi8,
                symbols=np.asarray(bundle.symbols),
                btc_idx=np.asarray([int(bundle.btc_idx)], dtype=np.int64),
                alive=np.asarray(bundle.alive, dtype=bool),
                ret1=np.asarray(bundle.ret1, dtype=np.float32),
                funding=np.asarray(bundle.funding, dtype=np.float32),
                vol_ref=np.asarray(bundle.vol_ref, dtype=np.float32),
                v6=np.asarray(bundle.v6, dtype=np.float32),
                btc_beta=np.asarray(bundle.btc_beta, dtype=np.float32),
                X_odd=np.asarray(bundle.X_odd, dtype=np.float32),
                X_even=np.asarray(bundle.X_even, dtype=np.float32),
                data_sha256=np.asarray(str(bundle.data_sha256)),
            )
        os.replace(tmp_path, dst_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_u16_u44_cold_benchmarks(work_root: Path, *, materialize_u44: bool = True) -> dict[str, Any]:
    """Run cold `u16_4h` & `u60_4h`/`u44` bundle integrity, sub-universe construction, and frozen OOS evals."""
    import numpy as np
    import pandas as pd

    from roles.rsi_20261115.rl_crypto_next.core_env import eval_crypto_weight_matrix, load_crypto_bundle

    t0 = time.perf_counter()
    b16_path = work_root / ALLOWED_FROZEN_BUNDLES['u16_4h']
    b60_path = work_root / ALLOWED_FROZEN_BUNDLES['u60_4h']

    out: dict[str, Any] = {'status': 'skipped_no_data', 'bundles': {}, 'u44': {}, 'u16_cold_oos_evals': {}}
    if not b16_path.is_file() and not b60_path.is_file():
        return out

    b16 = None
    b60 = None
    if b16_path.is_file():
        tl0 = time.perf_counter()
        b16 = load_crypto_bundle(cache_path=b16_path)
        load_ms = round((time.perf_counter() - tl0) * 1000.0, 2)
        ceiling = _verify_bundle_date_ceiling(b16.timestamps, 'u16_4h')
        out['bundles']['u16_4h'] = {
            'rel_path': ALLOWED_FROZEN_BUNDLES['u16_4h'],
            'cold_load_ms': load_ms,
            'n_coins': int(len(b16.symbols)),
            'x_odd_shape': list(b16.X_odd.shape),
            'x_even_shape': list(b16.X_even.shape),
            'data_sha256': str(b16.data_sha256),
            'nan_inf_count': int(np.sum(~np.isfinite(b16.X_odd)) + np.sum(~np.isfinite(b16.X_even))),
            **ceiling,
        }

    if b60_path.is_file():
        tl0 = time.perf_counter()
        b60 = load_crypto_bundle(cache_path=b60_path)
        load_ms = round((time.perf_counter() - tl0) * 1000.0, 2)
        ceiling = _verify_bundle_date_ceiling(b60.timestamps, 'u60_4h')
        out['bundles']['u60_4h'] = {
            'rel_path': ALLOWED_FROZEN_BUNDLES['u60_4h'],
            'cold_load_ms': load_ms,
            'n_coins': int(len(b60.symbols)),
            'x_odd_shape': list(b60.X_odd.shape),
            'x_even_shape': list(b60.X_even.shape),
            'data_sha256': str(b60.data_sha256),
            'nan_inf_count': int(np.sum(~np.isfinite(b60.X_odd)) + np.sum(~np.isfinite(b60.X_even))),
            **ceiling,
        }

    # Disjoint u44 = u60 \ u16 cold construction + clean liquidity split + causality audit
    if b16 is not None and b60 is not None:
        u16_set = set(b16.symbols)
        u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
        u44_syms = [b60.symbols[i] for i in u44_idx]
        assert len(u44_idx) == 44, f'Expected 44 disjoint coins in u60\\u16, got {len(u44_idx)}'
        assert len(set(u44_syms) & u16_set) == 0

        ts60 = b60.timestamps
        oos_m = (ts60 >= pd.Timestamp('2024-01-01')) & (ts60 < pd.Timestamp(MAX_ALLOWED_DATE_ISO))
        pre_m = ts60 < pd.Timestamp('2024-01-01')
        a44_oos = b60.alive[oos_m][:, u44_idx].mean(axis=0)
        a44_pre = b60.alive[pre_m][:, u44_idx].mean(axis=0)
        clean_u44_idx = [u44_idx[k] for k in range(len(u44_idx)) if a44_oos[k] >= 0.98 and a44_pre[k] >= 0.85]

        u44_entry: dict[str, Any] = {
            'n_coins': len(u44_idx),
            'disjoint_from_u16': True,
            'oos_mean_alive': round(float(a44_oos.mean()), 5),
            'clean_u44_count': int(len(clean_u44_idx)),
            'symbols_sample_first8': u44_syms[:8],
        }

        try:
            from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
                build_subuniverse_bundle,
            )

            tu0 = time.perf_counter()
            b44 = build_subuniverse_bundle(b60, u44_idx, recompute_cov=True)
            u44_build_ms = round((time.perf_counter() - tu0) * 1000.0, 2)
            _verify_bundle_date_ceiling(b44.timestamps, 'u44_4h')
            u44_entry['build_subuniverse_ms'] = u44_build_ms
            u44_entry['u44_data_sha256'] = str(b44.data_sha256)
            u44_entry['u44_x_odd_shape'] = list(b44.X_odd.shape)
            u44_entry['u44_nan_inf_count'] = int(np.sum(~np.isfinite(b44.X_odd)) + np.sum(~np.isfinite(b44.X_even)))

            if materialize_u44:
                u44_dst = work_root / 'checkpoints' / 'rl_crypto_next' / 'bundles' / 'u44_binance_4h_bundle.npz'
                _save_crypto_bundle_npz(b44, u44_dst)
                u44_entry['materialized_rel_path'] = str(u44_dst.relative_to(work_root))

            # Cold equal-weight & causal sign-odd cross-sectional momentum sanity benchmark on u44
            w_u44_bench = np.zeros((len(b44.timestamps), len(b44.symbols)), dtype=np.float32)
            # Simple causal cross-sectional rank momentum from X_odd[:, :, 0] capped to C0
            sig = np.where(b44.alive, b44.X_odd[:, :, 0], 0.0).astype(np.float64)
            sig = sig - np.sum(sig, axis=1, keepdims=True) / np.maximum(np.sum(b44.alive, axis=1, keepdims=True), 1.0)
            sig = np.where(b44.alive, sig, 0.0)
            gross = np.sum(np.abs(sig), axis=1, keepdims=True)
            w_raw = np.where(gross > 1e-9, sig / np.maximum(gross, 1e-9) * 1.0, 0.0)
            w_raw = np.clip(w_raw, -0.18, 0.18)
            w_u44_bench[oos_m] = w_raw[oos_m].astype(np.float32)
            te0 = time.perf_counter()
            m_u44 = eval_crypto_weight_matrix(b44, w_u44_bench, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO)
            u44_entry['cold_eval_ms'] = round((time.perf_counter() - te0) * 1000.0, 2)
            u44_entry['sanity_baseline_c0_audit'] = m_u44.get('risk_and_bias_audit')
            u44_entry['sanity_baseline_sr_1x'] = m_u44['cost1']['sharpe_4h']
            u44_entry['sanity_baseline_sr_0x'] = m_u44['stress_and_breadth']['sharpe_4h_0x']
        except Exception as exc:
            u44_entry['build_error'] = f'{type(exc).__name__}: {exc}'
        out['u44'] = u44_entry

    # Cold OOS evaluations on frozen <= 2026-09-01 u16 champion checkpoints
    if b16 is not None:
        ckpt_root = work_root / 'checkpoints' / 'rl_crypto_next'
        probe_ckpts = [
            ('V15_Fam1', ckpt_root / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz'),
            ('V16_Fam1', ckpt_root / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz'),
            ('V16_Hier2L_Bal8p5', ckpt_root / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz'),
            ('V16_PreReg_40F', ckpt_root / 'v16' / 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz'),
        ]
        for cname, cpath in probe_ckpts:
            if not cpath.is_file():
                continue
            te0 = time.perf_counter()
            with np.load(cpath, allow_pickle=False) as z:
                w_key = 'weights_4h' if 'weights_4h' in z else ('val_gated_weights' if 'val_gated_weights' in z else None)
                if w_key is None:
                    continue
                w4 = np.asarray(z[w_key], dtype=np.float32)
            m = eval_crypto_weight_matrix(b16, w4, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO)
            out['u16_cold_oos_evals'][cname] = {
                'cold_eval_ms': round((time.perf_counter() - te0) * 1000.0, 2),
                'sr_0x': m['stress_and_breadth']['sharpe_4h_0x'],
                'sr_1x': m['cost1']['sharpe_4h'],
                'sr_2x': m['cost2']['sharpe_4h'],
                'sr_3x': m['stress_and_breadth']['sharpe_4h_3x'],
                'be_cost_mult': m['stress_and_breadth']['break_even_x'],
                'ann_ret_pct': m['cost1']['ann_ret_pct'],
                'mdd_pct': m['cost1']['mdd_pct'],
                'calmar': m['cost1']['calmar'],
                'ann_turnover_x': m['cost1']['ann_turnover_x'],
                'ex_trx_1x': m['stress_and_breadth']['ex_trx_1x_sr'],
                'xrp_net_pnl_pct': m['stress_and_breadth']['xrp_net_pnl_pct'],
                'bear_sr_1x': m['bear_sr_1x'],
                'julaug26_sr_1x': (m.get('subperiods_6', {}).get('26JulAug') or {}).get('sharpe_4h_1x'),
                'pos_coins': m['stress_and_breadth']['pos_coins'],
                'c0_audit': m['risk_and_bias_audit'],
            }

    out['status'] = 'ok'
    out['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    del b16, b60
    gc.collect()
    return out


# ==============================================================================
# Phase 4: Canonical UTC 4h-Compounded Sharpe Parity Report (`u16_1h` vs `u16_4h`)
# ==============================================================================
def _excess_kurtosis(x: Any) -> float:
    import numpy as np

    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 4:
        return 0.0
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=0))
    if s < 1e-12:
        return 0.0
    return float(np.mean(((arr - m) / s) ** 4) - 3.0)


def _newey_west_hac_sr(r: Any, *, max_lag: int = 6, bars_per_year: int = BARS_PER_YEAR_4H) -> dict[str, float]:
    import numpy as np

    x = np.asarray(r, dtype=np.float64)
    n = len(x)
    if n < 8:
        return {'nw_tstat': 0.0, 'nw_sharpe': 0.0, 'lrv_ratio': 1.0}
    mu = float(np.mean(x))
    xc = x - mu
    g0 = float(np.dot(xc, xc) / float(n))
    if g0 <= 1e-18:
        return {'nw_tstat': 0.0, 'nw_sharpe': 0.0, 'lrv_ratio': 1.0}
    lrv = g0
    L = min(int(max_lag), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - float(lag) / float(L + 1)
        gl = float(np.dot(xc[lag:], xc[:-lag]) / float(n))
        lrv += 2.0 * w * gl
    lrv = max(lrv, 1e-18)
    se = math.sqrt(lrv / float(n))
    return {
        'nw_tstat': round(float(mu / max(se, 1e-18)), 4),
        'nw_sharpe': round(float(mu / math.sqrt(lrv) * math.sqrt(float(bars_per_year))), 4),
        'lrv_ratio': round(float(lrv / g0), 4),
    }


def compound_returns_to_utc_freq(rets_1h: Any, ts_1h: Any, freq: str = '4h') -> tuple[Any, Any]:
    """Exact UTC block compounding: prod(1 + r_t) - 1 within each UTC `floor(freq)` bucket."""
    import numpy as np
    import pandas as pd

    arr = np.asarray(rets_1h, dtype=np.float64)
    ts = pd.DatetimeIndex(ts_1h)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64), pd.DatetimeIndex([])
    buckets = ts.floor(freq)
    log_g = np.log(np.maximum(1.0 + arr, 1e-9))
    s = pd.Series(log_g, index=buckets).groupby(level=0, sort=True).sum()
    return np.expm1(s.to_numpy(dtype=np.float64)), pd.DatetimeIndex(s.index)


def _series_metrics(r: Any, *, bars_per_year: int) -> dict[str, float]:
    import numpy as np

    x = np.asarray(r, dtype=np.float64)
    n = len(x)
    if n < 3:
        return {'sharpe': 0.0, 'ann_ret_pct': 0.0, 'tot_ret_pct': 0.0, 'ann_vol_pct': 0.0, 'mdd_pct': 0.0, 'calmar': 0.0, 'bars': n}
    sd = float(np.std(x, ddof=1))
    sr = float(np.mean(x) / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0
    eq = np.cumprod(np.maximum(1.0 + x, 1e-6))
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0) * 100.0)
    years = float(n) / float(bars_per_year)
    ann_ret = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    tot_ret = float((eq[-1] - 1.0) * 100.0)
    ann_vol = float(sd * math.sqrt(float(bars_per_year)) * 100.0)
    calmar = float(ann_ret / max(-mdd, 1e-4))
    return {
        'sharpe': round(sr, 4),
        'ann_ret_pct': round(ann_ret, 2),
        'tot_ret_pct': round(tot_ret, 2),
        'ann_vol_pct': round(ann_vol, 2),
        'mdd_pct': round(mdd, 2),
        'calmar': round(calmar, 3),
        'bars': int(n),
    }


def compute_1h_and_utc_4h_compounded_metrics(
    bundle_1h: Any,
    weights_1h: Any,
    *,
    start: str = '2024-01-01',
    end: str = MAX_ALLOWED_DATE_ISO,
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
) -> dict[str, Any]:
    """Compute apples-to-apples Native 1h (`8760`) AND UTC 4h-compounded (`2190`) metrics."""
    import numpy as np
    import pandas as pd

    ts = pd.DatetimeIndex(bundle_1h.timestamps)
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(oix) < 4:
        oix = np.arange(1, len(ts))
    prev_ix = np.maximum(oix - 1, 0)
    ts_oos = ts[oix]

    we = np.asarray(weights_1h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_ix], dtype=np.float64)

    gross_1h = np.sum(we * r_oos - we * f_oos, axis=1)
    cost_1h = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef_1h) * np.sum(sig_oos * (dw ** 1.5), axis=1)
    years = float(len(oix)) / float(BARS_PER_YEAR_1H)
    ann_to = float(np.sum(dw) / max(years, 1e-6))

    native_1h: dict[str, Any] = {}
    utc_4h: dict[str, Any] = {}
    for mult_i in (0, 1, 2, 3):
        r_m = gross_1h - float(mult_i) * cost_1h
        r_m_4h, _ = compound_returns_to_utc_freq(r_m, ts_oos, freq='4h')
        native_1h[f'cost{mult_i}'] = _series_metrics(r_m, bars_per_year=BARS_PER_YEAR_1H)
        utc_4h[f'cost{mult_i}'] = _series_metrics(r_m_4h, bars_per_year=BARS_PER_YEAR_4H)

    r1_1h = gross_1h - cost_1h
    r1_4h, ts_4h = compound_returns_to_utc_freq(r1_1h, ts_oos, freq='4h')
    r1_1d, _ = compound_returns_to_utc_freq(r1_1h, ts_oos, freq='1D')

    sr0_4h, sr1_4h = utc_4h['cost0']['sharpe'], utc_4h['cost1']['sharpe']
    be_4h = round(sr0_4h / max(sr0_4h - sr1_4h, 1e-6), 3) if sr0_4h > 0 and sr0_4h > sr1_4h else (99.0 if sr1_4h > 0 else 0.0)
    sr0_1h, sr1_1h = native_1h['cost0']['sharpe'], native_1h['cost1']['sharpe']
    be_1h = round(sr0_1h / max(sr0_1h - sr1_1h, 1e-6), 3) if sr0_1h > 0 and sr0_1h > sr1_1h else (99.0 if sr1_1h > 0 else 0.0)

    subperiods_def = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', MAX_ALLOWED_DATE_ISO),
    ]
    sp_4h: dict[str, float] = {}
    for sp_name, s0, s1 in subperiods_def:
        m_sp = (ts_4h >= pd.Timestamp(s0)) & (ts_4h < pd.Timestamp(s1))
        if int(np.sum(m_sp)) >= 6:
            sp_4h[sp_name] = _series_metrics(r1_4h[m_sp], bars_per_year=BARS_PER_YEAR_4H)['sharpe']

    dead_max = float(np.max(np.abs(we[~bundle_1h.alive[prev_ix]]))) if np.any(~bundle_1h.alive[prev_ix]) else 0.0
    max_coin = float(np.max(np.abs(we)))
    max_gross = float(np.max(np.sum(np.abs(we), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(we, axis=1))))

    return {
        'ann_turnover_x': round(ann_to, 2),
        'funding_pnl_pct': round(float(np.sum(-np.sum(we * f_oos, axis=1)) * 100.0), 2),
        'native_1h': {**native_1h, 'break_even_x': be_1h},
        'utc_4h_compounded': {
            **utc_4h,
            'break_even_x': be_4h,
            'sharpe_1d_1x': _series_metrics(r1_1d, bars_per_year=BARS_PER_YEAR_1D)['sharpe'],
            'hac_lag6': _newey_west_hac_sr(r1_4h, max_lag=6, bars_per_year=BARS_PER_YEAR_4H),
            'ex_kurtosis_4h': round(_excess_kurtosis(r1_4h), 3),
            'ex_kurtosis_1d': round(_excess_kurtosis(r1_1d), 3),
            'subperiods_4h_1x': sp_4h,
        },
        'c0_audit': {
            'dead_coin_max_abs_w': round(dead_max, 8),
            'max_coin_abs': round(max_coin, 6),
            'max_gross': round(max_gross, 6),
            'max_abs_net': round(max_abs_net, 6),
        },
    }


def run_utc_4h_compounded_parity_report(work_root: Path) -> dict[str, Any]:
    """Verify exact causal 4h->1h step-held parity & audit frozen 1h OOS checkpoints on UTC 4h-compounded Sharpe."""
    import numpy as np

    from roles.rsi_20261115.rl_crypto_next.core_env import eval_crypto_weight_matrix, load_crypto_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
        load_weights_4h_from_npz,
        upsample_4h_weights_causal,
    )

    t0 = time.perf_counter()
    b4_path = work_root / ALLOWED_FROZEN_BUNDLES['u16_4h']
    b1_path = work_root / ALLOWED_FROZEN_BUNDLES['u16_1h']
    out: dict[str, Any] = {
        'status': 'skipped_no_1h_bundle',
        'bundle_1h': {},
        'step_held_4h_vs_1h_parity': {},
        'hourly_checkpoint_utc_4h_audit': {},
        'all_parity_checks_passed': True,
    }
    if not b1_path.is_file():
        return out

    tl0 = time.perf_counter()
    b1 = load_hourly_bundle(cache_path=b1_path, rebuild=False)
    load_1h_ms = round((time.perf_counter() - tl0) * 1000.0, 2)
    ceiling_1h = _verify_bundle_date_ceiling(b1.timestamps, 'u16_1h')
    out['bundle_1h'] = {
        'rel_path': ALLOWED_FROZEN_BUNDLES['u16_1h'],
        'cold_load_ms': load_1h_ms,
        'n_coins': int(len(b1.symbols)),
        'x_odd_shape': list(b1.X_odd.shape),
        'x_even_shape': list(b1.X_even.shape),
        'data_sha256': str(b1.data_sha256),
        **ceiling_1h,
    }

    # 1. Step-held 4h champion parity proof (Native 4h vs Native 1h vs UTC 4h-Compounded from 1h)
    if b4_path.is_file():
        b4 = load_crypto_bundle(cache_path=b4_path)
        _verify_bundle_date_ceiling(b4.timestamps, 'u16_4h')
        ckpt_root = work_root / 'checkpoints' / 'rl_crypto_next'
        parity_targets = [
            ('V15_Fam1', ckpt_root / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz'),
            ('V16_Fam1', ckpt_root / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz'),
        ]
        for label, cpath in parity_targets:
            if not cpath.is_file():
                continue
            w4 = load_weights_4h_from_npz(cpath)
            m4 = eval_crypto_weight_matrix(b4, w4, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO)
            w1 = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
            m1_comp = compute_1h_and_utc_4h_compounded_metrics(b1, w1, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO)

            # Cross-check against agent01 eval_1h_v24_metrics if present
            agent01_sr1_delta: float | None = None
            try:
                from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.eval_1h_v24_metrics import (
                    eval_1h_v24_apples_to_apples,
                )

                m_a01 = eval_1h_v24_apples_to_apples(b1, w1, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO)
                agent01_sr1_delta = round(
                    abs(m_a01['utc_4h_compounded']['cost1']['sharpe'] - m1_comp['utc_4h_compounded']['cost1']['sharpe']),
                    6,
                )
            except Exception:
                pass

            sr4_nat_1x = float(m4['cost1']['sharpe_4h'])
            sr4_cmp_1x = float(m1_comp['utc_4h_compounded']['cost1']['sharpe'])
            sr4_nat_0x = float(m4['stress_and_breadth']['sharpe_4h_0x'])
            sr4_cmp_0x = float(m1_comp['utc_4h_compounded']['cost0']['sharpe'])
            tot_ret_delta = abs(float(m4['cost1']['tot_ret_pct']) - float(m1_comp['utc_4h_compounded']['cost1']['tot_ret_pct']))
            fund_delta = abs(float(m4['cost1']['funding_pnl_pct']) - float(m1_comp['funding_pnl_pct']))
            to_delta = abs(float(m4['cost1']['ann_turnover_x']) - float(m1_comp['ann_turnover_x']))
            sr_1x_delta = abs(sr4_nat_1x - sr4_cmp_1x)
            sr_0x_delta = abs(sr4_nat_0x - sr4_cmp_0x)

            parity_ok = bool(
                sr_1x_delta < 0.12
                and tot_ret_delta < 1.5
                and fund_delta < 0.15
                and to_delta < 0.25
                and (agent01_sr1_delta is None or agent01_sr1_delta < 1e-4)
            )
            if not parity_ok:
                out['all_parity_checks_passed'] = False

            out['step_held_4h_vs_1h_parity'][label] = {
                'native_4h_sr_0x': round(sr4_nat_0x, 4),
                'utc_4h_comp_from_1h_sr_0x': round(sr4_cmp_0x, 4),
                'abs_sr_0x_delta': round(sr_0x_delta, 4),
                'native_4h_sr_1x': round(sr4_nat_1x, 4),
                'utc_4h_comp_from_1h_sr_1x': round(sr4_cmp_1x, 4),
                'native_1h_sr_1x': m1_comp['native_1h']['cost1']['sharpe'],
                'abs_sr_1x_delta': round(sr_1x_delta, 4),
                'abs_tot_ret_pct_delta': round(tot_ret_delta, 3),
                'abs_funding_pnl_pct_delta': round(fund_delta, 4),
                'abs_ann_to_delta': round(to_delta, 4),
                'agent01_v24_formula_delta': agent01_sr1_delta,
                'parity_pass': parity_ok,
            }

    # 2. Audit frozen <= 2026-09-01 1h checkpoints (hourly_1h & hourly_1h_v2)
    for sub in ('hourly_1h', 'hourly_1h_v2'):
        hdir = work_root / 'checkpoints' / 'rl_crypto_next' / sub
        if not hdir.is_dir():
            continue
        for npz_p in sorted(hdir.glob('*_oos.npz')):
            try:
                with np.load(npz_p, allow_pickle=False) as z:
                    w_key = next((k for k in ('weights_1h', 'val_gated_weights', 'weights') if k in z), None)
                    if w_key is None:
                        continue
                    w1 = np.asarray(z[w_key], dtype=np.float32)
                if w1.shape != (len(b1.timestamps), len(b1.symbols)):
                    continue
                out['hourly_checkpoint_utc_4h_audit'][f'{sub}/{npz_p.name}'] = compute_1h_and_utc_4h_compounded_metrics(
                    b1, w1, start='2024-01-01', end=MAX_ALLOWED_DATE_ISO
                )
            except Exception as exc:
                out['hourly_checkpoint_utc_4h_audit'][f'{sub}/{npz_p.name}'] = {'error': f'{type(exc).__name__}: {exc}'}

    out['status'] = 'ok'
    out['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    del b1
    gc.collect()
    return out


# ==============================================================================
# Orchestrator Main
# ==============================================================================
def run_remote_optlab_suite(
    work_root: Path,
    *,
    out_json: Path,
    agent_filter: set[str] | None = None,
    skip_tests: bool = False,
    skip_specs: bool = False,
    skip_cold_bench: bool = False,
    skip_parity: bool = False,
    execute_cpu_specs: bool = True,
    per_file_timeout_sec: int = 240,
    spec_cmd_timeout_sec: int = 360,
    create_compat_links: bool = True,
) -> dict[str, Any]:
    """Execute the full OptLab remote benchmark & regression suite and emit atomic JSON + SHA-256."""
    t_all = time.perf_counter()
    work_root = Path(work_root).resolve()
    runtime = enforce_exact_fp32_remote()
    compat_links = prepare_colab_compat_links(work_root) if create_compat_links else []
    discovery = discover_optlab_assets(work_root)

    # Run cold benchmarks BEFORE specs so causal `u44_binance_4h_bundle.npz` is materialized for sibling specs!
    cold_bench: dict[str, Any] = {'status': 'skipped'}
    if not skip_cold_bench:
        cold_bench = run_u16_u44_cold_benchmarks(work_root, materialize_u44=True)

    parity_rep: dict[str, Any] = {'status': 'skipped'}
    if not skip_parity:
        parity_rep = run_utc_4h_compounded_parity_report(work_root)

    unit_tests: dict[str, Any] = {'status': 'skipped', 'all_passed': True}
    if not skip_tests:
        unit_tests = run_optlab_unit_tests(
            work_root,
            discovery['test_files'],
            agent_filter=agent_filter,
            per_file_timeout_sec=per_file_timeout_sec,
            exclude_self_preflight=False,
        )

    spec_suite: dict[str, Any] = {'status': 'skipped', 'all_ok': True}
    if not skip_specs:
        spec_suite = run_optlab_spec_suite(
            work_root,
            discovery['specs'],
            cuda_available=bool(runtime.get('cuda_available')),
            execute_cpu_specs=execute_cpu_specs,
            spec_cmd_timeout_sec=spec_cmd_timeout_sec,
            agent_filter=agent_filter,
        )

    all_firewalls_ok = all(s.get('firewall_ok', False) for s in discovery['specs'])
    overall_pass = bool(
        runtime.get('allow_tf32_disabled', False)
        and all_firewalls_ok
        and unit_tests.get('all_passed', True)
        and spec_suite.get('all_ok', True)
        and parity_rep.get('all_parity_checks_passed', True)
    )

    report: dict[str, Any] = {
        'report_schema': 'opt16_colab_optlab_bench_v1',
        'generated_utc': _utc_now_iso(),
        'elapsed_sec': round(time.perf_counter() - t_all, 2),
        'data_ceiling_iso': MAX_ALLOWED_DATE_ISO,
        'runtime': runtime,
        'compat_links_created': compat_links,
        'discovery': {
            'agent_count': len(discovery['agents']),
            'spec_count': len(discovery['specs']),
            'test_file_count': len(discovery['test_files']),
            'all_spec_firewalls_ok': all_firewalls_ok,
            'agents': discovery['agents'],
        },
        'unit_tests': unit_tests,
        'colab_bench_specs': spec_suite,
        'cold_benchmarks_u16_u44': cold_bench,
        'utc_4h_compounded_parity': parity_rep,
        'overall_pass': overall_pass,
    }

    j_path, sha_path, digest = atomic_write_json_with_sha256(out_json, report)
    print(
        f"[Remote OptLab Report] {j_path} | sha256={digest[:16]}... | overall_pass={overall_pass} "
        f"| tests_pass={unit_tests.get('total_passed', 0)} tests_fail={unit_tests.get('total_failed', 0)} "
        f"| specs={spec_suite.get('total_specs', 0)} | elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-16 Remote Colab OptLab Benchmark & Regression Suite')
    parser.add_argument('--work-root', type=Path, default=Path('.'))
    parser.add_argument(
        '--out-json',
        type=Path,
        default=Path(
            'roles/rsi_20261115/rl_crypto_next/opt_lab/agent16_colab_cpu_bench_runner/colab_outputs/'
            + REPORT_JSON_NAME
        ),
    )
    parser.add_argument('--agents', type=str, default='', help='Optional comma-separated agent prefix filter (e.g. agent04,agent05)')
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--skip-specs', action='store_true')
    parser.add_argument('--skip-cold-bench', action='store_true')
    parser.add_argument('--skip-parity', action='store_true')
    parser.add_argument('--validate-specs-only', action='store_true', help='Validate specs without running CLI commands')
    parser.add_argument('--per-file-timeout', type=int, default=240)
    parser.add_argument('--spec-cmd-timeout', type=int, default=360)
    parser.add_argument('--no-compat-links', action='store_true')
    args = parser.parse_args(argv)

    agent_filter = {a.strip() for a in args.agents.split(',') if a.strip()} or None
    out_json = args.out_json if args.out_json.is_absolute() else (args.work_root.resolve() / args.out_json)
    return run_remote_optlab_suite(
        work_root=args.work_root,
        out_json=out_json,
        agent_filter=agent_filter,
        skip_tests=args.skip_tests,
        skip_specs=args.skip_specs,
        skip_cold_bench=args.skip_cold_bench,
        skip_parity=args.skip_parity,
        execute_cpu_specs=not args.validate_specs_only,
        per_file_timeout_sec=args.per_file_timeout,
        spec_cmd_timeout_sec=args.spec_cmd_timeout,
        create_compat_links=not args.no_compat_links,
    )


if __name__ == '__main__':
    main()
