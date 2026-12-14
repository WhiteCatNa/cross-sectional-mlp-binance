"""Opt-18: Un-Levered Scale-Down-Only Tail-Risk & MDD Control Lab."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    'ScaleDownTailShieldTorch',
    'TailShieldConfig',
    'TailShieldOnline',
    'TailShieldTorchState',
    'apply_scale_down_tail_shield',
    'apply_scale_down_tail_shield_bundle',
    'project_c0_heavy_side_np',
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = importlib.import_module(f'{__name__}.scale_down_tail_shield')
        return getattr(mod, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
