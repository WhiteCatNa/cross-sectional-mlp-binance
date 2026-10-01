"""Make the project root importable regardless of how the suite is invoked.

The recommended invocation (see integration notes) is::

    cd <project_root> && python3 -m pytest -q tests

``python3 -m pytest`` (unlike bare ``pytest``) prepends the current working
directory to ``sys.path``, which is already enough for ``import universe`` /
``import config_rl`` / ``from download import SYMBOLS`` etc. to resolve. This
conftest is a fallback for the case where the suite is instead run with the
project root NOT on ``sys.path`` (e.g. bare ``pytest tests/`` from within the
project, or an IDE test runner): once these files live at
``<project_root>/tests/*.py`` (see integration notes), ``tests/`` sits one
level below the project root, so that is what we add.
"""
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
