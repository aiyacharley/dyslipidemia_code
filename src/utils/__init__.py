"""Shared utilities for the re-analysis.

Import the package, never the individual files by bare name::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # -> src/
    from utils import io as pio, stats as pstats, repro

``utils.io`` intentionally shadows the standard-library ``io`` module name when
the ``utils`` directory itself is placed on ``sys.path``; that is why scripts
add ``src`` (the *parent*) to the path and import through the package.
The submodules also work when executed directly (``python utils/io.py``) via
their ``try: from .paths ... except ImportError: from paths ...`` guard.
"""

from __future__ import annotations

__all__ = ["paths", "io", "stats", "repro", "check_inputs"]
__version__ = "1.0.0"

from . import paths, repro, stats  # noqa: F401,E402  (re-exported for convenience)
