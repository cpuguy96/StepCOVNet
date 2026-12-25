#!/usr/bin/env python3
"""CLI launcher for ``tools.release.build_portable_bundle``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tools.release import build_portable_bundle

if __name__ == "__main__":
    raise SystemExit(build_portable_bundle.main())
