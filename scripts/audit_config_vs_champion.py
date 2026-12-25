"""Thin CLI wrapper for ``tools.ci.audit_config_vs_champion``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.ci.audit_config_vs_champion import main

if __name__ == "__main__":
    raise SystemExit(main())
