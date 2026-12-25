#!/usr/bin/env python3
"""CLI launcher for ``tools.agent.rsi_hook`` (stdlib-only, Python 3.10+ compatible)."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.agent import rsi_hook  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(rsi_hook.main())
