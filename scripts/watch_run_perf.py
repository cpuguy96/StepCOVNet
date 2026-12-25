"""Thin CLI wrapper for ``tools/campaign/watch_run_perf.py``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.campaign import watch_run_perf  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(watch_run_perf.main())
