#!/usr/bin/env python3
"""CLI launcher for ``tools.campaign.compare_autoresearch_run``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tools.campaign import compare_autoresearch_run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(compare_autoresearch_run.main())
