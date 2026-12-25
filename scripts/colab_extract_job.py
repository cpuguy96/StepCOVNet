#!/usr/bin/env python3
"""CLI launcher for ``tools.research.colab_extract_job``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tools.research import colab_extract_job  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(colab_extract_job.main())
