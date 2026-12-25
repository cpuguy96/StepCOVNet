#!/usr/bin/env python
"""CLI wrapper for generating StepCOVNet publication figures."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.research import generate_paper_figures

if __name__ == "__main__":
    raise SystemExit(generate_paper_figures.main(sys.argv[1:]))
