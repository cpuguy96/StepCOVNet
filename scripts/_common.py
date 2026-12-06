# Temporary compat shim while peer WIP touches scripts/eval_e2e_charts.py.
"""Compat shim forwarding ``scripts._common`` to ``tools.common``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools import common  # noqa: E402

FRONTMATTER_RE = common.FRONTMATTER_RE
parse_frontmatter = common.parse_frontmatter
resolve_repo_roots = common.resolve_repo_roots
parse_excluded_ids = common.parse_excluded_ids
read_json_dict = common.read_json_dict
resolve_burn_hourly_metric = common.resolve_burn_hourly_metric
