#!/usr/bin/env python3
"""CLI launcher and importlib facade for ``tools.ci.audit_train_log_perf``."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tools.ci import audit_train_log_perf as _impl  # noqa: E402

audit_train_log_perf = _impl.audit_train_log_perf
compute_ratchet_headroom = _impl.compute_ratchet_headroom
detect_overtrain_in_text = _impl.detect_overtrain_in_text
format_perf_audit_line = _impl.format_perf_audit_line
main = _impl.main

if __name__ == "__main__":
    raise SystemExit(main())
