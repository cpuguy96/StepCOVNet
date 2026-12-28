#!/usr/bin/env python3
"""Thin CLI launcher for two-way Google Drive workspace auto-sync."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.release import workspace_drive_sync  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(workspace_drive_sync.main(sys.argv[1:]))
