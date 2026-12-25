#!/usr/bin/env python3
"""Thin CLI launcher for syncing generation preset checkpoints via rclone."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.release import sync_generation_models

if __name__ == "__main__":
    raise SystemExit(sync_generation_models.main(sys.argv[1:]))
