#!/usr/bin/env python3
"""Publish verified generation preset checkpoints to GitHub Releases."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.release import publish_weights_release

if __name__ == "__main__":
    raise SystemExit(publish_weights_release.main(sys.argv[1:]))
