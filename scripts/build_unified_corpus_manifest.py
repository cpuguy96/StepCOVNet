#!/usr/bin/env python3
"""Build a unified multi-root clean corpus manifest and live quota dashboard."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.slot48 import corpus_manifest_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(corpus_manifest_cli.main())
