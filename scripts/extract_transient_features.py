#!/usr/bin/env python3
"""CLI wrapper for precomputing beat-aligned sub-5.8ms transient sidecars."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import transient_extract_cli

if __name__ == "__main__":
    raise SystemExit(transient_extract_cli.main(sys.argv[1:]))
