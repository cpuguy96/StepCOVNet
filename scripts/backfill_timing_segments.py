#!/usr/bin/env python3
"""CLI wrapper for backfilling canonical ``timing_segments`` into processed charts."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import backfill_timing_cli

if __name__ == "__main__":
    raise SystemExit(backfill_timing_cli.main(sys.argv[1:]))
