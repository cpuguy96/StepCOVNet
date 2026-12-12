#!/usr/bin/env python3
"""CLI wrapper for backfilling sparse roll_heads into processed .chart.json files."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import backfill_rolls_cli

if __name__ == "__main__":
    raise SystemExit(backfill_rolls_cli.main(sys.argv[1:]))
