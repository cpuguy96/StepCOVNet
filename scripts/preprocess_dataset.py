#!/usr/bin/env python
"""CLI wrapper for raw simfile pack preprocessing."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import preprocess_cli

if __name__ == "__main__":
    raise SystemExit(preprocess_cli.main(sys.argv[1:]))
