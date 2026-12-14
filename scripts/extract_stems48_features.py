#!/usr/bin/env python3
"""CLI wrapper for precomputing beat-aligned 48-slot 4-stem HDemucs sidecars."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import stems48_extract_cli

if __name__ == "__main__":
    raise SystemExit(stems48_extract_cli.main(sys.argv[1:]))
