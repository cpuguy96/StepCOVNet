#!/usr/bin/env python3
"""CLI wrapper for precomputing beat-phase-synced 48-slot spectral sidecars."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import spectral48_extract_cli

if __name__ == "__main__":
    raise SystemExit(spectral48_extract_cli.main(sys.argv[1:]))
