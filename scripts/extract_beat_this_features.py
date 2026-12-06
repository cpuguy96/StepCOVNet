#!/usr/bin/env python3
"""CLI wrapper for precomputing 50 Hz Beat This! frame activations."""

from __future__ import annotations

import sys

from stepcovnet import beat_this_extract_cli

if __name__ == "__main__":
    raise SystemExit(beat_this_extract_cli.main(sys.argv[1:]))
