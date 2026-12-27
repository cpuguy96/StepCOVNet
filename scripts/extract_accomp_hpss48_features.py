#!/usr/bin/env python3
"""Extract beat-synced 48-slot vocal-free accompaniment HPSS sidecar features."""

from __future__ import annotations

import sys

from stepcovnet.slot48 import accomp_hpss48_extract_cli

if __name__ == "__main__":
    raise SystemExit(accomp_hpss48_extract_cli.main(sys.argv[1:]))
