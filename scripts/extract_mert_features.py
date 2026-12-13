#!/usr/bin/env python3
"""CLI wrapper for precomputing SSL (MERT / OMAR-RQ / MuQ) audio features."""

from __future__ import annotations

import sys

from stepcovnet.ssl import extract_cli as ssl_extract_cli

if __name__ == "__main__":
    raise SystemExit(ssl_extract_cli.main(sys.argv[1:]))
