#!/usr/bin/env python3
"""CLI wrapper for mining General-ID Bradley-Terry verifier preference pairs."""

from __future__ import annotations

import sys

from stepcovnet.musicality import bt_verifier_mining

if __name__ == "__main__":
    raise SystemExit(bt_verifier_mining.main(sys.argv[1:]))
