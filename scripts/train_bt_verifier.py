#!/usr/bin/env python3
"""CLI wrapper for training the learned UWO/WCO Bradley-Terry verifier."""

from __future__ import annotations

import sys

from stepcovnet.musicality import bt_verifier_cli

if __name__ == "__main__":
    raise SystemExit(bt_verifier_cli.main(sys.argv[1:]))
