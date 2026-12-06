#!/usr/bin/env python3
"""CLI wrapper for end-to-end audio-to-StepMania chart evaluation."""

from __future__ import annotations

import sys

from stepcovnet.e2e_eval import cli

if __name__ == "__main__":
    raise SystemExit(cli.main(sys.argv[1:]))
