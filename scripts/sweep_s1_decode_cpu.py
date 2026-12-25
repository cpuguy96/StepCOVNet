#!/usr/bin/env python3
"""CLI wrapper for fast pure-CPU Stage-1 post-processing decode sweeps."""

from __future__ import annotations

import sys

from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep_cli

if __name__ == "__main__":
    raise SystemExit(s1_cpu_sweep_cli.main(sys.argv[1:]))
