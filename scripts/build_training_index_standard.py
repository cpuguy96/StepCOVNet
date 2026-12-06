#!/usr/bin/env python
"""CLI wrapper for building a standard-difficulty training index."""

from __future__ import annotations

import sys

from stepcovnet.dataset_prep import index_standard_cli

if __name__ == "__main__":
    raise SystemExit(index_standard_cli.main(sys.argv[1:]))
