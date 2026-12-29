#!/usr/bin/env python3
"""CLI wrapper for extracting float16 ``*.chroma.npy`` sidecars."""

from __future__ import annotations

import sys

from stepcovnet.stage2 import chroma_extract_cli

if __name__ == "__main__":
    raise SystemExit(chroma_extract_cli.main(sys.argv[1:]))
