#!/usr/bin/env python
"""CLI wrapper for end-to-end raw-audio onset evaluation."""

from __future__ import annotations

import sys

from stepcovnet.beat_tracking import raw_audio_eval_cli

if __name__ == "__main__":
    raise SystemExit(raw_audio_eval_cli.main(sys.argv[1:]))
