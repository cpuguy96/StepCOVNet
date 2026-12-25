#!/usr/bin/env python3
"""Launcher wrapper for the StepCOVNet Generator desktop UI."""

from __future__ import annotations

from stepcovnet.desktop import ui_app

if __name__ == "__main__":
    raise SystemExit(ui_app.main())
