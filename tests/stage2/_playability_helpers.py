"""Shared arrow encoding helper for playability tests."""

from __future__ import annotations


def _code(left: int = 0, down: int = 0, up: int = 0, right: int = 0) -> int:
    return left * 64 + down * 16 + up * 4 + right
