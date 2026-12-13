from __future__ import annotations

from stepcovnet.beat_tracking.regularize import backends


def test_beat_this_available_returns_true() -> None:
    assert backends.beat_this_available() is True
