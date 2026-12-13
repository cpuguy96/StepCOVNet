from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.beat_tracking.regularize import grid


def test_regularize_beat_grid_preserves_steady_tempo() -> None:
    beats = np.arange(0.0, 16.0, 0.5, dtype=np.float64)
    raw = beat_grid.BeatGrid(
        beat_times=beats,
        downbeat_times=beats[::4],
        bpm=120.0,
        tracker="librosa",
    )
    reg = grid.regularize_beat_grid(raw, audio_duration_sec=16.0)
    assert np.isclose(reg.bpm, 120.0, atol=1.0)
    assert reg.beat_times.size >= 28
