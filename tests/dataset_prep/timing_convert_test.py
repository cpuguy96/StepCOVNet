from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.dataset_prep import models, timing_convert


def test_beat_time_roundtrip_legacy_and_canonical() -> None:
    legacy = (
        models.BpmSegment(start_beat=0.0, bpm=120.0),
        models.BpmSegment(start_beat=4.0, bpm=180.0),
    )
    assert timing_convert.beat_to_time_sec(4.0, 0.1, legacy) == pytest.approx(1.9)
    assert timing_convert.time_to_beat(1.9, 0.1, legacy) == pytest.approx(4.0)
    assert timing_convert.bpm_at_beat(4.5, legacy) == pytest.approx(180.0)

    canonical = (
        models.TimingSegment(start_beat=0.0, start_time_sec=0.5, bpm=120.0),
        models.TimingSegment(start_beat=4.0, start_time_sec=2.5, bpm=150.0),
    )
    times = np.array([0.5, 2.5, 2.9], dtype=np.float64)
    beats = timing_convert.times_to_beats_array(times, 0.0, canonical)
    assert np.allclose(beats, [0.0, 4.0, 5.0])
    assert timing_convert.beat_to_time_sec(5.0, 0.0, canonical) == pytest.approx(2.9)
    assert timing_convert.time_to_beat(2.9, 0.0, canonical) == pytest.approx(5.0)


def test_timing_convert_rejects_empty_segments() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        timing_convert.beat_to_time_sec(0.0, 0.0, ())
    with pytest.raises(ValueError, match="non-empty"):
        timing_convert.time_to_beat(0.0, 0.0, ())
    with pytest.raises(ValueError, match="non-empty"):
        timing_convert.times_to_beats_array(np.array([0.0]), 0.0, ())
    with pytest.raises(ValueError, match="non-empty"):
        timing_convert.bpm_at_beat(0.0, ())
