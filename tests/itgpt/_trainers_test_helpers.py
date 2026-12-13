"""Shared synthetic chart and report helpers for ITGPT trainer tests."""

from __future__ import annotations

from unittest import mock

import numpy as np

from stepcovnet.itgpt import (
    constants,
)
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets


def _synthetic_chart(*, n_beats: int = 6) -> ddcl_datasets.DdclChart:
    """Return a short in-memory chart for trainer tests."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 140.0
    return ddcl_datasets.DdclChart(
        song_key="bundle/song",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


def _mock_report(f1_at_05: float = 0.55, f1_max: float = 0.60) -> mock.Mock:
    report = mock.Mock()
    report.f1_at_05 = f1_at_05
    report.f1_max = f1_max
    report.best_threshold = 0.45
    report.as_dict.return_value = {"f1_at_05": f1_at_05, "f1_max": f1_max}
    return report
