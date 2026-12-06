"""Tests for ``stepcovnet.itgpt.evaluation.grounding``."""

from __future__ import annotations

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.evaluation import grounding


class _AudioMeanPredictor:
    """Predict slot 0 occupied strictly when beat audio mean exceeds 0.5."""

    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        del verbose
        audio = np.asarray(inputs["audio"], dtype=np.float32)  # type: ignore[index]
        beat_means = audio.mean(axis=tuple(range(2, audio.ndim)))
        pred = np.full(
            (audio.shape[0], audio.shape[1], constants.N_SLOTS),
            0.05,
            dtype=np.float32,
        )
        pred[:, :, 0] = np.where(beat_means > 0.5, 0.95, 0.05)
        return pred


def _mert_chart() -> ddcl_datasets.DdclChart:
    """Build a synthetic MERT chart whose audio energy aligns with active beats."""
    n_beats = 8
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    active = [0, 2, 5, 7]
    for b in active:
        slots[b, 0] = 1.0
    audio = np.zeros((n_beats, constants.N_FRAMES_PER_BEAT, 8), dtype=np.float32)
    for b in active:
        audio[b] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key="pack/ground_song",
        difficulty="hard",
        meter=9,
        beat_audio=audio,
        stream=stream,
        slots=slots,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.asarray([0.5 * b for b in active], dtype=np.float64),
    )


def test_public_all_exports_only() -> None:
    """``grounding.__all__`` contains only public symbols."""
    assert grounding.__all__
    assert all(not name.startswith("_") for name in grounding.__all__)


def test_evaluate_audio_grounding_detects_drop_on_silence_and_shuffle() -> None:
    """Silence and beat shuffling sharply drop ``slot_f1_at_05`` for grounded models."""
    chart = _mert_chart()
    rep = grounding.evaluate_audio_grounding(
        _AudioMeanPredictor(), [chart], max_beats=16
    )
    assert rep.conditions["none"].slot_f1_at_05 == 1.0
    assert rep.conditions["zeros"].slot_f1_at_05 == 0.0
    assert rep.slot_f1_drop_zeros == 1.0
    assert rep.slot_f1_drop_shuffle > 0.0
