"""Tests for ``stepcovnet.itgpt.evaluation.decoding``."""

from __future__ import annotations

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.evaluation import decoding


def _decoding_chart(song_key: str) -> ddcl_datasets.DdclChart:
    """Build a minimal chart with BPM segments for decoding strategy evaluation."""
    n_beats = 4
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    slots[2, 24] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="easy",
        meter=8,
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
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.asarray([0.0, 1.25], dtype=np.float64),
    )


def test_public_all_exports_only() -> None:
    """``decoding.__all__`` contains only public symbols."""
    assert decoding.__all__
    assert all(not name.startswith("_") for name in decoding.__all__)


def test_decode_topk_slots_and_evaluate_decoding_strategies() -> None:
    """Exercise ``decode_topk_slots``, ``safe_logit``, and LOSO decoding comparison."""
    scores = np.array([[0.9, 0.2, 0.4, 0.1]], dtype=np.float32)
    picked = decoding.decode_topk_slots(scores, 2)
    assert picked.sum() == 2.0
    assert picked[0, 0] == 1.0 and picked[0, 2] == 1.0

    logits = decoding.safe_logit(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(logits).all()
    assert abs(float(logits[1])) < 1e-6

    charts = [_decoding_chart("pack/a"), _decoding_chart("pack/b")]
    preds = [chart.slots.copy() for chart in charts]
    report = decoding.evaluate_decoding_strategies(
        None,  # type: ignore[arg-type]
        charts,
        max_beats=8,
        none_predictions=preds,
    )
    strategies = report["strategies"]  # type: ignore[assignment]
    assert set(strategies.keys()) == {  # type: ignore[arg-type]
        "fixed_05",
        "topk_density",
        "topk_clamped",
        "loso_subdiv",
        "loso_subdiv_topk",
    }
    assert strategies["topk_density"]["overall"]["f1"] == 1.0  # type: ignore[index]
