from __future__ import annotations

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import decoding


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


def test_decode_topk_edge_cases_and_single_song_loso() -> None:
    """Cover k>=size, k==0 with max_score, min/max clamps, ties, and single-song."""
    scores = np.array([[0.5, 0.5, 0.9, 0.1]], dtype=np.float32)
    all_on = decoding.decode_topk_slots(scores, 10)
    assert all_on.sum() == 4.0

    # Exact cutoff with no tie slots needed (rem == 0)
    no_tie = decoding.decode_topk_slots(
        np.array([[0.1, 0.2, 0.9]], dtype=np.float32), 1
    )
    np.testing.assert_array_equal(no_tie, np.array([[0.0, 0.0, 1.0]]))

    tied = decoding.decode_topk_slots(scores, 2, min_score=0.4, max_score=0.85)
    assert tied.sum() == 2.0
    assert tied[0, 2] == 1.0

    zero_k_max = decoding.decode_topk_slots(scores, 0, max_score=0.85)
    np.testing.assert_array_equal(zero_k_max, np.array([[0.0, 0.0, 1.0, 0.0]]))

    zero_k_plain = decoding.decode_topk_slots(scores, 0)
    assert zero_k_plain.sum() == 0.0

    chart = _decoding_chart("solo")
    chart_no_bpm = ddcl_datasets.DdclChart(
        song_key="solo",
        difficulty="easy",
        meter=8,
        beat_audio=chart.beat_audio,
        stream=chart.stream,
        slots=np.zeros_like(chart.slots),
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(),
        gt_times_sec=np.empty((0,), dtype=np.float64),
    )
    rep = decoding.evaluate_decoding_strategies(
        None,  # type: ignore[arg-type]
        [chart_no_bpm],
        max_beats=8,
        none_predictions=[np.zeros_like(chart.slots)],
    )
    assert rep["n_songs"] == 1

    # Also test fit_subdivision_thresholds with empty targets & improving threshold
    p = [np.array([[0.3] * 48, [0.8] * 48], dtype=np.float32)]
    t = [np.zeros((2, 48), dtype=np.float32)]
    t[0][0, 0] = 1.0
    t[0][1, 0] = 1.0
    fitted = decoding.fit_subdivision_thresholds(
        p, t, {"quarter": [0], "empty": [1]}, (0.2, 0.5, 0.9)
    )
    assert fitted["quarter"] == 0.2
    assert fitted["empty"] == 0.5

    # Model-backed decoding path (when none_predictions is None)
    class _ZeroPred:
        def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
            del verbose
            assert isinstance(inputs, dict)
            n = int(inputs["audio"].shape[1])
            return np.zeros((1, n, constants.N_SLOTS), dtype=np.float32)

    rep_model = decoding.evaluate_decoding_strategies(
        _ZeroPred(),
        [_decoding_chart("pack/x")],
        max_beats=8,
    )
    assert rep_model["n_charts"] == 1
