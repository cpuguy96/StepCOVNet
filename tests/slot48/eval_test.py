from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.slot48 import constants, datasets
from stepcovnet.slot48 import eval as slot48_eval


def _chart(
    *,
    n_beats: int = 4,
    with_aux: bool = False,
) -> datasets.DdclChart:
    audio = np.arange(n_beats * 2 * 3, dtype=np.float32).reshape(n_beats, 2, 3) + 1.0
    act = np.ones((n_beats, 2, 2), dtype=np.float32) if with_aux else None
    trans = np.ones((n_beats, 2, 4), dtype=np.float32) if with_aux else None
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    slots[2, 24] = 1.0
    return datasets.DdclChart(
        song_key="b/s",
        difficulty="hard",
        meter=8,
        beat_audio=audio,
        stream=np.zeros((n_beats, constants.STREAM_DIM), dtype=np.float32),
        slots=slots,
        memlen=1,
        beat_activations=act,
        transient_features=trans,
    )


def test_counts_sweep_shuffle_and_score_predictions() -> None:
    tgt = np.zeros((4, constants.N_SLOTS), dtype=np.float32)
    tgt[0, 0] = 1.0
    tgt[2, 24] = 1.0
    pred = np.zeros_like(tgt)
    pred[0, 0] = 0.9
    pred[2, 24] = 0.3
    pred[1, 1] = 0.8

    c = slot48_eval.counts_at_threshold(pred, tgt, 0.5)
    assert (c.true_positives, c.false_positives, c.false_negatives) == (1, 1, 1)
    assert c.f_score == pytest.approx(0.5)

    counts_p, best_f1, best_thr = slot48_eval.sweep_slot_counts(
        pred, tgt, threshold=0.5, thresholds=(0.2, 0.5, 0.8)
    )
    assert counts_p == c
    assert best_f1 >= c.f_score
    assert best_thr in (0.2, 0.5, 0.8)

    shuffled = slot48_eval.shuffle_slot_null(tgt, np.random.default_rng(0))
    assert shuffled.shape == tgt.shape
    assert float(shuffled.sum()) == float(tgt.sum())

    report = slot48_eval.score_slot48_predictions([pred], [tgt], seed=0)
    assert report.n_charts == 1
    assert report.n_beats == 4
    payload = slot48_eval.report_as_dict(
        report,
        weights="eval",
        citation="omalley2025ddcl",
        published_f1_at_05=0.5,
        published_f1_max=0.6,
    )
    assert payload["weights"] == "eval"
    assert payload["framework"] == "pytorch"

    with pytest.raises(ValueError, match="non-empty"):
        slot48_eval.score_slot48_predictions([], [])
    with pytest.raises(ValueError, match="length"):
        slot48_eval.score_slot48_predictions([pred], [])


def test_corrupt_chart_audio_and_prediction_shift_stats() -> None:
    ch = _chart(with_aux=True)
    assert slot48_eval.corrupt_chart_audio(ch, "none") is ch

    zeroed = slot48_eval.corrupt_chart_audio(ch, "zeros")
    np.testing.assert_array_equal(zeroed.beat_audio, np.zeros_like(ch.beat_audio))
    assert zeroed.beat_activations is not None
    assert zeroed.transient_features is not None
    np.testing.assert_array_equal(
        zeroed.beat_activations, np.zeros_like(ch.beat_activations)
    )
    np.testing.assert_array_equal(
        zeroed.transient_features, np.zeros_like(ch.transient_features)
    )

    shuffled = slot48_eval.corrupt_chart_audio(ch, "shuffle", seed=123)
    assert not np.array_equal(shuffled.beat_audio, ch.beat_audio)
    assert shuffled.beat_activations is not None
    assert shuffled.transient_features is not None

    ch_plain = _chart(with_aux=False)
    assert slot48_eval.corrupt_chart_audio(ch_plain, "zeros").beat_activations is None
    assert (
        slot48_eval.corrupt_chart_audio(ch_plain, "shuffle").transient_features is None
    )

    with pytest.raises(ValueError, match="unsupported corruption"):
        slot48_eval.corrupt_chart_audio(ch, "invert")

    base = [np.zeros((2, 4), dtype=np.float32)]
    d_zero, f_zero, j_zero = slot48_eval.prediction_shift_stats(
        base, base, threshold=0.5
    )
    assert (d_zero, f_zero, j_zero) == (0.0, 0.0, 0.0)

    other = [np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)]
    d_diff, f_diff, j_diff = slot48_eval.prediction_shift_stats(
        base, other, threshold=0.5
    )
    assert d_diff > 0.0
    assert f_diff > 0.0
    assert j_diff == pytest.approx(1.0)
