from __future__ import annotations

import inspect
import pathlib

import numpy as np
import pytest

from stepcovnet.stacking.meta_stacker_features import chart_features
from stepcovnet.stage2 import constants, datasets


def _make_chart(n_steps: int) -> datasets.SelectionChart:
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    return datasets.SelectionChart(
        song_key="pack/song",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        audio_path=pathlib.Path("dummy.ogg"),
        times_sec=beats * 0.5,
        beats=beats,
        arrow_codes=np.full((n_steps,), 64, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
    )


def test_build_chart_feature_entrypoints_exposed() -> None:
    assert callable(chart_features.build_chart_static_features)
    assert callable(chart_features.build_chart_cand_features)
    sig = inspect.signature(chart_features.build_chart_static_features)
    assert "chart" in sig.parameters


def test_build_chart_features_validation_empty_probs_and_oob_history() -> None:
    ch_empty = _make_chart(0)
    ch = _make_chart(3)
    probs = [
        np.full((3, constants.N_ARROW_CLASSES), 1.0 / constants.N_ARROW_CLASSES)
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="at least one model array"):
        chart_features.build_chart_static_features([], ch)
    with pytest.raises(ValueError, match="Expected shape"):
        chart_features.build_chart_static_features([np.zeros((2, 10))], ch)

    empty_out = chart_features.build_chart_cand_features(
        [np.zeros((0, constants.N_ARROW_CLASSES))],
        ch_empty,
        top_k=4,
    )
    assert empty_out[0].shape == (0, 4)
    assert empty_out[4].shape == (0, 4)

    with pytest.raises(ValueError, match="Expected history_codes shape"):
        chart_features.build_chart_cand_features(
            probs, ch, history_codes=np.zeros((2,), dtype=np.int64), top_k=4
        )

    out = chart_features.build_chart_cand_features(
        probs,
        ch,
        model_backbones=("mert", "mert"),
        use_kind_calibration_features=True,
        history_codes=np.array([-1, 64, 999], dtype=np.int64),
        top_k=4,
        scores_are_logits=False,
    )
    assert out[0].shape == (3, 4)
    assert np.all(np.isfinite(out[2]))
