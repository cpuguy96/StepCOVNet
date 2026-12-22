from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from stepcovnet.stacking.meta_stacker_features import stage1_aux
from stepcovnet.stage2 import constants, datasets


def _make_chart(song_key: str, n_steps: int) -> datasets.SelectionChart:
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=9,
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


def _write_npz(
    path: pathlib.Path,
    *,
    song_key: str,
    diff: str,
    meter: int,
    n_beats: int,
    include_hold: bool = False,
) -> None:
    payload: dict[str, np.ndarray] = {
        "song_keys": np.array([song_key]),
        "difficulties": np.array([diff]),
        "meters": np.array([meter], dtype=np.int64),
        "n_beats": np.array([n_beats], dtype=np.int64),
        "chart_offsets": np.array([0, n_beats], dtype=np.int64),
        "jump_probs": np.full((n_beats, 48), 0.25, dtype=np.float32),
    }
    if include_hold:
        payload["hold_start_probs"] = np.full((n_beats, 48), 0.4, dtype=np.float32)
        payload["hold_end_probs"] = np.full((n_beats, 48), 0.1, dtype=np.float32)
    np.savez(path, **payload)


def test_sanitize_and_none_mode_extras() -> None:
    zeros = stage1_aux.sanitize_stage1_aux_array(None, expected_leading=(2,))
    assert zeros.shape == (2, 3)
    with pytest.raises(ValueError, match="Expected stage1_aux_probs shape"):
        stage1_aux.sanitize_stage1_aux_array(
            np.zeros((1, 3), dtype=np.float32), expected_leading=(2,)
        )

    base_p = np.full((constants.N_ARROW_CLASSES,), 1.0 / constants.N_ARROW_CLASSES)
    c_step, s_step = stage1_aux.compute_stage1_aux_extras_step(
        base_p, np.array([0, 1], dtype=np.int64), None, mode="none"
    )
    assert c_step.shape == (2, 0)
    assert s_step.shape == (0,)

    c_seq, s_seq = stage1_aux.compute_stage1_aux_extras_seq(
        base_p[None, :], np.array([[0, 1]], dtype=np.int64), None, mode="none"
    )
    assert c_seq.shape == (1, 2, 0)
    assert s_seq.shape == (1, 0)


def test_align_stage1_npz_aux_probs_weights_empty_and_missing_keys() -> None:
    ch = _make_chart("pack/a", 4)
    ch_empty = _make_chart("pack/empty", 0)
    ch_miss = _make_chart("pack/miss", 2)

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        jump1 = root / "j1.npz"
        jump2 = root / "j2.npz"
        hold1 = root / "h1.npz"
        _write_npz(jump1, song_key="pack/a", diff="hard", meter=9, n_beats=4)
        _write_npz(jump2, song_key="pack/a", diff="hard", meter=9, n_beats=4)
        _write_npz(
            hold1, song_key="pack/a", diff="hard", meter=9, n_beats=4, include_hold=True
        )

        # No paths returns zeros.
        z_out = stage1_aux.align_stage1_npz_aux_probs([ch_empty, ch])
        assert z_out[0].shape == (0, 3)
        np.testing.assert_allclose(z_out[1], 0.0)

        # Equal default weights and explicit weights both align cleanly.
        eq_out = stage1_aux.align_stage1_npz_aux_probs(
            [ch_empty, ch],
            jump_npz_paths=[jump1, jump2],
            hold_npz_paths=[hold1],
        )
        np.testing.assert_allclose(eq_out[1][:, 0], 0.25)
        np.testing.assert_allclose(eq_out[1][:, 1], 0.4)
        np.testing.assert_allclose(eq_out[1][:, 2], 0.1)

        w_out = stage1_aux.align_stage1_npz_aux_probs(
            [ch],
            jump_npz_paths=[jump1, jump2],
            jump_weights=[2.0, 2.0],
            hold_npz_paths=[hold1],
            hold_weights=[1.0],
        )
        np.testing.assert_allclose(w_out[0][:, 0], 0.25)

        with pytest.raises(ValueError, match="must match npz count"):
            stage1_aux.align_stage1_npz_aux_probs(
                [ch], jump_npz_paths=[jump1], jump_weights=[0.0]
            )
        with pytest.raises(KeyError, match="jump_probs NPZ"):
            stage1_aux.align_stage1_npz_aux_probs([ch_miss], jump_npz_paths=[jump1])
        with pytest.raises(KeyError, match="hold_probs NPZ"):
            stage1_aux.align_stage1_npz_aux_probs([ch_miss], hold_npz_paths=[hold1])
