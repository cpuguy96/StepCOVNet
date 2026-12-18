from __future__ import annotations

import numpy as np

from stepcovnet.stage1.inference import decoding


def test_apply_beat_trim_or_pad_and_validators() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    trimmed = decoding.apply_beat_trim_or_pad(arr, trim_start=1, left_pad=0)
    assert trimmed.shape == (3, 3)
    padded = decoding.apply_beat_trim_or_pad(arr, trim_start=0, left_pad=2)
    assert padded.shape == (6, 3)
    assert decoding.validate_s1_beat_card_weight(0.5) == 0.5


def test_sample_hold_probs_at_times_handles_last_beat_and_post_end() -> None:
    from stepcovnet.beat_tracking import beat_grid

    bt = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    probs = np.zeros((4, 48), dtype=np.float32)
    probs[3, 24] = 0.84  # last beat (1.5s..2.0s), midpoint 1.75s
    sampled = decoding.sample_hold_probs_at_times(
        probs,
        grid,
        np.array([1.75, 2.25], dtype=np.float64),
        slot_radius=0,
    )
    np.testing.assert_allclose(
        sampled, np.array([0.84, 0.0], dtype=np.float32), atol=1e-6
    )


def test_apply_silence_and_quiet_gates_aligns_jump_probs() -> None:
    times = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    t_rms = np.linspace(0.0, 3.0, 301, dtype=np.float64)
    rms = np.full_like(t_rms, 1e-6)
    rms[(t_rms >= 1.2) & (t_rms <= 1.8)] = 0.5
    rms_env = (rms, t_rms, 0.5)
    out_jump = {"jump_probs": np.array([0.1, 0.9, 0.2], dtype=np.float32)}
    kept = decoding.apply_silence_and_quiet_gates(
        times,
        "dummy.wav",
        rms_env=rms_env,
        filter_silence=False,
        quiet_rel_db=-20.0,
        quiet_window_sec=0.1,
        out_jump_probs=out_jump,
    )
    np.testing.assert_allclose(kept, np.array([1.5], dtype=np.float64))
    np.testing.assert_allclose(
        out_jump["jump_probs"], np.array([0.9], dtype=np.float32)
    )
