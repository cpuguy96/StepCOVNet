from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.stage1.inference import decoding


def test_apply_beat_trim_or_pad_and_validators() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    trimmed = decoding.apply_beat_trim_or_pad(arr, trim_start=1, left_pad=0)
    assert trimmed.shape == (3, 3)
    padded = decoding.apply_beat_trim_or_pad(arr, trim_start=0, left_pad=2)
    assert padded.shape == (6, 3)
    assert decoding.validate_s1_beat_card_weight(0.5) == 0.5
    with pytest.raises(ValueError, match="s1_beat_card_weight"):
        decoding.validate_s1_beat_card_weight(-0.1)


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


def test_decoding_edge_cases_and_clamp_nms_branches() -> None:
    from stepcovnet.beat_tracking import beat_grid

    bt = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    # sample_hold_probs_at_times: empty times, invalid probs shape, negative/overflow slot
    assert (
        decoding.sample_hold_probs_at_times(
            np.zeros((4, 48), dtype=np.float32), grid, np.array([], dtype=np.float64)
        ).size
        == 0
    )
    assert decoding.sample_hold_probs_at_times(
        np.zeros((0, 48), dtype=np.float32), grid, np.array([0.2], dtype=np.float64)
    ).tolist() == [0.0]
    p_edge = np.zeros((4, 48), dtype=np.float32)
    p_edge[1, 0] = 0.7
    p_edge[0, 0] = 0.5
    res = decoding.sample_hold_probs_at_times(
        p_edge, grid, np.array([-0.1, 0.4999], dtype=np.float64), slot_radius=0
    )
    np.testing.assert_allclose(res, np.array([0.5, 0.7], dtype=np.float32))

    # build_tta_charts & reduce_tta_outputs edge cases (n_frames=1, delta=0, empty stream, shift_slots=False)
    stream_empty = np.zeros((0, 2), dtype=np.float32)
    mert_1f = np.ones((2, 1, 4), dtype=np.float32)
    charts = decoding.build_tta_charts(
        song_key="s",
        preset_specs=[("hard", 8, stream_empty, np.zeros((0, 48), dtype=np.float32))],
        member_mert=mert_1f,
        member_transient=None,
        phases=(0, 1),
        deltas=(-1, 0, 1),
        tr_shift=1,
    )
    assert len(charts) == 6
    assert decoding.intra_beat_shift_scale(None, 24) == 1
    assert (
        decoding.reduce_tta_outputs(
            None, n_presets=1, phases=(0,), deltas=(0,), slot_shift=1, target_len=2
        )
        is None
    )
    batch = [np.full((2, 1), float(i), dtype=np.float32) for i in range(6)]
    red = decoding.reduce_tta_outputs(
        batch,
        n_presets=1,
        phases=(0, 1),
        deltas=(-1, 0, 1),
        slot_shift=0,
        target_len=2,
        shift_slots=False,
    )
    assert red is not None and len(red) == 1
    # shift_tta with slot_shift=0 and n_slots=1
    red_s1 = decoding.reduce_tta_outputs(
        [np.full((2, 1), 0.5, dtype=np.float32) for _ in range(3)],
        n_presets=1,
        phases=(0,),
        deltas=(-1, 0, 1),
        slot_shift=1,
        target_len=2,
        shift_slots=True,
    )
    assert red_s1 is not None and red_s1[0].shape == (2, 1)
    # Phase offset past array length -> n_valid == 0 branch in reduce_tta_outputs
    red_oob = decoding.reduce_tta_outputs(
        [np.full((2, 1), 0.5, dtype=np.float32) for _ in range(2)],
        n_presets=1,
        phases=(0, 3),
        deltas=(0,),
        slot_shift=0,
        target_len=2,
        shift_slots=False,
    )
    assert red_oob is not None and red_oob[0].shape == (2, 1)

    # decode_probs_with_fallback with density clamp (over/under/silent/zero-valid/in-band/max_shift cap)
    probs = np.full((4, 48), 0.9, dtype=np.float32)
    on_over = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots={0, 12, 24, 36},
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=2,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.1,
        s1_density_clamp_max_shift=0.1,
        s1_gap4_nms_prob_cap=0.95,
    )
    assert on_over.size >= 1
    # In-band and silent early returns
    p_silent = np.full((4, 48), 0.01, dtype=np.float32)
    decoding.decode_probs_with_fallback(
        p_silent,
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=None,
        fallback_top_k=True,
        target_n_steps=1,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.1,
        s1_density_clamp_max_shift=1.0,
    )
    # Empty allowed_slots -> valid_p.size == 0
    decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots=set(),
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=2,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.1,
        s1_density_clamp_max_shift=1.0,
    )
    # Fallback top-k with NMS and min_time_sec
    p_low = np.full((4, 48), 0.2, dtype=np.float32)
    p_low[1, 0] = 0.25
    p_low[1, 4] = 0.22
    decoding.decode_probs_with_fallback(
        p_low,
        grid,
        threshold=0.9,
        allowed_slots={0, 4, 6, 12},
        min_time_sec=0.4,
        fallback_top_k=True,
        target_n_steps=2,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_gap4_nms_prob_cap=0.5,
    )
    # density clamp with target_n_steps=0 and fallback bisection hitting exact band
    p_mid = np.zeros((4, 48), dtype=np.float32)
    p_mid[:, [0, 12, 24, 36]] = 0.65
    decoding.decode_probs_with_fallback(
        p_mid,
        grid,
        threshold=0.5,
        allowed_slots={0, 12, 24, 36},
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=0,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.1,
        s1_density_clamp_max_shift=1.0,
    )
    decoding.decode_probs_with_fallback(
        p_mid,
        grid,
        threshold=0.5,
        allowed_slots={0, 12, 24, 36},
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=4,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.1,
        s1_density_clamp_max_shift=2.0,
    )
    # apply_silence_and_quiet_gates searchsorted fallback (no rms_env)
    from unittest import mock

    out_h = {"hold_start_probs": np.array([0.2, 0.8], dtype=np.float32)}
    with mock.patch.object(
        decoding.onset_envelope,
        "filter_silent_onsets",
        return_value=np.array([1.0], dtype=np.float64),
        autospec=True,
    ):
        decoding.apply_silence_and_quiet_gates(
            np.array([0.5, 1.0], dtype=np.float64),
            "dummy.wav",
            rms_env=None,
            filter_silence=True,
            quiet_rel_db=None,
            quiet_window_sec=0.1,
            out_hold_probs=out_h,
        )
    np.testing.assert_allclose(
        out_h["hold_start_probs"], np.array([0.8], dtype=np.float32)
    )
    # Mismatched length in probs_dict is left untouched
    out_bad = {"hold_start_probs": np.array([0.1], dtype=np.float32)}
    decoding.apply_silence_and_quiet_gates(
        np.array([0.5, 1.0], dtype=np.float64),
        "dummy.wav",
        rms_env=None,
        filter_silence=False,
        quiet_rel_db=None,
        quiet_window_sec=0.1,
        out_hold_probs=out_bad,
    )
    assert out_bad["hold_start_probs"].size == 1

    # Cover remaining decoding.py lines: min_time_sec mask, NaN prob, in-band clamp, empty/1-active NMS
    p_nan = np.full((2, 48), float("nan"), dtype=np.float32)
    np.testing.assert_array_equal(
        decoding.sample_hold_probs_at_times(
            p_nan, grid, np.array([0.0], dtype=np.float64), slot_radius=0
        ),
        np.array([0.0], dtype=np.float32),
    )
    # decode_probs_with_fallback with min_time_sec + density clamp + 1-active NMS + slot_shift=0
    p_one = np.zeros((4, 48), dtype=np.float32)
    p_one[1, 0] = 0.8
    on_one = decoding.decode_probs_with_fallback(
        p_one,
        grid,
        threshold=0.5,
        allowed_slots={0, 12, 24, 36},
        min_time_sec=0.25,
        fallback_top_k=False,
        target_n_steps=1,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_density_clamp_band=0.2,
        s1_density_clamp_max_shift=1.0,
        s1_gap4_nms_prob_cap=0.9,
    )
    assert on_one.size == 1
    decoding.decode_probs_with_fallback(
        np.zeros((0, 48), dtype=np.float32),
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=1,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_gap4_nms_prob_cap=0.9,
    )
    # Empty probs with fallback_top_k=False and allowed_slots=None
    decoding.decode_probs_with_fallback(
        np.zeros((2, 48), dtype=np.float32),
        grid,
        threshold=0.5,
        allowed_slots=None,
        min_time_sec=None,
        fallback_top_k=True,
        target_n_steps=1,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
    )
    # Cover decoding.py:159 (si<0 impossible? test via sample_hold_probs_at_times with negative bf),
    # 187 (_unshift_slot_probs delta==0), 523->529 (short beat_times_with_end),
    # 625 (cap<=0), 769 (len mismatch), 778->783 (audible count mismatch), 783->exit (empty onset_times)
    p_shift = np.zeros((3, 48), dtype=np.float32)
    p_shift[0, 5] = 0.7
    assert np.array_equal(decoding._unshift_slot_probs(p_shift, 0), p_shift)
    short_grid = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    import pytest

    with pytest.raises(ValueError, match="only has 2"):
        decoding.decode_probs_with_fallback(
            p_shift,
            short_grid,
            threshold=0.5,
            allowed_slots=None,
            min_time_sec=0.1,
            fallback_top_k=False,
            target_n_steps=1,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_density_clamp_band=0.2,
            s1_gap4_nms_prob_cap=0.0,
        )
    # Empty filtered onset_times + rms_env mismatch covers 765, 774->779, 779->exit
    from unittest import mock

    rms_env_fake = (
        np.array([0.0, 0.5, 1.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        1.0,
    )
    out_mm = {"hold_start_probs": np.array([0.1, 0.2, 0.3], dtype=np.float32)}
    out_empty_on = {"hold_start_probs": np.array([0.4, 0.5], dtype=np.float32)}
    with (
        mock.patch.object(
            decoding.onset_envelope,
            "filter_silent_onsets",
            return_value=np.array([], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            decoding.onset_envelope,
            "audible_mask_for_times",
            return_value=np.array([True, True], dtype=bool),
            autospec=True,
        ),
    ):
        decoding.apply_silence_and_quiet_gates(
            np.array([0.1], dtype=np.float64),
            "dummy.wav",
            rms_env=rms_env_fake,
            filter_silence=True,
            quiet_rel_db=None,
            quiet_window_sec=0.1,
            out_hold_probs=out_mm,
        )
        decoding.apply_silence_and_quiet_gates(
            np.array([0.1, 0.6], dtype=np.float64),
            "dummy.wav",
            rms_env=rms_env_fake,
            filter_silence=True,
            quiet_rel_db=None,
            quiet_window_sec=0.1,
            out_hold_probs=out_empty_on,
        )
