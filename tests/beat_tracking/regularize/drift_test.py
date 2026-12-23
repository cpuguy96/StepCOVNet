from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.beat_tracking.regularize import drift, grid


def _build_ritardando_with_pause_beats(
    *,
    n_pre: int = 30,
    n_post: int = 40,
    bpm: float = 165.0,
) -> tuple[np.ndarray, float]:
    ibi = 60.0 / bpm
    pre = np.arange(n_pre, dtype=np.float64) * ibi
    # 8-beat smooth ritardando (+16..+24 ms/beat -> ~160 ms cumulative drift) + pause + recovery.
    rit_ibis = np.array(
        [
            ibi + 0.018,
            ibi + 0.020,
            ibi + 0.022,
            ibi + 0.024,
            ibi + 0.024,
            ibi + 0.022,
            ibi + 0.020,
            ibi + 0.018,
            ibi * 1.95,
            ibi * 1.15,
            ibi * 1.08,
        ],
        dtype=np.float64,
    )
    rit = pre[-1] + np.cumsum(rit_ibis)
    post = rit[-1] + np.arange(1, n_post + 1, dtype=np.float64) * ibi
    return np.concatenate([pre, rit, post]), ibi


def _build_ritardando_with_phase_shift_beats(
    *,
    n_pre: int = 40,
    n_post: int = 24,
    bpm: float = 165.0,
) -> tuple[np.ndarray, float]:
    ibi = 60.0 / bpm
    pre = np.arange(n_pre, dtype=np.float64) * ibi
    # Smooth +136 ms ramp over 8 beats into a steady +136 ms (< 0.42*ibi) shifted finale.
    rit_ibis = np.full(8, ibi + 0.017, dtype=np.float64)
    rit = pre[-1] + np.cumsum(rit_ibis)
    post = rit[-1] + np.arange(1, n_post + 1, dtype=np.float64) * ibi
    return np.concatenate([pre, rit, post]), ibi


def test_find_corroborated_tempo_drift_spans_variants_and_guards() -> None:
    with pytest.raises(ValueError, match="min_ramp_beats must be >= 1"):
        drift.find_corroborated_tempo_drift_spans(
            np.zeros(20), 0.5, 0.0, min_ramp_beats=0
        )

    assert (
        drift.find_corroborated_tempo_drift_spans(np.arange(10.0) * 0.5, 0.5, 0.0) == []
    )
    assert (
        drift.find_corroborated_tempo_drift_spans(np.arange(20.0) * 0.5, 1e-5, 0.0)
        == []
    )

    # 1. Ritardando + pause with exact post-pause recovery tail (no off-by-one).
    bt_pause, ibi = _build_ritardando_with_pause_beats()
    spans_pause = drift.find_corroborated_tempo_drift_spans(bt_pause, ibi, 0.0)
    assert len(spans_pause) == 1
    assert spans_pause[0][0] <= 31 and spans_pause[0][1] == 41

    # Pause followed immediately by steady beat then unrelated jitter must stop
    # right after the pause (index 28), while a 1-beat slow beat right after the
    # pause extends to index 29.
    bt_no_tail = np.concatenate(
        [
            [0.0],
            np.cumsum(
                [ibi] * 20
                + [ibi + 0.020] * 6
                + [1.95 * ibi, ibi, 1.15 * ibi]
                + [ibi] * 15
            ),
        ]
    )
    sp_no_tail = drift.find_corroborated_tempo_drift_spans(bt_no_tail, ibi, 0.0)
    assert len(sp_no_tail) == 1 and sp_no_tail[0][1] == 28

    bt_one_tail = np.concatenate(
        [
            [0.0],
            np.cumsum(
                [ibi] * 20
                + [ibi + 0.020] * 6
                + [1.95 * ibi, 1.15 * ibi, ibi]
                + [ibi] * 15
            ),
        ]
    )
    sp_one_tail = drift.find_corroborated_tempo_drift_spans(bt_one_tail, ibi, 0.0)
    assert len(sp_one_tail) == 1 and sp_one_tail[0][1] == 29

    # Non-finite anchor_t, ibi_sec, or beat_times safely return [].
    assert drift.find_corroborated_tempo_drift_spans(bt_pause, float("nan"), 0.0) == []
    assert drift.find_corroborated_tempo_drift_spans(bt_pause, ibi, float("nan")) == []
    bt_nan = bt_pause.copy()
    bt_nan[5] = float("nan")
    assert drift.find_corroborated_tempo_drift_spans(bt_nan, ibi, 0.0) == []

    # 2. Accelerando (negative excess) + pause.
    accel_pre = np.arange(20, dtype=np.float64) * 0.5
    accel_ibis = np.array([0.47, 0.47, 0.47, 0.47, 0.47, 0.47, 0.90], dtype=np.float64)
    accel_mid = accel_pre[-1] + np.cumsum(accel_ibis)
    accel_post = accel_mid[-1] + np.arange(1, 20, dtype=np.float64) * 0.5
    bt_accel = np.concatenate([accel_pre, accel_mid, accel_post])
    spans_accel = drift.find_corroborated_tempo_drift_spans(bt_accel, 0.5, 0.0)
    assert len(spans_accel) == 1

    # 3. Ritardando + sustained non-offbeat post-ramp phase shift.
    bt_shift, ibi_s = _build_ritardando_with_phase_shift_beats()
    spans_shift = drift.find_corroborated_tempo_drift_spans(bt_shift, ibi_s, 0.0)
    assert len(spans_shift) == 1
    assert spans_shift[0][0] <= 41

    # 4. Constant-tempo half-beat offbeat slip must NOT trigger corroborated drift.
    bt_offbeat = np.arange(80, dtype=np.float64) * 0.5
    bt_offbeat[30:44] += 0.24
    assert drift.find_corroborated_tempo_drift_spans(bt_offbeat, 0.5, 0.0) == []

    # 5. Uncorroborated ramp (no pause, post shifts back immediately) returns [].
    bt_uncorr_ibis = np.concatenate(
        [
            np.full(16, 0.5),
            np.full(7, 0.525),
            np.full(7, 0.475),
            np.full(16, 0.5),
        ]
    )
    bt_uncorr = np.concatenate([[0.0], np.cumsum(bt_uncorr_ibis)])
    assert drift.find_corroborated_tempo_drift_spans(bt_uncorr, 0.5, 0.0) == []

    # 6. Two nearby corroborated drift spans (gap <= 6 beats) merge; far spans stay split.
    ibi_m = 0.4
    part1 = np.arange(12, dtype=np.float64) * ibi_m
    ramp1 = part1[-1] + np.cumsum(np.array([0.42] * 6 + [0.75]))
    gap_short = ramp1[-1] + np.arange(1, 3, dtype=np.float64) * ibi_m
    ramp2 = gap_short[-1] + np.cumsum(np.array([0.42] * 6 + [0.75]))
    gap_long = ramp2[-1] + np.arange(1, 20, dtype=np.float64) * ibi_m
    ramp3 = gap_long[-1] + np.cumsum(np.array([0.42] * 6 + [0.75]))
    tail = ramp3[-1] + np.arange(1, 16, dtype=np.float64) * ibi_m
    bt_multi = np.concatenate([part1, ramp1, gap_short, ramp2, gap_long, ramp3, tail])
    spans_multi = drift.find_corroborated_tempo_drift_spans(bt_multi, ibi_m, 0.0)
    assert len(spans_multi) == 2

    # 7. Ramp starting at index 0 (pre.size < 6) with no pause is ignored; ramp
    #    extending past end without exceeding best_cum exercises non-improving step.
    bt_lead = np.concatenate(
        [[0.0], np.cumsum(np.array([0.52] * 7 + [0.50] * 3 + [0.49] * 2 + [0.50] * 20))]
    )
    assert drift.find_corroborated_tempo_drift_spans(bt_lead, 0.5, 0.0) == []


def test_split_and_regularize_around_drift_spans_branches() -> None:
    assert drift.split_sections_around_drift_spans(20, [(0, 5), (15, 20)]) == [
        (0, 5, True),
        (5, 15, False),
        (15, 20, True),
    ]
    assert drift.split_sections_around_drift_spans(10, [(5, 5), (12, 15)]) == [
        (0, 5, False),
        (5, 10, False),
    ]

    bt_pause, ibi = _build_ritardando_with_pause_beats(n_pre=24, n_post=24, bpm=165.0)
    rng = np.random.default_rng(11)
    bt_noisy = np.sort(bt_pause + rng.uniform(-0.008, 0.008, size=bt_pause.size))
    spans = drift.find_corroborated_tempo_drift_spans(bt_noisy, ibi, 0.0)
    assert spans

    # With downbeats + audio_duration_sec extending final plateau.
    g_db = beat_grid.BeatGrid(
        beat_times=bt_noisy,
        downbeat_times=bt_noisy[::4],
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_db = drift.regularize_around_drift_spans(
        g_db,
        spans,
        regularize_fn=grid.regularize_beat_grid,
        audio_duration_sec=float(bt_noisy[-1]) + 2.0,
    )
    assert reg_db is not g_db
    assert reg_db.beat_times[-1] > bt_noisy[-1] + 1.0
    assert reg_db.downbeat_times.size > 0

    # Without downbeats and without audio_duration_sec.
    g_nodb = beat_grid.BeatGrid(
        beat_times=bt_noisy,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_nodb = drift.regularize_around_drift_spans(
        g_nodb, spans, regularize_fn=grid.regularize_beat_grid
    )
    assert reg_nodb is not g_nodb
    assert reg_nodb.downbeat_times.size == 0

    # Sub-plateau regularizer returning out-of-range beats falls back to raw slice,
    # and if no plateau improved, returns original grid unchanged.
    def _noop_reg(sub_g: beat_grid.BeatGrid, **_kw: object) -> beat_grid.BeatGrid:
        return sub_g

    assert (
        drift.regularize_around_drift_spans(g_nodb, spans, regularize_fn=_noop_reg)
        is g_nodb
    )

    def _empty_range_reg(
        sub_g: beat_grid.BeatGrid, **_kw: object
    ) -> beat_grid.BeatGrid:
        return beat_grid.BeatGrid(
            beat_times=np.array([500.0, 500.5], dtype=np.float64),
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=sub_g.tracker,
        )

    assert (
        drift.regularize_around_drift_spans(
            g_nodb, spans, regularize_fn=_empty_range_reg
        )
        is g_nodb
    )

    # Non-finite audio_duration_sec is safely ignored without OverflowError, and
    # an unregularized raw plateau retains all of its boundary beats unclipped.
    bt_unclip = np.concatenate([np.arange(12) * 0.5, [5.65], 6.0 + np.arange(20) * 0.5])
    g_unclip = beat_grid.BeatGrid(
        beat_times=bt_unclip,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    calls = {"n": 0}

    def _reg_second_only(
        sub_g: beat_grid.BeatGrid,
        *,
        audio_duration_sec: float | None = None,
        inlier_tol_sec: float = 0.035,
        min_inlier_fraction: float = 0.75,
        integer_bpm_tol: float = 0.03,
        piecewise_sections: bool = False,
        octave_aware: bool = False,
    ) -> beat_grid.BeatGrid:
        calls["n"] += 1
        if calls["n"] == 1:
            return sub_g
        return grid.regularize_beat_grid(
            sub_g,
            audio_duration_sec=audio_duration_sec,
            inlier_tol_sec=inlier_tol_sec,
            min_inlier_fraction=min_inlier_fraction,
            integer_bpm_tol=integer_bpm_tol,
            piecewise_sections=piecewise_sections,
            octave_aware=octave_aware,
        )

    reg_unclip = drift.regularize_around_drift_spans(
        g_unclip,
        [(12, 13)],
        regularize_fn=_reg_second_only,
        audio_duration_sec=float("inf"),
    )
    assert reg_unclip.n_beats == 33
    np.testing.assert_allclose(reg_unclip.beat_times[:12], bt_unclip[:12], atol=1e-9)

    # Regularized sub-grid collapsing below 2 cleaned beats (< 50 ms spacing)
    # safely returns the input beat_grid unchanged without mocking internals.
    def _tiny_spacing_reg(
        sub_g: beat_grid.BeatGrid, **_kw: object
    ) -> beat_grid.BeatGrid:
        t0 = float(sub_g.beat_times[0])
        return beat_grid.BeatGrid(
            beat_times=np.array([t0, t0 + 0.01], dtype=np.float64),
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=sub_g.tracker,
        )

    g_tiny_collapse = beat_grid.BeatGrid(
        beat_times=np.arange(14, dtype=np.float64) * 0.5,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert (
        drift.regularize_around_drift_spans(
            g_tiny_collapse, [], regularize_fn=_tiny_spacing_reg
        )
        is g_tiny_collapse
    )

    # Sub-section whose beats all fall below previous section's max time (hits sb.size == 0 skip).
    g_tight = beat_grid.BeatGrid(
        beat_times=np.concatenate(
            [
                np.arange(10, dtype=np.float64) * 0.5,
                np.array([4.52]),
                5.0 + np.arange(16, dtype=np.float64) * 0.5,
            ]
        ),
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_tight = drift.regularize_around_drift_spans(
        g_tight, [(10, 11)], regularize_fn=grid.regularize_beat_grid
    )
    assert reg_tight.n_beats == 26


def test_regularize_beat_grid_drift_paths_global_trimmed_and_section() -> None:
    ibi_165 = 60.0 / 165.0

    # 1. raw_global_ok (>= 85% strict inliers) with corroborated ritardando + pause.
    rit_exact = np.array(
        [ibi_165 + 0.020] * 6 + [2.0 * ibi_165 - 0.120], dtype=np.float64
    )
    pre_hi = np.arange(65, dtype=np.float64) * ibi_165
    rit_hi = pre_hi[-1] + np.cumsum(rit_exact)
    post_hi = rit_hi[-1] + np.arange(1, 36, dtype=np.float64) * ibi_165
    bt_raw_ok = np.concatenate([pre_hi, rit_hi, post_hi])
    g_raw_ok = beat_grid.BeatGrid(
        beat_times=bt_raw_ok,
        downbeat_times=bt_raw_ok[::4],
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert (
        grid.regularize_beat_grid(
            g_raw_ok, min_inlier_fraction=0.85, piecewise_sections=False
        )
        is g_raw_ok
    )
    reg_raw_ok = grid.regularize_beat_grid(
        g_raw_ok, min_inlier_fraction=0.85, piecewise_sections=True
    )
    assert len(reg_raw_ok.sm_bpm_segments()[0]) >= 2

    # 1b. Caller min_inlier_fraction is forwarded (0.95 keeps a 74%-inlier post
    #     plateau untouched, whereas 0.70 regularizes it onto the 165 BPM lattice).
    post_noisy = rit_hi[-1] + np.arange(1, 36, dtype=np.float64) * ibi_165
    post_noisy[::4] += 0.14
    bt_strict = np.concatenate([pre_hi, rit_hi, post_noisy])
    g_strict = beat_grid.BeatGrid(
        beat_times=bt_strict,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_strict_95 = grid.regularize_beat_grid(
        g_strict, min_inlier_fraction=0.95, piecewise_sections=True
    )
    np.testing.assert_allclose(reg_strict_95.beat_times[-35:], post_noisy, atol=1e-6)
    reg_strict_70 = grid.regularize_beat_grid(
        g_strict, min_inlier_fraction=0.70, piecewise_sections=True
    )
    assert float(np.max(np.abs(reg_strict_70.beat_times[-35:] - post_noisy))) > 0.10

    # 2. trimmed_fit path (strict inlier_fraction = 0.75 < 0.85 while dominant
    #    steady half >= 0.90 -> trimmed_fit + drift split): preserves ritardando
    #    and post-ritardando phase shift (or returns raw grid if piecewise=False).
    core_t = np.arange(85, dtype=np.float64) * ibi_165
    rit_t = core_t[-1] + np.cumsum(np.full(8, ibi_165 + 0.017, dtype=np.float64))
    fin_t = rit_t[-1] + np.arange(1, 24, dtype=np.float64) * ibi_165
    bt_trim = np.concatenate([core_t, rit_t, fin_t])
    g_trim = beat_grid.BeatGrid(
        beat_times=bt_trim,
        downbeat_times=bt_trim[::4],
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert grid.regularize_beat_grid(g_trim, piecewise_sections=False) is g_trim
    reg_trim = grid.regularize_beat_grid(g_trim, piecewise_sections=True)
    segs_trim, _ = reg_trim.sm_bpm_segments()
    assert len(segs_trim) >= 2
    assert any(abs(b - 165.0) < 0.5 for _, b in segs_trim)
    for t_fin in fin_t[4:-2]:
        assert float(np.min(np.abs(reg_trim.beat_times - t_fin))) < 0.025

    # 3. Multi-tempo song with section-interior ritardando + phase shift (BRS pattern).
    sec_intro = np.arange(30, dtype=np.float64) * (60.0 / 135.0)
    sec_core = sec_intro[-1] + np.arange(1, 85, dtype=np.float64) * ibi_165
    sec_rit = sec_core[-1] + np.cumsum(np.full(8, ibi_165 + 0.017, dtype=np.float64))
    sec_fin = sec_rit[-1] + np.arange(1, 24, dtype=np.float64) * ibi_165
    bt_sec_rit = np.concatenate([sec_intro, sec_core, sec_rit, sec_fin])
    g_sec_rit = beat_grid.BeatGrid(
        beat_times=bt_sec_rit,
        downbeat_times=bt_sec_rit[::4],
        bpm=165.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_sec_rit = grid.regularize_beat_grid(g_sec_rit)
    for t_fin in sec_fin[4:-2]:
        assert float(np.min(np.abs(reg_sec_rit.beat_times - t_fin))) < 0.025
