from __future__ import annotations

import pathlib
from unittest import mock

import librosa
import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid
from stepcovnet.beat_tracking.regularize import backends, grid, lattice_fit


def test_regularize_beat_grid_preserves_steady_tempo() -> None:
    beats = np.arange(0.0, 16.0, 0.5, dtype=np.float64)
    raw = beat_grid.BeatGrid(
        beat_times=beats,
        downbeat_times=beats[::4],
        bpm=120.0,
        tracker="librosa",
    )
    reg = grid.regularize_beat_grid(raw, audio_duration_sec=16.0)
    assert np.isclose(reg.bpm, 120.0, atol=1.0)
    assert reg.beat_times.size >= 28


def test_regularize_beat_grid_global_edge_branches() -> None:
    # med_ibi <= 1e-4 returns input unchanged.
    tiny = beat_grid.BeatGrid(
        beat_times=np.arange(10, dtype=np.float64) * 1e-5,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert grid.regularize_beat_grid(tiny) is tiny

    # Sparse beats (> 2.5s apart) trigger local.size < 4 fallback.
    sparse = beat_grid.BeatGrid(
        beat_times=np.arange(10, dtype=np.float64) * 3.0,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=20.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert np.isclose(grid.regularize_beat_grid(sparse).bpm, 20.0, atol=0.5)

    # Non-finite / non-positive polyfit slope aborts global fit cleanly.
    ok_bt = np.arange(16, dtype=np.float64) * 0.5
    ok_grid = beat_grid.BeatGrid(
        beat_times=ok_bt,
        downbeat_times=ok_bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with mock.patch.object(np, "polyfit", return_value=(0.0, 0.0), autospec=True):
        assert grid.regularize_beat_grid(ok_grid, piecewise_sections=False) is ok_grid

    # Extreme jitter causes span mask < 4 -> continue on early spans, break on final.
    jit_bt = np.cumsum(
        np.array([0.5, 0.1, 0.9, 0.2, 0.8, 0.5, 0.15, 0.85, 0.5, 0.2, 0.8])
    )
    jit_grid = beat_grid.BeatGrid(
        beat_times=jit_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert (
        grid.regularize_beat_grid(
            jit_grid, inlier_tol_sec=0.001, piecewise_sections=False, octave_aware=False
        )
        is jit_grid
    )

    # Early-span (< 4 inliers) continues outward and still aborts on final span.
    with mock.patch.object(np, "polyfit", return_value=(10.0, 0.0), autospec=True):
        assert (
            grid.regularize_beat_grid(
                ok_grid,
                inlier_tol_sec=0.001,
                piecewise_sections=False,
                octave_aware=False,
            )
            is ok_grid
        )

    # Octave-flickering global grid fails single-1x fit and succeeds via oct_fit (140-144).
    oct_bt = np.concatenate(
        [
            np.arange(0.0, 8.0, 0.5, dtype=np.float64),
            8.0 + np.arange(8, dtype=np.float64) * 0.25,
        ]
    )
    oct_grid = beat_grid.BeatGrid(
        beat_times=oct_bt,
        downbeat_times=oct_bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with mock.patch.object(
        lattice_fit,
        "fit_octave_aware_global_lattice",
        return_value=(0.25, 0.0),
        autospec=True,
    ):
        reg_oct = grid.regularize_beat_grid(
            oct_grid, inlier_tol_sec=0.005, min_inlier_fraction=0.95, octave_aware=True
        )
    assert np.isclose(reg_oct.bpm, 240.0, atol=0.5)

    # Half-and-half split with neither half clean returns raw grid (hits 186->171, 190).
    rng = np.random.default_rng(3)
    dirty_bt = np.sort(
        0.2 + np.arange(30, dtype=np.float64) * 0.5 + rng.uniform(-0.18, 0.18, size=30)
    )
    dirty_grid = beat_grid.BeatGrid(
        beat_times=dirty_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with (
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, dirty_bt.size)],
            autospec=True,
        ),
    ):
        assert (
            grid.regularize_beat_grid(
                dirty_grid, inlier_tol_sec=0.005, octave_aware=False
            )
            is dirty_grid
        )

    # Half-and-half split where piecewise_sections=False returns raw grid (166->192).
    assert (
        grid.regularize_beat_grid(
            dirty_grid,
            inlier_tol_sec=0.005,
            piecewise_sections=False,
            octave_aware=False,
        )
        is dirty_grid
    )

    # len(sections) <= 1 with bt.size >= 24 where SECOND half is clean hits 186->171.
    bt_one_half = np.concatenate(
        [
            0.2
            + np.cumsum(
                np.array(
                    [
                        0.5,
                        0.25,
                        0.85,
                        0.3,
                        0.75,
                        0.5,
                        0.2,
                        0.9,
                        0.4,
                        0.7,
                        0.3,
                        0.8,
                        0.5,
                        0.25,
                        0.8,
                        0.35,
                    ]
                )
            ),
            9.0 + np.arange(16, dtype=np.float64) * 0.5,
        ]
    )
    g_one_half = beat_grid.BeatGrid(
        beat_times=bt_one_half,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with (
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, bt_one_half.size)],
            autospec=True,
        ),
    ):
        reg_oh = grid.regularize_beat_grid(
            g_one_half,
            inlier_tol_sec=0.01,
            min_inlier_fraction=0.95,
            octave_aware=False,
        )
    assert reg_oh.n_beats >= 2

    # Integer-BPM lock rejected when drift > 0.015 (hits 456->465).
    drift_bt = 0.2 + np.arange(60, dtype=np.float64) * (60.0 / 120.02)
    drift_bt[-15:] += 0.025
    drift_grid = beat_grid.BeatGrid(
        beat_times=drift_bt,
        downbeat_times=drift_bt[::4],
        bpm=120.02,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_drift = grid.regularize_beat_grid(drift_grid, integer_bpm_tol=0.12)
    assert reg_drift.n_beats >= 50


def test_regularize_beat_grid_piecewise_octave_and_doubletime_branches() -> None:
    # 1. Multi-section with a 2x double-time (> 250 BPM) section folded to <= 250 BPM
    #    covering valid downbeats, invalid downbeats, and empty downbeats.
    sec1_300 = 0.1 + np.arange(60, dtype=np.float64) * 0.2  # 300 BPM -> folds to 150
    sec2_110 = (
        float(sec1_300[-1]) + 0.545 + np.arange(30, dtype=np.float64) * (60.0 / 110.0)
    )
    bt_dt = np.concatenate([sec1_300, sec2_110])

    for db in (
        np.concatenate([sec1_300[::4], sec2_110[::4]]),  # valid downbeats
        np.array([0.19, 1.39], dtype=np.float64),  # out-of-tol downbeats
        np.zeros(0, dtype=np.float64),  # empty downbeats
    ):
        g_dt = beat_grid.BeatGrid(
            beat_times=bt_dt,
            downbeat_times=db,
            bpm=beat_grid.robust_bpm_from_beats(bt_dt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_dt = grid.regularize_beat_grid(g_dt, octave_aware=True)
        assert reg_dt.n_beats > 20

    # 2. Force global octave refinement (407-414): global_accepted=True, inlier_frac < 0.95,
    #    mean(ibis <= 0.60 * ibi) >= 0.08, oct_fit returns 0.5 * ibi with better inlier frac.
    bt_sub = 0.1 + np.arange(20, dtype=np.float64) * 0.5
    bt_sub = np.sort(np.concatenate([bt_sub, [0.35, 0.85]]))  # 2 half-beats -> >= 0.08
    g_sub = beat_grid.BeatGrid(
        beat_times=bt_sub,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with mock.patch.object(
        lattice_fit,
        "fit_octave_aware_global_lattice",
        return_value=(0.25, 0.1),
        autospec=True,
    ):
        reg_sub = grid.regularize_beat_grid(g_sub, octave_aware=True)
    assert np.isclose(reg_sub.bpm, 240.0, atol=0.5)

    # 2b. Global octave refinement rejected when oct_mask <= inlier_fraction + 0.03.
    with mock.patch.object(
        lattice_fit,
        "fit_octave_aware_global_lattice",
        return_value=(0.25, 0.22),
        autospec=True,
    ):
        reg_sub_rej = grid.regularize_beat_grid(g_sub, octave_aware=True)
    assert np.isclose(reg_sub_rej.bpm, 120.0, atol=0.5)

    # 2c. Double-time folding when k_hi - k_lo < 1 keeps raw downbeats (line 342).
    with mock.patch.object(
        lattice_fit,
        "choose_musical_octave_and_phase",
        return_value=(50.0, 0.0),
        autospec=True,
    ):
        g_dt_k = beat_grid.BeatGrid(
            beat_times=bt_dt,
            downbeat_times=sec1_300[::4],
            bpm=beat_grid.robust_bpm_from_beats(bt_dt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_dt_k = grid.regularize_beat_grid(g_dt_k, octave_aware=True)
    assert reg_dt_k.n_beats > 20

    # 3. Piecewise section where sec_reg is sec_grid and sec_oct_fit succeeds
    #    (lines 233-280): 14 beats on 0.25s grid + 6 beats off-grid (+0.10s) =>
    #    0.70 fails sec_reg (< 0.75) while passing integer snap (>= 0.70)!
    sec_oct1 = np.sort(
        np.concatenate(
            [
                0.1 + np.arange(14, dtype=np.float64) * 0.25,
                0.2 + np.arange(6, dtype=np.float64) * 0.25,
            ]
        )
    )
    sec_oct2 = float(sec_oct1[-1]) + 0.35 + np.arange(24, dtype=np.float64) * 0.35
    bt_oct_ms = np.concatenate([sec_oct1, sec_oct2])
    for db_ms in (
        np.concatenate([sec_oct1[::4], sec_oct2[::4]]),
        np.array([0.19, 1.39], dtype=np.float64),
        np.zeros(0, dtype=np.float64),
    ):
        g_oct_ms = beat_grid.BeatGrid(
            beat_times=bt_oct_ms,
            downbeat_times=db_ms,
            bpm=160.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        with (
            mock.patch.object(
                lattice_fit,
                "fit_octave_aware_global_lattice",
                side_effect=[None, (60.0 / 240.02, 0.1), None],
                autospec=True,
            ),
            mock.patch.object(
                lattice_fit,
                "fit_outlier_trimmed_global_lattice",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                lattice_fit,
                "has_multiple_steady_tempos",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking.lattice,
                "segment_beats_by_tempo",
                return_value=[(0, sec_oct1.size), (sec_oct1.size, bt_oct_ms.size)],
                autospec=True,
            ),
        ):
            reg_oct_ms = grid.regularize_beat_grid(
                g_oct_ms, inlier_tol_sec=0.01, min_inlier_fraction=0.95
            )
        assert reg_oct_ms.n_beats >= 2

    # sec_oct_fit with k_hi - k_lo < 1 (line 280) and integer_bpm_tol == 0 (235->254).
    with (
        mock.patch.object(
            lattice_fit,
            "fit_octave_aware_global_lattice",
            side_effect=[None, (50.0, 0.1), None],
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "has_multiple_steady_tempos",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, sec_oct1.size), (sec_oct1.size, bt_oct_ms.size)],
            autospec=True,
        ),
    ):
        g_oct_k = beat_grid.BeatGrid(
            beat_times=bt_oct_ms,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=160.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_oct_k = grid.regularize_beat_grid(
            g_oct_k, inlier_tol_sec=0.01, min_inlier_fraction=0.95, integer_bpm_tol=0.0
        )
    assert reg_oct_k.n_beats >= 2

    # sec_oct_fit where integer_bpm_tol > 0 and round(s_bpm) close, but integer
    # inlier fraction < 0.70 (hits 244->254, skips integer snap).
    sec_oct1_far = sec_oct1.copy()
    sec_oct1_far[:10] += 0.03
    bt_oct_far = np.concatenate([sec_oct1_far, sec_oct2])
    g_oct_far = beat_grid.BeatGrid(
        beat_times=bt_oct_far,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=160.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with (
        mock.patch.object(
            lattice_fit,
            "fit_octave_aware_global_lattice",
            side_effect=[None, (60.0 / 240.04, 0.22), None],
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "has_multiple_steady_tempos",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, sec_oct1_far.size), (sec_oct1_far.size, bt_oct_far.size)],
            autospec=True,
        ),
    ):
        reg_oct_nosnap = grid.regularize_beat_grid(
            g_oct_far, inlier_tol_sec=0.01, min_inlier_fraction=0.95
        )
    assert reg_oct_nosnap.n_beats >= 2

    # 3b. Piecewise seam filtering leaves sb empty (hits 370->372).
    with (
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, 20), (19, 23)],
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "has_multiple_steady_tempos",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
    ):
        sec_seam_bt = np.concatenate(
            [0.1 + np.arange(20, dtype=np.float64) * 0.5, [9.61, 9.62, 9.63]]
        )
        g_seam = beat_grid.BeatGrid(
            beat_times=sec_seam_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        assert (
            grid.regularize_beat_grid(
                g_seam,
                inlier_tol_sec=0.005,
                min_inlier_fraction=0.99,
                octave_aware=False,
            ).n_beats
            >= 2
        )

    # 4. Piecewise section with sec_bt.size < 8 (line 353), sb.size < 2 (line 351),
    #    empty merged_db_parts (370->372), and merged_bt.size < 2 (line 381).
    sec_a = 0.1 + np.arange(20, dtype=np.float64) * 0.5
    sec_b = float(sec_a[-1]) + 0.35 + np.arange(20, dtype=np.float64) * 0.35
    bt_ab = np.concatenate([sec_a, sec_b])
    g_ab = beat_grid.BeatGrid(
        beat_times=bt_ab,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=140.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    with (
        mock.patch.object(
            beat_tracking.lattice,
            "segment_beats_by_tempo",
            return_value=[(0, 5), (5, 25), (25, bt_ab.size)],
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "has_multiple_steady_tempos",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            beat_grid,
            "clean_beat_times",
            return_value=np.array([0.0], dtype=np.float64),
            autospec=True,
        ),
    ):
        assert grid.regularize_beat_grid(g_ab, octave_aware=False) is g_ab

    # Empty sb after filtering sec_reg.beat_times (line 351).
    orig_build = beat_tracking.lattice.build_regularized_beat_grid
    calls = {"n": 0}

    def _empty_build(
        bg: beat_grid.BeatGrid, ibi: float, anc: float, **kw: object
    ) -> beat_grid.BeatGrid:
        calls["n"] += 1
        if calls["n"] == 1:
            return beat_grid.BeatGrid(
                beat_times=np.array([100.0, 100.5], dtype=np.float64),
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=120.0,
                tracker=bg.tracker,
            )
        return orig_build(bg, ibi, anc, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            beat_tracking.lattice,
            "build_regularized_beat_grid",
            side_effect=_empty_build,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "has_multiple_steady_tempos",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            lattice_fit,
            "fit_outlier_trimmed_global_lattice",
            return_value=None,
            autospec=True,
        ),
    ):
        reg_filt = grid.regularize_beat_grid(g_ab, octave_aware=False)
    assert reg_filt.n_beats >= 2


def test_estimate_beats_duration_error_no_regularize_and_snap(
    tmp_path: pathlib.Path,
) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"not valid audio")
    sample_bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
    sample_grid = beat_grid.BeatGrid(
        beat_times=sample_bt,
        downbeat_times=sample_bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )

    with (
        mock.patch.object(
            backends, "estimate_beats_librosa", return_value=sample_grid, autospec=True
        ),
        mock.patch.object(
            librosa, "get_duration", side_effect=OSError("bad header"), autospec=True
        ),
        mock.patch.object(
            beat_tracking,
            "snap_beats_to_onsets",
            return_value=sample_grid,
            autospec=True,
        ) as snap_mock,
    ):
        res = grid.estimate_beats(
            str(audio),
            tracker=beat_grid.TRACKER_LIBROSA,
            regularize_tempo=True,
            snap_to_onsets=True,
        )
        assert res.n_beats >= 2
        snap_mock.assert_called_once()

        res_noreg = grid.estimate_beats(
            str(audio),
            tracker=beat_grid.TRACKER_LIBROSA,
            regularize_tempo=False,
            snap_to_onsets=False,
        )
        assert res_noreg is sample_grid
