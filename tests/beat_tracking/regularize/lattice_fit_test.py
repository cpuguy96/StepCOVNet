from __future__ import annotations

from unittest import mock

import numpy as np

from stepcovnet.beat_tracking.regularize import lattice_fit


def test_harmonic_ibi_fraction_and_octave_choice() -> None:
    assert lattice_fit.harmonic_ibi_fraction(np.zeros(0), 0.5) == 0.0
    assert lattice_fit.harmonic_ibi_fraction(np.full(4, 0.5), 0.0) == 0.0

    ibis = np.full(16, 0.5, dtype=np.float64)
    assert lattice_fit.harmonic_ibi_fraction(ibis, 0.5) == 1.0
    beat_times = np.arange(0.0, 8.0, 0.5, dtype=np.float64)
    downbeats = beat_times[::4]
    ibi, anchor = lattice_fit.choose_musical_octave_and_phase(
        beat_times, downbeats, 0.5, 0.0
    )
    assert np.isclose(ibi, 0.5, atol=1e-2)
    assert np.isfinite(anchor)

    # Fold ultra-fast (< 0.24s) lattice with no inlier beats and empty downbeats.
    folded_ibi, folded_anchor = lattice_fit.choose_musical_octave_and_phase(
        np.array([10.09, 10.29], dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        0.2,
        0.0,
    )
    assert np.isclose(folded_ibi, 0.4)
    assert np.isfinite(folded_anchor)


def test_fit_octave_aware_global_lattice_edges() -> None:
    assert (
        lattice_fit.fit_octave_aware_global_lattice(np.arange(4.0), np.zeros(0)) is None
    )

    # Include >=25% <= 1e-4 IBIs to exercise candidate skip on percentile base.
    bt_tiny_gap = np.concatenate(
        [
            np.arange(7, dtype=np.float64) * 1e-5,
            0.5 + np.arange(14, dtype=np.float64) * 0.5,
        ]
    )
    res_gap = lattice_fit.fit_octave_aware_global_lattice(
        bt_tiny_gap, np.zeros(0, dtype=np.float64)
    )
    assert res_gap is None or res_gap[0] > 0.0

    # Sparse beats (> 2.5s apart) trigger local.size < 4 fallback.
    bt_sparse = np.arange(0.0, 30.0, 3.0, dtype=np.float64)
    assert (
        lattice_fit.fit_octave_aware_global_lattice(
            bt_sparse, np.zeros(0, dtype=np.float64)
        )
        is None
    )

    # Invalid polyfit slope rejects candidate cleanly.
    bt_ok = np.arange(0.0, 10.0, 0.5, dtype=np.float64)
    with mock.patch.object(np, "polyfit", return_value=(0.0, 0.0), autospec=True):
        assert (
            lattice_fit.fit_octave_aware_global_lattice(
                bt_ok, np.zeros(0, dtype=np.float64)
            )
            is None
        )

    # Requiring min_harmonic_fraction > 1.0 forces the harmonic guard rejection.
    assert (
        lattice_fit.fit_octave_aware_global_lattice(
            bt_ok, np.zeros(0, dtype=np.float64), min_harmonic_fraction=1.1
        )
        is None
    )


def test_has_multiple_steady_tempos_edges() -> None:
    bt_short = np.arange(6, dtype=np.float64) * 0.5
    assert not lattice_fit.has_multiple_steady_tempos(
        bt_short, [(0, 6)], octave_aware=False
    )
    bt_tiny = np.arange(16, dtype=np.float64) * 1e-5
    assert not lattice_fit.has_multiple_steady_tempos(
        bt_tiny, [(0, 16)], octave_aware=True
    )


def test_fit_outlier_trimmed_global_lattice_edges() -> None:
    # Too few beats.
    assert lattice_fit.fit_outlier_trimmed_global_lattice(np.arange(8.0)) is None

    # med_trim <= 1e-4.
    assert (
        lattice_fit.fit_outlier_trimmed_global_lattice(
            np.arange(16, dtype=np.float64) * 1e-5
        )
        is None
    )

    # Widely scattered IBIs so no 15% cluster holds 40%.
    scattered = np.cumsum(
        np.array([0.2, 0.35, 0.55, 0.85, 1.3, 2.0, 0.25, 0.45, 0.7, 1.1, 1.6, 2.5, 0.3])
    )
    assert lattice_fit.fit_outlier_trimmed_global_lattice(scattered) is None

    # Slow tempo (< 40 BPM) skips integer-BPM seed.
    bt_slow = np.arange(20, dtype=np.float64) * 2.0
    assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_slow) is not None

    # Fractional tempo far from integer (> 0.5% away) skips integer-BPM seed.
    bt_frac = np.arange(20, dtype=np.float64) * (60.0 / 60.4)
    assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_frac) is not None

    # Large gap flanking anchor index 9 (int(0.50 * 19)) skips that anchor (354).
    bt_gapped = np.concatenate(
        [
            np.arange(9, dtype=np.float64) * 0.5,
            np.array([10.0]),
            16.0 + np.arange(10, dtype=np.float64) * 0.5,
        ]
    )
    assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_gapped) is not None

    # Sparse beats (> 3.0s apart) trigger local.size < 4 fallback.
    bt_sparse = np.arange(16, dtype=np.float64) * 3.5
    assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_sparse) is not None

    # Span loop with < 2 unique k on early span (continue) and final span (break).
    bt_ok = np.arange(20, dtype=np.float64) * 0.5
    with mock.patch.object(np, "polyfit", return_value=(100.0, 0.0), autospec=True):
        assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_ok) is None

    # Non-finite / non-positive polyfit slope rejects candidate.
    with mock.patch.object(np, "polyfit", return_value=(0.0, 0.0), autospec=True):
        assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_ok) is None

    # Tiny inlier_tol_sec + large jitter causes mask rejection during span expansion.
    bt_jit = bt_ok + np.tile([0.0, 0.14, -0.14, 0.0], 5)
    assert (
        lattice_fit.fit_outlier_trimmed_global_lattice(bt_jit, inlier_tol_sec=0.001)
        is None
    )

    # med_err > 0.045 guard (1.0s grid with +-52ms stays inside 15% seed cluster
    # and loose_tol=0.077, then fails med_err <= 0.045).
    bt_med_err = np.arange(20, dtype=np.float64) * 1.0 + np.tile([0.052, -0.052], 10)
    assert (
        lattice_fit.fit_outlier_trimmed_global_lattice(bt_med_err, inlier_tol_sec=0.035)
        is None
    )

    # Phantom 2x sub-lattice guard: mock polyfit to return half-IBI slope on
    # single-octave beats (mean(ibis <= 1.35 * cur_ibi) == 0 < 0.10).
    with mock.patch.object(np, "polyfit", return_value=(0.25, 0.0), autospec=True):
        assert lattice_fit.fit_outlier_trimmed_global_lattice(bt_ok) is None


def test_stitch_piecewise_section_seam_edges() -> None:
    # Short sections (< 4 beats) return unchanged.
    p_short = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    c_short = np.array([2.0, 2.5, 3.0, 3.5], dtype=np.float64)
    op, oc = lattice_fit.stitch_piecewise_section_seam(p_short, c_short)
    np.testing.assert_array_equal(op, p_short)
    np.testing.assert_array_equal(oc, c_short)

    # Tiny IBI (<= 1e-4) returns unchanged.
    p_tiny = np.arange(5, dtype=np.float64) * 1e-5
    c_tiny = 1.0 + np.arange(5, dtype=np.float64) * 0.5
    op, oc = lattice_fit.stitch_piecewise_section_seam(p_tiny, c_tiny)
    np.testing.assert_array_equal(op, p_tiny)

    # No intersection within tol_sec returns unchanged.
    p = np.arange(10, dtype=np.float64) * 0.5
    c_far = 50.0 + np.arange(10, dtype=np.float64) * 0.3
    op, oc = lattice_fit.stitch_piecewise_section_seam(p, c_far, tol_sec=0.01)
    np.testing.assert_array_equal(op, p)
    np.testing.assert_array_equal(oc, c_far)

    # delta_prev > 0 (extend prev) with k_cur == 1 or > 1.
    p_ext = np.arange(10, dtype=np.float64) * 0.5  # ends at 4.5
    c_ext = 5.5 + 2 * 0.3 + np.arange(8, dtype=np.float64) * 0.3
    op_ext, oc_ext = lattice_fit.stitch_piecewise_section_seam(
        p_ext, c_ext, tol_sec=0.035, snap_tol_sec=0.015
    )
    assert op_ext.size >= p_ext.size
    assert oc_ext.size >= c_ext.size

    # delta_prev == 1, k_cur == 1, err > snap_tol_sec -> extend prev, keep cur.
    c_keep = (float(p_ext[-1]) + 0.5 + 0.3 + 0.025) + np.arange(
        8, dtype=np.float64
    ) * 0.3
    op_k, oc_k = lattice_fit.stitch_piecewise_section_seam(
        p_ext, c_keep, tol_sec=0.035, snap_tol_sec=0.015
    )
    assert op_k.size == p_ext.size + 1
    np.testing.assert_array_equal(oc_k, c_keep)

    # Wide tol_sec admits multiple (delta_prev, k_cur) pairs (hits score >= best[0]).
    c_multi = (float(p_ext[-1]) + 3 * 0.3 + 0.025) + np.arange(
        8, dtype=np.float64
    ) * 0.3
    op_m, oc_m = lattice_fit.stitch_piecewise_section_seam(
        p_ext, c_multi, tol_sec=0.09, snap_tol_sec=0.015
    )
    assert op_m.size >= p_ext.size and oc_m.size >= c_multi.size

    # Exact delta_prev == 0, k_cur == 3, err > snap_tol_sec -> linear fill inserted.
    c_fill = (float(p_ext[-1]) + 3 * 0.3 + 0.025) + np.arange(8, dtype=np.float64) * 0.3
    op_f, oc_f = lattice_fit.stitch_piecewise_section_seam(
        p_ext, c_fill, tol_sec=0.035, snap_tol_sec=0.015
    )
    assert op_f.size == p_ext.size
    assert oc_f.size == c_fill.size + 2
