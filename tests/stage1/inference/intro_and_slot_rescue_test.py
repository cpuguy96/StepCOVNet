from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.beat_tracking import beat_grid as bg_mod
from stepcovnet.stage1.inference import decoding, intro_and_slot_rescue, loaders


def _make_grid(
    n_beats: int, bpm: float = 120.0, start_sec: float = 0.0
) -> bg_mod.BeatGrid:
    ibi = 60.0 / float(bpm)
    bt = start_sec + np.arange(n_beats, dtype=np.float64) * ibi
    return bg_mod.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=float(bpm),
        tracker="oracle",
    )


def _make_rms_env(
    grid: bg_mod.BeatGrid,
    beat_db: np.ndarray,
    *,
    ref_rms: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Synthesize a clean per-beat RMS envelope at beat midpoints."""
    bt = grid.beat_times_with_end
    mids = 0.5 * (bt[:-1] + bt[1:])
    amp = ref_rms * np.power(10.0, np.asarray(beat_db, dtype=np.float64) / 20.0)
    return amp.astype(np.float64), mids.astype(np.float64), float(ref_rms)


def test_beat_peak_rel_db_edge_cases() -> None:
    """Cover zero-count, empty RMS, short BeatGrid, empty slice, and end<=b0 paths."""
    grid = _make_grid(4)
    rms_env = _make_rms_env(grid, np.array([0.0, -6.0, -20.0, -40.0]))
    assert intro_and_slot_rescue._beat_peak_rel_db(rms_env, grid, 2, 2).size == 0

    empty_rms = (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 1.0)
    np.testing.assert_allclose(
        intro_and_slot_rescue._beat_peak_rel_db(empty_rms, grid, 0, 2),
        [-80.0, -80.0],
    )

    # b0 past end of beat grid -> end <= b0 early return
    np.testing.assert_allclose(
        intro_and_slot_rescue._beat_peak_rel_db(rms_env, grid, 10, 12),
        [-80.0, -80.0],
    )

    # RMS samples outside the beat window -> hi <= lo gives peak=0.0
    far_rms = (np.array([1.0]), np.array([999.0]), 1.0)
    out = intro_and_slot_rescue._beat_peak_rel_db(far_rms, grid, 0, 1)
    assert float(out[0]) < -100.0

    # Negative/non-finite ref_rms, negative b0, and NaN/negative rms samples stay safe
    neg_ref = (np.array([1.0]), np.array([0.25]), -1.0)
    np.testing.assert_allclose(
        intro_and_slot_rescue._beat_peak_rel_db(neg_ref, grid, -2, 2),
        [-80.0, -80.0],
    )
    nan_rms = (np.array([np.nan, -0.5]), np.array([0.1, 0.2]), 1.0)
    out_nan = intro_and_slot_rescue._beat_peak_rel_db(nan_rms, grid, 0, 1)
    assert float(out_nan[0]) < -100.0


def test_fold_disallowed_slot_probs_rescues_swung_peak_and_rejects_ramps() -> None:
    """Fold swung local-peak disallowed slots while ignoring ramps and active neighbors."""
    allowed = loaders.SLOTS_16TH_24TH

    # Early-return guards: None allowed, non-2D, empty, invalid threshold/dist, full/empty allowed
    p1d = np.zeros((48,), dtype=np.float64)
    assert intro_and_slot_rescue.fold_disallowed_slot_probs(p1d, allowed) is p1d
    p_empty = np.zeros((0, 48), dtype=np.float64)
    assert intro_and_slot_rescue.fold_disallowed_slot_probs(p_empty, allowed) is p_empty
    p_base = np.zeros((4, 48), dtype=np.float64)
    assert intro_and_slot_rescue.fold_disallowed_slot_probs(p_base, None) is p_base
    assert (
        intro_and_slot_rescue.fold_disallowed_slot_probs(
            p_base, allowed, min_disallowed_prob=0.0
        )
        is p_base
    )
    assert (
        intro_and_slot_rescue.fold_disallowed_slot_probs(p_base, allowed, max_dist=0)
        is p_base
    )
    assert intro_and_slot_rescue.fold_disallowed_slot_probs(p_base, set()) is p_base
    assert (
        intro_and_slot_rescue.fold_disallowed_slot_probs(p_base, set(range(48)))
        is p_base
    )
    # Zero probs -> no modifications -> returns original object
    assert intro_and_slot_rescue.fold_disallowed_slot_probs(p_base, allowed) is p_base

    # Case 1: Swung vocal peak (like We Are Pop Candy): p[36]=0.26, p[38]=0.19, p[39]=0.54, p[40]=0.08
    # Both 38 (shoulder of peak 39) and 39 fold into stronger neighbor 36!
    p = np.zeros((7, 48), dtype=np.float64)
    p[0, 36] = 0.26
    p[0, 38] = 0.19
    p[0, 39] = 0.54
    p[0, 40] = 0.08

    # Case 2: Symmetric neighbors (p[36]=0.10, p[40]=0.10, p[39]=0.45) -> closer slot 40 wins (sc_r > sc_l)
    p[1, 36] = 0.10
    p[1, 39] = 0.45
    p[1, 40] = 0.10

    # Case 3: Equal score tie broken by smaller dr < dl (p[38] is dist 2 from 36 and 40,
    # while p[39] has dist 3 vs 1; pick p[36]=0.10*sqrt(3)-0.02 so sc_l == sc_r and dr < dl)
    p[2, 36] = (0.12 * np.sqrt(3.0)) - intro_and_slot_rescue.DEFAULT_FOLD_DIST_EPS
    p[2, 39] = 0.45
    p[2, 40] = 0.10

    # Case 4: Left-only neighbor (slot 42, within dist 2 of 40, no allowed slot > 42)
    p[3, 40] = 0.15
    p[3, 42] = 0.45

    # Case 5: Active left or right neighbor >= threshold -> strict rescue skips folding
    p[4, 36] = 0.60
    p[4, 39] = 0.45
    p[4, 40] = 0.05
    p[5, 36] = 0.10
    p[5, 39] = 0.45
    p[5, 40] = 0.60

    # Case 6: Monotonic ramp with no local peak inside disallowed gap -> ignored!
    p[6, :24] = np.linspace(0.05, 0.40, 24)
    p[6, 24] = 0.85

    # Also test disallowed slot > max_dist from any allowed slot (e.g. slot 46)
    p[3, 46] = 0.40

    folded = intro_and_slot_rescue.fold_disallowed_slot_probs(p, allowed, threshold=0.5)
    assert folded[0, 36] == pytest.approx(0.99, abs=1e-6)
    assert folded[0, 40] == pytest.approx(0.08, abs=1e-6)
    assert folded[1, 40] == pytest.approx(0.55, abs=1e-6)
    assert folded[2, 40] == pytest.approx(0.55, abs=1e-6)
    assert folded[3, 40] == pytest.approx(0.60, abs=1e-6)
    # Active neighbors left untouched
    assert folded[4, 36] == pytest.approx(0.60, abs=1e-6)
    assert folded[4, 40] == pytest.approx(0.05, abs=1e-6)
    assert folded[5, 36] == pytest.approx(0.10, abs=1e-6)
    assert folded[5, 40] == pytest.approx(0.60, abs=1e-6)
    # Monotonic ramp slot 16 untouched
    assert folded[6, 16] == pytest.approx(p[6, 16], abs=1e-6)

    # Right-only neighbor (allowed={4}, disallowed peak at slot 2)
    p_ro = np.zeros((2, 8), dtype=np.float64)
    p_ro[0, 2] = 0.45
    p_ro[0, 4] = 0.15
    # Flat peak at slot 0 == slot 1 == 0.45 where neither neighbor is strictly less -> skipped
    p_ro[1, 0] = 0.45
    p_ro[1, 1] = 0.45
    p_ro[1, 2] = 0.45
    p_ro[1, 3] = 0.45
    p_ro[1, 4] = 0.45
    f_ro = intro_and_slot_rescue.fold_disallowed_slot_probs(p_ro, {4}, threshold=0.5)
    assert f_ro[0, 4] == pytest.approx(0.60, abs=1e-6)
    assert f_ro[1, 4] == pytest.approx(0.45, abs=1e-6)


def test_bridge_mid_intro_gaps_bridges_audible_dropout_only() -> None:
    """Bridge bounded >=4-beat audible mid-intro gaps without touching quiet/weak gaps."""
    grid = _make_grid(24)
    rms_loud = _make_rms_env(grid, np.full((24,), -4.0))

    # Early-return guards: rms_env=None, b1<=b0, intro_thr<=thr, empty allowed_slots, <2 strict hits
    dp0 = np.zeros((24, 48), dtype=np.float64)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp0, dp0, grid, b0=0, b1=16, allowed_slots={0}, rms_env=None
    )
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp0, dp0, grid, b0=8, b1=8, allowed_slots={0}, rms_env=rms_loud
    )
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp0,
        dp0,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=rms_loud,
        intro_threshold=0.45,
    )
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp0, dp0, grid, b0=0, b1=16, allowed_slots=set(), rms_env=rms_loud
    )
    # Only 1 strict hit -> early return
    raw_1hit = np.zeros((24, 48), dtype=np.float64)
    raw_1hit[2, 0] = 0.80
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp0, raw_1hit, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert float(np.max(dp0)) == 0.0

    # Valid mid-intro gap: strict hits at beats 1, 2; audible 0.48 beats at 3..15; strong body at 16 (0.85)
    raw = np.zeros((24, 48), dtype=np.float64)
    raw[1, 0] = 0.80
    raw[2, 0] = 0.75
    raw[3:16, 0] = 0.48
    raw[16:20, 0] = 0.85
    dp = np.where(raw >= 0.65, raw, -1.0)
    dp[16:] = raw[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp, raw, grid, b0=0, b1=16, allowed_slots=None, rms_env=rms_loud
    )
    assert all(dp[bi, 0] >= 0.50 for bi in range(1, 16))

    # Quiet gap (<-14 dB) must NOT bridge
    db_quiet = np.full((24,), -4.0)
    db_quiet[7] = -25.0
    dp_q = np.where(raw >= 0.65, raw, -1.0)
    dp_q[16:] = raw[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_q,
        raw,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=_make_rms_env(grid, db_quiet),
    )
    assert dp_q[7, 0] == -1.0

    # Weak body wake (< 0.65) must NOT bridge gap into body, and 1-beat gap (<2) skipped
    raw_wb = np.zeros((24, 48), dtype=np.float64)
    raw_wb[1, 0] = 0.80
    raw_wb[3, 0] = 0.80  # gap of 1 beat (<2)
    raw_wb[4:16, 0] = 0.48
    raw_wb[16:20, 0] = 0.55  # < 0.65 body_min_prob
    dp_wb = np.where(raw_wb >= 0.65, raw_wb, -1.0)
    dp_wb[16:] = raw_wb[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_wb, raw_wb, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_wb[8, 0] == -1.0

    # Body wake == 0.67 (>= 0.65) bridges long gap into body (Triangle Girl's Heart Hard)
    raw_b67 = raw_wb.copy()
    raw_b67[16, 0] = 0.67
    dp_b67 = np.where(raw_b67 >= 0.65, raw_b67, -1.0)
    dp_b67[16:] = raw_b67[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_b67, raw_b67, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_b67[8, 0] >= 0.50

    # Song ending right at b1 (body_end == b1) AND anchor at b1-1 -> g_hi <= g_lo branch
    grid16 = _make_grid(16)
    rms16 = _make_rms_env(grid16, np.full((16,), -4.0))
    raw16 = np.zeros((16, 48), dtype=np.float64)
    raw16[1, 0] = 0.80
    raw16[10, 0] = 0.80
    raw16[2:10, 0] = 0.48
    dp16 = np.where(raw16 >= 0.65, raw16, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp16, raw16, grid16, b0=0, b1=16, allowed_slots={0}, rms_env=rms16
    )
    assert all(dp16[bi, 0] >= 0.50 for bi in range(2, 10))

    # Tail gap strictly inside [b0, b1) shorter than 4 beats (a_l=13, b1=16, a_r=18 -> 2 intro beats) is NOT bridged
    grid22 = _make_grid(22)
    rms22 = _make_rms_env(grid22, np.full((22,), -4.0))
    raw22 = np.zeros((22, 48), dtype=np.float64)
    raw22[2, 0] = 0.80
    raw22[13, 0] = 0.80
    raw22[14:16, 0] = 0.48
    raw22[18, 0] = 0.85
    dp22 = np.where(raw22 >= 0.65, raw22, -1.0)
    dp22[16:] = raw22[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp22, raw22, grid22, b0=0, b1=16, allowed_slots={0}, rms_env=rms22
    )
    assert dp22[14, 0] == -1.0 and dp22[15, 0] == -1.0


def test_rescue_periodic_prestart_beeps_two_faced_lovers_and_guards() -> None:
    """Rescue isolated step=2 and step=1 pre-start beeps while rejecting continuous intros."""
    grid = _make_grid(28)
    # Guards: rms_env=None, slot 0 disallowed, no active beat, active beat <= b0+4, not silent
    dp0 = np.zeros((28, 48), dtype=np.float64)
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp0, dp0, grid, b0=0, allowed_slots={0}, rms_env=None
    )
    rms_loud = _make_rms_env(grid, np.full((28,), -4.0))
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp0, dp0, grid, b0=0, allowed_slots={12}, rms_env=rms_loud
    )
    # No active note -> first_b is None
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp0, dp0, grid, b0=0, allowed_slots={0}, rms_env=rms_loud
    )
    # Active note at beat 2 (<= b0+4)
    dp_early = np.zeros((28, 48), dtype=np.float64)
    dp_early[2, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_early, dp_early, grid, b0=0, allowed_slots={0}, rms_env=rms_loud
    )
    # Active note at beat 18, but opening is NOT silent
    dp_ns = np.zeros((28, 48), dtype=np.float64)
    dp_ns[18, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_ns, dp_ns, grid, b0=0, allowed_slots={0}, rms_env=rms_loud
    )

    # Opening digital silence (beats 0..7 = -60 dB), music starts at beat 18
    # Case A: Two-Faced Lovers pattern: step=2 beeps at beats 8, 10, 12 (peak 0.50, inter-beats < 0.18)
    db_a = np.full((28,), -60.0)
    db_a[[8, 10, 12]] = -4.0
    db_a[18:] = -2.0
    raw_a = np.zeros((28, 48), dtype=np.float64)
    raw_a[8, 0] = 0.25
    raw_a[10, 0] = 0.35
    raw_a[12, 0] = 0.50
    raw_a[18:, 0] = 0.90
    dp_a = np.full((28, 48), -1.0, dtype=np.float64)
    dp_a[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_a, raw_a, grid, b0=0, allowed_slots={0}, rms_env=_make_rms_env(grid, db_a)
    )
    assert dp_a[8, 0] >= 0.50 and dp_a[10, 0] >= 0.50 and dp_a[12, 0] >= 0.50
    assert dp_a[9, 0] < 0.0 and dp_a[11, 0] < 0.0

    # Case B: < 3 candidates -> early return
    raw_short = raw_a.copy()
    raw_short[12, 0] = 0.05
    dp_short = np.full((28, 48), -1.0, dtype=np.float64)
    dp_short[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_short,
        raw_short,
        grid,
        b0=0,
        allowed_slots={0},
        rms_env=_make_rms_env(grid, db_a),
    )
    assert dp_short[8, 0] < 0.0

    # Case C: Peak below 0.45 -> rejected
    raw_weak = raw_a.copy()
    raw_weak[12, 0] = 0.35
    dp_weak = np.full((28, 48), -1.0, dtype=np.float64)
    dp_weak[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_weak,
        raw_weak,
        grid,
        b0=0,
        allowed_slots={0},
        rms_env=_make_rms_env(grid, db_a),
    )
    assert dp_weak[8, 0] < 0.0

    # Case D: step=1 isolated 3-beep count-in at beats 6, 7, 8 followed by quiet beat 9
    db_s1 = np.full((28,), -60.0)
    db_s1[[6, 7, 8]] = -3.0
    db_s1[18:] = -2.0
    raw_s1 = np.zeros((28, 48), dtype=np.float64)
    raw_s1[6, 0] = 0.30
    raw_s1[7, 0] = 0.40
    raw_s1[8, 0] = 0.52
    raw_s1[18:, 0] = 0.90
    dp_s1 = np.full((28, 48), -1.0, dtype=np.float64)
    dp_s1[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_s1, raw_s1, grid, b0=0, allowed_slots={0}, rms_env=_make_rms_env(grid, db_s1)
    )
    assert dp_s1[6, 0] >= 0.50 and dp_s1[7, 0] >= 0.50 and dp_s1[8, 0] >= 0.50

    # Case E: Continuous loud suppressed intro (beats 8..19) has NO quiet tail -> rejected!
    db_cont = np.full((28,), -60.0)
    db_cont[8:] = -2.0
    raw_cont = np.zeros((28, 48), dtype=np.float64)
    raw_cont[8:20, 0] = 0.58
    raw_cont[20:, 0] = 0.90
    dp_cont = np.full((28, 48), -1.0, dtype=np.float64)
    dp_cont[20:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_cont,
        raw_cont,
        grid,
        b0=0,
        allowed_slots={0},
        rms_env=_make_rms_env(grid, db_cont),
    )
    assert dp_cont[8, 0] < 0.0

    # Case F: Tail beat active (>= 0.18) immediately after 3-beep run -> rejected!
    raw_tail = raw_a.copy()
    raw_tail[13, 0] = 0.25
    dp_tail = np.full((28, 48), -1.0, dtype=np.float64)
    dp_tail[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_tail,
        raw_tail,
        grid,
        b0=0,
        allowed_slots={0},
        rms_env=_make_rms_env(grid, db_a),
    )
    assert dp_tail[8, 0] < 0.0

    # Case G: Non-isolated step=2 (inter-beat 9 has max_p >= 0.18) -> rejected!
    raw_ni = raw_a.copy()
    raw_ni[9, 0] = 0.19
    dp_ni = np.full((28, 48), -1.0, dtype=np.float64)
    dp_ni[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_ni, raw_ni, grid, b0=0, allowed_slots={0}, rms_env=_make_rms_env(grid, db_a)
    )
    assert dp_ni[8, 0] < 0.0


def test_decode_probs_with_fallback_integrates_fold_bridge_and_beep_rescue() -> None:
    """End-to-end decode_probs_with_fallback exercises folding, gap bridge, and beep rescue."""
    grid = _make_grid(28)
    db = np.full((28,), -60.0)
    db[[6, 8, 10]] = -3.0
    db[16:] = -2.0
    rms_env = _make_rms_env(grid, db)
    probs = np.zeros((28, 48), dtype=np.float32)
    probs[6, 0] = 0.28
    probs[8, 0] = 0.34
    probs[10, 0] = 0.52
    probs[18, 0] = 0.90
    # Swung vocal note at beat 20: p[36]=0.26, p[39]=0.54
    probs[20, 36] = 0.26
    probs[20, 39] = 0.54
    times = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots=loaders.SLOTS_16TH_24TH,
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=10,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=0.65,
        rms_env=rms_env,
    )
    # 3 rescued beeps (beats 6, 8, 10) + beat 18 + folded swung note at beat 20.75
    expected = np.array(
        [
            float(grid.beat_times[6]),
            float(grid.beat_times[8]),
            float(grid.beat_times[10]),
            float(grid.beat_times[18]),
            float(grid.beat_times[20]) + 0.75 * 0.5,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(times, expected, atol=1e-6)

    # Non-dyadic float32 threshold (0.505 rounds down to 0.504999995 in float32):
    # nextafter floor ensures rescued beeps & bridged intro survive decode >= 0.505.
    times_505 = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.505,
        allowed_slots=loaders.SLOTS_16TH_24TH,
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=10,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=0.65,
        rms_env=rms_env,
    )
    np.testing.assert_allclose(times_505, expected, atol=1e-6)


def test_threshold_floor_for_dtype_handles_float32_float64_and_non_float() -> None:
    """Cover float32 round-down nextafter, exact float32/float64, and non-float dtype."""
    f32_505 = intro_and_slot_rescue._threshold_floor_for_dtype(
        0.505, np.dtype(np.float32)
    )
    assert float(np.float32(f32_505)) >= 0.505
    assert (
        intro_and_slot_rescue._threshold_floor_for_dtype(0.5, np.dtype(np.float32))
        == 0.5
    )
    assert (
        intro_and_slot_rescue._threshold_floor_for_dtype(0.505, np.dtype(np.float64))
        == 0.505
    )
    assert (
        intro_and_slot_rescue._threshold_floor_for_dtype(0.505, np.dtype(np.int32))
        == 0.505
    )


def test_audit_hardening_valley_boundary_nonfinite_disallowed_and_bounds() -> None:
    """Verify Blind Pro audit fixes: valley, beat boundary, NaN/inf, disallowed slots, bounds."""
    allowed = loaders.SLOTS_16TH_24TH

    # 1. Strict local valley between two distinct peaks must NOT fold; dtype preserved
    p_val = np.zeros((3, 48), dtype=np.float32)
    p_val[0, 36] = 0.10
    p_val[0, 37] = 0.30
    p_val[0, 38] = 0.10  # strict local valley between 37 and 39 -> must NOT fold!
    p_val[0, 39] = 0.40
    p_val[0, 40] = 0.10
    # 2. Beat-boundary late disallowed peak before active next downbeat must NOT fold back
    p_val[1, 40] = 0.15
    p_val[1, 44] = 0.45  # dist 4 from 40 AND dist 4 from next-beat slot 0
    p_val[2, 0] = 0.90  # active next downbeat -> blocks backward fold of beat 1 slot 44
    # 3. Non-finite values: NaN in another slot must not break beat; +inf disallowed must not become 1.0
    p_val[2, 10] = np.nan
    p_val[2, 36] = np.nan
    p_val[2, 39] = np.inf
    p_val[2, 40] = 0.05
    p_val[2, 24] = np.nan  # NaN target still safely accumulates finite peak at 25
    p_val[2, 25] = 0.45

    folded = intro_and_slot_rescue.fold_disallowed_slot_probs(
        p_val, allowed, threshold=0.5
    )
    assert folded.dtype == np.float32
    # Slot 36 gets only slot 37 (0.30) -> 0.40, NOT valley 38 (which would make 0.50)
    assert folded[0, 36] == pytest.approx(0.40, abs=1e-5)
    assert folded[0, 40] == pytest.approx(0.50, abs=1e-5)
    # Beat 1 slot 40 untouched because next downbeat beat 2 slot 0 >= 0.5
    assert folded[1, 40] == pytest.approx(0.15, abs=1e-5)
    # +inf disallowed slot 39 skipped (slot 40 untouched); NaN target 24 safely replaced with 0.45
    assert folded[2, 40] == pytest.approx(0.05, abs=1e-5)
    assert folded[2, 24] == pytest.approx(0.45, abs=1e-5)

    # 4. bridge_mid_intro_gaps must NEVER promote disallowed slots and clamps out-of-range b0/b1
    grid = _make_grid(20)
    rms_loud = _make_rms_env(grid, np.full((20,), -4.0))
    raw_g = np.zeros((20, 48), dtype=np.float64)
    raw_g[1, 0] = 0.80
    raw_g[2, 0] = 0.75
    raw_g[3:12, 0] = 0.48
    raw_g[3:12, 3] = 0.49  # disallowed slot -> must stay -1.0 in decode_probs!
    raw_g[12:16, 0] = 0.85
    dp_g = np.where(raw_g >= 0.65, raw_g, -1.0)
    dp_g[12:] = raw_g[12:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_g, raw_g, grid, b0=-5, b1=12, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_g[5, 0] >= 0.50
    assert dp_g[5, 3] == -1.0
    # Out-of-range b0 >= n_beats returns cleanly without IndexError
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_g, raw_g, grid, b0=30, b1=40, allowed_slots={0}, rms_env=rms_loud
    )
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_g, raw_g, grid, b0=30, allowed_slots={0}, rms_env=rms_loud
    )
    # Negative b0 + NaN decode_probs value in rescued beep slot handled safely
    grid_b = _make_grid(24)
    db_b = np.full((24,), -60.0)
    db_b[[6, 8, 10]] = -3.0
    db_b[16:] = -2.0
    raw_b = np.zeros((24, 48), dtype=np.float64)
    raw_b[6, 0] = 0.30
    raw_b[8, 0] = 0.35
    raw_b[10, 0] = 0.52
    raw_b[18:, 0] = 0.90
    dp_b = np.full((24, 48), -1.0, dtype=np.float64)
    dp_b[6, 0] = np.nan
    dp_b[18:, 0] = 0.90
    intro_and_slot_rescue.rescue_periodic_prestart_beeps(
        dp_b,
        raw_b,
        grid_b,
        b0=-2,
        allowed_slots={0},
        rms_env=_make_rms_env(grid_b, db_b),
    )
    assert dp_b[6, 0] >= 0.50 and dp_b[8, 0] >= 0.50 and dp_b[10, 0] >= 0.50


def test_track_a_short_gap_leading_edge_and_sibling_intro_rescue() -> None:
    """Cover short 2-3 beat gaps, leading-edge rescues, and sibling-difficulty coupling."""
    grid = _make_grid(24)
    rms_loud = _make_rms_env(grid, np.full((24,), -3.0))

    # 1. count_active_intro_beats: empty/invalid range, out-of-range times, dedup same beat
    assert (
        intro_and_slot_rescue.count_active_intro_beats(np.array([]), grid, b0=0, b1=16)
        == 0
    )
    assert (
        intro_and_slot_rescue.count_active_intro_beats(
            np.array([10.0]), grid, b0=0, b1=4
        )
        == 0
    )
    # Beats 0, 0 (same beat twice), and 2 -> 2 unique beats
    assert (
        intro_and_slot_rescue.count_active_intro_beats(
            np.array([0.0, 0.125, 1.0]), grid, b0=0, b1=16
        )
        == 2
    )

    # 2. Short 3-beat loud gap (Triangle Girl's Heart Challenge: 0.60..0.64 @ -3 dB)
    raw_sg = np.zeros((24, 48), dtype=np.float64)
    raw_sg[0, 0] = 0.80
    raw_sg[1:4, 0] = 0.61
    raw_sg[4, 0] = 0.80
    dp_sg = np.where(raw_sg >= 0.65, raw_sg, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sg, raw_sg, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert all(dp_sg[bi, 0] >= 0.50 for bi in (1, 2, 3))

    # Quiet short gap (-10 dB < -6 dB) is NOT bridged
    rms_mid = _make_rms_env(grid, np.full((24,), -10.0))
    dp_sg_q = np.where(raw_sg >= 0.65, raw_sg, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sg_q, raw_sg, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_mid
    )
    assert dp_sg_q[2, 0] == -1.0

    # 3. 1-2 beat loud leading edge (Harvest Challenge: beat 0=0.62, beat 1=0.61, strict at 2, 3)
    raw_le = np.zeros((24, 48), dtype=np.float64)
    raw_le[0, 0] = 0.62
    raw_le[1, 0] = 0.61
    raw_le[2, 0] = 0.80
    raw_le[3, 0] = 0.80
    dp_le = np.where(raw_le >= 0.65, raw_le, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_le, raw_le, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_le[0, 0] >= 0.50 and dp_le[1, 0] >= 0.50
    # Weak leading edge (<0.60) is NOT rescued
    raw_le_w = raw_le.copy()
    raw_le_w[0, 0] = 0.55
    dp_le_w = np.where(raw_le_w >= 0.65, raw_le_w, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_le_w, raw_le_w, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_le_w[0, 0] == -1.0

    # 4. Multi-strict (>=4 strict hits) loud leading beats (Mille Feuille: strict at 6..10)
    raw_ml = np.zeros((24, 48), dtype=np.float64)
    raw_ml[0, 0] = 0.60  # rescued (>=0.58 @ -3 dB)
    raw_ml[1, 0] = 0.30  # stays suppressed
    raw_ml[4, 0] = 0.63  # rescued
    raw_ml[6:11, 0] = 0.75  # 5 strict hits (>=4)
    dp_ml = np.where(raw_ml >= 0.65, raw_ml, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_ml, raw_ml, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_ml[0, 0] >= 0.50 and dp_ml[4, 0] >= 0.50 and dp_ml[1, 0] == -1.0
    # Fewer than 4 strict hits with lead_len > 2 -> NOT rescued
    raw_ml_few = np.zeros((24, 48), dtype=np.float64)
    raw_ml_few[0, 0] = 0.60
    raw_ml_few[6:9, 0] = 0.75  # only 3 strict hits
    dp_ml_few = np.where(raw_ml_few >= 0.65, raw_ml_few, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_ml_few, raw_ml_few, grid, b0=0, b1=16, allowed_slots={0}, rms_env=rms_loud
    )
    assert dp_ml_few[0, 0] == -1.0

    # 5. Cross-difficulty sibling_intro_active rescue (Harvest Hard / Ievan Polkka Hard)
    raw_sib = np.zeros((24, 48), dtype=np.float64)
    raw_sib[0, 0] = 0.72  # only 1 strict hit (<2)
    raw_sib[1:16, 0] = 0.45  # mean >= 0.38, >= 0.40 floor
    raw_sib[16, 0] = 0.85  # body_max >= 0.65
    dp_sib_off = np.where(raw_sib >= 0.65, raw_sib, -1.0)
    dp_sib_off[16:] = raw_sib[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sib_off,
        raw_sib,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=rms_loud,
        sibling_intro_active=False,
    )
    assert dp_sib_off[5, 0] == -1.0

    dp_sib_on = np.where(raw_sib >= 0.65, raw_sib, -1.0)
    dp_sib_on[16:] = raw_sib[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sib_on,
        raw_sib,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=rms_loud,
        sibling_intro_active=True,
    )
    assert all(dp_sib_on[bi, 0] >= 0.50 for bi in range(16))

    # Quiet intro (-12 dB < -8 dB) rejected even when sibling_intro_active=True
    rms_q12 = _make_rms_env(grid, np.full((24,), -12.0))
    dp_sib_q = np.where(raw_sib >= 0.65, raw_sib, -1.0)
    dp_sib_q[16:] = raw_sib[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sib_q,
        raw_sib,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=rms_q12,
        sibling_intro_active=True,
    )
    assert dp_sib_q[5, 0] == -1.0

    # Leading digital silence (leading_silent_beats=4) does not suppress sibling rescue
    # on loud post-silence intro beats 4..19, and -0.02s lower tol counts as beat 0.
    assert (
        intro_and_slot_rescue.count_active_intro_beats(
            np.array([float(grid.beat_times[4]) - 0.015], dtype=np.float64),
            grid,
            b0=4,
            b1=16,
        )
        == 1
    )
    db_sil4 = np.full((24,), -3.0)
    db_sil4[:4] = -60.0
    rms_sil4 = _make_rms_env(grid, db_sil4)
    raw_sil4 = np.zeros((24, 48), dtype=np.float64)
    raw_sil4[4:16, 0] = 0.48
    raw_sil4[16:, 0] = 0.90
    dp_sil4 = np.where(raw_sil4 >= 0.65, raw_sil4, -1.0)
    dp_sil4[16:] = raw_sil4[16:]
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_sil4,
        raw_sil4,
        grid,
        b0=0,
        b1=16,
        allowed_slots={0},
        rms_env=rms_sil4,
        sibling_intro_active=True,
        leading_silent_beats=4,
    )
    assert dp_sil4[0, 0] == -1.0
    assert all(dp_sil4[bi, 0] >= 0.50 for bi in range(4, 16))
