from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import beat_grid as bg_mod
from stepcovnet.stage1.inference import (
    decoding,
    intro_and_slot_rescue,
    loaders,
    slot_continuity,
)


def _make_grid(n_beats: int, bpm: float = 174.0) -> bg_mod.BeatGrid:
    ibi = 60.0 / float(bpm)
    bt = np.arange(n_beats, dtype=np.float64) * ibi
    return bg_mod.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=float(bpm),
        tracker="oracle",
    )


def test_fill_isolated_16th_stream_holes_edge_cases_and_symmetry() -> None:
    """Cover early returns, allowed-slot gates, non-cascading fills, and float32 floors."""
    al_16 = loaders.SLOTS_16TH_24TH

    # Early returns: non-2D, empty, wrong slot count, bad floor, missing 16th slot
    p1d = np.zeros((48,), dtype=np.float32)
    assert slot_continuity.fill_isolated_16th_stream_holes(p1d, al_16) is p1d
    p_empty = np.zeros((0, 48), dtype=np.float32)
    assert slot_continuity.fill_isolated_16th_stream_holes(p_empty, al_16) is p_empty
    p_bad_w = np.zeros((2, 24), dtype=np.float32)
    assert slot_continuity.fill_isolated_16th_stream_holes(p_bad_w, al_16) is p_bad_w
    p_ok = np.zeros((3, 48), dtype=np.float32)
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(p_ok, al_16, min_prob=0.0)
        is p_ok
    )
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(
            p_ok, al_16, threshold=0.5, min_prob=0.5
        )
        is p_ok
    )
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(p_ok, {0, 24}) is p_ok
    )  # 12/36 disallowed
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(p_ok, None) is p_ok
    )  # no qualifying holes

    # Integer and exact-dyadic float32 paths via shared threshold_floor_for_dtype
    assert (
        intro_and_slot_rescue.threshold_floor_for_dtype(0.505, np.dtype(np.int32))
        == 0.505
    )
    assert (
        intro_and_slot_rescue.threshold_floor_for_dtype(0.5, np.dtype(np.float32))
        == 0.5
    )
    # start_beat >= n_beats early return
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(p_ok, al_16, start_beat=10)
        is p_ok
    )

    # Active 16th stream across beats 0..3 with:
    # - beat 1 slot 12 hole (0.46) surrounded by prev_36, same_36, prev_12 -> FILLED
    # - beat 2 slot 36 hole (0.47) surrounded by same_12, next_0+next_12, next_36 -> FILLED
    # - beat 0 slot 12 (0.46) has only 1 active neighbor (same_36) -> NOT filled
    # - beat 3 slot 12 is NaN -> NOT filled
    probs = np.zeros((4, 48), dtype=np.float32)
    for b in range(4):
        probs[b, 0] = 0.95
        probs[b, 24] = 0.90
    probs[0, 12] = 0.46
    probs[0, 36] = 0.80
    probs[1, 12] = 0.46  # only 2 neighbors: prev_36(0.80) + same_36(0.75) -> fill!
    probs[1, 36] = 0.75
    probs[2, 12] = 0.70
    probs[2, 36] = (
        0.47  # 3 neighbors: same_12 + next_0&next_12(NaN->0) + next_36(0.8) -> 2 -> fill!
    )
    probs[3, 12] = np.nan
    probs[3, 36] = 0.80

    filled = slot_continuity.fill_isolated_16th_stream_holes(
        probs, al_16, threshold=0.505, min_prob=0.45
    )
    assert filled is not probs
    assert filled.dtype == np.float32
    assert float(filled[0, 12]) < 0.505  # only 1 neighbor -> untouched
    assert float(filled[1, 12]) >= 0.505
    assert float(filled[2, 36]) >= 0.505
    assert np.isnan(filled[3, 12])

    # Non-cascading check: two consecutive holes in same beat (12 and 36 both 0.46)
    # with prev_36 active and next_12 active -> each has only 1 neighbor, neither fills
    p_double = np.zeros((3, 48), dtype=np.float32)
    p_double[:, [0, 24]] = 0.95
    p_double[0, 36] = 0.80
    p_double[1, 12] = 0.46
    p_double[1, 36] = 0.46
    p_double[2, 12] = 0.80
    assert (
        slot_continuity.fill_isolated_16th_stream_holes(
            p_double, al_16, threshold=0.505, min_prob=0.45
        )
        is p_double
    )

    # Single-column-only fill paths (only fill_12 true; only fill_36 true)
    p_only12 = probs[:2].copy()
    f_only12 = slot_continuity.fill_isolated_16th_stream_holes(
        p_only12, al_16, threshold=0.505, min_prob=0.45
    )
    assert float(f_only12[1, 12]) >= 0.505

    p_only36 = probs[2:].copy()
    f_only36 = slot_continuity.fill_isolated_16th_stream_holes(
        p_only36, al_16, threshold=0.505, min_prob=0.45
    )
    assert float(f_only36[0, 36]) >= 0.505

    # start_beat suppresses hole fills strictly prior to start_beat while keeping body fills
    f_body = slot_continuity.fill_isolated_16th_stream_holes(
        probs, al_16, threshold=0.505, min_prob=0.45, start_beat=2
    )
    assert float(f_body[1, 12]) < 0.505
    assert float(f_body[2, 36]) >= 0.505


def test_suppress_isolated_triplet_8th_collisions_all_branches() -> None:
    """Suppress isolated fast (<65ms) mixed triplet+8th glitches while keeping real triplets."""
    fast_grid = _make_grid(6, bpm=174.0)  # 8/48 beat = 57.5 ms < 65 ms
    slow_grid = _make_grid(6, bpm=120.0)  # 8/48 beat = 83.3 ms >= 65 ms

    # Early returns: cap<=0, dt<=0, wrong ndim/shape, short grid, no candidates
    empty_m = np.zeros((0, 48), dtype=bool)
    p_empty = np.zeros((0, 48), dtype=np.float64)
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            empty_m, p_empty, fast_grid
        )
        is empty_m
    )
    m_base = np.zeros((6, 48), dtype=bool)
    p_base = np.zeros((6, 48), dtype=np.float64)
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_base, p_base, fast_grid, prob_cap=0.0
        )
        is m_base
    )
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_base, p_base, fast_grid, max_dt_sec=0.0
        )
        is m_base
    )
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_base, p_base, fast_grid
        )
        is m_base
    )
    # Shape mismatch between probs and active_mask returns active_mask safely
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_base, np.zeros((2, 48), dtype=np.float64), fast_grid
        )
        is m_base
    )
    short_grid = type("_ShortGrid", (), {"beat_times_with_end": np.array([0.0])})()
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_base,
            p_base,
            short_grid,  # type: ignore[arg-type]
        )
        is m_base
    )

    # Case 1: Isolated fast glitch at beat 2 (Cinderella Hard b=305: 16=0.63, 24=0.51, 32=0.52)
    # Pair (16, 24) suppresses 24 (0.51 < 0.63 and < 0.65); then (24, 32) sees 24 already False!
    m1 = np.zeros((6, 48), dtype=bool)
    p1 = np.zeros((6, 48), dtype=np.float64)
    m1[:, [0, 24]] = True
    p1[:, [0, 24]] = 0.90
    m1[2, [16, 24, 32]] = True
    p1[2, 16] = 0.63
    p1[2, 24] = 0.51
    p1[2, 32] = 0.52
    out1 = slot_continuity.suppress_isolated_triplet_8th_collisions(
        m1, p1, fast_grid, prob_cap=0.65
    )
    assert out1 is not m1
    assert out1[2, 16] and not out1[2, 24] and out1[2, 32]

    # Case 2: Slow BPM (120 BPM -> 83.3 ms >= 65 ms) stays untouched
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m1, p1, slow_grid, prob_cap=0.65
        )
        is m1
    )

    # Case 3: Genuine multi-beat triplet phrase (neighbor beat 1 or 3 has triplet) stays untouched
    m_prev = m1.copy()
    m_prev[1, 16] = True
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_prev, p1, fast_grid, prob_cap=0.65
        )
        is m_prev
    )
    m_next = m1.copy()
    m_next[3, 32] = True
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_next, p1, fast_grid, prob_cap=0.65
        )
        is m_next
    )

    # Case 4: Both slots >= prob_cap -> neither suppressed; weaker slot is left slot (16 < 24);
    # and NaN probability treated as 0.0 -> suppressed; and b_i + 1 >= bt.size skipped
    m4 = np.zeros((6, 48), dtype=bool)
    p4 = np.zeros((6, 48), dtype=np.float64)
    m4[0, [16, 24]] = True
    p4[0, 16] = 0.80
    p4[0, 24] = 0.82  # both >= 0.65 -> kept
    m4[2, [16, 24]] = True
    p4[2, 16] = 0.55
    p4[2, 24] = 0.90  # left weaker (16 < 24) -> 16 suppressed
    m4[4, [24, 32]] = True
    p4[4, 24] = 0.85
    p4[4, 32] = np.nan  # NaN -> 0.0 < cap -> 32 suppressed
    out4 = slot_continuity.suppress_isolated_triplet_8th_collisions(
        m4, p4, fast_grid, prob_cap=0.65
    )
    assert out4[0, 16] and out4[0, 24]
    assert not out4[2, 16] and out4[2, 24]
    assert out4[4, 24] and not out4[4, 32]

    # Case 5: Exact probability tie breaks symmetrically by dropping the triplet slot
    # (16 on (16, 24) and 32 on (24, 32)) rather than the 8th-note center (24).
    m_tie = np.zeros((6, 48), dtype=bool)
    p_tie = np.zeros((6, 48), dtype=np.float64)
    m_tie[1, [16, 24]] = True
    p_tie[1, [16, 24]] = 0.55
    m_tie[4, [24, 32]] = True
    p_tie[4, [24, 32]] = 0.55
    out_tie = slot_continuity.suppress_isolated_triplet_8th_collisions(
        m_tie, p_tie, fast_grid, prob_cap=0.65
    )
    assert not out_tie[1, 16] and out_tie[1, 24]
    assert out_tie[4, 24] and not out_tie[4, 32]

    # Beat beyond grid length (b_i + 1 >= bt.size) is safely skipped
    tiny_grid = _make_grid(2, bpm=174.0)
    m_oob = np.zeros((4, 48), dtype=bool)
    p_oob = np.zeros((4, 48), dtype=np.float64)
    m_oob[3, [16, 24]] = True
    p_oob[3, 16] = 0.51
    p_oob[3, 24] = 0.90
    assert (
        slot_continuity.suppress_isolated_triplet_8th_collisions(
            m_oob, p_oob, tiny_grid, prob_cap=0.65
        )
        is m_oob
    )


def test_bridge_mid_intro_gaps_opening_beat_downbeat_rescue() -> None:
    """Verify Harvest Challenge & Magnet Hard opening-beat downbeat rescue paths."""
    grid = _make_grid(24, bpm=145.0)
    bt = grid.beat_times_with_end
    mids = 0.5 * (bt[:-1] + bt[1:])
    amp_loud = np.power(10.0, np.full((24,), -4.5) / 20.0)
    rms_loud = (amp_loud, mids, 1.0)
    allowed = loaders.SLOTS_16TH_24TH

    # Harvest Challenge shape: bi=0 has s0=0.568 (>=thr 0.505) and s32=0.646 (>=0.60, <0.65),
    # strict_hits start at bi=1 -> loud leading-edge rescue restores BOTH s0 and s32.
    raw_harv = np.zeros((24, 48), dtype=np.float64)
    raw_harv[0, 0] = 0.568
    raw_harv[0, 32] = 0.646
    raw_harv[1:4, 0] = 0.85
    dp_harv = np.where(raw_harv >= 0.65, raw_harv, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_harv,
        raw_harv,
        grid,
        b0=0,
        b1=16,
        allowed_slots=allowed,
        rms_env=rms_loud,
        threshold=0.505,
        intro_threshold=0.65,
    )
    assert dp_harv[0, 0] >= 0.505 and dp_harv[0, 32] >= 0.505

    # Magnet Hard shape: bi=0 has strict hit at s36=0.716 (>=0.65) while s0=0.631, s12=0.539,
    # s24=0.517 (>=0.505, <0.65) on an audible beat (-6.2 dB >= -10 dB) -> earlier slots rescued!
    amp_mag = np.power(10.0, np.full((24,), -6.2) / 20.0)
    rms_mag = (amp_mag, mids, 1.0)
    raw_mag = np.zeros((24, 48), dtype=np.float64)
    raw_mag[0, 0] = 0.631
    raw_mag[0, 12] = 0.539
    raw_mag[0, 24] = 0.517
    raw_mag[0, 36] = 0.716
    raw_mag[1, 0] = 0.85
    dp_mag = np.where(raw_mag >= 0.65, raw_mag, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_mag,
        raw_mag,
        grid,
        b0=0,
        b1=16,
        allowed_slots=allowed,
        rms_env=rms_mag,
        threshold=0.505,
        intro_threshold=0.65,
    )
    assert all(dp_mag[0, s] >= 0.505 for s in (0, 12, 24, 36))

    # Quiet opening beat (-15 dB < -10 dB) does NOT rescue earlier slots on strict hit
    amp_quiet = np.power(10.0, np.full((24,), -15.0) / 20.0)
    rms_quiet = (amp_quiet, mids, 1.0)
    dp_q = np.where(raw_mag >= 0.65, raw_mag, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_q,
        raw_mag,
        grid,
        b0=0,
        b1=16,
        allowed_slots=allowed,
        rms_env=rms_quiet,
        threshold=0.505,
        intro_threshold=0.65,
    )
    assert dp_q[0, 0] == -1.0 and dp_q[0, 36] >= 0.65

    # Single-strict-hit (<2) path also rescues opening beat downbeat when audible
    raw_one = np.zeros((24, 48), dtype=np.float64)
    raw_one[0, 0] = 0.60
    raw_one[0, 24] = 0.72
    dp_one = np.where(raw_one >= 0.65, raw_one, -1.0)
    intro_and_slot_rescue.bridge_mid_intro_gaps(
        dp_one,
        raw_one,
        grid,
        b0=0,
        b1=16,
        allowed_slots=allowed,
        rms_env=rms_mag,
        threshold=0.505,
        intro_threshold=0.65,
    )
    assert dp_one[0, 0] >= 0.505 and dp_one[0, 24] >= 0.65

    # End-to-end via decode_probs_with_fallback exercises both slot_continuity hooks
    p_e2e = np.zeros((6, 48), dtype=np.float32)
    p_e2e[:, [0, 24]] = 0.95
    p_e2e[0:3, [12, 36]] = 0.80
    p_e2e[1, 12] = 0.46  # filled by fill_isolated_16th_stream_holes
    p_e2e[4, 16] = 0.63
    p_e2e[4, 24] = 0.51  # suppressed by suppress_isolated_triplet_8th_collisions
    ts_e2e = decoding.decode_probs_with_fallback(
        p_e2e,
        _make_grid(6, bpm=174.0),
        threshold=0.505,
        allowed_slots=allowed,
        min_time_sec=None,
        fallback_top_k=False,
        target_n_steps=20,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_gap4_nms_prob_cap=0.85,
    )
    assert float(np.min(np.diff(ts_e2e))) > 0.065
