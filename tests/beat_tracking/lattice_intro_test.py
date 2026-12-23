from __future__ import annotations

from unittest import mock

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid as bg_mod
from stepcovnet.beat_tracking import lattice, lattice_intro


def _pulse_envelope(
    beat_times: np.ndarray,
    *,
    duration_sec: float,
    dt: float = 0.002,
    sigma_sec: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    env_times = np.arange(0.0, duration_sec, dt, dtype=np.float64)
    env = np.zeros_like(env_times)
    for t in beat_times:
        env += np.exp(-0.5 * ((env_times - float(t)) / sigma_sec) ** 2)
    return env, env_times


def test_public_only_all_exports() -> None:
    assert all(not name.startswith("_") for name in lattice_intro.__all__)
    assert "repair_chaotic_leading_intro" in lattice.__all__
    assert "repair_chaotic_leading_intro" in beat_tracking.__all__
    assert "dominant_downbeat_phase_idx" in beat_tracking.__all__
    assert "dominant_phase_from_matched_indices" in beat_tracking.__all__
    assert "match_downbeats_to_beats" in beat_tracking.__all__


def test_repair_chaotic_leading_intro_recovers_true_intro_bpm_and_downbeats() -> None:
    # True intro: 140 BPM from 0.2s..14.35s (33 beats), steady 165 BPM body (48 beats)
    t_seam = 14.35
    intro_true = t_seam - np.arange(33, 0, -1, dtype=np.float64) * (60.0 / 140.0)
    body_true = t_seam + np.arange(0, 48, dtype=np.float64) * (60.0 / 165.0)
    all_true = np.concatenate([intro_true, body_true])
    env, env_t = _pulse_envelope(all_true, duration_sec=float(body_true[-1]) + 1.0)

    # Corrupt intro with >250 BPM bursts + jitter while keeping some plausible beats
    chaotic_lead = np.concatenate(
        [
            np.arange(0.1, 2.3, 0.20, dtype=np.float64),  # 300 BPM burst
            intro_true[6::2],
            intro_true[7::2] + 0.02,
            np.array([11.2, 11.35, 11.55, 11.70, 12.10, 12.50, 13.0, 13.5, 13.92]),
        ]
    )
    chaotic_bt = bg_mod.clean_beat_times(np.concatenate([chaotic_lead, body_true]))
    # Noisy intro DB at 0.1s + stray pre-seam DB + wrong-phase seam DB + mod-2 body DBs
    noisy_db = bg_mod.clean_beat_times(
        np.concatenate([[0.1, t_seam - 0.03, t_seam], body_true[2::4]])
    )
    grid = bg_mod.BeatGrid(
        beat_times=chaotic_bt, downbeat_times=noisy_db, bpm=165.0, tracker="beat_this"
    )

    repaired = lattice_intro.repair_chaotic_leading_intro(grid, env, env_t)
    assert repaired is not grid
    intro_rep = repaired.beat_times[repaired.beat_times < t_seam - 0.01]
    intro_bpms = 60.0 / np.diff(intro_rep)
    assert np.allclose(intro_bpms, 140.0, atol=0.5)
    # Stray pre-seam DB (t_seam - 0.03) and wrong-phase seam DB must be dropped!
    assert not bool(np.any(np.abs(repaired.downbeat_times - (t_seam - 0.03)) < 0.02))
    assert not bool(np.any(np.abs(repaired.downbeat_times - t_seam) < 0.02))
    # Body downbeats must share exact mod-4 phase with repaired intro downbeats!
    rep_db_idxs = [
        int(np.argmin(np.abs(repaired.beat_times - t))) for t in repaired.downbeat_times
    ]
    assert len({k % 4 for k in rep_db_idxs}) == 1

    # Verify outro tight-spacing beats (<= 0.05s) in body_bt are preserved untouched
    outro_tight = np.array(
        [
            float(body_true[-1]) + 0.40,
            float(body_true[-1]) + 0.43,
            float(body_true[-1]) + 0.80,
        ]
    )
    body_with_outro = np.concatenate([body_true, outro_tight])
    g_outro = bg_mod.BeatGrid(
        beat_times=np.concatenate(
            [bg_mod.clean_beat_times(chaotic_lead), body_with_outro]
        ),
        downbeat_times=body_true[2::4],
        bpm=165.0,
        tracker="beat_this",
    )
    rep_outro = lattice_intro.repair_chaotic_leading_intro(g_outro, env, env_t)
    assert np.allclose(rep_outro.beat_times[-3:], outro_tight)


def test_repair_chaotic_leading_intro_same_tempo_bpm_and_roundoff() -> None:
    # 1) Same-tempo repair with skewed stale bpm updates BeatGrid.bpm & sm_bpm_segments
    t_seam = 12.0
    intro_true = t_seam - np.arange(28, 0, -1, dtype=np.float64) * (60.0 / 148.0)
    body_true = t_seam + np.arange(0, 32, dtype=np.float64) * (60.0 / 148.0)
    env, env_t = _pulse_envelope(
        np.concatenate([intro_true, body_true]), duration_sec=float(body_true[-1]) + 1.0
    )
    chaotic = [0.4]
    for k in range(24):
        step = 0.27 if k % 2 == 0 else 0.58
        if chaotic[-1] + step < t_seam - 0.1:
            chaotic.append(chaotic[-1] + step)
    raw_bt = bg_mod.clean_beat_times(np.concatenate([chaotic, body_true]))

    g_stale = bg_mod.BeatGrid(
        beat_times=raw_bt,
        # Stray pre-seam DB 30 ms before t_seam MUST NOT drop genuine seam DB at t_seam!
        downbeat_times=np.concatenate([[t_seam - 0.03], body_true[::4]]),
        bpm=210.0,  # stale BPM skewed by chaotic intro
        tracker="beat_this",
    )
    rep_stale = lattice_intro.repair_chaotic_leading_intro(g_stale, env, env_t)
    assert rep_stale is not g_stale
    assert np.isclose(rep_stale.bpm, 148.0, atol=0.5)
    # Stray pre-seam DB dropped while genuine body_true[0]==t_seam survives intact!
    assert not bool(np.any(np.abs(rep_stale.downbeat_times - (t_seam - 0.03)) < 0.01))
    assert bool(np.any(np.abs(rep_stale.downbeat_times - t_seam) < 0.01))
    segs, _ = rep_stale.sm_bpm_segments()
    assert np.isclose(segs[0][1], 148.0, atol=0.5)

    # Stray pre-seam DB cannot cast privileged db0_phase vote over 3 real body DBs (<4)
    g_stray_vote = bg_mod.BeatGrid(
        beat_times=raw_bt,
        downbeat_times=np.concatenate([[t_seam - 0.10], body_true[2:14:4]]),
        bpm=148.0,
        tracker="beat_this",
    )
    rep_sv = lattice_intro.repair_chaotic_leading_intro(g_stray_vote, env, env_t)
    sv_body_db = rep_sv.downbeat_times[rep_sv.downbeat_times >= t_seam - 0.01]
    assert sv_body_db.size == 3
    assert np.allclose(sv_body_db, body_true[2:14:4])

    # Empty downbeats branch
    g_no_db = bg_mod.BeatGrid(
        beat_times=raw_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=148.0,
        tracker="beat_this",
    )
    rep_no_db = lattice_intro.repair_chaotic_leading_intro(g_no_db, env, env_t)
    assert rep_no_db is not g_no_db
    assert rep_no_db.downbeat_times.size == 0

    # Unmatched / intro-only / NaN downbeats drop stale chaotic intro DBs cleanly
    g_unmatched_db = bg_mod.BeatGrid(
        beat_times=raw_bt,
        downbeat_times=np.array([np.nan, 2.0, 0.4, float(body_true[-1]) + 5.0]),
        bpm=148.0,
        tracker="beat_this",
    )
    rep_unmatched = lattice_intro.repair_chaotic_leading_intro(
        g_unmatched_db, env, env_t
    )
    assert rep_unmatched.downbeat_times.size == 0

    # 2) Float roundoff at t_seam=13.6, 150 BPM (-1.776e-15) preserves Beat 0 & Beat-0 DB
    t_seam_r = 13.6
    ibi_150 = 60.0 / 150.0
    intro_150 = np.arange(0, 34, dtype=np.float64) * ibi_150
    body_150 = t_seam_r + np.arange(0, 24, dtype=np.float64) * ibi_150
    env_r, env_tr = _pulse_envelope(
        np.concatenate([intro_150, body_150]), duration_sec=float(body_150[-1]) + 1.0
    )
    chaos_r = np.concatenate(
        [
            np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75]),
            intro_150[[4, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 24, 26, 28, 30]],
            np.array([12.6, 12.9, 13.3]),
        ]
    )
    g_round = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([chaos_r, body_150])),
        downbeat_times=body_150[2::4],  # 34 + 2 = 36 = 0 mod 4 -> Beat 0 is downbeat!
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    rep_r = lattice_intro.repair_chaotic_leading_intro(g_round, env_r, env_tr)
    assert rep_r is not g_round
    assert float(rep_r.beat_times[0]) == 0.0
    assert float(rep_r.downbeat_times[0]) == 0.0

    # 3) Slow body_bpm = 45.0 (< 52) with empty p_ibis searches integer range cleanly
    t_seam_s = 12.0
    ibi_45 = 60.0 / 45.0
    intro_45 = t_seam_s - np.arange(8, 0, -1, dtype=np.float64) * ibi_45
    body_45 = t_seam_s + np.arange(0, 20, dtype=np.float64) * ibi_45
    env_s, env_ts = _pulse_envelope(
        np.concatenate([intro_45, body_45]), duration_sec=float(body_45[-1]) + 1.0
    )
    burst_s = np.array([0.5, 0.65, 0.80, 0.95, 1.10], dtype=np.float64)
    g_slow = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([burst_s, body_45])),
        downbeat_times=body_45[::4],
        bpm=45.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    rep_slow = lattice_intro.repair_chaotic_leading_intro(g_slow, env_s, env_ts)
    assert rep_slow is not g_slow
    assert np.isclose(rep_slow.bpm, 45.0, atol=0.5)


def test_repair_chaotic_leading_intro_noop_guards() -> None:
    steady_bt = np.arange(0.5, 25.0, 0.4, dtype=np.float64)
    env, env_t = _pulse_envelope(steady_bt, duration_sec=26.0)
    steady_grid = bg_mod.BeatGrid(
        beat_times=steady_bt,
        downbeat_times=steady_bt[::4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )

    # 1) Short grid / empty env / mismatched / non-finite / non-monotonic env_times
    short_grid = bg_mod.BeatGrid(
        beat_times=steady_bt[:10],
        downbeat_times=steady_bt[:10:4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(short_grid, env, env_t) is short_grid
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(steady_grid, np.zeros(0), env_t)
        is steady_grid
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(steady_grid, env, env_t[:-1])
        is steady_grid
    )
    bad_env = env.copy()
    bad_env[5] = np.nan
    assert (
        lattice_intro.repair_chaotic_leading_intro(steady_grid, bad_env, env_t)
        is steady_grid
    )
    dup_et = env_t.copy()
    dup_et[5] = dup_et[4]
    assert (
        lattice_intro.repair_chaotic_leading_intro(steady_grid, env, dup_et)
        is steady_grid
    )

    # 2) Already steady from beat 0 -> untouched
    assert (
        lattice_intro.repair_chaotic_leading_intro(steady_grid, env, env_t)
        is steady_grid
    )

    # 3) No steady 16-beat plateau anywhere -> untouched
    jitter_bt = np.cumsum(np.tile([0.30, 0.55], 20))
    jitter_grid = bg_mod.BeatGrid(
        beat_times=jitter_bt,
        downbeat_times=jitter_bt[::4],
        bpm=140.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(jitter_grid, env, env_t)
        is jitter_grid
    )

    # 4) Smooth non-chaotic intro before steady plateau -> untouched (even with a
    #    single short 0.15s = 400 BPM pickup/transition gap right at the seam!)
    smooth_lead = 6.5 - np.arange(12, 0, -1, dtype=np.float64) * 0.45
    smooth_body = 6.5 + np.arange(0, 24, dtype=np.float64) * 0.40
    smooth_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([smooth_lead, smooth_body]),
        downbeat_times=smooth_body[::4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(smooth_grid, env, env_t)
        is smooth_grid
    )
    pickup_lead = 6.35 - np.arange(10, 0, -1, dtype=np.float64) * 0.50
    pickup_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([pickup_lead, [6.35], smooth_body]),
        downbeat_times=smooth_body[::4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(pickup_grid, env, env_t)
        is pickup_grid
    )

    # Legitimate multi-tempo medley (100x16 -> 180x12 -> 140x32), smooth monotonic
    # accelerando (100x8 -> 115..185 -> 190x32), and steady 255 BPM speedcore must
    # NOT be misclassified as chaotic or overwritten!
    med_s1 = 0.5 + np.arange(0, 16, dtype=np.float64) * (60.0 / 100.0)
    med_s2 = float(med_s1[-1]) + np.arange(1, 13, dtype=np.float64) * (60.0 / 180.0)
    med_body = float(med_s2[-1]) + np.arange(1, 33, dtype=np.float64) * (60.0 / 140.0)
    med_bt = np.concatenate([med_s1, med_s2, med_body])
    med_env, med_et = _pulse_envelope(med_bt, duration_sec=float(med_bt[-1]) + 1.0)
    med_grid = bg_mod.BeatGrid(
        beat_times=med_bt,
        downbeat_times=med_body[::4],
        bpm=140.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(med_grid, med_env, med_et)
        is med_grid
    )

    accel_bpms = [100.0] * 8 + [115.0, 130.0, 150.0, 170.0, 185.0] + [190.0] * 32
    accel_bt = np.concatenate([[0.5], 0.5 + np.cumsum(60.0 / np.asarray(accel_bpms))])
    accel_env, accel_et = _pulse_envelope(
        accel_bt, duration_sec=float(accel_bt[-1]) + 1.0
    )
    accel_grid = bg_mod.BeatGrid(
        beat_times=accel_bt,
        downbeat_times=accel_bt[13::4],
        bpm=190.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(accel_grid, accel_env, accel_et)
        is accel_grid
    )
    speedcore_bt = np.arange(0.5, 4.0, 60.0 / 255.0, dtype=np.float64)
    assert lattice_intro.is_chaotic_beat_section(speedcore_bt) is False
    # Jittered 250 BPM, >250 BPM A-B-A medley, & jittered accelerando crossing 250 BPM
    jit_250 = np.cumsum([0.5] + [0.238, 0.242] * 8, dtype=np.float64)
    assert lattice_intro.is_chaotic_beat_section(jit_250) is False
    accel_260 = np.cumsum(
        [0.5]
        + [60.0 / b for b in (200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 258.0)],
        dtype=np.float64,
    )
    assert lattice_intro.is_chaotic_beat_section(accel_260) is False
    medley_aba = np.cumsum(
        [0.5] + [60.0 / b for b in ([200.0] * 8 + [260.0] * 8 + [200.0] * 8)],
        dtype=np.float64,
    )
    assert lattice_intro.is_chaotic_beat_section(medley_aba) is False

    # 5) Body BPM out of [40, 250] -> untouched
    fast_lead = np.arange(0.2, 3.0, 0.18, dtype=np.float64)
    fast_body = 3.0 + np.arange(0, 24, dtype=np.float64) * (60.0 / 255.0)
    fast_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([fast_lead, fast_body]),
        downbeat_times=fast_body[::4],
        bpm=255.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(fast_grid, env, env_t) is fast_grid
    )

    # 6) Chaotic lead shorter than 2.0s -> untouched
    short_chaos = np.array([0.1, 0.25, 0.40, 0.55, 0.70, 0.85])
    body_after = 1.0 + np.arange(0, 24, dtype=np.float64) * 0.40
    short_lead_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([short_chaos, body_after]),
        downbeat_times=body_after[::4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(short_lead_grid, env, env_t)
        is short_lead_grid
    )

    # 7) Flat zero, flat positive, negative-valued, non-overlapping, & anti-phase
    #    envelopes MUST all be rejected even when raw_f1 matches!
    t_s7 = 8.0
    ibi_s7 = 60.0 / 150.0
    lead_s7 = np.concatenate(
        [
            np.array([0.0, 0.15, 0.30, 0.45]),
            t_s7 - np.arange(16, 0, -2, dtype=np.float64) * ibi_s7,
        ]
    )
    body_s7 = t_s7 + np.arange(0, 24, dtype=np.float64) * ibi_s7
    g_s7 = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([lead_s7, body_s7])),
        downbeat_times=body_s7[::4],
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7, np.zeros_like(env), env_t)
        is g_s7
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7, np.ones_like(env), env_t)
        is g_s7
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7, -np.ones_like(env), env_t)
        is g_s7
    )
    assert lattice_intro.repair_chaotic_leading_intro(g_s7, env, env_t + 50.0) is g_s7
    # Partial env_times coverage (does not span [t_start, t_seam]) -> rejected
    partial_et = np.linspace(2.0, 2.04, 10, dtype=np.float64)
    partial_env = np.array([1.0] + [0.0] * 9, dtype=np.float64)
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7, partial_env, partial_et)
        is g_s7
    )
    # Linear decreasing ramp yields exact 0.0 symmetric contrast -> rejected
    ramp_env = np.linspace(1.0, 0.0, env_t.size, dtype=np.float64)
    assert lattice_intro.repair_chaotic_leading_intro(g_s7, ramp_env, env_t) is g_s7
    # Single isolated 0.001 spike ON a scored beat cannot clear periodicity gate
    spike_env = np.zeros_like(env_t)
    spike_t = t_s7 - 2.0 * ibi_s7
    spike_env[int(np.argmin(np.abs(env_t - spike_t)))] = 0.001
    assert lattice_intro.repair_chaotic_leading_intro(g_s7, spike_env, env_t) is g_s7
    # Coarse env_times with zero samples inside [t_start, t_seam] -> rejected
    coarse_et = np.array([0.0, 9.0, 18.0], dtype=np.float64)
    coarse_env = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    g_s7_shifted = bg_mod.BeatGrid(
        beat_times=g_s7.beat_times + 0.5,
        downbeat_times=g_s7.downbeat_times + 0.5,
        bpm=150.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7_shifted, coarse_env, coarse_et)
        is g_s7_shifted
    )
    # Sparse tiny leakage (~3e-6) with a loud body peak (1.0) fails intro/song peak
    # ratio gate (0.05 * song_max), rejecting the faint noise floor!
    leak_env = np.zeros_like(env_t)
    for bt_150 in t_s7 - np.arange(19, 0, -1, dtype=np.float64) * ibi_s7:
        leak_env += 3e-6 * np.exp(-0.5 * ((env_t - float(bt_150)) / 0.01) ** 2)
    leak_env[int(np.argmin(np.abs(env_t - (t_s7 + 2.0))))] = 1.0
    assert lattice_intro.repair_chaotic_leading_intro(g_s7, leak_env, env_t) is g_s7
    # Negative-valued / mixed-sign envelope rejected immediately by env >= 0 guard
    mixed_env = np.full_like(env_t, -1.0)
    mixed_env[int(np.argmin(np.abs(env_t - spike_t)))] = 0.001
    assert lattice_intro.repair_chaotic_leading_intro(g_s7, mixed_env, env_t) is g_s7
    # Anti-phase valleys strictly on 150 BPM beats reject 150 BPM itself despite
    # matching raw_f1 + same_bonus; single valley fails periodicity (<50%) -> no-op
    anti_t = np.arange(0.0, 20.0, 0.002, dtype=np.float64)
    anti_env = np.ones_like(anti_t)
    for bt_150 in t_s7 - np.arange(19, 0, -1, dtype=np.float64) * ibi_s7:
        anti_env -= np.exp(-0.5 * ((anti_t - float(bt_150)) / 0.015) ** 2)
    anti_env = np.clip(anti_env, 0.0, 1.0)
    rep_anti = lattice_intro.repair_chaotic_leading_intro(g_s7, anti_env, anti_t)
    assert rep_anti is not g_s7
    anti_intro = rep_anti.beat_times[rep_anti.beat_times < t_s7 - 0.01]
    assert not np.allclose(60.0 / np.diff(anti_intro), 150.0, atol=1.0)
    single_valley_env = np.clip(
        1.0 - np.exp(-0.5 * ((anti_t - spike_t) / 0.015) ** 2), 0.0, 1.0
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(g_s7, single_valley_env, anti_t)
        is g_s7
    )
    # Short chaotic lead (~2.15s) with slow 55 BPM body hits n_back < 4 skip on pulses
    tiny_lead = np.array([0.1, 0.25, 0.40, 0.55, 0.70, 2.20])
    tiny_body = 2.25 + np.arange(0, 24, dtype=np.float64) * (60.0 / 55.0)
    tiny_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([tiny_lead, tiny_body]),
        downbeat_times=tiny_body[::4],
        bpm=55.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_intro.repair_chaotic_leading_intro(
            tiny_grid, np.array([1.0, 1.0]), np.array([0.0, 3.0])
        )
        is tiny_grid
    )
    tiny_pulses = 2.25 - np.arange(2, 0, -1, dtype=np.float64) * (60.0 / 55.0)
    tiny_env, tiny_et = _pulse_envelope(tiny_pulses, duration_sec=5.0)
    assert (
        lattice_intro.repair_chaotic_leading_intro(tiny_grid, tiny_env, tiny_et)
        is tiny_grid
    )
    # Borderline contrast (~0.039) inside (0.03, 0.05) on all 6 scored 180 BPM beats
    # with <4 plausible beats (raw_f1=0) reaches & trips best_score <= 0.05 gate
    b_seam = 2.6
    b_lead = np.array([0.1, 0.20, 0.30, 0.40, 0.50])
    b_body = b_seam + np.arange(0, 24, dtype=np.float64) * (60.0 / 245.0)
    b_grid = bg_mod.BeatGrid(
        beat_times=np.concatenate([b_lead, b_body]),
        downbeat_times=b_body[::4],
        bpm=245.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    b_env = np.full_like(env_t, 1.0)
    for bt_180 in b_seam - np.arange(6, 0, -1, dtype=np.float64) * (60.0 / 180.0):
        b_env += 0.055 * np.exp(-0.5 * ((env_t - float(bt_180)) / 0.01) ** 2)
    assert lattice_intro.repair_chaotic_leading_intro(b_grid, b_env, env_t) is b_grid


def test_snap_beats_to_onsets_refine_tempo_runs_intro_repair() -> None:
    t_seam = 14.35
    intro_true = t_seam - np.arange(33, 0, -1, dtype=np.float64) * (60.0 / 140.0)
    body_true = t_seam + np.arange(0, 48, dtype=np.float64) * (60.0 / 165.0)
    all_true = np.concatenate([intro_true, body_true])
    env, env_t = _pulse_envelope(all_true, duration_sec=float(body_true[-1]) + 1.0)
    chaotic_lead = np.concatenate(
        [
            np.arange(0.1, 2.3, 0.20, dtype=np.float64),
            intro_true[6::2],
            intro_true[7::2] + 0.02,
            np.array([11.2, 11.35, 11.55, 11.70, 12.10, 12.50, 13.0, 13.5, 13.92]),
        ]
    )
    grid = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([chaotic_lead, body_true])),
        downbeat_times=body_true[2::4],
        bpm=165.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    dummy_y = np.zeros(16000, dtype=np.float32)
    with (
        mock.patch.object(
            bg_mod,
            "load_mono_audio_cached",
            return_value=(dummy_y, 22050),
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking,
            "compute_attack_onset_envelope",
            return_value=(env, env_t),
            autospec=True,
        ),
    ):
        snapped = lattice.snap_beats_to_onsets(
            grid, "chaotic_intro.wav", refine_tempo=True
        )
        snapped_noref = lattice.snap_beats_to_onsets(
            grid, "chaotic_intro.wav", refine_tempo=False
        )
    intro_rep = snapped.beat_times[snapped.beat_times < t_seam - 0.05]
    assert intro_rep.size >= 25
    assert np.allclose(60.0 / np.diff(intro_rep), 140.0, atol=1.0)
    # refine_tempo=False must NOT invoke chaotic intro tempo repair
    intro_noref = snapped_noref.beat_times[snapped_noref.beat_times < t_seam - 0.05]
    assert float(np.max(60.0 / np.diff(intro_noref))) > 250.0

    # -35 ms Beat This! lag + phase-aligned half-time 70 BPM raw intro beats still
    # recovers 140.0 BPM without -1 BPM lag tilt (tests _estimate_body_attack_shift_sec)
    env_lag, env_t_lag = _pulse_envelope(
        all_true - 0.035, duration_sec=float(body_true[-1]) + 1.0
    )
    chaotic_ht = np.concatenate(
        [np.arange(0.1, 1.5, 0.20, dtype=np.float64), intro_true[3::2]]
    )
    g_lag = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([chaotic_ht, body_true])),
        downbeat_times=body_true[::4],
        bpm=165.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    with (
        mock.patch.object(
            bg_mod,
            "load_mono_audio_cached",
            return_value=(dummy_y, 22050),
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking,
            "compute_attack_onset_envelope",
            return_value=(env_lag, env_t_lag),
            autospec=True,
        ),
    ):
        snapped_lag = lattice.snap_beats_to_onsets(
            g_lag, "lagged_intro.wav", refine_tempo=True
        )
    lag_intro = snapped_lag.beat_times[snapped_lag.beat_times < t_seam - 0.06]
    assert np.allclose(60.0 / np.diff(lag_intro), 140.0, atol=0.25)
    # Beat 0 error vs true shifted intro beat must be < 5 ms (no 70 ms tilt!)
    assert float(np.min(np.abs((intro_true - 0.035) - float(lag_intro[0])))) < 0.005

    # Dense continuous kick(0.7)/snare(0.5) AND asymmetric kick(1.0)/snare(0.5)
    # envelopes with phase-aligned 70 BPM raw beats both recover 140 BPM cleanly!
    for kick_amp, snare_amp in ((0.70, 0.50), (1.00, 0.50)):
        dense_env = np.full_like(env_t, 0.30)
        for k, t_b in enumerate(all_true):
            amp = kick_amp if k % 2 == 0 else snare_amp
            dense_env += amp * np.exp(-0.5 * ((env_t - float(t_b)) / 0.035) ** 2)
        rep_dense = lattice_intro.repair_chaotic_leading_intro(g_lag, dense_env, env_t)
        dense_intro = rep_dense.beat_times[rep_dense.beat_times < t_seam - 0.01]
        assert np.allclose(60.0 / np.diff(dense_intro), 140.0, atol=0.5)

    # Genuine 100/120/120.5 BPM intros with strong 0.70x 8th-note hi-hats AND
    # double-time 0.25s (240 BPM) hi-hat tracker hits stay at true tempo because
    # candidate search is anchored to the octave-free [0.72, 1.25] * body_bpm band!
    for true_bpm, body_bpm_hat in (
        (100.0, 100.0),
        (100.0, 120.0),
        (120.0, 120.0),
        (120.5, 120.5),
    ):
        hat_seam = 14.0
        ibi_h = 60.0 / true_bpm
        ibi_bh = 60.0 / body_bpm_hat
        hat_intro = hat_seam - np.arange(22, 0, -1, dtype=np.float64) * ibi_h
        hat_body = hat_seam + np.arange(0, 24, dtype=np.float64) * ibi_bh
        hat_et = np.arange(0.0, float(hat_body[-1]) + 1.0, 0.002, dtype=np.float64)
        hat_env = np.zeros_like(hat_et)
        for t_b in np.concatenate([hat_intro, hat_body]):
            hat_env += np.exp(-0.5 * ((hat_et - float(t_b)) / 0.008) ** 2)
        for t_b in hat_intro:
            hat_env += 0.70 * np.exp(
                -0.5 * ((hat_et - (float(t_b) + 0.5 * ibi_h)) / 0.008) ** 2
            )
        # Mix jittered 8th-note hi-hat tracker hits (median ~2x BPM, non-steady)
        # so naive p_med_bpm widening would pull 2x into cands and lock onto 2x!
        hat_half_hits = hat_intro[4:] + 0.5 * ibi_h
        hat_half_hits = hat_half_hits + np.where(
            np.arange(hat_half_hits.size) % 2 == 0, 0.015, -0.015
        )
        hat_8ths = np.sort(np.concatenate([hat_intro[4:], hat_half_hits]))
        hat_chaos = np.concatenate(
            [np.arange(0.2, 1.4, 0.18, dtype=np.float64), hat_8ths]
        )
        g_hat = bg_mod.BeatGrid(
            beat_times=bg_mod.clean_beat_times(np.concatenate([hat_chaos, hat_body])),
            downbeat_times=hat_body[::4],
            bpm=body_bpm_hat,
            tracker=bg_mod.TRACKER_BEAT_THIS,
        )
        rep_hat = lattice_intro.repair_chaotic_leading_intro(g_hat, hat_env, hat_et)
        rep_hat_intro = rep_hat.beat_times[rep_hat.beat_times < hat_seam - 0.01]
        assert np.allclose(60.0 / np.diff(rep_hat_intro), true_bpm, atol=0.5)

    # Truncated env_times ending at t_seam + 0.02s (<4 in-bounds body beats) ignores
    # decoy -30 ms pulse at t_seam (returns 0.0 shift) instead of clamping/tilting!
    trunc_mask = env_t <= t_seam + 0.02
    env_trunc_decoy = env[trunc_mask].copy()
    env_trunc_decoy += 2.0 * np.exp(
        -0.5 * ((env_t[trunc_mask] - (t_seam - 0.030)) / 0.008) ** 2
    )
    rep_trunc = lattice_intro.repair_chaotic_leading_intro(
        grid, env_trunc_decoy, env_t[trunc_mask]
    )
    trunc_intro = rep_trunc.beat_times[rep_trunc.beat_times < t_seam - 0.01]
    assert np.allclose(60.0 / np.diff(trunc_intro), 140.0, atol=0.5)
    assert abs(float(trunc_intro[0]) - float(intro_true[0])) < 0.005
    # Body with 17 steady 165 BPM beats (-25ms lag) then 26 beats at 120 BPM with
    # OPPOSITE +35ms lag: plateau termination must stop before the 120 BPM section
    # so the 26 opposing beats cannot hijack body_shift and tilt the intro BPM!
    tail_120 = float(body_true[17]) + np.arange(1, 27, dtype=np.float64) * 0.50
    mixed_body = np.concatenate([body_true[:18], tail_120])
    env_mix, et_mix = _pulse_envelope(
        np.concatenate([intro_true - 0.025, body_true[:18] - 0.025, tail_120 + 0.035]),
        duration_sec=float(mixed_body[-1]) + 1.0,
    )
    g_mix = bg_mod.BeatGrid(
        beat_times=bg_mod.clean_beat_times(np.concatenate([chaotic_lead, mixed_body])),
        downbeat_times=mixed_body[::4],
        bpm=165.0,
        tracker=bg_mod.TRACKER_BEAT_THIS,
    )
    rep_mix = lattice_intro.repair_chaotic_leading_intro(g_mix, env_mix, et_mix)
    mix_intro = rep_mix.beat_times[rep_mix.beat_times < t_seam - 0.01]
    assert np.allclose(60.0 / np.diff(mix_intro), 140.0, atol=0.25)
    assert abs(float(mix_intro[0]) - float(intro_true[0])) < 0.005


def test_chaotic_section_lead_trim_helpers() -> None:
    assert lattice_intro.is_chaotic_beat_section(np.array([0.0, 0.5, 1.0])) is False
    assert (
        lattice_intro.is_chaotic_beat_section(np.array([0.0, np.nan, 1.0, 1.5]))
        is False
    )
    assert (
        lattice_intro.is_chaotic_beat_section(np.array([2.0, 1.5, 1.0, 0.5])) is False
    )
    assert (
        lattice_intro.is_chaotic_beat_section(np.array([0.0, 0.5, 0.5, 1.0])) is False
    )
    assert (
        lattice_intro.leading_non_inlier_count(
            np.arange(5, dtype=np.float64),
            np.arange(5, dtype=np.float64),
            tol_sec=0.035,
        )
        == 0
    )
    assert (
        lattice_intro.leading_non_inlier_count(
            np.arange(20, dtype=np.float64) * 0.5,
            np.arange(20, dtype=np.float64) * 0.5 + 0.20,
            tol_sec=0.01,
        )
        == 0
    )
    assert (
        lattice_intro.leading_non_inlier_count(
            np.arange(20, dtype=np.float64) * 0.5,
            np.arange(20, dtype=np.float64) * 0.5,
            tol_sec=-0.01,
        )
        == 0
    )
    assert (
        lattice_intro.leading_non_inlier_count(
            np.array([np.nan] + list(np.arange(1, 20, dtype=np.float64) * 0.5)),
            np.arange(20, dtype=np.float64) * 0.5,
            tol_sec=0.035,
        )
        == 0
    )

    # Empty, negative/NaN tol, or non-finite/unsorted inputs return unchanged safely
    empty = np.zeros(0, dtype=np.float64)
    prev = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
    reg_bt = 2.0 + np.arange(16, dtype=np.float64) * 0.4
    reg_db = reg_bt[::4]
    pe, be, de = lattice_intro.trim_chaotic_section_lead(
        empty, reg_bt, reg_bt, reg_db, tol_sec=0.035
    )
    assert pe is empty and be is reg_bt and de is reg_db
    prev_nan = np.array([0.2, np.nan, 0.6, 0.8], dtype=np.float64)
    pn, bn, dn = lattice_intro.trim_chaotic_section_lead(
        prev_nan, reg_bt, reg_bt, reg_db, tol_sec=0.035
    )
    assert pn is prev_nan and bn is reg_bt and dn is reg_db
    prev_unsorted = np.array([0.8, 0.2, 0.4, 0.6], dtype=np.float64)
    pu_p, bu_p, du_p = lattice_intro.trim_chaotic_section_lead(
        prev_unsorted, reg_bt, reg_bt, reg_db, tol_sec=0.035
    )
    assert pu_p is prev_unsorted and bu_p is reg_bt and du_p is reg_db
    sec_nan = reg_bt.copy()
    sec_nan[0] = np.nan
    psn, bsn, dsn = lattice_intro.trim_chaotic_section_lead(
        prev, sec_nan, reg_bt, reg_db, tol_sec=0.035
    )
    assert psn is prev and bsn is reg_bt and dsn is reg_db
    reg_nan = reg_bt.copy()
    reg_nan[0] = np.nan
    prn, brn, drn = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, reg_nan, reg_db, tol_sec=0.035
    )
    assert prn is prev and brn is reg_nan and drn is reg_db
    reg_dup = reg_bt.copy()
    reg_dup[1] = reg_dup[0]
    prd, brd, drd = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, reg_dup, reg_db, tol_sec=0.035
    )
    assert prd is prev and brd is reg_dup and drd is reg_db
    db_nan = np.array([reg_bt[0], np.nan], dtype=np.float64)
    pdn, bdn, ddn = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, reg_bt, db_nan, tol_sec=0.035
    )
    assert pdn is prev and bdn is reg_bt and ddn is db_nan
    for bad_tol in (-0.01, float("nan")):
        pt, bt_t, dt_t = lattice_intro.trim_chaotic_section_lead(
            prev, reg_bt, reg_bt, reg_db, tol_sec=bad_tol
        )
        assert pt is prev and bt_t is reg_bt and dt_t is reg_db
    for bad_frac in (-0.1, 1.5, float("nan")):
        pf, bf, df = lattice_intro.trim_chaotic_section_lead(
            prev, reg_bt, reg_bt, reg_db, tol_sec=0.035, min_inlier_fraction=bad_frac
        )
        assert pf is prev and bf is reg_bt and df is reg_db
    reg_unsorted = reg_bt[::-1]
    pu, bu, du = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, reg_unsorted, reg_db, tol_sec=0.035
    )
    assert pu is prev and bu is reg_unsorted and du is reg_db
    ps, bs, ds = lattice_intro.trim_chaotic_section_lead(
        prev, empty, reg_bt, reg_db, tol_sec=0.035
    )
    assert ps is prev and bs is reg_bt and ds is reg_db
    pr, br, dr = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, empty, reg_db, tol_sec=0.035
    )
    assert pr is prev and br is empty and dr is reg_db

    # lead_trim == 0 returns inputs unchanged
    p0, b0, d0 = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt, reg_bt, reg_db, tol_sec=0.035
    )
    assert p0 is prev and b0 is reg_bt and d0 is reg_db

    # lead_trim > 0 with beat inside (prev_end + 0.02, prev_end + 0.05] NOT appended
    sec_bt_too_close = np.concatenate([[0.83], reg_bt[3:]])
    p1, b1, d1 = lattice_intro.trim_chaotic_section_lead(
        prev, sec_bt_too_close, reg_bt, reg_db, tol_sec=0.035
    )
    assert p1 is prev
    assert b1.size == reg_bt.size - 3
    assert np.all(d1 >= float(b1[0]) - 1e-4)

    # lead_trim > 0 with extra_new > prev_end + 0.05 & empty downbeats
    sec_bt_with_extra = np.concatenate([[1.4, 1.8], reg_bt[3:]])
    p2, b2, d2 = lattice_intro.trim_chaotic_section_lead(
        prev, sec_bt_with_extra, reg_bt, np.zeros(0, dtype=np.float64), tol_sec=0.035
    )
    assert p2.size == prev.size + 2
    assert b2.size == reg_bt.size - 3
    assert d2.size == 0

    # Strict-fit section (20 exact + 5 off-lead by +0.05s -> 80% >= 0.75) trims all 5
    reg_25 = 2.0 + np.arange(25, dtype=np.float64) * 0.4
    sec_25 = np.concatenate([reg_25[:5] + 0.05, reg_25[5:]])
    _, b_strict, _ = lattice_intro.trim_chaotic_section_lead(
        prev, sec_25, reg_25, reg_25[::4], tol_sec=0.035, min_inlier_fraction=0.75
    )
    assert b_strict.size == 20

    # Half-time 0.5x prefix sitting on even reg_bt lines is preserved (not trimmed)
    reg_half = 2.0 + np.arange(36, dtype=np.float64) * 0.375
    sec_half = np.concatenate([reg_half[:12:2], reg_half[12:]])
    ph, bh, dh = lattice_intro.trim_chaotic_section_lead(
        prev, sec_half, reg_half, reg_half[::4], tol_sec=0.035, min_inlier_fraction=0.75
    )
    assert ph is prev and bh is reg_half and dh.size == reg_half[::4].size

    # lead_trim > 0 with empty lead_raw (no sec_bt before seam_t - 0.05) still trims
    _, b_nolead, _ = lattice_intro.trim_chaotic_section_lead(
        prev, reg_bt[3:], reg_bt, reg_db, tol_sec=0.035
    )
    assert b_nolead.size == reg_bt.size - 3

    # Loose-tol outlier at seam_t - 0.06 (within 0.077s of reg_bt[lead_trim] itself!)
    # compares strictly against reg_bt[:lead_trim] and still trims all 3 off-lead beats
    reg_20 = 2.0 + np.arange(20, dtype=np.float64) * 0.4
    sec_outlier = np.concatenate([[float(reg_20[3]) - 0.06], reg_20[3:] + 0.04])
    _, b_out, _ = lattice_intro.trim_chaotic_section_lead(
        prev, sec_outlier, reg_20, reg_20[::4], tol_sec=0.035, min_inlier_fraction=0.75
    )
    assert b_out.size == 17

    # Jittered leading 4 beats (+0.05s > 0.035s, <= loose_tol 0.077s) before 12
    # exact beats (12/16 = 0.75 < 0.85) stays untrimmed via loose-tol fallback
    # (reverting loose-tol fallback trims all 4 leading beats!)
    jittered_sec = np.concatenate([reg_bt[:4] + 0.05, reg_bt[4:]])
    pj, bj, dj = lattice_intro.trim_chaotic_section_lead(
        prev, jittered_sec, reg_bt, reg_db, tol_sec=0.035
    )
    assert pj is prev and bj is reg_bt and dj is reg_db
