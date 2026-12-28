from __future__ import annotations

import pathlib
import wave

import numpy as np
import pytest

from stepcovnet.e2e_eval import scoring
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2 import constants
from stepcovnet.stage2.evaluation import sampling


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _write_wav(path: pathlib.Path, y: np.ndarray, sr: int = 22050) -> pathlib.Path:
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_verifier_config_validation_and_zero_threshold_boundary() -> None:
    dcfg = musicality_verifier.MusicalityVerifierConfig().validated()
    assert dcfg.w_hold_sustain == pytest.approx(0.8)
    assert dcfg.w_s2a_hold_f1 == pytest.approx(0.2)
    cfg = musicality_verifier.MusicalityVerifierConfig(
        best_of_n=8, max_fast_single_jack_pct=0.0, max_two_panel_trill_rate=0.0
    ).validated()
    assert cfg.best_of_n == 8
    # 0.0 thresholds must pass on clean/empty charts (strict > check).
    sc_empty = musicality_verifier.score_candidate_musicality([], [], config=cfg)
    assert sc_empty.guardrails_pass
    for bad_kw in (
        {"best_of_n": 0},
        {"best_of_n": True},
        {"best_of_n": 1.5},
        {"seed_stride": 0},
        {"seed_stride": False},
        {"max_same_panel_streak": 0},
        {"max_same_panel_streak": 6.5},
        {"z_clip": True},
        {"w_logp": float("nan")},
        {"w_logp": True},
        {"min_motif_k4_lift": True},
        {"fast_jack_ms": 0.0},
        {"max_fast_single_jack_pct": -1.0},
        {"max_two_panel_trill_rate": 1.5},
    ):
        with pytest.raises(ValueError):
            musicality_verifier.MusicalityVerifierConfig(**bad_kw).validated()  # type: ignore[arg-type]


def test_verifier_scores_smooth_vs_wandering_nan_safety_and_guardrails() -> None:
    times = np.arange(20, dtype=np.float64) * 0.25
    beats = times * 2.0

    wandering_codes = np.asarray(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001")] * 5,
        dtype=np.int64,
    )
    clean_codes = np.asarray(
        [
            _code("1000"),
            _code("0001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1000"),
            _code("0001"),
            _code("0110"),
        ]
        * 2,
        dtype=np.int64,
    )
    viol_codes = clean_codes.copy()
    viol_codes[3] = _code("3000")

    # Fast jack (when enabled) & streak (>6) guardrail failure.
    fast_t = np.arange(14, dtype=np.float64) * 0.10
    fast_c = np.asarray([_code("1000")] * 7 + [_code("0001")] * 7, dtype=np.int64)
    sc_fast = musicality_verifier.score_candidate_musicality(
        fast_c,
        fast_t,
        config=musicality_verifier.MusicalityVerifierConfig(
            max_fast_single_jack_pct=3.0
        ),
    )
    assert not sc_fast.guardrails_pass
    assert any("fast_jack" in f for f in sc_fast.guardrail_failures)
    assert any("streak" in f for f in sc_fast.guardrail_failures)

    # Trill guardrail failure.
    trill_c = np.asarray([_code("1000"), _code("0001")] * 8, dtype=np.int64)
    sc_trill = musicality_verifier.score_candidate_musicality(trill_c, times[:16])
    assert not sc_trill.guardrails_pass
    assert any("trill" in f for f in sc_trill.guardrail_failures)

    # 3/4-panel hands and hold+jumps fail the default 2-foot guardrail; release+jump passes.
    hand_c = np.asarray(
        [_code("2000"), _code("0110"), _code("3000"), _code("1110"), _code("1111")],
        dtype=np.int64,
    )
    sc_hand = musicality_verifier.score_candidate_musicality(hand_c, times[:5])
    assert not sc_hand.guardrails_pass
    assert sc_hand.n_hands == 3
    assert "hands(3)" in sc_hand.guardrail_failures
    sc_hand_off = musicality_verifier.score_candidate_musicality(
        hand_c,
        times[:5],
        config=musicality_verifier.MusicalityVerifierConfig(require_zero_hands=False),
    )
    assert sc_hand_off.guardrails_pass
    rel_jmp_c = np.asarray(
        [_code("2000"), _code("3110"), _code("0001"), _code("1000")], dtype=np.int64
    )
    sc_rel = musicality_verifier.score_candidate_musicality(rel_jmp_c, times[:4])
    assert sc_rel.guardrails_pass
    assert sc_rel.n_hands == 0
    # Two-holds + tap also triggers hands(1) guardrail, and Best-of-N selects a
    # lower-logp 0-hand candidate over a higher-logp 1-hand candidate.
    two_h_tap = np.asarray(
        [_code("2002"), _code("0100"), _code("3003"), _code("0010")], dtype=np.int64
    )
    sc_2h = musicality_verifier.score_candidate_musicality(two_h_tap, times[:4])
    assert not sc_2h.guardrails_pass
    assert sc_2h.n_hands == 1
    win_2f, _ = musicality_verifier.select_best_musicality_candidate(
        [(times[:4], two_h_tap), (times[:4], rel_jmp_c)],
        mean_step_logps=[-0.1, -5.0],
    )
    assert win_2f == 1

    # NaN timestamps/beats and extreme logp are filtered/clamped cleanly.
    sc_nan_row = musicality_verifier.score_candidate_musicality(
        np.concatenate([clean_codes, [_code("1000")]]),
        np.concatenate([times, [float("nan")]]),
        beats=np.concatenate([beats, [float("inf")]]),
        mean_step_logp=-1e9,
    )
    assert sc_nan_row.mean_step_logp == -20.0
    assert np.isfinite(sc_nan_row.score)
    assert sc_nan_row.guardrails_pass

    win_idx, scores = musicality_verifier.select_best_musicality_candidate(
        [
            (times, wandering_codes),
            (times, clean_codes),
            (times, viol_codes),
        ],
        beats_per_candidate=[beats, beats, beats],
        mean_step_logps=[-0.8, -0.8, -0.1],
    )
    assert win_idx == 1
    assert scores[1].guardrails_pass
    assert not scores[2].guardrails_pass
    assert scores[2].n_violations > 0
    assert scores[1].score > scores[0].score

    # Exact tie deterministically keeps baseline candidate 0.
    tie_idx, _ = musicality_verifier.select_best_musicality_candidate(
        [(times, clean_codes), (times, clean_codes)],
        beats_per_candidate=[beats, beats],
        mean_step_logps=[-0.7, -0.7],
    )
    assert tie_idx == 0

    # Missing/NaN/-inf mean_step_logp must NEVER outscore negative finite peers.
    lp_idx, lp_scores = musicality_verifier.select_best_musicality_candidate(
        [
            (times, clean_codes),
            (times, clean_codes),
            (times, clean_codes),
            (times, clean_codes),
        ],
        beats_per_candidate=[beats] * 4,
        mean_step_logps=[None, float("nan"), -float("inf"), -0.5],
        config=musicality_verifier.MusicalityVerifierConfig(w_logp=1.0),
    )
    assert lp_idx == 3
    assert lp_scores[3].score >= lp_scores[0].score
    assert lp_scores[3].score >= lp_scores[1].score
    assert lp_scores[3].score > lp_scores[2].score

    # Exact Klein-4 invariance + unsorted timestamp parity.
    base_sc = musicality_verifier.score_candidate_musicality(
        clean_codes, times, beats=beats, mean_step_logp=-0.65
    )
    rev_sc = musicality_verifier.score_candidate_musicality(
        clean_codes[::-1], times[::-1], beats=beats[::-1], mean_step_logp=-0.65
    )
    assert rev_sc.score == pytest.approx(base_sc.score, abs=1e-12)
    for mode in constants.MIRROR_MODES:
        mir = np.asarray([int(constants.MIRROR_TABLES[mode, c]) for c in clean_codes])
        mir_sc = musicality_verifier.score_candidate_musicality(
            mir, times, beats=beats, mean_step_logp=-0.65
        )
        assert mir_sc.score == pytest.approx(base_sc.score, abs=1e-9)
        assert mir_sc.guardrails_pass == base_sc.guardrails_pass


def test_verifier_audio_reward_anti_gaming_and_cache(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    dur = 12.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
    for ts, te in ((1.0, 1.8), (3.0, 3.8), (5.0, 5.8)):
        m = (t >= ts) & (t <= te)
        y[m] += 0.55 * np.sin(2.0 * np.pi * 440.0 * t[m])
    rng = np.random.default_rng(7)
    burst = rng.standard_normal(int(0.04 * sr)).astype(np.float32) * 0.8
    for jt in (7.0, 8.0, 9.0, 10.0):
        i0 = int(round(jt * sr))
        y[i0 : i0 + len(burst)] += burst

    wav = _write_wav(tmp_path / "song.wav", y, sr=sr)
    assert musicality_verifier.resolve_cached_musicality_audio(None) is None
    f_uncached = musicality_verifier.resolve_cached_musicality_audio(wav)
    assert f_uncached is not None
    with scoring.musicality_audio_cache_scope() as cache:
        f1 = musicality_verifier.resolve_cached_musicality_audio(wav)
        f2 = musicality_verifier.resolve_cached_musicality_audio(
            wav.parent / "." / wav.name
        )
        assert f1 is f2
        assert len(cache) == 1

    times = np.array(
        [
            0.5,
            1.0,
            1.8,
            2.2,
            2.6,
            3.0,
            3.8,
            4.2,
            4.6,
            5.0,
            5.8,
            6.2,
            6.6,
            7.0,
            7.4,
            7.8,
            8.0,
            8.4,
            8.8,
            9.0,
            9.4,
            9.8,
            10.0,
            10.4,
        ],
        dtype=np.float64,
    )
    beats = times * 2.0
    good_c = np.array(
        [
            _code("1000"),
            _code("2000"),
            _code("3000"),
            _code("0100"),
            _code("0010"),
            _code("2000"),
            _code("3000"),
            _code("0001"),
            _code("1000"),
            _code("2000"),
            _code("3000"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0001"),
            _code("1000"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0001"),
            _code("1000"),
            _code("1001"),
            _code("0100"),
        ],
        dtype=np.int64,
    )
    bad_jump_c = good_c.copy()
    for idx in (13, 16, 19, 22):
        bad_jump_c[idx] = _code("0001")
    for idx in (3, 4, 7, 8):
        bad_jump_c[idx] = _code("1001")
    # Candidate dropping all jumps must fail jump_accent(missing) when peers have jumps.
    no_jump_c = good_c.copy()
    for idx in (13, 16, 19, 22):
        no_jump_c[idx] = _code("0001")

    strict_cfg = musicality_verifier.MusicalityVerifierConfig(
        min_jump_accent_lift=0.0, score_mode="raw"
    )
    win_idx, scores = musicality_verifier.select_best_musicality_candidate(
        [(times, bad_jump_c), (times, no_jump_c), (times, good_c)],
        beats_per_candidate=[beats, beats, beats],
        audio_features=f1,
        config=strict_cfg,
    )
    assert win_idx == 2
    assert scores[2].guardrails_pass
    assert not scores[0].guardrails_pass
    assert any("jump_accent" in f for f in scores[0].guardrail_failures)
    assert not scores[1].guardrails_pass
    assert "jump_accent(missing)" in scores[1].guardrail_failures
    assert scores[2].metrics.hold_sustain_db is not None
    assert scores[2].metrics.hold_sustain_db > 4.0

    # Default Z-score mode picks good_c (loud sustained holds) over no_hold_c (0 holds) cleanly.
    no_hold_good = good_c.copy()
    for idx in (1, 2, 5, 6, 9, 10):
        no_hold_good[idx] = _code("0100") if idx % 2 else _code("0010")
    z_win, z_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, no_hold_good), (times, good_c)],
        beats_per_candidate=[beats, beats],
        audio_features=f1,
        mean_step_logps=[-0.8, -0.8],
    )
    assert z_win == 1
    assert z_scores[1].score > z_scores[0].score

    # Dropping holds to trigger None must NOT outscore a negative hold_sustain_db peer.
    neg_times = np.array(
        [
            0.5,
            1.0,
            1.8,
            2.2,
            2.9,
            3.0,
            3.8,
            4.2,
            4.9,
            5.0,
            5.8,
            6.2,
            6.9,
            7.0,
            7.4,
            7.8,
            8.0,
            8.4,
            8.8,
            9.0,
            9.4,
            9.8,
            10.0,
            10.4,
        ],
        dtype=np.float64,
    )
    neg_beats = neg_times * 2.0
    neg_hold_c = np.array(
        [
            _code("1000"),
            _code("1000"),
            _code("0100"),
            _code("2000"),
            _code("3000"),
            _code("0010"),
            _code("0001"),
            _code("2000"),
            _code("3000"),
            _code("0100"),
            _code("0010"),
            _code("2000"),
            _code("3000"),
            _code("1001"),
            _code("0001"),
            _code("1000"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0001"),
            _code("1000"),
            _code("1001"),
            _code("0100"),
        ],
        dtype=np.int64,
    )
    no_hold_c = neg_hold_c.copy()
    for idx in (3, 4, 7, 8, 11, 12):
        no_hold_c[idx] = _code("0100") if idx % 2 else _code("0010")
    _, neg_scores = musicality_verifier.select_best_musicality_candidate(
        [(neg_times, neg_hold_c), (neg_times, no_hold_c)],
        beats_per_candidate=[neg_beats, neg_beats],
        audio_features=f1,
    )
    assert neg_scores[0].metrics.hold_sustain_db is not None
    assert neg_scores[0].metrics.hold_sustain_db < -2.0
    assert neg_scores[1].metrics.hold_sustain_db is None
    assert neg_scores[1].score <= neg_scores[0].score + 1e-6

    # Stage-2A bidirectional coherence stats (4-kind log-prob + col-4 hold_active) & Klein-4 invariance.
    s2a_post = np.tile(
        np.array([-0.15, -2.5, -2.5, -4.0, -3.0], dtype=np.float32),
        (times.size, 1),
    )
    for hs_i in (1, 5, 9):
        s2a_post[hs_i] = np.array([-3.0, -3.0, -0.10, -4.0, 3.0], dtype=np.float32)
    for he_i in (2, 6, 10):
        s2a_post[he_i] = np.array([-3.0, -3.0, -4.0, -0.10, -3.0], dtype=np.float32)
    s2a_good = musicality_verifier.compute_stage2a_candidate_stats(
        good_c, times, orig_onsets=times, stage2a_posteriors=s2a_post
    )
    assert s2a_good is not None
    assert s2a_good.kind_logp > -1.0
    assert s2a_good.hold_active_logp is not None and s2a_good.hold_active_logp > -0.5
    # Exact Klein-4 invariance for all Stage-2A stats including soft_jump_f1 & soft_hold_f1.
    for mode in constants.MIRROR_MODES:
        mir = np.asarray([int(constants.MIRROR_TABLES[mode, c]) for c in good_c])
        s2a_mir = musicality_verifier.compute_stage2a_candidate_stats(
            mir, times, orig_onsets=times, stage2a_posteriors=s2a_post
        )
        assert s2a_mir is not None
        assert s2a_mir.kind_logp == pytest.approx(s2a_good.kind_logp, abs=1e-12)
        assert s2a_mir.kind_cal_l1 == pytest.approx(s2a_good.kind_cal_l1, abs=1e-12)
        assert s2a_mir.hold_active_logp == pytest.approx(
            s2a_good.hold_active_logp, abs=1e-12
        )
        assert s2a_mir.soft_jump_f1 == pytest.approx(s2a_good.soft_jump_f1, abs=1e-12)
        assert s2a_mir.soft_hold_f1 == pytest.approx(s2a_good.soft_hold_f1, abs=1e-12)
    # Candidate matching Stage-2A holds/kinds beats tap-only candidate under Z-score mode.
    taps_only = np.full(times.size, _code("1000"), dtype=np.int64)
    taps_only[1::2] = _code("0001")
    s2a_win, s2a_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, taps_only), (times, good_c)],
        beats_per_candidate=[beats, beats],
        orig_onsets=times,
        stage2a_posteriors=s2a_post,
    )
    assert s2a_win == 1
    assert s2a_scores[1].s2a_stats is not None
    assert s2a_scores[1].score > s2a_scores[0].score

    # Unsorted orig_onsets must permute stage2a_posteriors identically (H1 regression test).
    perm = np.arange(times.size - 1, -1, -1, dtype=np.int64)
    s2a_unsorted = musicality_verifier.compute_stage2a_candidate_stats(
        good_c,
        times,
        orig_onsets=times[perm],
        stage2a_posteriors=s2a_post[perm],
    )
    assert s2a_unsorted is not None
    assert s2a_unsorted.kind_logp == pytest.approx(s2a_good.kind_logp, abs=1e-12)
    assert s2a_unsorted.kind_cal_l1 == pytest.approx(s2a_good.kind_cal_l1, abs=1e-12)
    assert s2a_unsorted.hold_active_logp == pytest.approx(
        s2a_good.hold_active_logp, abs=1e-12
    )
    assert s2a_unsorted.soft_jump_f1 == pytest.approx(s2a_good.soft_jump_f1, abs=1e-12)
    assert s2a_unsorted.soft_hold_f1 == pytest.approx(s2a_good.soft_hold_f1, abs=1e-12)

    # Subset timestamp mapping + out-of-tolerance mismatch returns None (M1).
    sub_idx = np.arange(0, times.size, 2, dtype=np.int64)
    s2a_sub = musicality_verifier.compute_stage2a_candidate_stats(
        good_c[sub_idx],
        times[sub_idx],
        orig_onsets=times,
        stage2a_posteriors=s2a_post[:, :4],
    )
    assert s2a_sub is not None
    assert s2a_sub.hold_active_logp is None
    assert (
        musicality_verifier.compute_stage2a_candidate_stats(
            good_c[:3],
            np.array([99.0, 100.0, 101.0]),
            orig_onsets=times,
            stage2a_posteriors=s2a_post,
        )
        is None
    )
    # Equal-length out-of-tolerance mismatch also returns None (M1).
    assert (
        musicality_verifier.compute_stage2a_candidate_stats(
            good_c,
            times + 1e-4,
            orig_onsets=times,
            stage2a_posteriors=s2a_post,
        )
        is None
    )
    # Near-zero Stage-2A jump mass returns soft_jump_f1=None for BOTH 0-jump and 1-jump (MEDIUM-1).
    zero_jmp_post = np.tile(
        np.array([-0.01, -20.0, -20.0, -20.0, -5.0], dtype=np.float32),
        (times.size, 1),
    )
    st_z0 = musicality_verifier.compute_stage2a_candidate_stats(
        taps_only, times, orig_onsets=times, stage2a_posteriors=zero_jmp_post
    )
    st_z1 = musicality_verifier.compute_stage2a_candidate_stats(
        good_c, times, orig_onsets=times, stage2a_posteriors=zero_jmp_post
    )
    assert (
        st_z0 is not None and st_z0.soft_jump_f1 is None and st_z0.soft_hold_f1 is None
    )
    assert (
        st_z1 is not None and st_z1.soft_jump_f1 is None and st_z1.soft_hold_f1 is None
    )

    # Soft Jump F1 rewards placing jumps at high-p_jump steps over 0-jump or spam-jump peers.
    s2a_jmp = np.tile(
        np.array([-0.05, -4.0, -5.0, -5.0, -3.0], dtype=np.float32),
        (times.size, 1),
    )
    for j_i in (13, 16, 19, 22):
        s2a_jmp[j_i] = np.array([-3.0, -0.05, -5.0, -5.0, -3.0], dtype=np.float32)
    spam_jump = np.full(times.size, _code("1001"), dtype=np.int64)
    st_good_j = musicality_verifier.compute_stage2a_candidate_stats(
        good_c, times, orig_onsets=times, stage2a_posteriors=s2a_jmp
    )
    st_none_j = musicality_verifier.compute_stage2a_candidate_stats(
        taps_only, times, orig_onsets=times, stage2a_posteriors=s2a_jmp
    )
    st_spam_j = musicality_verifier.compute_stage2a_candidate_stats(
        spam_jump, times, orig_onsets=times, stage2a_posteriors=s2a_jmp
    )
    assert st_good_j is not None and st_none_j is not None and st_spam_j is not None
    assert st_good_j.soft_jump_f1 is not None
    assert st_none_j.soft_jump_f1 is not None
    assert st_spam_j.soft_jump_f1 is not None
    assert st_good_j.soft_jump_f1 > st_spam_j.soft_jump_f1 > st_none_j.soft_jump_f1
    # Selecting with w_s2a_jump_f1 > 0 picks aligned jumps over both 0-jump and spam-jump.
    jf_win, _ = musicality_verifier.select_best_musicality_candidate(
        [(times, taps_only), (times, spam_jump), (times, good_c)],
        beats_per_candidate=[beats, beats, beats],
        orig_onsets=times,
        stage2a_posteriors=s2a_jmp,
        config=musicality_verifier.MusicalityVerifierConfig(
            w_s2a_jump_f1=1.0,
            w_logp=0.0,
            w_s2a_kind_logp=0.0,
            w_s2a_hold_active_logp=0.0,
            w_hold_sustain=0.0,
            w_pitch_lift=0.0,
            w_staircase=0.0,
            max_same_panel_streak=100,
            max_two_panel_trill_rate=1.0,
        ),
    )
    assert jf_win == 2

    # Strict missing-metric anti-gaming for N=2 ([None, -0.5]) and min_motif_k4_lift (M2/M3).
    lp2_win, lp2_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, good_c), (times, good_c)],
        beats_per_candidate=[beats, beats],
        mean_step_logps=[None, -0.5],
        config=musicality_verifier.MusicalityVerifierConfig(w_logp=1.0),
    )
    assert lp2_win == 1
    assert lp2_scores[1].score > lp2_scores[0].score
    # min_motif_k4_lift missing-metric guardrail (M2): repeating + contrasting 2-bar phrases guarantee non-None lift.
    rep_sr = 22050
    bar_s = 2.0
    t_bar = np.arange(int(rep_sr * bar_s), dtype=np.float32) / float(rep_sr)
    bar_a = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_bar)
    bar_b = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_bar)
    bar_c = 0.5 * np.sin(2.0 * np.pi * 329.63 * t_bar)
    # 2-bar blocks: [AA, BB, AA, BB, CC, AA] -> both matching (AA<->AA) and contrasting (AA<->BB/CC) pairs.
    seq_bars = [
        bar_a,
        bar_a,
        bar_b,
        bar_b,
        bar_a,
        bar_a,
        bar_b,
        bar_b,
        bar_c,
        bar_c,
        bar_a,
        bar_a,
    ]
    n_bars = len(seq_bars)
    rep_y = np.concatenate(seq_bars)
    rep_wav = _write_wav(tmp_path / "motif_song.wav", rep_y, sr=rep_sr)
    rep_f = musicality_verifier.resolve_cached_musicality_audio(rep_wav)
    assert rep_f is not None
    rep_times = np.arange(n_bars * 4, dtype=np.float64) * 0.5
    rep_beats = np.arange(n_bars * 4, dtype=np.float64)
    rep_codes = np.tile(
        np.array(
            [_code("1000"), _code("0100"), _code("0010"), _code("0001")],
            dtype=np.int64,
        ),
        n_bars,
    )
    motif_cfg = musicality_verifier.MusicalityVerifierConfig(
        min_motif_k4_lift=-1.0,
        max_same_panel_streak=100,
        max_two_panel_trill_rate=1.0,
    )
    m_win, m_scores = musicality_verifier.select_best_musicality_candidate(
        [(rep_times[:2], rep_codes[:2]), (rep_times, rep_codes)],
        beats_per_candidate=[rep_beats[:2], rep_beats],
        audio_features=rep_f,
        config=motif_cfg,
    )
    assert m_scores[1].metrics.motif_k4_lift is not None
    assert m_scores[0].metrics.motif_k4_lift is None
    assert m_win == 1
    assert "motif_lift(missing)" in m_scores[0].guardrail_failures

    # Ensemble soft_jump_f1 and soft_hold_f1 verifier weights select aligned candidates over None/0.
    ens_stats = [
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=0.10, soft_hold_f1=0.10
        ),
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=None, soft_hold_f1=None
        ),
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=0.85, soft_hold_f1=0.80
        ),
    ]
    ens_win, ens_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, good_c)] * 3,
        beats_per_candidate=[beats] * 3,
        mean_step_logps=ens_stats,
        config=musicality_verifier.MusicalityVerifierConfig(
            w_logp=0.0,
            w_s2a_kind_logp=0.0,
            w_s2a_hold_active_logp=0.0,
            w_s2a_jump_f1=0.0,
            w_s2a_hold_f1=0.0,
            w_hold_sustain=0.0,
            w_pitch_lift=0.0,
            w_staircase=0.0,
            w_ens_jump_f1=0.6,
            w_ens_hold_f1=0.4,
        ),
    )
    assert ens_win == 2
    assert ens_scores[2].score > ens_scores[0].score > ens_scores[1].score

    # Isolated w_s2a_hold_f1 selects hold-aligned candidate over tap-only peer.
    hf_win, hf_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, taps_only), (times, good_c)],
        beats_per_candidate=[beats, beats],
        orig_onsets=times,
        stage2a_posteriors=s2a_post,
        config=musicality_verifier.MusicalityVerifierConfig(
            w_s2a_hold_f1=1.0,
            w_logp=0.0,
            w_s2a_kind_logp=0.0,
            w_s2a_hold_active_logp=0.0,
            w_s2a_jump_f1=0.0,
            w_hold_sustain=0.0,
            w_pitch_lift=0.0,
            w_staircase=0.0,
        ),
    )
    assert hf_win == 1
    assert hf_scores[1].score > hf_scores[0].score

    # Out-of-range & NaN soft_*_f1 values clip cleanly to [0, 1] and do not outscore 1.0.
    clip_stats = [
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=1.0, soft_hold_f1=0.5
        ),
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=99.0, soft_hold_f1=0.5
        ),
        sampling.CandidateLogpStats(
            -0.7, -0.3, 0.0, 0.05, soft_jump_f1=float("nan"), soft_hold_f1=-5.0
        ),
    ]
    c_win, c_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, good_c)] * 3,
        beats_per_candidate=[beats] * 3,
        mean_step_logps=clip_stats,
        config=musicality_verifier.MusicalityVerifierConfig(
            w_logp=0.0,
            w_s2a_kind_logp=0.0,
            w_s2a_hold_active_logp=0.0,
            w_s2a_jump_f1=0.0,
            w_s2a_hold_f1=0.0,
            w_hold_sustain=0.0,
            w_pitch_lift=0.0,
            w_staircase=0.0,
            w_ens_jump_f1=1.0,
            w_ens_hold_f1=0.5,
        ),
    )
    assert c_win == 0
    assert c_scores[0].score == pytest.approx(c_scores[1].score)
    assert c_scores[0].score > c_scores[2].score

    # N=1 in zscore mode falls back cleanly to raw finite score.
    n1_idx, n1_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, good_c)],
        beats_per_candidate=[beats],
        mean_step_logps=[-0.6],
    )
    assert n1_idx == 0 and np.isfinite(n1_scores[0].score)

    # Near-tie 1e-8 fp/bf16 jitter is suppressed by sd_floor=1e-5 so baseline index 0 wins.
    jit_idx, jit_scores = musicality_verifier.select_best_musicality_candidate(
        [(times, good_c), (times, good_c)],
        beats_per_candidate=[beats, beats],
        mean_step_logps=[-0.5, -0.5 + 1e-8],
        config=musicality_verifier.MusicalityVerifierConfig(
            w_logp=1.0,
            w_s2a_kind_logp=0.0,
            w_s2a_hold_active_logp=0.0,
            w_s2a_jump_f1=0.0,
            w_s2a_hold_f1=0.0,
            w_hold_sustain=0.0,
            w_pitch_lift=0.0,
            w_staircase=0.0,
        ),
    )
    assert jit_idx == 0
    assert jit_scores[0].score == pytest.approx(jit_scores[1].score)

    # Length mismatch & empty candidate validation.
    with pytest.raises(ValueError, match="times_sec"):
        musicality_verifier.score_candidate_musicality([1, 4], [0.0])
    with pytest.raises(ValueError, match="beats"):
        musicality_verifier.score_candidate_musicality([1, 4], [0.0, 0.5], beats=[0.0])
    with pytest.raises(ValueError, match="non-empty"):
        musicality_verifier.select_best_musicality_candidate([])
    with pytest.raises(ValueError, match="beats_per_candidate"):
        musicality_verifier.select_best_musicality_candidate(
            [(times, good_c)], beats_per_candidate=[]
        )
    with pytest.raises(ValueError, match="mean_step_logps"):
        musicality_verifier.select_best_musicality_candidate(
            [(times, good_c)], mean_step_logps=[]
        )

    # Edge branches for MusicalityVerifierConfig, _clip, resolve_cached_musicality_audio disk_dir,
    # non-finite/unsorted times with beats=None, min_motif_k4_lift guardrail, and musicality_s2a.
    from stepcovnet.musicality import s2a as musicality_s2a

    with pytest.raises(ValueError, match="score_mode"):
        musicality_verifier.MusicalityVerifierConfig(score_mode="bad").validated()
    assert musicality_verifier._clip(float("nan"), (-1.0, 1.0)) == 0.0
    assert musicality_s2a._clip(float("nan"), (-20.0, 0.0)) == -20.0

    # resolve_cached_musicality_audio with active disk cache dir.
    import tempfile

    with tempfile.TemporaryDirectory() as tmpd:
        wav_d = pathlib.Path(tmpd) / "tone.wav"
        _write_wav(
            wav_d,
            (
                0.2
                * np.sin(
                    2.0 * np.pi * 440.0 * np.arange(4410, dtype=np.float32) / 22050.0
                )
            ).astype(np.float32),
            sr=22050,
        )
        with scoring.musicality_audio_cache_scope(cache_dir=tmpd):
            af_disk = musicality_verifier.resolve_cached_musicality_audio(wav_d)
        assert af_disk is not None

    # Non-finite and unsorted times_sec with beats=None.
    res_nf_nb = musicality_verifier.score_candidate_musicality(
        [1, 4, 16, 64],
        [1.0, float("nan"), 0.0, 0.5],
        beats=None,
    )
    assert res_nf_nb.guardrails_pass

    # min_motif_k4_lift guardrail failure branch (reusing repeating-bar rep_audio fixture above).
    res_motif_fail = musicality_verifier.score_candidate_musicality(
        rep_codes,
        rep_times,
        beats=rep_beats,
        audio_features=rep_f,
        config=musicality_verifier.MusicalityVerifierConfig(min_motif_k4_lift=2.0),
    )
    assert any(f.startswith("motif_lift(") for f in res_motif_fail.guardrail_failures)

    # musicality_s2a defensive guards.
    p4_ok = np.zeros((3, 4), dtype=np.float64)
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([1, 4], dtype=np.int64),
            np.array([0.0, 0.5], dtype=np.float64),
            stage2a_posteriors=np.zeros((2, 2), dtype=np.float64),
        )
        is None
    )
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([1, 4], dtype=np.int64),
            np.array([0.0, 0.5], dtype=np.float64),
            orig_onsets=np.array([0.0, 0.5], dtype=np.float64),
            stage2a_posteriors=p4_ok,
        )
        is None
    )
    # Non-finite orig_onsets filtered cleanly (subset still matches, and all-non-finite -> None).
    s2a_fin = musicality_s2a.compute_stage2a_candidate_stats(
        np.array([1, 4], dtype=np.int64),
        np.array([0.0, 0.5], dtype=np.float64),
        orig_onsets=np.array([0.0, float("nan"), 0.5], dtype=np.float64),
        stage2a_posteriors=p4_ok,
    )
    assert s2a_fin is not None
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([1], dtype=np.int64),
            np.array([0.0], dtype=np.float64),
            orig_onsets=np.array([float("nan"), float("inf")], dtype=np.float64),
            stage2a_posteriors=np.zeros((2, 4), dtype=np.float64),
        )
        is None
    )
    # Timestamp mismatch > 1e-6 -> None.
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([1], dtype=np.int64),
            np.array([0.25], dtype=np.float64),
            orig_onsets=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            stage2a_posteriors=p4_ok,
        )
        is None
    )
    # orig_onsets=None with times_sec.size != post.shape[0] -> None.
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([1, 4], dtype=np.int64),
            np.array([0.0, 0.5], dtype=np.float64),
            stage2a_posteriors=p4_ok,
        )
        is None
    )
    # All-blank arrow_codes=0 -> valid mask empty -> None.
    assert (
        musicality_s2a.compute_stage2a_candidate_stats(
            np.array([0, 0], dtype=np.int64),
            np.array([0.0, 0.5], dtype=np.float64),
            stage2a_posteriors=np.zeros((2, 4), dtype=np.float64),
        )
        is None
    )


def test_verifier_default_jack_guardrails_hold_jacks_and_klein4() -> None:
    """Default verifier rejects fast jacks (>3%), hold fast jacks (>2), 450ms jack spam (>15%), and dpj (>25%)."""
    dcfg = musicality_verifier.MusicalityVerifierConfig().validated()
    assert dcfg.max_fast_single_jack_pct == pytest.approx(3.0)
    assert dcfg.max_hold_fast_jacks == 2
    assert dcfg.max_single_jack_450_pct == pytest.approx(15.0)
    assert dcfg.max_diff_pitch_jack_rate == pytest.approx(0.25)

    for bad_kw in (
        {"max_hold_fast_jacks": True},
        {"max_hold_fast_jacks": -1},
        {"max_hold_fast_jacks": 1.5},
        {"max_single_jack_450_pct": True},
        {"max_single_jack_450_pct": -1.0},
        {"max_single_jack_450_pct": float("nan")},
        {"max_diff_pitch_jack_rate": True},
        {"max_diff_pitch_jack_rate": -0.1},
        {"max_diff_pitch_jack_rate": 1.2},
    ):
        with pytest.raises(ValueError):
            musicality_verifier.MusicalityVerifierConfig(**bad_kw).validated()  # type: ignore[arg-type]

    # Hold on D while tapping L 4x at 172ms -> 3 fast hold jacks, then pure-3 release clears hold.
    codes_hj = np.array(
        [
            _code("0200"),
            _code("1000"),
            _code("1000"),
            _code("1000"),
            _code("1000"),
            _code("0300"),
            _code("0001"),
            _code("0001"),
            _code("0100"),
            _code("0010"),
        ],
        dtype=np.int64,
    )
    times_hj = np.array(
        [0.0, 0.172, 0.344, 0.516, 0.688, 0.750, 0.860, 1.032, 1.204, 1.376],
        dtype=np.float64,
    )
    sc_hj = musicality_verifier.score_candidate_musicality(codes_hj, times_hj)
    assert sc_hj.hold_fast_jacks == 3
    assert not sc_hj.guardrails_pass
    assert any(f.startswith("hold_fast_jack(") for f in sc_hj.guardrail_failures)
    assert any(f.startswith("fast_jack(") for f in sc_hj.guardrail_failures)
    assert any(f.startswith("single_jack_450(") for f in sc_hj.guardrail_failures)
    # Exact Klein-4 invariance of hold_fast_jacks and single_jack_450_pct.
    for mode in constants.MIRROR_MODES:
        mir = np.asarray([int(constants.MIRROR_TABLES[mode, c]) for c in codes_hj])
        sc_m = musicality_verifier.score_candidate_musicality(mir, times_hj)
        assert sc_m.hold_fast_jacks == sc_hj.hold_fast_jacks
        assert sc_m.single_jack_450_pct == pytest.approx(sc_hj.single_jack_450_pct)

    # Pure 200ms (>180ms) jack spam (>15% at <=450ms) fails single_jack_450 even with 0 fast jacks.
    codes_200 = np.array(
        [_code("1000")] * 4 + [_code("0001")] * 4 + [_code("0100"), _code("0010")] * 4,
        dtype=np.int64,
    )
    times_200 = np.arange(codes_200.size, dtype=np.float64) * 0.200
    sc_200 = musicality_verifier.score_candidate_musicality(codes_200, times_200)
    assert sc_200.fast_single_jack_pct == 0.0
    assert sc_200.hold_fast_jacks == 0
    assert sc_200.single_jack_450_pct > 15.0
    assert not sc_200.guardrails_pass
    assert any(f.startswith("single_jack_450(") for f in sc_200.guardrail_failures)

    # Non-finite timestamp inside _fast_single_jack_stats is skipped cleanly; single-row returns 0.
    assert musicality_verifier._fast_single_jack_stats(
        np.array([_code("1000"), _code("1000")], dtype=np.int64),
        np.array([0.0, float("nan")], dtype=np.float64),
        fast_jack_ms=180.0,
    ) == (0.0, 0, 0.0)

    # diff_pitch_jack_rate guardrail failure branch (> 0.25 with alternating chroma).
    sr = 22050
    hop = 220
    n_fr = 500
    chroma = np.zeros((12, n_fr), dtype=np.float32)
    times_dp = np.arange(16, dtype=np.float64) * 0.25
    for idx_t, t_s in enumerate(times_dp):
        f0 = int(round(t_s * sr / hop))
        chroma[idx_t % 12, f0 : min(n_fr, f0 + 20)] = 1.0
    af_dp = musicality_verifier.musicality_audio.MusicalityAudioFeatures(
        chroma=chroma,
        onset_z=np.zeros(n_fr, dtype=np.float32),
        rms_db=np.zeros(n_fr, dtype=np.float32),
        sr=sr,
        hop_length=hop,
    )
    codes_dp = np.array(
        [_code("1000"), _code("1000"), _code("0100"), _code("0100")] * 4,
        dtype=np.int64,
    )
    sc_dp = musicality_verifier.score_candidate_musicality(
        codes_dp,
        times_dp,
        audio_features=af_dp,
        config=musicality_verifier.MusicalityVerifierConfig(
            max_single_jack_450_pct=None, max_diff_pitch_jack_rate=0.25
        ),
    )
    assert not sc_dp.guardrails_pass
    assert any(f.startswith("diff_pitch_jack(") for f in sc_dp.guardrail_failures)
    # Klein-4 invariance of diff_pitch_jack guardrail + np.bool_ / >100 / np.int64 validation.
    for mode in constants.MIRROR_MODES:
        mir_dp = np.asarray([int(constants.MIRROR_TABLES[mode, c]) for c in codes_dp])
        sc_dp_m = musicality_verifier.score_candidate_musicality(
            mir_dp,
            times_dp,
            audio_features=af_dp,
            config=musicality_verifier.MusicalityVerifierConfig(
                max_single_jack_450_pct=None, max_diff_pitch_jack_rate=0.25
            ),
        )
        assert sc_dp_m.guardrails_pass == sc_dp.guardrails_pass
    assert (
        musicality_verifier.MusicalityVerifierConfig(
            max_hold_fast_jacks=np.int64(2)  # type: ignore[arg-type]
        )
        .validated()
        .max_hold_fast_jacks
        == 2
    )
    for bad_kw2 in (
        {"max_single_jack_450_pct": np.True_},
        {"max_diff_pitch_jack_rate": np.True_},
        {"max_fast_single_jack_pct": 101.0},
        {"max_single_jack_450_pct": 150.0},
    ):
        with pytest.raises(ValueError):
            musicality_verifier.MusicalityVerifierConfig(**bad_kw2).validated()  # type: ignore[arg-type]

    # Anti-gaming diff_pitch_jack (<5 diff-pitch pairs): gamer with 4/4 diff-pitch jacks
    # fails diff_pitch_jack(100.0%) even solo, whereas clean 0-jack candidate with 4 pairs passes.
    gamer_c = np.array(
        [_code("1000"), _code("1000"), _code("1001"), _code("1001")] * 4,
        dtype=np.int64,
    )
    clean0_c = np.array(
        [_code("1000"), _code("0100"), _code("1001"), _code("0110")] * 4,
        dtype=np.int64,
    )
    dp_cfg = musicality_verifier.MusicalityVerifierConfig(
        max_single_jack_450_pct=None, max_diff_pitch_jack_rate=0.25
    )
    sc_gamer_solo = musicality_verifier.score_candidate_musicality(
        gamer_c, times_dp, audio_features=af_dp, config=dp_cfg
    )
    assert sc_gamer_solo.metrics.diff_pitch_jack_rate is None
    assert not sc_gamer_solo.guardrails_pass
    assert "diff_pitch_jack(100.0%)" in sc_gamer_solo.guardrail_failures
    _, dp_grp = musicality_verifier.select_best_musicality_candidate(
        [(times_dp, codes_dp), (times_dp, gamer_c), (times_dp, clean0_c)],
        audio_features=af_dp,
        config=dp_cfg,
    )
    assert dp_grp[0].metrics.diff_pitch_jack_rate is not None
    assert dp_grp[1].metrics.diff_pitch_jack_rate is None
    assert "diff_pitch_jack(100.0%)" in dp_grp[1].guardrail_failures
    assert dp_grp[2].metrics.diff_pitch_jack_rate is None
    assert dp_grp[2].guardrails_pass

    # Direct flavor.compute_fast_single_jack_stats edge cases (clipping, sorting, NaN release, boundaries).
    from stepcovnet.musicality import flavor as flavor_mod

    for bad_ms in (True, np.True_, 0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fast_jack_ms"):
            flavor_mod.compute_fast_single_jack_stats(
                [64, 64], [0.0, 0.1], fast_jack_ms=bad_ms
            )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length mismatch"):
        flavor_mod.compute_fast_single_jack_stats([64, 64], [0.0])
    # Out-of-range -1 clips to 0 (not 255=3333), so open hold stays intact -> 1 hold fast jack.
    assert flavor_mod.compute_fast_single_jack_stats(
        [32, -1, 64, 64], [0.0, 0.05, 0.10, 0.25]
    ) == (pytest.approx(100.0 / 3.0), 1, pytest.approx(100.0 / 3.0))
    # NaN-timestamped release clears open hold (no phantom hold jack) & unsorted finite rows sort cleanly.
    assert flavor_mod.compute_fast_single_jack_stats(
        [32, 48, 64, 64], [0.0, float("nan"), 0.10, 0.25]
    ) == (pytest.approx(100.0 / 3.0), 0, pytest.approx(100.0 / 3.0))
    assert flavor_mod.compute_fast_single_jack_stats([64, 64], [1.0, 0.5]) == (
        0.0,
        0,
        0.0,
    )
    # IEEE-754 decimal boundaries: 1.18 - 1.00 = 0.17999999999999994 is NOT < 180ms; 1.35 - 0.90 IS <= 450ms.
    assert flavor_mod.compute_fast_single_jack_stats([64, 64], [1.00, 1.18]) == (
        0.0,
        0,
        pytest.approx(50.0),
    )
    assert flavor_mod.compute_fast_single_jack_stats([64, 64], [0.90, 1.35]) == (
        0.0,
        0,
        pytest.approx(50.0),
    )
