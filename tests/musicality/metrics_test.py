from __future__ import annotations

import librosa
import numpy as np
import pytest

from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.musicality import metrics as musicality_metrics
from stepcovnet.stage2 import constants


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def test_extract_hold_spans_from_rows_and_codes() -> None:
    rows = [
        (0.0, 0.5, "0030"),
        (1.0, 1.0, "2000"),
        (2.0, 1.5, "0040"),
        (3.0, 2.0, "3000"),
        (4.0, 2.5, "0030"),
        (5.0, 2.5, "0200"),
        (5.0, 2.5, "0300"),
    ]
    assert musicality_metrics.extract_hold_spans_from_rows(
        rows + [(6.0, float("nan"), "2000"), (7.0, float("inf"), "3000")]
    ) == [(1.0, 2.0), (1.5, 2.5)]

    codes = [
        _code("0030"),
        _code("2000"),
        _code("0200"),
        _code("3000"),
        _code("0300"),
        _code("0020"),
        _code("0030"),
        _code("2000"),
    ]
    times = [0.2, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0, float("nan")]
    assert musicality_metrics.extract_hold_spans_from_codes(codes, times) == [
        (1.0, 2.0),
        (1.5, 2.5),
    ]
    assert musicality_metrics.extract_hold_spans_from_codes([], []) == []
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_metrics.extract_hold_spans_from_codes([1, 2], [0.0])


def test_wandering_metrics_detects_long_runs_breaks_and_staircases() -> None:
    stair = [_code("1000"), _code("0100"), _code("0010"), _code("0001")] * 5
    codes = stair + [_code("1001"), _code("1000"), _code("0100"), _code("0100")]
    times = [0.2 * i for i in range(20)] + [4.2, 4.4, 5.5, 5.7]
    max_run, wander_frac, stair_rate = musicality_metrics.compute_wandering_metrics(
        codes, times
    )
    assert max_run == 20
    assert wander_frac == pytest.approx(20.0 / len(codes))
    assert stair_rate == pytest.approx(5.0 / 17.0)
    # Staircase windows must NOT span across jumps, holds, or long rests.
    split_codes = [
        _code("1000"),
        _code("0100"),
        _code("1001"),
        _code("2000"),
        _code("0010"),
        _code("0001"),
    ]
    split_times = [0.0, 0.2, 5.0, 10.0, 20.0, 20.2]
    assert (
        musicality_metrics.compute_wandering_metrics(split_codes, split_times)[2] == 0.0
    )
    # Unsorted inputs and Klein-4 mirrors produce exact invariant wandering metrics.
    rev_c = list(reversed(codes))
    rev_t = list(reversed(times))
    assert musicality_metrics.compute_wandering_metrics(rev_c, rev_t) == (
        max_run,
        pytest.approx(wander_frac),
        pytest.approx(stair_rate),
    )
    for mode in constants.MIRROR_MODES:
        mir = [int(constants.MIRROR_TABLES[mode, c]) for c in codes]
        assert musicality_metrics.compute_wandering_metrics(mir, times) == (
            max_run,
            pytest.approx(wander_frac),
            pytest.approx(stair_rate),
        )

    codes2 = (
        [_code("2000")]
        + [_code("0100"), _code("0010")] * 9
        + [_code("0010")]
        + [_code("1000"), _code("0001")] * 8
    )
    times2 = [0.2 * i for i in range(len(codes2))]
    max_run2, wander2, stair2 = musicality_metrics.compute_wandering_metrics(
        codes2, times2
    )
    assert max_run2 == 18
    assert wander2 == pytest.approx((18.0 + 17.0) / len(codes2))
    assert stair2 == pytest.approx(0.0)

    assert musicality_metrics.compute_wandering_metrics([], []) == (0, 0.0, 0.0)
    assert musicality_metrics.compute_wandering_metrics([_code("1000")], [0.0]) == (
        1,
        0.0,
        0.0,
    )
    # Leading/mid hold-end ("0030"), empty ("0000"), and NaN rows must be ignored identically.
    padded_codes = (
        [_code("0030"), _code("0000")]
        + codes[:10]
        + [_code("0030"), _code("1000")]
        + codes[10:]
    )
    padded_times = [0.0, 0.1] + times[:10] + [1.9, float("nan")] + times[10:]
    assert musicality_metrics.compute_wandering_metrics(padded_codes, padded_times) == (
        max_run,
        pytest.approx(wander_frac),
        pytest.approx(stair_rate),
    )
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_metrics.compute_wandering_metrics([1, 2], [0.0])
    with pytest.raises(ValueError, match="min_long_run"):
        musicality_metrics.compute_wandering_metrics([1], [0.0], min_long_run=0)
    with pytest.raises(ValueError, match="max_gap_sec"):
        musicality_metrics.compute_wandering_metrics([1], [0.0], max_gap_sec=-0.1)
    with pytest.raises(ValueError, match="max_gap_sec"):
        musicality_metrics.compute_wandering_metrics(
            [1], [0.0], max_gap_sec=float("nan")
        )


def test_viterbi_flow_cost_separates_smooth_from_jacks_and_is_k4_invariant() -> None:
    smooth = (
        [_code("1000"), _code("0001")] * 10
        + [_code("1001")]
        + [_code("0100"), _code("0010")] * 5
    )
    times = [0.20 * i for i in range(len(smooth))]
    cost_smooth, score_smooth = musicality_metrics.compute_viterbi_flow_cost(
        smooth, times
    )
    assert cost_smooth == pytest.approx(0.0)
    assert score_smooth == pytest.approx(1.0)

    fast_jacks = [_code("1000")] * 12
    fast_times = [0.10 * i for i in range(len(fast_jacks))]
    cost_jacks, score_jacks = musicality_metrics.compute_viterbi_flow_cost(
        fast_jacks, fast_times
    )
    assert cost_jacks > 2.0
    assert score_jacks < 0.35

    mixed = [
        _code("0030"),
        _code("1000"),
        _code("0010"),
        _code("0001"),
        _code("0001"),
        _code("0100"),
        _code("1001"),
        _code("1110"),  # 3-panel hand (L+D+U) must be exact Klein-4 invariant
        _code("0001"),
        _code("1111"),  # 4-panel quad
        _code("1000"),
        _code("0100"),
        _code("0010"),
        _code("0000"),
    ]
    mixed_t = [
        0.0,
        0.10,
        0.25,
        0.40,
        0.65,
        0.80,
        1.00,
        1.20,
        1.35,
        1.55,
        1.70,
        1.85,
        2.45,
        2.60,
    ]
    base_cost, base_score = musicality_metrics.compute_viterbi_flow_cost(mixed, mixed_t)
    # Unsorted timestamps must produce identical flow cost to sorted timestamps.
    rev_cost, rev_score = musicality_metrics.compute_viterbi_flow_cost(
        list(reversed(mixed)), list(reversed(mixed_t))
    )
    assert rev_cost == pytest.approx(base_cost, abs=1e-12)
    assert rev_score == pytest.approx(base_score, abs=1e-12)
    # Stripping leading 0030 and trailing 0000 must give exact parity.
    trimmed_cost, trimmed_score = musicality_metrics.compute_viterbi_flow_cost(
        mixed[1:-1], mixed_t[1:-1]
    )
    assert trimmed_cost == pytest.approx(base_cost, abs=1e-12)
    assert trimmed_score == pytest.approx(base_score, abs=1e-12)
    for mode in constants.MIRROR_MODES:
        mirrored = [int(constants.MIRROR_TABLES[mode, c]) for c in mixed]
        c_m, s_m = musicality_metrics.compute_viterbi_flow_cost(mirrored, mixed_t)
        assert c_m == pytest.approx(base_cost, abs=1e-9)
        assert s_m == pytest.approx(base_score, abs=1e-9)

    assert musicality_metrics.compute_viterbi_flow_cost([_code("1000")], [0.0]) == (
        0.0,
        1.0,
    )
    assert musicality_metrics.compute_viterbi_flow_cost(
        [_code("1001"), _code("0110")], [0.0, 0.5]
    ) == (0.0, 1.0)
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_metrics.compute_viterbi_flow_cost([1, 2], [0.0])


def test_top_level_orchestrator_and_summary() -> None:
    sr, hop = 22050, 220
    dur = 12.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
    hold_spans = [(1.0, 1.8), (3.0, 3.8), (5.0, 5.8)]
    for ts, te in hold_spans:
        m = (t >= ts) & (t <= te)
        y[m] += 0.55 * np.sin(2.0 * np.pi * 440.0 * t[m])
    jump_times = [7.0, 8.0, 9.0, 10.0]
    rng = np.random.default_rng(13)
    burst = rng.standard_normal(int(0.04 * sr)).astype(np.float32) * 0.8
    for jt in jump_times:
        i0 = int(round(jt * sr))
        y[i0 : i0 + len(burst)] += burst

    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms / (float(np.max(rms)) + 1e-10) + 1e-10)

    tap_times = [0.5 + 0.5 * i for i in range(12)]
    all_times = sorted(tap_times + jump_times)
    jump_set = set(jump_times)
    codes = [_code("1001") if tv in jump_set else _code("1000") for tv in all_times]
    beats = [tv * 2.0 for tv in all_times]

    metrics = musicality_metrics.compute_chart_musicality_metrics(
        codes,
        all_times,
        beats=beats,
        hold_spans=hold_spans,
        spec=spec,
        rms_db=rms_db,
        sr=sr,
        hop_length=hop,
    )
    assert metrics.jump_accent_lift is not None and metrics.jump_accent_lift > 1.0
    assert metrics.hold_sustain_db is not None and metrics.hold_sustain_db > 5.0
    assert metrics.to_dict()["viterbi_flow_score"] == metrics.viterbi_flow_score

    feats = musicality_audio.build_audio_features_from_spec(
        spec, rms_db, sr=sr, hop_length=hop
    )
    m_pre = musicality_metrics.compute_chart_musicality_metrics(
        codes, all_times, hold_spans=hold_spans, audio_features=feats
    )
    assert m_pre.motif_k4_similarity is None
    assert m_pre.jump_accent_lift == pytest.approx(metrics.jump_accent_lift)

    rms_only = musicality_metrics.compute_chart_musicality_metrics(
        codes, all_times, hold_spans=hold_spans, rms_db=rms_db, sr=sr, hop_length=hop
    )
    assert rms_only.hold_sustain_db == pytest.approx(metrics.hold_sustain_db)
    assert rms_only.jump_accent_lift is None

    r2 = musicality_metrics.ChartMusicalityMetrics(
        max_unpunctuated_tap_run=10,
        wandering_tap_frac=float("nan"),
        hold_sustain_db=None,
    )
    summary = musicality_metrics.summarize_musicality_reports([metrics, r2])
    assert summary["hold_sustain_db"] == pytest.approx(metrics.hold_sustain_db)
    assert summary["wandering_tap_frac"] == pytest.approx(metrics.wandering_tap_frac)
    assert (
        musicality_metrics.summarize_musicality_reports([])["hold_sustain_db"] is None
    )

    with pytest.raises(ValueError, match="times_sec"):
        musicality_metrics.compute_chart_musicality_metrics([1, 4], [0.0])
    with pytest.raises(ValueError, match="beats"):
        musicality_metrics.compute_chart_musicality_metrics(
            [1, 4], [0.0, 0.5], beats=[0.0]
        )
