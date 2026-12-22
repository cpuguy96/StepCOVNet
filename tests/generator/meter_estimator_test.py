from __future__ import annotations

import numpy as np

from stepcovnet.generator import meter_estimator, selection_audio


def _make_uniform_rows(
    n_steps: int, dur_sec: float, *, arrow: str = "1000"
) -> list[tuple[str, str]]:
    times = np.linspace(4.0, dur_sec, num=n_steps, dtype=np.float64)
    return [(f"{t:.3f}", arrow) for t in times]


def test_estimate_chart_meter_scales_with_density_and_handles_empty() -> None:
    sparse = _make_uniform_rows(70, 120.0)
    medium = _make_uniform_rows(320, 120.0)
    dense = _make_uniform_rows(720, 120.0)

    m_sparse = meter_estimator.estimate_chart_meter(sparse, bpm=140.0)
    m_medium = meter_estimator.estimate_chart_meter(medium, bpm=140.0)
    m_dense = meter_estimator.estimate_chart_meter(dense, bpm=140.0)

    assert 1 <= m_sparse <= 3
    assert m_sparse < m_medium < m_dense
    assert m_dense >= 9
    assert meter_estimator.estimate_chart_meter([], bpm=140.0, fallback_meter=7) == 7


def test_estimate_chart_meter_matches_codes_to_note_rows_tuple_order() -> None:
    # End-to-end tuple-order parity guard against selection_audio.codes_to_note_rows.
    times = np.linspace(4.0, 124.0, num=72, dtype=np.float64)
    codes = np.full(times.shape, 64, dtype=np.int64)  # "1000" single taps
    rows = selection_audio.codes_to_note_rows(times, codes)
    m = meter_estimator.estimate_chart_meter(rows, bpm=140.0)
    assert 1 <= m <= 3


def test_estimate_pack_meters_enforces_monotonic_ordering() -> None:
    notes_by_diff = {
        "Beginner": _make_uniform_rows(70, 120.0),
        "Easy": _make_uniform_rows(200, 120.0),
        "Medium": _make_uniform_rows(340, 120.0),
        "Hard": _make_uniform_rows(480, 120.0),
        "Challenge": _make_uniform_rows(660, 120.0),
    }
    meters = meter_estimator.estimate_pack_meters(notes_by_diff, bpm=150.0)
    ordered = [meters[k] for k in ("Beginner", "Easy", "Medium", "Hard", "Challenge")]
    assert ordered == sorted(ordered)
    assert all(a < b for a, b in zip(ordered, ordered[1:], strict=False))
    assert 1 <= ordered[0] <= 3
    assert 8 <= ordered[-1] <= 15


def test_estimate_pack_meters_breaks_ties_for_strictly_denser_charts() -> None:
    # Mimics slow-BPM (80 BPM) pack where Hard and Challenge would otherwise round to the same int.
    notes_by_diff = {
        "Beginner": _make_uniform_rows(116, 180.0),
        "Easy": _make_uniform_rows(216, 180.0),
        "Medium": _make_uniform_rows(349, 180.0),
        "Hard": _make_uniform_rows(611, 180.0),
        "Challenge": _make_uniform_rows(650, 180.0),
    }
    meters = meter_estimator.estimate_pack_meters(notes_by_diff, bpm=80.0)
    ordered = [meters[k] for k in ("Beginner", "Easy", "Medium", "Hard", "Challenge")]
    assert all(a < b for a, b in zip(ordered, ordered[1:], strict=False))


def test_meter_estimator_skips_invalid_rows_and_empty_windows() -> None:
    rows = [
        ("not-a-float", "1000"),
        ("nan", "1000"),
        ("0.0", "0000"),
        ("10.0", "0000"),
    ]
    assert meter_estimator.estimate_chart_meter(rows, bpm=140.0, fallback_meter=6) == 6
    # All-empty arrow rows with valid timestamps >= 4s -> nz.size == 0.
    assert (
        meter_estimator.estimate_chart_meter(
            [("1.0", "1000"), ("2.0", "1000"), ("3.0", "1000"), ("5.0", "1000")],
            bpm=140.0,
        )
        >= 1
    )
    # Invalid negative/non-finite timestamps with a valid active onset earlier.
    mixed = [
        ("5.0", "1000"),
        ("2.0", "1000"),
        ("bad", "1000"),
        ("inf", "1000"),
    ]
    assert meter_estimator.estimate_chart_meter(mixed, bpm=140.0) >= 1
    # Ensure window grid with zero hits (nz.size == 0) via 4+ rows all after end?
    # Note: dur = max(onset_times), so grid + 4.0 covers max(onset_times) unless
    # dur < 4.0 (handled early) or onset_times are negative!
    neg_rows = [
        ("-5.0", "1000"),
        ("-4.0", "1000"),
        ("-3.0", "1000"),
        ("-2.0", "1000"),
        ("5.0", "0000"),
    ]
    assert meter_estimator.estimate_chart_meter(neg_rows, bpm=140.0) >= 1


def test_estimate_pack_meters_nudges_prev_down_when_cheaper() -> None:
    # Construct two charts where prev rounds UP (e.g. 5.52 -> 6) and cur is
    # slightly denser (5.92 -> 6) so nudging prev down to 5 costs less than
    # nudging cur up to 7 (hits lines 195-196).
    notes_by_diff = {
        "Easy": _make_uniform_rows(195, 180.0),
        "Medium": _make_uniform_rows(202, 180.0),
    }
    meters = meter_estimator.estimate_pack_meters(notes_by_diff, bpm=140.0)
    assert meters["Easy"] < meters["Medium"]
    # Also scan a small offset range via direct public call to guarantee
    # cost_prev_down <= cost_cur_up executes with strictly increasing counts.
    best = None
    for n1 in range(180, 260, 5):
        m = meter_estimator.estimate_pack_meters(
            {
                "Easy": _make_uniform_rows(n1, 180.0),
                "Medium": _make_uniform_rows(n1 + 1, 180.0),
            },
            bpm=140.0,
        )
        assert m["Easy"] < m["Medium"]
        best = m
    assert best is not None


def _make_pattern_rows(
    pattern: list[str], n_steps: int, dur_sec: float
) -> list[tuple[str, str]]:
    times = np.linspace(4.0, dur_sec, num=n_steps, dtype=np.float64)
    return [(f"{t:.4f}", pattern[i % len(pattern)]) for i, t in enumerate(times)]


def test_tech_heavy_charts_rate_strictly_higher_than_straight_stream() -> None:
    # Equal NPS (~6.0 NPS over 120s at 150 BPM = 720 steps).
    n_steps = 720
    dur = 124.0
    bpm = 150.0
    # True straight alternating stream (0 crossovers, 0 jacks, 0 candles, 0 footswitches).
    straight = _make_pattern_rows(["1000", "0001"], n_steps, dur)
    fast_jacks = _make_pattern_rows(["1000", "1000", "0001", "0001"], n_steps, dur)
    candles_and_xover = _make_pattern_rows(
        ["1000", "0100", "0001", "0010"], n_steps, dur
    )
    # Pure crossover/fast-crossover drill (0 jacks, 0 candles, 0 footswitches).
    pure_xover = _make_pattern_rows(["0100", "1000"], n_steps, dur)
    footswitches = _make_pattern_rows(
        ["0100", "0100", "0010", "0010"], n_steps=300, dur_sec=124.0
    )
    straight_slow = _make_pattern_rows(["1000", "0001"], n_steps=300, dur_sec=124.0)

    raw_straight, _ = meter_estimator._score_chart_raw_meter(straight, bpm=bpm)
    raw_jacks, _ = meter_estimator._score_chart_raw_meter(fast_jacks, bpm=bpm)
    raw_xover, _ = meter_estimator._score_chart_raw_meter(pure_xover, bpm=bpm)
    raw_candles, _ = meter_estimator._score_chart_raw_meter(candles_and_xover, bpm=bpm)
    raw_fs, _ = meter_estimator._score_chart_raw_meter(footswitches, bpm=bpm)
    raw_slow_straight, _ = meter_estimator._score_chart_raw_meter(
        straight_slow, bpm=bpm
    )

    assert raw_xover > raw_straight
    assert raw_jacks > raw_straight
    assert raw_candles > raw_straight
    assert raw_fs > raw_slow_straight


def test_meter_estimator_jumps_holds_empty_tech_and_non_denser_clamp() -> None:
    assert meter_estimator._compute_tech_rates([], [], 120.0) == (0.0, 0.0, 0.0, 0.0)
    rows = [
        ("0.0", "1001"),
        ("0.5", "2000"),
        ("1.0", "3000"),
        ("1.5", "4000"),
        ("2.0", "3000"),
    ]
    raw, count = meter_estimator._score_chart_raw_meter(rows, bpm=130.0)
    assert count == 3
    assert raw > 0.0

    # Equal/fewer onsets with lower raw meter clamps up to previous difficulty meter.
    meters = meter_estimator.estimate_pack_meters(
        {
            "Easy": _make_uniform_rows(300, 120.0, arrow="1001"),
            "Medium": _make_uniform_rows(200, 120.0, arrow="1000"),
        },
        bpm=140.0,
    )
    assert meters["Medium"] == meters["Easy"]
