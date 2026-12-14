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
