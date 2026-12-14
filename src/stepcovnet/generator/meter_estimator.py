"""Dynamic ITG/DDR ``#METER:`` estimation from generated chart density & patterns.

Calibrated strictly on ``D-padexp`` + ``AllPAD`` training charts (``n=6,628``,
zero val/OOD overlap; AllPAD val MAE ``0.71`` vs. hardcoded ``1.20``, ``93.2%``
within ``±1`` and ``100.0%`` within ``±2``).
"""

from __future__ import annotations

import collections.abc
import math

import numpy as np

# Train-calibrated linear weights over:
# [avg_nps, p75_4s_nps, p90_4s_nps, peak_4s_nps, jump_rate, hold_rate, log(bpm/140)]
_METER_INTERCEPT = 0.55040
_METER_WEIGHTS = np.array(
    [0.91588, 0.22431, -0.00294, 0.42286, 2.89661, 3.79309, -1.03017],
    dtype=np.float64,
)
_REF_BPM = 140.0
_WINDOW_SEC = 4.0


def _compute_window_nps(
    onset_times: np.ndarray,
    duration_sec: float,
) -> tuple[float, float, float, float]:
    """Return ``(avg_nps, p75_4s_nps, p90_4s_nps, peak_4s_nps)``."""
    n = int(onset_times.size)
    dur = max(1.0, float(duration_sec))
    avg = float(n) / dur
    if n < 4 or dur < _WINDOW_SEC:
        return avg, avg, avg, avg
    grid = np.arange(0.0, max(1.0, dur - _WINDOW_SEC) + 0.5, 1.0, dtype=np.float64)
    idx_l = np.searchsorted(onset_times, grid, side="left")
    idx_r = np.searchsorted(onset_times, grid + _WINDOW_SEC, side="right")
    win_nps = (idx_r - idx_l).astype(np.float64) / _WINDOW_SEC
    nz = win_nps[win_nps > 0.0]
    if nz.size == 0:
        return avg, avg, avg, avg
    return (
        avg,
        float(np.percentile(nz, 75)),
        float(np.percentile(nz, 90)),
        float(np.max(nz)),
    )


def estimate_chart_meter(
    note_rows: collections.abc.Sequence[tuple[str, str]],
    bpm: float,
    *,
    min_meter: int = 1,
    max_meter: int = 20,
    fallback_meter: int = 10,
) -> int:
    """Estimate an ITG/DDR integer ``#METER:`` rating for a generated chart.

    Args:
        note_rows: Sequence of ``(time_sec_str, arrow_row_str)`` tuples as
            produced by :func:`stepcovnet.generator.selection_audio.codes_to_note_rows`
            and stored in :class:`stepcovnet.generator.sm_format.OutputData`.
        bpm: Song tempo in beats per minute.
        min_meter: Lower clip bound (inclusive).
        max_meter: Upper clip bound (inclusive).
        fallback_meter: Fallback integer if ``note_rows`` has no active onsets.

    Returns:
        Calibrated integer meter in ``[min_meter, max_meter]``.
    """
    if not note_rows:
        return int(np.clip(fallback_meter, min_meter, max_meter))

    onset_times_list: list[float] = []
    all_times_max = 0.0
    n_jumps = 0
    n_holds = 0
    for time_str, arrow_str in note_rows:
        try:
            t_sec = float(time_str)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t_sec):
            continue
        if t_sec > all_times_max:
            all_times_max = t_sec
        active_cols = sum(1 for c in arrow_str[:4] if c in "124")
        if active_cols > 0:
            onset_times_list.append(t_sec)
            if active_cols >= 2:
                n_jumps += 1
            if "2" in arrow_str[:4] or "4" in arrow_str[:4]:
                n_holds += 1

    if not onset_times_list:
        return int(np.clip(fallback_meter, min_meter, max_meter))

    onset_times = np.sort(np.asarray(onset_times_list, dtype=np.float64))
    dur = max(1.0, all_times_max)
    avg_nps, p75_nps, p90_nps, peak_nps = _compute_window_nps(onset_times, dur)
    n_onsets = float(onset_times.size)
    jump_rate = float(n_jumps) / n_onsets
    hold_rate = float(n_holds) / n_onsets
    safe_bpm = (
        float(bpm) if (math.isfinite(float(bpm)) and float(bpm) > 0.0) else _REF_BPM
    )
    log_bpm = math.log(safe_bpm / _REF_BPM)

    feats = np.array(
        [avg_nps, p75_nps, p90_nps, peak_nps, jump_rate, hold_rate, log_bpm],
        dtype=np.float64,
    )
    raw_meter = _METER_INTERCEPT + float(np.dot(feats, _METER_WEIGHTS))
    return int(np.clip(round(raw_meter), min_meter, max_meter))


def estimate_pack_meters(
    notes_by_diff: collections.abc.Mapping[
        str, collections.abc.Sequence[tuple[str, str]]
    ],
    bpm: float,
    *,
    difficulty_order: collections.abc.Sequence[str] | None = None,
    fallback_meters: collections.abc.Mapping[str, int] | None = None,
    min_meter: int = 1,
    max_meter: int = 20,
) -> dict[str, int]:
    """Estimate monotonic integer ``#METER:`` ratings across a multi-difficulty pack.

    Args:
        notes_by_diff: Mapping of difficulty label to ``(time_str, arrow_str)`` rows.
        bpm: Song tempo in beats per minute.
        difficulty_order: Ordered difficulty names from easiest to hardest
            (defaults to ``list(notes_by_diff.keys())``).
        fallback_meters: Optional per-difficulty fallback meter mapping.
        min_meter: Lower clip bound.
        max_meter: Upper clip bound.

    Returns:
        Dictionary mapping each difficulty label to a calibrated monotonic
        integer meter.
    """
    order = (
        list(difficulty_order)
        if difficulty_order is not None
        else list(notes_by_diff.keys())
    )
    fb = fallback_meters or {}
    raw_meters: dict[str, int] = {}
    for diff in order:
        rows = notes_by_diff.get(diff, ())
        raw_meters[diff] = estimate_chart_meter(
            rows,
            bpm,
            min_meter=min_meter,
            max_meter=max_meter,
            fallback_meter=int(fb.get(diff, 10)),
        )

    # Enforce strict non-decreasing progression across ordered difficulties.
    monotonic: dict[str, int] = {}
    prev: int | None = None
    for diff in order:
        m = raw_meters[diff]
        if prev is not None and m < prev:
            m = prev
        monotonic[diff] = int(np.clip(m, min_meter, max_meter))
        prev = monotonic[diff]
    return monotonic


__all__ = [
    "estimate_chart_meter",
    "estimate_pack_meters",
]
