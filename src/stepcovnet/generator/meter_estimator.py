"""Dynamic ITG/DDR ``#METER:`` estimation from chart density, stamina, and tech.

Calibrated strictly on pad-scale ID training charts (``D-padexp``, ``AllPAD``
``vocaloid`` + ``itl``, ``literature_fraxtil_orig``, and ``multigenre``
``split == "train"``, ``n=8,233``, excluding the keyboard-scale outlier pack
``mizuki_s_simfiles``; zero val/Blind OOD overlap).

Held-out ID val results (live integer MAE / ±1 acc vs. prior 7-feature model):
- AllPAD pad val (``n=62``): ``0.548`` / ``100.0%`` (was ``0.694`` / ``93.5%``)
- Literature val (``n=45``): ``0.556`` / ``95.6%`` (was ``0.600`` / ``93.3%``)
- ID multigenre val (``n=134``): ``0.478`` / ``94.8%`` (was ``0.888`` / ``84.3%``)
- Combined pad ID val (``n=241``): ``0.510`` / ``96.3%`` (was ``0.784`` / ``88.4%``)
"""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from stepcovnet.stage2 import playability

# Train-calibrated Ridge weights (with non-negative tech constraints) over:
# [sqrt_avg_nps, sqrt_peak_4s_nps, sqrt_peak_8s_nps, p75_4s_nps, p90_4s_nps,
#  jump_rate, hold_rate, log_bpm, log_dur, crossover_rate, jack_rate,
#  footswitch_rate, candle_rate]
_METER_INTERCEPT = -5.07617
_METER_WEIGHTS = np.array(
    [
        3.12914,  # sqrt_avg_nps
        1.69197,  # sqrt_peak_4s_nps
        0.65681,  # sqrt_peak_8s_nps
        0.07149,  # p75_4s_nps
        0.01351,  # p90_4s_nps
        2.99351,  # jump_rate
        0.98951,  # hold_rate
        -0.69566,  # log(bpm / 140)
        0.22498,  # log(duration_sec)
        0.15000,  # crossover_rate
        2.78979,  # jack_rate
        0.15000,  # footswitch_rate
        2.36149,  # candle_rate
    ],
    dtype=np.float64,
)
_REF_BPM = 140.0
_SECONDS_PER_MINUTE = 60.0
_SHORT_WINDOW_SEC = 4.0
_STAMINA_WINDOW_SEC = 8.0
_CHAR_TO_DIGIT: dict[str, int] = {"1": 1, "2": 2, "4": 2, "3": 3}
_DIGIT_WEIGHTS: tuple[int, int, int, int] = (64, 16, 4, 1)


def _arrow_str_to_code(arrow_str: str) -> int:
    """Encode a 4-panel StepMania row string into an integer class code ``0..255``."""
    s = arrow_str[:4].zfill(4)
    return (
        _CHAR_TO_DIGIT.get(s[0], 0) * _DIGIT_WEIGHTS[0]
        + _CHAR_TO_DIGIT.get(s[1], 0) * _DIGIT_WEIGHTS[1]
        + _CHAR_TO_DIGIT.get(s[2], 0) * _DIGIT_WEIGHTS[2]
        + _CHAR_TO_DIGIT.get(s[3], 0) * _DIGIT_WEIGHTS[3]
    )


def _compute_window_stats(
    onset_times: np.ndarray,
    duration_sec: float,
    window_sec: float,
) -> tuple[float, float, float]:
    """Return ``(p75_nps, p90_nps, peak_nps)`` over sliding ``window_sec`` windows."""
    n = int(onset_times.size)
    dur = max(1.0, float(duration_sec))
    avg = float(n) / dur
    if n < 4 or dur < window_sec:
        return avg, avg, avg
    grid = np.arange(0.0, max(1.0, dur - window_sec) + 0.5, 1.0, dtype=np.float64)
    idx_l = np.searchsorted(onset_times, grid, side="left")
    idx_r = np.searchsorted(onset_times, grid + window_sec, side="right")
    win_nps = (idx_r - idx_l).astype(np.float64) / window_sec
    nz = win_nps[win_nps > 0.0]
    if nz.size == 0:
        return avg, avg, avg
    return (
        float(np.percentile(nz, 75)),
        float(np.percentile(nz, 90)),
        float(np.max(nz)),
    )


def _compute_tech_rates(
    times_all: list[float],
    codes_all: list[int],
    safe_bpm: float,
) -> tuple[float, float, float, float]:
    """Return ``(crossover, jack, footswitch, candle)`` rates via playability."""
    if not codes_all:
        return 0.0, 0.0, 0.0, 0.0
    order = np.argsort(np.asarray(times_all, dtype=np.float64), kind="mergesort")
    times_arr = np.asarray(times_all, dtype=np.float64)[order]
    codes_arr = np.asarray(codes_all, dtype=np.int64)[order]
    beats_arr = times_arr * (safe_bpm / _SECONDS_PER_MINUTE)

    choreo = playability.analyze_choreography(
        codes_arr, beats=beats_arr, times=times_arr
    )
    return (
        float(choreo["crossover_rate"]),
        float(choreo["jack_rate"]),
        float(choreo["footswitch_rate"]),
        float(choreo["candle_rate"]),
    )


def _score_chart_raw_meter(
    note_rows: collections.abc.Sequence[tuple[str, str]],
    bpm: float,
    *,
    fallback_meter: float = 10.0,
) -> tuple[float, int]:
    """Return ``(continuous_meter, n_active_onsets)`` for ``note_rows``."""
    if not note_rows:
        return float(fallback_meter), 0

    onset_times_list: list[float] = []
    codes_all: list[int] = []
    times_all: list[float] = []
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
        row_s = arrow_str[:4]
        code = _arrow_str_to_code(row_s)
        active_cols = sum(1 for c in row_s if c in "124")
        if code != 0 or active_cols > 0:
            codes_all.append(code)
            times_all.append(t_sec)
        if active_cols > 0:
            onset_times_list.append(t_sec)
            if active_cols >= 2:
                n_jumps += 1
            if "2" in row_s or "4" in row_s:
                n_holds += 1

    if not onset_times_list:
        return float(fallback_meter), 0

    onset_times = np.sort(np.asarray(onset_times_list, dtype=np.float64))
    dur = max(1.0, all_times_max)
    n_onsets = int(onset_times.size)
    avg_nps = float(n_onsets) / dur
    p75_4s_nps, p90_4s_nps, peak_4s_nps = _compute_window_stats(
        onset_times, dur, _SHORT_WINDOW_SEC
    )
    _, _, peak_8s_nps = _compute_window_stats(onset_times, dur, _STAMINA_WINDOW_SEC)
    jump_rate = float(n_jumps) / float(n_onsets)
    hold_rate = float(n_holds) / float(n_onsets)
    safe_bpm = (
        float(bpm) if (math.isfinite(float(bpm)) and float(bpm) > 0.0) else _REF_BPM
    )
    log_bpm = math.log(safe_bpm / _REF_BPM)
    log_dur = math.log(dur)

    crossover_rate, jack_rate, footswitch_rate, candle_rate = _compute_tech_rates(
        times_all, codes_all, safe_bpm
    )

    feats = np.array(
        [
            math.sqrt(max(0.0, avg_nps)),
            math.sqrt(max(0.0, peak_4s_nps)),
            math.sqrt(max(0.0, peak_8s_nps)),
            p75_4s_nps,
            p90_4s_nps,
            jump_rate,
            hold_rate,
            log_bpm,
            log_dur,
            crossover_rate,
            jack_rate,
            footswitch_rate,
            candle_rate,
        ],
        dtype=np.float64,
    )
    raw_meter = _METER_INTERCEPT + float(np.dot(feats, _METER_WEIGHTS))
    return raw_meter, n_onsets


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
    raw_meter, _ = _score_chart_raw_meter(
        note_rows, bpm, fallback_meter=float(fallback_meter)
    )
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
    """Estimate strictly ordered integer ``#METER:`` ratings across a pack.

    Consecutive difficulties with strictly more active onsets are guaranteed
    strictly increasing integer meters (resolving rounding ties toward the
    closer continuous estimate, subject to ``[min_meter, max_meter]``).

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
    raw_floats: list[float] = []
    onset_counts: list[int] = []
    meters: list[int] = []
    for diff in order:
        rows = notes_by_diff.get(diff, ())
        raw_f, n_onsets = _score_chart_raw_meter(
            rows, bpm, fallback_meter=float(fb.get(diff, 10))
        )
        raw_floats.append(raw_f)
        onset_counts.append(n_onsets)
        meters.append(int(np.clip(round(raw_f), min_meter, max_meter)))

    for idx in range(1, len(order)):
        prev_m = meters[idx - 1]
        cur_m = meters[idx]
        strictly_denser = onset_counts[idx] > onset_counts[idx - 1]
        if strictly_denser and cur_m <= prev_m:
            can_nudge_prev_down = prev_m > min_meter and (
                idx == 1 or (prev_m - 1) > meters[idx - 2]
            )
            cost_prev_down = abs((prev_m - 1) - raw_floats[idx - 1]) + abs(
                prev_m - raw_floats[idx]
            )
            cost_cur_up = abs(prev_m - raw_floats[idx - 1]) + abs(
                (prev_m + 1) - raw_floats[idx]
            )
            if can_nudge_prev_down and cost_prev_down <= cost_cur_up:
                meters[idx - 1] = prev_m - 1
                meters[idx] = prev_m
            else:
                meters[idx] = min(max_meter, prev_m + 1)
        elif cur_m < prev_m:
            meters[idx] = prev_m

    return {
        diff: int(np.clip(m, min_meter, max_meter))
        for diff, m in zip(order, meters, strict=True)
    }


__all__ = [
    "estimate_chart_meter",
    "estimate_pack_meters",
]
