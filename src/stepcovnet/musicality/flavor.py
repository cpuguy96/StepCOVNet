"""Secondary choreography flavor telemetry helpers for E2E evaluation."""

from __future__ import annotations

import math

import numpy as np

from stepcovnet.stage2 import constants as selection_constants

FOURGRAM_LEN: int = 4
SPIN_MIN_STEPS: int = 4
SPIN_MAX_DT_SEC: float = 0.25
TRILL_MIN_STEPS: int = 6

# Clockwise perimeter position around the 4-panel DDR/ITG pad: L(0)->U(2)->R(3)->D(1).
_PANEL_RING_POS: tuple[int, ...] = (0, 3, 1, 2)
_SINGLE_PANEL_LUT: tuple[int, ...] = tuple(
    int(np.flatnonzero(press)[0]) if int(np.sum(press)) == 1 else -1
    for press in (
        (selection_constants.ARROW_TO_DIGITS == 1)
        | (selection_constants.ARROW_TO_DIGITS == 2)
    )
)
_IS_ACTIVE_ROW_LUT: tuple[bool, ...] = tuple(
    bool(np.any((row == 1) | (row == 2))) for row in selection_constants.ARROW_TO_DIGITS
)


def fourgram_uniqueness(arrow_codes: np.ndarray) -> float:
    """Return unique 4-grams divided by total 4-grams across non-empty steps.

    Args:
        arrow_codes: 1D array of arrow class codes ``0..255``.

    Returns:
        Ratio in ``[0.0, 1.0]``, or ``0.0`` when fewer than 4 non-empty steps exist.
    """
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    nonempty = [int(c) for c in arr.tolist() if int(c) != 0]
    n_nonempty = len(nonempty)
    if n_nonempty < FOURGRAM_LEN:
        return 0.0
    total = n_nonempty - FOURGRAM_LEN + 1
    seen = {
        (nonempty[i], nonempty[i + 1], nonempty[i + 2], nonempty[i + 3])
        for i in range(total)
    }
    return float(len(seen) / total)


def count_spins(
    arrow_codes: np.ndarray,
    times_sec: np.ndarray | None = None,
    *,
    min_steps: int = SPIN_MIN_STEPS,
    max_dt_sec: float = SPIN_MAX_DT_SEC,
) -> int:
    """Count contiguous cyclic 4-panel perimeter spins (e.g. ``L-D-R-U`` / ``L-U-R-D``).

    Distinct from StepMania ``'4'`` roll holds; counts maximal monotonic
    clockwise or counter-clockwise single-step rotations around the 4-panel pad.

    Args:
        arrow_codes: 1D array of arrow class codes ``0..255``.
        times_sec: Optional timestamps aligned with ``arrow_codes``. When given,
            gaps strictly greater than ``max_dt_sec`` terminate the active run.
        min_steps: Minimum consecutive cyclic single steps per spin (default 4).
        max_dt_sec: Maximum inter-step interval in seconds within a spin (default 0.25).

    Returns:
        Total number of maximal cyclic 4-panel spins detected.
    """
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size < min_steps:
        return 0
    clipped = np.clip(arr, 0, selection_constants.N_ARROW_CLASSES - 1).tolist()
    times_list: list[float] | None = None
    if times_sec is not None:
        t_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
        if t_arr.size != arr.size:
            raise ValueError(
                f"times_sec ({t_arr.size}) and arrow_codes ({arr.size}) length mismatch"
            )
        times_list = t_arr.tolist()

    spins = 0
    run_len = 0
    run_dir = 0
    prev_pos = -1
    prev_time = 0.0
    max_dt = float(max_dt_sec)
    lut = _SINGLE_PANEL_LUT
    ring_pos = _PANEL_RING_POS

    for idx, code in enumerate(clipped):
        panel = lut[code]
        if panel < 0:
            if run_len >= min_steps:
                spins += 1
            run_len = 0
            run_dir = 0
            prev_pos = -1
            continue

        cur_pos = ring_pos[panel]
        cur_time = times_list[idx] if times_list is not None else 0.0
        dt_ok = times_list is None or prev_pos < 0 or (cur_time - prev_time) <= max_dt

        if prev_pos < 0 or not dt_ok:
            if run_len >= min_steps:
                spins += 1
            run_len = 1
            run_dir = 0
        else:
            step_dir = (cur_pos - prev_pos) % 4
            if step_dir in (1, 3):
                if run_dir == 0 or step_dir == run_dir:
                    run_len += 1
                    run_dir = step_dir
                else:
                    if run_len >= min_steps:
                        spins += 1
                    run_len = 2
                    run_dir = step_dir
            else:
                if run_len >= min_steps:
                    spins += 1
                run_len = 1
                run_dir = 0

        prev_pos = cur_pos
        prev_time = cur_time

    if run_len >= min_steps:
        spins += 1
    return spins


def two_panel_trill_rate(
    arrow_codes: np.ndarray,
    *,
    min_steps: int = TRILL_MIN_STEPS,
) -> float:
    """Return fraction of single steps in maximal ``>= min_steps`` 2-panel trills.

    Detects strictly alternating 2-panel single-step runs (e.g. ``L-R-L-R-L-R``
    or ``D-U-D-U-D-U``). Non-single steps (jumps, releases, empty rows) break
    the active run.

    Args:
        arrow_codes: 1D array of arrow class codes ``0..255``.
        min_steps: Minimum alternating run length counted as a trill (must be ``>= 4``).

    Returns:
        Fraction in ``[0.0, 1.0]`` of single-panel steps inside qualifying trills
        (``0.0`` when no single-panel steps exist).

    Raises:
        ValueError: If ``min_steps < 4``.
    """
    min_len = int(min_steps)
    if min_len < 4:
        raise ValueError(f"min_steps must be >= 4, got {min_steps!r}")
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return 0.0
    clipped = np.clip(arr, 0, selection_constants.N_ARROW_CLASSES - 1).tolist()
    lut = _SINGLE_PANEL_LUT
    panels = [lut[code] for code in clipped]
    n_single = sum(1 for p in panels if p >= 0)
    if n_single < min_len:
        return 0.0
    n = len(panels)
    trill_steps = 0
    idx = 0
    while idx < n:
        p0 = panels[idx]
        if p0 < 0 or idx + 1 >= n:
            idx += 1
            continue
        p1 = panels[idx + 1]
        if p1 < 0 or p1 == p0:
            idx += 1
            continue
        end = idx + 2
        while end < n and panels[end] == (p0 if (end - idx) % 2 == 0 else p1):
            end += 1
        run_len = end - idx
        if run_len >= min_len:
            trill_steps += run_len
            idx = end
        else:
            idx = end - 1
    return float(trill_steps / n_single)


def compute_fast_single_jack_stats(
    codes: np.ndarray | list[int] | tuple[int, ...],
    times: np.ndarray | list[float] | tuple[float, ...],
    *,
    fast_jack_ms: float = 180.0,
) -> tuple[float, int, float]:
    """Return ``(fast_single_jack_pct, hold_fast_jacks, single_jack_450_pct)``."""
    if (
        isinstance(fast_jack_ms, (bool, np.bool_))
        or not math.isfinite(float(fast_jack_ms))
        or float(fast_jack_ms) <= 0.0
    ):
        raise ValueError(f"fast_jack_ms must be finite and > 0, got {fast_jack_ms!r}")
    code_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    time_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    if code_arr.size != time_arr.size:
        raise ValueError(
            f"codes ({code_arr.size}) and times ({time_arr.size}) length mismatch"
        )
    if code_arr.size == 0:
        return 0.0, 0, 0.0
    code_arr = np.clip(code_arr, 0, selection_constants.N_ARROW_CLASSES - 1).copy()
    time_arr = time_arr.copy()
    fin_idx = np.flatnonzero(np.isfinite(time_arr))
    if fin_idx.size > 1 and bool(np.any(np.diff(time_arr[fin_idx]) < 0.0)):
        order = np.argsort(time_arr[fin_idx], kind="stable")
        code_arr[fin_idx] = code_arr[fin_idx[order]]
        time_arr[fin_idx] = time_arr[fin_idx[order]]

    fast_lim = float(fast_jack_ms) / 1000.0 - 1e-9
    med_lim = 0.45 + 1e-9
    digits_lut = selection_constants.ARROW_TO_DIGITS
    open_holds = 0
    n_active = 0
    jacks = 0
    hold_jacks = 0
    jacks_450 = 0
    prev_p = -1
    prev_t = -math.inf
    for idx in range(code_arr.size):
        code = int(code_arr[idx])
        row = digits_lut[code]
        for col in range(selection_constants.N_PANELS):
            if int(row[col]) == 3:
                open_holds &= ~(1 << col)
        t_cur = float(time_arr[idx])
        if not math.isfinite(t_cur):
            continue
        if _IS_ACTIVE_ROW_LUT[code]:
            n_active += 1
            cur_p = _SINGLE_PANEL_LUT[code]
            if cur_p >= 0 and prev_p == cur_p:
                dt = t_cur - prev_t
                if 0.0 <= dt <= med_lim:
                    jacks_450 += 1
                if 0.0 <= dt < fast_lim:
                    jacks += 1
                    if open_holds != 0:
                        hold_jacks += 1
            prev_p = cur_p
            prev_t = t_cur
        for col in range(selection_constants.N_PANELS):
            if int(row[col]) == 2:
                open_holds |= 1 << col
    if n_active < 2:
        return 0.0, 0, 0.0
    denom = float(n_active)
    return 100.0 * float(jacks) / denom, hold_jacks, 100.0 * float(jacks_450) / denom


__all__ = [
    "FOURGRAM_LEN",
    "SPIN_MAX_DT_SEC",
    "SPIN_MIN_STEPS",
    "TRILL_MIN_STEPS",
    "compute_fast_single_jack_stats",
    "count_spins",
    "fourgram_uniqueness",
    "two_panel_trill_rate",
]
