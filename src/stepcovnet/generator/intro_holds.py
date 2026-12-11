"""Opt-in acoustic intro hold synthesis for drumless, non-silent song intros."""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from stepcovnet import beat_tracking

DEFAULT_MIN_EMPTY_BEATS: float = 8.0
DEFAULT_INTRO_HOLD_MIN_REL_DB: float = -16.0
DEFAULT_RELEASE_MARGIN_BEATS: float = 1.0
DEFAULT_MIN_HOLD_BEATS: float = 1.0
DEFAULT_MAX_HOLD_BEATS: float = 3.0

_CARDINAL_PANEL_CYCLE: tuple[int, ...] = (0, 3, 1, 2)  # L, R, D, U
_HALF_BAR_DIFFS = frozenset({"medium", "hard", "challenge"})


def _beat_to_time_sec(beat: float, beat_grid: beat_tracking.BeatGrid) -> float:
    """Invert :meth:`beat_tracking.BeatGrid.times_to_beats` for a beat offset."""
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    idx_grid = np.arange(bt.size, dtype=np.float64)
    anchor_idx = float(np.interp(beat_grid.anchor_time_sec, bt, idx_grid))
    first_ibi = max(float(bt[1] - bt[0]), 1e-6)
    last_ibi = max(float(bt[-1] - bt[-2]), 1e-6)
    if beat_grid.anchor_time_sec < bt[0]:
        anchor_idx = (beat_grid.anchor_time_sec - bt[0]) / first_ibi
    elif beat_grid.anchor_time_sec > bt[-1]:
        anchor_idx = idx_grid[-1] + (beat_grid.anchor_time_sec - bt[-1]) / last_ibi

    target_idx = anchor_idx + float(beat)
    if target_idx < 0.0:
        return float(bt[0] + target_idx * first_ibi)
    if target_idx > idx_grid[-1]:
        return float(bt[-1] + (target_idx - idx_grid[-1]) * last_ibi)
    return float(np.interp(target_idx, idx_grid, bt))


def _window_rel_db(
    rms_env: tuple[np.ndarray, np.ndarray, float],
    t0: float,
    t1: float,
) -> float:
    """Return peak RMS inside ``[t0, t1]`` in dB relative to track 95th percentile."""
    rms, t_rms, ref_rms = rms_env
    if rms.size == 0 or t_rms.size == 0 or ref_rms <= 0.0:
        return -math.inf
    lo = float(min(t0, t1))
    hi = float(max(t0, t1))
    i0 = int(np.searchsorted(t_rms, lo, side="left"))
    i1 = int(np.searchsorted(t_rms, hi, side="right"))
    if i1 <= i0:
        nearest = min(max(i0, 0), int(rms.size) - 1)
        peak = float(rms[nearest])
    else:
        peak = float(np.max(rms[i0:i1]))
    return float(20.0 * math.log10(max(peak, 1e-10) / max(float(ref_rms), 1e-10)))


def _active_panels_in_row(row_str: str) -> set[int]:
    """Return column indices in ``0..3`` that carry an active step (1, 2, or 4)."""
    cleaned = str(row_str).zfill(4)[:4]
    return {col for col, ch in enumerate(cleaned) if ch in ("1", "2", "4")}


def _format_single_panel_row(panel: int, code_char: str) -> str:
    """Format a 4-panel note row string with ``code_char`` on ``panel``."""
    chars = ["0", "0", "0", "0"]
    chars[int(panel)] = code_char
    return "".join(chars)


def _select_intro_start_beats(
    *,
    difficulty: str,
    beat_grid: beat_tracking.BeatGrid,
    rms_env: tuple[np.ndarray, np.ndarray, float],
    latest_release_beat: float,
    min_rel_db: float,
    min_hold_beats: float,
) -> list[float]:
    """Pick audible bar downbeats (and strong half-bar re-attacks) before the drop."""
    diff_key = str(difficulty).strip().lower()
    downbeat_stride = 8 if diff_key == "beginner" else 4
    max_start_beat = latest_release_beat - float(min_hold_beats)
    if max_start_beat < 0.0:
        return []

    starts: list[float] = []
    b = 0.0
    while b <= max_start_beat + 1e-6:
        t_b = _beat_to_time_sec(b, beat_grid)
        if _window_rel_db(rms_env, t_b, t_b + 0.35) >= float(min_rel_db):
            starts.append(float(b))
        b += float(downbeat_stride)

    if diff_key in _HALF_BAR_DIFFS and float(min_hold_beats) <= 1.5:
        half_b = 2.0
        while half_b <= max_start_beat + 1e-6:
            if all(abs(half_b - s) >= float(min_hold_beats) + 0.5 for s in starts):
                t_b = _beat_to_time_sec(half_b, beat_grid)
                cur_db = _window_rel_db(rms_env, t_b, t_b + 0.30)
                pre_db = _window_rel_db(rms_env, t_b - 0.35, t_b - 0.02)
                if cur_db >= float(min_rel_db) and (cur_db - pre_db) >= 3.0:
                    starts.append(float(half_b))
            half_b += 4.0

    starts.sort()
    return starts


def _choose_hold_end_beat(
    b_start: float,
    *,
    b_cap: float,
    beat_grid: beat_tracking.BeatGrid,
    rms_env: tuple[np.ndarray, np.ndarray, float],
    min_rel_db: float,
    min_hold_beats: float,
) -> float:
    """Extend a hold release beat in 0.5-beat steps while chord energy persists."""
    sustain_floor = float(min_rel_db) - 4.0
    chosen = float(b_start) + float(min_hold_beats)
    b_probe = chosen + 0.5
    while b_probe <= float(b_cap) + 1e-6:
        t_probe = _beat_to_time_sec(b_probe, beat_grid)
        if _window_rel_db(rms_env, t_probe - 0.15, t_probe + 0.15) >= sustain_floor:
            chosen = b_probe
            b_probe += 0.5
        else:
            break
    return float(min(max(chosen, b_start + min_hold_beats), b_cap))


def _choose_intro_panels(n_holds: int, forbidden_last: set[int]) -> list[int]:
    """Assign alternating panels avoiding ``forbidden_last`` on the final hold."""
    if n_holds <= 0:
        return []
    cycle = _CARDINAL_PANEL_CYCLE
    for offset in range(len(cycle)):
        panels = [cycle[(offset + i) % len(cycle)] for i in range(n_holds)]
        if panels[-1] not in forbidden_last:
            return panels
    return [cycle[i % len(cycle)] for i in range(n_holds)]


def prepend_intro_holds_to_rows(
    note_rows: collections.abc.Sequence[tuple[str, str]],
    *,
    beat_grid: beat_tracking.BeatGrid,
    difficulty: str,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    min_empty_beats: float = DEFAULT_MIN_EMPTY_BEATS,
    min_rel_db: float = DEFAULT_INTRO_HOLD_MIN_REL_DB,
    release_margin_beats: float = DEFAULT_RELEASE_MARGIN_BEATS,
    min_hold_beats: float = DEFAULT_MIN_HOLD_BEATS,
    max_hold_beats: float = DEFAULT_MAX_HOLD_BEATS,
) -> list[tuple[str, str]]:
    """Prepend acoustic soft holds before long empty intros without altering body rows.

    Strictly checks that at least ``min_empty_beats`` precede the first predicted
    note and emits matched ``2``/``3`` hold pairs only on audible intro beats,
    releasing cleanly before ``first_beat - release_margin_beats`` so existing
    body and outro rows remain bit-for-bit identical.

    Args:
        note_rows: Existing ``(timestamp_sec_str, arrow_row_str)`` chart rows.
        beat_grid: Estimated or oracle :class:`beat_tracking.BeatGrid`.
        difficulty: Difficulty preset name (e.g., ``"Beginner"``..``"Challenge"``).
        rms_env: Precomputed ``(rms, t_rms, ref_rms)`` from
            :func:`stepcovnet.beat_tracking.onset_envelope.load_audio_rms_envelope`.
        min_empty_beats: Minimum empty beats before the first predicted note
            required to activate intro holds (default ``8.0``).
        min_rel_db: Minimum local RMS dB (relative to 95th percentile) required
            at a candidate beat to trigger an intro hold (default ``-16.0``).
        release_margin_beats: Minimum gap in beats between the final intro hold
            release and the first predicted body note (default ``1.0``).
        min_hold_beats: Minimum hold length in beats (default ``1.0``).
        max_hold_beats: Maximum hold length in beats (default ``3.0``).

    Returns:
        New list of ``(timestamp_sec_str, arrow_row_str)`` rows with matched
        intro holds prepended when triggered, or ``list(note_rows)`` unchanged.
    """
    existing = list(note_rows)
    if not existing or rms_env is None or beat_grid.beat_times.size < 2:
        return existing
    if float(rms_env[2]) <= 0.0:
        return existing

    first_time_sec = float(existing[0][0])
    first_beat = float(
        beat_grid.times_to_beats(np.asarray([first_time_sec], dtype=np.float64))[0]
    )
    if first_beat < float(min_empty_beats):
        return existing

    latest_release = first_beat - float(release_margin_beats)
    if latest_release < float(min_hold_beats):
        return existing

    start_beats = _select_intro_start_beats(
        difficulty=difficulty,
        beat_grid=beat_grid,
        rms_env=rms_env,
        latest_release_beat=latest_release,
        min_rel_db=min_rel_db,
        min_hold_beats=min_hold_beats,
    )
    if not start_beats:
        return existing

    hold_spans: list[tuple[float, float]] = []
    for idx, b_start in enumerate(start_beats):
        next_start = start_beats[idx + 1] if idx + 1 < len(start_beats) else math.inf
        b_cap = min(
            b_start + float(max_hold_beats),
            next_start - 0.5,
            latest_release,
        )
        if b_cap < b_start + float(min_hold_beats) - 1e-6:
            continue
        b_end = _choose_hold_end_beat(
            b_start,
            b_cap=b_cap,
            beat_grid=beat_grid,
            rms_env=rms_env,
            min_rel_db=min_rel_db,
            min_hold_beats=min_hold_beats,
        )
        if b_end > b_start + 1e-4:
            hold_spans.append((b_start, b_end))

    if not hold_spans:
        return existing

    forbidden_last = _active_panels_in_row(existing[0][1])
    panels = _choose_intro_panels(len(hold_spans), forbidden_last)
    intro_rows: list[tuple[str, str]] = []
    for (b_start, b_end), panel in zip(hold_spans, panels, strict=True):
        t_start = _beat_to_time_sec(b_start, beat_grid)
        t_end = _beat_to_time_sec(b_end, beat_grid)
        if t_end >= first_time_sec - 1e-4 or t_end <= t_start + 1e-4:
            continue
        intro_rows.append((f"{t_start:.6f}", _format_single_panel_row(panel, "2")))
        intro_rows.append((f"{t_end:.6f}", _format_single_panel_row(panel, "3")))

    return intro_rows + existing


__all__ = [
    "DEFAULT_INTRO_HOLD_MIN_REL_DB",
    "DEFAULT_MAX_HOLD_BEATS",
    "DEFAULT_MIN_EMPTY_BEATS",
    "DEFAULT_MIN_HOLD_BEATS",
    "DEFAULT_RELEASE_MARGIN_BEATS",
    "prepend_intro_holds_to_rows",
]
