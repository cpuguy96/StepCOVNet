"""Beat-to-time and time-to-beat conversion helpers over timing ladders."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import models as prep_models

TimingLadder = Sequence[prep_models.BpmSegment | prep_models.TimingSegment]

__all__ = [
    "TimingLadder",
    "beat_to_time_sec",
    "bpm_at_beat",
    "time_to_beat",
    "times_to_beats_array",
]


def _is_canonical_timing(segments: TimingLadder) -> bool:
    """Return True when ``segments`` are canonical positive-BPM ``TimingSegment``s."""
    return bool(segments) and isinstance(segments[0], prep_models.TimingSegment)


def _canonical_arrays(
    segments: TimingLadder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack canonical ``TimingSegment`` sequence into float64 arrays.

    Args:
        segments: Canonical timing segments.

    Returns:
        Sorted ``(start_beats, start_times, bpms)`` float64 arrays.

    Raises:
        TypeError: If legacy and canonical segment types are mixed.
        ValueError: If any segment has a non-positive BPM.
    """
    sb = np.empty((len(segments),), dtype=np.float64)
    st = np.empty((len(segments),), dtype=np.float64)
    bp = np.empty((len(segments),), dtype=np.float64)
    for idx, seg in enumerate(segments):
        if not isinstance(seg, prep_models.TimingSegment):
            raise TypeError(
                f"cannot mix segment types in timing ladder: {type(seg).__name__}"
            )
        bpm_val = float(seg.bpm)
        if bpm_val <= 0.0:
            raise ValueError(f"BPM must be positive, got {bpm_val}")
        sb[idx] = float(seg.start_beat)
        st[idx] = float(seg.start_time_sec)
        bp[idx] = bpm_val
    order = np.argsort(sb, kind="stable")
    return sb[order], st[order], bp[order]


def beat_to_time_sec(
    beat: float,
    offset_sec: float,
    segments: TimingLadder,
) -> float:
    """Convert a beat index to audio seconds using SM BPM or canonical timing.

    Beat 0 is at ``-offset_sec`` in the music file for legacy ``BpmSegment``
    ladders; ``TimingSegment`` ladders embed exact monotonic start times.

    Args:
        beat: Beat position (may be fractional).
        offset_sec: Simfile ``#OFFSET`` (ignored for canonical ``TimingSegment``s).
        segments: Non-empty ``TimingSegment`` or legacy ``BpmSegment`` ladder.

    Returns:
        Time in seconds.

    Raises:
        ValueError: If ``segments`` is empty or a BPM is not positive.
    """
    if not segments:
        raise ValueError("bpm_segments must be non-empty")
    if _is_canonical_timing(segments):
        sb, st, bp = _canonical_arrays(segments)
        target = float(beat)
        idx = int(
            np.clip(
                np.searchsorted(sb, target + 1e-12, side="right") - 1, 0, len(sb) - 1
            )
        )
        return float(st[idx] + (target - sb[idx]) * 60.0 / bp[idx])
    ordered = tuple(sorted(segments, key=lambda item: item.start_beat))
    time_sec = -float(offset_sec)
    cursor = 0.0
    bpm = float(ordered[0].bpm)
    next_idx = 0
    while next_idx < len(ordered) and ordered[next_idx].start_beat <= cursor + 1e-12:
        bpm = float(ordered[next_idx].bpm)
        next_idx += 1
    if bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {bpm}")
    target = float(beat)
    while cursor < target - 1e-12:
        next_change = (
            ordered[next_idx].start_beat if next_idx < len(ordered) else target
        )
        next_beat = min(target, float(next_change))
        time_sec += (next_beat - cursor) * 60.0 / bpm
        cursor = next_beat
        if (
            next_idx < len(ordered)
            and abs(cursor - ordered[next_idx].start_beat) < 1e-9
        ):
            bpm = float(ordered[next_idx].bpm)
            if bpm <= 0.0:
                raise ValueError(f"BPM must be positive, got {bpm}")
            next_idx += 1
    return time_sec


def time_to_beat(
    time_sec: float,
    offset_sec: float,
    segments: TimingLadder,
) -> float:
    """Invert :func:`beat_to_time_sec`.

    Args:
        time_sec: Audio time in seconds.
        offset_sec: Simfile ``#OFFSET``.
        segments: Non-empty ``TimingSegment`` or legacy ``BpmSegment`` ladder.

    Returns:
        Beat position.

    Raises:
        ValueError: If ``segments`` is empty or a BPM is not positive.
    """
    if not segments:
        raise ValueError("bpm_segments must be non-empty")
    if _is_canonical_timing(segments):
        beats = times_to_beats_array(
            np.asarray([float(time_sec)], dtype=np.float64),
            offset_sec,
            segments,
        )
        return float(beats[0])
    ordered = tuple(sorted(segments, key=lambda item: item.start_beat))
    remaining = float(time_sec) + float(offset_sec)
    cursor = 0.0
    bpm = float(ordered[0].bpm)
    next_idx = 0
    while next_idx < len(ordered) and ordered[next_idx].start_beat <= cursor + 1e-12:
        bpm = float(ordered[next_idx].bpm)
        next_idx += 1
    if bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {bpm}")
    while remaining > 1e-12:
        next_change = (
            float(ordered[next_idx].start_beat) if next_idx < len(ordered) else np.inf
        )
        span = next_change - cursor
        span_sec = span * 60.0 / bpm
        if remaining <= span_sec + 1e-12:
            return cursor + remaining * bpm / 60.0
        remaining -= span_sec
        cursor = next_change
        bpm = float(ordered[next_idx].bpm)
        if bpm <= 0.0:
            raise ValueError(f"BPM must be positive, got {bpm}")
        next_idx += 1
    return cursor


def times_to_beats_array(
    times_sec: np.ndarray,
    offset_sec: float,
    segments: TimingLadder,
) -> np.ndarray:
    """Vectorized beat conversion over ``times_sec`` for legacy or canonical segments.

    Args:
        times_sec: Array of timestamps in seconds.
        offset_sec: Simfile ``#OFFSET``.
        segments: Non-empty ``TimingSegment`` or legacy ``BpmSegment`` ladder.

    Returns:
        1-D float64 array of beat positions.

    Raises:
        ValueError: If ``segments`` is empty or a BPM is not positive.
    """
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if not segments:
        raise ValueError("bpm_segments must be non-empty")
    if _is_canonical_timing(segments):
        sb, st, bp = _canonical_arrays(segments)
        if times.size == 0:
            return np.zeros(0, dtype=np.float64)
        idx = np.clip(
            np.searchsorted(st, times + 1e-12, side="right") - 1,
            0,
            len(sb) - 1,
        )
        beats = sb[idx] + np.maximum(0.0, times - st[idx]) * (bp[idx] / 60.0)
        has_next = idx + 1 < len(sb)
        next_sb = np.where(has_next, sb[np.minimum(idx + 1, len(sb) - 1)], np.inf)
        return np.minimum(beats, next_sb)
    if times.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.array(
        [time_to_beat(float(time), offset_sec, segments) for time in times],
        dtype=np.float64,
    )


def bpm_at_beat(
    beat: float,
    segments: TimingLadder,
) -> float:
    """Return the BPM in force at ``beat``.

    Args:
        beat: Beat position.
        segments: Non-empty BPM ladder.

    Returns:
        BPM value.

    Raises:
        ValueError: If ``segments`` is empty.
    """
    if not segments:
        raise ValueError("bpm_segments must be non-empty")
    ordered = tuple(sorted(segments, key=lambda item: item.start_beat))
    bpm = float(ordered[0].bpm)
    for segment in ordered:
        if beat + 1e-12 < segment.start_beat:
            break
        bpm = float(segment.bpm)
    return bpm
