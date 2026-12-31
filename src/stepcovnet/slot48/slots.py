"""Beat-grid 48-slot labels for DDCL placement (`omalley2025ddcl`).

Inspired by ``create_beat_dicts`` in
https://github.com/miguelomalley/DDCL/blob/5b1375c642bb708b3c66baf5d880fbf865b85097/smfiler.py
and ``label_to_vect_dict`` in ``util.py``. Labels are a length-48 binary vector
per integer beat (``M-slot48``). Chart ``#BPMS`` / ``#OFFSET`` come from our
``.chart.json`` (same SM timing as training), not ArrowVortex.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import timing_convert
from stepcovnet.slot48 import constants

TimingLadder = timing_convert.TimingLadder
_is_canonical_timing = timing_convert._is_canonical_timing
_canonical_arrays = timing_convert._canonical_arrays
beat_to_time_sec = timing_convert.beat_to_time_sec
time_to_beat = timing_convert.time_to_beat
times_to_beats_array = timing_convert.times_to_beats_array
bpm_at_beat = timing_convert.bpm_at_beat


def upsample_rhythm_bits(
    bits: Sequence[int],
    n_slots: int = constants.N_SLOTS,
) -> np.ndarray:
    """Upsample a variable-length 0/1 beat pattern to ``n_slots``.

    Port of ``label_to_vect_dict(..., force_max_len=48)`` in DDCL ``util.py``:
    ``step = n_slots / len(bits)`` and copies ``bits[j / step]`` onto the
    coarse grid.

    Args:
        bits: 0/1 occupancy at the chart's native subdivision.
        n_slots: Output length (paper: 48).

    Returns:
        Float32 vector of shape ``(n_slots,)``.

    Raises:
        ValueError: If ``n_slots`` is not positive.
    """
    if n_slots < 1:
        raise ValueError(f"n_slots must be at least 1, got {n_slots}")
    out = np.zeros((n_slots,), dtype=np.float32)
    values = [int(bit) for bit in bits]
    if not values:
        return out
    step = n_slots / len(values)
    stride = int(step)
    if stride < 1:
        stride = 1
    for index in range(0, n_slots, stride):
        source = min(len(values) - 1, int(index / step))
        out[index] = float(values[source])
    return out


def slot_index(fractional_beat: float, n_slots: int = constants.N_SLOTS) -> int:
    """Map a fractional beat into ``[0, n_slots)``.

    Args:
        fractional_beat: Beat position (integer part is the beat index).
        n_slots: Slots per beat.

    Returns:
        Slot index.

    Raises:
        ValueError: If ``n_slots`` is not positive.
    """
    if n_slots < 1:
        raise ValueError(f"n_slots must be at least 1, got {n_slots}")
    adjusted = float(fractional_beat) + 1e-9
    frac = adjusted - np.floor(adjusted)
    return int(np.floor(frac * n_slots + 1e-9)) % n_slots


def times_to_slot_matrix(
    times_sec: np.ndarray,
    offset_sec: float,
    segments: TimingLadder,
    *,
    n_slots: int = constants.N_SLOTS,
    dtype: np.typing.DTypeLike = np.float32,
) -> np.ndarray:
    """Build a ``(n_beats, n_slots)`` binary occupancy grid.

    Each encoded chart row (tap / hold head / tail) sets one slot. Beat 0 is
    included so silent intro beats stay aligned with the audio, matching
    ``create_beat_dicts`` iterating from beat 0.

    Args:
        times_sec: Onset times in seconds.
        offset_sec: Simfile ``#OFFSET``.
        segments: BPM or canonical timing ladder.
        n_slots: Slots per beat.
        dtype: Output NumPy dtype (default ``np.float32``).

    Returns:
        Binary 0/1 matrix of slot labels with requested ``dtype``.

    Raises:
        ValueError: If there are no onsets.
    """
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if times.size == 0:
        raise ValueError("times_sec must contain at least one onset")
    beats = times_to_beats_array(times, offset_sec, segments)
    last_beat = int(np.floor(float(np.max(beats)) + 1e-9))
    n_beats = last_beat + 1
    slots = np.zeros((n_beats, n_slots), dtype=dtype)
    for beat in beats:
        beat_idx = int(np.floor(beat + 1e-9))
        if beat_idx < 0:
            continue
        slots[beat_idx, slot_index(beat, n_slots=n_slots)] = 1
    return slots


def event_times_to_slot_matrix(
    times_sec: np.ndarray,
    offset_sec: float,
    segments: TimingLadder,
    *,
    n_beats: int,
    n_slots: int = constants.N_SLOTS,
    dtype: np.typing.DTypeLike = np.float32,
) -> np.ndarray:
    """Build a ``(n_beats, n_slots)`` binary grid for an optional event subset.

    Unlike :func:`times_to_slot_matrix`, returns an all-zero matrix when
    ``times_sec`` is empty so auxiliary channels (e.g. ``hold_start`` /
    ``hold_end``) align exactly to a chart's existing beat count.

    Args:
        times_sec: Event times in seconds (possibly empty).
        offset_sec: Simfile ``#OFFSET``.
        segments: BPM or canonical timing ladder.
        n_beats: Target integer beat count for the enclosing chart.
        n_slots: Slots per beat.
        dtype: Output NumPy dtype (default ``np.float32``).

    Returns:
        Binary 0/1 matrix of shape ``(max(0, n_beats), n_slots)``.
    """
    beats_count = max(0, int(n_beats))
    grid = np.zeros((beats_count, n_slots), dtype=dtype)
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if beats_count == 0 or times.size == 0:
        return grid
    beats = times_to_beats_array(times, offset_sec, segments)
    for beat in beats:
        beat_idx = int(np.floor(float(beat) + 1e-9))
        if beat_idx < 0 or beat_idx >= beats_count:
            continue
        grid[beat_idx, slot_index(float(beat), n_slots=n_slots)] = 1
    return grid


def occupied_center_times(
    matrix: np.ndarray,
    offset_sec: float,
    segments: TimingLadder,
    *,
    threshold: float = 0.5,
) -> np.ndarray:
    """Return sorted times at the center of each occupied slot.

    Args:
        matrix: Occupancy or probabilities ``(n_beats, n_slots)``.
        offset_sec: Simfile ``#OFFSET``.
        segments: BPM or canonical timing ladder.
        threshold: Cells at or above this value are occupied.

    Returns:
        Float64 times in seconds. Empty when no cell passes ``threshold``.

    Raises:
        ValueError: If ``matrix`` is not rank-2 or has no slot axis.
    """
    grid = np.asarray(matrix, dtype=np.float64)
    if grid.ndim != 2 or grid.shape[1] < 1:
        raise ValueError(f"matrix must be (n_beats, n_slots), got {grid.shape}")
    n_slots = int(grid.shape[1])
    coords = np.argwhere(grid >= float(threshold))
    if coords.size == 0:
        return np.zeros(0, dtype=np.float64)
    beats = coords[:, 0].astype(np.float64) + (
        coords[:, 1].astype(np.float64) + 0.5
    ) / float(n_slots)
    if _is_canonical_timing(segments):
        sb, st, bp = _canonical_arrays(segments)
        idx = np.clip(
            np.searchsorted(sb, beats + 1e-12, side="right") - 1, 0, len(sb) - 1
        )
        times_arr = st[idx] + (beats - sb[idx]) * (60.0 / bp[idx])
        return np.sort(times_arr)
    times = [beat_to_time_sec(float(beat), offset_sec, segments) for beat in beats]
    return np.sort(np.asarray(times, dtype=np.float64))


def beat_times_sec(
    n_beats: int,
    offset_sec: float,
    segments: TimingLadder,
) -> np.ndarray:
    """Return start times for integer beats ``0 .. n_beats`` (inclusive end).

    The extra endpoint is the start of beat ``n_beats``, used as the exclusive
    end of the last labeled beat when resampling audio (DDCL ``time_dict``).

    Args:
        n_beats: Number of labeled integer beats.
        offset_sec: Simfile ``#OFFSET``.
        segments: BPM or canonical timing ladder.

    Returns:
        Float64 times of length ``n_beats + 1``.

    Raises:
        ValueError: If ``n_beats`` is not positive.
    """
    if n_beats < 1:
        raise ValueError(f"n_beats must be at least 1, got {n_beats}")
    if _is_canonical_timing(segments):
        sb, st, bp = _canonical_arrays(segments)
        beats = np.arange(n_beats + 1, dtype=np.float64)
        idx = np.clip(
            np.searchsorted(sb, beats + 1e-12, side="right") - 1, 0, len(sb) - 1
        )
        return st[idx] + (beats - sb[idx]) * (60.0 / bp[idx])
    return np.array(
        [
            beat_to_time_sec(float(beat), offset_sec, segments)
            for beat in range(n_beats + 1)
        ],
        dtype=np.float64,
    )


def stream_features(
    n_beats: int,
    meter: int,
    segments: TimingLadder,
) -> np.ndarray:
    """Per-beat ``[meter, bpm]`` stream features.

    DDCL ``create_beat_dicts`` stores ``[difficulty_fine, cur_bpm, coarse]``;
    ``generatorify_from_fp_list_onset`` keeps only the first two
    (``models.py``).

    Args:
        n_beats: Number of integer beats.
        meter: Chart ``#METER`` (fine difficulty).
        segments: BPM ladder.

    Returns:
        Float32 array of shape ``(n_beats, 2)``.

    Raises:
        ValueError: If ``n_beats`` is not positive.
    """
    if n_beats < 1:
        raise ValueError(f"n_beats must be at least 1, got {n_beats}")
    meter_value = float(meter)
    rows = np.zeros((n_beats, constants.STREAM_DIM), dtype=np.float32)
    for beat_idx in range(n_beats):
        rows[beat_idx, 0] = meter_value
        rows[beat_idx, 1] = float(bpm_at_beat(float(beat_idx), segments))
    return rows
