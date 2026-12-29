"""StepMania Groove Radar (Stream, Voltage, Air, Freeze, Chaos) calculation.

Computes normalized ``[0.0, 1.0]`` Groove Radar values matching StepMania 5
``NoteDataUtil`` / classic DDR conventions:

- **Stream**: Overall step-row density (rows with taps/holds/rolls per second),
  normalized by ``STREAM_MAX_NPS`` (``7.0`` steps/s = ``1.000``).
- **Voltage**: Peak step-row density over a sliding ``VOLTAGE_WINDOW_SEC``
  window, normalized by ``VOLTAGE_MAX_NPS`` (``10.0`` steps/s = ``600``/min =
  ``1.000``).
- **Air**: Multi-arrow step-row (jump/hand/quad) density per second, normalized
  by ``AIR_MAX_JPS`` (``55 / 60`` jumps/s = ``55`` jumps/min = ``1.000``).
- **Freeze**: Total paired hold/roll beat duration divided by chart beat span,
  normalized by ``FREEZE_FULL_BEAT_RATIO`` (``0.5`` = ``50%`` held = ``1.000``).
- **Chaos**: Fraction of step rows landing off standard 4th/8th-note grid ticks
  (``12th``, ``16th``, ``24th``, ``32nd``, ``48th``, ``64th``, ``192nd``).
"""

from __future__ import annotations

import bisect
import dataclasses
import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stepcovnet import beat_tracking

MIN_BPM = 1.0
SECONDS_PER_MINUTE = 60.0
TICKS_PER_BEAT = 48
EIGHTH_NOTE_TICKS = 24
MIN_SONG_SECONDS = 1.0
MIN_SONG_BEATS = 1.0

# Canonical StepMania / DDR normalization ceilings (value 1.000).
STREAM_MAX_NPS = 7.0
VOLTAGE_WINDOW_SEC = 4.0
VOLTAGE_MAX_NPS = 10.0
AIR_MAX_JPS = 55.0 / 60.0
FREEZE_FULL_BEAT_RATIO = 0.5
RADAR_MIN = 0.0
RADAR_MAX = 1.0
WINDOW_EPS_SEC = 1e-9

NUM_COLUMNS = 4
TAP_CHAR = "1"
STEP_HEAD_CHARS = frozenset({"1", "2", "4"})
HOLD_HEAD_CHARS = frozenset({"2", "4"})
HOLD_TAIL_CHAR = "3"
EMPTY_CHAR = "0"


@dataclasses.dataclass(frozen=True)
class GrooveRadar:
    """Normalized StepMania Groove Radar tuple for a single chart.

    Attributes:
        stream: Overall step-row density in ``[0.0, 1.0]``.
        voltage: Peak windowed step-row density in ``[0.0, 1.0]``.
        air: Jump/hand/quad row density in ``[0.0, 1.0]``.
        freeze: Paired hold/roll duration coverage in ``[0.0, 1.0]``.
        chaos: Off-8th-note rhythmic subdivision ratio in ``[0.0, 1.0]``.
    """

    stream: float = 0.0
    voltage: float = 0.0
    air: float = 0.0
    freeze: float = 0.0
    chaos: float = 0.0

    def format_sm(self) -> str:
        """Format values as StepMania ``s,v,a,f,c`` radar string."""
        return (
            f"{self.stream:.3f},{self.voltage:.3f},{self.air:.3f},"
            f"{self.freeze:.3f},{self.chaos:.3f}"
        )

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        """Return ``(stream, voltage, air, freeze, chaos)`` as a float tuple."""
        return (self.stream, self.voltage, self.air, self.freeze, self.chaos)


def _clamp_radar(value: float) -> float:
    """Clamp a raw radar value into ``[RADAR_MIN, RADAR_MAX]``.

    Args:
        value: Unclamped radar metric value.

    Returns:
        Value clamped to ``[0.0, 1.0]``.
    """
    return float(min(RADAR_MAX, max(RADAR_MIN, value)))


def _merge_tick_cells(events: list[str]) -> list[str]:
    """Combine multiple 4-column arrow strings landing on the same tick.

    Args:
        events: List of 4-character StepMania arrow strings at one tick.

    Returns:
        Length-``NUM_COLUMNS`` list of merged cell character sets (as strings
        containing unique non-empty note markers seen in each column).
    """
    merged = [""] * NUM_COLUMNS
    for arrow in events:
        norm = str(arrow).zfill(NUM_COLUMNS)[:NUM_COLUMNS]
        for col in range(NUM_COLUMNS):
            ch = norm[col]
            if ch != EMPTY_CHAR and ch not in merged[col]:
                merged[col] += ch
    return merged


def _compute_peak_window_nps(step_times: list[float], song_seconds: float) -> float:
    """Compute peak step-row density across a sliding time window.

    Args:
        step_times: Sorted timestamps (seconds) of step rows.
        song_seconds: Active chart duration in seconds (at least
            ``MIN_SONG_SECONDS``).

    Returns:
        Maximum observed steps per second in any window of length
        ``min(VOLTAGE_WINDOW_SEC, song_seconds)``.
    """
    if not step_times:
        return 0.0
    eff_window = max(min(VOLTAGE_WINDOW_SEC, song_seconds), MIN_SONG_SECONDS)
    peak_count = 0
    for idx, start_t in enumerate(step_times):
        end_idx = bisect.bisect_left(
            step_times, start_t + eff_window - WINDOW_EPS_SEC, lo=idx
        )
        count = end_idx - idx
        if count > peak_count:
            peak_count = count
    return float(peak_count) / eff_window


def compute_groove_radar(
    note_rows: list[tuple[str, str]],
    *,
    bpm: float,
    anchor_time_sec: float = 0.0,
    beat_grid: beat_tracking.BeatGrid | None = None,
) -> GrooveRadar:
    """Compute StepMania Groove Radar metrics from generated chart rows.

    Duplicate timestamps that quantize to the same 48-tick-per-beat slot are
    merged before counting jumps, holds, and step density so unmerged inputs
    produce accurate values.

    Args:
        note_rows: Sequence of ``(timestamp_str, arrow_str)`` tuples.
        bpm: Song tempo in beats per minute (used when ``beat_grid`` is None).
        anchor_time_sec: Reference anchor time corresponding to beat 0.
        beat_grid: Optional :class:`stepcovnet.beat_tracking.BeatGrid` for
            variable-tempo beat mapping.

    Returns:
        Populated :class:`GrooveRadar` instance with values in ``[0.0, 1.0]``.
    """
    if not note_rows:
        return GrooveRadar()

    bpm_f = max(float(bpm), MIN_BPM)
    times_list = [float(t) for t, _ in note_rows]
    if beat_grid is not None:
        np_mod = importlib.import_module("numpy")
        times_arr = np_mod.asarray(times_list, dtype=np_mod.float64)
        raw_beats_seq = beat_grid.times_to_beats(
            times_arr, anchor_time_sec=anchor_time_sec
        )
        ticks_seq = np_mod.rint(raw_beats_seq * float(TICKS_PER_BEAT)).astype(int)
    else:
        beats_per_sec = bpm_f / SECONDS_PER_MINUTE
        raw_beats_seq = [(t - anchor_time_sec) * beats_per_sec for t in times_list]
        ticks_seq = [int(round(b * float(TICKS_PER_BEAT))) for b in raw_beats_seq]

    by_tick: dict[int, tuple[float, float, list[str]]] = {}
    for tick_val, time_val, beat_val, (_, arrow) in zip(
        ticks_seq, times_list, raw_beats_seq, note_rows, strict=True
    ):
        norm = str(arrow).zfill(NUM_COLUMNS)[:NUM_COLUMNS]
        if not any(ch != EMPTY_CHAR for ch in norm):
            continue
        tick = int(tick_val)
        entry = by_tick.get(tick)
        if entry is None:
            by_tick[tick] = (float(time_val), float(beat_val), [norm])
        else:
            entry[2].append(norm)

    if not by_tick:
        return GrooveRadar()

    sorted_ticks = sorted(by_tick)
    active_hold_start: list[float | None] = [None] * NUM_COLUMNS
    step_times: list[float] = []
    active_times: list[float] = []
    active_beats: list[float] = []
    num_jumps = 0
    num_chaos_steps = 0
    total_hold_beats = 0.0

    for tick in sorted_ticks:
        t_sec, beat_pos, events = by_tick[tick]
        cells = _merge_tick_cells(events)
        head_cols = 0
        row_has_event = False
        for col in range(NUM_COLUMNS):
            chars = cells[col]
            if not chars:
                continue
            was_active = active_hold_start[col] is not None
            has_head = any(ch in HOLD_HEAD_CHARS for ch in chars)
            has_tail = HOLD_TAIL_CHAR in chars
            has_tap = TAP_CHAR in chars
            if has_tail and has_head:
                if was_active:
                    start_beat = active_hold_start[col]
                    assert start_beat is not None
                    total_hold_beats += max(0.0, beat_pos - start_beat)
                    active_hold_start[col] = None
                    row_has_event = True
                else:
                    # Zero-length same-tick head+tail collapses to a tap.
                    head_cols += 1
                    row_has_event = True
            elif has_head:
                if not was_active:
                    active_hold_start[col] = beat_pos
                    head_cols += 1
                    row_has_event = True
            elif has_tail:
                if was_active:
                    start_beat = active_hold_start[col]
                    assert start_beat is not None
                    total_hold_beats += max(0.0, beat_pos - start_beat)
                    active_hold_start[col] = None
                    row_has_event = True
                elif has_tap:
                    head_cols += 1
                    row_has_event = True
            elif has_tap and not was_active:
                head_cols += 1
                row_has_event = True

        if row_has_event:
            active_times.append(t_sec)
            active_beats.append(beat_pos)
        if head_cols > 0:
            step_times.append(t_sec)
            if head_cols >= 2:
                num_jumps += 1
            if (tick % EIGHTH_NOTE_TICKS) != 0:
                num_chaos_steps += 1

    num_steps = len(step_times)
    if num_steps == 0:
        return GrooveRadar()

    song_seconds = max(active_times[-1] - active_times[0], MIN_SONG_SECONDS)
    song_beats = max(active_beats[-1] - active_beats[0], MIN_SONG_BEATS)

    stream = _clamp_radar((float(num_steps) / song_seconds) / STREAM_MAX_NPS)
    peak_nps = _compute_peak_window_nps(step_times, song_seconds)
    voltage = _clamp_radar(peak_nps / VOLTAGE_MAX_NPS)
    air = _clamp_radar((float(num_jumps) / song_seconds) / AIR_MAX_JPS)
    freeze = _clamp_radar((total_hold_beats / song_beats) / FREEZE_FULL_BEAT_RATIO)
    chaos = _clamp_radar(float(num_chaos_steps) / float(num_steps))
    return GrooveRadar(
        stream=stream,
        voltage=voltage,
        air=air,
        freeze=freeze,
        chaos=chaos,
    )


__all__ = [
    "AIR_MAX_JPS",
    "EIGHTH_NOTE_TICKS",
    "FREEZE_FULL_BEAT_RATIO",
    "GrooveRadar",
    "MIN_BPM",
    "MIN_SONG_BEATS",
    "MIN_SONG_SECONDS",
    "RADAR_MAX",
    "RADAR_MIN",
    "SECONDS_PER_MINUTE",
    "STREAM_MAX_NPS",
    "TICKS_PER_BEAT",
    "VOLTAGE_MAX_NPS",
    "VOLTAGE_WINDOW_SEC",
    "WINDOW_EPS_SEC",
    "compute_groove_radar",
]
