"""StepMania beat-to-seconds timing engine and chart note iterator."""

from __future__ import annotations

import bisect
import collections.abc
import dataclasses
import decimal
import enum
import fractions
import heapq
import math

from stepcovnet.dataset_prep import models, msd_parser


@dataclasses.dataclass(frozen=True)
class TimingData:
    """Timing events for a simfile, respecting SSC ``>= 0.7`` split timing.

    Attributes:
        bpms: Parsed ``#BPMS`` events.
        stops: Parsed ``#STOPS`` (or ``#FREEZES``) events.
        delays: Parsed ``#DELAYS`` events.
        warps: Parsed ``#WARPS`` events.
        offset: Song or chart ``#OFFSET`` in seconds.
    """

    bpms: list[msd_parser.BeatValue]
    stops: list[msd_parser.BeatValue]
    delays: list[msd_parser.BeatValue]
    warps: list[msd_parser.BeatValue]
    offset: decimal.Decimal

    @classmethod
    def from_simfile(
        cls,
        sim: msd_parser.ParsedSimfile,
        chart: msd_parser.ParsedChartBlock | None = None,
    ) -> TimingData:
        """Build timing data from a parsed simfile and optional chart.

        Args:
            sim: Parsed simfile.
            chart: Optional chart for SSC split-timing override resolution.

        Returns:
            Resolved ``TimingData`` instance.
        """
        source = msd_parser.select_timing_source(sim, chart)
        bpms_raw = source.bpms if source is sim or source.bpms else sim.bpms
        return cls(
            bpms=msd_parser.parse_beat_values(bpms_raw),
            stops=msd_parser.parse_beat_values(source.stops),
            delays=msd_parser.parse_beat_values(source.delays),
            warps=msd_parser.parse_beat_values(source.warps),
            offset=decimal.Decimal(source.offset or 0),
        )


class EventTag(enum.IntEnum):
    WARP = 0
    WARP_END = 1
    BPM = 2
    DELAY = 3
    DELAY_END = 4
    STOP = 5
    STOP_END = 6


@dataclasses.dataclass(frozen=True, order=True)
class TaggedEvent:
    beat: fractions.Fraction
    tag: EventTag
    value: decimal.Decimal = dataclasses.field(compare=False)


@dataclasses.dataclass(frozen=True)
class TimingState:
    beat: fractions.Fraction
    value: decimal.Decimal
    tag: EventTag
    time: float
    bpm: decimal.Decimal
    warp: bool

    def time_until(self, beat: fractions.Fraction, tag: EventTag) -> float:
        delta = 0.0 if self.warp else float(beat - self.beat) * 60.0 / float(self.bpm)
        if self.tag in (EventTag.STOP, EventTag.DELAY) and tag in (
            EventTag.STOP_END,
            EventTag.DELAY_END,
        ):
            delta += float(self.value)
        return delta


class TimingEngine:
    """StepMania beat-to-seconds timing state machine.

    Args:
        timing_data: Song or split-timing chart timing data.

    Raises:
        ValueError: If ``bpms`` is empty or the first BPM is not on beat 0.
    """

    def __init__(self, timing_data: TimingData) -> None:
        self.timing_data = timing_data
        bpms = sorted(timing_data.bpms, key=lambda ev: ev.beat)
        stops = sorted(timing_data.stops, key=lambda ev: ev.beat)
        delays = sorted(timing_data.delays, key=lambda ev: ev.beat)
        warps = sorted(timing_data.warps, key=lambda ev: ev.beat)
        if not bpms:
            raise ValueError("timing data has no BPM segments")
        first_bpm = bpms[0]
        if first_bpm.beat != 0:
            raise ValueError("first BPM change should be on beat 0")

        states: list[TimingState] = [
            TimingState(
                beat=fractions.Fraction(0),
                value=first_bpm.value,
                tag=EventTag.BPM,
                time=float(-timing_data.offset),
                bpm=first_bpm.value,
                warp=False,
            )
        ]

        warp_starts, warp_ends = self._coalesce_warps(warps)
        event_streams = (
            (warp_starts, EventTag.WARP),
            (warp_ends, EventTag.WARP_END),
            (bpms[1:], EventTag.BPM),
            (delays, EventTag.DELAY),
            (delays, EventTag.DELAY_END),
            (stops, EventTag.STOP),
            (stops, EventTag.STOP_END),
        )
        chronological = heapq.merge(
            *(
                [TaggedEvent(beat=ev.beat, tag=tag, value=ev.value) for ev in stream]
                for stream, tag in event_streams
            )
        )

        for event in chronological:
            prev = states[-1]
            time_now = prev.time + prev.time_until(event.beat, event.tag)
            bpm = event.value if event.tag is EventTag.BPM else prev.bpm
            warp = prev.warp
            if event.tag is EventTag.WARP:
                warp = True
            elif event.tag is EventTag.WARP_END:
                warp = False
            states.append(
                TimingState(
                    beat=event.beat,
                    value=event.value,
                    tag=event.tag,
                    time=time_now,
                    bpm=bpm,
                    warp=warp,
                )
            )

        self._states = states
        self._tagged_beats = [(state.beat, state.tag) for state in states]

    @staticmethod
    def _coalesce_warps(
        warps: list[msd_parser.BeatValue],
    ) -> tuple[list[msd_parser.BeatValue], list[msd_parser.BeatValue]]:
        zero = decimal.Decimal(0)
        starts: list[msd_parser.BeatValue] = []
        ends: list[msd_parser.BeatValue] = []
        for warp in warps:
            warp_end = warp.beat + msd_parser.parse_beat(warp.value)
            if starts and warp.beat <= ends[-1].beat:
                if warp_end > ends[-1].beat:
                    ends[-1] = msd_parser.BeatValue(beat=warp_end, value=zero)
            else:
                starts.append(msd_parser.BeatValue(beat=warp.beat, value=zero))
                ends.append(msd_parser.BeatValue(beat=warp_end, value=zero))
        return starts, ends

    def hittable(self, beat: fractions.Fraction) -> bool:
        """Return True if a note on ``beat`` is hittable (not inside a warp).

        Args:
            beat: Rational beat position.

        Returns:
            True unless the beat falls inside a warp without a stop/delay.
        """
        idx = max(0, bisect.bisect(self._tagged_beats, (beat, EventTag.STOP_END)) - 1)
        prior = self._states[idx]
        if not prior.warp:
            return True
        return (
            prior.tag in (EventTag.STOP_END, EventTag.DELAY_END) and beat == prior.beat
        )

    def time_at(self, beat: fractions.Fraction) -> float:
        """Compute song time in seconds for a hittable note on ``beat``.

        Args:
            beat: Rational beat position.

        Returns:
            Timestamp in seconds.
        """
        idx = max(0, bisect.bisect(self._tagged_beats, (beat, EventTag.STOP)) - 1)
        prior = self._states[idx]
        return prior.time + prior.time_until(beat, EventTag.STOP)


def strip_keysound_indices(line: str) -> tuple[str, list[int | None]]:
    cleaned_chars: list[str] = []
    keysounds: list[int | None] = []
    pos = 0
    length = len(line)
    while pos < length:
        ch = line[pos]
        if ch == "[":
            close = line.index("]", pos)
            if keysounds:
                keysounds[-1] = int(line[pos + 1 : close])
            pos = close + 1
            continue
        cleaned_chars.append(ch)
        keysounds.append(None)
        pos += 1
    return "".join(cleaned_chars), keysounds


def iter_chart_notes(
    chart: msd_parser.ParsedChartBlock,
) -> collections.abc.Iterator[msd_parser.Note]:
    """Iterate over all non-zero notes in a chart's note data.

    Args:
        chart: Parsed chart block with non-empty ``notes``.

    Yields:
        msd_parser.Note: msd_parser.Notes in measure/row/column order.

    Raises:
        ValueError: If ``chart.notes`` is ``None`` or contains an unknown note
            character.
    """
    raw_notes = chart.notes
    if raw_notes is None:
        raise ValueError("chart has no notes")

    for player, player_block in enumerate(raw_notes.split("&")):
        for measure_idx, measure in enumerate(player_block.split(",")):
            lines = [
                stripped
                for raw_line in measure.splitlines()
                if (stripped := raw_line.strip())
            ]
            subdivision = len(lines)
            if subdivision == 0:
                continue
            for line_idx, stripped in enumerate(lines):
                cleaned, keysounds = strip_keysound_indices(stripped)
                beat = fractions.Fraction(
                    measure_idx * 4 * subdivision + line_idx * 4,
                    subdivision,
                )
                for col, char in enumerate(cleaned):
                    if char != "0":
                        yield msd_parser.Note(
                            beat=beat,
                            column=col,
                            note_type=msd_parser.NoteType(char),
                            player=player,
                            keysound_index=keysounds[col],
                        )


def time_chart_notes(
    sim: msd_parser.ParsedSimfile,
    chart: msd_parser.ParsedChartBlock,
) -> list[msd_parser.TimedNote]:
    """Convert a chart's notes into timed notes using StepMania timing rules.

    Unhittable notes inside warp segments match StepMania's ``TAP_TO_FAKE``
    behavior: tap notes are converted to ``msd_parser.NoteType.FAKE``, while other note
    types are dropped.

    Args:
        sim: Parsed simfile.
        chart: Parsed chart block.

    Returns:
        List of ``msd_parser.TimedNote`` instances in chart order.
    """
    timing_data = TimingData.from_simfile(sim, chart)
    engine = TimingEngine(timing_data)
    timed_notes: list[msd_parser.TimedNote] = []

    for note in iter_chart_notes(chart):
        if engine.hittable(note.beat):
            timed_notes.append(
                msd_parser.TimedNote(time=engine.time_at(note.beat), note=note)
            )
        elif note.note_type is msd_parser.NoteType.TAP:
            timed_notes.append(
                msd_parser.TimedNote(
                    time=engine.time_at(note.beat),
                    note=msd_parser.Note(
                        beat=note.beat,
                        column=note.column,
                        note_type=msd_parser.NoteType.FAKE,
                        player=note.player,
                        keysound_index=note.keysound_index,
                    ),
                )
            )
    return timed_notes


def build_canonical_timing_segments(
    timing_data: TimingData,
) -> list[models.TimingSegment]:
    """Convert simfile timing events into monotonic positive-BPM segments.

    Collapses ``#STOPS``, ``#DELAYS``, ``#WARPS``, and negative-BPM scroll
    gimmicks while dropping whole skipped beat gaps so sub-beat phase stays
    aligned to the musical grid.
    """
    engine = TimingEngine(timing_data)
    states = engine._states
    raw_spans: list[tuple[float, float, float, float, float]] = []
    max_t = -math.inf
    for idx, st in enumerate(states):
        b0 = float(st.beat)
        t0 = float(st.time)
        bpm = float(st.bpm)
        if idx + 1 < len(states):
            nxt = states[idx + 1]
            b1 = float(nxt.beat)
            t1 = float(nxt.time)
        else:
            b1 = math.inf
            t1 = math.inf
        if st.warp or bpm <= 0.0:
            max_t = max(max_t, t0)
            if math.isfinite(t1):
                max_t = max(max_t, t1)
            continue
        if b1 <= b0 + 1e-12:
            max_t = max(max_t, t0)
            if math.isfinite(t1):
                max_t = max(max_t, t1)
            continue
        if not math.isfinite(b1):
            if t0 < max_t - 1e-12:
                b_resume = b0 + (max_t - t0) * bpm / 60.0
                if abs(b_resume - round(b_resume)) < 5e-4:
                    b_resume = float(round(b_resume))
                raw_spans.append((b_resume, math.inf, max_t, math.inf, bpm))
            else:
                max_t = max(max_t, t0)
                raw_spans.append((b0, math.inf, t0, math.inf, bpm))
            break
        if t1 <= max_t + 1e-4:
            max_t = max(max_t, t1)
            continue
        if t0 < max_t - 1e-12:
            b_resume = b0 + (max_t - t0) * bpm / 60.0
            if abs(b_resume - round(b_resume)) < 5e-4:
                b_resume = float(round(b_resume))
            if b_resume >= b1 - 1e-4:
                max_t = max(max_t, t1)
                continue
            raw_spans.append((b_resume, b1, max_t, t1, bpm))
        else:
            raw_spans.append((b0, b1, t0, t1, bpm))
        max_t = max(max_t, t1)

    if not raw_spans:
        raise ValueError("no positive-BPM forward timing segments")

    segments: list[models.TimingSegment] = []
    beat_shift = 0.0
    prev_end_b = 0.0
    for b0, b1, t0, _t1, bpm in raw_spans:
        cb0 = b0 - beat_shift
        gap = (cb0 - prev_end_b) if segments else cb0
        if gap > 1e-9:
            int_drop = math.floor(gap + 1e-9)
            if int_drop >= 1:
                beat_shift += int_drop
                cb0 = b0 - beat_shift
        if segments:
            prev = segments[-1]
            expected_t = prev.start_time_sec + (cb0 - prev.start_beat) * 60.0 / prev.bpm
            if abs(prev.bpm - bpm) < 1e-6 and abs(expected_t - t0) < 1e-6:
                prev_end_b = (b1 - beat_shift) if math.isfinite(b1) else math.inf
                continue
        segments.append(
            models.TimingSegment(start_beat=cb0, start_time_sec=t0, bpm=bpm)
        )
        prev_end_b = (b1 - beat_shift) if math.isfinite(b1) else math.inf
    return segments


__all__ = [
    "EventTag",
    "TaggedEvent",
    "TimingData",
    "TimingEngine",
    "TimingState",
    "build_canonical_timing_segments",
    "iter_chart_notes",
    "strip_keysound_indices",
    "time_chart_notes",
]
