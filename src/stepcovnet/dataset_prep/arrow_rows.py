"""Beat-grouped quaternary arrow row encoding."""

from __future__ import annotations

import dataclasses

from stepcovnet.dataset_prep import simfile_parser

_ARROW_CHAR_RANK = {"0": 0, "1": 1, "2": 2, "3": 3}


@dataclasses.dataclass
class EncodeChartStats:
    """Per-chart counters from simfile note encoding.

    Attributes:
        mine_notes_unencoded: Mine notes ignored during encoding.
        fake_notes_unencoded: Fake notes ignored during encoding.
        lift_notes_unencoded: Lift notes ignored during encoding.
        beats_dropped_empty: Beats with no encodable player steps.
    """

    mine_notes_unencoded: int = 0
    fake_notes_unencoded: int = 0
    lift_notes_unencoded: int = 0
    beats_dropped_empty: int = 0


def note_type_to_arrow_char(note_type: simfile_parser.NoteType) -> str | None:
    """Map a simfile note type to a quaternary arrow character.

    Args:
        note_type: Simfile note type from ``simfile_parser``.

    Returns:
        ``1``, ``2``, or ``3`` for encodable types; ``None`` otherwise.
    """
    if note_type == simfile_parser.NoteType.TAP:
        return "1"
    if note_type in (
        simfile_parser.NoteType.HOLD_HEAD,
        simfile_parser.NoteType.ROLL_HEAD,
    ):
        return "2"
    if note_type == simfile_parser.NoteType.TAIL:
        return "3"
    return None


def _count_non_encodable(
    note_type: simfile_parser.NoteType,
    stats: EncodeChartStats,
) -> None:
    if note_type == simfile_parser.NoteType.MINE:
        stats.mine_notes_unencoded += 1
    elif note_type == simfile_parser.NoteType.FAKE:
        stats.fake_notes_unencoded += 1
    elif note_type == simfile_parser.NoteType.LIFT:
        stats.lift_notes_unencoded += 1


def _apply_char_to_row(row: list[str], column: int, char: str) -> None:
    if column < 0 or column > 3:
        return
    current = row[column]
    if _ARROW_CHAR_RANK[char] > _ARROW_CHAR_RANK[current]:
        row[column] = char


def build_arrow_row_with_rolls(
    beat_notes: list[simfile_parser.Note],
) -> tuple[str | None, int]:
    """Merge notes on one beat into a quaternary arrow row and 4-bit roll bitmask.

    Args:
        beat_notes: All simfile notes sharing the same beat.

    Returns:
        Tuple ``(row, roll_bitmask)`` where ``row`` is ``None`` when the beat
        encodes to ``0000``, and bit ``col`` (``1 << col`` for ``col in 0..3``)
        of ``roll_bitmask`` is set iff column ``col`` encodes as ``"2"`` from a
        ``ROLL_HEAD`` (``"4"``) note.
    """
    row = ["0", "0", "0", "0"]
    is_roll = [False, False, False, False]
    for note in beat_notes:
        char = note_type_to_arrow_char(note.note_type)
        if char is None:
            continue
        col = int(note.column)
        if col < 0 or col > 3:
            continue
        cur_rank = _ARROW_CHAR_RANK[row[col]]
        new_rank = _ARROW_CHAR_RANK[char]
        if new_rank > cur_rank:
            row[col] = char
            is_roll[col] = note.note_type == simfile_parser.NoteType.ROLL_HEAD
        elif (
            new_rank == cur_rank and note.note_type == simfile_parser.NoteType.ROLL_HEAD
        ):
            is_roll[col] = True
    merged = "".join(row)
    if merged == "0000":
        return None, 0
    roll_mask = 0
    for col in range(4):
        if row[col] == "2" and is_roll[col]:
            roll_mask |= 1 << col
    return merged, roll_mask


def build_arrow_row(beat_notes: list[simfile_parser.Note]) -> str | None:
    """Merge notes on one beat into a quaternary arrow row.

    Args:
        beat_notes: All simfile notes sharing the same beat.

    Returns:
        Four-character row, or ``None`` when the beat encodes to ``0000``.
    """
    row, _ = build_arrow_row_with_rolls(beat_notes)
    return row


def encode_timed_chart_rows_with_rolls(
    timed_notes: list[simfile_parser.TimedNote],
) -> tuple[list[float], list[str], list[int], list[list[int]], EncodeChartStats]:
    """Group timed notes by beat and build chart row sequences plus sparse roll heads.

    Args:
        timed_notes: Iterable of ``TimedNote`` objects from ``time_chart_notes``.

    Returns:
        ``times_sec``, ``arrow_rows``, ``column_codes``, sparse ``roll_heads``
        (``[[step_idx, panel_bitmask], ...]``), and encoding stats.
    """
    stats = EncodeChartStats()
    by_beat: dict[float, list[simfile_parser.Note]] = {}
    beat_to_time: dict[float, float] = {}

    for timed_note in timed_notes:
        note = timed_note.note
        char = note_type_to_arrow_char(note.note_type)
        if char is None:
            _count_non_encodable(note.note_type, stats)
        beat_key = float(note.beat)
        beat_to_time.setdefault(beat_key, float(timed_note.time))
        by_beat.setdefault(beat_key, []).append(note)

    times_sec: list[float] = []
    arrow_rows: list[str] = []
    column_codes: list[int] = []
    roll_heads: list[list[int]] = []

    for beat_key in sorted(beat_to_time):
        row, roll_mask = build_arrow_row_with_rolls(by_beat[beat_key])
        if row is None:
            stats.beats_dropped_empty += 1
            continue
        step_idx = len(arrow_rows)
        times_sec.append(beat_to_time[beat_key])
        arrow_rows.append(row)
        column_codes.append(int(row, 4))
        if roll_mask:
            roll_heads.append([step_idx, roll_mask])

    return times_sec, arrow_rows, column_codes, roll_heads, stats


def encode_timed_chart_rows(
    timed_notes: list[simfile_parser.TimedNote],
) -> tuple[list[float], list[str], list[int], EncodeChartStats]:
    """Group timed notes by beat and build chart row sequences.

    Args:
        timed_notes: Iterable of ``TimedNote`` objects from ``time_chart_notes``.

    Returns:
        ``times_sec``, ``arrow_rows``, ``column_codes``, and encoding stats.
    """
    times_sec, arrow_rows, column_codes, _roll_heads, stats = (
        encode_timed_chart_rows_with_rolls(timed_notes)
    )
    return times_sec, arrow_rows, column_codes, stats
