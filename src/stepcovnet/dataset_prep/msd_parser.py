"""Pure-Python MSD tokenizer, beat parser, and StepMania chart dataclasses."""

from __future__ import annotations

import collections.abc
import dataclasses
import decimal
import enum
import fractions
import io
import re

MEASURE_SUBDIVISION = 192
BEAT_SUBDIVISION = MEASURE_SUBDIVISION // 4
SSC_VERSION_SPLIT_TIMING = 0.7

MULTI_VALUE_PROPERTIES = frozenset({"ATTACKS", "DISPLAYBPM"})
CHART_TIMING_KEYS = (
    "BPMS",
    "STOPS",
    "DELAYS",
    "TIMESIGNATURES",
    "TICKCOUNTS",
    "COMBOS",
    "WARPS",
    "SPEEDS",
    "SCROLLS",
    "FAKES",
    "LABELS",
)
SM_CHART_PROPERTIES = (
    "STEPSTYPE",
    "DESCRIPTION",
    "DIFFICULTY",
    "METER",
    "RADARVALUES",
    "NOTES",
)


class MSDToken(enum.Enum):
    TEXT = enum.auto()
    START_PARAMETER = enum.auto()
    NEXT_COMPONENT = enum.auto()
    END_PARAMETER = enum.auto()
    ESCAPE = enum.auto()
    COMMENT = enum.auto()


_LEXER_RULES: tuple[tuple[re.Pattern[str], MSDToken, MSDToken], ...] = (
    (re.compile(r"[^\\/:;#]+"), MSDToken.TEXT, MSDToken.TEXT),
    (re.compile(r"#"), MSDToken.START_PARAMETER, MSDToken.TEXT),
    (re.compile(r":"), MSDToken.TEXT, MSDToken.NEXT_COMPONENT),
    (re.compile(r";"), MSDToken.TEXT, MSDToken.END_PARAMETER),
    (re.compile(r"(?s)\\."), MSDToken.TEXT, MSDToken.ESCAPE),
    (re.compile(r"\\"), MSDToken.TEXT, MSDToken.TEXT),
    (re.compile(r"//[^\r\n]*"), MSDToken.COMMENT, MSDToken.COMMENT),
    (re.compile(r"/"), MSDToken.TEXT, MSDToken.TEXT),
)


@dataclasses.dataclass(frozen=True)
class MSDParameter:
    """One parsed ``#KEY:VAL1:VAL2;`` parameter from an MSD document.

    Attributes:
        components: Raw tuple ``(key, val1, ...)``.
    """

    components: tuple[str, ...]

    @property
    def key(self) -> str:
        """Parameter key name (first component)."""
        return self.components[0] if self.components else ""

    @property
    def value(self) -> str:
        """Primary parameter value (second component, or empty string)."""
        return self.components[1] if len(self.components) > 1 else ""


def lex_msd(text: str) -> collections.abc.Iterator[tuple[MSDToken, str]]:
    pos = 0
    length = len(text)
    inside_parameter = False
    last_text: str | None = None

    while pos < length:
        for regex, outside_tok, inside_tok in _LEXER_RULES[:-1]:
            match = regex.match(text, pos)
            if match is not None:
                matched = match.group(0)
                pos = match.end()
                token = inside_tok if inside_parameter else outside_tok
                break
        else:
            # Final rule matches a lone '/'.
            matched = text[pos]
            pos += 1
            token = MSDToken.TEXT

        # Recover from a missing ';' when a new '#' begins on the next line.
        if (
            matched == "#"
            and token is MSDToken.TEXT
            and last_text is not None
            and last_text[-1] in "\r\n"
        ):
            token = MSDToken.START_PARAMETER

        if token is MSDToken.START_PARAMETER:
            inside_parameter = True
        elif token is MSDToken.END_PARAMETER:
            inside_parameter = False

        if token is MSDToken.TEXT:
            last_text = matched

        yield token, matched


def parse_msd(
    text: str,
    *,
    strict: bool = True,
) -> collections.abc.Iterator[MSDParameter]:
    """Parse MSD text into a stream of :class:`MSDParameter` instances.

    Args:
        text: Full MSD document text.
        strict: When True, raise ``ValueError`` on stray non-whitespace text
            between parameters.

    Yields:
        MSDParameter: Parsed parameter objects in document order.
    """
    components: list[io.StringIO] = []
    inside_parameter = False
    last_key: str | None = None

    def push_text(chunk: str) -> None:
        if inside_parameter:
            components[-1].write(chunk)
        elif strict and chunk and not chunk.isspace() and chunk != "\ufeff":
            char = chunk.lstrip()[0]
            where = (
                "at start of document"
                if last_key is None
                else f"after {last_key!r} parameter"
            )
            raise ValueError(f"stray {char!r} encountered {where}")

    def complete_parameter() -> MSDParameter:
        nonlocal last_key, components, inside_parameter
        param = MSDParameter(tuple(buf.getvalue() for buf in components))
        last_key = param.key
        components = []
        inside_parameter = False
        return param

    for token, value in lex_msd(text):
        if token is MSDToken.TEXT:
            push_text(value)
        elif token is MSDToken.START_PARAMETER:
            if inside_parameter:
                yield complete_parameter()
            inside_parameter = True
            components.append(io.StringIO())
        elif token is MSDToken.END_PARAMETER:
            yield complete_parameter()
        elif token is MSDToken.NEXT_COMPONENT:
            components.append(io.StringIO())
        elif token is MSDToken.ESCAPE:
            push_text(value[1])
        else:
            # MSDToken.COMMENT
            pass

    if inside_parameter:
        yield complete_parameter()


def round_beat_to_tick(beat: fractions.Fraction) -> fractions.Fraction:
    """Round a rational beat to the nearest 1/48th-beat StepMania tick.

    Args:
        beat: Rational beat value.

    Returns:
        Beat rounded to the nearest ``1 / BEAT_SUBDIVISION``.
    """
    return fractions.Fraction(round(beat * BEAT_SUBDIVISION), BEAT_SUBDIVISION)


def parse_beat(raw: str | float | decimal.Decimal) -> fractions.Fraction:
    """Parse a beat literal and round to the nearest StepMania tick.

    Args:
        raw: Numeric string, float, or Decimal beat value.

    Returns:
        Exact ``Fraction`` rounded to the nearest 1/48th beat.
    """
    return round_beat_to_tick(fractions.Fraction(raw))


@dataclasses.dataclass(frozen=True)
class BeatValue:
    """A timing event occurring at a specific beat.

    Attributes:
        beat: Beat position (exact Fraction).
        value: Decimal payload (BPM, stop/delay seconds, or warp beats).
    """

    beat: fractions.Fraction
    value: decimal.Decimal


def parse_beat_values(raw: str | None) -> list[BeatValue]:
    """Parse a comma-separated ``beat=value`` timing list.

    Args:
        raw: MSD timing property string (``BPMS``, ``STOPS``, ``DELAYS``, ``WARPS``).

    Returns:
        List of ``BeatValue`` entries in source order.
    """
    items: list[BeatValue] = []
    if raw and raw.strip():
        for row in raw.split(","):
            stripped = row.strip()
            if not stripped:
                continue
            beat_str, val_str = stripped.split("=")
            items.append(
                BeatValue(
                    beat=parse_beat(beat_str.strip()),
                    value=decimal.Decimal(val_str.strip()),
                )
            )
    return items


class NoteType(enum.Enum):
    """StepMania note characters supported in chart note data.

    Attributes:
        TAP: Standard tap note (``1``).
        HOLD_HEAD: Hold start (``2``).
        TAIL: Hold or roll tail (``3``).
        ROLL_HEAD: Roll start (``4``).
        ATTACK: Attack note (``A``).
        FAKE: Unhittable fake note (``F``).
        KEYSOUND: Keysound marker (``K``).
        LIFT: Lift note (``L``).
        MINE: Mine note (``M``).
    """

    TAP = "1"
    HOLD_HEAD = "2"
    TAIL = "3"
    ROLL_HEAD = "4"
    ATTACK = "A"
    FAKE = "F"
    KEYSOUND = "K"
    LIFT = "L"
    MINE = "M"


@dataclasses.dataclass(frozen=True)
class Note:
    """One non-zero note cell in a chart's note data.

    Attributes:
        beat: Rational beat position of the note.
        column: Zero-based column index.
        note_type: StepMania note type enum.
        player: Player index (non-zero only for routine charts).
        keysound_index: Optional SSC keysound index.
    """

    beat: fractions.Fraction
    column: int
    note_type: NoteType
    player: int = 0
    keysound_index: int | None = None


@dataclasses.dataclass(frozen=True)
class TimedNote:
    """A note paired with its computed song time in seconds.

    Attributes:
        time: Song timestamp in seconds.
        note: Underlying parsed note.
    """

    time: float
    note: Note


@dataclasses.dataclass
class ParsedChartBlock:
    """One chart block parsed from an ``.sm`` or ``.ssc`` simfile.

    Attributes:
        properties: Uppercase MSD key-value mapping for the chart.
        is_ssc: True when parsed from an ``.ssc`` ``#NOTEDATA`` block.
    """

    properties: dict[str, str]
    is_ssc: bool = False

    @property
    def stepstype(self) -> str | None:
        """Chart ``#STEPSTYPE`` (e.g. ``dance-single``)."""
        return self.properties.get("STEPSTYPE")

    @property
    def description(self) -> str | None:
        """Chart ``#DESCRIPTION``."""
        return self.properties.get("DESCRIPTION")

    @property
    def difficulty(self) -> str | None:
        """Chart ``#DIFFICULTY``."""
        return self.properties.get("DIFFICULTY")

    @property
    def meter(self) -> str | None:
        """Chart ``#METER``."""
        return self.properties.get("METER")

    @property
    def chartname(self) -> str | None:
        """SSC ``#CHARTNAME`` (``None`` for ``.sm`` charts)."""
        return self.properties.get("CHARTNAME")

    @property
    def credit(self) -> str | None:
        """SSC ``#CREDIT`` (``None`` for ``.sm`` charts)."""
        return self.properties.get("CREDIT")

    @property
    def notes(self) -> str | None:
        """Chart note data (``#NOTES``, or ``#NOTES2`` alias in SSC)."""
        if "NOTES" in self.properties:
            return self.properties["NOTES"]
        if self.is_ssc:
            return self.properties.get("NOTES2")
        return None

    @property
    def bpms(self) -> str | None:
        """Chart-level ``#BPMS`` override (SSC)."""
        return self.properties.get("BPMS")

    @property
    def stops(self) -> str | None:
        """Chart-level ``#STOPS`` override (SSC)."""
        return self.properties.get("STOPS")

    @property
    def delays(self) -> str | None:
        """Chart-level ``#DELAYS`` override (SSC)."""
        return self.properties.get("DELAYS")

    @property
    def warps(self) -> str | None:
        """Chart-level ``#WARPS`` override (SSC)."""
        return self.properties.get("WARPS")

    @property
    def offset(self) -> str | None:
        """Chart-level ``#OFFSET`` override (SSC)."""
        return self.properties.get("OFFSET")


@dataclasses.dataclass
class ParsedSimfile:
    """Song-level properties and charts parsed from an ``.sm`` or ``.ssc`` file.

    Attributes:
        properties: Uppercase song-level MSD key-value mapping.
        charts: Ordered list of parsed chart blocks.
        is_ssc: True when parsed as ``.ssc`` format, False for ``.sm``.
    """

    properties: dict[str, str]
    charts: list[ParsedChartBlock]
    is_ssc: bool = False

    @property
    def version(self) -> str | None:
        """SSC ``#VERSION`` tag."""
        return self.properties.get("VERSION")

    @property
    def title(self) -> str | None:
        """Song ``#TITLE``."""
        return self.properties.get("TITLE")

    @property
    def titletranslit(self) -> str | None:
        """Song ``#TITLETRANSLIT``."""
        return self.properties.get("TITLETRANSLIT")

    @property
    def subtitle(self) -> str | None:
        """Song ``#SUBTITLE``."""
        return self.properties.get("SUBTITLE")

    @property
    def artist(self) -> str | None:
        """Song ``#ARTIST``."""
        return self.properties.get("ARTIST")

    @property
    def genre(self) -> str | None:
        """Song ``#GENRE``."""
        return self.properties.get("GENRE")

    @property
    def music(self) -> str | None:
        """Song ``#MUSIC``."""
        return self.properties.get("MUSIC")

    @property
    def offset(self) -> str | None:
        """Song ``#OFFSET``."""
        return self.properties.get("OFFSET")

    @property
    def bpms(self) -> str | None:
        """Song ``#BPMS``."""
        return self.properties.get("BPMS")

    @property
    def stops(self) -> str | None:
        """Song ``#STOPS`` (with ``#FREEZES`` alias in ``.sm``)."""
        if "STOPS" in self.properties:
            return self.properties["STOPS"]
        if not self.is_ssc:
            return self.properties.get("FREEZES")
        return None

    @property
    def delays(self) -> str | None:
        """Song ``#DELAYS``."""
        return self.properties.get("DELAYS")

    @property
    def warps(self) -> str | None:
        """Song ``#WARPS``."""
        return self.properties.get("WARPS")

    @property
    def selectable(self) -> str | None:
        """Song ``#SELECTABLE``."""
        return self.properties.get("SELECTABLE")


def select_timing_source(
    sim: ParsedSimfile,
    chart: ParsedChartBlock | None,
) -> ParsedSimfile | ParsedChartBlock:
    if (
        sim.is_ssc
        and chart is not None
        and chart.is_ssc
        and float(sim.version or "0") >= SSC_VERSION_SPLIT_TIMING
        and any(chart.properties.get(key) for key in CHART_TIMING_KEYS)
    ):
        return chart
    return sim


__all__ = [
    "BEAT_SUBDIVISION",
    "CHART_TIMING_KEYS",
    "MEASURE_SUBDIVISION",
    "MULTI_VALUE_PROPERTIES",
    "SM_CHART_PROPERTIES",
    "SSC_VERSION_SPLIT_TIMING",
    "BeatValue",
    "MSDParameter",
    "MSDToken",
    "Note",
    "NoteType",
    "ParsedChartBlock",
    "ParsedSimfile",
    "TimedNote",
    "lex_msd",
    "parse_beat",
    "parse_beat_values",
    "parse_msd",
    "round_beat_to_tick",
    "select_timing_source",
]
