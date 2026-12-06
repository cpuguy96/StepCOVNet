"""Pure-Python StepMania ``.sm`` / ``.ssc`` parser and timing engine."""

from __future__ import annotations

import collections.abc
import pathlib

from stepcovnet.dataset_prep import msd_parser, timing_engine

# Expose decimal module used by tests referencing simfile_parser.decimal.
decimal = timing_engine.decimal

# Public constants and parser/timing symbols from cohesive siblings.
BEAT_SUBDIVISION = msd_parser.BEAT_SUBDIVISION
CHART_TIMING_KEYS = msd_parser.CHART_TIMING_KEYS
MEASURE_SUBDIVISION = msd_parser.MEASURE_SUBDIVISION
MULTI_VALUE_PROPERTIES = msd_parser.MULTI_VALUE_PROPERTIES
SM_CHART_PROPERTIES = msd_parser.SM_CHART_PROPERTIES
SSC_VERSION_SPLIT_TIMING = msd_parser.SSC_VERSION_SPLIT_TIMING
BeatValue = msd_parser.BeatValue
MSDParameter = msd_parser.MSDParameter
MSDToken = msd_parser.MSDToken
Note = msd_parser.Note
NoteType = msd_parser.NoteType
ParsedChartBlock = msd_parser.ParsedChartBlock
ParsedSimfile = msd_parser.ParsedSimfile
TimedNote = msd_parser.TimedNote
lex_msd = msd_parser.lex_msd
parse_beat = msd_parser.parse_beat
parse_beat_values = msd_parser.parse_beat_values
parse_msd = msd_parser.parse_msd
round_beat_to_tick = msd_parser.round_beat_to_tick
select_timing_source = msd_parser.select_timing_source

EventTag = timing_engine.EventTag
TaggedEvent = timing_engine.TaggedEvent
TimingData = timing_engine.TimingData
TimingEngine = timing_engine.TimingEngine
TimingState = timing_engine.TimingState
build_canonical_timing_segments = timing_engine.build_canonical_timing_segments
iter_chart_notes = timing_engine.iter_chart_notes
strip_keysound_indices = timing_engine.strip_keysound_indices
time_chart_notes = timing_engine.time_chart_notes

# Non-__all__ compatibility aliases for pre-split private names.
_MULTI_VALUE_PROPERTIES = MULTI_VALUE_PROPERTIES
_CHART_TIMING_KEYS = CHART_TIMING_KEYS
_SM_CHART_PROPERTIES = SM_CHART_PROPERTIES
_MSDToken = MSDToken
_lex_msd = lex_msd
_select_timing_source = select_timing_source
_EventTag = EventTag
_TaggedEvent = TaggedEvent
_TimingState = TimingState
_strip_keysound_indices = strip_keysound_indices


def parse_sm_chart(components: tuple[str, ...]) -> ParsedChartBlock:
    if len(components) < len(SM_CHART_PROPERTIES):
        raise ValueError(
            f"expected at least {len(SM_CHART_PROPERTIES)} "
            f"chart components, got {len(components)}"
        )
    props = {
        key: val.strip()
        for key, val in zip(SM_CHART_PROPERTIES, components, strict=False)
    }
    return ParsedChartBlock(properties=props, is_ssc=False)


def parse_simfile_text(
    text: str,
    *,
    is_ssc: bool | None = None,
    strict: bool = True,
) -> ParsedSimfile:
    """Parse ``.sm`` or ``.ssc`` text into a :class:`ParsedSimfile`.

    Args:
        text: Decoded simfile text.
        is_ssc: Explicitly select SSC (True) or SM (False); when ``None``,
            auto-detect from whether the first parameter is ``#VERSION``.
        strict: When True, reject stray non-whitespace text between parameters.

    Returns:
        Parsed simfile object.
    """
    params = list(parse_msd(text, strict=strict))
    if is_ssc is None:
        is_ssc = bool(params) and params[0].key.upper() == "VERSION"

    song_props: dict[str, str] = {}
    charts: list[ParsedChartBlock] = []

    if is_ssc:
        current_chart: ParsedChartBlock | None = None
        for param in params:
            key = param.key.upper()
            val = (
                ":".join(param.components[1:])
                if key in MULTI_VALUE_PROPERTIES
                else param.value
            )
            if key == "NOTEDATA":
                if current_chart is not None:
                    charts.append(current_chart)
                current_chart = ParsedChartBlock(properties={}, is_ssc=True)
            elif current_chart is not None:
                current_chart.properties[key] = val
            else:
                song_props[key] = val
        if current_chart is not None:
            charts.append(current_chart)
    else:
        for param in params:
            key = param.key.upper()
            if key == "NOTES":
                charts.append(parse_sm_chart(param.components[1:]))
            elif key in MULTI_VALUE_PROPERTIES:
                song_props[key] = ":".join(param.components[1:])
            else:
                song_props[key] = param.value

    return ParsedSimfile(properties=song_props, charts=charts, is_ssc=is_ssc)


def load_simfile_path(
    sim_path: str | pathlib.Path,
    *,
    encodings: collections.abc.Sequence[str],
    strict: bool = True,
) -> ParsedSimfile:
    """Read and parse a simfile from disk trying encodings in order.

    Args:
        sim_path: Path to ``.ssc`` or ``.sm`` file.
        encodings: Ordered sequence of text encodings to attempt.
        strict: When True, reject stray non-whitespace text between parameters.

    Returns:
        Parsed simfile object.

    Raises:
        UnicodeDecodeError: If every encoding fails to decode the file.
        ValueError: If no encodings are provided.
    """
    path = pathlib.Path(sim_path)
    raw_bytes = path.read_bytes()
    suffix = path.suffix.lower()
    is_ssc: bool | None = (
        True if suffix == ".ssc" else False if suffix == ".sm" else None
    )

    last_error: UnicodeDecodeError | None = None
    decoded: str | None = None
    for encoding in encodings:
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc

    if decoded is None:
        if last_error is not None:
            raise UnicodeDecodeError(
                last_error.encoding,
                last_error.object,
                last_error.start,
                last_error.end,
                last_error.reason,
            ) from last_error
        raise ValueError(f"no encodings provided to read {path}")

    return parse_simfile_text(decoded, is_ssc=is_ssc, strict=strict)


_parse_sm_chart = parse_sm_chart

__all__ = [
    "BEAT_SUBDIVISION",
    "CHART_TIMING_KEYS",
    "MEASURE_SUBDIVISION",
    "MULTI_VALUE_PROPERTIES",
    "SM_CHART_PROPERTIES",
    "SSC_VERSION_SPLIT_TIMING",
    "BeatValue",
    "EventTag",
    "MSDParameter",
    "MSDToken",
    "Note",
    "NoteType",
    "ParsedChartBlock",
    "ParsedSimfile",
    "TaggedEvent",
    "TimedNote",
    "TimingData",
    "TimingEngine",
    "TimingState",
    "build_canonical_timing_segments",
    "iter_chart_notes",
    "lex_msd",
    "load_simfile_path",
    "parse_beat",
    "parse_beat_values",
    "parse_msd",
    "parse_simfile_text",
    "parse_sm_chart",
    "round_beat_to_tick",
    "select_timing_source",
    "strip_keysound_indices",
    "time_chart_notes",
]
