"""StepMania ``.sm`` header parsing, difficulty filtering, and Groove Radar analysis."""

from __future__ import annotations

import bisect
import collections.abc
import math
import re
import typing

from stepcovnet.core import sm_media_utils
from stepcovnet.generator import groove_radar

_COMMENT_RE = re.compile(r"//[^\r\n]*")
_NOTES_HEADER_RE = re.compile(r"#NOTES[ \t]*:", re.IGNORECASE)
_HOLD_HEADS = frozenset({"2", "4"})
_STEP_HEADS = frozenset({"1", "2", "4"})


def _find_sm_tag_span(sm_text: str, tag: str) -> tuple[int, int, int] | None:
    """Return ``(start, value_start, end)`` of the first ``#TAG:...;`` header in O(n)."""
    match = re.search(rf"#{re.escape(tag)}[ \t]*:", sm_text, re.IGNORECASE)
    if match is None:
        return None
    end = sm_text.find(";", match.end())
    if end == -1:
        return None
    return (match.start(), match.end(), end)


def read_sm_tag(sm_text: str, tag: str) -> str:
    """Read the first ``#TAG:value;`` header value from ``sm_text``.

    Args:
        sm_text: Raw StepMania ``.sm`` file content.
        tag: Tag name without leading ``#`` (case-insensitive).

    Returns:
        Trimmed tag value, or ``""`` when absent.
    """
    span = _find_sm_tag_span(sm_text, tag)
    if span is None:
        return ""
    _, value_start, end = span
    return sm_text[value_start:end].strip()


def read_sm_float_tag(sm_text: str, tag: str, default: float = 0.0) -> float:
    """Read a numeric ``#TAG:value;`` header, falling back to ``default``.

    Args:
        sm_text: Raw StepMania ``.sm`` file content.
        tag: Tag name without leading ``#`` (case-insensitive).
        default: Fallback float returned when absent, non-numeric, or non-finite.

    Returns:
        Parsed finite float value, or ``default``.
    """
    raw = read_sm_tag(sm_text, tag)
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def upsert_sm_tag(sm_text: str, tag: str, value: str) -> str:
    """Replace an existing ``#TAG:...;`` entry or insert one before ``#NOTES:``.

    Args:
        sm_text: Raw StepMania ``.sm`` file content.
        tag: Tag name without leading ``#``.
        value: New tag value (sanitized for ``.sm`` syntax).

    Returns:
        Updated ``.sm`` content string.
    """
    upper_tag = tag.strip().upper()
    clean_val = sm_media_utils.sanitize_sm_tag(value)
    replacement = f"#{upper_tag}:{clean_val};"
    span = _find_sm_tag_span(sm_text, upper_tag)
    if span is not None:
        start, _, end = span
        return f"{sm_text[:start]}{replacement}{sm_text[end + 1 :]}"
    notes_match = _NOTES_HEADER_RE.search(sm_text)
    if notes_match:
        idx = notes_match.start()
        prefix = sm_text[:idx]
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        return f"{prefix}{replacement}\n{sm_text[idx:]}"
    suffix = "" if (not sm_text or sm_text.endswith("\n")) else "\n"
    return f"{sm_text}{suffix}{replacement}\n"


def parse_sm_bpms(bpms_raw: str) -> list[tuple[float, float]]:
    """Parse a ``#BPMS`` string into sorted ``(beat, bpm)`` pairs.

    Args:
        bpms_raw: Raw value from a ``#BPMS:...;`` header.

    Returns:
        Sorted list of ``(beat, bpm)`` tuples, defaulting to ``[(0.0, 120.0)]``.
    """
    pairs: list[tuple[float, float]] = []
    for item in bpms_raw.split(","):
        if "=" not in item:
            continue
        left, right = item.split("=", 1)
        try:
            beat = float(left.strip())
            raw_bpm = float(right.strip())
        except ValueError:
            continue
        if not (math.isfinite(beat) and math.isfinite(raw_bpm)):
            continue
        bpm = max(raw_bpm, groove_radar.MIN_BPM)
        pairs.append((beat, bpm))
    if not pairs:
        return [(0.0, 120.0)]
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def _beats_to_seconds(
    beats: list[float],
    bpms: list[tuple[float, float]],
    offset_sec: float,
) -> list[float]:
    """Convert monotonically ordered chart beats to audio timestamps (seconds).

    Args:
        beats: Beat positions starting at 0.
        bpms: Sorted ``(beat, bpm)`` segments.
        offset_sec: StepMania ``#OFFSET`` value in seconds.

    Returns:
        Corresponding timestamps in seconds.
    """
    if not beats:
        return []
    seg_starts: list[float] = [bpms[0][0]]
    seg_bpms: list[float] = [bpms[0][1]]
    seg_times: list[float] = [-offset_sec]
    for b_pos, bpm in bpms[1:]:
        prev_b = seg_starts[-1]
        prev_bpm = seg_bpms[-1]
        dt = (b_pos - prev_b) * (60.0 / prev_bpm) if b_pos > prev_b else 0.0
        seg_starts.append(b_pos)
        seg_bpms.append(bpm)
        seg_times.append(seg_times[-1] + dt)

    times: list[float] = []
    seg_idx = 0
    for beat in beats:
        while seg_idx + 1 < len(seg_starts) and beat >= seg_starts[seg_idx + 1]:
            seg_idx += 1
        t = seg_times[seg_idx] + (beat - seg_starts[seg_idx]) * (
            60.0 / seg_bpms[seg_idx]
        )
        times.append(t)
    return times


def _compute_peak_nps(step_times: list[float]) -> float:
    """Return peak rows/sec over a 4-second sliding window.

    Args:
        step_times: Sorted step-row timestamps in seconds.

    Returns:
        Peak density in notes (rows) per second.
    """
    if not step_times:
        return 0.0
    span = max(step_times[-1] - step_times[0], groove_radar.MIN_SONG_SECONDS)
    window = max(
        min(groove_radar.VOLTAGE_WINDOW_SEC, span), groove_radar.MIN_SONG_SECONDS
    )
    peak_count = 0
    for idx, start_t in enumerate(step_times):
        end_idx = bisect.bisect_left(
            step_times, start_t + window - groove_radar.WINDOW_EPS_SEC, lo=idx
        )
        count = end_idx - idx
        if count > peak_count:
            peak_count = count
    return float(peak_count) / window


def _parse_single_note_block(
    block: str,
    bpms: list[tuple[float, float]],
    offset_sec: float,
) -> dict[str, typing.Any] | None:
    """Parse one ``#NOTES:`` block body into counts, peak NPS, and Groove Radar.

    Args:
        block: Text following ``#NOTES:`` up to its terminating ``;``.
        bpms: Parsed ``(beat, bpm)`` segments from the header.
        offset_sec: Parsed ``#OFFSET`` value in seconds.

    Returns:
        Difficulty summary dict, or ``None`` if the block is malformed.
    """
    cleaned = _COMMENT_RE.sub("", block)
    parts = cleaned.split(":", 5)
    if len(parts) < 6:
        return None
    diff_name = parts[2].strip() or "Challenge"
    raw_meter = parts[3].strip()
    try:
        meter = int(raw_meter)
    except ValueError:
        meter = 0
    note_data = parts[5]

    beat_arrows: list[tuple[float, str]] = []
    steps = 0
    taps = 0
    jumps = 0
    holds = 0
    rolls = 0
    active_hold = [False, False, False, False]
    validity_errors = 0
    for m_idx, measure in enumerate(note_data.split(",")):
        rows = [line.strip() for line in measure.splitlines() if line.strip()]
        if not rows:
            continue
        denom = float(len(rows))
        for r_idx, arrow in enumerate(rows):
            norm = arrow[:4].ljust(4, "0")
            if norm == "0000":
                continue
            beat = 4.0 * float(m_idx) + 4.0 * (float(r_idx) / denom)
            beat_arrows.append((beat, norm))
            head_count = sum(1 for ch in norm if ch in _STEP_HEADS)
            if head_count > 0:
                steps += 1
                if head_count >= 2:
                    jumps += 1
                else:
                    taps += 1
            holds += sum(1 for ch in norm if ch == "2")
            rolls += sum(1 for ch in norm if ch == "4")
            for col_idx, ch in enumerate(norm):
                if ch in _HOLD_HEADS:
                    if active_hold[col_idx]:
                        validity_errors += 1
                    active_hold[col_idx] = True
                elif ch == "3":
                    if active_hold[col_idx]:
                        active_hold[col_idx] = False
                    else:
                        validity_errors += 1
                elif ch == "1" and active_hold[col_idx]:
                    validity_errors += 1
    validity_errors += sum(1 for held in active_hold if held)

    beats = [b for b, _ in beat_arrows]
    times = _beats_to_seconds(beats, bpms, offset_sec)
    note_rows = [
        (f"{t:.6f}", arrow) for t, (_, arrow) in zip(times, beat_arrows, strict=True)
    ]
    step_times = [
        t
        for t, (_, arrow) in zip(times, beat_arrows, strict=True)
        if any(ch in _STEP_HEADS for ch in arrow)
    ]
    primary_bpm = bpms[0][1]
    radar = groove_radar.compute_groove_radar(
        note_rows,
        bpm=primary_bpm,
        anchor_time_sec=-offset_sec,
    )
    return {
        "name": diff_name,
        "meter": meter,
        "steps": steps,
        "taps": taps,
        "jumps": jumps,
        "holds": holds,
        "rolls": rolls,
        "peak_nps": round(_compute_peak_nps(step_times), 2),
        "validity_errors": validity_errors,
        "radar": {
            "stream": round(radar.stream, 3),
            "voltage": round(radar.voltage, 3),
            "air": round(radar.air, 3),
            "freeze": round(radar.freeze, 3),
            "chaos": round(radar.chaos, 3),
        },
    }


def _iter_notes_block_spans(sm_text: str) -> list[tuple[int, int, int]]:
    """Return ``(start, header_end, end_excl)`` for each real ``#NOTES:...;`` block.

    Masks ``//`` line comments with equal-length spaces before scanning so
    commented ``#NOTES:`` markers or semicolons inside comments never fabricate
    or prematurely truncate a chart block while preserving exact string indices.
    """
    masked = _COMMENT_RE.sub(lambda m: " " * len(m.group(0)), sm_text)
    spans: list[tuple[int, int, int]] = []
    pos = 0
    while (match := _NOTES_HEADER_RE.search(masked, pos)) is not None:
        end = masked.find(";", match.end())
        if end == -1:
            break
        spans.append((match.start(), match.end(), end + 1))
        pos = end + 1
    return spans


def filter_sm_difficulties(
    sm_text: str,
    difficulties: collections.abc.Iterable[str] | None,
) -> str:
    """Filter ``#NOTES:`` blocks in ``sm_text`` to the requested difficulty names.

    Preserves all ``.sm`` header tags and inter-block comments untouched while
    keeping matching ``#NOTES:`` blocks in their original order. If
    ``difficulties`` is empty/``None`` or no blocks match, returns ``sm_text``
    unchanged so a playable chart is always retained.

    Args:
        sm_text: Raw StepMania ``.sm`` file content.
        difficulties: Requested difficulty names (case-insensitive, e.g.
            ``["Hard", "Challenge"]``).

    Returns:
        Filtered ``.sm`` content string.
    """
    if difficulties is None:
        return sm_text
    wanted = {str(item).strip().lower() for item in difficulties if str(item).strip()}
    if not wanted:
        return sm_text

    spans = _iter_notes_block_spans(sm_text)
    if not spans:
        return sm_text

    keep_flags: list[bool] = []
    for _, header_end, end_excl in spans:
        body = _COMMENT_RE.sub("", sm_text[header_end : end_excl - 1])
        parts = body.split(":", 5)
        if len(parts) < 6:
            keep_flags.append(False)
            continue
        diff_name = (parts[2].strip() or "Challenge").lower()
        keep_flags.append(diff_name in wanted)

    if not any(keep_flags):
        return sm_text

    pieces: list[str] = []
    cursor = 0
    for (start, _, end_excl), keep in zip(spans, keep_flags, strict=True):
        pieces.append(sm_text[cursor:start])
        if keep:
            pieces.append(sm_text[start:end_excl])
        cursor = end_excl
    tail = sm_text[cursor:]
    masked_tail = _COMMENT_RE.sub(lambda m: " " * len(m.group(0)), tail)
    unterminated = _NOTES_HEADER_RE.search(masked_tail)
    if unterminated is not None:
        tail = tail[: unterminated.start()]
    pieces.append(tail)
    collapsed = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    return f"{collapsed}\n"


def summarize_sm_difficulties(sm_text: str) -> list[dict[str, typing.Any]]:
    """Parse ``.sm`` difficulties and compute step stats and 5-axis Groove Radar.

    Args:
        sm_text: Raw StepMania ``.sm`` file content.

    Returns:
        List of difficulty summary dictionaries with step counts, peak NPS, and
        normalized ``radar`` axes (``stream``, ``voltage``, ``air``, ``freeze``,
        ``chaos``).
    """
    bpms = parse_sm_bpms(read_sm_tag(sm_text, "BPMS"))
    raw_offset = read_sm_tag(sm_text, "OFFSET")
    try:
        offset_sec = float(raw_offset) if raw_offset else 0.0
    except ValueError:
        offset_sec = 0.0

    summaries: list[dict[str, typing.Any]] = []
    for _, header_end, end_excl in _iter_notes_block_spans(sm_text):
        parsed = _parse_single_note_block(
            sm_text[header_end : end_excl - 1], bpms, offset_sec
        )
        if parsed is not None:
            summaries.append(parsed)
    return summaries


__all__ = [
    "filter_sm_difficulties",
    "parse_sm_bpms",
    "read_sm_float_tag",
    "read_sm_tag",
    "summarize_sm_difficulties",
    "upsert_sm_tag",
]
