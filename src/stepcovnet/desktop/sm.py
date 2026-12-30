"""StepMania ``.sm`` parsing, Groove Radar summaries, Quick Polish, and ZIP export."""

from __future__ import annotations

import bisect
import collections.abc
import contextlib
import importlib
import math
import ntpath
import os
import pathlib
import re
import shutil
import tempfile
import typing
import wave
import zipfile

from stepcovnet.core import sm_media_utils
from stepcovnet.generator import groove_radar


def _require_soundfile() -> typing.Any:
    """Return ``soundfile`` module, importing it lazily on first audio probe."""
    existing = globals().get("soundfile")
    if existing is not None:
        return existing
    mod = importlib.import_module("soundfile")
    globals()["soundfile"] = mod
    return mod


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve optional ``soundfile`` module on attribute access."""
    if name == "soundfile":
        return _require_soundfile()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".mp3", ".wav", ".ogg", ".flac", ".m4a")
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".gif")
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


def probe_audio_info(audio_path: str | pathlib.Path) -> tuple[float, int, int, str]:
    """Probe basic audio properties without decoding the full waveform.

    Uses ``soundfile.info`` first, falling back to stdlib ``wave`` for PCM WAV
    files and returning zeroed metrics if probing fails.

    Args:
        audio_path: Path to an audio file.

    Returns:
        Tuple of ``(duration_sec, sample_rate, channels, format_label)``.
    """
    path = pathlib.Path(audio_path)
    ext = path.suffix.lstrip(".").upper() or "AUDIO"
    if not path.is_file():
        return (0.0, 0, 0, ext)
    try:
        info = _require_soundfile().info(str(path))
        fmt = str(info.format or ext).upper()
        return (float(info.duration), int(info.samplerate), int(info.channels), fmt)
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = int(wf.getframerate())
                frames = int(wf.getnframes())
                channels = int(wf.getnchannels())
                duration = float(frames) / float(sr) if sr > 0 else 0.0
                return (duration, sr, channels, "WAV")
        except (OSError, wave.Error, EOFError):
            pass
    return (0.0, 0, 0, ext)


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
    """Read a numeric ``#TAG:value;`` header, falling back to ``default``."""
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
            bpm = max(float(right.strip()), groove_radar.MIN_BPM)
        except ValueError:
            continue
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
                if ch in {"2", "4"}:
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


def atomic_write_text(dest_path: pathlib.Path, content: str) -> None:
    """Write ``content`` to ``dest_path`` atomically via a same-directory temp file.

    Args:
        dest_path: Target file path.
        content: UTF-8 text content to persist.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = pathlib.Path(tmp_f.name)
            tmp_f.write(content)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        tmp_path.replace(dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _resolve_dedicated_song_dir(
    chart_record: dict[str, typing.Any],
) -> pathlib.Path | None:
    """Return a chart's dedicated song folder, or ``None`` for standalone ``.sm`` files.

    Treats blank ``song_dir`` and legacy standalone records where
    ``song_dir == output_dir`` as having no dedicated song folder so operations
    never mutate, copy, or archive the parent output directory.
    """
    song_dir_raw = str(chart_record.get("song_dir") or "").strip()
    if not song_dir_raw:
        return None
    song_dir = pathlib.Path(song_dir_raw).resolve()
    output_dir_raw = str(chart_record.get("output_dir") or "").strip()
    if output_dir_raw and song_dir == pathlib.Path(output_dir_raw).resolve():
        return None
    return song_dir


def _validate_artwork_slot(
    song_dir: pathlib.Path | None,
    *,
    image_path: str | None,
    clear: bool,
) -> tuple[pathlib.Path | None, str, bool]:
    """Validate one artwork slot upfront without touching disk."""
    clean_path = image_path.strip() if isinstance(image_path, str) else ""
    if not clean_path and not clear:
        return (None, "", False)
    if song_dir is None:
        raise ValueError(
            "Artwork customization requires a StepMania song folder "
            "(not a standalone .sm file)."
        )
    if clear and not clean_path:
        return (None, "", True)
    src_img = pathlib.Path(clean_path)
    if not src_img.is_file():
        raise FileNotFoundError(f"Artwork image not found: {src_img}")
    ext = src_img.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {ext or '(none)'}")
    return (src_img, ext, False)


def _apply_artwork_slot(
    sm_text: str,
    updated: dict[str, typing.Any],
    *,
    song_dir: pathlib.Path,
    tag: str,
    stem: str,
    url_key: str,
    src_img: pathlib.Path | None,
    ext: str,
    clear: bool,
    register_media: typing.Callable[[str | pathlib.Path], str] | None,
) -> str:
    """Atomically install or clear a pre-validated StepMania artwork slot."""
    if clear and src_img is None:
        for old_ext in SUPPORTED_IMAGE_EXTENSIONS:
            old_img = song_dir / f"{stem}{old_ext}"
            if old_img.is_file() or old_img.is_symlink():
                with contextlib.suppress(OSError):
                    old_img.unlink()
        updated[url_key] = ""
        return upsert_sm_tag(sm_text, tag, "")

    assert src_img is not None
    song_dir.mkdir(parents=True, exist_ok=True)
    dest_img = song_dir / f"{stem}{ext}"
    same_target = (
        dest_img.exists()
        and not dest_img.is_symlink()
        and src_img.resolve() == dest_img.resolve()
    )
    if not same_target:
        tmp_path: pathlib.Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(song_dir),
                prefix=f".{stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_f:
                tmp_path = pathlib.Path(tmp_f.name)
            shutil.copy2(src_img, tmp_path)
            tmp_path.replace(dest_img)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
    for old_ext in SUPPORTED_IMAGE_EXTENSIONS:
        old_img = song_dir / f"{stem}{old_ext}"
        if old_img != dest_img and (old_img.is_file() or old_img.is_symlink()):
            with contextlib.suppress(OSError):
                old_img.unlink()
    updated[url_key] = register_media(dest_img) if register_media is not None else ""
    return upsert_sm_tag(sm_text, tag, dest_img.name)


def apply_quick_polish(
    chart_record: dict[str, typing.Any],
    *,
    offset_delta_ms: float | None = None,
    offset_sec: float | None = None,
    title: str | None = None,
    artist: str | None = None,
    subtitle: str | None = None,
    genre: str | None = None,
    sample_start_sec: float | None = None,
    sample_length_sec: float | None = None,
    cover_image_path: str | None = None,
    clear_cover: bool = False,
    banner_image_path: str | None = None,
    clear_banner: bool = False,
    bg_image_path: str | None = None,
    clear_bg: bool = False,
    register_media: typing.Callable[[str | pathlib.Path], str] | None = None,
) -> dict[str, typing.Any]:
    """Update ``.sm`` header metadata and optional artwork atomically.

    Args:
        chart_record: Existing chart payload dictionary containing ``sm_path``.
        offset_delta_ms: Relative offset nudge in milliseconds (applied to
            current ``#OFFSET`` when ``offset_sec`` is ``None``).
        offset_sec: Explicit ``#OFFSET`` value in seconds.
        title: Optional updated ``#TITLE`` tag.
        artist: Optional updated ``#ARTIST`` tag.
        subtitle: Optional updated ``#SUBTITLE`` tag.
        genre: Optional updated ``#GENRE`` tag.
        sample_start_sec: Optional ``#SAMPLESTART`` preview start in seconds.
        sample_length_sec: Optional ``#SAMPLELENGTH`` preview duration in seconds.
        cover_image_path: Optional image file path to copy as ``jacket<ext>``.
        clear_cover: Remove the chart's ``#JACKET`` artwork when ``True``.
        banner_image_path: Optional image file path to copy as ``banner<ext>``.
        clear_banner: Remove the chart's ``#BANNER`` artwork when ``True``.
        bg_image_path: Optional image file path to copy as ``bg<ext>``.
        clear_bg: Remove the chart's ``#BACKGROUND`` artwork when ``True``.
        register_media: Optional callback returning a served ``/api/media/<id>``
            URL for a local file path.

    Returns:
        Refreshed chart payload dictionary.

    Raises:
        FileNotFoundError: If the chart's ``.sm`` file or supplied artwork image
            does not exist.
    """
    sm_path = pathlib.Path(str(chart_record["sm_path"]))
    if not sm_path.is_file():
        raise FileNotFoundError(f"Simfile not found: {sm_path}")
    if sm_path.suffix.lower() != ".sm":
        raise ValueError("Quick Polish only supports StepMania .sm charts.")
    sm_text = sm_path.read_text(encoding="utf-8")

    raw_cur_offset = read_sm_tag(sm_text, "OFFSET")
    try:
        current_offset = float(raw_cur_offset) if raw_cur_offset else 0.0
    except ValueError:
        current_offset = 0.0

    new_offset = current_offset
    if offset_sec is not None:
        parsed_offset = float(offset_sec)
        if not math.isfinite(parsed_offset):
            raise ValueError("Offset must be a finite number.")
        new_offset = parsed_offset
        sm_text = upsert_sm_tag(sm_text, "OFFSET", f"{new_offset:.6f}")
    elif offset_delta_ms is not None:
        parsed_delta = float(offset_delta_ms)
        if not math.isfinite(parsed_delta):
            raise ValueError("Offset delta must be a finite number.")
        new_offset = current_offset + parsed_delta / 1000.0
        sm_text = upsert_sm_tag(sm_text, "OFFSET", f"{new_offset:.6f}")

    updated = dict(chart_record)
    updated["offset_sec"] = round(new_offset, 6)

    for field, tag, value in (
        ("title", "TITLE", title),
        ("artist", "ARTIST", artist),
        ("subtitle", "SUBTITLE", subtitle),
        ("genre", "GENRE", genre),
    ):
        if value is not None:
            clean_val = sm_media_utils.sanitize_sm_tag(value)
            sm_text = upsert_sm_tag(sm_text, tag, clean_val)
            updated[field] = clean_val

    if sample_start_sec is not None:
        parsed_start = float(sample_start_sec)
        if not math.isfinite(parsed_start) or parsed_start < 0.0:
            raise ValueError("Preview start must be a non-negative number.")
        sm_text = upsert_sm_tag(sm_text, "SAMPLESTART", f"{parsed_start:.3f}")
        updated["sample_start_sec"] = round(parsed_start, 3)
    if sample_length_sec is not None:
        parsed_len = float(sample_length_sec)
        if not math.isfinite(parsed_len) or parsed_len <= 0.0:
            raise ValueError("Preview length must be a positive number.")
        sm_text = upsert_sm_tag(sm_text, "SAMPLELENGTH", f"{parsed_len:.3f}")
        updated["sample_length_sec"] = round(parsed_len, 3)

    # Validate all artwork slots before mutating any file on disk.
    song_dir = _resolve_dedicated_song_dir(updated)
    planned_art: list[tuple[str, str, str, pathlib.Path | None, str, bool]] = []
    for tag, stem, url_key, img_path, do_clear in (
        ("JACKET", "jacket", "cover_url", cover_image_path, clear_cover),
        ("BANNER", "banner", "banner_url", banner_image_path, clear_banner),
        ("BACKGROUND", "bg", "bg_url", bg_image_path, clear_bg),
    ):
        src_img, ext, validated_clear = _validate_artwork_slot(
            song_dir, image_path=img_path, clear=do_clear
        )
        if src_img is not None or validated_clear:
            planned_art.append((tag, stem, url_key, src_img, ext, validated_clear))

    for tag, stem, url_key, src_img, ext, validated_clear in planned_art:
        assert song_dir is not None
        sm_text = _apply_artwork_slot(
            sm_text,
            updated,
            song_dir=song_dir,
            tag=tag,
            stem=stem,
            url_key=url_key,
            src_img=src_img,
            ext=ext,
            clear=validated_clear,
            register_media=register_media,
        )

    atomic_write_text(sm_path, sm_text)
    updated["sm_text"] = sm_text
    if "difficulties" not in updated or not updated["difficulties"]:
        updated["difficulties"] = summarize_sm_difficulties(sm_text)
        updated["playability_errors"] = sum(
            int(d.get("validity_errors", 0)) for d in updated["difficulties"]
        )
    return updated


def save_chart_to_folder(
    chart_record: dict[str, typing.Any],
    output_dir: str | pathlib.Path,
    *,
    export_song_folder: bool = True,
    register_media: typing.Callable[[str | pathlib.Path], str] | None = None,
) -> dict[str, typing.Any]:
    """Export a previewed or existing chart into a user-chosen destination folder.

    Args:
        chart_record: Existing chart payload dictionary containing ``sm_path``.
        output_dir: Destination directory selected by the user.
        export_song_folder: When ``True``, save a playable ``<Title>/`` folder
            containing the ``.sm``, audio, and artwork. When ``False``, write a
            standalone ``<Title>.sm`` into ``output_dir``.
        register_media: Optional callback returning ``/api/media/<id>`` URLs.

    Returns:
        Updated chart payload pointing to the saved files with ``saved=True``.

    Raises:
        ValueError: If ``output_dir`` is blank.
        FileNotFoundError: If the source ``.sm`` file no longer exists on disk.
    """
    clean_out = str(output_dir or "").strip()
    if not clean_out:
        raise ValueError("Please choose an output folder.")
    src_sm = pathlib.Path(str(chart_record.get("sm_path") or "").strip())
    if not src_sm.is_file():
        raise FileNotFoundError(f"Simfile not found: {src_sm}")

    base_dir = pathlib.Path(clean_out).expanduser().resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    title = str(chart_record.get("title") or src_sm.stem).strip() or src_sm.stem
    safe_name = sm_media_utils.sanitize_song_folder_name(title)
    sm_text = src_sm.read_text(encoding="utf-8")

    src_song_dir = _resolve_dedicated_song_dir(chart_record)
    src_audio_raw = str(chart_record.get("audio_path") or "").strip()
    src_audio = pathlib.Path(src_audio_raw).resolve() if src_audio_raw else None

    updated = dict(chart_record)
    if export_song_folder:
        dest_song_dir = (base_dir / safe_name).resolve()
        dest_song_dir.mkdir(parents=True, exist_ok=True)
        if (
            src_song_dir is not None
            and src_song_dir.is_dir()
            and src_song_dir != dest_song_dir
        ):
            for item in sorted(src_song_dir.iterdir()):
                if not item.is_file() or item.is_symlink():
                    continue
                if item.suffix.lower() == ".sm":
                    continue
                shutil.copy2(item, dest_song_dir / item.name)
        dest_sm = dest_song_dir / f"{safe_name}.sm"
        if src_song_dir == dest_song_dir and src_sm.resolve() != dest_sm.resolve():
            atomic_write_text(dest_sm, sm_text)
            with contextlib.suppress(OSError):
                src_sm.unlink(missing_ok=True)
        else:
            atomic_write_text(dest_sm, sm_text)

        dest_audio = src_audio
        if src_audio is not None and src_audio.is_file():
            candidate_audio = dest_song_dir / src_audio.name
            if not candidate_audio.is_file():
                shutil.copy2(src_audio, candidate_audio)
            dest_audio = candidate_audio.resolve()

        updated["song_dir"] = str(dest_song_dir)
        updated["sm_path"] = str(dest_sm.resolve())
        updated["output_dir"] = str(base_dir)
        if dest_audio is not None and dest_audio.is_file():
            updated["audio_path"] = str(dest_audio)
            if register_media is not None:
                updated["audio_url"] = register_media(dest_audio)
    else:
        dest_sm = (base_dir / f"{safe_name}.sm").resolve()
        atomic_write_text(dest_sm, sm_text)
        updated["song_dir"] = ""
        updated["sm_path"] = str(dest_sm)
        updated["output_dir"] = str(base_dir)
        if src_audio is not None and src_audio.is_file() and register_media is not None:
            updated["audio_url"] = register_media(src_audio)

    updated["sm_text"] = sm_text
    updated["saved"] = True
    return updated


def export_chart_zip(
    chart_record: dict[str, typing.Any],
    dest_path: str | pathlib.Path,
) -> pathlib.Path:
    """Package a generated StepMania song folder (or single ``.sm``) into a ZIP.

    Args:
        chart_record: Chart payload dictionary containing ``song_dir`` / ``sm_path``.
        dest_path: Destination ``.zip`` archive path.

    Returns:
        Resolved path to the written ``.zip`` archive.

    Raises:
        FileNotFoundError: If neither the song folder nor the ``.sm`` file exists.
    """
    dest = pathlib.Path(dest_path)
    if dest.suffix.lower() != ".zip":
        dest = dest.with_suffix(".zip")
    dest.parent.mkdir(parents=True, exist_ok=True)

    song_dir = _resolve_dedicated_song_dir(chart_record)
    sm_path_raw = str(chart_record.get("sm_path", "")).strip()
    sm_path = pathlib.Path(sm_path_raw) if sm_path_raw else None

    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".zip.tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = pathlib.Path(tmp_f.name)
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if song_dir is not None and song_dir.is_dir():
                arc_root = song_dir.name
                for item in sorted(song_dir.rglob("*")):
                    if item.is_file() and not item.is_symlink():
                        rel = item.relative_to(song_dir)
                        zf.write(item, arcname=f"{arc_root}/{rel.as_posix()}")
            elif sm_path is not None and sm_path.is_file():
                zf.write(sm_path, arcname=sm_path.name)
            else:
                raise FileNotFoundError(
                    "Chart folder and simfile do not exist on disk."
                )
        tmp_path.replace(dest)
        tmp_path = None
        return dest.resolve()
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _safe_relative_basename(rel_name: str) -> str:
    """Return basename for a safe multi-segment relative tag path, else ``""``."""
    cleaned = rel_name.strip().replace("\\", "/")
    if (
        not cleaned
        or "\x00" in cleaned
        or cleaned.startswith("/")
        or bool(ntpath.splitdrive(cleaned)[0])
        or pathlib.PureWindowsPath(rel_name.strip()).is_absolute()
    ):
        return ""
    posix = pathlib.PurePosixPath(cleaned)
    if ".." in posix.parts or len(posix.parts) <= 1:
        return ""
    return posix.name


def resolve_song_dir_art_urls(
    song_dir_raw: str | pathlib.Path,
    sm_text: str,
    register_media: collections.abc.Callable[[str | pathlib.Path], str],
    *,
    keys: collections.abc.Collection[str] | None = None,
) -> dict[str, str]:
    """Resolve safe in-folder ``#JACKET``, ``#BANNER``, and ``#BACKGROUND`` URLs."""
    raw = str(song_dir_raw or "").strip()
    if not raw:
        return {}
    song_dir = pathlib.Path(raw)
    if not song_dir.is_dir():
        return {}
    song_dir_resolved = song_dir.resolve()
    resolved: dict[str, str] = {}
    for key, tag, stem in (
        ("cover_url", "JACKET", "jacket"),
        ("banner_url", "BANNER", "banner"),
        ("bg_url", "BACKGROUND", "bg"),
    ):
        if keys is not None and key not in keys:
            continue
        tag_val = read_sm_tag(sm_text, tag).strip()
        candidates: list[str] = []
        if tag_val:
            candidates.append(tag_val)
            flat_name = _safe_relative_basename(tag_val)
            if flat_name:
                candidates.append(flat_name)
        candidates.extend(f"{stem}{ext}" for ext in SUPPORTED_IMAGE_EXTENSIONS)
        matched_url = ""
        for rel_name in dict.fromkeys(candidates):
            cand = sm_media_utils.resolve_local_file(song_dir, rel_name)
            if cand is None:
                continue
            try:
                target = cand.resolve()
            except OSError:
                continue
            if (
                target.is_file()
                and target.is_relative_to(song_dir_resolved)
                and target.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ):
                matched_url = register_media(target)
                break
        resolved[key] = matched_url
    return resolved


__all__ = [
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "apply_quick_polish",
    "atomic_write_text",
    "export_chart_zip",
    "filter_sm_difficulties",
    "parse_sm_bpms",
    "probe_audio_info",
    "read_sm_tag",
    "resolve_song_dir_art_urls",
    "save_chart_to_folder",
    "summarize_sm_difficulties",
    "upsert_sm_tag",
]
