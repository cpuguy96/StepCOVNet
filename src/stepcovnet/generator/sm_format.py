"""StepMania ``.sm`` / ``.txt`` formatting, base-4 serialization, and song folder export."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re
import shutil

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import media

SM_TICKS_PER_MEASURE = 192
SM_MEASURE_DIVISORS = (4, 8, 12, 16, 24, 32, 48, 64, 192)
UNSAFE_PATH_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def format_sm_measures(
    note_rows: list[tuple[str, str]],
    *,
    bpm: float,
    anchor_time_sec: float,
    beat_grid: beat_tracking.BeatGrid | None,
    shift_beats: float | None = None,
) -> tuple[str, float]:
    """Quantize chart notes into StepMania measure blocks and return ``(notes_body, sm_offset)``."""
    if not note_rows:
        bpm_f = max(float(bpm), 1.0)
        eff_shift = 0.0 if shift_beats is None else float(shift_beats)
        return "0000\n0000\n0000\n0000", -(anchor_time_sec - eff_shift * (60.0 / bpm_f))

    times = np.asarray([float(t) for t, _ in note_rows], dtype=np.float64)
    arrows = [str(a).zfill(4)[:4] for _, a in note_rows]
    bpm_f = max(float(bpm), 1.0)

    raw_beats = (
        beat_grid.times_to_beats(times, anchor_time_sec=anchor_time_sec)
        if beat_grid is not None
        else (times - anchor_time_sec) * (bpm_f / 60.0)
    )
    if shift_beats is None:
        min_beat = float(np.min(raw_beats))
        shift_measures = int(math.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
        eff_shift_beats = 4.0 * float(shift_measures)
    else:
        eff_shift_beats = float(shift_beats)
    beats = raw_beats + eff_shift_beats
    effective_anchor = anchor_time_sec - eff_shift_beats * (60.0 / bpm_f)
    sm_offset = -effective_anchor

    ticks = np.maximum(0, np.rint(beats * (SM_TICKS_PER_MEASURE / 4.0)).astype(int))
    max_measure = int(np.max(ticks)) // SM_TICKS_PER_MEASURE

    by_measure: dict[int, dict[int, str]] = {}
    for tick, arrow in zip(ticks, arrows, strict=True):
        m_idx = int(tick) // SM_TICKS_PER_MEASURE
        pos = int(tick) % SM_TICKS_PER_MEASURE
        by_measure.setdefault(m_idx, {})[pos] = arrow

    measure_blocks: list[str] = []
    for m_idx in range(max_measure + 1):
        events = by_measure.get(m_idx, {})
        for div in SM_MEASURE_DIVISORS[:-1]:
            step = SM_TICKS_PER_MEASURE // div
            if all(pos % step == 0 for pos in events):
                chosen_div = div
                break
        else:
            chosen_div = SM_MEASURE_DIVISORS[-1]
        step = SM_TICKS_PER_MEASURE // chosen_div
        rows = [events.get(r * step, "0000") for r in range(chosen_div)]
        measure_blocks.append("\n".join(rows))

    return "\n,\n".join(measure_blocks), sm_offset


def sanitize_sm_tag(value: str) -> str:
    """Clean a metadata string so it cannot break StepMania ``#TAG:VALUE;`` syntax."""
    return value.replace("\r", " ").replace("\n", " ").replace(";", ",").strip()


@dataclasses.dataclass(frozen=True)
class OutputData:
    """Generated step chart metadata and note list for a song.

    Attributes:
        title: Song title.
        bpm: Beats per minute of the song.
        notes: Mapping from difficulty name to a list of ``(timestamp_str, arrow_str)`` tuples.
        offset: StepMania ``#OFFSET`` in seconds (``-anchor_time_sec`` where
            Measure 1 Beat 0 starts at ``anchor_time_sec``).
        beat_grid: Optional :class:`stepcovnet.beat_tracking.BeatGrid` carrying
            tracked beats and downbeats from raw audio.
        meters: Optional mapping from difficulty name to numeric StepMania meter.
        sample_start: StepMania ``#SAMPLESTART`` preview offset in seconds.
        sample_length: StepMania ``#SAMPLELENGTH`` preview duration in seconds.
        subtitle: Optional StepMania ``#SUBTITLE`` tag.
        artist: Optional StepMania ``#ARTIST`` tag.
        genre: Optional StepMania ``#GENRE`` tag.
        jacket_filename: Optional StepMania ``#JACKET`` image filename.
        cover_art_bytes: Optional raw image bytes extracted from audio tags.
        cover_art_ext: File extension (e.g. ``".jpg"``) for ``cover_art_bytes``.
    """

    title: str
    bpm: int
    notes: dict[str, list[tuple[str, str]]]
    offset: float = 0.0
    beat_grid: beat_tracking.BeatGrid | None = None
    meters: dict[str, int] | None = None
    sample_start: float = 0.0
    sample_length: float = 15.0
    subtitle: str = ""
    artist: str = ""
    genre: str = ""
    jacket_filename: str = ""
    banner_filename: str = ""
    background_filename: str = ""
    cdtitle_filename: str = ""
    bgchanges: str = ""
    cover_art_bytes: bytes | None = None
    cover_art_ext: str = ""

    def generate_txt_output(self) -> str:
        """Generate a formatted string representation of the step chart.

        Returns:
            Formatted plain-text chart string.
        """
        title = f"TITLE {self.title}\n"
        bpm = f"BPM {self.bpm}\n"
        notes = "NOTES\n"
        for difficulty in self.notes:
            notes += f"DIFFICULTY {difficulty}\n"
            for timing, arrow in self.notes[difficulty]:
                notes += f"{arrow} {timing}\n"
        return "".join((title, bpm, notes))

    def generate_sm_output(
        self,
        *,
        music_filename: str = "",
        meter: int = 10,
        jacket_filename: str | None = None,
        banner_filename: str | None = None,
        background_filename: str | None = None,
        cdtitle_filename: str | None = None,
        bgchanges: str | None = None,
        sibling_media: media.SiblingMedia | None = None,
    ) -> str:
        """Generate a StepMania ``.sm`` simfile aligned to tracked downbeats.

        Uses :attr:`beat_grid` (when available) to anchor Measure 1 Beat 0 on
        the detected downbeat via ``#OFFSET``, writes a single ``#BPMS`` entry
        for constant-tempo songs or smooth piecewise-constant ``#BPMS`` plateaus
        for variable-tempo songs, and quantizes notes cleanly onto the
        StepMania 192-tick measure grid.

        Args:
            music_filename: Audio filename written to ``#MUSIC``.
            meter: Default difficulty meter written to ``#NOTES`` blocks when
                :attr:`meters` does not provide a per-difficulty meter.
            jacket_filename: Optional ``#JACKET`` image filename override
                (defaults to :attr:`jacket_filename`).

        Returns:
            Formatted StepMania ``.sm`` file content.
        """
        bpm_val = max(
            float(self.beat_grid.bpm)
            if self.beat_grid is not None
            else float(self.bpm),
            1.0,
        )
        anchor_time = (
            self.beat_grid.anchor_time_sec
            if self.beat_grid is not None
            else -float(self.offset)
        )

        all_rows = [row for rows in self.notes.values() for row in rows]
        if all_rows:
            all_times = np.asarray([float(t) for t, _ in all_rows], dtype=np.float64)
            all_raw_beats = (
                self.beat_grid.times_to_beats(all_times, anchor_time_sec=anchor_time)
                if self.beat_grid is not None
                else (all_times - anchor_time) * (bpm_val / 60.0)
            )
            min_beat = float(np.min(all_raw_beats))
            shift_measures = int(math.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
        else:
            shift_measures = 0
        shift_beats = 4.0 * float(shift_measures)

        if self.beat_grid is not None:
            bpm_segments, shared_offset = self.beat_grid.sm_bpm_segments(
                anchor_time_sec=anchor_time,
                shift_beats=shift_beats,
            )
        else:
            bpm_segments = [(0.0, bpm_val)]
            shared_offset = -(anchor_time - shift_beats * (60.0 / bpm_val))

        bpms_str = ",".join(
            f"{beat:.3f}={seg_bpm:.3f}" for beat, seg_bpm in bpm_segments
        )
        seg_bpms = [seg_bpm for _, seg_bpm in bpm_segments]
        min_seg_bpm = min(seg_bpms)
        max_seg_bpm = max(seg_bpms)
        display_bpm = (
            f"{min_seg_bpm:.3f}:{max_seg_bpm:.3f}"
            if (max_seg_bpm - min_seg_bpm) >= 0.5
            else f"{min_seg_bpm:.3f}"
        )

        sample_start = max(0.0, float(self.sample_start))
        sample_length = max(1.0, float(self.sample_length))

        title_tag = sanitize_sm_tag(self.title)
        subtitle_raw = self.subtitle
        if not subtitle_raw and sibling_media is not None and sibling_media.subtitle:
            subtitle_raw = sibling_media.subtitle
        artist_raw = self.artist
        if not artist_raw and sibling_media is not None and sibling_media.artist:
            artist_raw = sibling_media.artist
        genre_raw = self.genre
        if not genre_raw and sibling_media is not None and sibling_media.genre:
            genre_raw = sibling_media.genre
        subtitle_tag = sanitize_sm_tag(subtitle_raw)
        artist_tag = sanitize_sm_tag(artist_raw)
        genre_tag = sanitize_sm_tag(genre_raw)
        jacket_raw = (
            jacket_filename if jacket_filename is not None else self.jacket_filename
        )
        if not jacket_raw and sibling_media is not None and sibling_media.jacket:
            jacket_raw = sibling_media.jacket.name
        banner_raw = (
            banner_filename if banner_filename is not None else self.banner_filename
        )
        if not banner_raw and sibling_media is not None and sibling_media.banner:
            banner_raw = sibling_media.banner.name
        bg_raw = (
            background_filename
            if background_filename is not None
            else self.background_filename
        )
        if not bg_raw and sibling_media is not None and sibling_media.background:
            bg_raw = sibling_media.background.name
        cdtitle_raw = (
            cdtitle_filename if cdtitle_filename is not None else self.cdtitle_filename
        )
        if not cdtitle_raw and sibling_media is not None and sibling_media.cdtitle:
            cdtitle_raw = sibling_media.cdtitle.name
        bgchanges_raw = bgchanges if bgchanges is not None else self.bgchanges
        if not bgchanges_raw and sibling_media is not None:
            bgchanges_raw = media.format_bgchanges(
                sibling_media,
                target_offset=shared_offset,
                target_bpm=bpm_segments[0][1],
            )

        jacket_tag = sanitize_sm_tag(jacket_raw)
        banner_tag = sanitize_sm_tag(banner_raw)
        bg_tag = sanitize_sm_tag(bg_raw)
        cdtitle_tag = sanitize_sm_tag(cdtitle_raw)
        music_tag = sanitize_sm_tag(music_filename)

        header_lines = [
            f"#TITLE:{title_tag};",
            f"#SUBTITLE:{subtitle_tag};",
            f"#ARTIST:{artist_tag};",
        ]
        if genre_tag:
            header_lines.append(f"#GENRE:{genre_tag};")
        header_lines.append("#CREDIT:StepCOVNet;")
        if banner_tag:
            header_lines.append(f"#BANNER:{banner_tag};")
        if bg_tag:
            header_lines.append(f"#BACKGROUND:{bg_tag};")
        if jacket_tag:
            header_lines.append(f"#JACKET:{jacket_tag};")
        if cdtitle_tag:
            header_lines.append(f"#CDTITLE:{cdtitle_tag};")
        header_lines.extend(
            [
                f"#MUSIC:{music_tag};",
                f"#OFFSET:{shared_offset:.6f};",
                f"#SAMPLESTART:{sample_start:.3f};",
                f"#SAMPLELENGTH:{sample_length:.3f};",
                f"#DISPLAYBPM:{display_bpm};",
                "#SELECTABLE:YES;",
                f"#BPMS:{bpms_str};",
                "#STOPS:;",
            ]
        )
        if bgchanges_raw.strip():
            header_lines.append(f"#BGCHANGES:{bgchanges_raw.strip()};")
        header = "\n".join(header_lines) + "\n"
        note_blocks: list[str] = []
        for difficulty, rows in self.notes.items():
            chart_meter = (
                int(self.meters[difficulty])
                if self.meters is not None and difficulty in self.meters
                else int(meter)
            )
            body, _ = format_sm_measures(
                rows,
                bpm=bpm_val,
                anchor_time_sec=anchor_time,
                beat_grid=self.beat_grid,
                shift_beats=shift_beats,
            )
            note_blocks.append(
                "\n#NOTES:\n"
                "     dance-single:\n"
                "     :\n"
                f"     {difficulty}:\n"
                f"     {chart_meter}:\n"
                "     0.000,0.000,0.000,0.000,0.000:\n"
                f"{body}\n"
                ";\n"
            )
        return header + "".join(note_blocks)


def sanitize_song_folder_name(title: str, *, fallback: str = "stepcovnet_song") -> str:
    """Sanitize a song title into a cross-platform safe folder/file stem.

    Args:
        title: Desired song title or folder name.
        fallback: Fallback name used when ``title`` yields an empty string.

    Returns:
        Filesystem-safe name stripped of trailing dots and whitespace.
    """
    cleaned = UNSAFE_PATH_CHARS_RE.sub("_", (title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned if cleaned else fallback


@dataclasses.dataclass(frozen=True)
class StepManiaFolderExport:
    """Paths written when exporting a playable StepMania song folder.

    Attributes:
        song_dir: Directory ready to drop into ``StepMania/Songs/<Pack>/``.
        sm_path: Path to the generated ``.sm`` simfile inside ``song_dir``.
        audio_path: Path to the audio file referenced by ``#MUSIC`` inside ``song_dir``.
        jacket_path: Optional path to extracted album art referenced by ``#JACKET``.
    """

    song_dir: pathlib.Path
    sm_path: pathlib.Path
    audio_path: pathlib.Path
    jacket_path: pathlib.Path | None = None
    copied_media: tuple[pathlib.Path, ...] = ()


def export_stepmania_song_folder(
    output_data: OutputData,
    *,
    audio_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    song_folder_name: str | None = None,
    meter: int = 10,
    copy_audio: bool = True,
    copy_media: bool = True,
) -> StepManiaFolderExport:
    """Export a ready-to-play StepMania song folder containing ``.sm`` + audio.

    Creates ``<output_dir>/<safe_song_name>/``, copies the source audio file
    into it (unless ``copy_audio=False`` or source and destination already point
    to the same file), extracts embedded album art into ``jacket<ext>`` when
    present, and writes ``<safe_song_name>.sm`` with ``#MUSIC`` (and ``#JACKET``)
    set to the exact filenames inside the folder.

    Args:
        output_data: Generated :class:`OutputData` chart(s).
        audio_path: Path to the source audio file.
        output_dir: Parent pack/export directory in which the song folder is created.
        song_folder_name: Optional override for the folder and ``.sm`` stem
            (defaults to sanitized :attr:`OutputData.title` or audio stem).
        meter: Fallback StepMania meter when :attr:`OutputData.meters` is unset.
        copy_audio: When True (default), copy ``audio_path`` into the song folder.

    Returns:
        :class:`StepManiaFolderExport` with paths to the created folder, ``.sm``,
        audio file, and optional extracted cover art.

    Raises:
        FileNotFoundError: If ``copy_audio`` is True and ``audio_path`` does not exist.
    """
    src_audio = pathlib.Path(audio_path)
    if copy_audio and not src_audio.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_audio}")

    raw_name = (
        song_folder_name
        if song_folder_name is not None and song_folder_name.strip()
        else (output_data.title or src_audio.stem)
    )
    safe_name = sanitize_song_folder_name(
        raw_name, fallback=sanitize_song_folder_name(src_audio.stem)
    )
    song_dir = pathlib.Path(output_dir) / safe_name
    song_dir.mkdir(parents=True, exist_ok=True)

    dest_audio = song_dir / src_audio.name
    if copy_audio and src_audio.resolve() != dest_audio.resolve():
        shutil.copy2(src_audio, dest_audio)

    discovered = media.discover_sibling_media(src_audio) if copy_media else None
    copied_media = (
        media.copy_sibling_media(discovered, song_dir) if discovered is not None else ()
    )

    jacket_path: pathlib.Path | None = None
    jacket_name = output_data.jacket_filename
    if discovered is not None and discovered.jacket is not None:
        jacket_path = song_dir / discovered.jacket.name
        jacket_name = jacket_path.name
    elif output_data.cover_art_bytes and output_data.cover_art_ext:
        jacket_path = song_dir / f"jacket{output_data.cover_art_ext}"
        jacket_path.write_bytes(output_data.cover_art_bytes)
        jacket_name = jacket_path.name

    sm_path = song_dir / f"{safe_name}.sm"
    sm_content = output_data.generate_sm_output(
        music_filename=dest_audio.name,
        meter=meter,
        jacket_filename=jacket_name,
        sibling_media=discovered,
    )
    sm_path.write_text(sm_content, encoding="utf-8")
    return StepManiaFolderExport(
        song_dir=song_dir,
        sm_path=sm_path,
        audio_path=dest_audio,
        jacket_path=jacket_path,
        copied_media=copied_media,
    )


def int_to_base4_string(n: int, min_digits: int = 1) -> str:
    """Convert a non-negative integer to its base-4 string representation.

    Args:
        n: Non-negative integer to convert.
        min_digits: Minimum number of output digits (left zero-padded).

    Returns:
        Base-4 string representation of ``n``.

    Raises:
        ValueError: If ``n`` is negative.
    """
    if n < 0:
        raise ValueError("Input integer must be non-negative.")
    if n == 0:
        return "0".zfill(min_digits)
    base4_digits: list[str] = []
    temp_n = int(n)
    while temp_n > 0:
        base4_digits.append(str(temp_n % 4))
        temp_n //= 4
    return "".join(reversed(base4_digits)).zfill(min_digits)


__all__ = [
    "OutputData",
    "SM_MEASURE_DIVISORS",
    "SM_TICKS_PER_MEASURE",
    "StepManiaFolderExport",
    "UNSAFE_PATH_CHARS_RE",
    "export_stepmania_song_folder",
    "format_sm_measures",
    "int_to_base4_string",
    "sanitize_sm_tag",
    "sanitize_song_folder_name",
]
