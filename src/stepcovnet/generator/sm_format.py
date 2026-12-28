"""StepMania ``.sm`` / ``.txt`` formatting, base-4 serialization, and song folder export."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re
import shutil
import unicodedata

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.core import sm_media_utils
from stepcovnet.generator import groove_radar, media, pack_art

SM_TICKS_PER_MEASURE = 192
SM_MEASURE_DIVISORS = (4, 8, 12, 16, 24, 32, 48, 64, 192)
UNSAFE_PATH_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
DEFAULT_CHART_DESCRIPTION = "StepCOVNet"
_NUM_COLUMNS = 4
_MAX_ACTIVE_PANELS = 2
_HOLD_HEAD_CHARS = frozenset({"2", "4"})
_HOLD_TAIL_CHAR = "3"
_EMPTY_CHAR = "0"
_TAP_CHAR = "1"
_ROLL_HEAD_CHAR = "4"
_HOLD_HEAD_CHAR = "2"
_UNICODE_TRANSLIT_REPLACEMENTS: dict[str, str] = {
    "ß": "ss",
    "ẞ": "SS",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "ł": "l",
    "Ł": "L",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "TH",
    "–": "-",
    "—": "-",
    "―": "-",
    "−": "-",
    "“": '"',
    "”": '"',
    "„": '"',
    "‘": "'",
    "’": "'",
    "‚": "'",
    "…": "...",
    "×": "x",
    "・": " ",
    "　": " ",
    "〜": "~",
    "～": "~",
    "！": "!",
    "？": "?",
    "（": "(",
    "）": ")",
    "［": "[",
    "］": "]",
    "：": ":",
    "；": ",",
}
_KANA_DIGRAPHS: dict[str, str] = {
    "きゃ": "kya",
    "きゅ": "kyu",
    "きょ": "kyo",
    "しゃ": "sha",
    "しゅ": "shu",
    "しょ": "sho",
    "ちゃ": "cha",
    "ちゅ": "chu",
    "ちょ": "cho",
    "にゃ": "nya",
    "にゅ": "nyu",
    "にょ": "nyo",
    "ひゃ": "hya",
    "ひゅ": "hyu",
    "ひょ": "hyo",
    "みゃ": "mya",
    "みゅ": "myu",
    "みょ": "myo",
    "りゃ": "rya",
    "りゅ": "ryu",
    "りょ": "ryo",
    "ぎゃ": "gya",
    "ぎゅ": "gyu",
    "ぎょ": "gyo",
    "じゃ": "ja",
    "じゅ": "ju",
    "じょ": "jo",
    "びゃ": "bya",
    "びゅ": "byu",
    "びょ": "byo",
    "ぴゃ": "pya",
    "ぴゅ": "pyu",
    "ぴょ": "pyo",
    "ふぁ": "fa",
    "ふぃ": "fi",
    "ふぇ": "fe",
    "ふぉ": "fo",
    "てぃ": "ti",
    "でぃ": "di",
}
_KANA_SINGLES: dict[str, str] = {
    "あ": "a",
    "い": "i",
    "う": "u",
    "え": "e",
    "お": "o",
    "か": "ka",
    "き": "ki",
    "く": "ku",
    "け": "ke",
    "こ": "ko",
    "さ": "sa",
    "し": "shi",
    "す": "su",
    "せ": "se",
    "そ": "so",
    "た": "ta",
    "ち": "chi",
    "つ": "tsu",
    "て": "te",
    "と": "to",
    "な": "na",
    "に": "ni",
    "ぬ": "nu",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "hi",
    "ふ": "fu",
    "へ": "he",
    "ほ": "ho",
    "ま": "ma",
    "み": "mi",
    "む": "mu",
    "め": "me",
    "も": "mo",
    "や": "ya",
    "ゆ": "yu",
    "よ": "yo",
    "ら": "ra",
    "り": "ri",
    "る": "ru",
    "れ": "re",
    "ろ": "ro",
    "わ": "wa",
    "を": "wo",
    "ん": "n",
    "が": "ga",
    "ぎ": "gi",
    "ぐ": "gu",
    "げ": "ge",
    "ご": "go",
    "ざ": "za",
    "じ": "ji",
    "ず": "zu",
    "ぜ": "ze",
    "ぞ": "zo",
    "だ": "da",
    "ぢ": "ji",
    "づ": "zu",
    "で": "de",
    "ど": "do",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bu",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pu",
    "ぺ": "pe",
    "ぽ": "po",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "u",
    "ぇ": "e",
    "ぉ": "o",
    "ゃ": "ya",
    "ゅ": "yu",
    "ょ": "yo",
    "ゔ": "vu",
}
_VOWELS = frozenset({"a", "e", "i", "o", "u"})
_MULTISPACE_RE = re.compile(r"\s+")


def _katakana_to_hiragana(text: str) -> str:
    """Convert Katakana code points into equivalent Hiragana code points.

    Args:
        text: Input Unicode text.

    Returns:
        Text with basic Katakana characters shifted to Hiragana.
    """
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _romanize_kana(text: str) -> str:
    """Convert Japanese Hiragana/Katakana runs into ASCII Hepburn romaji.

    Args:
        text: Input Unicode text.

    Returns:
        Text with kana characters transliterated to ASCII romaji.
    """
    hira = _katakana_to_hiragana(text)
    out: list[str] = []
    idx = 0
    length = len(hira)
    geminate = False
    while idx < length:
        ch = hira[idx]
        if ch == "っ":
            geminate = True
            idx += 1
            continue
        if ch == "ー":
            if out and out[-1] and out[-1][-1] in _VOWELS:
                out.append(out[-1][-1])
            idx += 1
            continue
        romaji: str | None = None
        if idx + 1 < length and hira[idx : idx + 2] in _KANA_DIGRAPHS:
            romaji = _KANA_DIGRAPHS[hira[idx : idx + 2]]
            idx += 2
        elif ch in _KANA_SINGLES:
            romaji = _KANA_SINGLES[ch]
            idx += 1
        if romaji is not None:
            if geminate and romaji and romaji[0] not in _VOWELS:
                out.append(romaji[0])
            geminate = False
            out.append(romaji)
        else:
            geminate = False
            out.append(ch)
            idx += 1
    return "".join(out)


def transliterate_to_ascii(value: str) -> str:
    """Transliterate non-ASCII metadata text to clean ASCII using pure Python.

    Handles Latin diacritics, ligatures, smart punctuation, fullwidth ASCII, and
    Japanese Hiragana/Katakana via NFKD normalization and kana romaji lookup
    with zero external APIs or dependencies.

    Args:
        value: Raw metadata string.

    Returns:
        Sanitized ASCII transliteration string (empty if nothing maps to ASCII).
    """
    if not value:
        return ""
    if value.isascii():
        return sanitize_sm_tag(value)
    replaced = "".join(_UNICODE_TRANSLIT_REPLACEMENTS.get(ch, ch) for ch in value)
    kana_folded = _romanize_kana(replaced)
    nfkd = unicodedata.normalize("NFKD", kana_folded)
    ascii_bytes = nfkd.encode("ascii", errors="ignore").decode("ascii")
    cleaned = "".join(ch if " " <= ch <= "~" else " " for ch in ascii_bytes)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return sanitize_sm_tag(cleaned)


def _enforce_two_foot_row_cap(
    out_chars: list[str],
    held_before: list[bool],
    active_holds: list[bool],
) -> None:
    """Drop excess newly pressed columns in place so active panels stay ``<= 2``.

    Preserves hold tails (``3``) and prefers keeping hold/roll heads (``2``/``4``)
    over taps (``1``) so open holds remain paired; clears ``active_holds`` for
    any dropped head so later tails are treated cleanly as orphans.

    Args:
        out_chars: Mutable length-4 character list for the current tick row.
        held_before: Active-hold flags prior to the current tick.
        active_holds: Mutable active-hold flags after applying the current tick.
    """
    n_still_held = sum(
        1
        for col, was_held in enumerate(held_before[:_NUM_COLUMNS])
        if was_held and out_chars[col] != _HOLD_TAIL_CHAR
    )
    pressed_cols = [
        col
        for col in range(_NUM_COLUMNS)
        if out_chars[col] in (_TAP_CHAR, _HOLD_HEAD_CHAR, _ROLL_HEAD_CHAR)
    ]
    if n_still_held + len(pressed_cols) <= _MAX_ACTIVE_PANELS:
        return
    max_new = max(0, _MAX_ACTIVE_PANELS - n_still_held)
    ranked = sorted(
        pressed_cols,
        key=lambda col: (0 if out_chars[col] in _HOLD_HEAD_CHARS else 1, col),
    )
    for drop_col in ranked[max_new:]:
        if out_chars[drop_col] in _HOLD_HEAD_CHARS and drop_col < len(active_holds):
            active_holds[drop_col] = False
        out_chars[drop_col] = _EMPTY_CHAR


def _merge_tick_rows(events: list[str], active_holds: list[bool]) -> str:
    """Merge colliding 4-column arrow rows at a single tick without exceeding 2 feet.

    Preserves distinct columns independently up to ``_MAX_ACTIVE_PANELS = 2``
    simultaneous held-or-pressed panels, keeps hold/roll heads (``2``/``4``)
    and active hold tails (``3``) over taps (``1``) on same-column collisions,
    drops orphan tails (``3``) when no hold is active (letting ``1`` win when
    colliding with an inactive ``3``), suppresses nested ``2``/``4`` heads when
    a hold is already active, closes active holds cleanly when a tail collides
    with a new head, and collapses zero-length same-tick head+tail pairs (when
    not inside an active hold) to a tap (``1``).

    Args:
        events: List of 4-character StepMania arrow rows landing on one tick.
        active_holds: Mutable per-column active hold flags updated in place.

    Returns:
        Merged 4-character StepMania arrow row string.
    """
    held_before = list(active_holds)
    out_chars: list[str] = []
    if len(events) == 1:
        row = events[0]
        for col in range(_NUM_COLUMNS):
            ch = row[col]
            if ch in _HOLD_HEAD_CHARS:
                if active_holds[col]:
                    out_chars.append(_EMPTY_CHAR)
                else:
                    active_holds[col] = True
                    out_chars.append(ch)
            elif ch == _HOLD_TAIL_CHAR:
                if active_holds[col]:
                    active_holds[col] = False
                    out_chars.append(ch)
                else:
                    out_chars.append(_EMPTY_CHAR)
            elif ch == _TAP_CHAR and active_holds[col]:
                out_chars.append(_EMPTY_CHAR)
            else:
                out_chars.append(ch)
        _enforce_two_foot_row_cap(out_chars, held_before, active_holds)
        return "".join(out_chars)

    for col in range(_NUM_COLUMNS):
        chars = {ev[col] for ev in events if ev[col] != _EMPTY_CHAR}
        if not chars:
            out_chars.append(_EMPTY_CHAR)
            continue
        if len(chars) == 1:
            ch = next(iter(chars))
            if ch in _HOLD_HEAD_CHARS:
                if active_holds[col]:
                    out_chars.append(_EMPTY_CHAR)
                else:
                    active_holds[col] = True
                    out_chars.append(ch)
            elif ch == _HOLD_TAIL_CHAR:
                if active_holds[col]:
                    active_holds[col] = False
                    out_chars.append(ch)
                else:
                    out_chars.append(_EMPTY_CHAR)
            elif ch == _TAP_CHAR and active_holds[col]:
                out_chars.append(_EMPTY_CHAR)
            else:
                out_chars.append(ch)
            continue

        has_tail = _HOLD_TAIL_CHAR in chars
        has_roll = _ROLL_HEAD_CHAR in chars
        has_hold = _HOLD_HEAD_CHAR in chars
        if has_tail and (has_roll or has_hold):
            if active_holds[col]:
                chosen = _HOLD_TAIL_CHAR
                active_holds[col] = False
            else:
                chosen = _TAP_CHAR
        elif has_roll or has_hold:
            if active_holds[col]:
                chosen = _EMPTY_CHAR
            else:
                chosen = _ROLL_HEAD_CHAR if has_roll else _HOLD_HEAD_CHAR
                active_holds[col] = True
        elif has_tail:
            if active_holds[col]:
                chosen = _HOLD_TAIL_CHAR
                active_holds[col] = False
            elif _TAP_CHAR in chars:
                chosen = _TAP_CHAR
            else:
                chosen = _EMPTY_CHAR
        elif _TAP_CHAR in chars:
            chosen = _EMPTY_CHAR if active_holds[col] else _TAP_CHAR
        else:
            chosen = sorted(chars)[0]
        out_chars.append(chosen)
    _enforce_two_foot_row_cap(out_chars, held_before, active_holds)
    return "".join(out_chars)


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

    by_tick: dict[int, list[str]] = {}
    for tick_np, arrow in zip(ticks, arrows, strict=True):
        by_tick.setdefault(int(tick_np), []).append(arrow)

    active_holds = [False] * _NUM_COLUMNS
    by_measure: dict[int, dict[int, str]] = {}
    for g_tick in sorted(by_tick):
        merged_arrow = _merge_tick_rows(by_tick[g_tick], active_holds)
        if merged_arrow == "0000":
            continue
        m_idx = g_tick // SM_TICKS_PER_MEASURE
        pos = g_tick % SM_TICKS_PER_MEASURE
        by_measure.setdefault(m_idx, {})[pos] = merged_arrow

    if not by_measure:
        return "0000\n0000\n0000\n0000", sm_offset
    max_measure = max(by_measure)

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


def _min_synced_bgchange_beat(
    sibling_media: media.SiblingMedia,
    bgchanges_raw: str,
) -> float | None:
    """Return minimum offset-synced ``#BGCHANGES`` beat, or None if fixed."""
    if not bgchanges_raw:
        return None
    if sibling_media.ref_bgchanges and (
        sibling_media.ref_offset is None
        or not math.isfinite(float(sibling_media.ref_offset))
        or not sibling_media.ref_bpms
    ):
        return None
    beats = [
        beat
        for beat, fields in sm_media_utils.iter_bgchange_entries(bgchanges_raw)
        if fields[1].lower() != "-nosongbg-"
    ]
    return min(beats) if beats else None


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
        banner_filename: Optional StepMania ``#BANNER`` image filename.
        background_filename: Optional StepMania ``#BACKGROUND`` image filename.
        cdtitle_filename: Optional StepMania ``#CDTITLE`` image filename.
        lyrics_filename: Optional StepMania ``#LYRICSPATH`` lyrics filename.
        bgchanges: Optional StepMania ``#BGCHANGES`` payload.
        cover_art_bytes: Optional raw image bytes extracted from audio tags.
        cover_art_ext: File extension (e.g. ``".jpg"``) for ``cover_art_bytes``.
        description: Chart description written to ``#NOTES:`` (defaults to
            ``"StepCOVNet"``).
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
    lyrics_filename: str = ""
    bgchanges: str = ""
    cover_art_bytes: bytes | None = None
    cover_art_ext: str = ""
    description: str = DEFAULT_CHART_DESCRIPTION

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
        lyrics_filename: str | None = None,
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

        def _resolve_timing(
            cur_shift_beats: float,
        ) -> tuple[list[tuple[float, float]], float]:
            if self.beat_grid is not None:
                return self.beat_grid.sm_bpm_segments(
                    anchor_time_sec=anchor_time,
                    shift_beats=cur_shift_beats,
                )
            return [(0.0, bpm_val)], -(anchor_time - cur_shift_beats * (60.0 / bpm_val))

        bpm_segments, shared_offset = _resolve_timing(shift_beats)
        bgchanges_raw = bgchanges if bgchanges is not None else self.bgchanges
        if not bgchanges_raw and sibling_media is not None:
            bgchanges_raw = media.format_bgchanges(
                sibling_media,
                target_offset=shared_offset,
                target_bpm=bpm_segments[0][1],
                target_bpms=bpm_segments,
            )
            min_bg_beat = _min_synced_bgchange_beat(sibling_media, bgchanges_raw)
            steps = 0
            while min_bg_beat is not None and min_bg_beat < -1e-6 and steps < 16:
                shift_measures += int(math.ceil(-min_bg_beat / 4.0))
                shift_beats = 4.0 * float(shift_measures)
                bpm_segments, shared_offset = _resolve_timing(shift_beats)
                bgchanges_raw = media.format_bgchanges(
                    sibling_media,
                    target_offset=shared_offset,
                    target_bpm=bpm_segments[0][1],
                    target_bpms=bpm_segments,
                )
                min_bg_beat = _min_synced_bgchange_beat(sibling_media, bgchanges_raw)
                steps += 1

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

        subtitle_raw = self.subtitle
        if not subtitle_raw and sibling_media is not None and sibling_media.subtitle:
            subtitle_raw = sibling_media.subtitle
        artist_raw = self.artist
        if not artist_raw and sibling_media is not None and sibling_media.artist:
            artist_raw = sibling_media.artist
        genre_raw = self.genre
        if not genre_raw and sibling_media is not None and sibling_media.genre:
            genre_raw = sibling_media.genre
        title_raw = self.title.strip()
        if not title_raw and sibling_media is not None and sibling_media.title:
            title_raw = sibling_media.title
        subtitle_tag = sanitize_sm_tag(subtitle_raw)
        artist_tag = sanitize_sm_tag(artist_raw)
        genre_tag = sanitize_sm_tag(genre_raw)
        title_tag = media.strip_redundant_artist_prefix(
            sanitize_sm_tag(title_raw), artist_tag
        )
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
        lyrics_raw = (
            lyrics_filename if lyrics_filename is not None else self.lyrics_filename
        )
        if not lyrics_raw and sibling_media is not None and sibling_media.lyrics:
            lyrics_raw = sibling_media.lyrics.name

        jacket_tag = sanitize_sm_tag(jacket_raw)
        banner_tag = sanitize_sm_tag(banner_raw)
        bg_tag = sanitize_sm_tag(bg_raw)
        cdtitle_tag = sanitize_sm_tag(cdtitle_raw)
        lyrics_tag = sanitize_sm_tag(lyrics_raw)
        music_tag = sanitize_sm_tag(music_filename)

        header_lines = [
            f"#TITLE:{title_tag};",
            f"#SUBTITLE:{subtitle_tag};",
            f"#ARTIST:{artist_tag};",
        ]
        if title_tag and not title_tag.isascii():
            title_translit = transliterate_to_ascii(title_tag)
            if title_translit:
                header_lines.append(f"#TITLETRANSLIT:{title_translit};")
        if subtitle_tag and not subtitle_tag.isascii():
            subtitle_translit = transliterate_to_ascii(subtitle_tag)
            if subtitle_translit:
                header_lines.append(f"#SUBTITLETRANSLIT:{subtitle_translit};")
        if artist_tag and not artist_tag.isascii():
            artist_translit = transliterate_to_ascii(artist_tag)
            if artist_translit:
                header_lines.append(f"#ARTISTTRANSLIT:{artist_translit};")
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
        if lyrics_tag:
            header_lines.append(f"#LYRICSPATH:{lyrics_tag};")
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
        desc_clean = sanitize_sm_tag(self.description).replace(":", ",")
        if not desc_clean:
            desc_clean = DEFAULT_CHART_DESCRIPTION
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
            radar = groove_radar.compute_groove_radar(
                rows,
                bpm=bpm_val,
                anchor_time_sec=anchor_time,
                beat_grid=self.beat_grid,
            )
            note_blocks.append(
                "\n#NOTES:\n"
                "     dance-single:\n"
                f"     {desc_clean}:\n"
                f"     {difficulty}:\n"
                f"     {chart_meter}:\n"
                f"     {radar.format_sm()}:\n"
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
        copied_media: Paths to sibling media files copied into ``song_dir``.
        banner_path: Optional path to auto-rendered ``banner.png`` inside ``song_dir``.
        background_path: Optional path to auto-rendered ``bg.png`` inside ``song_dir``.
    """

    song_dir: pathlib.Path
    sm_path: pathlib.Path
    audio_path: pathlib.Path
    jacket_path: pathlib.Path | None = None
    copied_media: tuple[pathlib.Path, ...] = ()
    banner_path: pathlib.Path | None = None
    background_path: pathlib.Path | None = None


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
    sibling_jacket_won = False
    if discovered is not None and discovered.jacket is not None:
        jacket_path = song_dir / discovered.jacket.name
        jacket_name = jacket_path.name
        sibling_jacket_won = True
    elif output_data.cover_art_bytes and output_data.cover_art_ext:
        jacket_path = song_dir / f"jacket{output_data.cover_art_ext}"
        jacket_path.write_bytes(output_data.cover_art_bytes)
        jacket_name = jacket_path.name

    existing_banner = output_data.banner_filename
    if not existing_banner and discovered is not None and discovered.banner is not None:
        existing_banner = discovered.banner.name
    existing_bg = output_data.background_filename
    if not existing_bg and discovered is not None and discovered.background is not None:
        existing_bg = discovered.background.name
    effective_artist = output_data.artist or (
        discovered.artist if discovered is not None else ""
    )
    effective_bpm = (
        float(output_data.beat_grid.bpm)
        if output_data.beat_grid is not None
        else float(output_data.bpm)
    )
    effective_title = (
        output_data.title.strip()
        or (discovered.title if discovered is not None else "")
        or src_audio.stem
    )
    art_title = media.strip_redundant_artist_prefix(
        sanitize_sm_tag(effective_title),
        sanitize_sm_tag(effective_artist),
    )
    art_result = pack_art.ensure_pack_art(
        song_dir,
        title=art_title,
        artist=effective_artist,
        existing_banner=existing_banner,
        existing_background=existing_bg,
        existing_jacket=jacket_name,
        cover_bytes=None if sibling_jacket_won else output_data.cover_art_bytes,
        cover_path=jacket_path,
        bpm=effective_bpm,
        audio_path=dest_audio if dest_audio.is_file() else src_audio,
    )
    if not jacket_name and art_result.jacket_filename:
        jacket_name = art_result.jacket_filename
        jacket_path = art_result.jacket_path

    sm_path = song_dir / f"{safe_name}.sm"
    sm_content = output_data.generate_sm_output(
        music_filename=dest_audio.name,
        meter=meter,
        jacket_filename=jacket_name,
        banner_filename=art_result.banner_filename,
        background_filename=art_result.background_filename,
        sibling_media=discovered,
    )
    sm_path.write_text(sm_content, encoding="utf-8")
    return StepManiaFolderExport(
        song_dir=song_dir,
        sm_path=sm_path,
        audio_path=dest_audio,
        jacket_path=jacket_path,
        copied_media=copied_media,
        banner_path=art_result.banner_path,
        background_path=art_result.background_path,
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
    "DEFAULT_CHART_DESCRIPTION",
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
    "transliterate_to_ascii",
]
