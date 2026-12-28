"""Sibling artwork and background-video discovery, copying, and ``#BGCHANGES`` sync."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib
import re
import shutil

from PIL import Image

from stepcovnet.core import sm_media_utils

AUDIO_EXTS = frozenset({".ogg", ".mp3", ".wav", ".flac", ".m4a", ".opus", ".aac"})
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_EXTS = frozenset({".avi", ".mp4", ".mkv", ".webm", ".mpg", ".mpeg", ".mov"})
LYRICS_EXTS = frozenset({".lrc"})

MIN_BANNER_WIDTH = 200
MIN_BANNER_HEIGHT = 50
MIN_BANNER_ASPECT = 2.0
MIN_JACKET_DIM = 200
MIN_JACKET_ASPECT = 0.85
MAX_JACKET_ASPECT = 1.15
MIN_BG_WIDTH = 320
MIN_BG_HEIGHT = 200
MIN_BG_ASPECT = 1.2
MAX_BG_ASPECT = 2.0

_NORM_RE = re.compile(r"[^a-z0-9]+")
_extract_sm_tag = sm_media_utils.extract_sm_tag
_resolve_local_file = sm_media_utils.resolve_local_file
strip_redundant_artist_prefix = sm_media_utils.strip_redundant_artist_prefix


@dataclasses.dataclass(frozen=True)
class BgChangeEvent:
    """One StepMania ``#BGCHANGES`` entry parsed from a sibling simfile."""

    beat: float
    filename: str
    rate: str = "1.000"
    crossfade: str = "0"
    stretch_rewind: str = "0"
    stretch_no_loop: str = "0"
    effect: str = "StretchNoLoop"
    extra: tuple[str, ...] = ("", "", "", "")


@dataclasses.dataclass(frozen=True)
class SiblingMedia:
    """Discovered sibling artwork, videos, and optional reference timing."""

    banner: pathlib.Path | None = None
    background: pathlib.Path | None = None
    jacket: pathlib.Path | None = None
    cdtitle: pathlib.Path | None = None
    lyrics: pathlib.Path | None = None
    videos: tuple[pathlib.Path, ...] = ()
    ref_offset: float | None = None
    ref_bpms: tuple[tuple[float, float], ...] = ()
    ref_stops: tuple[tuple[float, float], ...] = ()
    ref_delays: tuple[tuple[float, float], ...] = ()
    ref_bgchanges: tuple[BgChangeEvent, ...] = ()
    title: str = ""
    artist: str = ""
    subtitle: str = ""
    genre: str = ""

    def all_files(self) -> tuple[pathlib.Path, ...]:
        """Return unique discovered media file paths in deterministic order."""
        seen: set[pathlib.Path] = set()
        out: list[pathlib.Path] = []
        for path in (
            self.banner,
            self.background,
            self.jacket,
            self.cdtitle,
            self.lyrics,
            *self.videos,
        ):
            if path is not None and path not in seen and path.is_file():
                seen.add(path)
                out.append(path)
        return tuple(out)


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def _parse_bpms(raw: str) -> tuple[tuple[float, float], ...]:
    by_beat: dict[float, float] = {}
    uncommented = "\n".join(line.split("//", 1)[0] for line in raw.splitlines())
    for part in uncommented.split(","):
        if "=" not in part:
            continue
        b_s, v_s = part.split("=", 1)
        try:
            b_val = float(b_s.strip())
            bpm_val = float(v_s.strip())
        except ValueError:
            continue
        if math.isfinite(b_val) and math.isfinite(bpm_val) and bpm_val > 0.0:
            by_beat[b_val] = bpm_val
    return tuple(sorted(by_beat.items()))


def _parse_timing_events(raw: str) -> tuple[tuple[float, float], ...]:
    """Parse ``#STOPS`` or ``#DELAYS`` ``beat=seconds`` pairs in beat order."""
    by_beat: dict[float, float] = {}
    uncommented = "\n".join(line.split("//", 1)[0] for line in raw.splitlines())
    for part in uncommented.split(","):
        if "=" not in part:
            continue
        b_s, d_s = part.split("=", 1)
        try:
            b_val = float(b_s.strip())
            dur_val = float(d_s.strip())
        except ValueError:
            continue
        if math.isfinite(b_val) and math.isfinite(dur_val) and dur_val > 0.0:
            by_beat[b_val] = dur_val
    return tuple(sorted(by_beat.items()))


def _beat_to_audio_sec(
    beat: float,
    *,
    offset: float,
    bpms: tuple[tuple[float, float], ...],
    stops: tuple[tuple[float, float], ...] = (),
    delays: tuple[tuple[float, float], ...] = (),
) -> float:
    deduped = tuple(sorted(dict(bpms).items()))
    b_first, bpm_first = deduped[0]
    t_at_b0 = -offset + b_first * (60.0 / bpm_first)
    if beat <= b_first:
        t = -offset + beat * (60.0 / bpm_first)
    else:
        t = t_at_b0
        for i, (b0, bpm) in enumerate(deduped):
            b1 = deduped[i + 1][0] if i + 1 < len(deduped) else float("inf")
            if beat <= b0:
                break
            t += (min(beat, b1) - b0) * (60.0 / bpm)
    for stop_beat, stop_dur in stops:
        if beat > stop_beat:
            t += stop_dur
    for delay_beat, delay_dur in delays:
        if beat >= delay_beat:
            t += delay_dur
    return t


def _audio_sec_to_beat(
    t_sec: float,
    *,
    offset: float,
    bpms: tuple[tuple[float, float], ...],
) -> float:
    """Invert piecewise-constant ``#BPMS`` + ``#OFFSET`` from audio seconds to beat."""
    deduped = tuple(sorted(dict(bpms).items()))
    b_first, bpm_first = deduped[0]
    t_at_b0 = -float(offset) + b_first * (60.0 / bpm_first)
    if t_sec <= t_at_b0:
        return (t_sec + float(offset)) * (bpm_first / 60.0)
    t_cur = t_at_b0
    for i in range(len(deduped) - 1):
        b0, bpm = deduped[i]
        b1 = deduped[i + 1][0]
        seg_sec = (b1 - b0) * (60.0 / bpm)
        if t_sec <= t_cur + seg_sec:
            return b0 + (t_sec - t_cur) * (bpm / 60.0)
        t_cur += seg_sec
    last_b, last_bpm = deduped[-1]
    return last_b + (t_sec - t_cur) * (last_bpm / 60.0)


def _parse_bgchanges(
    raw: str, folder: pathlib.Path
) -> tuple[tuple[BgChangeEvent, ...], list[pathlib.Path]]:
    events: list[BgChangeEvent] = []
    videos: list[pathlib.Path] = []
    for beat, fields in sm_media_utils.iter_bgchange_entries(raw):
        fname = fields[1]
        if not fname or fname.lower() == "-nosongbg-":
            continue
        resolved = _resolve_local_file(folder, fname)
        if resolved is None:
            continue
        if resolved.suffix.lower() in VIDEO_EXTS and resolved not in videos:
            videos.append(resolved)
        events.append(
            BgChangeEvent(
                beat=beat,
                filename=resolved.name,
                rate=fields[2] if len(fields) > 2 and fields[2] else "1.000",
                crossfade=fields[3] if len(fields) > 3 and fields[3] else "0",
                stretch_rewind=fields[4] if len(fields) > 4 and fields[4] else "0",
                stretch_no_loop=fields[5] if len(fields) > 5 and fields[5] else "0",
                effect=fields[6] if len(fields) > 6 else "StretchNoLoop",
                extra=tuple(fields[7:]) if len(fields) > 7 else ("", "", "", ""),
            )
        )
    return tuple(events), videos


def _resolve_local_file_with_exts(
    folder: pathlib.Path, rel_name: str, allowed_exts: frozenset[str]
) -> pathlib.Path | None:
    cand = _resolve_local_file(folder, rel_name)
    if cand is None:
        return None
    try:
        target = cand.resolve()
        folder_resolved = folder.resolve()
        if (
            not target.is_file()
            or not target.is_relative_to(folder_resolved)
            or target.suffix.lower() not in allowed_exts
        ):
            return None
    except OSError:
        return None
    return target


def _find_reference_simfile(
    folder: pathlib.Path, audio_name: str
) -> pathlib.Path | None:
    folder_resolved = folder.resolve()
    simfiles: list[pathlib.Path] = []
    for p in sorted(folder.iterdir()):
        try:
            target = p.resolve()
            if (
                target.is_file()
                and target.suffix.lower() in {".sm", ".ssc"}
                and target.is_relative_to(folder_resolved)
            ):
                simfiles.append(target)
        except OSError:
            continue
    if not simfiles:
        return None
    audio_low = audio_name.lower()
    stem_norm = _norm(pathlib.Path(audio_name).stem)
    music_by_sf: dict[pathlib.Path, str] = {}
    for sf in simfiles:
        try:
            txt = sf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        music = _extract_sm_tag(txt, "MUSIC").lower()
        music_by_sf[sf] = music
        if music and music == audio_low:
            return sf
    for sf in simfiles:
        sf_music = music_by_sf.get(sf, "")
        if sf_music and _norm(pathlib.Path(sf_music).stem) != stem_norm:
            continue
        if _norm(sf.stem) == stem_norm:
            return sf
    if len(simfiles) == 1:
        sole = simfiles[0]
        sole_music = music_by_sf.get(sole, "")
        if sole_music and _norm(pathlib.Path(sole_music).stem) != stem_norm:
            return None
        return sole
    return None


def _classify_image(path: pathlib.Path) -> str | None:
    stem = path.stem.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    if "cdtitle" in stem:
        return "cdtitle"
    if "jacket" in tokens or stem.endswith("jacket"):
        return "jacket"
    if "banner" in tokens or "bn" in tokens or stem.endswith(("bn", "banner")):
        return "banner"
    if "background" in tokens or "bg" in tokens or stem.endswith(("bg", "background")):
        return "background"
    return None


def _classify_image_by_size(path: pathlib.Path) -> str | None:
    """Classify an unnamed sibling image from header dimensions only."""
    try:
        with Image.open(path) as img:
            w, h = img.size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    if w <= 0 or h <= 0:
        return None
    ratio = w / h
    if w >= MIN_BANNER_WIDTH and h >= MIN_BANNER_HEIGHT and ratio >= MIN_BANNER_ASPECT:
        return "banner"
    if (
        w >= MIN_JACKET_DIM
        and h >= MIN_JACKET_DIM
        and MIN_JACKET_ASPECT <= ratio <= MAX_JACKET_ASPECT
    ):
        return "jacket"
    if (
        w >= MIN_BG_WIDTH
        and h >= MIN_BG_HEIGHT
        and MIN_BG_ASPECT <= ratio < MAX_BG_ASPECT
    ):
        return "background"
    return None


def discover_sibling_media(
    audio_path: str | pathlib.Path,
    *,
    probe_image_dimensions: bool = True,
) -> SiblingMedia:
    """Discover sibling artwork and videos next to ``audio_path``.

    Prefers explicit tags from a sibling ``.sm``/``.ssc`` referencing the same
    audio, then fills missing slots from sibling files in the same directory.
    When ``audio_path.parent`` looks like a shared multi-song directory (>2
    audio files), heuristic matching is restricted strictly to files whose
    normalized name shares the audio stem so unrelated downloads are never
    copied.
    """
    src_audio = pathlib.Path(audio_path)
    folder = src_audio.parent
    if not folder.is_dir():
        return SiblingMedia()

    banner: pathlib.Path | None = None
    background: pathlib.Path | None = None
    jacket: pathlib.Path | None = None
    cdtitle: pathlib.Path | None = None
    lyrics: pathlib.Path | None = None
    videos: list[pathlib.Path] = []
    ref_offset: float | None = None
    ref_bpms: tuple[tuple[float, float], ...] = ()
    ref_stops: tuple[tuple[float, float], ...] = ()
    ref_delays: tuple[tuple[float, float], ...] = ()
    ref_bgchanges: tuple[BgChangeEvent, ...] = ()
    title = ""
    artist = ""
    subtitle = ""
    genre = ""

    ref_sm = _find_reference_simfile(folder, src_audio.name)
    if ref_sm is not None:
        try:
            txt = ref_sm.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            txt = ""
        if txt:
            title = _extract_sm_tag(txt, "TITLE")
            artist = _extract_sm_tag(txt, "ARTIST")
            subtitle = _extract_sm_tag(txt, "SUBTITLE")
            genre = _extract_sm_tag(txt, "GENRE")
            banner = _resolve_local_file_with_exts(
                folder, _extract_sm_tag(txt, "BANNER"), IMAGE_EXTS
            )
            background = _resolve_local_file_with_exts(
                folder, _extract_sm_tag(txt, "BACKGROUND"), IMAGE_EXTS
            )
            jacket = _resolve_local_file_with_exts(
                folder, _extract_sm_tag(txt, "JACKET"), IMAGE_EXTS
            )
            cdtitle = _resolve_local_file_with_exts(
                folder, _extract_sm_tag(txt, "CDTITLE"), IMAGE_EXTS
            )
            lyrics = _resolve_local_file_with_exts(
                folder, _extract_sm_tag(txt, "LYRICSPATH"), LYRICS_EXTS
            )
            off_raw = _extract_sm_tag(txt, "OFFSET")
            if off_raw:
                try:
                    parsed_off = float(off_raw)
                except ValueError:
                    ref_offset = None
                else:
                    ref_offset = parsed_off if math.isfinite(parsed_off) else None
            ref_bpms = _parse_bpms(_extract_sm_tag(txt, "BPMS"))
            ref_stops = _parse_timing_events(_extract_sm_tag(txt, "STOPS"))
            ref_delays = _parse_timing_events(_extract_sm_tag(txt, "DELAYS"))
            ref_bgchanges, bg_vids = _parse_bgchanges(
                _extract_sm_tag(txt, "BGCHANGES"), folder
            )
            videos.extend(bg_vids)

    folder_resolved = folder.resolve()
    children: list[tuple[pathlib.Path, pathlib.Path]] = []
    for p in sorted(folder.iterdir()):
        try:
            target = p.resolve()
            if target.is_file() and target.is_relative_to(folder_resolved):
                children.append((p, target))
        except OSError:
            continue
    audio_count = sum(1 for _p, t in children if t.suffix.lower() in AUDIO_EXTS)
    dedicated_song_dir = audio_count <= 2
    stem_norm = _norm(src_audio.stem)

    def _matches_song(p: pathlib.Path) -> bool:
        if dedicated_song_dir:
            return True
        return bool(stem_norm) and stem_norm in _norm(p.stem)

    assigned: set[pathlib.Path] = {
        p.resolve() for p in (banner, background, jacket, cdtitle) if p is not None
    }
    unclassified_images: list[tuple[pathlib.Path, pathlib.Path]] = []
    for child, resolved_child in children:
        ext = resolved_child.suffix.lower()
        if not _matches_song(child):
            continue
        if ext in VIDEO_EXTS:
            if resolved_child not in videos:
                videos.append(resolved_child)
        elif ext in LYRICS_EXTS:
            if lyrics is None:
                lyrics = resolved_child
        elif ext in IMAGE_EXTS:
            if resolved_child in assigned:
                continue
            role = _classify_image(child)
            if role == "banner" and banner is None:
                banner = resolved_child
                assigned.add(resolved_child)
            elif role == "background" and background is None:
                background = resolved_child
                assigned.add(resolved_child)
            elif role == "jacket" and jacket is None:
                jacket = resolved_child
                assigned.add(resolved_child)
            elif role == "cdtitle" and cdtitle is None:
                cdtitle = resolved_child
                assigned.add(resolved_child)
            elif role is None:
                unclassified_images.append((child, resolved_child))

    # Pass 3: StepMania TidyUpData dimension/aspect-ratio fallback for still-missing slots.
    if (
        probe_image_dimensions
        and unclassified_images
        and (banner is None or background is None or jacket is None)
    ):
        unclassified_images.sort(
            key=lambda pair: (
                0 if (stem_norm and _norm(pair[0].stem) == stem_norm) else 1,
                pair[0].name.lower(),
            )
        )
        for _child, resolved_child in unclassified_images:
            if banner is not None and background is not None and jacket is not None:
                break
            if resolved_child in assigned:
                continue
            role = _classify_image_by_size(resolved_child)
            if role == "banner" and banner is None:
                banner = resolved_child
                assigned.add(resolved_child)
            elif role == "background" and background is None:
                background = resolved_child
                assigned.add(resolved_child)
            elif role == "jacket" and jacket is None:
                jacket = resolved_child
                assigned.add(resolved_child)

    return SiblingMedia(
        banner=banner,
        background=background,
        jacket=jacket,
        cdtitle=cdtitle,
        lyrics=lyrics,
        videos=tuple(videos),
        ref_offset=ref_offset,
        ref_bpms=ref_bpms,
        ref_stops=ref_stops,
        ref_delays=ref_delays,
        ref_bgchanges=ref_bgchanges,
        title=title,
        artist=artist,
        subtitle=subtitle,
        genre=genre,
    )


def copy_sibling_media(
    media: SiblingMedia,
    dest_dir: str | pathlib.Path,
) -> tuple[pathlib.Path, ...]:
    """Copy discovered sibling artwork and videos into ``dest_dir``."""
    target_dir = pathlib.Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: list[pathlib.Path] = []
    for src in media.all_files():
        dst = target_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        copied.append(dst)
    return tuple(copied)


def _normalize_target_bpms(
    target_bpm: float,
    target_bpms: collections.abc.Sequence[tuple[float, float]] | None,
) -> tuple[tuple[float, float], ...]:
    if target_bpms is not None:
        by_beat: dict[float, float] = {}
        for b, bpm in target_bpms:
            b_f = float(b)
            bpm_f = float(bpm)
            if math.isfinite(b_f) and math.isfinite(bpm_f) and bpm_f > 0.0:
                by_beat[b_f] = bpm_f
        if by_beat:
            return tuple(sorted(by_beat.items()))
    bpm_raw = float(target_bpm)
    bpm_val = max(bpm_raw, 1.0) if math.isfinite(bpm_raw) and bpm_raw > 0.0 else 120.0
    return ((0.0, bpm_val),)


def format_bgchanges(
    media: SiblingMedia,
    *,
    target_offset: float,
    target_bpm: float = 120.0,
    target_bpms: collections.abc.Sequence[tuple[float, float]] | None = None,
) -> str:
    """Format a synced StepMania ``#BGCHANGES`` payload for ``media``.

    When a reference simfile provided ``#BGCHANGES`` + ``#OFFSET`` + ``#BPMS``
    (plus optional ``#STOPS``/``#DELAYS``), re-anchors each event's beat so the
    background video plays and ends at the exact same audio timestamp under
    ``(target_offset, target_bpms)``. Otherwise attaches the primary discovered
    video at ``t = 0.0s``.
    """
    resolved_bpms = _normalize_target_bpms(target_bpm, target_bpms)
    offset_f = float(target_offset)
    safe_offset = offset_f if math.isfinite(offset_f) else 0.0
    entries: list[str] = []
    if media.ref_bgchanges:
        for ev in media.ref_bgchanges:
            if not math.isfinite(float(ev.beat)):
                continue
            if (
                media.ref_offset is not None
                and math.isfinite(float(media.ref_offset))
                and media.ref_bpms
            ):
                t_sec = _beat_to_audio_sec(
                    ev.beat,
                    offset=media.ref_offset,
                    bpms=media.ref_bpms,
                    stops=media.ref_stops,
                    delays=media.ref_delays,
                )
                synced_beat = _audio_sec_to_beat(
                    t_sec, offset=safe_offset, bpms=resolved_bpms
                )
            else:
                synced_beat = ev.beat
            fields = [
                f"{synced_beat:.3f}",
                ev.filename,
                ev.rate,
                ev.crossfade,
                ev.stretch_rewind,
                ev.stretch_no_loop,
                ev.effect,
                *ev.extra,
            ]
            entries.append("=".join(fields))
    elif media.videos:
        # Sync t = 0.0s of the video to t = 0.0s of the audio.
        start_beat = _audio_sec_to_beat(0.0, offset=safe_offset, bpms=resolved_bpms)
        if abs(start_beat) < 0.05:
            start_beat = 0.0
        entries.append(
            f"{start_beat:.3f}={media.videos[0].name}=1.000=0=0=0=StretchNoLoop===="
        )
    if not entries:
        return ""
    entries.append("99999=-nosongbg-=1.000=0=0=0")
    return ",\n".join(entries)


__all__ = [
    "AUDIO_EXTS",
    "BgChangeEvent",
    "IMAGE_EXTS",
    "LYRICS_EXTS",
    "SiblingMedia",
    "VIDEO_EXTS",
    "copy_sibling_media",
    "discover_sibling_media",
    "format_bgchanges",
    "strip_redundant_artist_prefix",
]
