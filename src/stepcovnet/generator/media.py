"""Sibling artwork and background-video discovery, copying, and ``#BGCHANGES`` sync."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import shutil

from PIL import Image

AUDIO_EXTS = frozenset({".ogg", ".mp3", ".wav", ".flac", ".m4a", ".opus", ".aac"})
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_EXTS = frozenset({".avi", ".mp4", ".mkv", ".webm", ".mpg", ".mpeg", ".mov"})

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

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
_NORM_RE = re.compile(r"[^a-z0-9]+")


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
    videos: tuple[pathlib.Path, ...] = ()
    ref_offset: float | None = None
    ref_bpms: tuple[tuple[float, float], ...] = ()
    ref_bgchanges: tuple[BgChangeEvent, ...] = ()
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
            *self.videos,
        ):
            if path is not None and path not in seen and path.is_file():
                seen.add(path)
                out.append(path)
        return tuple(out)


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def _extract_sm_tag(text: str, tag: str) -> str:
    pat = _TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"^#{re.escape(tag)}:([^;]*);", re.MULTILINE | re.IGNORECASE)
        _TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def _resolve_local_file(folder: pathlib.Path, rel_name: str) -> pathlib.Path | None:
    cleaned = rel_name.strip().replace("\\", "/")
    if (
        not cleaned
        or cleaned.startswith("/")
        or ".." in pathlib.PurePosixPath(cleaned).parts
    ):
        return None
    cand = folder / cleaned
    if cand.is_file():
        return cand
    # Case-insensitive fallback inside the same directory (common in Windows packs).
    low = cleaned.lower()
    for child in folder.iterdir():
        if child.is_file() and child.name.lower() == low:
            return child
    return None


def _parse_bpms(raw: str) -> tuple[tuple[float, float], ...]:
    pairs: list[tuple[float, float]] = []
    for part in raw.split(","):
        if "=" not in part:
            continue
        b_s, v_s = part.split("=", 1)
        try:
            b_val = float(b_s.strip())
            bpm_val = float(v_s.strip())
        except ValueError:
            continue
        if bpm_val > 0.0:
            pairs.append((b_val, bpm_val))
    pairs.sort(key=lambda x: x[0])
    return tuple(pairs)


def _beat_to_audio_sec(
    beat: float,
    *,
    offset: float,
    bpms: tuple[tuple[float, float], ...],
) -> float:
    if beat <= bpms[0][0]:
        return -offset + (beat - bpms[0][0]) * (60.0 / bpms[0][1])
    t = -offset
    for i, (b0, bpm) in enumerate(bpms):
        b1 = bpms[i + 1][0] if i + 1 < len(bpms) else float("inf")
        if beat <= b0:
            break
        seg = min(beat, b1) - b0
        if seg > 0.0:
            t += seg * (60.0 / bpm)
    return t


def _parse_bgchanges(
    raw: str, folder: pathlib.Path
) -> tuple[tuple[BgChangeEvent, ...], list[pathlib.Path]]:
    events: list[BgChangeEvent] = []
    videos: list[pathlib.Path] = []
    for chunk in raw.split(","):
        line = chunk.split("//", 1)[0].strip()
        if not line or "=" not in line:
            continue
        fields = [f.strip() for f in line.split("=")]
        try:
            beat = float(fields[0])
        except ValueError:
            continue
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


def _find_reference_simfile(
    folder: pathlib.Path, audio_name: str
) -> pathlib.Path | None:
    simfiles = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".sm", ".ssc"}
    )
    if not simfiles:
        return None
    audio_low = audio_name.lower()
    for sf in simfiles:
        try:
            txt = sf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        music = _extract_sm_tag(txt, "MUSIC").lower()
        if music and music == audio_low:
            return sf
    stem_norm = _norm(pathlib.Path(audio_name).stem)
    for sf in simfiles:
        if _norm(sf.stem) == stem_norm:
            return sf
    return simfiles[0] if len(simfiles) == 1 else None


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


def discover_sibling_media(audio_path: str | pathlib.Path) -> SiblingMedia:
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
    videos: list[pathlib.Path] = []
    ref_offset: float | None = None
    ref_bpms: tuple[tuple[float, float], ...] = ()
    ref_bgchanges: tuple[BgChangeEvent, ...] = ()
    artist = ""
    subtitle = ""
    genre = ""

    ref_sm = _find_reference_simfile(folder, src_audio.name)
    if ref_sm is not None:
        try:
            txt = ref_sm.read_text(encoding="utf-8", errors="replace")
        except OSError:
            txt = ""
        if txt:
            artist = _extract_sm_tag(txt, "ARTIST")
            subtitle = _extract_sm_tag(txt, "SUBTITLE")
            genre = _extract_sm_tag(txt, "GENRE")
            banner = _resolve_local_file(folder, _extract_sm_tag(txt, "BANNER"))
            background = _resolve_local_file(folder, _extract_sm_tag(txt, "BACKGROUND"))
            jacket = _resolve_local_file(folder, _extract_sm_tag(txt, "JACKET"))
            cdtitle = _resolve_local_file(folder, _extract_sm_tag(txt, "CDTITLE"))
            off_raw = _extract_sm_tag(txt, "OFFSET")
            if off_raw:
                try:
                    ref_offset = float(off_raw)
                except ValueError:
                    ref_offset = None
            ref_bpms = _parse_bpms(_extract_sm_tag(txt, "BPMS"))
            ref_bgchanges, bg_vids = _parse_bgchanges(
                _extract_sm_tag(txt, "BGCHANGES"), folder
            )
            videos.extend(bg_vids)

    children = sorted(p for p in folder.iterdir() if p.is_file())
    audio_count = sum(1 for p in children if p.suffix.lower() in AUDIO_EXTS)
    dedicated_song_dir = audio_count <= 2
    stem_norm = _norm(src_audio.stem)

    def _matches_song(p: pathlib.Path) -> bool:
        if dedicated_song_dir:
            return True
        return bool(stem_norm) and stem_norm in _norm(p.stem)

    assigned: set[pathlib.Path] = {
        p.resolve() for p in (banner, background, jacket, cdtitle) if p is not None
    }
    unclassified_images: list[pathlib.Path] = []
    for child in children:
        ext = child.suffix.lower()
        if not _matches_song(child):
            continue
        if ext in VIDEO_EXTS:
            if child not in videos:
                videos.append(child)
        elif ext in IMAGE_EXTS:
            resolved_child = child.resolve()
            if resolved_child in assigned:
                continue
            role = _classify_image(child)
            if role == "banner" and banner is None:
                banner = child
                assigned.add(resolved_child)
            elif role == "background" and background is None:
                background = child
                assigned.add(resolved_child)
            elif role == "jacket" and jacket is None:
                jacket = child
                assigned.add(resolved_child)
            elif role == "cdtitle" and cdtitle is None:
                cdtitle = child
                assigned.add(resolved_child)
            elif role is None:
                unclassified_images.append(child)

    # Pass 3: StepMania TidyUpData dimension/aspect-ratio fallback for still-missing slots.
    if unclassified_images and (banner is None or background is None or jacket is None):
        unclassified_images.sort(
            key=lambda p: (
                0 if (stem_norm and _norm(p.stem) == stem_norm) else 1,
                p.name.lower(),
            )
        )
        for child in unclassified_images:
            if banner is not None and background is not None and jacket is not None:
                break
            resolved_child = child.resolve()
            if resolved_child in assigned:
                continue
            role = _classify_image_by_size(child)
            if role == "banner" and banner is None:
                banner = child
                assigned.add(resolved_child)
            elif role == "background" and background is None:
                background = child
                assigned.add(resolved_child)
            elif role == "jacket" and jacket is None:
                jacket = child
                assigned.add(resolved_child)

    return SiblingMedia(
        banner=banner,
        background=background,
        jacket=jacket,
        cdtitle=cdtitle,
        videos=tuple(videos),
        ref_offset=ref_offset,
        ref_bpms=ref_bpms,
        ref_bgchanges=ref_bgchanges,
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


def format_bgchanges(
    media: SiblingMedia,
    *,
    target_offset: float,
    target_bpm: float,
) -> str:
    """Format a synced StepMania ``#BGCHANGES`` payload for ``media``.

    When a reference simfile provided ``#BGCHANGES`` + ``#OFFSET`` + ``#BPMS``,
    re-anchors each event's beat so the background video plays at the exact same
    audio timestamp under ``(target_offset, target_bpm)``. Otherwise attaches
    the primary discovered video at ``t = 0.0s``.
    """
    bpm_val = max(float(target_bpm), 1.0)
    entries: list[str] = []
    if media.ref_bgchanges:
        for ev in media.ref_bgchanges:
            if media.ref_offset is not None and media.ref_bpms:
                t_sec = _beat_to_audio_sec(
                    ev.beat, offset=media.ref_offset, bpms=media.ref_bpms
                )
                synced_beat = (t_sec + float(target_offset)) * (bpm_val / 60.0)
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
        start_beat = float(target_offset) * (bpm_val / 60.0)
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
    "SiblingMedia",
    "VIDEO_EXTS",
    "copy_sibling_media",
    "discover_sibling_media",
    "format_bgchanges",
]
