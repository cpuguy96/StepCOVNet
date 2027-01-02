"""ID3v1/ID3v2 tag parsing, image detection, and shared metadata types."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import struct

# Compact standard ID3v1 genre table (indices 0..79) for legacy numeric TCON/ID3v1 tags.
_ID3V1_GENRES: tuple[str, ...] = (
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "Alternative Rock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychedelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
)

_ID3_GENRE_NUM_RE = re.compile(r"^\((\d+)\)(.*)$")


@dataclasses.dataclass(frozen=True)
class AudioMetadata:
    """Extracted audio file metadata for populating StepMania ``.sm`` headers.

    Attributes:
        title: Track title tag (empty if absent).
        subtitle: Track subtitle / version tag (empty if absent).
        artist: Track artist / album artist tag (empty if absent).
        genre: Musical genre tag (empty if absent).
        cover_art_bytes: Raw image bytes for embedded album art, if present.
        cover_art_ext: File extension (e.g. ``".jpg"``, ``".png"``) for
            ``cover_art_bytes``, or empty if no valid cover art was found.
    """

    title: str = ""
    subtitle: str = ""
    artist: str = ""
    genre: str = ""
    cover_art_bytes: bytes | None = None
    cover_art_ext: str = ""


def detect_image_extension(data: bytes, mime_type: str = "") -> str:
    """Detect an image file extension from magic bytes (with MIME fallback).

    Args:
        data: Raw image payload bytes.
        mime_type: Optional MIME type string (e.g. ``"image/jpeg"``).

    Returns:
        Lowercase extension (``".jpg"``, ``".png"``, ``".webp"``, ``".gif"``),
        or ``""`` if the payload is not a recognized image format.
    """
    if len(data) < 4:
        return ""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:4] in (b"GIF8",):
        return ".gif"
    mime = mime_type.strip().lower()
    if mime in ("image/jpeg", "image/jpg", "jpg"):
        return ".jpg"
    if mime in ("image/png", "png"):
        return ".png"
    if mime == "image/webp":
        return ".webp"
    if mime == "image/gif":
        return ".gif"
    return ""


def clean_text(value: str) -> str:
    """Return ``value`` with NULs and control whitespace normalized to single spaces.

    Args:
        value: Raw decoded metadata string.

    Returns:
        Trimmed single-line tag text.
    """
    cleaned = value.replace("\x00", "").replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", cleaned)


def clean_genre(raw: str) -> str:
    """Normalize ID3v1 numeric genre references like ``(17)`` or ``(17)Rock``.

    Args:
        raw: Raw genre tag text.

    Returns:
        Human-readable genre name, or ``""`` if empty/unknown numeric index.
    """
    text = clean_text(raw)
    if not text:
        return ""
    match = _ID3_GENRE_NUM_RE.match(text)
    if match:
        idx = int(match.group(1))
        rest = clean_text(match.group(2))
        if rest:
            return rest
        if 0 <= idx < len(_ID3V1_GENRES):
            return _ID3V1_GENRES[idx]
        return ""
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(_ID3V1_GENRES):
            return _ID3V1_GENRES[idx]
    return text


def decode_syncsafe_u32(raw: bytes) -> int:
    """Decode a 4-byte ID3v2 syncsafe unsigned integer.

    Args:
        raw: Four-byte syncsafe header slice.

    Returns:
        Decoded 28-bit integer value.
    """
    return (
        ((raw[0] & 0x7F) << 21)
        | ((raw[1] & 0x7F) << 14)
        | ((raw[2] & 0x7F) << 7)
        | (raw[3] & 0x7F)
    )


def _decode_id3_text(encoding_byte: int, payload: bytes) -> str:
    """Decode an ID3v2 text payload according to its encoding byte (0..3).

    Args:
        encoding_byte: ID3v2 text encoding selector (0=Latin-1, 1=UTF-16 BOM,
            2=UTF-16-BE, 3=UTF-8).
        payload: Raw encoded text bytes after the encoding byte.

    Returns:
        Cleaned single-line decoded text string.
    """
    if encoding_byte == 0:
        return clean_text(payload.decode("latin-1", errors="replace"))
    if encoding_byte == 1:
        # UTF-16 with BOM; may contain multiple NUL-separated strings.
        return clean_text(payload.decode("utf-16", errors="replace"))
    if encoding_byte == 2:
        return clean_text(payload.decode("utf-16-be", errors="replace"))
    if encoding_byte == 3:
        return clean_text(payload.decode("utf-8", errors="replace"))
    return clean_text(payload.decode("utf-8", errors="replace"))


def _skip_id3_terminated_string(payload: bytes, pos: int, encoding_byte: int) -> int:
    """Advance ``pos`` past a NUL-terminated string in an ID3v2 frame.

    Args:
        payload: Raw ID3v2 frame payload bytes.
        pos: Starting byte offset within ``payload``.
        encoding_byte: ID3v2 encoding byte determining 1-byte vs 2-byte NUL.

    Returns:
        Byte offset immediately following the terminator (or ``len(payload)``).
    """
    if encoding_byte in (1, 2):
        # UTF-16 uses a 2-byte aligned 0x00 0x00 terminator.
        i = pos
        while i + 1 < len(payload):
            if payload[i] == 0 and payload[i + 1] == 0:
                return i + 2
            i += 2
        return len(payload)
    nul = payload.find(b"\x00", pos)
    return (nul + 1) if nul != -1 else len(payload)


def _parse_id3_apic(
    payload: bytes, *, version_major: int
) -> tuple[int, bytes, str] | None:
    """Parse an ID3v2 ``APIC`` (v2.3/v2.4) or ``PIC`` (v2.2) frame.

    Args:
        payload: Raw ``APIC`` or ``PIC`` frame payload bytes.
        version_major: ID3v2 major version (``2``, ``3``, or ``4``).

    Returns:
        Tuple of ``(picture_type, image_bytes, file_ext)``, or ``None`` if
        malformed or unrecognized.
    """
    if len(payload) < 6:
        return None
    enc = payload[0]
    if version_major == 2:
        fmt = payload[1:4].decode("latin-1", errors="replace").strip().lower()
        pic_type = payload[4]
        pos = _skip_id3_terminated_string(payload, 5, enc)
        mime = f"image/{fmt}" if fmt else ""
    else:
        mime_end = payload.find(b"\x00", 1)
        if mime_end == -1 or mime_end + 2 > len(payload):
            return None
        mime = payload[1:mime_end].decode("latin-1", errors="replace").strip()
        pic_type = payload[mime_end + 1]
        pos = _skip_id3_terminated_string(payload, mime_end + 2, enc)
    img_bytes = payload[pos:]
    ext = detect_image_extension(img_bytes, mime)
    if not ext:
        return None
    return pic_type, img_bytes, ext


def parse_id3v2_bytes(data: bytes) -> AudioMetadata:
    """Parse an ID3v2 tag starting at byte 0 of ``data``.

    Args:
        data: Raw bytes beginning with an ``ID3`` header.

    Returns:
        Extracted :class:`AudioMetadata` (empty if invalid or unsupported).
    """
    if len(data) < 10 or data[:3] != b"ID3":
        return AudioMetadata()
    version_major = data[3]
    if version_major not in (2, 3, 4):
        return AudioMetadata()
    flags = data[5]
    tag_size = decode_syncsafe_u32(data[6:10])
    tag_body = data[10 : 10 + tag_size]

    # Undo tag-level unsynchronization if flagged.
    if flags & 0x80:
        tag_body = tag_body.replace(b"\xff\x00", b"\xff")

    pos = 0
    # Skip optional extended header (v2.3 / v2.4).
    if version_major in (3, 4) and (flags & 0x40) and len(tag_body) >= 4:
        if version_major == 4:
            ext_size = decode_syncsafe_u32(tag_body[:4])
            pos += ext_size
        else:
            ext_size = struct.unpack(">I", tag_body[:4])[0]
            pos += 4 + ext_size

    title = ""
    subtitle = ""
    artist = ""
    album_artist = ""
    genre = ""
    best_art: tuple[int, bytes, str] | None = None

    while pos < len(tag_body):
        if tag_body[pos] == 0:
            break
        if version_major == 2:
            if pos + 6 > len(tag_body):
                break
            frame_id = tag_body[pos : pos + 3].decode("latin-1", errors="replace")
            frame_size = int.from_bytes(tag_body[pos + 3 : pos + 6], "big")
            header_len = 6
            frame_flags = 0
        else:
            if pos + 10 > len(tag_body):
                break
            frame_id = tag_body[pos : pos + 4].decode("latin-1", errors="replace")
            raw_size = tag_body[pos + 4 : pos + 8]
            frame_size = (
                decode_syncsafe_u32(raw_size)
                if version_major == 4
                else struct.unpack(">I", raw_size)[0]
            )
            frame_flags = struct.unpack(">H", tag_body[pos + 8 : pos + 10])[0]
            header_len = 10

        if frame_size <= 0 or pos + header_len + frame_size > len(tag_body):
            break
        payload = tag_body[pos + header_len : pos + header_len + frame_size]
        pos += header_len + frame_size

        # In ID3v2.4, handle per-frame data-length indicator & unsynchronization.
        if version_major == 4:
            if frame_flags & 0x0002:
                payload = payload.replace(b"\xff\x00", b"\xff")
            if frame_flags & 0x0001 and len(payload) >= 4:
                payload = payload[4:]

        if frame_id in ("TIT2", "TT2") and len(payload) >= 1 and not title:
            title = _decode_id3_text(payload[0], payload[1:])
        elif frame_id in ("TIT3", "TT3") and len(payload) >= 1 and not subtitle:
            subtitle = _decode_id3_text(payload[0], payload[1:])
        elif frame_id in ("TPE1", "TP1") and len(payload) >= 1 and not artist:
            artist = _decode_id3_text(payload[0], payload[1:])
        elif frame_id in ("TPE2", "TP2") and len(payload) >= 1 and not album_artist:
            album_artist = _decode_id3_text(payload[0], payload[1:])
        elif frame_id in ("TCON", "TCO") and len(payload) >= 1 and not genre:
            genre = clean_genre(_decode_id3_text(payload[0], payload[1:]))
        elif frame_id in ("APIC", "PIC"):
            parsed_art = _parse_id3_apic(payload, version_major=version_major)
            if parsed_art is not None and (
                best_art is None or (parsed_art[0] == 3 and best_art[0] != 3)
            ):
                best_art = parsed_art

    return AudioMetadata(
        title=title,
        subtitle=subtitle,
        artist=artist or album_artist,
        genre=genre,
        cover_art_bytes=best_art[1] if best_art is not None else None,
        cover_art_ext=best_art[2] if best_art is not None else "",
    )


def read_id3v1(path: pathlib.Path) -> AudioMetadata:
    """Read an ID3v1 128-byte trailer from the end of an MP3 file.

    Args:
        path: Path to an MP3 file.

    Returns:
        Extracted :class:`AudioMetadata` (empty if unreadable or no trailer).
    """
    try:
        file_size = path.stat().st_size
        if file_size < 128:
            return AudioMetadata()
        with path.open("rb") as f:
            f.seek(file_size - 128)
            tail = f.read(128)
    except OSError:
        return AudioMetadata()
    if len(tail) != 128 or tail[:3] != b"TAG":
        return AudioMetadata()
    title = clean_text(tail[3:33].decode("latin-1", errors="replace"))
    artist = clean_text(tail[33:63].decode("latin-1", errors="replace"))
    genre_idx = tail[127]
    genre = _ID3V1_GENRES[genre_idx] if 0 <= genre_idx < len(_ID3V1_GENRES) else ""
    return AudioMetadata(title=title, artist=artist, genre=genre)


__all__ = [
    "AudioMetadata",
    "clean_genre",
    "clean_text",
    "decode_syncsafe_u32",
    "detect_image_extension",
    "parse_id3v2_bytes",
    "read_id3v1",
]
