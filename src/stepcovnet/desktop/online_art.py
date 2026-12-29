"""Local artwork staging and ``.sm`` header rewriting for online desktop jobs."""

from __future__ import annotations

import base64
import binascii
import collections.abc
import importlib
import io
import os
import pathlib
import tempfile
import typing

from stepcovnet.desktop import sm as desktop_sm

ONLINE_MAX_ART_B64_CHARS: int = (8 * 1024 * 1024 // 3) * 4
_SAFE_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def decode_optional_b64(
    raw: typing.Any, *, max_chars: int = ONLINE_MAX_ART_B64_CHARS
) -> bytes | None:
    """Decode an optional base64 payload bounded by ``max_chars``."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    stripped = raw.strip()
    if len(stripped) > max_chars:
        return None
    try:
        return base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError):
        return None


def atomic_write_bytes_no_symlink(dest: pathlib.Path, data: bytes) -> None:
    """Atomically write ``data`` to ``dest``, rejecting pre-existing symlinks."""
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked file: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def safe_jacket_filename(raw_name: typing.Any) -> str:
    """Normalize a jacket filename from an online response to ``jacket<ext>``."""
    if isinstance(raw_name, str) and raw_name.strip():
        ext = pathlib.Path(raw_name.strip()).suffix.lower()
        if ext in _SAFE_IMAGE_EXTS:
            return f"jacket{ext}"
    return "jacket.png"


def _stage_b64_art(
    song_dir: pathlib.Path,
    raw_b64: typing.Any,
    filename: str,
    register_media: collections.abc.Callable[[str | pathlib.Path], str],
    *,
    max_chars: int,
) -> tuple[str, str]:
    data = decode_optional_b64(raw_b64, max_chars=max_chars)
    if not data:
        return ("", "")
    path = song_dir / filename
    atomic_write_bytes_no_symlink(path, data)
    return (filename, register_media(path))


def _render_fallback_jacket(
    song_dir: pathlib.Path,
    *,
    title: str,
    artist: str,
    bpm: float,
    audio_path: pathlib.Path,
) -> pathlib.Path | None:
    """Auto-render a local ``jacket.png`` when ``pack_art`` is available."""
    try:
        pack_art = importlib.import_module("stepcovnet.generator.pack_art")
    except ImportError:
        return None
    jacket_path = song_dir / str(pack_art.JACKET_FILENAME)
    buf = io.BytesIO()
    pack_art.render_jacket(title, artist=artist, bpm=bpm, audio_path=audio_path).save(
        buf, format="PNG", compress_level=1
    )
    atomic_write_bytes_no_symlink(jacket_path, buf.getvalue())
    return jacket_path


def stage_online_artwork(
    song_dir: pathlib.Path,
    completed: dict[str, typing.Any],
    *,
    title: str,
    artist: str,
    bpm: float,
    audio_path: pathlib.Path,
    register_media: collections.abc.Callable[[str | pathlib.Path], str],
    max_b64_chars: int = ONLINE_MAX_ART_B64_CHARS,
) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
    """Stage banner, background, and jacket (auto-rendering jacket fallback if omitted)."""
    banner = _stage_b64_art(
        song_dir,
        completed.get("banner_b64"),
        "banner.png",
        register_media,
        max_chars=max_b64_chars,
    )
    bg = _stage_b64_art(
        song_dir,
        completed.get("background_b64"),
        "background.png",
        register_media,
        max_chars=max_b64_chars,
    )
    raw_jacket_b64 = completed.get("jacket_b64")
    jacket = _stage_b64_art(
        song_dir,
        raw_jacket_b64,
        safe_jacket_filename(completed.get("jacket_filename")),
        register_media,
        max_chars=max_b64_chars,
    )
    if not jacket[0] and raw_jacket_b64 is None:
        fallback = _render_fallback_jacket(
            song_dir, title=title, artist=artist, bpm=bpm, audio_path=audio_path
        )
        if fallback is not None:
            jacket = (fallback.name, register_media(fallback))
    return (banner, bg, jacket)


def rewrite_sm_header_tags(
    sm_text: str,
    *,
    music_filename: str,
    title: str,
    artist: str,
    subtitle: str,
    banner_name: str = "",
    background_name: str = "",
    jacket_name: str = "",
) -> str:
    """Ensure exported ``.sm`` header tags match staged filenames and metadata."""
    updated = desktop_sm.upsert_sm_tag(sm_text, "MUSIC", music_filename)
    updated = desktop_sm.upsert_sm_tag(updated, "TITLE", title)
    if artist:
        updated = desktop_sm.upsert_sm_tag(updated, "ARTIST", artist)
    if subtitle:
        updated = desktop_sm.upsert_sm_tag(updated, "SUBTITLE", subtitle)
    if banner_name:
        updated = desktop_sm.upsert_sm_tag(updated, "BANNER", banner_name)
    if background_name:
        updated = desktop_sm.upsert_sm_tag(updated, "BACKGROUND", background_name)
    if jacket_name:
        updated = desktop_sm.upsert_sm_tag(updated, "JACKET", jacket_name)
    return updated


__all__ = [
    "ONLINE_MAX_ART_B64_CHARS",
    "atomic_write_bytes_no_symlink",
    "decode_optional_b64",
    "rewrite_sm_header_tags",
    "safe_jacket_filename",
    "stage_online_artwork",
]
