"""Lightweight pure-Python StepMania header-tag, title, and local-media helpers."""

from __future__ import annotations

import collections.abc
import math
import ntpath
import pathlib
import re

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
_NOTES_SPLIT_RE = re.compile(r"^#NOTES:", re.MULTILINE | re.IGNORECASE)
UNSAFE_PATH_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def sanitize_sm_tag(value: str) -> str:
    """Clean a metadata string so it cannot break StepMania ``#TAG:VALUE;`` syntax."""
    return value.replace("\r", " ").replace("\n", " ").replace(";", ",").strip()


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


def extract_sm_header(raw_text: str) -> str:
    """Return the header portion of a simfile before the first ``#NOTES:`` block."""
    cleaned = raw_text.lstrip("\ufeff")
    parts = _NOTES_SPLIT_RE.split(cleaned, maxsplit=1)
    return parts[0]


def extract_sm_tag(text: str, tag: str) -> str:
    """Extract the first ``#<TAG>:...;`` value from simfile text."""
    pat = _TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(
            rf"^\ufeff?#{re.escape(tag)}:([^;]*);", re.MULTILINE | re.IGNORECASE
        )
        _TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def iter_bgchange_entries(
    raw: str,
) -> collections.abc.Iterator[tuple[float, list[str]]]:
    """Yield ``(beat, fields)`` for each valid ``#BGCHANGES`` entry after stripping ``//`` comments."""
    uncommented = "\n".join(line.split("//", 1)[0] for line in raw.splitlines())
    for chunk in uncommented.split(","):
        line = chunk.strip()
        if not line or "=" not in line:
            continue
        fields = [f.strip() for f in line.split("=")]
        try:
            beat = float(fields[0])
        except ValueError:
            continue
        if not math.isfinite(beat):
            continue
        yield beat, fields


def resolve_local_file(folder: pathlib.Path, rel_name: str) -> pathlib.Path | None:
    """Resolve a relative sibling file strictly inside ``folder`` (no traversal/symlink escape)."""
    cleaned = rel_name.strip().replace("\\", "/")
    if not cleaned or "\x00" in cleaned:
        return None
    if (
        cleaned.startswith("/")
        or bool(ntpath.splitdrive(cleaned)[0])
        or pathlib.PureWindowsPath(rel_name.strip()).is_absolute()
    ):
        return None
    posix = pathlib.PurePosixPath(cleaned)
    if ".." in posix.parts:
        return None
    rel_parts = [p for p in posix.parts if p not in ("", ".")]
    if not rel_parts:
        return None

    try:
        folder_resolved = folder.resolve()
        cand = folder.joinpath(*rel_parts)
        if cand.is_file() and cand.resolve().is_relative_to(folder_resolved):
            return cand

        # Case-insensitive segment walk inside folder (common in Windows packs).
        cur = folder
        for seg_idx, seg in enumerate(rel_parts):
            seg_low = seg.lower()
            is_leaf = seg_idx == len(rel_parts) - 1
            nxt: pathlib.Path | None = None
            for child in sorted(cur.iterdir(), key=lambda p: p.name):
                if child.name.lower() != seg_low:
                    continue
                if (is_leaf and child.is_file()) or (not is_leaf and child.is_dir()):
                    nxt = child
                    break
            if nxt is None:
                return None
            cur = nxt
        if cur.is_file() and cur.resolve().is_relative_to(folder_resolved):
            return cur
    except (OSError, RuntimeError, ValueError):
        return None
    return None


_ARTIST_COLLAB_SPLIT_RE = re.compile(
    r"(?:[,;]\s+|\s+(?:[&/\u00d7]\s+|(?:feat\.?|ft\.?|vs\.?)(?=\s|$)|\())",
    flags=re.IGNORECASE,
)


def strip_redundant_artist_prefix(title: str, artist: str) -> str:
    """Strip a leading ``'<artist> - '`` prefix from ``title`` when redundant.

    Matches either the full ``artist`` string or its leading primary artist
    before high-precision collaboration separators (``, ``, ``; ``, `` & ``,
    `` / ``, `` × ``, `` (``, `` feat.``, `` ft.``, `` vs.``). Requiring spaces
    around slashes/ampersands/keywords avoids splitting single-artist names like
    ``"AC/DC"``, ``"Steins;Gate"``, or ``"Dance-With-Me"``. Also requires
    whitespace on both sides of the dash separator (``-``, ``–``, or ``—``) so
    hyphenated titles like ``"Sub-Zero"`` are never corrupted, and matches with
    ``re.IGNORECASE`` so Unicode case-folding never mis-slices.
    """
    t_clean = (title or "").strip()
    a_clean = (artist or "").strip()
    if not t_clean or not a_clean:
        return t_clean
    candidates = [a_clean]
    primary = _ARTIST_COLLAB_SPLIT_RE.split(a_clean, maxsplit=1)[0].strip()
    if primary and primary.casefold() != a_clean.casefold():
        candidates.append(primary)
    for cand in candidates:
        m = re.match(
            rf"^{re.escape(cand)}\s+[-\u2013\u2014]\s+(.+)$",
            t_clean,
            flags=re.IGNORECASE,
        )
        if m is not None:
            return m.group(1).strip()
    return t_clean


__all__ = [
    "UNSAFE_PATH_CHARS_RE",
    "extract_sm_header",
    "extract_sm_tag",
    "iter_bgchange_entries",
    "resolve_local_file",
    "sanitize_sm_tag",
    "sanitize_song_folder_name",
    "strip_redundant_artist_prefix",
]
