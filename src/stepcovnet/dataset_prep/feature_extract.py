"""Shared numpy/chart/audio I/O helpers for offline feature extraction."""

from __future__ import annotations

import os
import pathlib
import tempfile
from collections.abc import Sequence

import numpy as np

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models

DEFAULT_AUDIO_EXTENSIONS: tuple[str, ...] = (".ogg", ".mp3", ".wav", ".flac", ".m4a")

__all__ = [
    "DEFAULT_AUDIO_EXTENSIONS",
    "find_sibling_audio",
    "load_parsed_chart_json",
    "parse_excluded_ids",
    "save_npy_atomic",
]


def save_npy_atomic(array: np.ndarray, out_path: pathlib.Path) -> None:
    """Write ``array`` atomically to ``out_path`` in ``.npy`` format.

    Args:
        array: NumPy array to persist.
        out_path: Destination ``.npy`` file path.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp.npy",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        np.save(tmp_path, array)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_parsed_chart_json(chart_path: pathlib.Path) -> prep_models.ParsedSongPack:
    """Load one ``*.chart.json`` pack.

    Args:
        chart_path: Path to a serialized versioned chart pack JSON file.

    Returns:
        Deserialized :class:`stepcovnet.dataset_prep.models.ParsedSongPack`.
    """
    data = _serde.load_versioned_json(chart_path, prep_constants.SCHEMA_VERSION)
    return prep_models.ParsedSongPack.from_dict(data)


def find_sibling_audio(
    chart_path: pathlib.Path,
    audio_filename: str,
    music_filename: str = "",
    *,
    audio_extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
) -> pathlib.Path | None:
    """Locate sibling audio file for ``chart_path``.

    Args:
        chart_path: Path to the ``*.chart.json`` file in the song folder.
        audio_filename: Preferred audio filename recorded in chart metadata.
        music_filename: Secondary music filename recorded in simfile headers.
        audio_extensions: Candidate extensions searched when explicit filenames
            do not match.

    Returns:
        Path to the first matching sibling audio file, or ``None`` if missing.
    """
    for name in (audio_filename, music_filename):
        if name:
            cand = chart_path.parent / pathlib.Path(name).name
            if cand.is_file():
                return cand
    stem = chart_path.name.removesuffix(".chart.json")
    for ext in audio_extensions:
        cand = chart_path.parent / f"{stem}{ext}"
        if cand.is_file():
            return cand
    for ext in audio_extensions:
        matches = sorted(chart_path.parent.glob(f"*{ext}"))
        if matches:
            return matches[0]
    return None


def parse_excluded_ids(raw_values: Sequence[str] | None) -> set[str]:
    """Parse space- and comma-separated normalized ID exclusions.

    Args:
        raw_values: Sequence of exclusion flag values or ``None``.

    Returns:
        Set of non-empty stripped identifier strings.
    """
    excluded: set[str] = set()
    for item in raw_values or []:
        for part in str(item).split(","):
            slug = part.strip()
            if slug:
                excluded.add(slug)
    return excluded
