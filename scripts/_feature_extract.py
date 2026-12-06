"""Shared numpy/chart/audio I/O helpers for offline feature extraction scripts."""

from __future__ import annotations

import os
import pathlib
import tempfile
from collections.abc import Sequence

import numpy as np

from stepcovnet import _serde
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models

DEFAULT_AUDIO_EXTENSIONS: tuple[str, ...] = (".ogg", ".mp3", ".wav", ".flac", ".m4a")


def save_npy_atomic(array: np.ndarray, out_path: pathlib.Path) -> None:
    """Write ``array`` atomically to ``out_path`` in ``.npy`` format."""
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
    """Load one ``*.chart.json`` pack."""
    data = _serde.load_versioned_json(chart_path, prep_constants.SCHEMA_VERSION)
    return prep_models.ParsedSongPack.from_dict(data)


def find_sibling_audio(
    chart_path: pathlib.Path,
    audio_filename: str,
    music_filename: str = "",
    *,
    audio_extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
) -> pathlib.Path | None:
    """Locate sibling audio file for ``chart_path``."""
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
