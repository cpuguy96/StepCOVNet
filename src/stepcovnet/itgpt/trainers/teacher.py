"""Knowledge-distillation teacher probability loading and chart alignment."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

import numpy as np

from stepcovnet.slot48 import datasets as ddcl_datasets


def load_teacher_probs_bundle(
    path: str | pathlib.Path,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Load cached Stage-1 teacher probabilities from an ``.npz`` archive.

    Supports the compact ``save_val_probs_npz`` schema (``onset_probs`` of shape
    ``(total_beats, 48)`` plus ``n_beats`` / ``chart_offsets``) as well as
    3D padded ``(n_charts, max_beats, 48)`` teacher caches, keyed by
    ``(song_key, difficulty.lower(), meter)``.

    Args:
        path: Path to the cached teacher ``.npz`` file.

    Returns:
        Mapping from ``(song_key, difficulty.lower(), meter)`` to float16
        arrays of shape ``(n_beats, 48)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If required keys or shapes are invalid.
    """
    npz_path = pathlib.Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"kd_teacher_probs_path not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        probs_key = (
            "onset_probs"
            if "onset_probs" in data
            else ("probs" if "probs" in data else "")
        )
        if not probs_key:
            raise ValueError(
                f"Teacher bundle {npz_path} must contain 'onset_probs' or 'probs'"
            )
        for req_key in ("song_keys", "difficulties", "meters", "n_beats"):
            if req_key not in data:
                raise ValueError(
                    f"Teacher bundle {npz_path} is missing required key {req_key!r}"
                )
        probs_raw = data[probs_key]
        song_keys = data["song_keys"]
        difficulties = data["difficulties"]
        meters = data["meters"]
        n_beats_arr = np.asarray(data["n_beats"], dtype=np.int64)
        n_charts = int(n_beats_arr.shape[0])
        bundle: dict[tuple[str, str, int], np.ndarray] = {}
        if probs_raw.ndim == 2:
            if "chart_offsets" in data:
                offsets = np.asarray(data["chart_offsets"], dtype=np.int64)
            else:
                offsets = np.zeros(n_charts + 1, dtype=np.int64)
                np.cumsum(n_beats_arr, out=offsets[1:])
            for idx in range(n_charts):
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                bundle[key] = np.asarray(probs_raw[start:end], dtype=np.float16)
        elif probs_raw.ndim == 3:
            for idx in range(n_charts):
                n_b = int(n_beats_arr[idx])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                bundle[key] = np.asarray(probs_raw[idx, :n_b], dtype=np.float16)
        else:
            raise ValueError(
                f"Expected 2D or 3D teacher probabilities in {npz_path}, "
                f"got shape {probs_raw.shape}"
            )
    return bundle


def align_teacher_probs_to_charts(
    charts: Sequence[ddcl_datasets.DdclChart],
    bundle: Mapping[tuple[str, str, int], np.ndarray],
) -> tuple[list[np.ndarray | None], int]:
    """Align cached teacher probabilities with ``charts`` by ``(song_key, diff, meter)``."""
    aligned: list[np.ndarray | None] = []
    matched = 0
    for chart in charts:
        key = (
            str(chart.song_key),
            str(chart.difficulty).strip().lower(),
            int(chart.meter),
        )
        t_arr = bundle.get(key)
        if t_arr is not None:
            matched += 1
        aligned.append(t_arr)
    return aligned, matched


__all__ = [
    "align_teacher_probs_to_charts",
    "load_teacher_probs_bundle",
]
