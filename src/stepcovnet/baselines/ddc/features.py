"""Multi-scale 80-band log-mel PRE for DDC placement (`donahue2017ddc`)."""

from __future__ import annotations

import numpy as np
from numpy.lib import stride_tricks

from stepcovnet.baselines.ddc import constants
from stepcovnet.core import multiscale_logmel


def difficulty_one_hot(label: str) -> np.ndarray:
    """Return a length-5 one-hot vector for a standard DDR difficulty.

    Args:
        label: Lowercase difficulty name (``beginner`` … ``challenge``).

    Returns:
        Float32 vector of shape ``(N_DIFFICULTIES,)``.

    Raises:
        ValueError: If ``label`` is not a standard DDC difficulty.
    """
    key = str(label).strip().lower()
    try:
        index = constants.DIFFICULTY_LABELS.index(key)
    except ValueError as exc:
        raise ValueError(
            f"unsupported DDC difficulty {label!r}; "
            f"expected one of {constants.DIFFICULTY_LABELS}"
        ) from exc
    one_hot = np.zeros((constants.N_DIFFICULTIES,), dtype=np.float32)
    one_hot[index] = 1.0
    return one_hot


def difficulty_index(label: str) -> int:
    """Return the integer id for a standard DDR difficulty.

    Args:
        label: Lowercase difficulty name.

    Returns:
        Index into ``DIFFICULTY_LABELS``.

    Raises:
        ValueError: If ``label`` is not a standard DDC difficulty.
    """
    key = str(label).strip().lower()
    try:
        return constants.DIFFICULTY_LABELS.index(key)
    except ValueError as exc:
        raise ValueError(
            f"unsupported DDC difficulty {label!r}; "
            f"expected one of {constants.DIFFICULTY_LABELS}"
        ) from exc


load_mono_audio = multiscale_logmel.load_mono_audio
audio_to_ddc_logmel = multiscale_logmel.audio_to_ddc_logmel
zscore_bands = multiscale_logmel.zscore_bands


def context_windows(
    spec: np.ndarray,
    *,
    radius: int = constants.CONTEXT_RADIUS,
) -> np.ndarray:
    """Stack ±``radius`` frames around each time step.

    Args:
        spec: Array of shape ``(time, n_mels, n_channels)``.
        radius: Past/future frames to include (DDC uses 7 → 15-frame windows).

    Returns:
        Array of shape ``(time, 2*radius+1, n_mels, n_channels)``.

    Raises:
        ValueError: If ``radius`` is negative or ``spec`` is not rank 3.
    """
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if spec.ndim != 3:
        raise ValueError(f"spec must have rank 3, got shape {spec.shape}")
    window = radius * 2 + 1
    padded = np.pad(spec, ((radius, radius), (0, 0), (0, 0)), mode="constant")
    view = stride_tricks.sliding_window_view(padded, window, axis=0)
    return np.moveaxis(view, -1, 1).astype(np.float32, copy=False)


def context_windows_span(
    spec: np.ndarray,
    start: int,
    length: int,
    *,
    radius: int = constants.CONTEXT_RADIUS,
) -> np.ndarray:
    """Return ±``radius`` context windows for frames ``[start, start+length)``.

    Args:
        spec: Array of shape ``(time, n_mels, n_channels)``.
        start: Inclusive start frame.
        length: Number of frames to cover.
        radius: Past/future frames to include (DDC uses 7).

    Returns:
        Array of shape ``(length, 2*radius+1, n_mels, n_channels)``.

    Raises:
        ValueError: If ``start``/``length`` are out of range or ``radius`` is
            negative.
    """
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if spec.ndim != 3:
        raise ValueError(f"spec must have rank 3, got shape {spec.shape}")
    n_frames = int(spec.shape[0])
    if start < 0 or length < 1 or start + length > n_frames:
        raise ValueError(f"span [{start}, {start + length}) is outside [0, {n_frames})")
    window = radius * 2 + 1
    raw_start = start - radius
    raw_end = start + length + radius
    src_start = max(0, raw_start)
    src_end = min(n_frames, raw_end)
    region = spec[src_start:src_end]
    pad_left = src_start - raw_start
    pad_right = raw_end - src_end
    if pad_left or pad_right:
        region = np.pad(
            region,
            ((pad_left, pad_right), (0, 0), (0, 0)),
            mode="constant",
        )
    view = stride_tricks.sliding_window_view(region, window, axis=0)
    return np.moveaxis(view, -1, 1).astype(np.float32, copy=False)


feature_cache_path = multiscale_logmel.feature_cache_path
load_or_compute_ddc_logmel = multiscale_logmel.load_or_compute_ddc_logmel


def times_to_frame_target(
    times_sec: np.ndarray,
    n_frames: int,
    *,
    hop_sec: float = constants.HOP_SEC,
) -> np.ndarray:
    """Rasterize onset times onto the 10 ms DDC grid.

    Args:
        times_sec: Onset times in seconds.
        n_frames: Number of frames in the spectrogram.
        hop_sec: Frame hop in seconds.

    Returns:
        Float32 vector of shape ``(n_frames,)`` with 1.0 at onset frames.
    """
    target = np.zeros((n_frames,), dtype=np.float32)
    if n_frames <= 0:
        return target
    for time_sec in np.asarray(times_sec, dtype=np.float64).reshape(-1):
        frame_idx = int(round(float(time_sec) / hop_sec))
        if 0 <= frame_idx < n_frames:
            target[frame_idx] = 1.0
    return target
