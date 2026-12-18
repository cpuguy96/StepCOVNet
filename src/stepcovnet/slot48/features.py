"""Beat-aligned audio windows for DDCL placement (`omalley2025ddcl`).

``resample_beat_audio`` follows ``make_onset_feature_context_range`` in
https://github.com/miguelomalley/DDCL/blob/5b1375c642bb708b3c66baf5d880fbf865b85097/util.py
(32 frames linearly spaced between beat start/end on the 10 ms grid).
The underlying 80-band 3-scale log-mel is DDC PRE (`donahue2017ddc`) from
``stepcovnet.baselines.ddc.features``.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence

import numpy as np

from stepcovnet.core import multiscale_logmel
from stepcovnet.slot48 import constants


def resample_beat_audio(
    spec: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    n_frames: int = constants.N_FRAMES_PER_BEAT,
    frame_rate: int = constants.FRAME_RATE,
) -> np.ndarray:
    """Sample ``n_frames`` log-mel frames inside ``[start_sec, end_sec)``.

    DDCL converts seconds to 10 ms indices with ``int(time * 100)`` and
    ``np.linspace(..., endpoint=False)``. Out-of-range frames are filled with
    ``log(1e-16)``.

    Args:
        spec: Z-scored or raw log-mel, shape ``(time, n_mels, n_channels)``.
        start_sec: Beat start in seconds.
        end_sec: Beat end in seconds (exclusive).
        n_frames: Frames per beat (paper: 32).
        frame_rate: Mel hop rate (DDC: 100 Hz).

    Returns:
        Array of shape ``(n_frames, n_mels, n_channels)``.

    Raises:
        ValueError: If ``spec`` is not rank-3 or ``n_frames`` is not positive.
    """
    if spec.ndim != 3:
        raise ValueError(f"spec must have rank 3, got shape {spec.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    n_mel_frames = spec.shape[0]
    start_idx = int(float(start_sec) * frame_rate)
    end_idx = int(float(end_sec) * frame_rate)
    if end_idx <= start_idx:
        end_idx = start_idx + 1
    frame_idxs = np.linspace(
        start_idx,
        end_idx,
        num=n_frames,
        endpoint=False,
    ).astype(int)
    fill = np.full(spec.shape[1:], np.log(multiscale_logmel.LOG_EPS), dtype=spec.dtype)
    out = np.empty((n_frames,) + spec.shape[1:], dtype=spec.dtype)
    for row, frame_idx in enumerate(frame_idxs):
        if 0 <= frame_idx < n_mel_frames:
            out[row] = spec[frame_idx]
        else:
            out[row] = fill
    return out


def beats_to_audio_tensor(
    spec: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_frames: int = constants.N_FRAMES_PER_BEAT,
) -> np.ndarray:
    """Stack per-beat audio tensors for ``n_beats = len(beat_times) - 1``.

    Args:
        spec: Log-mel ``(time, n_mels, n_channels)``.
        beat_times: Start times for beats ``0..n_beats`` (length ``n_beats+1``).
        n_frames: Frames per beat.

    Returns:
        Float32 array ``(n_beats, n_frames, n_mels, n_channels)``.

    Raises:
        ValueError: If ``beat_times`` has fewer than two entries.
    """
    if spec.ndim != 3:
        raise ValueError(f"spec must have rank 3, got shape {spec.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    times = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if times.size < 2:
        raise ValueError("beat_times must include an exclusive end time")
    n_beats = times.size - 1
    n_mel_frames = int(spec.shape[0])
    fill_val = np.asarray(np.log(multiscale_logmel.LOG_EPS), dtype=spec.dtype).astype(
        np.float32
    )
    if n_mel_frames == 0:
        return np.full((n_beats, n_frames) + spec.shape[1:], fill_val, dtype=np.float32)

    starts = (times[:-1] * float(constants.FRAME_RATE)).astype(np.int64)
    ends = np.maximum(
        (times[1:] * float(constants.FRAME_RATE)).astype(np.int64), starts + 1
    )
    steps = (ends - starts).astype(np.float64) / float(n_frames)
    frame_idxs = (
        starts[:, None]
        + np.arange(n_frames, dtype=np.float64)[None, :] * steps[:, None]
    ).astype(int)
    valid = (frame_idxs >= 0) & (frame_idxs < n_mel_frames)
    clipped = np.clip(frame_idxs, 0, n_mel_frames - 1)
    out = spec[clipped].astype(np.float32, copy=True)
    if not bool(valid.all()):
        out[~valid] = fill_val
    return out


def zscore_beats(beat_audio: np.ndarray) -> np.ndarray:
    """Z-score over the beat axis, matching DDCL ``models.py`` onset generator.

    Args:
        beat_audio: Shape ``(n_beats, n_frames, n_mels, n_channels)``.

    Returns:
        Normalized copy.

    Raises:
        ValueError: If ``beat_audio`` is not rank-4.
    """
    if beat_audio.ndim != 4:
        raise ValueError(f"beat_audio must have rank 4, got shape {beat_audio.shape}")
    mean = np.mean(beat_audio, axis=0, keepdims=True)
    std = np.std(beat_audio, axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    return ((beat_audio - mean) / std).astype(np.float32)


def causal_windows(
    values: np.ndarray,
    memlen: int,
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Length-``memlen+1`` windows per beat.

    Port of ``windowize`` in DDCL ``util.py``: pad ``memlen`` frames with the
    array minimum (``front_set='min'``). Forward pads the start; reverse pads
    the end.

    Args:
        values: Sequence ``(n_beats, ...)``.
        memlen: Past (or future) beats besides the current one.
        reverse: If True, pad at the end (DDCL ``go_backwards=True``).

    Returns:
        Array ``(n_beats, memlen+1, ...)``.

    Raises:
        ValueError: If ``memlen`` is negative or ``values`` is empty.
    """
    if memlen < 0:
        raise ValueError(f"memlen must be >= 0, got {memlen}")
    if values.shape[0] < 1:
        raise ValueError("values must contain at least one beat")
    pad_shape = (memlen,) + values.shape[1:]
    pad = np.full(pad_shape, np.min(values), dtype=values.dtype)
    n_beats = values.shape[0]
    if reverse:
        padded = np.concatenate([values, pad], axis=0)
    else:
        padded = np.concatenate([pad, values], axis=0)
    windows = np.stack(
        [padded[index : index + memlen + 1] for index in range(n_beats)],
        axis=0,
    )
    return windows


def window_at_beat(
    values: np.ndarray,
    memlen: int,
    beat_idx: int,
    *,
    reverse: bool = False,
    pad_value: float | None = None,
) -> np.ndarray:
    """Return ``causal_windows(...)[beat_idx]`` without allocating all beats.

    Full-split Dataset A cannot keep ``(n_beats, memlen+1, 32, 80, 3)`` for
    every chart in RAM (WSL OOM at ~14 GiB RSS). Training samples one beat
    at a time; eval chunks ``PREDICT_BEAT_BATCH`` beats.

    Args:
        values: Sequence ``(n_beats, ...)``.
        memlen: Past (or future) beats besides the current one.
        beat_idx: Integer beat to window.
        reverse: If True, pad at the end (DDCL ``go_backwards=True``).
        pad_value: Optional constant pad value; defaults to ``np.min(values)``.

    Returns:
        Array ``(memlen+1, ...)``.

    Raises:
        ValueError: If ``memlen`` is negative, ``values`` is empty, or
            ``beat_idx`` is out of range.
    """
    if memlen < 0:
        raise ValueError(f"memlen must be >= 0, got {memlen}")
    n_beats = int(values.shape[0])
    if n_beats < 1:
        raise ValueError("values must contain at least one beat")
    if beat_idx < 0 or beat_idx >= n_beats:
        raise ValueError(f"beat_idx {beat_idx} out of range for {n_beats} beats")
    context = memlen + 1
    fill = np.min(values) if pad_value is None else pad_value
    out = np.empty((context,) + values.shape[1:], dtype=values.dtype)
    if reverse:
        for offset in range(context):
            src = beat_idx + offset
            if src < n_beats:
                out[offset] = values[src]
            else:
                out[offset] = fill
    else:
        for offset in range(context):
            src = beat_idx - memlen + offset
            if src < 0:
                out[offset] = fill
            else:
                out[offset] = values[src]
    return out


def validate_mert_features(
    audio_path: str | pathlib.Path,
    *,
    cache_suffix: str = constants.MERT_CACHE_SUFFIX,
) -> tuple[int, ...]:
    """Validate that a cached MERT ``.npy`` file exists and is 2D/3D via header.

    Uses ``mmap_mode="r"`` so large multi-song splits validate in milliseconds
    without reading feature arrays into RAM.

    Args:
        audio_path: Path to the song audio file; resolves sibling cache file.
        cache_suffix: Sibling filename suffix (default ``.mert.npy``).

    Returns:
        Shape tuple of the cached MERT array.

    Raises:
        FileNotFoundError: If the sibling MERT cache file does not exist.
        ValueError: If the cached array is neither rank-2 nor rank-3.
    """
    mert_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not mert_path.is_file():
        raise FileNotFoundError(f"missing cached MERT features: {mert_path}")
    raw = np.load(mert_path, mmap_mode="r")
    if raw.ndim not in (2, 3):
        raise ValueError(
            f"expected 2D or 3D MERT array in {mert_path}, got {raw.shape}"
        )
    return tuple(int(dim) for dim in raw.shape)


def is_windows_drvfs_path(path: str | pathlib.Path) -> bool:
    """Return True on POSIX/WSL when ``path`` sits on a Windows DrvFs/9P mount.

    Windows DrvFs mounts under ``/mnt/<drive>/`` exhibit ~10x higher latency on
    random ``mmap_mode="r"`` page faults than sequential ``np.load``.
    """
    if os.name != "posix":
        return False
    raw = str(path)
    candidates = [raw]
    with_resolved = str(pathlib.Path(raw).resolve(strict=False))
    if with_resolved != raw:
        candidates.append(with_resolved)
    for cand in candidates:
        parts = pathlib.PurePosixPath(cand).parts
        if (
            len(parts) >= 3
            and parts[0] == "/"
            and parts[1] == "mnt"
            and len(parts[2]) == 1
            and parts[2].isalpha()
        ):
            return True
    return False


def load_mert_features(
    audio_path: str | pathlib.Path,
    *,
    cache_suffix: str = constants.MERT_CACHE_SUFFIX,
    mmap: bool = False,
    preserve_fp16: bool = False,
) -> np.ndarray:
    """Load precomputed 100 Hz MERT embeddings beside ``audio_path``.

    Supports both 2D ``(time, feature_dim)`` arrays (returned as float32 unless
    ``preserve_fp16=True``) and 3D stacked multi-layer ``(time, n_layers,
    feature_dim)`` arrays (preserving float16 when cached in fp16 to bound RAM
    usage).

    Args:
        audio_path: Path to the song audio file; resolves sibling cache file.
        cache_suffix: Sibling filename suffix (default ``.mert.npy``).
        mmap: If True, open read-only memory-mapped array when dtype already
            matches the target dtype (automatically disabled on WSL ``/mnt/*``
            9P mounts where sequential ``np.load`` is much faster than random
            mmap page faults).
        preserve_fp16: If True and the cached array is already ``float16``,
            keep ``float16`` for 2D arrays too so callers avoid redundant
            ``fp16 -> fp32 -> fp16`` copies and can keep ``mmap`` zero-copy.

    Returns:
        Array of shape ``(time, feature_dim)`` or
        ``(time, n_layers, feature_dim)``.

    Raises:
        FileNotFoundError: If the sibling MERT cache file does not exist.
        ValueError: If the loaded array is neither rank-2 nor rank-3.
    """
    mert_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not mert_path.is_file():
        raise FileNotFoundError(f"missing cached MERT features: {mert_path}")
    use_mmap = bool(mmap and not is_windows_drvfs_path(mert_path))
    raw = np.load(mert_path, mmap_mode="r" if use_mmap else None)
    if raw.ndim not in (2, 3):
        raise ValueError(
            f"expected 2D or 3D MERT array in {mert_path}, got {raw.shape}"
        )
    target_dtype = (
        np.float16
        if (raw.dtype == np.float16 and (raw.ndim == 3 or preserve_fp16))
        else np.float32
    )
    if use_mmap and raw.dtype == target_dtype:
        return raw
    return np.asarray(raw, dtype=target_dtype)


def resample_beat_mert(
    mert: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
    frame_rate: int = constants.FRAME_RATE,
) -> np.ndarray:
    """Sample ``n_frames`` MERT embeddings inside ``[start_sec, end_sec)``.

    Args:
        mert: Precomputed 100 Hz MERT embeddings ``(time, feature_dim)`` or
            ``(time, n_layers, feature_dim)``.
        start_sec: Beat start in seconds.
        end_sec: Beat end in seconds (exclusive).
        n_frames: Sub-beat frames to sample (default 16).
        frame_rate: MERT frame rate in Hz (100 Hz).

    Returns:
        Array of shape ``(n_frames, *mert.shape[1:])`` preserving ``mert.dtype``
        with zero padding outside the song bounds.

    Raises:
        ValueError: If ``mert`` is not rank-2/rank-3 or ``n_frames`` is not positive.
    """
    if mert.ndim not in (2, 3):
        raise ValueError(f"mert must have rank 2 or 3, got shape {mert.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    n_mert_frames = mert.shape[0]
    start_idx = int(float(start_sec) * frame_rate)
    end_idx = int(float(end_sec) * frame_rate)
    if end_idx <= start_idx:
        end_idx = start_idx + 1
    frame_idxs = np.linspace(
        start_idx,
        end_idx,
        num=n_frames,
        endpoint=False,
    ).astype(int)
    out_dtype = mert.dtype if mert.dtype in (np.float16, np.float32) else np.float32
    out = np.zeros((n_frames,) + mert.shape[1:], dtype=out_dtype)
    for row, frame_idx in enumerate(frame_idxs):
        if 0 <= frame_idx < n_mert_frames:
            out[row] = mert[frame_idx]
    return out


def beats_to_mert_tensor(
    mert: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
) -> np.ndarray:
    """Stack per-beat MERT tensors for ``n_beats = len(beat_times) - 1``.

    Uses vectorized frame indexing identical to :func:`resample_beat_mert` to
    avoid per-beat Python loop overhead.

    Args:
        mert: Precomputed 100 Hz MERT embeddings ``(time, feature_dim)`` or
            ``(time, n_layers, feature_dim)``.
        beat_times: Start times for beats ``0..n_beats`` (length ``n_beats+1``).
        n_frames: Sub-beat frames per beat.

    Returns:
        Array ``(n_beats, n_frames, *mert.shape[1:])`` preserving fp16/fp32 dtype.

    Raises:
        ValueError: If ``mert`` is not rank-2/rank-3, ``n_frames < 1``, or
            ``beat_times`` has fewer than two entries.
    """
    if mert.ndim not in (2, 3):
        raise ValueError(f"mert must have rank 2 or 3, got shape {mert.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    times = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if times.size < 2:
        raise ValueError("beat_times must include an exclusive end time")
    n_beats = times.size - 1
    out_dtype = np.dtype(
        mert.dtype if mert.dtype in (np.float16, np.float32) else np.float32
    )
    n_mert_frames = int(mert.shape[0])
    if n_mert_frames == 0:
        return np.zeros((n_beats, n_frames) + mert.shape[1:], dtype=out_dtype)

    starts = (times[:-1] * float(constants.FRAME_RATE)).astype(np.int64)
    ends = np.maximum(
        (times[1:] * float(constants.FRAME_RATE)).astype(np.int64), starts + 1
    )
    steps = np.arange(n_frames, dtype=np.float64)[None, :] / float(n_frames)
    frame_idxs = (starts[:, None] + (ends - starts)[:, None] * steps).astype(np.int64)
    valid = (frame_idxs >= 0) & (frame_idxs < n_mert_frames)
    clipped = np.clip(frame_idxs, 0, n_mert_frames - 1)
    out = np.asarray(mert[clipped], dtype=out_dtype)
    if not bool(valid.all()):
        valid_mask = valid.reshape((n_beats, n_frames) + (1,) * (mert.ndim - 1))
        out = np.where(valid_mask, out, out_dtype.type(0))
    return out


def validate_multi_ssl_features(
    audio_path: str | pathlib.Path,
    suffixes: Sequence[str],
) -> tuple[tuple[int, ...], ...]:
    """Validate 2+ cached SSL ``.npy`` files beside ``audio_path`` via headers.

    Args:
        audio_path: Path to the song audio file.
        suffixes: Non-empty sibling SSL cache suffixes to validate.

    Returns:
        Tuple of validated array shapes aligned with ``suffixes``.

    Raises:
        ValueError: If ``suffixes`` is empty, contains blank entries, or any
            shape is invalid.
        FileNotFoundError: If any sibling cache file is missing.
    """
    if not suffixes:
        raise ValueError("suffixes must be non-empty")
    for sfx in suffixes:
        if not str(sfx).strip():
            raise ValueError("all SSL cache suffixes must be non-empty")
    return tuple(
        validate_mert_features(audio_path, cache_suffix=sfx) for sfx in suffixes
    )


def load_multi_ssl_features(
    audio_path: str | pathlib.Path,
    suffixes: Sequence[str],
    *,
    mmap: bool = False,
    preserve_fp16: bool = False,
) -> tuple[np.ndarray, ...]:
    """Load 2+ 100 Hz SSL arrays beside ``audio_path``.

    Args:
        audio_path: Path to the song audio file.
        suffixes: Non-empty sibling SSL cache suffixes to load.
        mmap: Forwarded to :func:`load_mert_features`.
        preserve_fp16: Forwarded to :func:`load_mert_features`.

    Returns:
        Tuple of loaded SSL arrays aligned with ``suffixes``.

    Raises:
        ValueError: If ``suffixes`` is empty or contains blank entries.
        FileNotFoundError: If any sibling cache file is missing.
    """
    if not suffixes:
        raise ValueError("suffixes must be non-empty")
    for sfx in suffixes:
        if not str(sfx).strip():
            raise ValueError("all SSL cache suffixes must be non-empty")
    return tuple(
        load_mert_features(
            audio_path, cache_suffix=sfx, mmap=mmap, preserve_fp16=preserve_fp16
        )
        for sfx in suffixes
    )


def validate_dual_ssl_features(
    audio_path: str | pathlib.Path,
    *,
    primary_cache_suffix: str = constants.MERT_CACHE_SUFFIX,
    secondary_cache_suffix: str,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate primary and secondary cached SSL ``.npy`` files via headers.

    Args:
        audio_path: Path to the song audio file.
        primary_cache_suffix: Sibling suffix for primary SSL (e.g. MERT).
        secondary_cache_suffix: Sibling suffix for secondary SSL (e.g. MuQ).

    Returns:
        Tuple ``(primary_shape, secondary_shape)``.

    Raises:
        ValueError: If ``secondary_cache_suffix`` is empty or shapes are invalid.
        FileNotFoundError: If either sibling cache file is missing.
    """
    if not str(secondary_cache_suffix).strip():
        raise ValueError("secondary_cache_suffix must be non-empty")
    return (
        validate_mert_features(audio_path, cache_suffix=primary_cache_suffix),
        validate_mert_features(audio_path, cache_suffix=secondary_cache_suffix),
    )


def load_dual_ssl_features(
    audio_path: str | pathlib.Path,
    *,
    primary_cache_suffix: str = constants.MERT_CACHE_SUFFIX,
    secondary_cache_suffix: str,
    mmap: bool = False,
    preserve_fp16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load paired 100 Hz primary and secondary SSL arrays beside ``audio_path``.

    Args:
        audio_path: Path to the song audio file.
        primary_cache_suffix: Sibling suffix for primary SSL features.
        secondary_cache_suffix: Sibling suffix for secondary SSL features.
        mmap: Forwarded to :func:`load_mert_features`.
        preserve_fp16: Forwarded to :func:`load_mert_features`.

    Returns:
        Tuple ``(primary_ssl, secondary_ssl)``.
    """
    if not str(secondary_cache_suffix).strip():
        raise ValueError("secondary_cache_suffix must be non-empty")
    return (
        load_mert_features(
            audio_path,
            cache_suffix=primary_cache_suffix,
            mmap=mmap,
            preserve_fp16=preserve_fp16,
        ),
        load_mert_features(
            audio_path,
            cache_suffix=secondary_cache_suffix,
            mmap=mmap,
            preserve_fp16=preserve_fp16,
        ),
    )


def fuse_beat_ssl_tensors(
    primary: np.ndarray,
    secondary: np.ndarray,
    *,
    tertiary: np.ndarray | None = None,
    dtype: np.dtype | type | None = None,
    preserve_primary_layers: bool = False,
) -> np.ndarray:
    """Early-fuse beat-aligned primary, secondary, and optional tertiary SSL tensors.

    When ``preserve_primary_layers=False`` (default) and one tensor carries a
    stacked-layer axis ``(n_beats, n_frames, L, D)`` while another is 3D
    ``(n_beats, n_frames, D)`` (or has a different layer count), reduces the
    layer axis by mean before concatenation so all streams remain aligned at
    ``(n_beats, n_frames, D_prim + D_sec[ + D_tert])``.

    When ``preserve_primary_layers=True`` and ``primary`` is 4D
    ``(n_beats, n_frames, L, D1)`` while any extra stream is 3D (or mismatched
    4D), flattens ``primary`` to ``(n_beats, n_frames, L * D1)`` and
    concatenates along the feature axis without broadcasting 3D streams.

    Args:
        primary: Beat-aligned primary SSL tensor ``(n_beats, n_frames[, L], D1)``.
        secondary: Beat-aligned secondary SSL tensor ``(n_beats, n_frames[, L], D2)``.
        tertiary: Optional beat-aligned tertiary SSL tensor
            ``(n_beats, n_frames[, L], D3)``.
        dtype: Optional output NumPy dtype (defaults to ``primary.dtype``).
        preserve_primary_layers: If True and ``primary`` is 4D while an extra
            stream is 3D (or mismatched 4D), pack ``primary`` layers into
            ``L * D1`` channels rather than mean-pooling them.

    Returns:
        Concatenated array along the feature axis.

    Raises:
        ValueError: If ranks are not 3/4 or ``(n_beats, n_frames)`` differ.
    """
    streams: list[np.ndarray] = [primary, secondary]
    if tertiary is not None:
        streams.append(tertiary)
    labels = ("primary", "secondary", "tertiary")
    for label, arr in zip(labels, streams, strict=False):
        if arr.ndim not in (3, 4):
            raise ValueError(f"{label} must have rank 3 or 4, got shape {arr.shape}")
        if arr.shape[:2] != primary.shape[:2]:
            raise ValueError(
                f"Mismatched beat/frame shapes for SSL fusion ({label}): "
                f"{primary.shape[:2]} != {arr.shape[:2]}"
            )
    prim = streams[0]
    rest = streams[1:]
    all_same_4d = prim.ndim == 4 and all(
        arr.ndim == 4 and arr.shape[2] == prim.shape[2] for arr in rest
    )
    if not all_same_4d:
        if preserve_primary_layers and prim.ndim == 4:
            prim = prim.reshape(
                int(prim.shape[0]),
                int(prim.shape[1]),
                int(prim.shape[2]) * int(prim.shape[3]),
            )
        elif prim.ndim == 4:
            prim = prim.mean(axis=2, dtype=np.float32)
        rest = [
            arr.mean(axis=2, dtype=np.float32) if arr.ndim == 4 else arr for arr in rest
        ]
    aligned = [prim, *rest]
    out_dtype = np.dtype(primary.dtype if dtype is None else dtype)
    total_dim = sum(int(arr.shape[-1]) for arr in aligned)
    out = np.empty((*prim.shape[:-1], total_dim), dtype=out_dtype)
    offset = 0
    for arr in aligned:
        width = int(arr.shape[-1])
        out[..., offset : offset + width] = arr
        offset += width
    return out


def beats_to_multi_ssl_tensor(
    streams: Sequence[np.ndarray],
    beat_times: np.ndarray,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
    out_dtype: np.dtype | type | None = None,
    preserve_primary_layers: bool = False,
) -> np.ndarray:
    """Beat-align and early-fuse 2 or 3 100 Hz SSL arrays directly into one buffer.

    Computes the beat-frame index grid once, pre-reduces mismatched 3D layer
    axes before gathering, and writes each stream directly into the fused
    output slice in ``out_dtype`` (zero intermediate beat tensors and zero
    ``fp16 -> fp32 -> fp16`` roundtrips when inputs are already ``float16``).

    Args:
        streams: Sequence of 2 or 3 100 Hz SSL arrays ``(T_i[, L], D_i)``.
        beat_times: Beat start times plus exclusive end ``(n_beats + 1,)``.
        n_frames: Sub-beat frames per beat (e.g. ``24`` or ``48``).
        out_dtype: Optional output dtype (defaults to primary beat tensor dtype).
        preserve_primary_layers: Forwarded to :func:`fuse_beat_ssl_tensors`.

    Returns:
        Fused beat-aligned tensor along the feature axis.

    Raises:
        ValueError: If ``len(streams)`` is not 2 or 3, ``n_frames < 1``,
            ``beat_times`` has fewer than two entries, or any stream rank is
            not 2 or 3.
    """
    if len(streams) not in (2, 3):
        raise ValueError(f"Expected 2 or 3 SSL streams, got {len(streams)}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    for arr in streams:
        if arr.ndim not in (2, 3):
            raise ValueError(f"mert must have rank 2 or 3, got shape {arr.shape}")
    times = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if times.size < 2:
        raise ValueError("beat_times must include an exclusive end time")

    n_beats = times.size - 1
    prim0 = streams[0]
    default_dtype = np.dtype(
        prim0.dtype if prim0.dtype in (np.float16, np.float32) else np.float32
    )
    eff_dtype = np.dtype(default_dtype if out_dtype is None else out_dtype)

    all_same_3d = prim0.ndim == 3 and all(
        arr.ndim == 3 and arr.shape[1] == prim0.shape[1] for arr in streams[1:]
    )

    starts = (times[:-1] * float(constants.FRAME_RATE)).astype(np.int64)
    ends = np.maximum(
        (times[1:] * float(constants.FRAME_RATE)).astype(np.int64), starts + 1
    )
    steps = np.arange(n_frames, dtype=np.float64)[None, :] / float(n_frames)
    frame_idxs = (starts[:, None] + (ends - starts)[:, None] * steps).astype(np.int64)

    prepared: list[np.ndarray] = []
    for idx, arr in enumerate(streams):
        if all_same_3d:
            prepared.append(arr)
        elif idx == 0 and preserve_primary_layers and arr.ndim == 3:
            prepared.append(
                arr.reshape(int(arr.shape[0]), int(arr.shape[1]) * int(arr.shape[2]))
            )
        elif arr.ndim == 3:
            prepared.append(arr.mean(axis=1, dtype=np.float32))
        else:
            prepared.append(arr)

    total_dim = sum(int(arr.shape[-1]) for arr in prepared)
    out_shape: tuple[int, ...] = (
        (n_beats, n_frames, int(prim0.shape[1]), total_dim)
        if all_same_3d
        else (n_beats, n_frames, total_dim)
    )
    out = np.empty(out_shape, dtype=eff_dtype)
    out_flat = out.reshape(n_beats * n_frames, *out_shape[2:])
    flat_frame_idxs = frame_idxs.reshape(-1)
    offset = 0
    chunk = 1024
    for arr in prepared:
        width = int(arr.shape[-1])
        dest_flat = out_flat[..., offset : offset + width]
        n_mert_frames = int(arr.shape[0])
        if n_mert_frames == 0:
            dest_flat.fill(0)
        else:
            valid = (flat_frame_idxs >= 0) & (flat_frame_idxs < n_mert_frames)
            clipped = np.clip(flat_frame_idxs, 0, n_mert_frames - 1)
            # Materialize the contiguous [lo:hi+1] slice once for memmaps so
            # Linux performs linear readahead instead of scattered page faults
            # across every chunked fancy-index pass.
            if isinstance(arr, np.memmap) and clipped.size > 0:
                lo = int(clipped.min())
                hi = int(clipped.max())
                src_arr: np.ndarray = np.ascontiguousarray(arr[lo : hi + 1])
                gather_idxs = clipped - lo
            else:
                src_arr = arr
                gather_idxs = clipped
            for s_i in range(0, gather_idxs.size, chunk):
                e_i = min(gather_idxs.size, s_i + chunk)
                np.copyto(
                    dest_flat[s_i:e_i],
                    src_arr[gather_idxs[s_i:e_i]],
                    casting="unsafe",
                )
            if not bool(valid.all()):
                dest_flat[~valid] = 0
        offset += width
    return out


def beats_to_dual_ssl_tensor(
    primary: np.ndarray,
    secondary: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
    out_dtype: np.dtype | type | None = None,
    preserve_primary_layers: bool = False,
) -> np.ndarray:
    """Beat-align and early-fuse paired 100 Hz primary + secondary SSL arrays.

    Args:
        primary: 100 Hz primary SSL embeddings ``(T_p[, L], D1)``.
        secondary: 100 Hz secondary SSL embeddings ``(T_s[, L], D2)``.
        beat_times: Beat start times plus exclusive end ``(n_beats + 1,)``.
        n_frames: Sub-beat frames per beat (e.g. ``24`` or ``48``).
        out_dtype: Optional output dtype (defaults to primary beat tensor dtype).
        preserve_primary_layers: Forwarded to :func:`fuse_beat_ssl_tensors`.

    Returns:
        Fused beat-aligned tensor ``(n_beats, n_frames[, L], D1 + D2)`` or
        packed ``(n_beats, n_frames, L * D1 + D2)``.
    """
    return beats_to_multi_ssl_tensor(
        (primary, secondary),
        beat_times,
        n_frames=n_frames,
        out_dtype=out_dtype,
        preserve_primary_layers=preserve_primary_layers,
    )


def load_beat_this_activations(
    audio_path: str | pathlib.Path,
    *,
    cache_suffix: str = constants.BEAT_THIS_ACT_CACHE_SUFFIX,
) -> np.ndarray:
    """Load precomputed 50 Hz Beat This! activations beside ``audio_path``.

    Args:
        audio_path: Path to the song audio file; resolves sibling cache file.
        cache_suffix: Sibling filename suffix (default ``.beat_this_act.npy``).

    Returns:
        Float32 array of shape ``(time_50hz, 2)``.

    Raises:
        FileNotFoundError: If the sibling activation cache file is missing.
        ValueError: If the loaded array does not have shape ``(time, 2)``.
    """
    act_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not act_path.is_file():
        raise FileNotFoundError(f"missing cached Beat This! activations: {act_path}")
    raw = np.load(act_path)
    if raw.ndim != 2 or raw.shape[1] != constants.BEAT_THIS_ACT_DIM:
        raise ValueError(
            "expected 2D array with "
            f"{constants.BEAT_THIS_ACT_DIM} channels in {act_path}, got {raw.shape}"
        )
    return np.asarray(raw, dtype=np.float32)


def resample_beat_activations(
    activations: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
    frame_rate: int = constants.BEAT_THIS_ACT_FRAME_RATE,
) -> np.ndarray:
    """Linearly interpolate ``n_frames`` activation frames across ``[start_sec, end_sec)``.

    Args:
        activations: Precomputed activations of shape ``(time, channels)``.
        start_sec: Beat start time in seconds.
        end_sec: Beat end time in seconds (exclusive).
        n_frames: Number of sub-beat frames to sample.
        frame_rate: Activation sampling rate in Hz (default 50).

    Returns:
        Float32 array of shape ``(n_frames, channels)`` with out-of-range
        timestamps zero-filled.

    Raises:
        ValueError: If ``activations`` is not rank-2, ``n_frames < 1``, or
            ``frame_rate < 1``.
    """
    if activations.ndim != 2:
        raise ValueError(f"activations must have rank 2, got shape {activations.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    if frame_rate < 1:
        raise ValueError(f"frame_rate must be at least 1, got {frame_rate}")
    n_channels = int(activations.shape[1])
    if activations.shape[0] < 1:
        return np.zeros((n_frames, n_channels), dtype=np.float32)
    src_times = np.arange(activations.shape[0], dtype=np.float64) / float(frame_rate)
    t0 = float(start_sec)
    t1 = float(end_sec)
    if t1 <= t0:
        t1 = t0 + 1.0 / float(frame_rate)
    query_times = np.linspace(t0, t1, num=n_frames, endpoint=False)
    out = np.empty((n_frames, n_channels), dtype=np.float32)
    for ch in range(n_channels):
        out[:, ch] = np.interp(
            query_times,
            src_times,
            activations[:, ch].astype(np.float64),
            left=0.0,
            right=0.0,
        ).astype(np.float32)
    return out


def beats_to_beat_activations_tensor(
    activations: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_frames: int = constants.MERT_FRAMES_PER_BEAT,
    frame_rate: int = constants.BEAT_THIS_ACT_FRAME_RATE,
) -> np.ndarray:
    """Stack per-beat activation tensors for ``n_beats = len(beat_times) - 1``.

    Args:
        activations: Precomputed activations of shape ``(time, channels)``.
        beat_times: Start times for beats ``0..n_beats`` (length ``n_beats + 1``).
        n_frames: Sub-beat frames per beat.
        frame_rate: Activation sampling rate in Hz (default 50).

    Returns:
        Float32 array of shape ``(n_beats, n_frames, channels)``.

    Raises:
        ValueError: If ``beat_times`` has fewer than two entries.
    """
    if activations.ndim != 2:
        raise ValueError(f"activations must have rank 2, got shape {activations.shape}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")
    if frame_rate < 1:
        raise ValueError(f"frame_rate must be at least 1, got {frame_rate}")
    times = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if times.size < 2:
        raise ValueError("beat_times must include an exclusive end time")
    n_beats = times.size - 1
    n_channels = int(activations.shape[1])
    if activations.shape[0] < 1:
        return np.zeros((n_beats, n_frames, n_channels), dtype=np.float32)

    src_times = np.arange(activations.shape[0], dtype=np.float64) / float(frame_rate)
    t0 = times[:-1]
    t1 = np.maximum(times[1:], t0 + 1.0 / float(frame_rate))
    step = (t1 - t0) / float(n_frames)
    query_times = (
        t0[:, None] + np.arange(n_frames, dtype=np.float64)[None, :] * step[:, None]
    ).reshape(-1)
    out = np.empty((n_beats * n_frames, n_channels), dtype=np.float32)
    for ch in range(n_channels):
        out[:, ch] = np.interp(
            query_times,
            src_times,
            activations[:, ch].astype(np.float64),
            left=0.0,
            right=0.0,
        ).astype(np.float32)
    return out.reshape(n_beats, n_frames, n_channels)


load_or_compute_logmel = multiscale_logmel.load_or_compute_ddc_logmel
