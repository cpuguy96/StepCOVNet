"""Song-level audio feature caching, step window gathering, and audio corruption."""

from __future__ import annotations

import collections
import threading
from collections.abc import Callable

import numpy as np

from stepcovnet.selection import constants


class _SongAudioCache:
    """Thread-safe bounded LRU cache of song-level 100 Hz feature arrays.

    Args:
        max_songs: Maximum number of songs retained in memory (``>= 1``).

    Raises:
        ValueError: If ``max_songs < 1``.
    """

    def __init__(self, max_songs: int) -> None:
        if max_songs < 1:
            raise ValueError(f"max_songs must be >= 1, got {max_songs}")
        self._max_songs = int(max_songs)
        self._lock = threading.Lock()
        self._cache: collections.OrderedDict[str, np.ndarray] = (
            collections.OrderedDict()
        )

    @property
    def cached_song_count(self) -> int:
        """Number of songs currently resident in the cache."""
        with self._lock:
            return len(self._cache)

    def get_or_load(
        self,
        song_key: str,
        loader: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached song feature array or invoke ``loader`` and cache it.

        Args:
            song_key: Unique ``bundle/id`` song identifier.
            loader: Zero-argument callable returning the song feature array.

        Returns:
            Read-only song feature array.
        """
        with self._lock:
            cached = self._cache.get(song_key)
            if cached is not None:
                self._cache.move_to_end(song_key)
                return cached
        loaded = loader()
        loaded.setflags(write=False)
        with self._lock:
            existing = self._cache.get(song_key)
            if existing is not None:
                self._cache.move_to_end(song_key)
                return existing
            self._cache[song_key] = loaded
            while len(self._cache) > self._max_songs:
                self._cache.popitem(last=False)
            return loaded


def gather_step_audio_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Extract ``(N, 2*radius+1, ...)`` audio slices centered on ``times_sec``.

    Out-of-bounds frames before track start or past track end are zero-padded.

    Args:
        song_audio: 100 Hz song feature array with time on axis 0, shape
            ``(F, 80, 3)`` for log-mel or ``(F, D)`` for MERT.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Number of past and future frames around each step frame.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Float32 array of shape ``(N, 2*radius+1, *song_audio.shape[1:])``.
    """
    n_steps = int(times_sec.shape[0])
    win_len = 2 * int(radius) + 1
    tail_shape = song_audio.shape[1:]
    out_dtype = (
        song_audio.dtype if np.issubdtype(song_audio.dtype, np.floating) else np.float32
    )
    if n_steps == 0:
        return np.zeros((0, win_len, *tail_shape), dtype=out_dtype)

    n_frames = int(song_audio.shape[0])
    center_idx = np.rint(
        np.asarray(times_sec, dtype=np.float64) / float(hop_sec)
    ).astype(np.int64)
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    grid = center_idx[:, np.newaxis] + offsets[np.newaxis, :]  # (N, win_len)
    valid = (grid >= 0) & (grid < n_frames)
    clipped = np.clip(grid, 0, max(0, n_frames - 1))

    out = song_audio[clipped].astype(out_dtype, copy=False)
    if not np.all(valid):
        mask_shape = valid.shape + (1,) * len(tail_shape)
        out *= valid.reshape(mask_shape).astype(out_dtype)
    return out


def gather_ddcl_mert_pooled_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Gather pre-pooled ``(N, 2, D)`` pre/post onset MERT means for DDCL.

    Computes the exact pre-onset (``[:mid+1]``) and post-onset (``[mid:]``)
    frame means expected by :class:`models._DdclStepMertBranch` on CPU so DDCL
    batches transfer ``7.5x`` fewer floats per step when ``radius=7``.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)``.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius around each step.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Array of shape ``(N, 2, *song_audio.shape[1:])`` preserving floating
        ``song_audio.dtype``.
    """
    wins = gather_step_audio_windows(
        song_audio, times_sec, radius=radius, hop_sec=hop_sec
    )
    out_dtype = wins.dtype
    if wins.shape[0] == 0:
        return np.zeros((0, 2, *wins.shape[2:]), dtype=out_dtype)
    mid = int(wins.shape[1]) // 2
    pre = wins[:, : mid + 1, ...].mean(axis=1, dtype=np.float32)
    post = wins[:, mid:, ...].mean(axis=1, dtype=np.float32)
    return np.stack([pre, post], axis=1).astype(out_dtype, copy=False)


def corrupt_step_audio(
    step_audio: np.ndarray,
    mode: str,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Apply Stage-2 audio-grounding corruption to per-step audio tensors.

    Args:
        step_audio: Per-step audio tensor ``(N, win_len, ...)``.
        mode: One of ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Deterministic RNG seed for ``"shuffle"``.

    Returns:
        Corrupted float array preserving ``step_audio`` floating dtype.

    Raises:
        ValueError: If ``mode`` is not in ``VALID_GROUNDING_MODES``.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"corruption mode must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {mode!r}"
        )
    if mode_norm == constants.GROUNDING_NONE:
        return step_audio
    if mode_norm == constants.GROUNDING_ZEROS:
        return np.zeros_like(step_audio)
    n_steps = int(step_audio.shape[0])
    if n_steps <= 1:
        return step_audio.copy()
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_steps)
    return step_audio[perm].copy()
