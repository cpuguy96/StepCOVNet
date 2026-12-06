"""Shared SSL constants, resampling helpers, hash cache paths, and atomic I/O."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import pathlib
import threading
import typing
from collections.abc import Callable

import numpy as np
from scipy import interpolate

from stepcovnet import constants
from stepcovnet.runtime import facade as facade_hooks


def resolve_facade_hook(name: str, default: typing.Any, *aliases: str) -> typing.Any:
    """Resolve ``name`` (or compat ``aliases``) on ``stepcovnet.ssl_features``."""
    return facade_hooks.resolve_facade_hook(
        "stepcovnet.ssl_features", name, default, *aliases
    )


class BoundedArrayLruCache:
    """Thread-safe bounded LRU cache of per-song read-only numpy arrays."""

    def __init__(self, max_songs: int) -> None:
        if max_songs < 1:
            raise ValueError(f"max_songs must be >= 1, got {max_songs}")
        self._max_songs = int(max_songs)
        self._lock = threading.RLock()
        self._cache: collections.OrderedDict[str, np.ndarray] = (
            collections.OrderedDict()
        )

    @property
    def cached_song_count(self) -> int:
        """Return the number of songs currently resident in the LRU cache."""
        with self._lock:
            return len(self._cache)

    def get_or_load(
        self,
        song_key: str,
        loader: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached read-only array for ``song_key`` or load and cache it."""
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


MERT_SAMPLE_RATE = 24000
DEFAULT_MERT_MODEL = "m-a-p/MERT-v1-330M"
DEFAULT_MERT_LAYER = 6
MERT_FILE_SUFFIX = ".mert.npy"
MERT_CHUNK_SECONDS = 30.0
MIN_MERT_CHUNK_SAMPLES = 400

SSL_BACKBONE_MERT = "mert"
SSL_BACKBONE_OMAR_RQ = "omar_rq"
SSL_BACKBONE_MUQ = "muq"
SUPPORTED_SSL_BACKBONES: tuple[str, ...] = (
    SSL_BACKBONE_MERT,
    SSL_BACKBONE_OMAR_RQ,
    SSL_BACKBONE_MUQ,
)

OMAR_RQ_SAMPLE_RATE = 24000
OMAR_RQ_MODEL_ID = "mtg-upf/omar-rq-multifeature-25hz-fsq"
OMAR_RQ_CACHE_SUFFIX = ".omar_rq.npy"
DEFAULT_OMAR_RQ_LAYERS: tuple[int, ...] = (2, 6, 10, 16)
MIN_OMAR_RQ_CHUNK_SAMPLES = 2400

MUQ_SAMPLE_RATE = 24000
MUQ_MODEL_ID = "OpenMuQ/MuQ-large-msd-iter"
MUQ_CACHE_SUFFIX = ".muq.npy"
DEFAULT_MUQ_LAYERS: tuple[int, ...] = (3, 5, 8, 11)
MIN_MUQ_CHUNK_SAMPLES = 2400


def mert_npy_path(
    audio_path: str,
    features_dir: str = "",
    data_root: str = "",
    *,
    suffix: str = MERT_FILE_SUFFIX,
) -> str:
    """Resolve the path where precomputed MERT features are stored for an audio file.

    Args:
        audio_path: Path to the source audio file.
        features_dir: Root directory for ``.mert.npy`` files. When empty, features
            are expected beside the audio file.
        data_root: When ``features_dir`` is set, preserve relative paths under this
            root so nested training layouts do not collide on song stem alone.
        suffix: Output filename suffix (default ``.mert.npy``).

    Returns:
        Absolute or relative path to the MERT ``.npy`` file.
    """
    audio = pathlib.Path(audio_path)
    if not features_dir:
        return str(audio.with_suffix(suffix))
    rel = os.path.relpath(audio_path, data_root) if data_root else audio.name
    rel_npy = str(pathlib.Path(rel).with_suffix(suffix))
    return str(pathlib.Path(features_dir) / rel_npy)


def resample_features_to_hop_grid(
    features: np.ndarray,
    audio_duration_sec: float,
    hop_sec: float = constants.HOP_COEFF,
) -> np.ndarray:
    """Linearly resample frame-level features onto the onset detection time grid.

    Args:
        features: Source features with shape ``(time_steps, feature_dim)``.
        audio_duration_sec: Duration of the source audio in seconds.
        hop_sec: Target frame spacing in seconds (defaults to datasets.HOP_COEFF).

    Returns:
        Resampled features with shape ``(n_target_frames, feature_dim)``, float32.

    Raises:
        ValueError: If ``features`` is not 2D.
    """
    if features.ndim != 2:
        raise ValueError(
            f"features must be 2D (time, dim); got shape {features.shape!r}"
        )
    n_src, feature_dim = features.shape
    n_target = max(1, int(round(audio_duration_sec / hop_sec)))
    if n_src == n_target:
        return features.astype(np.float32)
    if n_src == 1:
        return np.tile(features, (n_target, 1)).astype(np.float32)

    src_times = np.linspace(0.0, audio_duration_sec, n_src, endpoint=False)
    tgt_times = np.arange(n_target, dtype=np.float64) * hop_sec
    resampled = interpolate.interp1d(
        src_times,
        features,
        axis=0,
        kind="linear",
        fill_value="extrapolate",  # type: ignore[arg-type]
    )(tgt_times)
    return np.asarray(resampled, dtype=np.float32).reshape(n_target, feature_dim)


def resample_features_to_frame_count(
    features: np.ndarray,
    n_frames: int,
    hop_sec: float = constants.HOP_COEFF,
) -> np.ndarray:
    """Linearly resample features onto a fixed number of onset time steps.

    Frame ``j`` is placed at ``j * hop_sec`` seconds, matching chart target
    indexing used by the mel spectrogram pipeline.

    Args:
        features: Source features with shape ``(time_steps, feature_dim)``.
        n_frames: Target number of time steps (for example mel STFT frame count).
        hop_sec: Target frame spacing in seconds.

    Returns:
        Resampled features with shape ``(n_frames, feature_dim)``, float32.

    Raises:
        ValueError: If ``features`` is not 2D.
    """
    if features.ndim != 2:
        raise ValueError(
            f"features must be 2D (time, dim); got shape {features.shape!r}"
        )
    n_frames = max(1, int(n_frames))
    n_src, feature_dim = features.shape
    if n_src == n_frames:
        return features.astype(np.float32)
    if n_src == 1:
        return np.tile(features, (n_frames, 1)).astype(np.float32)
    if n_frames == 1:
        return features[:1].astype(np.float32)

    span_sec = (n_frames - 1) * hop_sec
    src_times = np.linspace(0.0, span_sec, n_src, endpoint=False)
    tgt_times = np.arange(n_frames, dtype=np.float64) * hop_sec
    resampled = interpolate.interp1d(
        src_times,
        features,
        axis=0,
        kind="linear",
        fill_value="extrapolate",  # type: ignore[arg-type]
    )(tgt_times)
    return np.asarray(resampled, dtype=np.float32).reshape(n_frames, feature_dim)


def resample_stacked_features_to_frame_count(
    features: np.ndarray,
    n_frames: int,
    hop_sec: float = constants.HOP_COEFF,
) -> np.ndarray:
    """Linearly resample stacked multi-layer features onto ``n_frames`` steps.

    Args:
        features: Source features with shape ``(time_steps, n_layers, feature_dim)``.
        n_frames: Target number of time steps.
        hop_sec: Target frame spacing in seconds.

    Returns:
        Resampled float32 array with shape ``(n_frames, n_layers, feature_dim)``.

    Raises:
        ValueError: If ``features`` is not 3D.
    """
    if features.ndim != 3:
        raise ValueError(
            f"stacked features must be 3D (time, layers, dim); got shape {features.shape!r}"
        )
    n_src, n_layers, feature_dim = features.shape
    flat = features.reshape(n_src, n_layers * feature_dim)
    resampled = resample_features_to_frame_count(flat, n_frames, hop_sec=hop_sec)
    return resampled.reshape(max(1, int(n_frames)), n_layers, feature_dim)


def load_mert_features(
    audio_path: str,
    features_dir: str = "",
    data_root: str = "",
) -> np.ndarray:
    """Load precomputed MERT features aligned to the onset frame grid.

    Args:
        audio_path: Path to the source audio file (used to locate the ``.npy`` file).
        features_dir: Directory containing ``.mert.npy`` files, or empty to load beside audio.
        data_root: Root training directory when preserving nested paths in ``features_dir``.

    Returns:
        Feature array with shape ``(time_steps, feature_dim)``, float32.

    Raises:
        FileNotFoundError: If the expected ``.mert.npy`` file does not exist.
        ValueError: If the loaded array is not 2D.
    """
    npy_path = mert_npy_path(audio_path, features_dir, data_root)
    if not pathlib.Path(npy_path).is_file():
        raise FileNotFoundError(
            f"MERT features not found at {npy_path!r}. "
            "Run scripts/extract_mert_features.py on your training data first."
        )
    features = np.load(npy_path)
    if features.ndim != 2:
        raise ValueError(
            f"Expected 2D MERT features in {npy_path!r}; got shape {features.shape!r}"
        )
    return features.astype(np.float32)


def audio_file_sha256(audio_path: str | pathlib.Path) -> str:
    """Compute a streaming SHA-256 hex digest of an audio file's raw bytes.

    Args:
        audio_path: Path to an existing audio file.

    Returns:
        Lowercase 64-character SHA-256 hexadecimal digest.
    """
    hasher = hashlib.sha256()
    with pathlib.Path(audio_path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def mert_hash_cache_path(
    audio_path: str | pathlib.Path,
    *,
    cache_dir: str | pathlib.Path,
    model_name: str = DEFAULT_MERT_MODEL,
    layer: int = DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
) -> pathlib.Path:
    """Resolve the deterministic audio-hash cache path for extracted MERT features.

    Keyed by the audio file's SHA-256 digest and the MERT extraction signature
    (model ID, selected layers, and stacking mode) so re-runs on the same audio
    skip MERT inference without colliding across audio edits or model configs.

    Args:
        audio_path: Path to the source audio file.
        cache_dir: Directory where cached ``.mert.npy`` files are stored.
        model_name: Hugging Face MERT model id.
        layer: Single hidden-state layer used when ``layers`` is None.
        layers: Optional tuple of hidden-state layer indices.
        stack_layers: Whether layers are kept stacked rather than averaged.

    Returns:
        Path to the cache file under ``cache_dir``.
    """
    audio_hash = audio_file_sha256(audio_path)
    selected = layers if layers is not None else (int(layer),)
    cfg_payload = f"{model_name}|layers={','.join(str(int(i)) for i in selected)}|stack={int(bool(stack_layers))}"
    cfg_hash = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()
    return (
        pathlib.Path(cache_dir) / f"{audio_hash[:16]}_{cfg_hash[:12]}{MERT_FILE_SUFFIX}"
    )


def save_mert_features_atomic(
    features: np.ndarray,
    output_path: str | pathlib.Path,
    *,
    allow_3d: bool = False,
) -> pathlib.Path:
    """Atomically write ``float32`` MERT features to disk via temp file + rename.

    Always stores ``float32`` (never ``float16``) to preserve numerical fidelity
    across onset inference runs and prevent partial writes on interruption.

    Args:
        features: 2D ``(time, dim)`` or 3D ``(time, layers, dim)`` feature array.
        output_path: Destination ``.npy`` path.
        allow_3d: If True, permit 3D stacked multi-layer arrays.

    Returns:
        Path written.

    Raises:
        ValueError: If ``features`` has an unsupported rank.
    """
    valid_dims = (2, 3) if allow_3d else (2,)
    if features.ndim not in valid_dims:
        expected = "2D or 3D" if allow_3d else "2D (time, dim)"
        raise ValueError(f"features must be {expected}; got shape {features.shape!r}")
    out_path = pathlib.Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    arr = np.asarray(features, dtype=np.float32)
    try:
        with tmp_path.open("wb") as f:
            np.save(f, arr)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
    return out_path


def infer_ssl_backbone_from_suffix(cache_suffix: str) -> str:
    """Infer SSL backbone identifier from a sibling cache filename suffix.

    Args:
        cache_suffix: Cache filename suffix (for example ``.mert_l2_6_10_16.npy``,
            ``.omar_rq.npy``, or ``.muq.npy``).

    Returns:
        One of :data:`SSL_BACKBONE_OMAR_RQ`, :data:`SSL_BACKBONE_MUQ`, or
        :data:`SSL_BACKBONE_MERT`.
    """
    lowered = str(cache_suffix or "").strip().lower()
    if "omar" in lowered:
        return SSL_BACKBONE_OMAR_RQ
    if "muq" in lowered:
        return SSL_BACKBONE_MUQ
    return SSL_BACKBONE_MERT


__all__ = [
    "BoundedArrayLruCache",
    "DEFAULT_MERT_LAYER",
    "DEFAULT_MERT_MODEL",
    "DEFAULT_MUQ_LAYERS",
    "DEFAULT_OMAR_RQ_LAYERS",
    "MERT_CHUNK_SECONDS",
    "MERT_FILE_SUFFIX",
    "MERT_SAMPLE_RATE",
    "MIN_MERT_CHUNK_SAMPLES",
    "MIN_MUQ_CHUNK_SAMPLES",
    "MIN_OMAR_RQ_CHUNK_SAMPLES",
    "MUQ_CACHE_SUFFIX",
    "MUQ_MODEL_ID",
    "MUQ_SAMPLE_RATE",
    "OMAR_RQ_CACHE_SUFFIX",
    "OMAR_RQ_MODEL_ID",
    "OMAR_RQ_SAMPLE_RATE",
    "SSL_BACKBONE_MERT",
    "SSL_BACKBONE_MUQ",
    "SSL_BACKBONE_OMAR_RQ",
    "SUPPORTED_SSL_BACKBONES",
    "audio_file_sha256",
    "infer_ssl_backbone_from_suffix",
    "load_mert_features",
    "mert_hash_cache_path",
    "mert_npy_path",
    "resample_features_to_frame_count",
    "resample_features_to_hop_grid",
    "resample_stacked_features_to_frame_count",
    "resolve_facade_hook",
    "save_mert_features_atomic",
]
