"""Shared SSL constants, resampling helpers, hash cache paths, and atomic I/O."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import gc
import hashlib
import os
import pathlib
import threading
import typing
from collections.abc import Callable

import numpy as np
from scipy import interpolate

from stepcovnet.core import constants
from stepcovnet.runtime import facade as facade_hooks


def resolve_facade_hook(name: str, default: typing.Any, *aliases: str) -> typing.Any:
    """Resolve ``name`` (or compat ``aliases``) on ``stepcovnet.ssl.features``."""
    return facade_hooks.resolve_facade_hook(
        "stepcovnet.ssl.features", name, default, *aliases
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

    def clear(self) -> None:
        """Drop all resident song arrays from the LRU cache."""
        with self._lock:
            self._cache.clear()

    def evict(self, song_key: str) -> bool:
        """Evict ``song_key`` from the LRU cache if present.

        Args:
            song_key: Cache key to remove.

        Returns:
            ``True`` if an entry was removed, else ``False``.
        """
        with self._lock:
            return self._cache.pop(song_key, None) is not None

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
DEFAULT_MERT_REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"
MERT_MODEL_REVISIONS: dict[str, str] = {
    DEFAULT_MERT_MODEL: DEFAULT_MERT_REVISION,
}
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
    *,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Linearly resample features onto a fixed number of onset time steps.

    Frame ``j`` is placed at ``j * hop_sec`` seconds, matching chart target
    indexing used by the mel spectrogram pipeline.

    Args:
        features: Source features with shape ``(time_steps, feature_dim)``.
        n_frames: Target number of time steps (for example mel STFT frame count).
        hop_sec: Target frame spacing in seconds.
        align_endpoint: When True, include ``span_sec`` as the final source
            timestamp (``endpoint=True``) so the last frame interpolates without
            extrapolating past the final source frame. Default False preserves
            legacy cached feature outputs.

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
    src_times = np.linspace(0.0, span_sec, n_src, endpoint=bool(align_endpoint))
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
    *,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Linearly resample stacked multi-layer features onto ``n_frames`` steps.

    Args:
        features: Source features with shape ``(time_steps, n_layers, feature_dim)``.
        n_frames: Target number of time steps.
        hop_sec: Target frame spacing in seconds.
        align_endpoint: Forwarded to :func:`resample_features_to_frame_count`.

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
    resampled = resample_features_to_frame_count(
        flat, n_frames, hop_sec=hop_sec, align_endpoint=align_endpoint
    )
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
    align_endpoint: bool = False,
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
        align_endpoint: Whether endpoint-aligned resampling was enabled.

    Returns:
        Path to the cache file under ``cache_dir``.
    """
    audio_hash = audio_file_sha256(audio_path)
    selected = layers if layers is not None else (int(layer),)
    cfg_payload = f"{model_name}|layers={','.join(str(int(i)) for i in selected)}|stack={int(bool(stack_layers))}"
    if align_endpoint:
        cfg_payload += "|align_endpoint=1"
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


@dataclasses.dataclass
class _CachedSslModelEntry:
    bundle: typing.Any
    device: str


def _normalize_device_str(device: typing.Any) -> str:
    if device is None:
        return "cpu"
    text = str(device).strip()
    return text if text else "cpu"


def _is_cuda_device_str(device_str: str) -> bool:
    return device_str.lower().startswith("cuda")


def _move_model_bundle_to_device(bundle: typing.Any, target_device: str) -> None:
    model_obj = bundle[0] if isinstance(bundle, tuple) and bundle else bundle
    to_fn = getattr(model_obj, "to", None)
    if callable(to_fn):
        to_fn(target_device)


def _flush_ssl_cuda_cache(*, force_gc: bool = False) -> None:
    if force_gc:
        gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            if not force_gc:
                gc.collect()
            torch.cuda.empty_cache()
    except ImportError:
        pass


class BoundedSslModelCache:
    """Thread-safe bounded in-process SSL backbone cache with CUDA offload."""

    def __init__(self, max_models: int = 4) -> None:
        if max_models < 1:
            raise ValueError(f"max_models must be >= 1, got {max_models}")
        self._max_models = int(max_models)
        self._lock = threading.RLock()
        self._entries: collections.OrderedDict[
            tuple[str, str], _CachedSslModelEntry
        ] = collections.OrderedDict()
        self._cold_load_counts: dict[tuple[str, str], int] = {}

    @property
    def cached_model_count(self) -> int:
        """Return the number of SSL model bundles currently cached in memory."""
        with self._lock:
            return len(self._entries)

    def cold_load_count(self, backbone: str, model_name: str) -> int:
        """Return how many times ``(backbone, model_name)`` was cold-loaded."""
        with self._lock:
            return int(self._cold_load_counts.get((str(backbone), str(model_name)), 0))

    def _offload_other_cuda_entries(
        self, *, exclude_key: tuple[str, str] | None
    ) -> bool:
        offloaded = False
        for key, entry in self._entries.items():
            if key == exclude_key:
                continue
            if _is_cuda_device_str(entry.device):
                _move_model_bundle_to_device(entry.bundle, "cpu")
                entry.device = "cpu"
                offloaded = True
        if offloaded:
            _flush_ssl_cuda_cache(force_gc=False)
        return offloaded

    def get_or_load(
        self,
        backbone: str,
        model_name: str,
        device: typing.Any,
        loader: Callable[[str], typing.Any],
    ) -> typing.Any:
        """Return cached SSL model bundle on ``device``, or load and cache it."""
        key = (str(backbone), str(model_name))
        target_dev = _normalize_device_str(device)
        target_is_cuda = _is_cuda_device_str(target_dev)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                if target_is_cuda:
                    self._offload_other_cuda_entries(exclude_key=key)
                if cached.device != target_dev:
                    _move_model_bundle_to_device(cached.bundle, target_dev)
                    cached.device = target_dev
                return cached.bundle

            if target_is_cuda:
                self._offload_other_cuda_entries(exclude_key=None)

            bundle = loader(target_dev)
            count = self._cold_load_counts.get(key, 0) + 1
            self._cold_load_counts[key] = count
            if count > 1:
                print(
                    f"[PERF WARNING] SSL model ({key[0]}, {key[1]!r}) cold-loaded "
                    f"from disk {count}x in the same process (cache miss or "
                    "unintentional reload thrashing).",
                    flush=True,
                )
            self._entries[key] = _CachedSslModelEntry(bundle=bundle, device=target_dev)
            while len(self._entries) > self._max_models:
                _ev_key, ev_entry = self._entries.popitem(last=False)
                if _is_cuda_device_str(ev_entry.device):
                    _move_model_bundle_to_device(ev_entry.bundle, "cpu")
                    _flush_ssl_cuda_cache(force_gc=True)
            return bundle

    def offload_cuda_models(self) -> bool:
        """Move any CUDA-resident cached SSL models to CPU without evicting them."""
        with self._lock:
            return self._offload_other_cuda_entries(exclude_key=None)

    def clear(self, *, intentional: bool = False) -> int:
        """Clear all cached SSL models; reset cold-load counters when ``intentional``."""
        with self._lock:
            cleared = len(self._entries)
            had_cuda = any(
                _is_cuda_device_str(entry.device) for entry in self._entries.values()
            )
            self._entries.clear()
            if intentional:
                self._cold_load_counts.clear()
        if cleared > 0 or had_cuda:
            _flush_ssl_cuda_cache(force_gc=(cleared > 0))
        return cleared


_SSL_MODEL_CACHE = BoundedSslModelCache(max_models=4)


def get_or_load_ssl_model(
    backbone: str,
    model_name: str,
    device: typing.Any,
    loader: Callable[[str], typing.Any],
) -> typing.Any:
    """Return a cached SSL backbone bundle or load it via ``loader``."""
    return _SSL_MODEL_CACHE.get_or_load(backbone, model_name, device, loader)


def offload_ssl_models_to_cpu() -> bool:
    """Offload any CUDA-resident cached SSL models to CPU RAM to free VRAM."""
    return _SSL_MODEL_CACHE.offload_cuda_models()


def clear_ssl_model_cache(*, intentional: bool = False) -> int:
    """Clear in-process cached SSL models (reset thrashing guard if ``intentional``)."""
    return _SSL_MODEL_CACHE.clear(intentional=intentional)


def release_cached_ssl_models(*, intentional: bool = True) -> int:
    """Evict all cached SSL models and reclaim GPU/host memory between stages."""
    cleared = _SSL_MODEL_CACHE.clear(intentional=intentional)
    _flush_ssl_cuda_cache(force_gc=False)
    return cleared


def get_ssl_model_cache_stats() -> dict[str, int]:
    """Return cached SSL model count for diagnostics and tests."""
    return {"cached_models": _SSL_MODEL_CACHE.cached_model_count}


__all__ = [
    "BoundedArrayLruCache",
    "BoundedSslModelCache",
    "DEFAULT_MERT_LAYER",
    "DEFAULT_MERT_MODEL",
    "DEFAULT_MERT_REVISION",
    "DEFAULT_MUQ_LAYERS",
    "DEFAULT_OMAR_RQ_LAYERS",
    "MERT_CHUNK_SECONDS",
    "MERT_FILE_SUFFIX",
    "MERT_MODEL_REVISIONS",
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
    "clear_ssl_model_cache",
    "get_or_load_ssl_model",
    "get_ssl_model_cache_stats",
    "infer_ssl_backbone_from_suffix",
    "load_mert_features",
    "mert_hash_cache_path",
    "mert_npy_path",
    "offload_ssl_models_to_cpu",
    "release_cached_ssl_models",
    "resample_features_to_frame_count",
    "resample_features_to_hop_grid",
    "resample_stacked_features_to_frame_count",
    "resolve_facade_hook",
    "save_mert_features_atomic",
]
