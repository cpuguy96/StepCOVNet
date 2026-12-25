"""Self-supervised audio feature extraction and loading facade for onset training.

Re-exports public MERT, OMAR-RQ, MuQ, and cache/resampling helpers from
:mod:`stepcovnet.ssl.cache`, :mod:`stepcovnet.ssl.mert`, and
:mod:`stepcovnet.ssl.backbones`.
"""

from __future__ import annotations

import pathlib

import numpy as np

from stepcovnet.ssl import backbones as ssl_backbones
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import mert as ssl_mert

# Public constants from ssl_cache.
MERT_SAMPLE_RATE = ssl_cache.MERT_SAMPLE_RATE
DEFAULT_MERT_MODEL = ssl_cache.DEFAULT_MERT_MODEL
DEFAULT_MERT_REVISION = ssl_cache.DEFAULT_MERT_REVISION
MERT_MODEL_REVISIONS = ssl_cache.MERT_MODEL_REVISIONS
DEFAULT_MERT_LAYER = ssl_cache.DEFAULT_MERT_LAYER
MERT_FILE_SUFFIX = ssl_cache.MERT_FILE_SUFFIX
MERT_CHUNK_SECONDS = ssl_cache.MERT_CHUNK_SECONDS
MIN_MERT_CHUNK_SAMPLES = ssl_cache.MIN_MERT_CHUNK_SAMPLES

SSL_BACKBONE_MERT = ssl_cache.SSL_BACKBONE_MERT
SSL_BACKBONE_OMAR_RQ = ssl_cache.SSL_BACKBONE_OMAR_RQ
SSL_BACKBONE_MUQ = ssl_cache.SSL_BACKBONE_MUQ
SUPPORTED_SSL_BACKBONES = ssl_cache.SUPPORTED_SSL_BACKBONES

OMAR_RQ_SAMPLE_RATE = ssl_cache.OMAR_RQ_SAMPLE_RATE
OMAR_RQ_MODEL_ID = ssl_cache.OMAR_RQ_MODEL_ID
OMAR_RQ_CACHE_SUFFIX = ssl_cache.OMAR_RQ_CACHE_SUFFIX
DEFAULT_OMAR_RQ_LAYERS = ssl_cache.DEFAULT_OMAR_RQ_LAYERS
MIN_OMAR_RQ_CHUNK_SAMPLES = ssl_cache.MIN_OMAR_RQ_CHUNK_SAMPLES

MUQ_SAMPLE_RATE = ssl_cache.MUQ_SAMPLE_RATE
MUQ_MODEL_ID = ssl_cache.MUQ_MODEL_ID
MUQ_CACHE_SUFFIX = ssl_cache.MUQ_CACHE_SUFFIX
DEFAULT_MUQ_LAYERS = ssl_cache.DEFAULT_MUQ_LAYERS
MIN_MUQ_CHUNK_SAMPLES = ssl_cache.MIN_MUQ_CHUNK_SAMPLES

# Public helpers from ssl_cache.
BoundedArrayLruCache = ssl_cache.BoundedArrayLruCache
BoundedSslModelCache = ssl_cache.BoundedSslModelCache
audio_file_sha256 = ssl_cache.audio_file_sha256
clear_ssl_model_cache = ssl_cache.clear_ssl_model_cache
get_or_load_ssl_model = ssl_cache.get_or_load_ssl_model
get_ssl_model_cache_stats = ssl_cache.get_ssl_model_cache_stats
infer_ssl_backbone_from_suffix = ssl_cache.infer_ssl_backbone_from_suffix
load_mert_features = ssl_cache.load_mert_features
mert_hash_cache_path = ssl_cache.mert_hash_cache_path
mert_npy_path = ssl_cache.mert_npy_path
offload_ssl_models_to_cpu = ssl_cache.offload_ssl_models_to_cpu
release_cached_ssl_models = ssl_cache.release_cached_ssl_models
resample_features_to_frame_count = ssl_cache.resample_features_to_frame_count
resample_features_to_hop_grid = ssl_cache.resample_features_to_hop_grid
resample_stacked_features_to_frame_count = (
    ssl_cache.resample_stacked_features_to_frame_count
)
save_mert_features_atomic = ssl_cache.save_mert_features_atomic

# Public helpers from ssl_mert.
combine_mert_layers = ssl_mert.combine_mert_layers
extract_and_save_mert_features = ssl_mert.extract_and_save_mert_features
extract_mert_features_from_audio = ssl_mert.extract_mert_features_from_audio
load_mert_model = ssl_mert.load_mert_model
load_or_extract_mert_features_cached = ssl_mert.load_or_extract_mert_features_cached
mert_hidden_states_for_chunk = ssl_mert.mert_hidden_states_for_chunk
require_ssl_deps = ssl_mert.require_ssl_deps
save_mert_features = ssl_mert.save_mert_features
stack_mert_layers = ssl_mert.stack_mert_layers

# Public helpers from ssl_backbones.
extract_and_save_muq_features = ssl_backbones.extract_and_save_muq_features
extract_and_save_omar_rq_features = ssl_backbones.extract_and_save_omar_rq_features
extract_chunked_ssl_from_audio = ssl_backbones.extract_chunked_ssl_from_audio
extract_muq_features_from_audio = ssl_backbones.extract_muq_features_from_audio
extract_omar_rq_features_from_audio = ssl_backbones.extract_omar_rq_features_from_audio
load_muq_model = ssl_backbones.load_muq_model
load_normalized_mono_audio = ssl_backbones.load_normalized_mono_audio
load_omar_rq_model = ssl_backbones.load_omar_rq_model
load_or_extract_2d_cached = ssl_backbones.load_or_extract_2d_cached
load_or_extract_muq_features_cached = ssl_backbones.load_or_extract_muq_features_cached
load_or_extract_omar_rq_features_cached = (
    ssl_backbones.load_or_extract_omar_rq_features_cached
)
muq_chunk_features = ssl_backbones.muq_chunk_features
omar_rq_chunk_features = ssl_backbones.omar_rq_chunk_features
require_torch = ssl_backbones.require_torch

# Non-__all__ compatibility aliases for pre-split private helpers.
_require_ssl_deps = require_ssl_deps
_load_mert_model = load_mert_model
_mert_hidden_states_for_chunk = mert_hidden_states_for_chunk
_require_torch = require_torch
_load_omar_rq_model = load_omar_rq_model
_load_muq_model = load_muq_model
_load_normalized_mono_audio = load_normalized_mono_audio
_extract_chunked_ssl_from_audio = extract_chunked_ssl_from_audio
_omar_rq_chunk_features = omar_rq_chunk_features
_muq_chunk_features = muq_chunk_features
_load_or_extract_2d_cached = load_or_extract_2d_cached


def load_or_extract_ssl_features_cached(
    audio_path: str,
    *,
    cache_suffix: str,
    cache_dir: str | pathlib.Path | None = None,
    mert_layers: tuple[int, ...] | None = None,
    device: str = "cpu",
    align_endpoint: bool = False,
) -> np.ndarray:
    """Dispatch SHA-256 cached SSL extraction by ``cache_suffix`` backbone.

    Args:
        audio_path: Path to the source audio file.
        cache_suffix: Cache suffix selecting the SSL backbone (``omar_rq``,
            ``muq``, or MERT).
        cache_dir: Optional SHA-256 cache directory override.
        mert_layers: Layer indices used when ``cache_suffix`` maps to MERT.
        device: Torch device string when extraction is required.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 2-D array ``(time_steps, dim)`` on the 100 Hz hop grid.
    """
    backbone = infer_ssl_backbone_from_suffix(cache_suffix)
    if backbone == SSL_BACKBONE_OMAR_RQ:
        return load_or_extract_omar_rq_features_cached(
            audio_path,
            cache_dir=cache_dir,
            device=device,
            align_endpoint=align_endpoint,
        )
    if backbone == SSL_BACKBONE_MUQ:
        return load_or_extract_muq_features_cached(
            audio_path,
            cache_dir=cache_dir,
            device=device,
            align_endpoint=align_endpoint,
        )
    return load_or_extract_mert_features_cached(
        audio_path,
        cache_dir=cache_dir,
        layers=mert_layers,
        device=device,
        align_endpoint=align_endpoint,
    )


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
    "combine_mert_layers",
    "extract_and_save_mert_features",
    "extract_and_save_muq_features",
    "extract_and_save_omar_rq_features",
    "extract_chunked_ssl_from_audio",
    "extract_mert_features_from_audio",
    "extract_muq_features_from_audio",
    "extract_omar_rq_features_from_audio",
    "get_or_load_ssl_model",
    "get_ssl_model_cache_stats",
    "infer_ssl_backbone_from_suffix",
    "load_mert_features",
    "load_mert_model",
    "load_muq_model",
    "load_normalized_mono_audio",
    "load_omar_rq_model",
    "load_or_extract_2d_cached",
    "load_or_extract_mert_features_cached",
    "load_or_extract_muq_features_cached",
    "load_or_extract_omar_rq_features_cached",
    "load_or_extract_ssl_features_cached",
    "mert_hash_cache_path",
    "mert_hidden_states_for_chunk",
    "mert_npy_path",
    "muq_chunk_features",
    "offload_ssl_models_to_cpu",
    "omar_rq_chunk_features",
    "release_cached_ssl_models",
    "require_ssl_deps",
    "require_torch",
    "resample_features_to_frame_count",
    "resample_features_to_hop_grid",
    "resample_stacked_features_to_frame_count",
    "save_mert_features",
    "save_mert_features_atomic",
    "stack_mert_layers",
]
