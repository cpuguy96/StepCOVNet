"""OMAR-RQ and MuQ self-supervised backbone extraction and caching."""

from __future__ import annotations

import contextlib
import os
import pathlib
import typing

import numpy as np

from stepcovnet.core import audio_io, disk_cache, mel_onset
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import mert as ssl_mert


def require_torch():
    """Import PyTorch lazily for optional SSL audio extraction.

    Returns:
        Imported ``torch`` module.

    Raises:
        ImportError: If PyTorch is not installed.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("SSL audio extraction requires PyTorch.") from exc
    return torch


def load_omar_rq_model(model_name: str, device: str):
    """Load and cache an OMAR-RQ model from Hugging Face via ``omar_rq``.

    Args:
        model_name: Hugging Face repository ID for an OMAR-RQ model.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Evaluated OMAR-RQ module placed on ``device``.

    Raises:
        ImportError: If ``omar-rq`` is not installed.
    """

    def _load(target_dev: str):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            import omar_rq  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(
                "OMAR-RQ extraction requires the optional third-party 'omar-rq' "
                "package (licensed under AGPL-3.0; weights CC BY-NC-SA 4.0), which "
                "is not bundled with Apache-2.0 StepCOVNet releases. Install it "
                "separately if your use complies with its terms: "
                'pip install "stepcovnet[omar-rq]" (or "uv pip install omar-rq").'
            ) from exc
        model = omar_rq.get_model(model_id=model_name, device=target_dev)
        model.eval()
        return model

    return ssl_cache.get_or_load_ssl_model(
        ssl_cache.SSL_BACKBONE_OMAR_RQ,
        model_name,
        device,
        _load,
    )


def load_muq_model(model_name: str, device: str):
    """Load and cache a MuQ model from Hugging Face via ``muq``.

    Args:
        model_name: Hugging Face repository ID for a MuQ model.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Evaluated MuQ module placed on ``device``.

    Raises:
        ImportError: If ``muq`` is not installed.
    """

    def _load(target_dev: str):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            import muq  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(
                "MuQ extraction requires the optional 'muq' package."
            ) from exc
        model = muq.MuQ.from_pretrained(model_name)
        model.eval()
        model.to(target_dev)
        return model

    return ssl_cache.get_or_load_ssl_model(
        ssl_cache.SSL_BACKBONE_MUQ,
        model_name,
        device,
        _load,
    )


def load_normalized_mono_audio(audio_path: str, sample_rate: int) -> np.ndarray:
    """Load mono audio at ``sample_rate`` and peak-normalize non-silent tracks.

    Args:
        audio_path: Path to an audio file readable by librosa.
        sample_rate: Target resample rate in Hz.

    Returns:
        1-D float32 mono waveform array.

    Raises:
        ValueError: If the loaded audio file contains zero samples.
    """
    waveform, _ = audio_io.load_audio(audio_path, sr=int(sample_rate), mono=True)
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path!r}")
    peak = float(np.max(np.abs(waveform)))
    if peak > 0.0:
        waveform = waveform / peak
    return np.asarray(waveform, dtype=np.float32)


def extract_chunked_ssl_from_audio(
    audio_path: str,
    *,
    sample_rate: int,
    min_chunk_samples: int,
    chunk_seconds: float,
    chunk_fn: typing.Callable[[np.ndarray], np.ndarray],
    align_endpoint: bool = False,
) -> np.ndarray:
    """Chunk long audio uniformly, run ``chunk_fn``, and resample to 100 Hz hop grid.

    Args:
        audio_path: Path to the source audio file.
        sample_rate: Target waveform sample rate in Hz.
        min_chunk_samples: Minimum waveform samples required per chunk.
        chunk_seconds: Chunk window length in seconds.
        chunk_fn: Callable mapping a 1-D chunk waveform to 2-D frame features.

    Returns:
        Resampled 2-D float32 array aligned to the 100 Hz onset frame count.
    """
    waveform = load_normalized_mono_audio(audio_path, sample_rate)
    chunk_samples = max(
        int(min_chunk_samples), int(round(float(chunk_seconds) * float(sample_rate)))
    )
    chunks: list[np.ndarray] = []
    for start in range(0, waveform.size, chunk_samples):
        chunk = waveform[start : start + chunk_samples]
        if 0 < chunk.size < min_chunk_samples:
            chunk = np.pad(chunk, (0, min_chunk_samples - chunk.size))
        chunks.append(np.asarray(chunk_fn(chunk), dtype=np.float32))
    merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    n_frames = mel_onset.onset_frame_count(audio_path)
    return ssl_cache.resample_features_to_frame_count(
        merged, n_frames, align_endpoint=align_endpoint
    )


def omar_rq_chunk_features(
    waveform: np.ndarray,
    *,
    model: typing.Any,
    layers: tuple[int, ...],
    device: str,
) -> np.ndarray:
    """Run OMAR-RQ on one waveform chunk and Z-norm/average selected blocks.

    Args:
        waveform: 1-D float32 audio chunk.
        model: Loaded OMAR-RQ model instance.
        layers: Non-empty tuple of Conformer block indices.
        device: Torch device string.

    Returns:
        Combined 2-D float32 array ``(time_steps, dim)``.

    Raises:
        ValueError: If ``layers`` is empty.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    torch = require_torch()
    x = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        emb = model.extract_embeddings(x, layers={int(i) for i in layers})
    # OMAR-RQ returns shape (n_layers, batch, time, dim).
    if emb.ndim == 3:
        emb = emb.unsqueeze(0)
    layer_arrays = [
        emb[i].squeeze(0).detach().cpu().numpy().astype(np.float32)
        for i in range(int(emb.shape[0]))
    ]
    return ssl_mert.combine_mert_layers(layer_arrays)


def muq_chunk_features(
    waveform: np.ndarray,
    *,
    model: typing.Any,
    layers: tuple[int, ...],
    device: str,
) -> np.ndarray:
    """Run MuQ on one waveform chunk and Z-norm/average selected hidden states.

    Args:
        waveform: 1-D float32 audio chunk.
        model: Loaded MuQ model instance.
        layers: Non-empty tuple of hidden-state indices.
        device: Torch device string.

    Returns:
        Combined 2-D float32 array ``(time_steps, dim)``.

    Raises:
        ValueError: If ``layers`` is empty or any layer index is out of range.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    torch = require_torch()
    x = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        outputs = model(x, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    layer_arrays: list[np.ndarray] = []
    for idx in layers:
        if idx < 0 or idx >= len(hidden_states):
            raise ValueError(
                f"MuQ layer index {idx} out of range (model has {len(hidden_states)} states)"
            )
        layer_arrays.append(
            hidden_states[idx].squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
    return ssl_mert.combine_mert_layers(layer_arrays)


def extract_omar_rq_features_from_audio(
    audio_path: str,
    *,
    model_name: str = ssl_cache.OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_OMAR_RQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Extract OMAR-RQ features from an audio file resampled to the 100 Hz hop grid.

    Args:
        audio_path: Path to an audio file readable by librosa.
        model_name: Hugging Face OMAR-RQ repository ID.
        layers: Conformer block indices to layer-normalize and average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds for bounded memory on long files.
        model: Optional pre-loaded OMAR-RQ model instance.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 array on the HOP_COEFF grid with shape ``(time_steps, dim)``.
    """
    loaded_model = (
        model
        if model is not None
        else ssl_cache.resolve_facade_hook(
            "load_omar_rq_model", load_omar_rq_model, "_load_omar_rq_model"
        )(model_name, device)
    )
    model_sr = int(getattr(loaded_model, "sr", ssl_cache.OMAR_RQ_SAMPLE_RATE))
    return extract_chunked_ssl_from_audio(
        audio_path,
        sample_rate=model_sr,
        min_chunk_samples=ssl_cache.MIN_OMAR_RQ_CHUNK_SAMPLES,
        chunk_seconds=chunk_seconds,
        chunk_fn=lambda chunk: omar_rq_chunk_features(
            chunk, model=loaded_model, layers=layers, device=device
        ),
        align_endpoint=align_endpoint,
    )


def extract_muq_features_from_audio(
    audio_path: str,
    *,
    model_name: str = ssl_cache.MUQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_MUQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Extract MuQ hidden states from an audio file resampled to the 100 Hz hop grid.

    Args:
        audio_path: Path to an audio file readable by librosa.
        model_name: Hugging Face MuQ repository ID.
        layers: Hidden-state indices to layer-normalize and average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds for bounded memory on long files.
        model: Optional pre-loaded MuQ model instance.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 array on the HOP_COEFF grid with shape ``(time_steps, dim)``.
    """
    loaded_model = (
        model
        if model is not None
        else ssl_cache.resolve_facade_hook(
            "load_muq_model", load_muq_model, "_load_muq_model"
        )(model_name, device)
    )
    return extract_chunked_ssl_from_audio(
        audio_path,
        sample_rate=ssl_cache.MUQ_SAMPLE_RATE,
        min_chunk_samples=ssl_cache.MIN_MUQ_CHUNK_SAMPLES,
        chunk_seconds=chunk_seconds,
        chunk_fn=lambda chunk: muq_chunk_features(
            chunk, model=loaded_model, layers=layers, device=device
        ),
        align_endpoint=align_endpoint,
    )


def extract_and_save_omar_rq_features(
    audio_path: str,
    output_path: str,
    *,
    model_name: str = ssl_cache.OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_OMAR_RQ_LAYERS,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> str:
    """Extract OMAR-RQ features from audio and save them to disk.

    Args:
        audio_path: Source audio path.
        output_path: Destination ``.npy`` path.
        model_name: Hugging Face OMAR-RQ repository ID.
        layers: Conformer block indices to average after layer normalization.
        save_fp16: Store float16 on disk if True; otherwise float32.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds.
        model: Optional pre-loaded OMAR-RQ model instance.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Written ``output_path`` string.
    """
    features = extract_omar_rq_features_from_audio(
        audio_path,
        model_name=model_name,
        layers=layers,
        device=device,
        chunk_seconds=chunk_seconds,
        model=model,
        align_endpoint=align_endpoint,
    )
    return ssl_mert.save_mert_features(features, output_path, save_fp16=save_fp16)


def extract_and_save_muq_features(
    audio_path: str,
    output_path: str,
    *,
    model_name: str = ssl_cache.MUQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_MUQ_LAYERS,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> str:
    """Extract MuQ features from audio and save them to disk.

    Args:
        audio_path: Source audio path.
        output_path: Destination ``.npy`` path.
        model_name: Hugging Face MuQ repository ID.
        layers: Hidden-state indices to average after layer normalization.
        save_fp16: Store float16 on disk if True; otherwise float32.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds.
        model: Optional pre-loaded MuQ model instance.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Written ``output_path`` string.
    """
    features = extract_muq_features_from_audio(
        audio_path,
        model_name=model_name,
        layers=layers,
        device=device,
        chunk_seconds=chunk_seconds,
        model=model,
        align_endpoint=align_endpoint,
    )
    return ssl_mert.save_mert_features(features, output_path, save_fp16=save_fp16)


def load_or_extract_2d_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None,
    model_name: str,
    layers: tuple[int, ...],
    extractor: typing.Callable[[], np.ndarray],
    align_endpoint: bool = False,
) -> np.ndarray:
    """Read a valid float32 cache entry if present, else compute and store.

    Args:
        audio_path: Path to the source audio file.
        cache_dir: Optional directory for SHA-256 keyed ``.npy`` caches.
        model_name: Model repository identifier included in the cache key.
        layers: Extracted layer indices included in the cache key.
        extractor: Zero-argument callable computing ``(time, dim)`` features on miss.
        align_endpoint: Whether endpoint-aligned resampling was enabled.

    Returns:
        Float32 2-D feature array ``(time, dim)``.
    """
    cache_path: pathlib.Path | None = None
    if cache_dir is not None and pathlib.Path(audio_path).is_file():
        with contextlib.suppress(OSError):
            cache_path = ssl_cache.mert_hash_cache_path(
                audio_path,
                cache_dir=cache_dir,
                model_name=model_name,
                layers=layers,
                stack_layers=False,
                align_endpoint=align_endpoint,
            )
            if cache_path.is_file():
                try:
                    cached = np.load(cache_path)
                    if (
                        isinstance(cached, np.ndarray)
                        and cached.ndim == 2
                        and cached.size > 0
                        and bool(np.all(np.isfinite(cached)))
                    ):
                        return cached.astype(np.float32, copy=False)
                except (OSError, ValueError):
                    pass

    features = extractor()
    if cache_path is not None:
        with contextlib.suppress(OSError):
            ssl_cache.save_mert_features_atomic(features, cache_path, allow_3d=False)
            disk_cache.enforce_disk_cache_budget(
                cache_path.parent,
                max_bytes=disk_cache.resolve_cache_max_bytes(
                    disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR,
                    disk_cache.DEFAULT_BEAT_MERT_CACHE_MAX_GIB,
                ),
                suffixes=(".npy",),
                protected_filenames=(cache_path,),
            )
    return features


def load_or_extract_omar_rq_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = ssl_cache.OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_OMAR_RQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Load OMAR-RQ features from SHA-256 disk cache, or extract and cache them.

    Args:
        audio_path: Path to the audio file.
        cache_dir: Optional directory for SHA-256 cached ``.npy`` files.
        model_name: Hugging Face OMAR-RQ repository ID.
        layers: Conformer block indices to average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds.
        model: Optional pre-loaded OMAR-RQ model.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 feature array on the 100 Hz hop grid.
    """
    return load_or_extract_2d_cached(
        audio_path,
        cache_dir=cache_dir,
        model_name=model_name,
        layers=layers,
        align_endpoint=align_endpoint,
        extractor=lambda: extract_omar_rq_features_from_audio(
            audio_path,
            model_name=model_name,
            layers=layers,
            device=device,
            chunk_seconds=chunk_seconds,
            model=model,
            align_endpoint=align_endpoint,
        ),
    )


def load_or_extract_muq_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = ssl_cache.MUQ_MODEL_ID,
    layers: tuple[int, ...] = ssl_cache.DEFAULT_MUQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Load MuQ features from SHA-256 disk cache, or extract and cache them.

    Args:
        audio_path: Path to the audio file.
        cache_dir: Optional directory for SHA-256 cached ``.npy`` files.
        model_name: Hugging Face MuQ repository ID.
        layers: Hidden-state indices to average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds.
        model: Optional pre-loaded MuQ model.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 feature array on the 100 Hz hop grid.
    """
    return load_or_extract_2d_cached(
        audio_path,
        cache_dir=cache_dir,
        model_name=model_name,
        layers=layers,
        align_endpoint=align_endpoint,
        extractor=lambda: extract_muq_features_from_audio(
            audio_path,
            model_name=model_name,
            layers=layers,
            device=device,
            chunk_seconds=chunk_seconds,
            model=model,
            align_endpoint=align_endpoint,
        ),
    )


__all__ = [
    "extract_and_save_muq_features",
    "extract_and_save_omar_rq_features",
    "extract_chunked_ssl_from_audio",
    "extract_muq_features_from_audio",
    "extract_omar_rq_features_from_audio",
    "load_muq_model",
    "load_normalized_mono_audio",
    "load_omar_rq_model",
    "load_or_extract_2d_cached",
    "load_or_extract_muq_features_cached",
    "load_or_extract_omar_rq_features_cached",
    "muq_chunk_features",
    "omar_rq_chunk_features",
    "require_torch",
]
