"""MERT model loading, layer combination, chunked extraction, and caching."""

from __future__ import annotations

import contextlib
import importlib
import os
import pathlib
import typing

import numpy as np

from stepcovnet.core import audio_io, constants, disk_cache, mel_onset
from stepcovnet.ssl import cache as ssl_cache


def require_ssl_deps():
    """Import optional PyTorch/transformers dependencies for MERT extraction.

    Returns:
        Tuple ``(torch_module, transformers_module)``.

    Raises:
        ImportError: If torch or transformers is not installed.
    """
    try:
        import torch  # noqa: PLC0415

        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "MERT extraction requires optional dependencies. "
            "Install with: pip install '.[ssl]'"
        ) from exc
    return torch, transformers


def load_mert_model(model_name: str, device: str):
    """Load and cache a MERT model and processor from Hugging Face.

    Args:
        model_name: Hugging Face model id.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Tuple ``(model, processor)`` ready for inference.
    """

    def _load(target_dev: str):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _torch, transformers = ssl_cache.resolve_facade_hook(
            "require_ssl_deps", require_ssl_deps, "_require_ssl_deps"
        )()
        load_kwargs: dict[str, typing.Any] = {"trust_remote_code": True}
        pinned_rev = ssl_cache.MERT_MODEL_REVISIONS.get(model_name)
        if pinned_rev:
            load_kwargs["revision"] = pinned_rev
        processor = transformers.Wav2Vec2FeatureExtractor.from_pretrained(
            model_name,
            **load_kwargs,
        )
        model = transformers.AutoModel.from_pretrained(
            model_name,
            **load_kwargs,
        )
        model.eval()
        model.to(target_dev)
        return model, processor

    return ssl_cache.get_or_load_ssl_model(
        ssl_cache.SSL_BACKBONE_MERT,
        model_name,
        device,
        _load,
    )


def stack_mert_layers(layer_arrays: list[np.ndarray]) -> np.ndarray:
    """Per-layer standardize and stack MERT hidden states along a layer axis.

    Normalizing each layer across the hidden axis keeps all layers on a common
    scale for learnable softmax layer mixing (SUPERB protocol).

    Args:
        layer_arrays: Non-empty list of ``(time_steps, hidden_dim)`` arrays.

    Returns:
        Float32 array of shape ``(time_steps, n_layers, hidden_dim)``.

    Raises:
        ValueError: If ``layer_arrays`` is empty.
    """
    if not layer_arrays:
        raise ValueError("layer_arrays must be non-empty")
    normalized: list[np.ndarray] = []
    for arr in layer_arrays:
        x = np.asarray(arr, dtype=np.float32)
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True)
        normalized.append((x - mean) / np.maximum(std, 1e-6))
    return np.stack(normalized, axis=1).astype(np.float32)


def combine_mert_layers(layer_arrays: list[np.ndarray]) -> np.ndarray:
    """Average multiple MERT hidden-state layers after per-layer normalization.

    Normalizing each layer across the hidden axis prevents deeper layers with
    larger activation norms from drowning out early percussive layers.

    Args:
        layer_arrays: Non-empty list of ``(time_steps, hidden_dim)`` arrays.

    Returns:
        Float32 array of shape ``(time_steps, hidden_dim)``.

    Raises:
        ValueError: If ``layer_arrays`` is empty.
    """
    if not layer_arrays:
        raise ValueError("layer_arrays must be non-empty")
    if len(layer_arrays) == 1:
        return np.asarray(layer_arrays[0], dtype=np.float32)
    return np.mean(stack_mert_layers(layer_arrays), axis=1).astype(np.float32)


def mert_hidden_states_for_chunk(
    waveform: np.ndarray,
    *,
    model: typing.Any,
    processor: typing.Any,
    layer: int,
    device: str,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
) -> np.ndarray:
    """Run MERT on one waveform chunk and return single- or multi-layer states.

    Args:
        waveform: 1D float waveform at ssl_cache.MERT_SAMPLE_RATE.
        model: Loaded MERT model.
        processor: Matching Wav2Vec2 feature extractor.
        layer: Hidden-state layer index (0 = embedding output) used when
            ``layers`` is None.
        device: Torch device string.
        layers: Optional tuple of layer indices to layer-normalize and average
            (or stack when ``stack_layers`` is True).
        stack_layers: If True, return ``(time_steps, n_layers, hidden_dim)``
            instead of averaging layers.

    Returns:
        Hidden states with shape ``(time_steps, hidden_dim)`` (or
        ``(time_steps, n_layers, hidden_dim)`` when ``stack_layers`` is True),
        float32.

    Raises:
        ValueError: If any requested layer index is out of range.
    """
    selected = layers if layers is not None else (layer,)
    if not selected:
        raise ValueError("layers must be non-empty when provided")
    if waveform.size == 0:
        if stack_layers:
            return np.zeros(
                (0, len(selected), constants.MERT_HIDDEN_SIZE), dtype=np.float32
            )
        return np.zeros((0, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
    torch, _ = ssl_cache.resolve_facade_hook(
        "require_ssl_deps", require_ssl_deps, "_require_ssl_deps"
    )()
    inputs = processor(
        waveform,
        sampling_rate=ssl_cache.MERT_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs.input_values.to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    model_kwargs = {"input_values": input_values}
    if attention_mask is not None:
        model_kwargs["attention_mask"] = attention_mask
    with torch.no_grad():
        outputs = model(
            **model_kwargs,
            output_hidden_states=True,
            return_dict=True,
        )
    hidden_states = outputs.hidden_states
    extracted: list[np.ndarray] = []
    for idx in selected:
        if idx < 0 or idx >= len(hidden_states):
            raise ValueError(
                f"MERT layer index {idx} out of range (model has {len(hidden_states)} layers)"
            )
        extracted.append(hidden_states[idx].squeeze(0).cpu().numpy().astype(np.float32))
    if stack_layers:
        return stack_mert_layers(extracted)
    return combine_mert_layers(extracted)


def extract_mert_features_from_audio(
    audio_path: str,
    *,
    model_name: str = ssl_cache.DEFAULT_MERT_MODEL,
    layer: int = ssl_cache.DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Extract MERT hidden states from an audio file, resampled to the onset grid.

    Args:
        audio_path: Path to an audio file readable by librosa.
        model_name: Hugging Face MERT model id.
        layer: Hidden-state layer index to extract when ``layers`` is None.
        layers: Optional tuple of layer indices to normalize and combine/stack.
        stack_layers: If True, keep the layer axis ``(time, n_layers, dim)``.
        device: Torch device for inference.
        chunk_seconds: Maximum chunk length in seconds for long files.
        model: Optional pre-loaded MERT model (avoids reloading weights per file).
        processor: Optional matching feature extractor.

    Returns:
        Feature array on the HOP_COEFF grid with shape
        ``(time_steps, hidden_dim)`` or ``(time_steps, n_layers, hidden_dim)``.

    Raises:
        ValueError: If the audio file is empty.
    """
    waveform, _ = audio_io.load_audio(
        audio_path, sr=ssl_cache.MERT_SAMPLE_RATE, mono=True
    )
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path!r}")
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak

    if model is None or processor is None:
        model, processor = ssl_cache.resolve_facade_hook(
            "load_mert_model", load_mert_model, "_load_mert_model"
        )(model_name, device)
    chunk_samples = max(
        ssl_cache.MIN_MERT_CHUNK_SAMPLES,
        int(round(chunk_seconds * ssl_cache.MERT_SAMPLE_RATE)),
    )
    chunks: list[np.ndarray] = []
    for start in range(0, waveform.size, chunk_samples):
        chunk = waveform[start : start + chunk_samples]
        if 0 < chunk.size < ssl_cache.MIN_MERT_CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, ssl_cache.MIN_MERT_CHUNK_SAMPLES - chunk.size))
        chunks.append(
            ssl_cache.resolve_facade_hook(
                "mert_hidden_states_for_chunk",
                mert_hidden_states_for_chunk,
                "_mert_hidden_states_for_chunk",
            )(
                chunk,
                model=model,
                processor=processor,
                layer=layer,
                layers=layers,
                stack_layers=stack_layers,
                device=device,
            )
        )
    merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    n_frames = mel_onset.onset_frame_count(audio_path)
    if stack_layers:
        return ssl_cache.resample_stacked_features_to_frame_count(
            merged, n_frames, align_endpoint=align_endpoint
        )
    return ssl_cache.resample_features_to_frame_count(
        merged, n_frames, align_endpoint=align_endpoint
    )


def save_mert_features(
    features: np.ndarray,
    output_path: str,
    *,
    allow_3d: bool = False,
    save_fp16: bool = False,
) -> str:
    """Save MERT features to a ``.mert.npy`` file.

    Args:
        features: Array with shape ``(time_steps, feature_dim)``, or
            ``(time_steps, n_layers, feature_dim)`` when ``allow_3d`` is True.
        output_path: Destination ``.npy`` path.
        allow_3d: If True, permit 3D stacked multi-layer arrays.
        save_fp16: If True, cast to float16 on disk to halve cache size.

    Returns:
        The output path written.

    Raises:
        ValueError: If ``features`` has an unsupported rank.
    """
    valid_dims = (2, 3) if allow_3d else (2,)
    if features.ndim not in valid_dims:
        expected = "2D or 3D" if allow_3d else "2D (time, dim)"
        raise ValueError(f"features must be {expected}; got shape {features.shape!r}")
    out_path = pathlib.Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_dtype = np.float16 if save_fp16 else np.float32
    np.save(out_path, features.astype(target_dtype))
    return str(out_path)


def extract_and_save_mert_features(
    audio_path: str,
    output_path: str,
    *,
    model_name: str = ssl_cache.DEFAULT_MERT_MODEL,
    layer: int = ssl_cache.DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
    align_endpoint: bool = False,
) -> str:
    """Extract MERT features from audio and write them to disk.

    Args:
        audio_path: Source audio path.
        output_path: Destination ``.mert.npy`` path.
        model_name: Hugging Face MERT model id.
        layer: Hidden-state layer index when ``layers`` is None.
        layers: Optional tuple of layer indices to normalize and combine/stack.
        stack_layers: If True, save stacked ``(time, n_layers, dim)`` arrays.
        save_fp16: If True, save array as float16.
        device: Torch device for inference.
        chunk_seconds: Chunk length for long audio.
        model: Optional pre-loaded MERT model.
        processor: Optional matching feature extractor.
        align_endpoint: Forwarded to :func:`extract_mert_features_from_audio`.

    Returns:
        The output path written.
    """
    extract_kwargs: dict[str, object] = {
        "model_name": model_name,
        "layer": layer,
        "layers": layers,
        "stack_layers": stack_layers,
        "device": device,
        "chunk_seconds": chunk_seconds,
        "model": model,
        "processor": processor,
    }
    if align_endpoint:
        extract_kwargs["align_endpoint"] = True
    features = ssl_cache.resolve_facade_hook(
        "extract_mert_features_from_audio", extract_mert_features_from_audio
    )(audio_path, **extract_kwargs)
    return save_mert_features(
        features,
        output_path,
        allow_3d=stack_layers,
        save_fp16=save_fp16,
    )


def load_or_extract_mert_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = ssl_cache.DEFAULT_MERT_MODEL,
    layer: int = ssl_cache.DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    device: str = "cpu",
    chunk_seconds: float = ssl_cache.MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
    align_endpoint: bool = False,
) -> np.ndarray:
    """Load MERT features from an audio-hash cache, or extract and cache them.

    Args:
        audio_path: Path to an audio file readable by librosa.
        cache_dir: Directory for audio-hash-keyed ``.mert.npy`` files. When
            ``None``, caching is bypassed and features are extracted directly.
        model_name: Hugging Face MERT model id.
        layer: Hidden-state layer index when ``layers`` is None.
        layers: Optional tuple of layer indices to normalize and combine/stack.
        stack_layers: If True, keep the layer axis ``(time, n_layers, dim)``.
        device: Torch device for inference.
        chunk_seconds: Maximum chunk length in seconds for long files.
        model: Optional pre-loaded MERT model.
        processor: Optional matching feature extractor.
        align_endpoint: When True, align resampling endpoint to ``span_sec``.

    Returns:
        Float32 feature array on the HOP_COEFF grid.
    """
    cache_path: pathlib.Path | None = None
    expected_ndim = 3 if stack_layers else 2
    if cache_dir is not None and pathlib.Path(audio_path).is_file():
        with contextlib.suppress(OSError):
            cache_path = ssl_cache.mert_hash_cache_path(
                audio_path,
                cache_dir=cache_dir,
                model_name=model_name,
                layer=layer,
                layers=layers,
                stack_layers=stack_layers,
                align_endpoint=align_endpoint,
            )
            if cache_path.is_file():
                try:
                    cached = np.load(cache_path)
                    if (
                        isinstance(cached, np.ndarray)
                        and cached.ndim == expected_ndim
                        and cached.size > 0
                        and bool(np.all(np.isfinite(cached)))
                    ):
                        return cached.astype(np.float32, copy=False)
                except (OSError, ValueError):
                    pass

    extract_kwargs: dict[str, object] = {
        "model_name": model_name,
        "layer": layer,
        "layers": layers,
        "stack_layers": stack_layers,
        "device": device,
        "chunk_seconds": chunk_seconds,
        "model": model,
        "processor": processor,
    }
    if align_endpoint:
        extract_kwargs["align_endpoint"] = True
    features = ssl_cache.resolve_facade_hook(
        "extract_mert_features_from_audio", extract_mert_features_from_audio
    )(audio_path, **extract_kwargs)
    if cache_path is not None:
        with contextlib.suppress(OSError):
            ssl_cache.save_mert_features_atomic(
                features, cache_path, allow_3d=stack_layers
            )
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


__all__ = [
    "combine_mert_layers",
    "extract_and_save_mert_features",
    "extract_mert_features_from_audio",
    "load_mert_model",
    "load_or_extract_mert_features_cached",
    "mert_hidden_states_for_chunk",
    "require_ssl_deps",
    "save_mert_features",
    "stack_mert_layers",
]
