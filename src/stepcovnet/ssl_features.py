"""Self-supervised audio feature extraction and loading for onset training.

Provides offline MERT feature extraction (PyTorch + transformers) and numpy-based
loading/resampling aligned to the onset model frame grid (HOP_COEFF).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import typing

import librosa
import numpy as np
from scipy import interpolate

from stepcovnet import constants, mel_onset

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


def _require_ssl_deps():
    """Import optional PyTorch/transformers dependencies for MERT extraction.

    Returns:
        Tuple ``(torch_module, transformers_module)``.

    Raises:
        ImportError: If torch or transformers is not installed.
    """
    try:
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "MERT extraction requires optional dependencies. "
            "Install with: pip install '.[ssl]'"
        ) from exc
    return torch, transformers


def _load_mert_model(model_name: str, device: str):
    """Load a MERT model and processor from Hugging Face.

    Args:
        model_name: Hugging Face model id.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Tuple ``(model, processor)`` ready for inference.
    """
    torch, transformers = _require_ssl_deps()
    processor = transformers.Wav2Vec2FeatureExtractor.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model = transformers.AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model.eval()
    model.to(device)
    return model, processor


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


def _mert_hidden_states_for_chunk(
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
        waveform: 1D float waveform at MERT_SAMPLE_RATE.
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
    torch, _ = _require_ssl_deps()
    inputs = processor(
        waveform,
        sampling_rate=MERT_SAMPLE_RATE,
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
        outputs = model(**model_kwargs, output_hidden_states=True)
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
    model_name: str = DEFAULT_MERT_MODEL,
    layer: int = DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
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
    waveform, _ = librosa.load(audio_path, sr=MERT_SAMPLE_RATE, mono=True)
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path!r}")
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak

    if model is None or processor is None:
        model, processor = _load_mert_model(model_name, device)
    chunk_samples = max(
        MIN_MERT_CHUNK_SAMPLES, int(round(chunk_seconds * MERT_SAMPLE_RATE))
    )
    chunks: list[np.ndarray] = []
    for start in range(0, waveform.size, chunk_samples):
        chunk = waveform[start : start + chunk_samples]
        if 0 < chunk.size < MIN_MERT_CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, MIN_MERT_CHUNK_SAMPLES - chunk.size))
        chunks.append(
            _mert_hidden_states_for_chunk(
                chunk,
                model=model,
                processor=processor,
                layer=layer,
                layers=layers,
                stack_layers=stack_layers,
                device=device,
            )
        )
    if not chunks:
        n_layers = len(layers) if layers is not None else 1
        merged = (
            np.zeros((0, n_layers, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
            if stack_layers
            else np.zeros((0, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
        )
    elif len(chunks) == 1:
        merged = chunks[0]
    else:
        merged = np.concatenate(chunks, axis=0)

    n_frames = mel_onset.onset_frame_count(audio_path)
    if stack_layers:
        return resample_stacked_features_to_frame_count(merged, n_frames)
    return resample_features_to_frame_count(merged, n_frames)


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
    model_name: str = DEFAULT_MERT_MODEL,
    layer: int = DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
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

    Returns:
        The output path written.
    """
    features = extract_mert_features_from_audio(
        audio_path,
        model_name=model_name,
        layer=layer,
        layers=layers,
        stack_layers=stack_layers,
        device=device,
        chunk_seconds=chunk_seconds,
        model=model,
        processor=processor,
    )
    return save_mert_features(
        features,
        output_path,
        allow_3d=stack_layers,
        save_fp16=save_fp16,
    )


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


def load_or_extract_mert_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = DEFAULT_MERT_MODEL,
    layer: int = DEFAULT_MERT_LAYER,
    layers: tuple[int, ...] | None = None,
    stack_layers: bool = False,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
    processor: object = None,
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

    Returns:
        Float32 feature array on the HOP_COEFF grid.
    """
    cache_path: pathlib.Path | None = None
    expected_ndim = 3 if stack_layers else 2
    if cache_dir is not None and pathlib.Path(audio_path).is_file():
        with contextlib.suppress(OSError):
            cache_path = mert_hash_cache_path(
                audio_path,
                cache_dir=cache_dir,
                model_name=model_name,
                layer=layer,
                layers=layers,
                stack_layers=stack_layers,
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

    features = extract_mert_features_from_audio(
        audio_path,
        model_name=model_name,
        layer=layer,
        layers=layers,
        stack_layers=stack_layers,
        device=device,
        chunk_seconds=chunk_seconds,
        model=model,
        processor=processor,
    )
    if cache_path is not None:
        with contextlib.suppress(OSError):
            save_mert_features_atomic(features, cache_path, allow_3d=stack_layers)
    return features


def _require_torch():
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


def _load_omar_rq_model(model_name: str, device: str):
    """Load an OMAR-RQ model from Hugging Face via ``omar_rq``.

    Args:
        model_name: Hugging Face repository ID for an OMAR-RQ model.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Evaluated OMAR-RQ module placed on ``device``.

    Raises:
        ImportError: If ``omar-rq`` is not installed.
    """
    try:
        from omar_rq import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            get_model,
        )
    except ImportError as exc:
        raise ImportError(
            "OMAR-RQ extraction requires the optional 'omar-rq' package."
        ) from exc
    model = get_model(model_id=model_name, device=device)
    model.eval()
    return model


def _load_muq_model(model_name: str, device: str):
    """Load a MuQ model from Hugging Face via ``muq``.

    Args:
        model_name: Hugging Face repository ID for a MuQ model.
        device: Torch device string (for example ``cpu`` or ``cuda``).

    Returns:
        Evaluated MuQ module placed on ``device``.

    Raises:
        ImportError: If ``muq`` is not installed.
    """
    try:
        from muq import MuQ  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "MuQ extraction requires the optional 'muq' package."
        ) from exc
    model = MuQ.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model


def _load_normalized_mono_audio(audio_path: str, sample_rate: int) -> np.ndarray:
    """Load mono audio at ``sample_rate`` and peak-normalize non-silent tracks.

    Args:
        audio_path: Path to an audio file readable by librosa.
        sample_rate: Target resample rate in Hz.

    Returns:
        1-D float32 mono waveform array.

    Raises:
        ValueError: If the loaded audio file contains zero samples.
    """
    waveform, _ = librosa.load(audio_path, sr=int(sample_rate), mono=True)
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path!r}")
    peak = float(np.max(np.abs(waveform)))
    if peak > 0.0:
        waveform = waveform / peak
    return np.asarray(waveform, dtype=np.float32)


def _extract_chunked_ssl_from_audio(
    audio_path: str,
    *,
    sample_rate: int,
    min_chunk_samples: int,
    chunk_seconds: float,
    chunk_fn: typing.Callable[[np.ndarray], np.ndarray],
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
    waveform = _load_normalized_mono_audio(audio_path, sample_rate)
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
    return resample_features_to_frame_count(merged, n_frames)


def _omar_rq_chunk_features(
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
    torch = _require_torch()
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
    return combine_mert_layers(layer_arrays)


def _muq_chunk_features(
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
    torch = _require_torch()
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
    return combine_mert_layers(layer_arrays)


def extract_omar_rq_features_from_audio(
    audio_path: str,
    *,
    model_name: str = OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_OMAR_RQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
) -> np.ndarray:
    """Extract OMAR-RQ features from an audio file resampled to the 100 Hz hop grid.

    Args:
        audio_path: Path to an audio file readable by librosa.
        model_name: Hugging Face OMAR-RQ repository ID.
        layers: Conformer block indices to layer-normalize and average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds for bounded memory on long files.
        model: Optional pre-loaded OMAR-RQ model instance.

    Returns:
        Float32 array on the HOP_COEFF grid with shape ``(time_steps, dim)``.
    """
    loaded_model = (
        model if model is not None else _load_omar_rq_model(model_name, device)
    )
    model_sr = int(getattr(loaded_model, "sr", OMAR_RQ_SAMPLE_RATE))
    return _extract_chunked_ssl_from_audio(
        audio_path,
        sample_rate=model_sr,
        min_chunk_samples=MIN_OMAR_RQ_CHUNK_SAMPLES,
        chunk_seconds=chunk_seconds,
        chunk_fn=lambda chunk: _omar_rq_chunk_features(
            chunk, model=loaded_model, layers=layers, device=device
        ),
    )


def extract_muq_features_from_audio(
    audio_path: str,
    *,
    model_name: str = MUQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_MUQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
) -> np.ndarray:
    """Extract MuQ hidden states from an audio file resampled to the 100 Hz hop grid.

    Args:
        audio_path: Path to an audio file readable by librosa.
        model_name: Hugging Face MuQ repository ID.
        layers: Hidden-state indices to layer-normalize and average.
        device: Torch device string for inference.
        chunk_seconds: Chunk duration in seconds for bounded memory on long files.
        model: Optional pre-loaded MuQ model instance.

    Returns:
        Float32 array on the HOP_COEFF grid with shape ``(time_steps, dim)``.
    """
    loaded_model = model if model is not None else _load_muq_model(model_name, device)
    return _extract_chunked_ssl_from_audio(
        audio_path,
        sample_rate=MUQ_SAMPLE_RATE,
        min_chunk_samples=MIN_MUQ_CHUNK_SAMPLES,
        chunk_seconds=chunk_seconds,
        chunk_fn=lambda chunk: _muq_chunk_features(
            chunk, model=loaded_model, layers=layers, device=device
        ),
    )


def extract_and_save_omar_rq_features(
    audio_path: str,
    output_path: str,
    *,
    model_name: str = OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_OMAR_RQ_LAYERS,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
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
    )
    return save_mert_features(features, output_path, save_fp16=save_fp16)


def extract_and_save_muq_features(
    audio_path: str,
    output_path: str,
    *,
    model_name: str = MUQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_MUQ_LAYERS,
    save_fp16: bool = False,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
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
    )
    return save_mert_features(features, output_path, save_fp16=save_fp16)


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


def _load_or_extract_2d_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None,
    model_name: str,
    layers: tuple[int, ...],
    extractor: typing.Callable[[], np.ndarray],
) -> np.ndarray:
    """Read a valid float32 cache entry if present, else compute and store.

    Args:
        audio_path: Path to the source audio file.
        cache_dir: Optional directory for SHA-256 keyed ``.npy`` caches.
        model_name: Model repository identifier included in the cache key.
        layers: Extracted layer indices included in the cache key.
        extractor: Zero-argument callable computing ``(time, dim)`` features on miss.

    Returns:
        Float32 2-D feature array ``(time, dim)``.
    """
    cache_path: pathlib.Path | None = None
    if cache_dir is not None and pathlib.Path(audio_path).is_file():
        with contextlib.suppress(OSError):
            cache_path = mert_hash_cache_path(
                audio_path,
                cache_dir=cache_dir,
                model_name=model_name,
                layers=layers,
                stack_layers=False,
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
            save_mert_features_atomic(features, cache_path, allow_3d=False)
    return features


def load_or_extract_omar_rq_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = OMAR_RQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_OMAR_RQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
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

    Returns:
        Float32 feature array on the 100 Hz hop grid.
    """
    return _load_or_extract_2d_cached(
        audio_path,
        cache_dir=cache_dir,
        model_name=model_name,
        layers=layers,
        extractor=lambda: extract_omar_rq_features_from_audio(
            audio_path,
            model_name=model_name,
            layers=layers,
            device=device,
            chunk_seconds=chunk_seconds,
            model=model,
        ),
    )


def load_or_extract_muq_features_cached(
    audio_path: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    model_name: str = MUQ_MODEL_ID,
    layers: tuple[int, ...] = DEFAULT_MUQ_LAYERS,
    device: str = "cpu",
    chunk_seconds: float = MERT_CHUNK_SECONDS,
    model: object = None,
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

    Returns:
        Float32 feature array on the 100 Hz hop grid.
    """
    return _load_or_extract_2d_cached(
        audio_path,
        cache_dir=cache_dir,
        model_name=model_name,
        layers=layers,
        extractor=lambda: extract_muq_features_from_audio(
            audio_path,
            model_name=model_name,
            layers=layers,
            device=device,
            chunk_seconds=chunk_seconds,
            model=model,
        ),
    )


def load_or_extract_ssl_features_cached(
    audio_path: str,
    *,
    cache_suffix: str,
    cache_dir: str | pathlib.Path | None = None,
    mert_layers: tuple[int, ...] | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Dispatch SHA-256 cached SSL extraction by ``cache_suffix`` backbone.

    Args:
        audio_path: Path to the source audio file.
        cache_suffix: Cache suffix selecting the SSL backbone (``omar_rq``,
            ``muq``, or MERT).
        cache_dir: Optional SHA-256 cache directory override.
        mert_layers: Layer indices used when ``cache_suffix`` maps to MERT.
        device: Torch device string when extraction is required.

    Returns:
        Float32 2-D array ``(time_steps, dim)`` on the 100 Hz hop grid.
    """
    backbone = infer_ssl_backbone_from_suffix(cache_suffix)
    if backbone == SSL_BACKBONE_OMAR_RQ:
        return load_or_extract_omar_rq_features_cached(
            audio_path,
            cache_dir=cache_dir,
            device=device,
        )
    if backbone == SSL_BACKBONE_MUQ:
        return load_or_extract_muq_features_cached(
            audio_path,
            cache_dir=cache_dir,
            device=device,
        )
    return load_or_extract_mert_features_cached(
        audio_path,
        cache_dir=cache_dir,
        layers=mert_layers,
        device=device,
    )
