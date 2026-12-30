"""Beat-phase-synced 48-slot 4-stem (HDemucs) onset, sustain, and decay features.

Extracts 24-channel ``(n_beats, 48, 24)`` ``float16`` ``*.stems48.npy``
tensors from ``torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS`` separated stems
(``drums``, ``bass``, ``other``, ``vocals``) at ``sr=22050``, ``hop_length=64``
(~2.9 ms).
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
import threading
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as nn_func

from stepcovnet.core import audio_io
from stepcovnet.slot48 import spectral48
from stepcovnet.ssl import cache as ssl_cache

_LOGGER = logging.getLogger(__name__)
STEMS48_SR = 22050
STEMS48_SEP_SR = 44100
STEMS48_HOP_LENGTH = 64
STEMS48_N_FFT_SHARP = 512
STEMS48_N_FFT_HARM = 2048
STEMS48_N_MELS = 8
STEMS48_N_SLOTS = 48
STEMS48_N_STEMS = 4
STEMS48_CHANNELS_PER_STEM = 6
STEMS48_FEATURE_DIM = STEMS48_N_STEMS * STEMS48_CHANNELS_PER_STEM
STEMS48_CACHE_SUFFIX = ".stems48.npy"
STEMS48_NAMES = ("drums", "bass", "other", "vocals")
_IMPULSE_CHANNEL_INDICES = tuple(
    s * STEMS48_CHANNELS_PER_STEM + ch
    for s in range(STEMS48_N_STEMS)
    for ch in (1, 2, 3, 4)
)

# Full-bandwidth 44.1 kHz stem features (36 channels: 24 4-stem channels at
# native 44.1 kHz + 12 drum-subband channels splitting drums into kick/808
# <250 Hz, snare/mid 250-5500 Hz, and hi-hat/air 5500-16000 Hz).
STEMS48_44K_SR = 44100
STEMS48_44K_HOP_LENGTH = 128
STEMS48_44K_N_FFT_SHARP = 1024
STEMS48_44K_N_FFT_HARM = 4096
STEMS48_44K_N_MELS = 16
STEMS48_44K_DRUM_BANDS: tuple[tuple[float, float], ...] = (
    (30.0, 250.0),
    (250.0, 5500.0),
    (5500.0, 16000.0),
)
STEMS48_44K_DRUM_CHANNELS_PER_BAND = 4
STEMS48_44K_DRUM_SUBBAND_CHANNELS = (
    len(STEMS48_44K_DRUM_BANDS) * STEMS48_44K_DRUM_CHANNELS_PER_BAND
)
STEMS48_44K_FEATURE_DIM = STEMS48_FEATURE_DIM + STEMS48_44K_DRUM_SUBBAND_CHANNELS
STEMS48_44K_CACHE_SUFFIX = ".stems48_44k.npy"
STEMS48_44K_IMPULSE_CHANNEL_INDICES: tuple[int, ...] = _IMPULSE_CHANNEL_INDICES + tuple(
    STEMS48_FEATURE_DIM + b * STEMS48_44K_DRUM_CHANNELS_PER_BAND + ch
    for b in range(len(STEMS48_44K_DRUM_BANDS))
    for ch in (1, 2)
)

_HDEMUCS_LOCK = threading.Lock()
_HDEMUCS_CACHE: dict[str, torch.nn.Module] = {}
_TORCHAUDIO_MAX_RESAMPLE_RATIO = 512
_HDEMUCS_VRAM_HEADROOM_BYTES = 1536 * 1024 * 1024
_HDEMUCS_BYTES_PER_10S_CHUNK = 800 * 1024 * 1024


def _optional_torchaudio() -> Any | None:
    """Import optional ``torchaudio`` lazily so CI environments without it stay green."""
    try:
        import torchaudio  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    return torchaudio


def _resample_tensor(wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Resample ``(..., N)`` waveform tensor via torchaudio or librosa fallback."""
    src_sr = int(orig_sr)
    dst_sr = int(target_sr)
    ta = _optional_torchaudio()
    # Coprime / high-ratio sample rates (e.g., 44099 -> 44100 Hz, gcd=1) make
    # torchaudio.functional.resample allocate a huge polyphase filterbank (>12 GiB).
    max_ratio = max(src_sr, dst_sr) // math.gcd(src_sr, dst_sr)
    if ta is not None and max_ratio <= _TORCHAUDIO_MAX_RESAMPLE_RATIO:
        return ta.functional.resample(wav_t, src_sr, dst_sr)
    arr = wav_t.detach().cpu().numpy().astype(np.float32, copy=False)
    res = librosa.resample(arr, orig_sr=src_sr, target_sr=dst_sr, axis=-1)
    return torch.from_numpy(np.ascontiguousarray(res, dtype=np.float32)).to(
        device=wav_t.device, dtype=wav_t.dtype
    )


def _load_hdemucs(device: torch.device) -> torch.nn.Module:
    """Return cached ``HDEMUCS_HIGH_MUSDB_PLUS`` model on ``device``."""
    key = str(device)
    with _HDEMUCS_LOCK:
        model = _HDEMUCS_CACHE.get(key)
    if model is None:
        ta = _optional_torchaudio()
        if ta is None:
            raise ImportError(
                "torchaudio is required for HDemucs 4-stem separation; "
                "install torchaudio to extract or infer stems48 features."
            )
        bundle = ta.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
        model = bundle.get_model().to(device=device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        with _HDEMUCS_LOCK:
            _HDEMUCS_CACHE[key] = model
    else:
        model = model.to(device=device)
    return model


def preload_hdemucs(device: torch.device | str) -> torch.nn.Module:
    """Warm and return the cached ``HDEMUCS_HIGH_MUSDB_PLUS`` model on ``device``."""
    return _load_hdemucs(torch.device(device))


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a CUDA/cuFFT/cuBLAS out-of-memory error."""
    return spectral48.is_cuda_oom_error(exc)


def _resolve_hdemucs_batch_size(
    device: torch.device,
    requested: int,
    *,
    seg_samples: int,
) -> int:
    """Cap HDemucs chunk ``batch_size`` proactively from live free CUDA VRAM."""
    req = max(1, int(requested))
    if device.type != "cuda" or not torch.cuda.is_available():
        return req
    torch.cuda.empty_cache()
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    cached_unused = max(
        0,
        int(torch.cuda.memory_reserved(device))
        - int(torch.cuda.memory_allocated(device)),
    )
    avail_bytes = int(free_bytes) + cached_unused
    chunk_scale = max(0.25, float(seg_samples) / float(10 * STEMS48_SEP_SR))
    per_chunk_bytes = int(round(_HDEMUCS_BYTES_PER_10S_CHUNK * chunk_scale))
    budget = avail_bytes - _HDEMUCS_VRAM_HEADROOM_BYTES
    if budget <= 0:
        return 1
    return max(1, min(req, budget // max(1, per_chunk_bytes)))


def _load_stereo_44k(audio_path: str | os.PathLike[str]) -> np.ndarray:
    """Load audio file as ``(2, N)`` float32 waveform at 44.1 kHz."""
    path_str = os.fspath(audio_path)
    try:
        data, loaded_sr = sf.read(path_str, dtype="float32", always_2d=True)
        stereo = data.T  # (C, N)
        src_sr = int(loaded_sr)
    except (sf.SoundFileError, OSError, RuntimeError, ValueError):
        y_arr, loaded_sr = audio_io.load_audio(path_str, sr=STEMS48_SEP_SR, mono=False)
        stereo = np.asarray(y_arr, dtype=np.float32)
        if stereo.ndim == 1:
            stereo = stereo[None, :]
        src_sr = int(loaded_sr)
    if stereo.shape[0] == 1:
        stereo = np.repeat(stereo, 2, axis=0)
    elif stereo.shape[0] > 2:
        stereo = stereo[:2]
    if src_sr != STEMS48_SEP_SR and stereo.shape[1] > 0:
        wav_t = torch.from_numpy(np.ascontiguousarray(stereo))
        wav_t = _resample_tensor(wav_t, src_sr, STEMS48_SEP_SR)
        stereo = wav_t.numpy()
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _to_stereo_44k(y: np.ndarray, sr: int) -> np.ndarray:
    """Normalize arbitrary mono/stereo waveform ``y`` at ``sr`` to ``(2, N_44k)``."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2:
        if arr.shape[0] not in (1, 2) and arr.shape[1] in (1, 2):
            arr = arr.T
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 2, axis=0)
        elif arr.shape[0] > 2:
            arr = arr[:2]
    else:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")
    if int(sr) != STEMS48_SEP_SR and arr.shape[1] > 0:
        wav_t = torch.from_numpy(np.ascontiguousarray(arr))
        wav_t = _resample_tensor(wav_t, int(sr), STEMS48_SEP_SR)
        arr = wav_t.numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def separate_four_stems(
    wav_44k: torch.Tensor,
    device: torch.device,
    *,
    segment_sec: float = 10.0,
    overlap: float = 0.1,
    batch_size: int = 8,
) -> torch.Tensor:
    """Separate stereo 44.1 kHz audio into 4 mono stems ``(4, N)`` via HDemucs.

    Args:
        wav_44k: Stereo tensor of shape ``(2, N)`` at 44.1 kHz.
        device: Torch compute device (CUDA or CPU).
        segment_sec: Chunk length in seconds for overlap-add inference.
        overlap: Fractional overlap between adjacent chunks in ``[0, 0.5)``.
        batch_size: Maximum number of chunks per batched forward pass.

    Returns:
        Mono stem waveforms tensor of shape ``(4, N)`` on ``device`` in order
        ``(drums, bass, other, vocals)``. Returns exact zeros on silent input.
    """
    n_samples = int(wav_44k.shape[-1])
    if n_samples == 0 or float(wav_44k.abs().max().item()) < 1e-6:
        return torch.zeros(
            (STEMS48_N_STEMS, n_samples), device=device, dtype=torch.float32
        )

    if device.type == "cuda":
        ssl_cache.offload_ssl_models_to_cpu()
    model = _load_hdemucs(device)
    try:
        wav_dev = wav_44k.to(device=device, dtype=torch.float32)
        seg_samples = max(
            STEMS48_SEP_SR, int(round(float(segment_sec) * STEMS48_SEP_SR))
        )
        stride = max(1, int(round(seg_samples * (1.0 - float(overlap)))))

        def _run_batch(chunks_t: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out_t = model(chunks_t)
                else:
                    out_t = model(chunks_t)
            return out_t.to(dtype=torch.float32).mean(dim=2)  # (B, 4, seg)

        if n_samples <= seg_samples:
            pad_len = max(0, STEMS48_SEP_SR - n_samples)
            chunk = nn_func.pad(wav_dev, (0, pad_len)) if pad_len > 0 else wav_dev
            stems = _run_batch(chunk.unsqueeze(0)).squeeze(0)[:, :n_samples]
            return stems

        starts = list(range(0, max(1, n_samples - seg_samples + 1), stride))
        if starts[-1] + seg_samples < n_samples:
            starts.append(n_samples - seg_samples)

        out_acc = torch.zeros(
            (STEMS48_N_STEMS, n_samples), device=device, dtype=torch.float32
        )
        weight_acc = torch.zeros((n_samples,), device=device, dtype=torch.float32)
        # Linear triangular fade window preserves exact unity sum on overlapped seams.
        fade_len = max(1, seg_samples // 10)
        win = torch.ones((seg_samples,), device=device, dtype=torch.float32)
        ramp = torch.linspace(0.0, 1.0, steps=fade_len + 2, device=device)[1:-1]
        win[:fade_len] = ramp
        win[-fade_len:] = ramp.flip(0)

        bs = _resolve_hdemucs_batch_size(
            device, int(batch_size), seg_samples=seg_samples
        )
        i = 0
        while i < len(starts):
            batch_starts = starts[i : i + bs]
            chunks = torch.stack(
                [wav_dev[:, st : st + seg_samples] for st in batch_starts], dim=0
            )
            try:
                preds = _run_batch(chunks)  # (B, 4, seg_samples)
            except RuntimeError as exc:
                if not (bs > 1 and _is_cuda_oom_error(exc)):
                    raise
                del chunks
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            for j, st in enumerate(batch_starts):
                w_cur = win.clone()
                if st == 0:
                    w_cur[:fade_len] = 1.0
                if st + seg_samples >= n_samples:
                    w_cur[-fade_len:] = 1.0
                out_acc[:, st : st + seg_samples] += preds[j] * w_cur.unsqueeze(0)
                weight_acc[st : st + seg_samples] += w_cur
            i += len(batch_starts)

        return out_acc / weight_acc.clamp_min(1e-8).unsqueeze(0)
    finally:
        if device.type == "cuda":
            model.to(device="cpu")
            torch.cuda.empty_cache()


def _compute_stem_6ch_features(
    stem_mono: torch.Tensor,
    *,
    sr: int,
    hop_length: int,
    n_fft_sharp: int,
    n_fft_harm: int,
    n_mels: int,
    med_mix_rms: float,
    med_mix_flux_sharp: float,
    med_mix_flux_harm: float,
    mel_fb_sharp: torch.Tensor,
    mel_fb_harm: torch.Tensor,
    win_sharp: torch.Tensor,
    win_harm: torch.Tensor,
    n_frames: int,
    keep_pow_s: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute 5 normalized channels, raw RMS, and optional sharp power STFT."""
    pad = n_fft_sharp // 2
    y_sq_pad = nn_func.pad(stem_mono * stem_mono, (pad, pad)).view(1, 1, -1)
    rms_raw = torch.sqrt(
        nn_func.avg_pool1d(
            y_sq_pad, kernel_size=n_fft_sharp, stride=hop_length
        ).clamp_min(0.0)
    ).view(-1)
    if int(rms_raw.shape[0]) < n_frames:
        rms_raw = nn_func.pad(rms_raw, (0, n_frames - int(rms_raw.shape[0])))
    else:
        rms_raw = rms_raw[:n_frames]
    log_rms = torch.log1p(torch.clamp(rms_raw / max(med_mix_rms, 1e-8), min=0.0))

    stft_s = torch.stft(
        stem_mono,
        n_fft=n_fft_sharp,
        hop_length=hop_length,
        win_length=n_fft_sharp,
        window=win_sharp,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    pow_s = stft_s.abs().square()
    del stft_s
    mel_s = torch.matmul(mel_fb_sharp, pow_s).transpose(0, 1)[:n_frames]
    ret_pow_s: torch.Tensor | None = pow_s if keep_pow_s else None
    del pow_s
    if int(mel_s.shape[0]) < n_frames:
        mel_s = nn_func.pad(mel_s, (0, 0, 0, n_frames - int(mel_s.shape[0])))
    lm_s = torch.log1p(
        torch.clamp(mel_s, min=0.0) * (float(n_mels) / max(med_mix_flux_sharp, 1e-12))
    )
    lm_s_prev = torch.cat([lm_s[:1], lm_s[:-1]], dim=0)
    flux_sharp = torch.clamp(lm_s - lm_s_prev, min=0.0).mean(dim=1)

    stft_h = torch.stft(
        stem_mono,
        n_fft=n_fft_harm,
        hop_length=hop_length,
        win_length=n_fft_harm,
        window=win_harm,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    pow_h = stft_h.abs().square()
    del stft_h
    mel_h = torch.matmul(mel_fb_harm, pow_h).transpose(0, 1)[:n_frames]
    del pow_h
    if int(mel_h.shape[0]) < n_frames:
        mel_h = nn_func.pad(mel_h, (0, 0, 0, n_frames - int(mel_h.shape[0])))
    lm_h = torch.log1p(
        torch.clamp(mel_h, min=0.0) * (float(n_mels) / max(med_mix_flux_harm, 1e-12))
    )
    lm_h_prev = torch.cat([lm_h[:1], lm_h[:-1]], dim=0)
    flux_harm = torch.clamp(lm_h - lm_h_prev, min=0.0).mean(dim=1)

    rms_prev = torch.cat([log_rms[:1], log_rms[:-1]], dim=0)
    rms_pos_diff = torch.clamp(log_rms - rms_prev, min=0.0)
    rms_neg_diff = torch.clamp(rms_prev - log_rms, min=0.0)
    stacked = torch.stack(
        [log_rms, flux_sharp, flux_harm, rms_pos_diff, rms_neg_diff], dim=1
    )
    return stacked, rms_raw, ret_pow_s


def _compute_drum_subband_features(
    drums_pow_s: torch.Tensor,
    *,
    sr: int,
    n_fft_sharp: int,
    n_frames: int,
    bands: tuple[tuple[float, float], ...] = STEMS48_44K_DRUM_BANDS,
) -> torch.Tensor:
    """Compute 12-channel kick/snare/hi-hat sub-band features from drums STFT power.

    For each drum frequency band (kick ``30-250 Hz``, snare/body ``250-5500 Hz``,
    hi-hat/air ``5500-16000 Hz``), computes 4 channels:
        * ``0``: Song-normalized ``log1p`` band energy.
        * ``1``: Positive band spectral-flux onset (bin-level positive diff).
        * ``2``: Positive temporal log-energy attack diff.
        * ``3``: Instantaneous amplitude ratio within the drum stem.

    Args:
        drums_pow_s: Sharp STFT power tensor ``(n_bins, T)`` of the drums stem.
        sr: Analysis sample rate in Hz.
        n_fft_sharp: Sharp STFT FFT size.
        n_frames: Expected output frame count ``T``.
        bands: Tuple of ``(f_low_hz, f_high_hz)`` band ranges.

    Returns:
        Float32 tensor of shape ``(n_frames, 4 * len(bands))``.
    """
    mat_np = spectral48._cached_band_mask_matrix(int(sr), int(n_fft_sharp), bands)
    mat = torch.from_numpy(mat_np).to(device=drums_pow_s.device, dtype=torch.float32)
    pow_trim = drums_pow_s[:, :n_frames]
    if int(pow_trim.shape[1]) < n_frames:
        pow_trim = nn_func.pad(pow_trim, (0, n_frames - int(pow_trim.shape[1])))

    band_pow = torch.matmul(mat, pow_trim).transpose(0, 1)  # (T, B)
    pow_sum = band_pow.sum(dim=1)
    pos = pow_sum > 1e-12
    med = float(torch.median(pow_sum[pos]).item()) if bool(pos.any().item()) else 1.0
    scale = float(len(bands)) / max(med, 1e-12)
    log_band_e = torch.log1p(torch.clamp(band_pow, min=0.0) * scale)
    log_e_prev = torch.cat([log_band_e[:1], log_band_e[:-1]], dim=0)
    pos_e_diff = torch.clamp(log_band_e - log_e_prev, min=0.0)

    # Bin-level log-power flux aggregated per drum band (captures tonal/hat attacks
    # even when broadband energy stays elevated).
    log_bins = torch.log1p(torch.clamp(pow_trim, min=0.0) * scale)
    log_bins_prev = torch.cat([log_bins[:, :1], log_bins[:, :-1]], dim=1)
    bin_flux = torch.clamp(log_bins - log_bins_prev, min=0.0)
    band_counts = mat.sum(dim=1, keepdim=True).clamp_min(1.0)
    band_flux = torch.matmul(mat / band_counts, bin_flux).transpose(0, 1)

    band_amp = torch.sqrt(torch.clamp(band_pow, min=0.0))
    amp_sum = band_amp.sum(dim=1, keepdim=True).clamp_min(1e-6)
    band_ratio = band_amp / amp_sum

    cols: list[torch.Tensor] = []
    for b_idx in range(len(bands)):
        cols.append(log_band_e[:, b_idx : b_idx + 1])
        cols.append(band_flux[:, b_idx : b_idx + 1])
        cols.append(pos_e_diff[:, b_idx : b_idx + 1])
        cols.append(band_ratio[:, b_idx : b_idx + 1])
    return torch.cat(cols, dim=1)


def impulse_channels_for_stems48_dim(feature_dim: int) -> tuple[int, ...]:
    """Return impulse channel indices for 22k (24-ch) or 44.1 kHz (36-ch) stems48."""
    if int(feature_dim) == STEMS48_44K_FEATURE_DIM:
        return STEMS48_44K_IMPULSE_CHANNEL_INDICES
    return _IMPULSE_CHANNEL_INDICES


_ACCOMP_HPSS48_FEATURE_DIM = 4
_ACCOMP_HPSS48_IMPULSE_INDICES: tuple[int, ...] = (0, 1, 2)
_SUPERFLUX48_FEATURE_DIM = 4
_SUPERFLUX48_IMPULSE_INDICES: tuple[int, ...] = (0, 1, 2, 3)


def impulse_channels_for_transient_dim(transient_dim: int) -> tuple[int, ...]:
    """Return impulse channel indices for combined Stage-1 transient streams.

    Supports 22.05 kHz spectral48 (32), 44.1 kHz spectral48_44k (48), 22.05 kHz
    spectral48+stems48 (56), 44.1 kHz spectral48_44k+stems48_44k (84),
    44.1 kHz spectral48_44k+stems48_44k+accomp_hpss48 (88), and
    44.1 kHz spectral48_44k+stems48_44k+accomp_hpss48+superflux48 (92).
    """
    dim = int(transient_dim)
    if dim == spectral48.SPECTRAL48_FEATURE_DIM:
        return spectral48.impulse_channels_for_spectral48_dim(dim)
    if dim == spectral48.SPECTRAL48_44K_FEATURE_DIM:
        return spectral48.SPECTRAL48_44K_IMPULSE_CHANNEL_INDICES
    if dim == spectral48.SPECTRAL48_FEATURE_DIM + STEMS48_FEATURE_DIM:
        sp = spectral48.impulse_channels_for_spectral48_dim(
            spectral48.SPECTRAL48_FEATURE_DIM
        )
        st = tuple(
            spectral48.SPECTRAL48_FEATURE_DIM + c for c in _IMPULSE_CHANNEL_INDICES
        )
        return sp + st
    dim_84 = spectral48.SPECTRAL48_44K_FEATURE_DIM + STEMS48_44K_FEATURE_DIM
    dim_88 = dim_84 + _ACCOMP_HPSS48_FEATURE_DIM
    dim_92 = dim_88 + _SUPERFLUX48_FEATURE_DIM
    if dim in (dim_84, dim_88, dim_92):
        sp = spectral48.SPECTRAL48_44K_IMPULSE_CHANNEL_INDICES
        st = tuple(
            spectral48.SPECTRAL48_44K_FEATURE_DIM + c
            for c in STEMS48_44K_IMPULSE_CHANNEL_INDICES
        )
        if dim == dim_84:
            return sp + st
        ah = tuple(dim_84 + c for c in _ACCOMP_HPSS48_IMPULSE_INDICES)
        if dim == dim_88:
            return sp + st + ah
        sf = tuple(dim_88 + c for c in _SUPERFLUX48_IMPULSE_INDICES)
        return sp + st + ah + sf
    return ()


_LAST_SEP_LOCK = threading.Lock()
_LAST_SEP_CACHE: tuple[tuple[str, int, int, str], np.ndarray, np.ndarray] | None = None


def clear_stems_separation_cache() -> None:
    """Drop the single-song 44.1 kHz HDemucs separation cache."""
    global _LAST_SEP_CACHE
    with _LAST_SEP_LOCK:
        _LAST_SEP_CACHE = None


def release_hdemucs_cache() -> int:
    """Clear cached HDemucs stem-separation models and waveform separation cache."""
    with _HDEMUCS_LOCK:
        cleared = len(_HDEMUCS_CACHE)
        _HDEMUCS_CACHE.clear()
    clear_stems_separation_cache()
    return cleared


def _audio_file_cache_key(
    audio_path: str | os.PathLike[str],
    device_type: str,
) -> tuple[str, int, int, str] | None:
    try:
        p = pathlib.Path(audio_path).resolve()
        st = p.stat()
    except OSError:
        return None
    return (str(p), int(st.st_mtime_ns), int(st.st_size), str(device_type))


def load_or_separate_four_stems(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = STEMS48_SEP_SR,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.device] | None:
    """Load or separate 44.1 kHz ``(drums, bass, other, vocals)`` stems with single-song cache.

    Returns ``None`` on empty or silent audio, otherwise ``(mix_44k_t, stems_44k, target_dev)``
    where ``mix_44k_t`` has shape ``(N,)`` and ``stems_44k`` has shape ``(4, N)``.
    """
    global _LAST_SEP_CACHE
    if device is None:
        target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device(device)
    if target_dev.type not in ("cuda", "cpu"):
        target_dev = torch.device("cpu")

    cache_key = (
        _audio_file_cache_key(audio_path, target_dev.type) if y is None else None
    )
    cached_hit: tuple[np.ndarray, np.ndarray] | None = None
    if cache_key is not None:
        with _LAST_SEP_LOCK:
            if _LAST_SEP_CACHE is not None and _LAST_SEP_CACHE[0] == cache_key:
                cached_hit = (_LAST_SEP_CACHE[1], _LAST_SEP_CACHE[2])
    if cached_hit is not None:
        if target_dev.type == "cuda":
            ssl_cache.offload_ssl_models_to_cpu()
        mix_44k_np, stems_44k_np = cached_hit
        stems_44k = torch.from_numpy(stems_44k_np).to(
            device=target_dev, dtype=torch.float32
        )
        mix_44k_t = torch.from_numpy(mix_44k_np).to(
            device=target_dev, dtype=torch.float32
        )
        return mix_44k_t, stems_44k, target_dev

    if y is None:
        stereo_44k = _load_stereo_44k(audio_path)
    else:
        stereo_44k = _to_stereo_44k(y, int(sr) if y_sr is None else int(y_sr))

    if stereo_44k.size == 0 or float(np.max(np.abs(stereo_44k))) < 1e-6:
        return None

    wav_44k_t = torch.from_numpy(stereo_44k).to(device=target_dev, dtype=torch.float32)
    stems_44k = separate_four_stems(wav_44k_t, target_dev, batch_size=int(batch_chunks))
    mix_44k_t = wav_44k_t.mean(dim=0)
    del wav_44k_t
    if cache_key is not None:
        with _LAST_SEP_LOCK:
            _LAST_SEP_CACHE = (
                cache_key,
                mix_44k_t.detach().cpu().numpy(),
                stems_44k.detach().cpu().numpy(),
            )
    if target_dev.type == "cuda":
        torch.cuda.empty_cache()
    return mix_44k_t, stems_44k, target_dev


def extract_stems48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = STEMS48_SR,
    hop_length: int = STEMS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
    fullband: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-stem frame features at ``sr / hop_length`` Hz.

    Legacy 22.05 kHz (``fullband=False``, 24 channels @ 22.05 kHz):
        6 channels per stem (``drums``, ``bass``, ``other``, ``vocals``):
        ``log_rms``, ``flux_sharp``, ``flux_harm``, ``rms_pos_diff``,
        ``rms_neg_diff``, ``stem_rms_ratio``.

    Full-bandwidth 44.1 kHz (``fullband=True``, 36 channels @ 44.1 kHz):
        Keeps HDemucs stems at native 44.1 kHz (16-mel sharp/harm STFTs) and
        appends 12 drum-subband channels (``30-250 Hz`` kick/808, ``250-5500 Hz``
        snare/body, ``5500-16000 Hz`` hi-hat/air; 4 ch each).

    All channels are strictly ``0.0`` on silent audio.

    Args:
        audio_path: Input audio file path.
        sr: Target analysis sample rate in Hz (default 22050, or 44100 fullband).
        hop_length: STFT hop length in samples (default 64, or 128 fullband).
        y: Optional preloaded waveform array (mono or stereo).
        y_sr: Sample rate of ``y`` when provided (defaults to ``sr``).
        device: Optional torch compute device (defaults to CUDA if available).
        batch_chunks: Chunk batch size for HDemucs overlap-add separation.
        fullband: When True, emit 36-channel 44.1 kHz full-bandwidth + 3-band
            drum-split features.

    Returns:
        Tuple ``(features, frame_times)`` with ``features`` shape
        ``(n_frames, 24|36)`` (float32) and ``frame_times`` shape ``(n_frames,)``
        (float64 seconds).
    """
    use_44k = bool(fullband)
    feat_dim = STEMS48_44K_FEATURE_DIM if use_44k else STEMS48_FEATURE_DIM
    n_mels = STEMS48_44K_N_MELS if use_44k else STEMS48_N_MELS
    n_sharp = STEMS48_44K_N_FFT_SHARP if use_44k else STEMS48_N_FFT_SHARP
    n_harm = STEMS48_44K_N_FFT_HARM if use_44k else STEMS48_N_FFT_HARM
    actual_sr = int(sr)
    loaded = load_or_separate_four_stems(
        audio_path,
        sr=actual_sr,
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=batch_chunks,
    )
    if loaded is None:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, feat_dim), dtype=np.float32)
        return empty_f, empty_t
    mix_44k_t, stems_44k, target_dev = loaded

    def _compute_features_on_device(
        stems_in: torch.Tensor,
        mix_in: torch.Tensor,
        feat_dev: torch.device,
    ) -> tuple[np.ndarray, np.ndarray]:
        if actual_sr != STEMS48_SEP_SR:
            stems_sr = _resample_tensor(stems_in, STEMS48_SEP_SR, actual_sr)
            mix_sr = _resample_tensor(
                mix_in.unsqueeze(0), STEMS48_SEP_SR, actual_sr
            ).squeeze(0)
        else:
            stems_sr = stems_in
            mix_sr = mix_in

        hop = int(hop_length)
        win_sharp = torch.hann_window(n_sharp, periodic=True, device=feat_dev)
        win_harm = torch.hann_window(n_harm, periodic=True, device=feat_dev)
        mel_fb_sharp = torch.from_numpy(
            spectral48._cached_mel_filterbank(actual_sr, n_sharp, n_mels)
        ).to(device=feat_dev, dtype=torch.float32)
        mel_fb_harm = torch.from_numpy(
            spectral48._cached_mel_filterbank(actual_sr, n_harm, n_mels)
        ).to(device=feat_dev, dtype=torch.float32)

        mix_stft_s = torch.stft(
            mix_sr,
            n_fft=n_sharp,
            hop_length=hop,
            win_length=n_sharp,
            window=win_sharp,
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        n_frames = int(mix_stft_s.shape[1])
        frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop)) / float(
            actual_sr
        )

        mix_mel_s = torch.matmul(mel_fb_sharp, mix_stft_s.abs().square()).sum(dim=0)
        del mix_stft_s
        pos_ms = mix_mel_s > 1e-12
        med_flux_s = (
            float(torch.median(mix_mel_s[pos_ms]).item())
            if bool(pos_ms.any().item())
            else 1.0
        )

        mix_stft_h = torch.stft(
            mix_sr,
            n_fft=n_harm,
            hop_length=hop,
            win_length=n_harm,
            window=win_harm,
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mix_mel_h = torch.matmul(mel_fb_harm, mix_stft_h.abs().square()).sum(dim=0)
        del mix_stft_h
        pos_mh = mix_mel_h > 1e-12
        med_flux_h = (
            float(torch.median(mix_mel_h[pos_mh]).item())
            if bool(pos_mh.any().item())
            else 1.0
        )

        pad = n_sharp // 2
        mix_rms = torch.sqrt(
            nn_func.avg_pool1d(
                nn_func.pad(mix_sr * mix_sr, (pad, pad)).view(1, 1, -1),
                kernel_size=n_sharp,
                stride=hop,
            ).clamp_min(0.0)
        ).view(-1)[:n_frames]
        pos_r = mix_rms > 1e-6
        med_mix_rms = (
            float(torch.median(mix_rms[pos_r]).item())
            if bool(pos_r.any().item())
            else 1.0
        )

        stem_feats_list: list[torch.Tensor] = []
        stem_rms_list: list[torch.Tensor] = []
        drum_subband_feats: torch.Tensor | None = None
        for s_idx in range(STEMS48_N_STEMS):
            want_drum_pow = use_44k and s_idx == 0
            f5, rms_s, pow_s = _compute_stem_6ch_features(
                stems_sr[s_idx],
                sr=actual_sr,
                hop_length=hop,
                n_fft_sharp=n_sharp,
                n_fft_harm=n_harm,
                n_mels=n_mels,
                med_mix_rms=med_mix_rms,
                med_mix_flux_sharp=med_flux_s,
                med_mix_flux_harm=med_flux_h,
                mel_fb_sharp=mel_fb_sharp,
                mel_fb_harm=mel_fb_harm,
                win_sharp=win_sharp,
                win_harm=win_harm,
                n_frames=n_frames,
                keep_pow_s=want_drum_pow,
            )
            stem_feats_list.append(f5)
            stem_rms_list.append(rms_s)
            if want_drum_pow and pow_s is not None:
                drum_subband_feats = _compute_drum_subband_features(
                    pow_s,
                    sr=actual_sr,
                    n_fft_sharp=n_sharp,
                    n_frames=n_frames,
                )
            del pow_s

        rms_sum = torch.stack(stem_rms_list, dim=0).sum(dim=0).clamp_min(1e-6)
        out_blocks: list[torch.Tensor] = []
        for s_idx in range(STEMS48_N_STEMS):
            ratio = (stem_rms_list[s_idx] / rms_sum).unsqueeze(1)
            out_blocks.append(torch.cat([stem_feats_list[s_idx], ratio], dim=1))
        if drum_subband_feats is not None:
            out_blocks.append(drum_subband_feats)

        feats_t = torch.cat(out_blocks, dim=1)
        feats_t = torch.nan_to_num(feats_t, nan=0.0, posinf=64.0, neginf=0.0).to(
            torch.float32
        )
        return feats_t.detach().cpu().numpy(), frame_times

    fallback_to_cpu = False
    try:
        return _compute_features_on_device(stems_44k, mix_44k_t, target_dev)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if target_dev.type != "cuda" or not _is_cuda_oom_error(exc):
            raise
        fallback_to_cpu = True
    if fallback_to_cpu:
        _LOGGER.warning(
            "CUDA OOM during stems48 feature extraction on %s; falling back to CPU",
            target_dev,
        )
        stems_cpu = stems_44k.detach().cpu()
        mix_cpu = mix_44k_t.detach().cpu()
        del stems_44k, mix_44k_t
        spectral48.clear_cuda_cache_for_device(target_dev)
        return _compute_features_on_device(stems_cpu, mix_cpu, torch.device("cpu"))
    raise AssertionError("unreachable")


def align_stems48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = STEMS48_N_SLOTS,
) -> np.ndarray:
    """Align 24- or 36-channel stem frame features to exact 48-slot beat timestamps.

    Args:
        frame_features: Frame features ``(T_stft, 24|36)``.
        frame_times: Frame center timestamps ``(T_stft,)`` in seconds.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Sub-beat slots per beat (default 48).

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 24|36)``.
    """
    n_feat = int(frame_features.shape[1]) if frame_features.ndim >= 2 else 0
    return spectral48.align_spectral48_features_to_beats(
        frame_features,
        frame_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
        impulse_channels=impulse_channels_for_stems48_dim(n_feat),
    )


def compute_beat_synced_stems48_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = STEMS48_N_SLOTS,
    sr: int = STEMS48_SR,
    hop_length: int = STEMS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
    fullband: bool = False,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 24|36)`` stems48 array.

    Args:
        audio_path: Input audio file path.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Sub-beat slots per beat (default 48).
        sr: Target analysis sample rate in Hz.
        hop_length: STFT hop length in samples.
        y: Optional preloaded waveform array.
        y_sr: Sample rate of ``y`` when provided.
        device: Optional torch compute device.
        batch_chunks: Chunk batch size for HDemucs inference.
        fullband: When True, emit 36-channel 44.1 kHz full-bandwidth + drum-split
            features.

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 24|36)``.
    """
    feats, f_times = extract_stems48_frame_features(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=batch_chunks,
        fullband=fullband,
    )
    return align_stems48_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
    )


def extract_stems48_44k_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = STEMS48_44K_SR,
    hop_length: int = STEMS48_44K_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 36-channel 44.1 kHz full-bandwidth + 3-band drum-split frame features."""
    return extract_stems48_frame_features(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=batch_chunks,
        fullband=True,
    )


def compute_beat_synced_stems48_44k_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = STEMS48_N_SLOTS,
    sr: int = STEMS48_44K_SR,
    hop_length: int = STEMS48_44K_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 36)`` 44.1 kHz stem features."""
    return compute_beat_synced_stems48_features(
        audio_path,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
        sr=sr,
        hop_length=hop_length,
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=batch_chunks,
        fullband=True,
    )


__all__ = [
    "STEMS48_44K_CACHE_SUFFIX",
    "STEMS48_44K_DRUM_BANDS",
    "STEMS48_44K_DRUM_CHANNELS_PER_BAND",
    "STEMS48_44K_DRUM_SUBBAND_CHANNELS",
    "STEMS48_44K_FEATURE_DIM",
    "STEMS48_44K_HOP_LENGTH",
    "STEMS48_44K_IMPULSE_CHANNEL_INDICES",
    "STEMS48_44K_N_FFT_HARM",
    "STEMS48_44K_N_FFT_SHARP",
    "STEMS48_44K_N_MELS",
    "STEMS48_44K_SR",
    "STEMS48_CACHE_SUFFIX",
    "STEMS48_CHANNELS_PER_STEM",
    "STEMS48_FEATURE_DIM",
    "STEMS48_HOP_LENGTH",
    "STEMS48_NAMES",
    "STEMS48_N_SLOTS",
    "STEMS48_N_STEMS",
    "STEMS48_SEP_SR",
    "STEMS48_SR",
    "align_stems48_features_to_beats",
    "clear_stems_separation_cache",
    "compute_beat_synced_stems48_44k_features",
    "compute_beat_synced_stems48_features",
    "extract_stems48_44k_frame_features",
    "extract_stems48_frame_features",
    "impulse_channels_for_stems48_dim",
    "impulse_channels_for_transient_dim",
    "preload_hdemucs",
    "release_hdemucs_cache",
    "separate_four_stems",
]
