"""Beat-phase-synced 48-slot multi-resolution spectral transient features.

Extracts 32-channel ``(n_beats, 48, 32)`` ``float16`` ``*.spectral48.npy``
tensors sampled at exact beat-synchronous 48-slot timestamps from
``sr=22050``, ``hop_length=64`` (~2.9 ms) multi-resolution STFTs
(``n_fft=512`` transient/phase + ``n_fft=2048`` harmonic).
"""

from __future__ import annotations

import functools
import gc
import logging
import os
from collections.abc import Sequence

import librosa
import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.core import audio_io

_LOGGER = logging.getLogger(__name__)
_CUDA_OOM_SUBSTRINGS: tuple[str, ...] = (
    "cuda out of memory",
    "cuda driver error: out of memory",
    "cuda_error_out_of_memory",
    "cufft_alloc_failed",
    "cublas_status_alloc_failed",
    "cusolver_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a CUDA/cuFFT/cuBLAS/cuDNN OOM error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    if any(token in msg for token in _CUDA_OOM_SUBSTRINGS):
        return True
    return "out of memory" in msg and any(
        tok in msg for tok in ("cuda", "cufft", "cublas", "cusolver", "cudnn", "gpu")
    )


def clear_cuda_cache_for_device(device: torch.device) -> None:
    """Run GC and flush CUDA allocator cache scoped to ``device`` when indexed."""
    gc.collect()
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    if device.index is not None:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    else:
        torch.cuda.empty_cache()


SPECTRAL48_SR = 22050
SPECTRAL48_HOP_LENGTH = 64
SPECTRAL48_N_FFT_SHARP = 512
SPECTRAL48_N_FFT_HARM = 2048
SPECTRAL48_N_MELS = 8
SPECTRAL48_N_COMPLEX_BANDS = 4
SPECTRAL48_N_SLOTS = 48
SPECTRAL48_FEATURE_DIM = 32
SPECTRAL48_CACHE_SUFFIX = ".spectral48.npy"
_IMPULSE_CHANNEL_INDICES = tuple(range(8, 16)) + tuple(range(24, 28)) + (30, 31)

# Full-bandwidth 44.1 kHz features (48 channels: 12 sharp log-mel, 12 sharp
# flux, 12 harm log-mel, 4 dedicated 6-16 kHz hi-hat/air energy+flux channels,
# 4 complex-domain flux bands, and 4 RMS/peak stats).
SPECTRAL48_44K_SR = 44100
SPECTRAL48_44K_HOP_LENGTH = 128
SPECTRAL48_44K_N_FFT_SHARP = 1024
SPECTRAL48_44K_N_FFT_HARM = 4096
SPECTRAL48_44K_N_MELS = 12
SPECTRAL48_44K_UPPER_BANDS: tuple[tuple[float, float], ...] = (
    (6000.0, 10000.0),
    (10000.0, 16000.0),
)
SPECTRAL48_44K_FEATURE_DIM = 48
SPECTRAL48_44K_CACHE_SUFFIX = ".spectral48_44k.npy"
SPECTRAL48_44K_IMPULSE_CHANNEL_INDICES: tuple[int, ...] = (
    tuple(range(12, 24)) + (37, 39) + tuple(range(40, 44)) + (46, 47)
)


@functools.lru_cache(maxsize=16)
def _cached_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
) -> np.ndarray:
    """Return cached librosa mel filterbank weights ``(n_mels, 1 + n_fft // 2)``."""
    return librosa.filters.mel(
        sr=int(sr),
        n_fft=int(n_fft),
        n_mels=int(n_mels),
        fmin=30.0,
        fmax=float(sr) * 0.5,
    ).astype(np.float32)


def _song_median_log_mel_torch(
    s_pow: torch.Tensor,
    *,
    sr: int,
    n_fft: int,
    n_mels: int,
) -> torch.Tensor:
    """Compute song-median-normalized ``log1p`` mel spectrogram on ``s_pow.device``."""
    mel_fb_np = _cached_mel_filterbank(int(sr), int(n_fft), int(n_mels))
    mel_fb = torch.from_numpy(mel_fb_np).to(device=s_pow.device, dtype=torch.float32)
    mel = torch.matmul(mel_fb, s_pow).transpose(0, 1)
    mel_sum = mel.sum(dim=1)
    pos = mel_sum > 1e-12
    med = float(torch.median(mel_sum[pos]).item()) if bool(pos.any().item()) else 1.0
    scale = float(n_mels) / max(med, 1e-12)
    return torch.log1p(torch.clamp(mel, min=0.0) * scale)


def _song_median_log_mel(
    s_pow: np.ndarray,
    *,
    sr: int,
    n_fft: int,
    n_mels: int,
) -> np.ndarray:
    """Compute song-median-normalized ``log1p`` mel spectrogram ``(T, n_mels)``."""
    t_pow = torch.from_numpy(np.asarray(s_pow, dtype=np.float32))
    return (
        _song_median_log_mel_torch(t_pow, sr=sr, n_fft=n_fft, n_mels=n_mels)
        .cpu()
        .numpy()
    )


@functools.lru_cache(maxsize=16)
def _cached_band_mask_matrix(
    sr: int,
    n_fft: int,
    bands: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """Return binary ``(len(bands), 1 + n_fft // 2)`` frequency-band weights."""
    n_bins = 1 + int(n_fft) // 2
    freqs = np.linspace(0.0, 0.5 * float(sr), n_bins, dtype=np.float32)
    mat = np.zeros((len(bands), n_bins), dtype=np.float32)
    for idx, (f_lo, f_hi) in enumerate(bands):
        mask = (freqs >= float(f_lo)) & (freqs <= float(f_hi))
        if not np.any(mask) and n_bins > 0:
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (float(f_lo) + float(f_hi)))))
            mask[nearest] = True
        mat[idx, mask] = 1.0
    return mat


def _compute_upper_band_features_torch(
    s_pow: torch.Tensor,
    *,
    sr: int,
    n_fft: int,
    bands: tuple[tuple[float, float], ...] = SPECTRAL48_44K_UPPER_BANDS,
) -> torch.Tensor:
    """Compute song-normalized log-energy and positive flux per upper-band range.

    Args:
        s_pow: STFT power spectrum of shape ``(n_bins, T)``.
        sr: Audio sample rate in Hz.
        n_fft: STFT FFT length.
        bands: Sequence of ``(f_low_hz, f_high_hz)`` band edges.

    Returns:
        Float32 tensor of shape ``(T, 2 * len(bands))`` interleaving
        ``[log_energy, pos_flux]`` for each upper frequency band.
    """
    mat_np = _cached_band_mask_matrix(int(sr), int(n_fft), bands)
    mat = torch.from_numpy(mat_np).to(device=s_pow.device, dtype=torch.float32)
    band_e = torch.matmul(mat, s_pow).transpose(0, 1)  # (T, B)
    e_sum = band_e.sum(dim=1)
    pos = e_sum > 1e-12
    med = float(torch.median(e_sum[pos]).item()) if bool(pos.any().item()) else 1.0
    scale = float(len(bands)) / max(med, 1e-12)
    log_e = torch.log1p(torch.clamp(band_e, min=0.0) * scale)
    log_e_prev = torch.cat([log_e[:1], log_e[:-1]], dim=0)
    flux = torch.clamp(log_e - log_e_prev, min=0.0)
    cols: list[torch.Tensor] = []
    for idx in range(len(bands)):
        cols.append(log_e[:, idx : idx + 1])
        cols.append(flux[:, idx : idx + 1])
    return torch.cat(cols, dim=1)


def impulse_channels_for_spectral48_dim(feature_dim: int) -> tuple[int, ...]:
    """Return impulse channel indices for 22k (32-ch) or 44.1 kHz (48-ch) spectral48."""
    if int(feature_dim) == SPECTRAL48_44K_FEATURE_DIM:
        return SPECTRAL48_44K_IMPULSE_CHANNEL_INDICES
    return _IMPULSE_CHANNEL_INDICES


def extract_spectral48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = SPECTRAL48_SR,
    hop_length: int = SPECTRAL48_HOP_LENGTH,
    n_fft_sharp: int = SPECTRAL48_N_FFT_SHARP,
    n_fft_harm: int = SPECTRAL48_N_FFT_HARM,
    y: np.ndarray | None = None,
    device: torch.device | str | None = None,
    fullband: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-resolution frame features at ``sr / hop_length`` Hz.

    Legacy 22.05 kHz (``fullband=False``, 32 channels @ 22.05 kHz):
        * ``0..7``: 8 song-normalized log-mel bands (``n_fft=512`` sharp).
        * ``8..15``: 8 positive spectral-flux onset bands (``n_fft=512``).
        * ``16..23``: 8 song-normalized log-mel bands (``n_fft=2048`` harmonic).
        * ``24..27``: 4 complex-domain / phase-deviation onset flux bands.
        * ``28..31``: High-res log-RMS, local contrast, temporal diff, peak sharpness.

    Full-bandwidth 44.1 kHz (``fullband=True``, 48 channels @ 44.1 kHz):
        * ``0..11``: 12 song-normalized full-band log-mel bands (``n_fft=1024``).
        * ``12..23``: 12 positive sharp spectral-flux onset bands.
        * ``24..35``: 12 song-normalized harmonic log-mel bands (``n_fft=4096``).
        * ``36..39``: Dedicated upper-band hi-hat/air channels (``6-10 kHz`` and
          ``10-16 kHz`` song-normalized log-energy + positive flux).
        * ``40..43``: 4 full-band complex-domain onset flux bands.
        * ``44..47``: High-res log-RMS, local contrast, temporal diff, peak sharpness.

    All channels are strictly ``0.0`` on silent audio.

    Args:
        audio_path: Input audio file path (``.ogg``, ``.wav``, etc.).
        sr: Target sample rate in Hz.
        hop_length: STFT hop length in samples.
        n_fft_sharp: Sharp transient FFT window size.
        n_fft_harm: Harmonic FFT window size.
        y: Optional preloaded mono float32 waveform at sample rate ``sr``.
        device: Optional torch compute device (uses CUDA if passed/available).
        fullband: When True, emit 48-channel full-bandwidth (44.1 kHz + 6-16 kHz
            upper-band) features instead of 32-channel 22.05 kHz features.

    Returns:
        Tuple ``(features, frame_times)`` where ``features`` has shape
        ``(n_stft_frames, 32|48)`` (float32) and ``frame_times`` has shape
        ``(n_stft_frames,)`` (float64 seconds).
    """
    use_44k = bool(fullband)
    n_mels = SPECTRAL48_44K_N_MELS if use_44k else SPECTRAL48_N_MELS
    feat_dim = SPECTRAL48_44K_FEATURE_DIM if use_44k else SPECTRAL48_FEATURE_DIM
    actual_sr = int(sr)
    if y is None:
        y_arr, loaded_sr = audio_io.load_audio(
            os.fspath(audio_path), sr=actual_sr, mono=True
        )
        actual_sr = int(loaded_sr)
        y_arr = np.asarray(y_arr, dtype=np.float32).reshape(-1)
    else:
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size == 0 or float(np.max(np.abs(y_arr))) <= 1e-9:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, feat_dim), dtype=np.float32)
        return empty_f, empty_t

    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type not in ("cuda", "cpu"):
        target_dev = torch.device("cpu")

    if target_dev.type == "cuda":
        try:
            return _extract_spectral48_frame_features_on_device(
                y_arr,
                actual_sr=actual_sr,
                hop_length=int(hop_length),
                n_fft_sharp=int(n_fft_sharp),
                n_fft_harm=int(n_fft_harm),
                n_mels=n_mels,
                use_44k=use_44k,
                target_dev=target_dev,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_cuda_oom_error(exc):
                raise
        _LOGGER.warning(
            "CUDA OOM during spectral48 extraction on %s; falling back to CPU",
            target_dev,
        )
        clear_cuda_cache_for_device(target_dev)
        return _extract_spectral48_frame_features_on_device(
            y_arr,
            actual_sr=actual_sr,
            hop_length=int(hop_length),
            n_fft_sharp=int(n_fft_sharp),
            n_fft_harm=int(n_fft_harm),
            n_mels=n_mels,
            use_44k=use_44k,
            target_dev=torch.device("cpu"),
        )
    return _extract_spectral48_frame_features_on_device(
        y_arr,
        actual_sr=actual_sr,
        hop_length=int(hop_length),
        n_fft_sharp=int(n_fft_sharp),
        n_fft_harm=int(n_fft_harm),
        n_mels=n_mels,
        use_44k=use_44k,
        target_dev=target_dev,
    )


@torch.inference_mode()
def _extract_spectral48_frame_features_on_device(
    y_arr: np.ndarray,
    *,
    actual_sr: int,
    hop_length: int,
    n_fft_sharp: int,
    n_fft_harm: int,
    n_mels: int,
    use_44k: bool,
    target_dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-res spectral48 frame features on ``target_dev``."""
    hop = int(hop_length)
    n_sharp = int(n_fft_sharp)
    n_harm = int(n_fft_harm)
    y_t = torch.from_numpy(np.ascontiguousarray(y_arr)).to(
        device=target_dev, dtype=torch.float32
    )

    win_sharp = torch.hann_window(
        n_sharp, periodic=True, device=target_dev, dtype=torch.float32
    )
    stft_sharp = torch.stft(
        y_t,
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
    s_mag_sharp = stft_sharp.abs()
    s_pow_sharp = s_mag_sharp * s_mag_sharp
    n_frames = int(s_mag_sharp.shape[1])
    frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop)) / float(
        actual_sr
    )

    log_mel_512 = _song_median_log_mel_torch(
        s_pow_sharp, sr=actual_sr, n_fft=n_sharp, n_mels=n_mels
    )
    lm512_prev = torch.cat([log_mel_512[:1], log_mel_512[:-1]], dim=0)
    flux_512 = torch.clamp(log_mel_512 - lm512_prev, min=0.0)
    upper_band = (
        _compute_upper_band_features_torch(s_pow_sharp, sr=actual_sr, n_fft=n_sharp)
        if use_44k
        else None
    )
    del s_pow_sharp

    # 4-band complex-domain / phase-deviation onset flux, chunked along time so
    # long 44.1 kHz songs never materialize multi-GiB complex128 tensors on GPU.
    mel_fb_4_np = _cached_mel_filterbank(actual_sr, n_sharp, SPECTRAL48_N_COMPLEX_BANDS)
    mel_fb_4 = torch.from_numpy(mel_fb_4_np).to(device=target_dev, dtype=torch.float32)
    cd_chunk = 8192
    cd_parts: list[torch.Tensor] = []
    for start in range(0, n_frames, cd_chunk):
        end = min(n_frames, start + cd_chunk)
        ctx_start = max(0, start - 2)
        stft_c = stft_sharp[:, ctx_start:end].to(torch.complex128)
        mag_c = s_mag_sharp[:, ctx_start:end]
        phi_c = torch.angle(stft_c)
        c_len = int(stft_c.shape[1])
        if ctx_start == 0:
            mag_prev_c = torch.cat([mag_c[:, :1], mag_c[:, :-1]], dim=1)
            phi_prev_c = torch.cat([phi_c[:, :1], phi_c[:, :-1]], dim=1)
            phi_prev2_c = (
                torch.cat([phi_c[:, :2], phi_c[:, :-2]], dim=1)
                if c_len >= 2
                else phi_prev_c
            )
            trim = 0
        else:
            trim = start - ctx_start
            mag_prev_c = mag_c[:, trim - 1 : c_len - 1]
            phi_prev_c = phi_c[:, trim - 1 : c_len - 1]
            phi_prev2_c = phi_c[:, trim - 2 : c_len - 2]
            stft_c = stft_c[:, trim:]
        s_pred_c = mag_prev_c.to(torch.complex128) * torch.exp(
            1j * (2.0 * phi_prev_c - phi_prev2_c)
        )
        cd_dev_c = (stft_c - s_pred_c).abs().to(torch.float32)
        cd_parts.append(torch.matmul(mel_fb_4, cd_dev_c).transpose(0, 1))
        del (
            stft_c,
            mag_c,
            phi_c,
            mag_prev_c,
            phi_prev_c,
            phi_prev2_c,
            s_pred_c,
            cd_dev_c,
        )
    del stft_sharp, s_mag_sharp
    cd_4 = (
        torch.cat(cd_parts, dim=0)
        if cd_parts
        else torch.zeros(
            (0, SPECTRAL48_N_COMPLEX_BANDS), device=target_dev, dtype=torch.float32
        )
    )
    cd_sum = cd_4.sum(dim=1)
    pos_cd = cd_sum > 1e-12
    med_cd = (
        float(torch.median(cd_sum[pos_cd]).item()) if bool(pos_cd.any().item()) else 1.0
    )
    cd_scale = float(SPECTRAL48_N_COMPLEX_BANDS) / max(med_cd, 1e-12)
    cd_flux_4 = torch.log1p(torch.clamp(cd_4, min=0.0) * cd_scale)

    win_harm = torch.hann_window(
        n_harm, periodic=True, device=target_dev, dtype=torch.float32
    )
    stft_harm = torch.stft(
        y_t,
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
    s_mag_harm = stft_harm.abs()
    del stft_harm
    if int(s_mag_harm.shape[1]) < n_frames:
        s_mag_harm = nn_func.pad(s_mag_harm, (0, n_frames - int(s_mag_harm.shape[1])))
    else:
        s_mag_harm = s_mag_harm[:, :n_frames]
    s_pow_harm = s_mag_harm * s_mag_harm
    del s_mag_harm
    log_mel_2048 = _song_median_log_mel_torch(
        s_pow_harm, sr=actual_sr, n_fft=n_harm, n_mels=n_mels
    )
    del s_pow_harm

    # 4 high-res RMS / local contrast / temporal-diff / peak-sharpness channels.
    pad = n_sharp // 2
    y_sq_pad = nn_func.pad(y_t * y_t, (pad, pad)).view(1, 1, -1)
    rms_raw = torch.sqrt(
        nn_func.avg_pool1d(y_sq_pad, kernel_size=n_sharp, stride=hop).clamp_min(0.0)
    ).view(-1)
    if int(rms_raw.shape[0]) < n_frames:
        rms_raw = nn_func.pad(rms_raw, (0, n_frames - int(rms_raw.shape[0])))
    else:
        rms_raw = rms_raw[:n_frames]
    rms_pos = rms_raw > 1e-6
    med_rms = (
        float(torch.median(rms_raw[rms_pos]).item())
        if bool(rms_pos.any().item())
        else 1.0
    )
    rms_log = torch.log1p(torch.clamp(rms_raw / max(med_rms, 1e-8), min=0.0))
    # Exact edge-replicated moving average over radius=8
    rad = 8
    rms_rep = nn_func.pad(rms_log.view(1, 1, -1), (rad, rad), mode="replicate")
    local_bg = nn_func.avg_pool1d(rms_rep, kernel_size=2 * rad + 1, stride=1).view(-1)
    local_contrast = torch.clamp(rms_log - local_bg, min=0.0)
    rms_prev = torch.cat([rms_log[:1], rms_log[:-1]], dim=0)
    temporal_diff = torch.clamp(rms_log - rms_prev, min=0.0)
    rms_next = torch.cat([rms_log[1:], rms_log[-1:]], dim=0)
    peak_sharpness = torch.clamp(rms_log - 0.5 * (rms_prev + rms_next), min=0.0)
    stats_4 = torch.stack(
        [rms_log, local_contrast, temporal_diff, peak_sharpness], dim=1
    )

    blocks = [log_mel_512, flux_512, log_mel_2048]
    if upper_band is not None:
        blocks.append(upper_band)
    blocks.extend([cd_flux_4, stats_4])
    feats_t = torch.cat(blocks, dim=1)
    feats_t = torch.nan_to_num(feats_t, nan=0.0, posinf=64.0, neginf=0.0).to(
        torch.float32
    )
    return feats_t.detach().cpu().numpy(), frame_times


def align_spectral48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SPECTRAL48_N_SLOTS,
    impulse_channels: Sequence[int] | None = None,
) -> np.ndarray:
    """Sample multi-res STFT features at exact 48-slot beat timestamps.

    Evaluates exact slot center timestamps ``t0 + ((s + 0.5) / n_slots) * (t1 - t0)``
    via linear interpolation (``0.0`` outside ``[t_0, t_last]``), and takes
    per-slot interval max for impulsive onset/peak channels when STFT frames
    fall inside a slot window.

    Args:
        frame_features: Frame features ``(T_stft, C)``.
        frame_times: STFT frame center timestamps ``(T_stft,)`` in seconds.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Beat-phase-synced slots per beat (default 48).
        impulse_channels: Channel indices that receive interval max-pooling
            instead of pure center interpolation (defaults to spectral48
            impulse channels).

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, C)``.

    Raises:
        ValueError: If ``beat_times`` has fewer than 2 entries.
    """
    bt = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 2:
        raise ValueError("beat_times must include an exclusive end time")
    n_beats = int(bt.size - 1)
    n_slots = int(n_slots_per_beat)
    n_feat = int(frame_features.shape[1])
    if frame_features.shape[0] <= 0 or float(np.max(np.abs(frame_features))) == 0.0:
        return np.zeros((n_beats, n_slots, n_feat), dtype=np.float16)

    t_start = bt[:-1, None]
    t_end = np.maximum(bt[1:, None], t_start + 1e-4)
    slot_fracs = (np.arange(n_slots, dtype=np.float64)[None, :] + 0.5) / float(n_slots)
    slot_times = (t_start + slot_fracs * (t_end - t_start)).reshape(-1)

    frac0 = np.arange(n_slots, dtype=np.float64)[None, :] / float(n_slots)
    frac1 = np.arange(1, n_slots + 1, dtype=np.float64)[None, :] / float(n_slots)
    bin_starts = (t_start + (t_end - t_start) * frac0).reshape(-1)
    bin_ends = (t_start + (t_end - t_start) * frac1).reshape(-1)

    src32 = np.asarray(frame_features, dtype=np.float32)
    n_f = int(src32.shape[0])
    if n_f == 1:
        t0 = float(frame_times[0])
        in_b = (slot_times >= t0) & (slot_times <= t0)
        aligned = np.where(in_b[:, None], src32[0:1], np.float32(0.0)).astype(
            np.float32
        )
    else:
        right_idx = np.searchsorted(frame_times, slot_times, side="right")
        in_b = (slot_times >= frame_times[0]) & (slot_times <= frame_times[-1])
        i0 = np.clip(right_idx - 1, 0, n_f - 2)
        i1 = i0 + 1
        dt = np.maximum(frame_times[i1] - frame_times[i0], 1e-12)
        alpha = np.clip((slot_times - frame_times[i0]) / dt, 0.0, 1.0).astype(
            np.float32
        )
        aligned = (
            (1.0 - alpha[:, None]) * src32[i0] + alpha[:, None] * src32[i1]
        ).astype(np.float32)
        aligned[~in_b] = 0.0

    left = np.searchsorted(frame_times, bin_starts, side="left")
    right = np.searchsorted(frame_times, bin_ends, side="left")
    nonempty = right > left
    imp_tuple = (
        tuple(int(c) for c in impulse_channels)
        if impulse_channels is not None
        else impulse_channels_for_spectral48_dim(n_feat)
    )
    if np.any(nonempty) and imp_tuple:
        ne_idx = np.flatnonzero(nonempty)
        l_ne = left[ne_idx]
        r_ne = right[ne_idx]
        max_w = int(np.max(r_ne - l_ne))
        imp_idx = np.asarray(imp_tuple, dtype=np.int64)
        if max_w <= 64:
            offs = np.arange(max_w, dtype=np.int64)[None, :]
            g_idx = np.minimum(l_ne[:, None] + offs, r_ne[:, None] - 1)
            imp_max = np.max(src32[:, imp_idx][g_idx], axis=1)
            aligned[np.ix_(ne_idx, imp_idx)] = np.maximum(
                aligned[np.ix_(ne_idx, imp_idx)], imp_max
            )
        else:
            for ch in imp_tuple:
                col = frame_features[:, ch]
                peaks = aligned[ne_idx, ch]
                for pos, (lo, hi) in enumerate(
                    zip(l_ne.tolist(), r_ne.tolist(), strict=True)
                ):
                    peaks[pos] = max(float(peaks[pos]), float(np.max(col[lo:hi])))
                aligned[ne_idx, ch] = peaks

    out = aligned.reshape(n_beats, n_slots, n_feat)
    out = np.nan_to_num(out, nan=0.0, posinf=65000.0, neginf=0.0)
    out = np.clip(out, -65000.0, 65000.0)
    return out.astype(np.float16)


def compute_beat_synced_spectral48_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SPECTRAL48_N_SLOTS,
    sr: int = SPECTRAL48_SR,
    hop_length: int = SPECTRAL48_HOP_LENGTH,
    y: np.ndarray | None = None,
    device: torch.device | str | None = None,
    fullband: bool = False,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 32|48)`` spectral48 array.

    Args:
        audio_path: Input audio file path.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Sub-beat slots per beat (default 48).
        sr: Target analysis sample rate in Hz.
        hop_length: STFT hop length in samples.
        y: Optional preloaded mono float32 waveform at sample rate ``sr``.
        device: Optional torch compute device.
        fullband: When True, extract 48-channel full-bandwidth (44.1 kHz) features.

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 32|48)``.
    """
    n_sharp = SPECTRAL48_44K_N_FFT_SHARP if fullband else SPECTRAL48_N_FFT_SHARP
    n_harm = SPECTRAL48_44K_N_FFT_HARM if fullband else SPECTRAL48_N_FFT_HARM
    feats, f_times = extract_spectral48_frame_features(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        n_fft_sharp=n_sharp,
        n_fft_harm=n_harm,
        y=y,
        device=device,
        fullband=fullband,
    )
    return align_spectral48_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
    )


def extract_spectral48_44k_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = SPECTRAL48_44K_SR,
    hop_length: int = SPECTRAL48_44K_HOP_LENGTH,
    y: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 48-channel 44.1 kHz full-bandwidth frame features with 6-16 kHz bands."""
    return extract_spectral48_frame_features(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        n_fft_sharp=SPECTRAL48_44K_N_FFT_SHARP,
        n_fft_harm=SPECTRAL48_44K_N_FFT_HARM,
        y=y,
        device=device,
        fullband=True,
    )


def compute_beat_synced_spectral48_44k_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SPECTRAL48_N_SLOTS,
    sr: int = SPECTRAL48_44K_SR,
    hop_length: int = SPECTRAL48_44K_HOP_LENGTH,
    y: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 48)`` 44.1 kHz features."""
    return compute_beat_synced_spectral48_features(
        audio_path,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
        sr=sr,
        hop_length=hop_length,
        y=y,
        device=device,
        fullband=True,
    )
