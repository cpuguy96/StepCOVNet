"""Beat-phase-synced 48-slot vibrato-immune SuperFlux onset features.

Extracts 4-channel ``(n_beats, 48, 4)`` ``float16`` ``*.superflux48.npy``
tensors directly from mono audio at ``sr=22050``, ``n_fft=2048``,
``hop_length=256`` (~11.6 ms) following Böck & Widmer (DAFx 2013) SuperFlux
(138-band log-mel ``27.5-10000 Hz``, 3-bin frequency-axis maximum filter for
vibrato suppression, lag-2 positive spectral difference):

* ``ch 0`` (impulse): full-band ``27.5-10000 Hz`` mean SuperFlux.
* ``ch 1`` (impulse): low-band ``27.5-250 Hz`` mean SuperFlux.
* ``ch 2`` (impulse): mid-band ``250-2500 Hz`` mean SuperFlux (vocals/piano/guitar).
* ``ch 3`` (impulse): high-band ``2500-10000 Hz`` mean SuperFlux (synths/bells/beeps).
"""

from __future__ import annotations

import functools
import logging
import os

import librosa
import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.core import audio_io
from stepcovnet.slot48 import spectral48

_LOGGER = logging.getLogger(__name__)

SUPERFLUX48_SR = 22050
SUPERFLUX48_N_FFT = 2048
SUPERFLUX48_HOP_LENGTH = 256
SUPERFLUX48_N_MELS = 138
SUPERFLUX48_FMIN_HZ = 27.5
SUPERFLUX48_FMAX_HZ = 10000.0
SUPERFLUX48_MAX_FILTER_BINS = 3
SUPERFLUX48_LAG_FRAMES = 2
SUPERFLUX48_LOG_GAIN = 1000.0
SUPERFLUX48_N_SLOTS = 48
SUPERFLUX48_FEATURE_DIM = 4
SUPERFLUX48_CACHE_SUFFIX = ".superflux48.npy"
SUPERFLUX48_IMPULSE_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2, 3)
SUPERFLUX48_LOW_UPPER_HZ = 250.0
SUPERFLUX48_MID_UPPER_HZ = 2500.0
_SILENCE_AMP_FLOOR = 1e-9
_SILENCE_POWER_FLOOR = 1e-12
_ACTIVE_FRAME_RATIO = 0.05
_MEDIAN_SCALE_FLOOR = 1e-12


@functools.lru_cache(maxsize=8)
def _cached_superflux_mel_bank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached Slaney mel filterbank and low/mid/high band boolean masks."""
    hi_hz = min(float(fmax), float(sr) * 0.5)
    fb = librosa.filters.mel(
        sr=int(sr),
        n_fft=int(n_fft),
        n_mels=int(n_mels),
        fmin=float(fmin),
        fmax=hi_hz,
    ).astype(np.float32)
    mel_freqs = librosa.mel_frequencies(
        n_mels=int(n_mels),
        fmin=float(fmin),
        fmax=hi_hz,
    )
    low_mask = mel_freqs < SUPERFLUX48_LOW_UPPER_HZ
    mid_mask = (mel_freqs >= SUPERFLUX48_LOW_UPPER_HZ) & (
        mel_freqs < SUPERFLUX48_MID_UPPER_HZ
    )
    hi_mask = mel_freqs >= SUPERFLUX48_MID_UPPER_HZ
    return fb, low_mask, mid_mask, hi_mask


@torch.inference_mode()
def compute_superflux48_frame_features_from_waveform(
    y: np.ndarray | torch.Tensor,
    *,
    sr: int = SUPERFLUX48_SR,
    n_fft: int = SUPERFLUX48_N_FFT,
    hop_length: int = SUPERFLUX48_HOP_LENGTH,
    n_mels: int = SUPERFLUX48_N_MELS,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-ch vibrato-immune SuperFlux frame features from mono audio.

    Args:
        y: 1D mono waveform at ``sr`` Hz (or 2D stereo averaged to mono).
        sr: Sample rate in Hz (default 22050).
        n_fft: STFT FFT size (default 2048).
        hop_length: STFT hop length in samples (default 256).
        n_mels: Number of mel bands (default 138).
        device: Optional compute device (``cpu`` or ``cuda``).

    Returns:
        Tuple ``(features, frame_times)`` with ``features`` shape
        ``(n_frames, 4)`` (float32) and ``frame_times`` shape ``(n_frames,)``
        (float64 seconds). Strictly ``0.0`` on silent audio and mastering-gain
        invariant on active audio.
    """
    if isinstance(y, torch.Tensor):
        wav = y.detach().to(dtype=torch.float32)
        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        wav = wav.reshape(-1)
    else:
        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        wav = torch.from_numpy(np.ascontiguousarray(arr.reshape(-1)))

    if int(wav.numel()) == 0 or float(wav.abs().max().item()) <= _SILENCE_AMP_FLOOR:
        return (
            np.zeros((1, SUPERFLUX48_FEATURE_DIM), dtype=np.float32),
            np.zeros(1, dtype=np.float64),
        )

    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type not in ("cuda", "cpu"):
        target_dev = torch.device("cpu")
    wav = wav.to(device=target_dev, dtype=torch.float32)

    win = torch.hann_window(int(n_fft), device=target_dev, dtype=torch.float32)
    stft = torch.stft(
        wav,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(n_fft),
        window=win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    power = stft.real.square() + stft.imag.square()
    del stft

    n_frames = int(power.shape[1])
    frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop_length)) / float(
        sr
    )
    if n_frames == 0 or float(power.max().item()) <= _SILENCE_POWER_FLOOR:
        return (
            np.zeros((max(n_frames, 1), SUPERFLUX48_FEATURE_DIM), dtype=np.float32),
            frame_times if n_frames > 0 else np.zeros(1, dtype=np.float64),
        )

    fb_np, low_m_np, mid_m_np, hi_m_np = _cached_superflux_mel_bank(
        int(sr),
        int(n_fft),
        int(n_mels),
        SUPERFLUX48_FMIN_HZ,
        SUPERFLUX48_FMAX_HZ,
    )
    mel_fb = torch.from_numpy(fb_np).to(device=target_dev, dtype=torch.float32)
    mel = torch.matmul(mel_fb, power)
    del power

    frame_energy = mel.mean(dim=0)
    peak_energy = float(frame_energy.max().item())
    if peak_energy <= _SILENCE_POWER_FLOOR:
        return (
            np.zeros((n_frames, SUPERFLUX48_FEATURE_DIM), dtype=np.float32),
            frame_times,
        )
    active = frame_energy >= (_ACTIVE_FRAME_RATIO * peak_energy)
    active_vals = frame_energy[active] if bool(active.any().item()) else frame_energy
    med_scale = max(float(active_vals.median().item()), _MEDIAN_SCALE_FLOOR)
    log_s = torch.log1p(SUPERFLUX48_LOG_GAIN * torch.clamp(mel / med_scale, min=0.0))

    # 3-bin maximum filter along the frequency axis (vibrato suppression).
    pad_f = SUPERFLUX48_MAX_FILTER_BINS // 2
    log_s_t = log_s.transpose(0, 1).unsqueeze(1)  # (T, 1, n_mels)
    max_s = (
        nn_func.max_pool1d(
            nn_func.pad(log_s_t, (pad_f, pad_f), mode="replicate"),
            kernel_size=SUPERFLUX48_MAX_FILTER_BINS,
            stride=1,
        )
        .squeeze(1)
        .transpose(0, 1)
    )

    lag = SUPERFLUX48_LAG_FRAMES
    diff = torch.zeros_like(log_s)
    if n_frames > lag:
        diff[:, lag:] = torch.clamp(log_s[:, lag:] - max_s[:, :-lag], min=0.0)

    low_m = torch.from_numpy(low_m_np).to(device=target_dev)
    mid_m = torch.from_numpy(mid_m_np).to(device=target_dev)
    hi_m = torch.from_numpy(hi_m_np).to(device=target_dev)

    sf_full = diff.mean(dim=0)
    sf_low = (
        diff[low_m].mean(dim=0)
        if bool(low_m.any().item())
        else torch.zeros_like(sf_full)
    )
    sf_mid = (
        diff[mid_m].mean(dim=0)
        if bool(mid_m.any().item())
        else torch.zeros_like(sf_full)
    )
    sf_hi = (
        diff[hi_m].mean(dim=0) if bool(hi_m.any().item()) else torch.zeros_like(sf_full)
    )

    stacked = torch.stack([sf_full, sf_low, sf_mid, sf_hi], dim=1)
    feats_np = stacked.detach().cpu().numpy().astype(np.float32, copy=False)
    feats_np = np.nan_to_num(feats_np, nan=0.0, posinf=0.0, neginf=0.0)
    return feats_np, frame_times


def extract_superflux48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = SUPERFLUX48_SR,
    n_fft: int = SUPERFLUX48_N_FFT,
    hop_length: int = SUPERFLUX48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load mono audio (if needed) and compute 4-ch SuperFlux frame features."""
    actual_sr = int(sr)
    if y is None:
        y_arr, loaded_sr = audio_io.load_audio(
            os.fspath(audio_path), sr=actual_sr, mono=True
        )
        actual_sr = int(loaded_sr)
        y_arr = np.asarray(y_arr, dtype=np.float32).reshape(-1)
    else:
        y_arr = np.asarray(y, dtype=np.float32)
        if y_arr.ndim > 1:
            y_arr = y_arr.mean(axis=0)
        y_arr = y_arr.reshape(-1)
        if y_sr is not None and int(y_sr) != actual_sr and y_arr.size > 0:
            y_arr = librosa.resample(y_arr, orig_sr=int(y_sr), target_sr=actual_sr)

    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type == "cuda":
        try:
            return compute_superflux48_frame_features_from_waveform(
                y_arr,
                sr=actual_sr,
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                device=target_dev,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not spectral48.is_cuda_oom_error(exc):
                raise
        _LOGGER.warning(
            "CUDA OOM during superflux48 extraction on %s; falling back to CPU",
            target_dev,
        )
        spectral48.clear_cuda_cache_for_device(target_dev)
        return compute_superflux48_frame_features_from_waveform(
            y_arr,
            sr=actual_sr,
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            device=torch.device("cpu"),
        )
    return compute_superflux48_frame_features_from_waveform(
        y_arr,
        sr=actual_sr,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        device=target_dev,
    )


def align_superflux48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SUPERFLUX48_N_SLOTS,
) -> np.ndarray:
    """Align 4-ch SuperFlux frame features to exact 48-slot beat timestamps."""
    return spectral48.align_spectral48_features_to_beats(
        frame_features,
        frame_times,
        beat_times,
        n_slots_per_beat=int(n_slots_per_beat),
        impulse_channels=SUPERFLUX48_IMPULSE_CHANNEL_INDICES,
    )


def compute_beat_synced_superflux48_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SUPERFLUX48_N_SLOTS,
    sr: int = SUPERFLUX48_SR,
    n_fft: int = SUPERFLUX48_N_FFT,
    hop_length: int = SUPERFLUX48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, 48, 4)`` float16 ``superflux48`` array."""
    feats, frame_times = extract_superflux48_frame_features(
        audio_path,
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        y=y,
        y_sr=y_sr,
        device=device,
    )
    return align_superflux48_features_to_beats(
        feats,
        frame_times,
        beat_times,
        n_slots_per_beat=int(n_slots_per_beat),
    )


__all__ = [
    "SUPERFLUX48_CACHE_SUFFIX",
    "SUPERFLUX48_FEATURE_DIM",
    "SUPERFLUX48_FMAX_HZ",
    "SUPERFLUX48_FMIN_HZ",
    "SUPERFLUX48_HOP_LENGTH",
    "SUPERFLUX48_IMPULSE_CHANNEL_INDICES",
    "SUPERFLUX48_LAG_FRAMES",
    "SUPERFLUX48_LOG_GAIN",
    "SUPERFLUX48_LOW_UPPER_HZ",
    "SUPERFLUX48_MAX_FILTER_BINS",
    "SUPERFLUX48_MID_UPPER_HZ",
    "SUPERFLUX48_N_FFT",
    "SUPERFLUX48_N_MELS",
    "SUPERFLUX48_N_SLOTS",
    "SUPERFLUX48_SR",
    "align_superflux48_features_to_beats",
    "compute_beat_synced_superflux48_features",
    "compute_superflux48_frame_features_from_waveform",
    "extract_superflux48_frame_features",
]
