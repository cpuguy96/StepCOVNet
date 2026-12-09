"""Beat-phase-synced 48-slot multi-resolution spectral transient features.

Extracts 32-channel ``(n_beats, 48, 32)`` ``float16`` ``*.spectral48.npy``
tensors sampled at exact beat-synchronous 48-slot timestamps from
``sr=22050``, ``hop_length=64`` (~2.9 ms) multi-resolution STFTs
(``n_fft=512`` transient/phase + ``n_fft=2048`` harmonic).
"""

from __future__ import annotations

import functools
import os
from collections.abc import Sequence

import librosa
import numpy as np
import torch
from torch.nn import functional as nn_func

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


def _moving_average_1d(x: np.ndarray, *, radius: int) -> np.ndarray:
    """Compute edge-replicated centered moving average over ``[-radius, +radius]``."""
    if x.size == 0 or radius <= 0:
        return x.astype(np.float32, copy=True)
    padded = np.pad(x.astype(np.float64), (radius, radius), mode="edge")
    cumsum = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(padded)])
    width = float(2 * radius + 1)
    return ((cumsum[2 * radius + 1 :] - cumsum[: -2 * radius - 1]) / width).astype(
        np.float32
    )


def extract_spectral48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = SPECTRAL48_SR,
    hop_length: int = SPECTRAL48_HOP_LENGTH,
    n_fft_sharp: int = SPECTRAL48_N_FFT_SHARP,
    n_fft_harm: int = SPECTRAL48_N_FFT_HARM,
    y: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 32-channel multi-resolution frame features at ``sr / hop_length`` Hz.

    Channels (32 total):
        * ``0..7``: 8 song-normalized log-mel bands (``n_fft=512`` sharp transient).
        * ``8..15``: 8 positive spectral-flux onset bands (``n_fft=512``).
        * ``16..23``: 8 song-normalized log-mel bands (``n_fft=2048`` harmonic).
        * ``24..27``: 4 complex-domain / phase-deviation onset flux bands (``n_fft=512``).
        * ``28..31``: High-res log-RMS, local RMS contrast, positive temporal RMS
          diff, and discrete peak-sharpness.

    All 32 channels are strictly ``0.0`` on silent audio.

    Args:
        audio_path: Input audio file path (``.ogg``, ``.wav``, etc.).
        sr: Target sample rate in Hz.
        hop_length: STFT hop length in samples.
        n_fft_sharp: Sharp transient FFT window size.
        n_fft_harm: Harmonic FFT window size.
        y: Optional preloaded mono float32 waveform at sample rate ``sr``.
        device: Optional torch compute device (uses CUDA if passed/available).

    Returns:
        Tuple ``(features, frame_times)`` where ``features`` has shape
        ``(n_stft_frames, 32)`` (float32) and ``frame_times`` has shape
        ``(n_stft_frames,)`` (float64 seconds).
    """
    actual_sr = int(sr)
    if y is None:
        y_arr, loaded_sr = librosa.load(os.fspath(audio_path), sr=actual_sr, mono=True)
        actual_sr = int(loaded_sr)
        y_arr = np.asarray(y_arr, dtype=np.float32).reshape(-1)
    else:
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size == 0 or float(np.max(np.abs(y_arr))) <= 1e-9:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, SPECTRAL48_FEATURE_DIM), dtype=np.float32)
        return empty_f, empty_t

    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type not in ("cuda", "cpu"):
        target_dev = torch.device("cpu")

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
        s_pow_sharp, sr=actual_sr, n_fft=n_sharp, n_mels=SPECTRAL48_N_MELS
    )
    lm512_prev = torch.cat([log_mel_512[:1], log_mel_512[:-1]], dim=0)
    flux_512 = torch.clamp(log_mel_512 - lm512_prev, min=0.0)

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
    if int(s_mag_harm.shape[1]) < n_frames:
        s_mag_harm = nn_func.pad(s_mag_harm, (0, n_frames - int(s_mag_harm.shape[1])))
    else:
        s_mag_harm = s_mag_harm[:, :n_frames]
    s_pow_harm = s_mag_harm * s_mag_harm
    log_mel_2048 = _song_median_log_mel_torch(
        s_pow_harm, sr=actual_sr, n_fft=n_harm, n_mels=SPECTRAL48_N_MELS
    )

    # 4-band complex-domain / phase-deviation onset flux (n_fft=512).
    phi = torch.angle(stft_sharp.to(torch.complex128))
    mag_prev = torch.cat([s_mag_sharp[:, :1], s_mag_sharp[:, :-1]], dim=1)
    phi_prev = torch.cat([phi[:, :1], phi[:, :-1]], dim=1)
    phi_prev2 = (
        torch.cat([phi[:, :2], phi[:, :-2]], dim=1) if n_frames >= 2 else phi_prev
    )
    s_pred = mag_prev.to(torch.complex128) * torch.exp(
        1j * (2.0 * phi_prev - phi_prev2)
    )
    cd_dev = (stft_sharp.to(torch.complex128) - s_pred).abs().to(torch.float32)
    mel_fb_4_np = _cached_mel_filterbank(actual_sr, n_sharp, SPECTRAL48_N_COMPLEX_BANDS)
    mel_fb_4 = torch.from_numpy(mel_fb_4_np).to(device=target_dev, dtype=torch.float32)
    cd_4 = torch.matmul(mel_fb_4, cd_dev).transpose(0, 1)
    cd_sum = cd_4.sum(dim=1)
    pos_cd = cd_sum > 1e-12
    med_cd = (
        float(torch.median(cd_sum[pos_cd]).item()) if bool(pos_cd.any().item()) else 1.0
    )
    cd_scale = float(SPECTRAL48_N_COMPLEX_BANDS) / max(med_cd, 1e-12)
    cd_flux_4 = torch.log1p(torch.clamp(cd_4, min=0.0) * cd_scale)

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

    feats_t = torch.cat(
        [log_mel_512, flux_512, log_mel_2048, cd_flux_4, stats_4], dim=1
    )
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
        else _IMPULSE_CHANNEL_INDICES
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
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 32)`` spectral48 array."""
    feats, f_times = extract_spectral48_frame_features(
        audio_path, sr=sr, hop_length=hop_length, y=y, device=device
    )
    return align_spectral48_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
    )
