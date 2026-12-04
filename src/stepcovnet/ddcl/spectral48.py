"""Beat-phase-synced 48-slot multi-resolution spectral transient features.

Extracts 32-channel ``(n_beats, 48, 32)`` ``float16`` ``*.spectral48.npy``
tensors sampled at exact beat-synchronous 48-slot timestamps from
``sr=22050``, ``hop_length=64`` (~2.9 ms) multi-resolution STFTs
(``n_fft=512`` transient/phase + ``n_fft=2048`` harmonic).
"""

from __future__ import annotations

import os

import librosa
import numpy as np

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


def _song_median_log_mel(
    s_pow: np.ndarray,
    *,
    sr: int,
    n_fft: int,
    n_mels: int,
) -> np.ndarray:
    """Compute song-median-normalized ``log1p`` mel spectrogram ``(T, n_mels)``."""
    mel_fb = librosa.filters.mel(
        sr=int(sr),
        n_fft=int(n_fft),
        n_mels=int(n_mels),
        fmin=30.0,
        fmax=float(sr) * 0.5,
    ).astype(np.float32)
    mel = (mel_fb @ s_pow).T
    mel_sum = np.sum(mel, axis=1)
    pos = mel_sum > 1e-12
    med = float(np.median(mel_sum[pos])) if np.any(pos) else 1.0
    scale = float(n_mels) / max(med, 1e-12)
    return np.log1p(np.maximum(mel, 0.0) * scale).astype(np.float32)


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

    Returns:
        Tuple ``(features, frame_times)`` where ``features`` has shape
        ``(n_stft_frames, 32)`` (float32) and ``frame_times`` has shape
        ``(n_stft_frames,)`` (float64 seconds).
    """
    y, actual_sr = librosa.load(os.fspath(audio_path), sr=int(sr), mono=True)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or float(np.max(np.abs(y))) <= 1e-9:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, SPECTRAL48_FEATURE_DIM), dtype=np.float32)
        return empty_f, empty_t

    stft_sharp = librosa.stft(
        y, n_fft=int(n_fft_sharp), hop_length=int(hop_length), center=True
    )
    s_mag_sharp = np.abs(stft_sharp).astype(np.float32)
    s_pow_sharp = s_mag_sharp * s_mag_sharp
    n_frames = int(s_mag_sharp.shape[1])
    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=int(actual_sr), hop_length=int(hop_length)
    ).astype(np.float64)

    log_mel_512 = _song_median_log_mel(
        s_pow_sharp,
        sr=int(actual_sr),
        n_fft=int(n_fft_sharp),
        n_mels=SPECTRAL48_N_MELS,
    )
    flux_512 = np.maximum(
        0.0, np.diff(log_mel_512, axis=0, prepend=log_mel_512[:1])
    ).astype(np.float32)

    stft_harm = librosa.stft(
        y, n_fft=int(n_fft_harm), hop_length=int(hop_length), center=True
    )
    s_mag_harm = np.abs(stft_harm).astype(np.float32)
    if s_mag_harm.shape[1] < n_frames:
        s_mag_harm = np.pad(s_mag_harm, ((0, 0), (0, n_frames - s_mag_harm.shape[1])))
    else:
        s_mag_harm = s_mag_harm[:, :n_frames]
    s_pow_harm = s_mag_harm * s_mag_harm
    log_mel_2048 = _song_median_log_mel(
        s_pow_harm,
        sr=int(actual_sr),
        n_fft=int(n_fft_harm),
        n_mels=SPECTRAL48_N_MELS,
    )

    # 4-band complex-domain / phase-deviation onset flux (n_fft=512).
    phi = np.angle(stft_sharp).astype(np.float64)
    mag_prev = np.concatenate([s_mag_sharp[:, :1], s_mag_sharp[:, :-1]], axis=1)
    phi_prev = np.concatenate([phi[:, :1], phi[:, :-1]], axis=1)
    phi_prev2 = (
        np.concatenate([phi[:, :2], phi[:, :-2]], axis=1) if n_frames >= 2 else phi_prev
    )
    s_pred = mag_prev * np.exp(1j * (2.0 * phi_prev - phi_prev2))
    cd_dev = np.abs(stft_sharp - s_pred).astype(np.float32)
    mel_fb_4 = librosa.filters.mel(
        sr=int(actual_sr),
        n_fft=int(n_fft_sharp),
        n_mels=SPECTRAL48_N_COMPLEX_BANDS,
        fmin=30.0,
        fmax=float(actual_sr) * 0.5,
    ).astype(np.float32)
    cd_4 = (mel_fb_4 @ cd_dev).T
    cd_sum = np.sum(cd_4, axis=1)
    pos_cd = cd_sum > 1e-12
    med_cd = float(np.median(cd_sum[pos_cd])) if np.any(pos_cd) else 1.0
    cd_scale = float(SPECTRAL48_N_COMPLEX_BANDS) / max(med_cd, 1e-12)
    cd_flux_4 = np.log1p(np.maximum(cd_4, 0.0) * cd_scale).astype(np.float32)

    # 4 high-res RMS / local contrast / temporal-diff / peak-sharpness channels.
    rms_raw = librosa.feature.rms(
        y=y, frame_length=int(n_fft_sharp), hop_length=int(hop_length), center=True
    )[0].astype(np.float32)
    if rms_raw.shape[0] < n_frames:
        rms_raw = np.pad(rms_raw, (0, n_frames - rms_raw.shape[0]))
    else:
        rms_raw = rms_raw[:n_frames]
    rms_pos = rms_raw > 1e-6
    med_rms = float(np.median(rms_raw[rms_pos])) if np.any(rms_pos) else 1.0
    rms_log = np.log1p(np.maximum(rms_raw / max(med_rms, 1e-8), 0.0)).astype(np.float32)
    local_bg = _moving_average_1d(rms_log, radius=8)
    local_contrast = np.maximum(0.0, rms_log - local_bg).astype(np.float32)
    temporal_diff = np.maximum(0.0, np.diff(rms_log, prepend=rms_log[:1])).astype(
        np.float32
    )
    rms_prev = np.concatenate([rms_log[:1], rms_log[:-1]])
    rms_next = np.concatenate([rms_log[1:], rms_log[-1:]])
    peak_sharpness = np.maximum(0.0, rms_log - 0.5 * (rms_prev + rms_next)).astype(
        np.float32
    )
    stats_4 = np.stack([rms_log, local_contrast, temporal_diff, peak_sharpness], axis=1)

    feats = np.concatenate(
        [log_mel_512, flux_512, log_mel_2048, cd_flux_4, stats_4], axis=1
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=64.0, neginf=0.0).astype(np.float32)
    return feats, frame_times


def align_spectral48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = SPECTRAL48_N_SLOTS,
) -> np.ndarray:
    """Sample multi-res STFT features at exact 48-slot beat timestamps.

    Evaluates exact slot center timestamps ``t0 + ((s + 0.5) / n_slots) * (t1 - t0)``
    via linear interpolation (``0.0`` outside ``[t_0, t_last]``), and takes
    per-slot interval max for impulsive onset/peak channels when STFT frames
    fall inside a slot window.

    Args:
        frame_features: Frame features ``(T_stft, 32)``.
        frame_times: STFT frame center timestamps ``(T_stft,)`` in seconds.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Beat-phase-synced slots per beat (default 48).

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 32)``.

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

    src64 = frame_features.astype(np.float64, copy=False)
    aligned = np.empty((slot_times.shape[0], n_feat), dtype=np.float32)
    for ch in range(n_feat):
        aligned[:, ch] = np.interp(
            slot_times, frame_times, src64[:, ch], left=0.0, right=0.0
        ).astype(np.float32)

    left = np.searchsorted(frame_times, bin_starts, side="left")
    right = np.searchsorted(frame_times, bin_ends, side="left")
    nonempty = right > left
    if np.any(nonempty):
        ne_idx = np.flatnonzero(nonempty)
        l_ne = left[ne_idx]
        r_ne = right[ne_idx]
        for ch in _IMPULSE_CHANNEL_INDICES:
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
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 32)`` spectral48 array."""
    feats, f_times = extract_spectral48_frame_features(
        audio_path, sr=sr, hop_length=hop_length
    )
    return align_spectral48_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
    )
