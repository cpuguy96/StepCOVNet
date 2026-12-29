"""Fast single-decode audio bandwidth and native-SR sharp-flux helpers."""

from __future__ import annotations

import functools
import math
import pathlib

import librosa
import numpy as np
import soundfile as sf
import torch

from stepcovnet.dataset_prep import models
from stepcovnet.slot48 import pack_ergonomics, spectral48
from stepcovnet.slot48 import slots as slot48_slots

__all__ = [
    "audit_song_audio_fast",
    "compute_bandwidth_from_waveform",
    "compute_flux_peak_from_waveform",
    "compute_peak_from_flux",
    "extract_beat_times_for_flux",
]

_MAX_FLUX_BEATS: int = 320
_BW_N_FFT: int = 2048
_BW_HOP_LENGTH: int = 512


@functools.lru_cache(maxsize=16)
def _cached_flux_mel_fb(sr: int, n_fft: int) -> torch.Tensor:
    """Return cached 8-band 30..11025 Hz sharp-flux mel filterbank tensor."""
    fb = librosa.filters.mel(
        sr=int(sr),
        n_fft=int(n_fft),
        n_mels=spectral48.SPECTRAL48_N_MELS,
        fmin=30.0,
        fmax=min(float(spectral48.SPECTRAL48_SR) * 0.5, float(sr) * 0.5),
    ).astype(np.float32)
    return torch.from_numpy(fb)


@functools.lru_cache(maxsize=8)
def _cached_hann_window(n_fft: int) -> torch.Tensor:
    """Return cached periodic float32 Hann window of length ``n_fft``."""
    return torch.hann_window(int(n_fft), periodic=True, dtype=torch.float32)


def extract_beat_times_for_flux(pack: models.ParsedSongPack) -> np.ndarray | None:
    """Return up to 320 GT beat timestamps in seconds, or ``None`` if unusable.

    Args:
        pack: Parsed song pack with timing segments and charts.

    Returns:
        1D ``float64`` array of GT beat timestamps, or ``None``.
    """
    ref_chart = next(
        (
            c
            for c in pack.charts
            if c.times_sec
            and str(c.summary.difficulty or "").strip().lower()
            in pack_ergonomics.STANDARD_DIFFICULTIES
        ),
        None,
    ) or next((c for c in pack.charts if c.times_sec), None)
    segments = models.resolve_timing_segments(pack.metadata, ref_chart)
    if not segments or any(
        not (
            math.isfinite(float(s.bpm))
            and float(s.bpm) > 0.0
            and math.isfinite(float(s.start_beat))
            and math.isfinite(float(getattr(s, "start_time_sec", 0.0)))
        )
        for s in segments
    ):
        return None
    max_time = max(
        (float(ch.times_sec[-1]) for ch in pack.charts if ch.times_sec), default=0.0
    )
    if not math.isfinite(max_time) or max_time <= 2.0:
        return None
    if not math.isfinite(float(pack.metadata.offset_sec)):
        return None
    n_beats = int(
        slot48_slots.time_to_beat(max_time, pack.metadata.offset_sec, segments)
    )
    if n_beats < 8:
        return None
    return np.array(
        [
            slot48_slots.beat_to_time_sec(float(b), pack.metadata.offset_sec, segments)
            for b in range(min(n_beats, _MAX_FLUX_BEATS))
        ],
        dtype=np.float64,
    )


def compute_peak_from_flux(
    flux: np.ndarray,
    f_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    hop_sec: float,
    max_window_ms: float = 35.0,
) -> float | None:
    """Compute sub-frame beat-centered onset-flux peak residual in milliseconds.

    Args:
        flux: 1D frame-level positive onset-flux curve.
        f_times: 1D frame timestamps in seconds.
        beat_times: 1D GT beat timestamps in seconds.
        hop_sec: Frame hop duration in seconds.
        max_window_ms: Half-window in milliseconds around each GT beat.

    Returns:
        Sub-frame peak residual in milliseconds, or ``None`` if insufficient data.
    """
    hop_s = float(hop_sec)
    if (
        flux.size < 16
        or f_times.size != flux.size
        or not (math.isfinite(hop_s) and hop_s > 0.0)
        or not bool(np.all(np.isfinite(flux)))
        or not bool(np.all(np.isfinite(f_times)))
    ):
        return None
    hop_ms = 1000.0 * hop_s
    radius = max(1, int(round(float(max_window_ms) / hop_ms)))
    offsets_sec = np.arange(-radius, radius + 1, dtype=np.float64) * hop_s
    t_min = float(f_times[0]) + radius * hop_s
    t_max = float(f_times[-1]) - radius * hop_s
    acc = np.zeros((2 * radius + 1,), dtype=np.float64)
    count = 0
    for bt in beat_times:
        if t_min <= float(bt) <= t_max:
            acc += np.interp(float(bt) + offsets_sec, f_times, flux)
            count += 1
    if count < 8 or float(np.max(acc)) <= 1e-8:
        return None
    peak_i = int(np.argmax(acc))
    frac = 0.0
    if 0 < peak_i < acc.size - 1:
        y0, y1, y2 = float(acc[peak_i - 1]), float(acc[peak_i]), float(acc[peak_i + 1])
        denom = min(y0 - 2.0 * y1 + y2, -1e-12)
        frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float((peak_i - radius + frac) * hop_ms)


@torch.inference_mode()
def compute_bandwidth_from_waveform(
    y: np.ndarray,
    *,
    src_sr: int,
    loaded_sr: int,
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
) -> tuple[int, float, bool]:
    """Compute ``14-16 kHz`` vs ``1-4 kHz`` 75th-pct ratio using fast ``torch.stft``.

    Args:
        y: Mono float32 audio waveform slice.
        src_sr: Reported source sample rate in Hz.
        loaded_sr: Decoded waveform sample rate in Hz.
        min_sr: Minimum acceptable source sample rate in Hz.
        min_hf_ratio_db: Minimum acceptable HF/mid band ratio in dB.

    Returns:
        Tuple ``(source_sr, hf_ratio_db, passed)``.
    """
    if y.size < _BW_N_FFT or src_sr < int(min_sr) or not bool(np.all(np.isfinite(y))):
        return src_sr, -120.0, False
    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    stft_pow = (
        torch.stft(
            y_t,
            n_fft=_BW_N_FFT,
            hop_length=_BW_HOP_LENGTH,
            window=_cached_hann_window(_BW_N_FFT),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        .abs()
        .pow(2)
        .numpy()
    )
    freqs = librosa.fft_frequencies(sr=int(loaded_sr), n_fft=_BW_N_FFT)
    mid_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    hf_mask = (freqs >= 14000.0) & (freqs <= 16000.0)
    if not (np.any(mid_mask) and np.any(hf_mask)):
        return src_sr, -120.0, False
    mid_e = float(np.percentile(np.mean(stft_pow[mid_mask], axis=0), 75))
    hf_e = float(np.percentile(np.mean(stft_pow[hf_mask], axis=0), 75))
    if not (math.isfinite(mid_e) and math.isfinite(hf_e) and mid_e > 1e-12):
        return src_sr, -120.0, False
    ratio_db = float(10.0 * np.log10(max(hf_e, 1e-15) / mid_e))
    return (
        src_sr,
        ratio_db,
        bool(src_sr >= int(min_sr) and ratio_db >= float(min_hf_ratio_db)),
    )


@torch.inference_mode()
def compute_flux_peak_from_waveform(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    *,
    max_window_ms: float = 35.0,
) -> float | None:
    """Compute native-SR 8-band sharp onset-flux peak without resampling.

    Scales ``n_fft`` and ``hop_length`` proportionally with ``sr / 22050`` so
    44.1 kHz tracks keep the exact ``2.90 ms`` hop and ``23.2 ms`` window with
    ``< 0.001 ms`` parity against ``extract_spectral48_frame_features``.

    Args:
        y: Mono float32 waveform prefix covering ``beat_times``.
        sr: Waveform sample rate in Hz.
        beat_times: 1D GT beat timestamps in seconds.
        max_window_ms: Half-window in milliseconds around each GT beat.

    Returns:
        Estimated onset-flux peak residual in ms, or ``None``.
    """
    if int(sr) <= 0 or y.size < 512 or not bool(np.all(np.isfinite(y))):
        return None
    if float(np.max(np.abs(y))) <= 1e-9:
        return None
    scale_sr = max(1, int(round(float(sr) / float(spectral48.SPECTRAL48_SR))))
    n_fft = spectral48.SPECTRAL48_N_FFT_SHARP * scale_sr
    hop = spectral48.SPECTRAL48_HOP_LENGTH * scale_sr
    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    s_pow = (
        torch.stft(
            y_t,
            n_fft=n_fft,
            hop_length=hop,
            window=_cached_hann_window(n_fft),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        .abs()
        .pow(2)
    )
    if not bool(torch.isfinite(s_pow).all().item()):
        return None
    mel_fb = _cached_flux_mel_fb(int(sr), n_fft)
    mel = torch.matmul(mel_fb, s_pow).transpose(0, 1)
    mel_sum = mel.sum(dim=1)
    pos = mel_sum > 1e-12
    med = float(torch.median(mel_sum[pos]).item()) if bool(pos.any().item()) else 1.0
    scale = float(spectral48.SPECTRAL48_N_MELS) / max(med, 1e-12)
    log_mel = torch.log1p(torch.clamp(mel, min=0.0) * scale)
    flux_t = torch.zeros_like(log_mel)
    flux_t[1:] = torch.clamp(log_mel[1:] - log_mel[:-1], min=0.0)
    flux = flux_t.sum(dim=1).numpy().astype(np.float64)
    hop_sec = float(hop) / float(sr)
    f_times = np.arange(flux.size, dtype=np.float64) * hop_sec
    return compute_peak_from_flux(
        flux, f_times, beat_times, hop_sec=hop_sec, max_window_ms=max_window_ms
    )


def audit_song_audio_fast(
    audio_path: pathlib.Path,
    pack: models.ParsedSongPack,
    *,
    need_flux: bool,
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
    probe_duration_sec: float = 20.0,
    max_window_ms: float = 35.0,
) -> tuple[int, float, bool, float | None] | None:
    """Single-decode bandwidth + native-SR sharp-flux audit via ``soundfile``.

    Returns ``None`` when ``soundfile`` cannot decode ``audio_path`` (e.g.,
    unsupported codecs), signaling callers to fall back to ``librosa.load``.

    Args:
        audio_path: Audio file path.
        pack: Parsed song pack for GT beat timestamps.
        need_flux: When True and bandwidth passes, also compute flux peak.
        min_sr: Minimum acceptable source sample rate in Hz.
        min_hf_ratio_db: Minimum acceptable HF/mid ratio in dB.
        probe_duration_sec: Middle window length for bandwidth measurement.
        max_window_ms: Half-window in ms around GT beats for flux peak.

    Returns:
        Tuple ``(src_sr, hf_ratio_db, bw_ok, flux_peak_ms)``, or ``None``.
    """
    probe_dur = float(probe_duration_sec)
    if not (math.isfinite(probe_dur) and probe_dur > 0.0):
        return None
    try:
        info = sf.info(str(audio_path))
        src_sr = int(info.samplerate)
        raw_dur = float(info.duration)
    except (OSError, RuntimeError, ValueError, OverflowError):
        return None
    if src_sr <= 0:
        return None
    total_dur = raw_dur if (math.isfinite(raw_dur) and raw_dur > 0.0) else 0.0
    mid_offset = max(0.0, 0.5 * total_dur - 0.5 * probe_dur) if total_dur > 0 else 0.0
    if src_sr < int(min_sr):
        return src_sr, -120.0, False, None

    beat_times = extract_beat_times_for_flux(pack) if need_flux else None
    try:
        if beat_times is not None:
            flux_end = max(0.0, float(np.max(beat_times)) + 0.5)
            read_sec = max(flux_end, mid_offset + probe_dur)
            y, loaded_sr = sf.read(
                str(audio_path),
                frames=int(math.ceil(read_sec * src_sr)),
                dtype="float32",
                always_2d=False,
            )
            if y.ndim == 2:
                y = y.mean(axis=1)
            s0 = int(mid_offset * loaded_sr)
            y_mid = y[s0 : s0 + int(probe_dur * loaded_sr)]
        else:
            y_mid, loaded_sr = sf.read(
                str(audio_path),
                start=int(mid_offset * src_sr),
                frames=int(probe_dur * src_sr),
                dtype="float32",
                always_2d=False,
            )
            if y_mid.ndim == 2:
                y_mid = y_mid.mean(axis=1)
            y = y_mid
    except (OSError, RuntimeError, ValueError, OverflowError):
        return None

    sr_out, hf_db, bw_ok = compute_bandwidth_from_waveform(
        y_mid,
        src_sr=src_sr,
        loaded_sr=int(loaded_sr),
        min_sr=min_sr,
        min_hf_ratio_db=min_hf_ratio_db,
    )
    flux_ms: float | None = None
    if bw_ok and beat_times is not None:
        flux_end = max(0.0, float(np.max(beat_times)) + 0.5)
        flux_frames = max(0, int(math.ceil(flux_end * int(loaded_sr))))
        flux_ms = compute_flux_peak_from_waveform(
            y[:flux_frames],
            int(loaded_sr),
            beat_times,
            max_window_ms=max_window_ms,
        )
    return sr_out, hf_db, bw_ok, flux_ms
