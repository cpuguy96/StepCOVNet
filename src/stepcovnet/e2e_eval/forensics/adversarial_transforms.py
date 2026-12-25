"""Deterministic eval-time audio stress transforms and GT timing remapping."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import librosa
import numpy as np
from scipy import ndimage, signal

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import types

DEFAULT_SAMPLE_RATE = 22050


@dataclasses.dataclass(frozen=True)
class AudioTransformSpec:
    """Deterministic eval-time audio stress transform spec.

    Attributes:
        name: Unique variant identifier.
        family: Transform family name.
        params: Transform keyword arguments.
        gt_time_mode: GT remap mode (``scale_inv_rate``/``shift_sec``/``unchanged``).
    """

    name: str
    family: str
    params: dict[str, Any]
    gt_time_mode: str = "unchanged"


DEFAULT_TRANSFORM_SPECS = (
    AudioTransformSpec(
        "tempo_plus_3pct", "tempo_stretch", {"rate": 1.03}, "scale_inv_rate"
    ),
    AudioTransformSpec(
        "tempo_minus_3pct", "tempo_stretch", {"rate": 0.97}, "scale_inv_rate"
    ),
    AudioTransformSpec("pitch_plus_2st", "pitch_shift", {"n_steps": 2.0}),
    AudioTransformSpec("pitch_minus_2st", "pitch_shift", {"n_steps": -2.0}),
    AudioTransformSpec("sync_plus_9ms", "sync_jitter", {"shift_ms": 9.0}, "shift_sec"),
    AudioTransformSpec(
        "sync_minus_9ms", "sync_jitter", {"shift_ms": -9.0}, "shift_sec"
    ),
    AudioTransformSpec(
        "bitrate_bandlimit_10k",
        "bitrate_bandlimit",
        {"cutoff_hz": 10000.0, "quant_bits": 10, "noise_db": -54.0},
    ),
    AudioTransformSpec(
        "stem_percussive_plus_6db",
        "stem_balance",
        {"harmonic_gain_db": -6.0, "percussive_gain_db": 6.0},
    ),
    AudioTransformSpec(
        "stem_harmonic_plus_6db",
        "stem_balance",
        {"harmonic_gain_db": 6.0, "percussive_gain_db": -6.0},
    ),
)


def _prep(waveform: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return ``(channels, samples)`` float32 view and whether input was 1D."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")


def _fin(ch: np.ndarray, was_1d: bool, target_len: int | None = None) -> np.ndarray:
    """Restore dimensionality, exact length, finiteness, and peak headroom."""
    out = np.nan_to_num(
        np.asarray(ch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if target_len is not None and out.shape[1] != target_len:
        out = (
            out[:, :target_len]
            if out.shape[1] > target_len
            else np.pad(out, ((0, 0), (0, target_len - out.shape[1])))
        )
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak
    return out[0] if was_1d else out


def _n_fft(n: int) -> int:
    """Return a librosa-safe power-of-two ``n_fft`` for short clips."""
    return 2048 if n >= 2048 else max(16, 1 << (n.bit_length() - 1))


def apply_tempo_stretch(
    waveform: np.ndarray, sample_rate: int, *, rate: float
) -> tuple[np.ndarray, float]:
    """Time-stretch audio by ``rate`` preserving pitch; returns ``(audio, 1/rate)``.

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        rate: Playback speed factor (``1.03`` = ``+3%`` faster).

    Returns:
        Tuple ``(stretched_audio, time_scale)`` where ``time_scale = 1.0 / rate``.

    Raises:
        ValueError: If ``sample_rate <= 0`` or ``rate`` is non-positive/non-finite.
    """
    if sample_rate <= 0 or not (rate > 0.0 and math.isfinite(rate)):
        raise ValueError(f"Invalid sample_rate={sample_rate} or rate={rate}")
    ch, was_1d = _prep(waveform)
    if ch.shape[1] < 2 or abs(rate - 1.0) < 1e-9:
        return _fin(ch.copy(), was_1d), 1.0
    nf, tlen = _n_fft(ch.shape[1]), max(1, int(round(ch.shape[1] / float(rate))))
    out = np.stack(
        [librosa.effects.time_stretch(c, rate=float(rate), n_fft=nf) for c in ch]
    )
    return _fin(out, was_1d, tlen), 1.0 / float(rate)


def apply_pitch_shift(
    waveform: np.ndarray, sample_rate: int, *, n_steps: float
) -> np.ndarray:
    """Return pitch-shifted audio preserving exact duration and GT timestamps.

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        n_steps: Semitone offset.

    Raises:
        ValueError: If ``sample_rate <= 0``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    ch, was_1d = _prep(waveform)
    if ch.shape[1] < 2 or abs(n_steps) < 1e-9:
        return _fin(ch.copy(), was_1d)
    nf = _n_fft(ch.shape[1])
    out = np.stack(
        [
            librosa.effects.pitch_shift(
                c, sr=int(sample_rate), n_steps=float(n_steps), n_fft=nf
            )
            for c in ch
        ]
    )
    return _fin(out, was_1d, ch.shape[1])


def apply_sync_jitter(
    waveform: np.ndarray, sample_rate: int, *, shift_ms: float
) -> tuple[np.ndarray, float]:
    """Shift audio by ``shift_ms`` ms (ITG2/Null sync convention).

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        shift_ms: Audio delay in ms (positive delays audio and shifts GT later).

    Returns:
        Tuple ``(shifted_waveform, actual_shift_sec)``.

    Raises:
        ValueError: If ``sample_rate <= 0``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    ch, was_1d = _prep(waveform)
    n, shift = ch.shape[1], int(round((float(shift_ms) / 1000.0) * float(sample_rate)))
    if shift == 0 or n == 0:
        return _fin(ch.copy(), was_1d), 0.0
    out = np.zeros_like(ch)
    if 0 < shift < n:
        out[:, shift:] = ch[:, : n - shift]
    elif -n < shift < 0:
        out[:, : n + shift] = ch[:, -shift:]
    return _fin(out, was_1d, n), float(shift) / float(sample_rate)


def apply_bitrate_bandlimit(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    cutoff_hz: float = 10000.0,
    quant_bits: int = 10,
    noise_db: float = -54.0,
    seed: int = 42,
) -> np.ndarray:
    """Return lossy MP3 proxy via zero-phase low-pass filter and mild noise.

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        cutoff_hz: Low-pass cutoff frequency in Hz (capped below Nyquist).
        quant_bits: Uniform bit-depth quantization bits (``>= 4``).
        noise_db: Relative Gaussian quantization-noise floor in dBFS.
        seed: Deterministic RNG seed.

    Raises:
        ValueError: If ``sample_rate <= 0``, ``cutoff_hz <= 0``, or ``quant_bits < 4``.
    """
    if sample_rate <= 0 or cutoff_hz <= 0.0 or quant_bits < 4:
        raise ValueError(
            f"Invalid params: sr={sample_rate}, cutoff={cutoff_hz}, bits={quant_bits}"
        )
    ch, was_1d = _prep(waveform)
    n, nyq = ch.shape[1], 0.5 * float(sample_rate)
    sos = signal.butter(4, min(float(cutoff_hz), 0.85 * nyq) / nyq, "low", output="sos")
    filt = (
        signal.sosfiltfilt(sos, ch, axis=1)
        if n > 16
        else (signal.sosfilt(sos, ch, axis=1) if n > 0 else ch.copy())
    )
    levels = float((1 << (int(quant_bits) - 1)) - 1)
    quant = np.round(np.clip(filt, -1.0, 1.0) * levels) / levels
    noise = np.random.default_rng(int(seed)).normal(
        0.0, 10.0 ** (float(noise_db) / 20.0), quant.shape
    )
    return _fin(quant + noise, was_1d, n)


def apply_stem_balance(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    harmonic_gain_db: float = 0.0,
    percussive_gain_db: float = 0.0,
    kernel_size: int = 11,
) -> np.ndarray:
    """Return STFT median-filter HPSS harmonic-vs-percussive gain-tilted audio.

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        harmonic_gain_db: Gain in dB on the harmonic soft mask.
        percussive_gain_db: Gain in dB on the percussive soft mask.
        kernel_size: Median-filter kernel width (``>= 3``).

    Raises:
        ValueError: If ``sample_rate <= 0`` or ``kernel_size < 3``.
    """
    if sample_rate <= 0 or kernel_size < 3:
        raise ValueError(f"Invalid sr={sample_rate} or kernel_size={kernel_size}")
    ch, was_1d = _prep(waveform)
    n = ch.shape[1]
    if n < 64:
        return _fin(ch.copy(), was_1d, n)
    np_, k = min(1024, n), int(kernel_size)
    gh = 10.0 ** (float(harmonic_gain_db) / 20.0)
    gp = 10.0 ** (float(percussive_gain_db) / 20.0)
    outs = []
    for c in ch:
        _, _, z = signal.stft(c, fs=float(sample_rate), nperseg=np_, noverlap=np_ // 2)
        mag = np.abs(z)
        mh = np.asarray(ndimage.median_filter(mag, size=(1, k)), dtype=np.float32)
        mp = np.asarray(ndimage.median_filter(mag, size=(k, 1)), dtype=np.float32)
        mh2 = mh * mh
        mp2 = mp * mp
        _, yr = signal.istft(
            z * ((mh2 * gh + mp2 * gp) / (mh2 + mp2 + 1e-12)),
            fs=float(sample_rate),
            nperseg=np_,
            noverlap=np_ // 2,
        )
        outs.append(yr)
    return _fin(np.stack(outs), was_1d, n)


def apply_audio_transform(
    waveform: np.ndarray,
    sample_rate: int,
    spec: AudioTransformSpec,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dispatch ``spec`` on an in-memory waveform with GT timing metadata.

    Args:
        waveform: Input 1D ``(N,)`` or 2D ``(C, N)`` audio array.
        sample_rate: Positive sample rate in Hz.
        spec: Transform specification to apply.
        seed: Deterministic seed for stochastic proxy transforms.

    Returns:
        Tuple ``(audio, {"time_scale": float, "time_shift_sec": float})``.

    Raises:
        ValueError: If ``spec.family`` is unsupported.
    """
    fam, p = spec.family, spec.params
    if fam == "tempo_stretch":
        out, sc = apply_tempo_stretch(waveform, sample_rate, rate=float(p["rate"]))
        return out, {"time_scale": float(sc), "time_shift_sec": 0.0}
    if fam == "pitch_shift":
        return apply_pitch_shift(waveform, sample_rate, n_steps=float(p["n_steps"])), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    if fam == "sync_jitter":
        out, sh = apply_sync_jitter(
            waveform, sample_rate, shift_ms=float(p["shift_ms"])
        )
        return out, {"time_scale": 1.0, "time_shift_sec": float(sh)}
    if fam == "bitrate_bandlimit":
        return apply_bitrate_bandlimit(waveform, sample_rate, seed=int(seed), **p), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    if fam == "stem_balance":
        return apply_stem_balance(waveform, sample_rate, **p), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    raise ValueError(f"Unsupported transform family {fam!r}")


def transform_song_group(
    song: types.E2eSongGroup,
    *,
    time_scale: float = 1.0,
    time_shift_sec: float = 0.0,
    audio_path: str | None = None,
) -> types.E2eSongGroup:
    """Return a copy of ``song`` with GT timestamps and BPM aligned to audio.

    Args:
        song: Original :class:`E2eSongGroup`.
        time_scale: Multiplicative timestamp scale (``1.0 / rate`` for tempo).
        time_shift_sec: Additive timestamp shift in seconds.
        audio_path: Optional replacement path for ephemeral perturbed audio.

    Raises:
        ValueError: If ``time_scale`` is not positive finite.
    """
    if not (time_scale > 0.0 and math.isfinite(time_scale)):
        raise ValueError(f"time_scale must be positive finite, got {time_scale}")
    sc, sh, g = float(time_scale), float(time_shift_sec), song.oracle_grid
    new_grid = beat_tracking.BeatGrid(
        np.asarray(g.beat_times, np.float64) * sc + sh,
        np.asarray(g.downbeat_times, np.float64) * sc + sh,
        float(g.bpm) / sc,
        g.tracker,
    )
    new_charts = tuple(
        dataclasses.replace(
            c, gt_times_sec=np.asarray(c.gt_times_sec, np.float64) * sc + sh
        )
        for c in song.charts
    )
    return types.E2eSongGroup(
        song.song_key,
        song.normalized_id,
        song.audio_path if audio_path is None else audio_path,
        new_grid,
        float(song.gt_bpm) / sc,
        new_charts,
    )


def build_synthetic_canary_songs(
    n_songs: int, *, clip_sec: float = 8.0, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[list[types.E2eSongGroup], dict[str, tuple[np.ndarray, int]]]:
    """Return deterministic in-memory ID canary songs and waveforms for dry runs."""
    n_samples = max(256, int(round(clip_sec * sample_rate)))
    t = np.linspace(0.0, n_samples / float(sample_rate), n_samples, False)
    bpms = (108.0, 128.0, 140.0, 162.0)
    songs: list[types.E2eSongGroup] = []
    audio: dict[str, tuple[np.ndarray, int]] = {}
    for i in range(int(n_songs)):
        corpus, bpm = ("final_data" if i % 2 == 0 else "multigenre"), bpms[i % 4]
        step = 60.0 / bpm
        nb = max(4, int(math.floor(clip_sec / step)))
        bt = np.arange(nb, dtype=np.float64) * step
        key = f"{corpus}/canary_{i:02d}"
        gt_t = np.linspace(step, max(step * 1.5, bt[-1]), nb)
        chart = types.E2eChartGroundTruth(
            key,
            f"canary_{i:02d}",
            "challenge",
            8 + (i % 6),
            gt_t,
            np.ones(gt_t.size, np.int64),
            nb,
            2.0 + float(i % 5),
            np.linspace(1.0, float(nb - 1), gt_t.size),
        )
        songs.append(
            types.E2eSongGroup(
                key,
                f"canary_{i:02d}",
                f"in_memory://{key}.wav",
                beat_tracking.BeatGrid(bt, bt[::4], bpm, "oracle"),
                bpm,
                (chart,),
            )
        )
        pulse = np.zeros_like(t)
        for bi in np.clip((bt * sample_rate).astype(np.int64), 0, n_samples - 1):
            end = min(n_samples, int(bi) + 64)
            pulse[int(bi) : end] = 0.45 * np.hanning(max(1, end - int(bi)))
        harm = 0.35 * np.sin(2.0 * np.pi * (220.0 * 2.0 ** ((i % 7) / 12.0)) * t)
        audio[key] = ((harm + pulse).astype(np.float32), int(sample_rate))
    return songs, audio


__all__ = [
    "AudioTransformSpec",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_TRANSFORM_SPECS",
    "apply_audio_transform",
    "apply_bitrate_bandlimit",
    "apply_pitch_shift",
    "apply_stem_balance",
    "apply_sync_jitter",
    "apply_tempo_stretch",
    "build_synthetic_canary_songs",
    "transform_song_group",
]
