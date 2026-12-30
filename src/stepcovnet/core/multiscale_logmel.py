"""Multi-scale 80-band log-mel spectrogram extraction shared across placement stages."""

from __future__ import annotations

import pathlib

import librosa
import numpy as np

from stepcovnet.core import audio_io

SAMPLE_RATE = 44100
FRAME_RATE = 100
HOP_LENGTH = SAMPLE_RATE // FRAME_RATE
N_MELS = 80
FFT_SIZES = (1024, 2048, 4096)
N_CHANNELS = len(FFT_SIZES)
FEATURE_CACHE_SUFFIX = ".ddc_mel.npy"
LOG_EPS = 1e-16

__all__ = [
    "FEATURE_CACHE_SUFFIX",
    "FFT_SIZES",
    "FRAME_RATE",
    "HOP_LENGTH",
    "LOG_EPS",
    "N_CHANNELS",
    "N_MELS",
    "SAMPLE_RATE",
    "audio_to_ddc_logmel",
    "feature_cache_path",
    "load_mono_audio",
    "load_or_compute_ddc_logmel",
    "zscore_bands",
]


def load_mono_audio(audio_path: str | pathlib.Path) -> np.ndarray:
    """Load mono audio at 44.1 kHz.

    Args:
        audio_path: Path to an audio file.

    Returns:
        Float32 waveform with shape ``(num_samples,)``.
    """
    y, _sr = audio_io.load_audio(str(audio_path), sr=SAMPLE_RATE, mono=True)
    return np.asarray(y, dtype=np.float32)


def audio_to_ddc_logmel(audio: np.ndarray) -> np.ndarray:
    """Compute 80-band log-mel at 23/46/93 ms windows, 10 ms hop.

    Uses Librosa STFT sizes 1024/2048/4096 at 44.1 kHz (cited PRE recipe:
    ``schluter2014onset``, ``hamel2012multiscale``, ``donahue2017ddc``).

    Args:
        audio: Mono waveform at ``SAMPLE_RATE``.

    Returns:
        Array of shape ``(time, 80, 3)`` (log magnitude, not yet z-scored).
    """
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    channels = []
    n_frames = None
    for n_fft in FFT_SIZES:
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_fft=n_fft,
            hop_length=HOP_LENGTH,
            win_length=n_fft,
            n_mels=N_MELS,
            center=True,
            power=2.0,
        )
        log_mel = np.log(mel + LOG_EPS)
        if n_frames is None:
            n_frames = log_mel.shape[1]
        else:
            log_mel = log_mel[:, :n_frames]
        channels.append(log_mel.T.astype(np.float32))
    stacked = np.stack(channels, axis=-1)
    return stacked.astype(np.float32)


def zscore_bands(spec: np.ndarray) -> np.ndarray:
    """Standardize each frequency band and FFT scale across time.

    Args:
        spec: Log-mel array of shape ``(time, n_mels, n_channels)``.

    Returns:
        Z-scored array of the same shape and dtype float32.
    """
    mean = np.mean(spec, axis=0, keepdims=True)
    std = np.std(spec, axis=0, keepdims=True)
    return ((spec - mean) / (std + 1e-6)).astype(np.float32)


def feature_cache_path(audio_path: str | pathlib.Path) -> pathlib.Path:
    """Return the on-disk cache path for a multi-scale log-mel array.

    Args:
        audio_path: Path to the source audio file.

    Returns:
        Sibling ``*.ddc_mel.npy`` path.
    """
    path = pathlib.Path(audio_path)
    return path.with_name(path.stem + FEATURE_CACHE_SUFFIX)


def load_or_compute_ddc_logmel(
    audio_path: str | pathlib.Path,
    *,
    cache: bool = True,
) -> np.ndarray:
    """Load cached multi-scale log-mel features or compute and optionally save them.

    Args:
        audio_path: Path to the source audio file.
        cache: When True, read/write ``feature_cache_path``.

    Returns:
        Z-scored log-mel array of shape ``(time, 80, 3)``.
    """
    cache_path = feature_cache_path(audio_path)
    if cache and cache_path.is_file():
        loaded = np.load(cache_path)
        return np.asarray(loaded, dtype=np.float32)
    spec = zscore_bands(audio_to_ddc_logmel(load_mono_audio(audio_path)))
    if cache:
        np.save(cache_path, spec)
    return spec
