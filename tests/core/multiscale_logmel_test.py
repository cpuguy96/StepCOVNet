from __future__ import annotations

import pathlib

import numpy as np

from stepcovnet.core import multiscale_logmel


def test_audio_to_ddc_logmel_and_zscore_shapes() -> None:
    audio = np.sin(
        2.0
        * np.pi
        * 440.0
        * np.arange(multiscale_logmel.SAMPLE_RATE // 2, dtype=np.float32)
        / multiscale_logmel.SAMPLE_RATE
    )
    spec = multiscale_logmel.audio_to_ddc_logmel(audio)
    assert spec.ndim == 3
    assert spec.shape[1:] == (
        multiscale_logmel.N_MELS,
        multiscale_logmel.N_CHANNELS,
    )
    z = multiscale_logmel.zscore_bands(spec)
    assert z.shape == spec.shape
    assert z.dtype == np.float32
    assert np.isfinite(z).all()


def test_feature_cache_path_uses_ddc_mel_suffix(tmp_path: pathlib.Path) -> None:
    audio_path = tmp_path / "song.ogg"
    cache_path = multiscale_logmel.feature_cache_path(audio_path)
    assert cache_path == tmp_path / f"song{multiscale_logmel.FEATURE_CACHE_SUFFIX}"


def test_load_or_compute_ddc_logmel_cache_roundtrip(tmp_path: pathlib.Path) -> None:
    import soundfile as sf

    wav_path = tmp_path / "tone.wav"
    t = np.arange(multiscale_logmel.SAMPLE_RATE // 4, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t / multiscale_logmel.SAMPLE_RATE)
    sf.write(str(wav_path), wave, multiscale_logmel.SAMPLE_RATE)

    mono = multiscale_logmel.load_mono_audio(wav_path)
    assert mono.dtype == np.float32
    assert mono.ndim == 1

    uncached = multiscale_logmel.load_or_compute_ddc_logmel(wav_path, cache=False)
    cache_path = multiscale_logmel.feature_cache_path(wav_path)
    assert not cache_path.exists()

    computed = multiscale_logmel.load_or_compute_ddc_logmel(wav_path, cache=True)
    assert cache_path.is_file()
    np.testing.assert_allclose(computed, uncached, atol=1e-6)

    cached = multiscale_logmel.load_or_compute_ddc_logmel(wav_path, cache=True)
    np.testing.assert_array_equal(cached, computed)
