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
