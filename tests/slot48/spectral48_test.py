from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.slot48 import spectral48


def test_spectral48_non_cuda_device_and_pad_branches(monkeypatch) -> None:
    sr = 22050
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    wav = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    # Non-cuda/cpu device falls back cleanly to cpu.
    feats, f_times = spectral48.extract_spectral48_frame_features(
        "unused.wav", y=wav, sr=sr, device="meta"
    )
    assert feats.shape[1] == spectral48.SPECTRAL48_FEATURE_DIM
    assert f_times.shape[0] == feats.shape[0]

    # Force short harmonic STFT / RMS outputs to exercise zero-pad branches.
    real_stft = torch.stft

    def _short_harm_stft(inp: torch.Tensor, *args: object, **kwargs: object):
        out = real_stft(inp, *args, **kwargs)
        if kwargs.get("n_fft") == spectral48.SPECTRAL48_N_FFT_HARM:
            return out[:, :-2]
        return out

    real_avg_pool = nn_func.avg_pool1d

    def _short_avg_pool(inp: torch.Tensor, *args: object, **kwargs: object):
        out = real_avg_pool(inp, *args, **kwargs)
        if kwargs.get("kernel_size") == spectral48.SPECTRAL48_N_FFT_SHARP:
            return out[..., :-2]
        return out

    monkeypatch.setattr(torch, "stft", _short_harm_stft)
    monkeypatch.setattr(nn_func, "avg_pool1d", _short_avg_pool)
    feats_pad, _ = spectral48.extract_spectral48_frame_features(
        "unused.wav", y=wav, sr=sr, device="cpu"
    )
    assert feats_pad.shape == feats.shape


def test_spectral48_upper_band_nearest_bin_fallback() -> None:
    # Tiny n_fft with a narrow upper band forces nearest-bin selection.
    sr = 44100
    t = np.arange(4096, dtype=np.float32) / float(sr)
    wav = 0.5 * np.sin(2.0 * np.pi * 12000.0 * t)
    feats, _ = spectral48.extract_spectral48_frame_features(
        "unused.wav",
        y=wav,
        sr=sr,
        hop_length=128,
        n_fft_sharp=8,
        n_fft_harm=16,
        fullband=True,
    )
    assert feats.shape[1] == spectral48.SPECTRAL48_44K_FEATURE_DIM


def test_align_spectral48_single_frame_empty_impulse_and_wide_window() -> None:
    beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    # Single frame branch.
    single_f = np.ones((1, 4), dtype=np.float32)
    out_single = spectral48.align_spectral48_features_to_beats(
        single_f,
        np.array([0.0], dtype=np.float64),
        beat_times,
        n_slots_per_beat=4,
        impulse_channels=(),
    )
    assert out_single.shape == (2, 4, 4)

    # Wide window (>64 STFT frames inside one slot) triggers fallback max loop.
    n_f = 200
    f_times = np.linspace(0.0, 0.5, n_f, dtype=np.float64)
    feats = np.zeros((n_f, 4), dtype=np.float32)
    feats[50, 1] = 3.0
    out_wide = spectral48.align_spectral48_features_to_beats(
        feats,
        f_times,
        np.array([0.0, 1.0], dtype=np.float64),
        n_slots_per_beat=2,
        impulse_channels=(1,),
    )
    assert float(out_wide[0, 0, 1]) == 3.0
