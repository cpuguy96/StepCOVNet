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


def test_spectral48_cuda_oom_falls_back_to_cpu(monkeypatch) -> None:
    sr = 22050
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    wav = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    expected, expected_t = spectral48.extract_spectral48_frame_features(
        "unused.wav", y=wav, sr=sr, device="cpu"
    )
    empty_calls: list[int] = []
    orig_from_numpy = torch.from_numpy
    orig_to = torch.Tensor.to
    orig_hann = torch.hann_window
    cuda_dev = torch.device("cuda")

    def _cpu_alias_to(
        self: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if kwargs.get("device") == cuda_dev:
            kwargs = {**kwargs, "device": torch.device("cpu")}
        if args and args[0] == cuda_dev:
            args = (torch.device("cpu"), *args[1:])
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    monkeypatch.setattr(torch.Tensor, "to", _cpu_alias_to)
    monkeypatch.setattr(torch, "from_numpy", orig_from_numpy)

    # 1) Matches torch.cuda.OutOfMemoryError even without "out of memory" wording,
    #    CUFFT_ALLOC_FAILED, CUDNN_STATUS_ALLOC_FAILED, and CUDA driver OOM RuntimeError.
    for exc_obj in (
        torch.cuda.OutOfMemoryError("alloc failed"),
        RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED"),
        RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"),
        RuntimeError("CUDA driver error: out of memory"),
    ):
        seen_devs: list[str] = []
        empty_calls.clear()

        def _oom_hann(
            window_length: int,
            *args: object,
            _exc=exc_obj,
            _seen=seen_devs,
            **kwargs: object,
        ) -> torch.Tensor:
            dev = kwargs.get("device")
            _seen.append(str(dev))
            if getattr(dev, "type", "") == "cuda":
                raise _exc
            return orig_hann(window_length, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(torch, "hann_window", _oom_hann)
        got, got_t = spectral48.extract_spectral48_frame_features(
            "unused.wav", y=wav, sr=sr, device="cuda"
        )
        assert seen_devs[0] == "cuda"
        assert "cpu" in seen_devs
        assert empty_calls == [1]
        np.testing.assert_allclose(got, expected, atol=1e-6)
        np.testing.assert_allclose(got_t, expected_t, atol=1e-12)

    # 2) Non-CUDA/host OOM or unrelated RuntimeError must NOT be swallowed.
    for non_cuda_exc in (
        RuntimeError("host buffer out of memory"),
        RuntimeError("invalid STFT dimension"),
    ):

        def _non_oom_hann(
            window_length: int, *args: object, _exc=non_cuda_exc, **kwargs: object
        ) -> torch.Tensor:
            if getattr(kwargs.get("device"), "type", "") == "cuda":
                raise _exc
            return orig_hann(window_length, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(torch, "hann_window", _non_oom_hann)
        try:
            spectral48.extract_spectral48_frame_features(
                "unused.wav", y=wav, sr=sr, device="cuda"
            )
            raise AssertionError(f"Expected {non_cuda_exc!r} to re-raise")
        except RuntimeError as got_exc:
            assert got_exc is non_cuda_exc

    # 3) Non-RuntimeError exception returns False, and indexed CUDA device scopes empty_cache.
    assert not spectral48.is_cuda_oom_error(ValueError("not runtime"))
    scoped_devs: list[torch.device] = []
    empty_calls.clear()

    class _FakeCudaDeviceCtx:
        def __init__(self, dev: torch.device) -> None:
            self._dev = dev

        def __enter__(self) -> None:
            scoped_devs.append(self._dev)

        def __exit__(self, *_a: object) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "device", _FakeCudaDeviceCtx)
    spectral48.clear_cuda_cache_for_device(torch.device("cuda:0"))
    assert scoped_devs == [torch.device("cuda:0")]
    assert empty_calls == [1]

    # CPU device and unavailable CUDA skip empty_cache cleanly.
    empty_calls.clear()
    spectral48.clear_cuda_cache_for_device(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spectral48.clear_cuda_cache_for_device(torch.device("cuda:0"))
    assert empty_calls == []
