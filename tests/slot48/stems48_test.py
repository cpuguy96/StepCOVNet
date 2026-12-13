from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import stems48


class _DummySeparator(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, T) -> (B, 4, 2, T)
        b, c, t = x.shape
        out = torch.zeros((b, 4, c, t), device=x.device, dtype=x.dtype)
        # Put impulse-heavy signal in drums (0) and steady tone in vocals (3)
        out[:, 0] = x
        out[:, 3] = 0.5 * x
        return out


def test_stems48_silence_is_exact_zero() -> None:
    silent = np.zeros(22050 * 2, dtype=np.float32)
    feats, f_times = stems48.extract_stems48_frame_features(
        "unused.wav", y=silent, y_sr=22050, device="cpu"
    )
    assert feats.shape[1] == stems48.STEMS48_FEATURE_DIM
    assert np.all(feats == 0.0)
    assert f_times.shape[0] == feats.shape[0]

    beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    aligned = stems48.align_stems48_features_to_beats(feats, f_times, beat_times)
    assert aligned.shape == (3, 48, 24)
    assert aligned.dtype == np.float16
    assert np.all(aligned == 0.0)


def test_separate_four_stems_overlap_add_and_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stems48, "_load_hdemucs", lambda dev: _DummySeparator().to(dev))
    wav_silent = torch.zeros((2, 44100 * 3), dtype=torch.float32)
    out_silent = stems48.separate_four_stems(wav_silent, torch.device("cpu"))
    assert out_silent.shape == (4, 44100 * 3)
    assert float(out_silent.abs().max().item()) == 0.0

    # Longer than one 10s segment to exercise overlap-add crossfading
    t = torch.linspace(0.0, 12.0, 44100 * 12, dtype=torch.float32)
    wave = torch.sin(2.0 * np.pi * 220.0 * t).unsqueeze(0).repeat(2, 1)
    out = stems48.separate_four_stems(
        wave, torch.device("cpu"), segment_sec=4.0, overlap=0.25, batch_size=2
    )
    assert out.shape == (4, 44100 * 12)
    assert torch.allclose(out[0], wave.mean(dim=0), atol=1e-4)
    assert torch.allclose(out[3], 0.5 * wave.mean(dim=0), atol=1e-4)
    assert float(out[1].abs().max().item()) == 0.0


def test_compute_beat_synced_stems48_features_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stems48, "_load_hdemucs", lambda dev: _DummySeparator().to(dev))
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    y = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    # Add sharp transient impulse at t=0.5s
    y[int(0.5 * sr)] += 0.8
    beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    aligned = stems48.compute_beat_synced_stems48_features(
        "unused.wav", beat_times, y=y, y_sr=sr, device="cpu"
    )
    assert aligned.shape == (3, 48, 24)
    assert aligned.dtype == np.float16
    assert np.all(np.isfinite(aligned))
    # Drums (ch 0..5) and vocals (ch 18..23) active; bass/other (ch 6..17) zero energy
    assert float(np.max(aligned[:, :, 0:6])) > 0.0
    assert float(np.max(aligned[:, :, 6:18])) == 0.0
    assert float(np.max(aligned[:, :, 18:24])) > 0.0
    # Stem ratio ch5 for drums (~2/3) > vocals (~1/3)
    assert float(np.mean(aligned[:, :, 5])) > float(np.mean(aligned[:, :, 23]))


def test_stems48_lazy_torchaudio_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stems48, "_HDEMUCS_CACHE", {})
    monkeypatch.setattr(stems48, "_optional_torchaudio", lambda: None)
    with pytest.raises(ImportError, match="torchaudio"):
        stems48._load_hdemucs(torch.device("cpu"))

    monkeypatch.setattr(stems48, "_load_hdemucs", lambda dev: _DummySeparator().to(dev))
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    y = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    y[int(0.5 * sr)] += 0.8
    beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    aligned = stems48.compute_beat_synced_stems48_features(
        "unused.wav", beat_times, y=y, y_sr=sr, device="cpu"
    )
    assert aligned.shape == (3, 48, 24)
    assert aligned.dtype == np.float16
    assert np.all(np.isfinite(aligned))
    assert float(np.max(aligned[:, :, 0:6])) > 0.0


def test_resample_tensor_skips_torchaudio_on_coprime_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class _FakeFunctional:
        @staticmethod
        def resample(wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
            calls.append((orig_sr, target_sr))
            if orig_sr == 44099:
                raise AssertionError(
                    "torchaudio.resample must not run on coprime 44099->44100"
                )
            new_len = int(round(wav_t.shape[-1] * float(target_sr) / float(orig_sr)))
            return torch.zeros((wav_t.shape[0], new_len), dtype=wav_t.dtype)

    class _FakeTorchaudio:
        functional = _FakeFunctional()

    monkeypatch.setattr(stems48, "_optional_torchaudio", lambda: _FakeTorchaudio())

    wav_coprime = torch.zeros((2, 4410), dtype=torch.float32)
    out_coprime = stems48._resample_tensor(wav_coprime, 44099, 44100)
    assert out_coprime.shape[0] == 2
    assert abs(out_coprime.shape[1] - 4410) <= 1
    assert out_coprime.dtype == torch.float32
    assert calls == []

    wav_std = torch.zeros((2, 4800), dtype=torch.float32)
    out_std = stems48._resample_tensor(wav_std, 48000, 44100)
    assert out_std.shape == (2, 4410)
    assert calls == [(48000, 44100)]
