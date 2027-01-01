from __future__ import annotations

import pathlib
import sys
import types

import librosa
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


def _install_dummy_torchaudio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a lightweight ``torchaudio`` module boundary returning ``_DummySeparator``."""

    class _Bundle:
        @staticmethod
        def get_model() -> torch.nn.Module:
            return _DummySeparator()

    class _Functional:
        @staticmethod
        def resample(wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
            arr = wav_t.detach().cpu().numpy().astype(np.float32, copy=False)
            res = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr, axis=-1)
            return torch.from_numpy(np.ascontiguousarray(res, dtype=np.float32)).to(
                device=wav_t.device, dtype=wav_t.dtype
            )

    fake_ta = types.SimpleNamespace(
        pipelines=types.SimpleNamespace(HDEMUCS_HIGH_MUSDB_PLUS=_Bundle()),
        functional=_Functional(),
    )
    stems48.release_hdemucs_cache()
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)


@pytest.fixture(autouse=True)
def _clean_hdemucs_cache():
    yield
    stems48.release_hdemucs_cache()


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
    _install_dummy_torchaudio(monkeypatch)
    assert isinstance(stems48.preload_hdemucs("cpu"), _DummySeparator)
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
    _install_dummy_torchaudio(monkeypatch)
    assert isinstance(stems48.preload_hdemucs("cpu"), _DummySeparator)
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
    stems48.release_hdemucs_cache()
    monkeypatch.setitem(sys.modules, "torchaudio", None)
    with pytest.raises(ImportError, match="torchaudio"):
        stems48.preload_hdemucs("cpu")

    _install_dummy_torchaudio(monkeypatch)
    assert isinstance(stems48.preload_hdemucs("cpu"), _DummySeparator)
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

    monkeypatch.setitem(sys.modules, "torchaudio", _FakeTorchaudio())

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


def test_stems48_44k_silence_and_drum_subband_separation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_dummy_torchaudio(monkeypatch)
    assert isinstance(stems48.preload_hdemucs("cpu"), _DummySeparator)
    sr = 44100
    silent = np.zeros(sr * 2, dtype=np.float32)
    f_sil, t_sil = stems48.extract_stems48_44k_frame_features(
        "unused.wav", y=silent, y_sr=sr, device="cpu"
    )
    assert f_sil.shape[1] == stems48.STEMS48_44K_FEATURE_DIM == 36
    assert np.all(f_sil == 0.0)
    beat_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    aligned_sil = stems48.align_stems48_features_to_beats(f_sil, t_sil, beat_times)
    assert aligned_sil.shape == (4, 48, 36)
    assert np.all(aligned_sil == 0.0)

    # Beat 0-1 (0..1s): 80 Hz kick burst; Beat 2-3 (1..2s): 10 kHz crisp hi-hat burst.
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    y = np.zeros_like(t)
    kick_mask = (t >= 0.1) & (t < 0.9)
    hat_mask = (t >= 1.1) & (t < 1.9)
    y[kick_mask] = 0.6 * np.sin(2.0 * np.pi * 80.0 * t[kick_mask])
    y[hat_mask] = 0.6 * np.sin(2.0 * np.pi * 10000.0 * t[hat_mask])

    aligned = stems48.compute_beat_synced_stems48_44k_features(
        "unused.wav", beat_times, y=y, y_sr=sr, device="cpu"
    )
    assert aligned.shape == (4, 48, 36)
    assert aligned.dtype == np.float16
    assert np.all(np.isfinite(aligned))
    # Drum sub-band layout: ch24..27 kick (<250 Hz), ch28..31 snare, ch32..35 hi-hat (5.5-16 kHz)
    kick_band_b0 = float(np.mean(aligned[0:2, :, 24]))
    hat_band_b0 = float(np.mean(aligned[0:2, :, 32]))
    kick_band_b2 = float(np.mean(aligned[2:4, :, 24]))
    hat_band_b2 = float(np.mean(aligned[2:4, :, 32]))
    assert kick_band_b0 > hat_band_b0 * 2.0
    assert hat_band_b2 > kick_band_b2 * 2.0
    # Drum sub-band ratios (ch 27 kick ratio vs ch 35 hi-hat ratio) flip cleanly.
    assert float(np.mean(aligned[0:2, :, 27])) > 0.7
    assert float(np.mean(aligned[2:4, :, 35])) > 0.7


def test_impulse_channels_for_transient_dim_all_variants() -> None:
    imp32 = stems48.impulse_channels_for_transient_dim(32)
    imp48 = stems48.impulse_channels_for_transient_dim(48)
    imp56 = stems48.impulse_channels_for_transient_dim(56)
    imp84 = stems48.impulse_channels_for_transient_dim(84)
    imp88 = stems48.impulse_channels_for_transient_dim(88)
    assert len(imp32) == 14
    assert len(imp48) == 20
    assert len(imp56) == 14 + 16
    assert len(imp84) == 20 + 16 + 6
    assert len(imp88) == 20 + 16 + 6 + 3
    assert max(imp84) < 84
    assert imp88[-3:] == (84, 85, 86)
    assert stems48.impulse_channels_for_transient_dim(999) == ()


def test_stems_separation_cache_shares_single_pass_across_22k_and_44k(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import soundfile as sf

    sr = stems48.STEMS48_44K_SR
    t = np.arange(sr, dtype=np.float32) / float(sr)
    wav = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    audio_file = tmp_path / "song.wav"
    sf.write(str(audio_file), wav, sr)

    sep_calls = {"n": 0}

    def _fake_sep(
        wav_44k: torch.Tensor, device: torch.device, *, batch_size: int = 8
    ) -> torch.Tensor:
        del device, batch_size
        sep_calls["n"] += 1
        mono = wav_44k.mean(dim=0)
        return torch.stack(
            [mono, mono * 0.5, mono * 0.25, mono * 0.1], dim=0
        ).contiguous()

    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep)
    stems48.clear_stems_separation_cache()
    try:
        f24, _ = stems48.extract_stems48_frame_features(audio_file, device="cpu")
        f36, _ = stems48.extract_stems48_44k_frame_features(audio_file, device="cpu")
        assert f24.shape[1] == 24
        assert f36.shape[1] == 36
        assert sep_calls["n"] == 1
        stems48.clear_stems_separation_cache()
        f36_uncached, _ = stems48.extract_stems48_44k_frame_features(
            audio_file, device="cpu"
        )
        assert sep_calls["n"] == 2
        np.testing.assert_allclose(f36, f36_uncached, rtol=1e-6, atol=1e-6)

        # Overwriting the audio file (different size/mtime) invalidates the cache.
        wav2 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t[: sr // 2])).astype(np.float32)
        sf.write(str(audio_file), wav2, sr)
        stems48.extract_stems48_frame_features(audio_file, device="cpu")
        assert sep_calls["n"] == 3

        # Passing preloaded waveform y= bypasses the file cache.
        stems48.extract_stems48_frame_features(
            audio_file, y=wav2, y_sr=sr, device="cpu"
        )
        assert sep_calls["n"] == 4
    finally:
        stems48.clear_stems_separation_cache()


def test_stems48_drops_unused_pow_s_and_falls_back_to_cpu_on_cuda_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    wav = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    def _fake_sep(
        wav_44k_t: torch.Tensor, _device: torch.device, batch_size: int = 8
    ) -> torch.Tensor:
        del batch_size
        mono = wav_44k_t.mean(dim=0)
        return torch.stack(
            [mono, mono * 0.5, mono * 0.25, mono * 0.1], dim=0
        ).contiguous()

    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep)

    # 1) Verify 44k drum subbands (ch 24..35) are non-zero and depend strictly
    #    on drums (stem 0), and _compute_stem_6ch_features respects keep_pow_s.
    ref_feats, ref_times = stems48.extract_stems48_44k_frame_features(
        "dummy.wav", y=wav, y_sr=sr, device="cpu"
    )
    assert ref_feats.shape[1] == stems48.STEMS48_44K_FEATURE_DIM

    def _fake_sep_drums_only(
        wav_44k_t: torch.Tensor,
        device: torch.device,
        *,
        batch_size: int = 8,
    ) -> torch.Tensor:
        del device, batch_size
        mono = wav_44k_t.mean(dim=0)
        zeros = torch.zeros_like(mono)
        return torch.stack([mono, zeros, zeros, zeros], dim=0).contiguous()

    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep_drums_only)
    drums_only_feats, _ = stems48.extract_stems48_44k_frame_features(
        "dummy.wav", y=wav, y_sr=sr, device="cpu"
    )
    drum_subbands = drums_only_feats[:, stems48.STEMS48_FEATURE_DIM :]
    assert float(np.max(np.abs(drum_subbands))) > 0.0
    np.testing.assert_allclose(
        drum_subbands,
        ref_feats[:, stems48.STEMS48_FEATURE_DIM :],
        rtol=0.0,
        atol=0.0,
    )
    stem_t = torch.from_numpy(wav[:4096].copy())
    n_s, n_h, hop, n_mels = 256, 512, 128, 8
    mel_s = torch.ones((n_mels, n_s // 2 + 1), dtype=torch.float32)
    mel_h = torch.ones((n_mels, n_h // 2 + 1), dtype=torch.float32)
    win_s = torch.hann_window(n_s)
    win_h = torch.hann_window(n_h)
    n_fr = 1 + int(stem_t.shape[0]) // hop
    _, _, pow_kept = stems48._compute_stem_6ch_features(
        stem_t,
        sr=sr,
        hop_length=hop,
        n_fft_sharp=n_s,
        n_fft_harm=n_h,
        n_mels=n_mels,
        med_mix_rms=1.0,
        med_mix_flux_sharp=1.0,
        med_mix_flux_harm=1.0,
        mel_fb_sharp=mel_s,
        mel_fb_harm=mel_h,
        win_sharp=win_s,
        win_harm=win_h,
        n_frames=n_fr,
        keep_pow_s=True,
    )
    _, _, pow_dropped = stems48._compute_stem_6ch_features(
        stem_t,
        sr=sr,
        hop_length=hop,
        n_fft_sharp=n_s,
        n_fft_harm=n_h,
        n_mels=n_mels,
        med_mix_rms=1.0,
        med_mix_flux_sharp=1.0,
        med_mix_flux_harm=1.0,
        mel_fb_sharp=mel_s,
        mel_fb_harm=mel_h,
        win_sharp=win_s,
        win_harm=win_h,
        n_frames=n_fr,
        keep_pow_s=False,
    )
    assert pow_kept is not None and pow_kept.shape == (n_s // 2 + 1, n_fr)
    assert pow_dropped is None
    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep)

    # 2) Verify CUDA driver OOM during STFT falls back to CPU cleanly.
    fake_cuda = torch.device("cuda")
    empty_cache_calls = {"n": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: empty_cache_calls.__setitem__("n", empty_cache_calls["n"] + 1),
    )

    orig_to = torch.Tensor.to

    def _cpu_alias_to(
        self: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if kwargs.get("device") == fake_cuda:
            kwargs = {**kwargs, "device": torch.device("cpu")}
        if args and args[0] == fake_cuda:
            args = (torch.device("cpu"), *args[1:])
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    orig_hann = torch.hann_window

    def _fake_hann(window_length: int, *args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == fake_cuda:
            raise RuntimeError("CUDA driver error: out of memory")
        return orig_hann(window_length, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.Tensor, "to", _cpu_alias_to)
    monkeypatch.setattr(torch, "hann_window", _fake_hann)

    fb_feats, fb_times = stems48.extract_stems48_44k_frame_features(
        "dummy.wav", y=wav, y_sr=sr, device="cuda"
    )
    assert empty_cache_calls["n"] >= 2
    np.testing.assert_allclose(fb_feats, ref_feats, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fb_times, ref_times, rtol=1e-9, atol=1e-9)


def test_stems48_public_edge_cases_and_torchaudio_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    import soundfile as sf

    # Fake torchaudio installed in sys.modules via monkeypatch.setitem (never patch.dict).
    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, t = x.shape
            out = torch.zeros((b, 4, c, t), device=x.device, dtype=x.dtype)
            out[:, 0] = x
            return out

    class _FakeBundle:
        @staticmethod
        def get_model() -> torch.nn.Module:
            return _FakeModel()

    class _FakeFunc:
        @staticmethod
        def resample(wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
            new_len = max(
                1, int(round(wav_t.shape[-1] * float(target_sr) / float(orig_sr)))
            )
            return torch.zeros((wav_t.shape[0], new_len), dtype=wav_t.dtype)

    fake_ta = types.SimpleNamespace(
        pipelines=types.SimpleNamespace(HDEMUCS_HIGH_MUSDB_PLUS=_FakeBundle()),
        functional=_FakeFunc(),
    )
    stems48.release_hdemucs_cache()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    try:
        # 1) Separate via fake torchaudio bundle (hits cache once, then reuses cached model).
        wav_2ch = torch.full((2, 44100), 0.2, dtype=torch.float32)
        out = stems48.separate_four_stems(wav_2ch, torch.device("cpu"))
        assert out.shape == (4, 44100)
        out2 = stems48.separate_four_stems(wav_2ch, torch.device("cpu"))
        assert out2.shape == (4, 44100)
        assert stems48.release_hdemucs_cache() >= 1

        # Also cover missing torchaudio ImportError branch via sys.modules[name]=None.
        monkeypatch.setitem(sys.modules, "torchaudio", None)
        with pytest.raises(ImportError, match="torchaudio"):
            stems48.separate_four_stems(wav_2ch, torch.device("cpu"))
        monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
        # Missing file key returns None cleanly; exact-length multi-chunk skips tail append.
        wav_exact = torch.full((2, 44100 * 8), 0.2, dtype=torch.float32)
        out_exact = stems48.separate_four_stems(
            wav_exact, torch.device("cpu"), segment_sec=4.0, overlap=0.0, batch_size=2
        )
        assert out_exact.shape == (4, 44100 * 8)
        stems48.extract_stems48_frame_features(
            "unused.wav",
            y=np.full(8000, 0.2, dtype=np.float32),
            y_sr=44100,
            device=None,
        )

        # 2) Same-sr waveform + stereo (N, 2) + mono (1, N) + 3-ch (3, N) + 3D ValueError.
        wav_1d = np.full(8000, 0.2, dtype=np.float32)
        f_def, _ = stems48.extract_stems48_frame_features(
            "unused.wav", y=wav_1d, y_sr=44100, device=None
        )
        assert f_def.shape[1] == 24
        stems48.extract_stems48_frame_features(
            "unused.wav",
            y=np.stack([wav_1d, wav_1d], axis=1),
            y_sr=44100,
            device="meta",
        )
        stems48.extract_stems48_frame_features(
            "unused.wav", y=wav_1d[None, :], y_sr=44100, device="cpu"
        )
        stems48.extract_stems48_frame_features(
            "unused.wav",
            y=np.repeat(wav_1d[None, :], 3, axis=0),
            y_sr=44100,
            device="cpu",
        )
        with pytest.raises(ValueError, match="1D or 2D"):
            stems48.extract_stems48_frame_features(
                "unused.wav", y=np.zeros((2, 2, 2), dtype=np.float32), y_sr=44100
            )

        # 3) File loading: mono WAV, 2-ch WAV, 3-ch WAV, librosa 1D & 2D fallback, missing file.
        mono_p = tmp_path / "mono.wav"
        sf.write(str(mono_p), wav_1d, 22050)
        stems48.extract_stems48_frame_features(mono_p, device="cpu")
        stereo_p = tmp_path / "stereo.wav"
        sf.write(str(stereo_p), np.stack([wav_1d, wav_1d], axis=1), 44100)
        stems48.extract_stems48_frame_features(stereo_p, device="cpu")
        tri_p = tmp_path / "tri.wav"
        sf.write(str(tri_p), np.repeat(wav_1d[:, None], 3, axis=1), 44100)
        stems48.extract_stems48_frame_features(tri_p, device="cpu")
        bad_p = tmp_path / "bad.ogg"
        bad_p.write_bytes(b"not audio")
        monkeypatch.setattr(
            stems48.librosa,
            "load",
            lambda *_a, **_kw: (wav_1d, 44100),
        )
        stems48.extract_stems48_frame_features(bad_p, device="cpu")
        monkeypatch.setattr(
            stems48.librosa,
            "load",
            lambda *_a, **_kw: (np.stack([wav_1d, wav_1d], axis=0), 44100),
        )
        stems48.extract_stems48_frame_features(tmp_path / "missing.ogg", device="cpu")

        # 3b) Simulated CUDA path inside separate_four_stems (autocast branch).
        orig_to = torch.Tensor.to
        fake_cuda = torch.device("cuda")

        def _cpu_alias_to(
            self: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            if kwargs.get("device") == fake_cuda:
                kwargs = {**kwargs, "device": torch.device("cpu")}
            if args and args[0] == fake_cuda:
                args = (torch.device("cpu"), *args[1:])
            return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

        class _NoopCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_a: object) -> None:
                return None

        monkeypatch.setattr(torch.Tensor, "to", _cpu_alias_to)
        monkeypatch.setattr(torch.amp, "autocast", lambda *_a, **_kw: _NoopCtx())
        stems48.release_hdemucs_cache()
        out_cuda = stems48.separate_four_stems(wav_2ch, fake_cuda)
        assert out_cuda.shape == (4, 44100)
        monkeypatch.undo()
        monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        # 3c) Short avg_pool1d / stft padding branches via public 44k extractor.
        from torch.nn import functional as nn_func

        real_stft = torch.stft
        real_avg = nn_func.avg_pool1d
        # First sharp stft on mix sets n_frames; shorten stem stfts/pools by 2 frames.
        seen_stft = {"n": 0}

        def _short_stft(inp: torch.Tensor, *args: object, **kwargs: object):
            out = real_stft(inp, *args, **kwargs)
            seen_stft["n"] += 1
            if seen_stft["n"] >= 3:
                return out[:, :-2]
            return out

        def _short_avg(inp: torch.Tensor, *args: object, **kwargs: object):
            return real_avg(inp, *args, **kwargs)[..., :-2]

        monkeypatch.setattr(torch, "stft", _short_stft)
        monkeypatch.setattr(nn_func, "avg_pool1d", _short_avg)
        stems48.extract_stems48_44k_frame_features(
            "unused.wav", y=wav_1d, y_sr=44100, device="cpu"
        )

        # 4) Non-OOM RuntimeError propagates cleanly.
        def _boom(*_a: object, **_kw: object) -> torch.Tensor:
            raise RuntimeError("unrelated error")

        monkeypatch.setattr(torch, "hann_window", _boom)
        with pytest.raises(RuntimeError, match="unrelated error"):
            stems48.extract_stems48_frame_features(
                "unused.wav", y=wav_1d, y_sr=44100, device="cpu"
            )
    finally:
        stems48.release_hdemucs_cache()


def test_separate_four_stems_halves_batch_on_oom_and_offloads_ssl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    seen_batches: list[int] = []
    active_model: dict[str, torch.nn.Module] = {}

    class _OomOnLargeBatch(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_batches.append(int(x.shape[0]))
            if x.shape[0] > 2:
                raise RuntimeError("CUDA driver error: out of memory")
            b, c, t = x.shape
            out = torch.zeros((b, 4, c, t), device=x.device, dtype=x.dtype)
            out[:, 0] = x
            return out

    class _FakeBundle:
        @staticmethod
        def get_model() -> torch.nn.Module:
            return active_model["m"]

    fake_ta = types.SimpleNamespace(
        pipelines=types.SimpleNamespace(HDEMUCS_HIGH_MUSDB_PLUS=_FakeBundle())
    )
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    wave = torch.full((2, 44100 * 12), 0.25, dtype=torch.float32)

    try:
        # CPU OOM batch-halving path (4 -> 2)
        active_model["m"] = _OomOnLargeBatch()
        stems48.release_hdemucs_cache()
        out = stems48.separate_four_stems(
            wave, torch.device("cpu"), segment_sec=3.0, overlap=0.0, batch_size=4
        )
        assert out.shape == (4, 44100 * 12)
        assert seen_batches == [4, 2, 2]
        assert torch.allclose(out[0], wave.mean(dim=0), atol=1e-4)

        # Simulated CUDA OOM path triggers offload_ssl_models_to_cpu + empty_cache + model.to('cpu')
        offload_calls: list[bool] = []
        empty_cache_calls: list[bool] = []
        seen_batches.clear()
        orig_to = torch.Tensor.to
        orig_zeros = torch.zeros
        orig_ones = torch.ones
        orig_linspace = torch.linspace
        fake_cuda = torch.device("cuda")

        def _cpu_alias_to(
            self: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            if kwargs.get("device") == fake_cuda:
                kwargs = {**kwargs, "device": torch.device("cpu")}
            if args and args[0] == fake_cuda:
                args = (torch.device("cpu"), *args[1:])
            return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

        def _cpu_alias_factory(fn):  # type: ignore[no-untyped-def]
            def _wrapped(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
                if kwargs.get("device") == fake_cuda:
                    kwargs = {**kwargs, "device": torch.device("cpu")}
                return fn(*args, **kwargs)

            return _wrapped

        class _NoopCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_a: object) -> None:
                return None

        monkeypatch.setattr(torch.Tensor, "to", _cpu_alias_to)
        monkeypatch.setattr(torch, "zeros", _cpu_alias_factory(orig_zeros))
        monkeypatch.setattr(torch, "ones", _cpu_alias_factory(orig_ones))
        monkeypatch.setattr(torch, "linspace", _cpu_alias_factory(orig_linspace))
        monkeypatch.setattr(torch.amp, "autocast", lambda *_a, **_kw: _NoopCtx())
        monkeypatch.setattr(
            torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True)
        )
        monkeypatch.setattr(
            stems48.ssl_cache,
            "offload_ssl_models_to_cpu",
            lambda: offload_calls.append(True) or True,
        )
        stems48.release_hdemucs_cache()
        out_cuda = stems48.separate_four_stems(
            wave, fake_cuda, segment_sec=3.0, overlap=0.0, batch_size=4
        )
        assert out_cuda.shape == (4, 44100 * 12)
        assert seen_batches == [4, 2, 2]
        assert offload_calls == [True]
        assert len(empty_cache_calls) >= 2  # OOM recovery + finally cleanup

        # Proactive VRAM-based batch cap prevents hitting OOM on tight GPUs.
        seen_batches.clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
        # Below headroom -> cap straight to bs=1
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda _dev: (1024 * 1024 * 1024, 8 * 1024**3)
        )
        out_tight = stems48.separate_four_stems(
            wave, fake_cuda, segment_sec=3.0, overlap=0.0, batch_size=8
        )
        assert out_tight.shape == (4, 44100 * 12)
        assert seen_batches == [1, 1, 1, 1]

        # Moderate free VRAM -> cap cleanly to bs=2 (0 OOM retries)
        seen_batches.clear()
        monkeypatch.setattr(
            torch.cuda,
            "mem_get_info",
            lambda _dev: (int(2.05 * 1024**3), 8 * 1024**3),
        )
        out_mid = stems48.separate_four_stems(
            wave, fake_cuda, segment_sec=3.0, overlap=0.0, batch_size=8
        )
        assert out_mid.shape == (4, 44100 * 12)
        assert seen_batches == [2, 2]

        monkeypatch.undo()
        monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)

        # OOM at batch_size=1 and non-OOM RuntimeError must re-raise immediately
        class _AlwaysOom(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise RuntimeError("CUDA out of memory")

        active_model["m"] = _AlwaysOom()
        stems48.release_hdemucs_cache()
        with pytest.raises(RuntimeError, match="out of memory"):
            stems48.separate_four_stems(
                wave, torch.device("cpu"), segment_sec=3.0, overlap=0.0, batch_size=1
            )

        class _NonOomError(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise RuntimeError("shape mismatch")

        active_model["m"] = _NonOomError()
        stems48.release_hdemucs_cache()
        with pytest.raises(RuntimeError, match="shape mismatch"):
            stems48.separate_four_stems(
                wave, torch.device("cpu"), segment_sec=3.0, overlap=0.0, batch_size=4
            )
    finally:
        stems48.release_hdemucs_cache()


def test_stems48_sep_cache_hit_on_cuda_offloads_ssl(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import soundfile as sf

    wav_path = tmp_path / "cached_cuda.wav"
    sr = stems48.STEMS48_SEP_SR
    sf.write(str(wav_path), np.full(sr // 4, 0.2, dtype=np.float32), sr)

    fake_cuda = torch.device("cuda")
    orig_to = torch.Tensor.to
    offload_calls: list[bool] = []
    sep_calls = {"n": 0}

    def _cpu_alias_to(
        self: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if kwargs.get("device") == fake_cuda:
            kwargs = {**kwargs, "device": torch.device("cpu")}
        if args and args[0] == fake_cuda:
            args = (torch.device("cpu"), *args[1:])
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    def _fake_sep(
        wav_44k: torch.Tensor, device: torch.device, *, batch_size: int = 8
    ) -> torch.Tensor:
        del device, batch_size
        sep_calls["n"] += 1
        return wav_44k.mean(dim=0, keepdim=True).repeat(4, 1) * 0.25

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "to", _cpu_alias_to)
    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep)
    monkeypatch.setattr(
        stems48.ssl_cache,
        "offload_ssl_models_to_cpu",
        lambda: offload_calls.append(True) or True,
    )
    stems48.clear_stems_separation_cache()
    try:
        first = stems48.load_or_separate_four_stems(wav_path, device="cuda")
        second = stems48.load_or_separate_four_stems(wav_path, device="cuda")
        assert first is not None and second is not None
        assert sep_calls["n"] == 1
        assert offload_calls == [True]
    finally:
        stems48.clear_stems_separation_cache()
