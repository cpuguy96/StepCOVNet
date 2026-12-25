import numpy as np
import pytest

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import types
from stepcovnet.e2e_eval.forensics import adversarial_transforms


def _make_song(song_key: str, bpm: float = 120.0) -> types.E2eSongGroup:
    beat_times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    downbeat_times = np.array([0.5, 2.5], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=bpm,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4, 8], dtype=np.int64),
        n_gt_beats=6,
        target_density=3.0,
        gt_beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
    )
    return types.E2eSongGroup(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        audio_path=f"in_memory://{song_key}.wav",
        oracle_grid=grid,
        gt_bpm=bpm,
        charts=(chart,),
    )


def _tone_and_impulse(
    sr: int = 22050, dur: float = 1.0, freq: float = 440.0
) -> np.ndarray:
    n = int(round(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    harm = 0.35 * np.sin(2.0 * np.pi * freq * t)
    perc = np.zeros_like(t)
    for idx in range(0, n, sr // 4):
        end = min(n, idx + 40)
        perc[idx:end] = 0.55 * np.hanning(max(1, end - idx))
    return (harm + perc).astype(np.float32)


def test_tempo_stretch_scales_duration_and_gt_inverse_rate() -> None:
    sr = 22050
    wav = _tone_and_impulse(sr=sr, dur=0.5)
    fast, scale_fast = adversarial_transforms.apply_tempo_stretch(wav, sr, rate=1.03)
    slow, scale_slow = adversarial_transforms.apply_tempo_stretch(wav, sr, rate=0.97)
    assert scale_fast == pytest.approx(1.0 / 1.03)
    assert scale_slow == pytest.approx(1.0 / 0.97)
    assert fast.shape == (int(round(len(wav) / 1.03)),)
    assert slow.shape == (int(round(len(wav) / 0.97)),)
    ident, sc_id = adversarial_transforms.apply_tempo_stretch(wav, sr, rate=1.0)
    assert sc_id == 1.0
    assert np.allclose(ident, wav)
    stereo = np.stack([wav, wav * 0.5], axis=0)
    st_out, _ = adversarial_transforms.apply_tempo_stretch(stereo, sr, rate=1.03)
    assert st_out.shape == (2, fast.shape[0])
    with pytest.raises(ValueError):
        adversarial_transforms.apply_tempo_stretch(wav, sr, rate=0.0)


def test_pitch_shift_preserves_length_and_moves_spectral_peak() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    up = adversarial_transforms.apply_pitch_shift(sine, sr, n_steps=2.0)
    dn = adversarial_transforms.apply_pitch_shift(sine, sr, n_steps=-2.0)
    assert up.shape == sine.shape
    assert dn.shape == sine.shape
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    peak_up = freqs[int(np.argmax(np.abs(np.fft.rfft(up))))]
    peak_dn = freqs[int(np.argmax(np.abs(np.fft.rfft(dn))))]
    assert peak_up == pytest.approx(440.0 * (2.0 ** (2.0 / 12.0)), rel=0.02)
    assert peak_dn == pytest.approx(440.0 * (2.0 ** (-2.0 / 12.0)), rel=0.02)
    assert np.allclose(
        adversarial_transforms.apply_pitch_shift(sine, sr, n_steps=0.0), sine
    )
    assert adversarial_transforms.apply_pitch_shift(
        sine[:512], sr, n_steps=2.0
    ).shape == (512,)
    with pytest.raises(ValueError):
        adversarial_transforms.apply_pitch_shift(sine, 0, n_steps=2.0)


def test_sync_jitter_matches_itg2_null_shift_convention() -> None:
    sr = 22050
    wav = np.zeros(sr, dtype=np.float32)
    impulse_idx = 5000
    wav[impulse_idx] = 0.9
    delayed, shift_pos = adversarial_transforms.apply_sync_jitter(wav, sr, shift_ms=9.0)
    early, shift_neg = adversarial_transforms.apply_sync_jitter(wav, sr, shift_ms=-9.0)
    expected = int(round(0.009 * sr))
    assert shift_pos == pytest.approx(expected / sr)
    assert shift_neg == pytest.approx(-expected / sr)
    assert int(np.argmax(np.abs(delayed))) == impulse_idx + expected
    assert int(np.argmax(np.abs(early))) == impulse_idx - expected
    noop, shift_zero = adversarial_transforms.apply_sync_jitter(wav, sr, shift_ms=0.0)
    assert shift_zero == 0.0
    assert np.allclose(noop, wav)
    shifted_past, _ = adversarial_transforms.apply_sync_jitter(
        wav[:100], sr, shift_ms=-5000.0
    )
    assert np.all(shifted_past == 0.0)
    with pytest.raises(ValueError):
        adversarial_transforms.apply_sync_jitter(wav, -1, shift_ms=9.0)


def test_bitrate_bandlimit_attenuates_highs_and_is_seeded() -> None:
    sr = 22050
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    mixed = 0.3 * np.sin(2.0 * np.pi * 400.0 * t) + 0.3 * np.sin(
        2.0 * np.pi * 9500.0 * t
    )
    out1 = adversarial_transforms.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=123
    )
    out2 = adversarial_transforms.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=123
    )
    out3 = adversarial_transforms.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=456
    )
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)
    freqs = np.fft.rfftfreq(len(mixed), 1.0 / sr)
    hi_idx = int(np.argmin(np.abs(freqs - 9500.0)))
    assert np.abs(np.fft.rfft(out1))[hi_idx] < 0.2 * np.abs(np.fft.rfft(mixed))[hi_idx]
    assert adversarial_transforms.apply_bitrate_bandlimit(mixed[:10], sr).shape == (10,)
    with pytest.raises(ValueError):
        adversarial_transforms.apply_bitrate_bandlimit(mixed, sr, quant_bits=2)


def test_stem_balance_tilts_harmonic_vs_percussive_energy() -> None:
    sr = 22050
    wav = _tone_and_impulse(sr=sr, dur=1.0, freq=440.0)
    harm_up = adversarial_transforms.apply_stem_balance(
        wav, sr, harmonic_gain_db=6.0, percussive_gain_db=-6.0
    )
    perc_up = adversarial_transforms.apply_stem_balance(
        wav, sr, harmonic_gain_db=-6.0, percussive_gain_db=6.0
    )
    assert harm_up.shape == wav.shape
    assert perc_up.shape == wav.shape
    assert float(np.sqrt(np.mean(harm_up[2000:4000] ** 2))) > float(
        np.sqrt(np.mean(perc_up[2000:4000] ** 2))
    )
    assert adversarial_transforms.apply_stem_balance(wav[:32], sr).shape == (32,)
    with pytest.raises(ValueError):
        adversarial_transforms.apply_stem_balance(wav, sr, kernel_size=1)


def test_dispatch_song_gt_synthetic_canary_and_shape_safety() -> None:
    song = _make_song("final_data/a", bpm=120.0)
    moved = adversarial_transforms.transform_song_group(
        song, time_scale=1.0 / 1.03, time_shift_sec=0.009, audio_path="tmp.wav"
    )
    assert moved.audio_path == "tmp.wav"
    assert moved.gt_bpm == pytest.approx(120.0 * 1.03)
    assert moved.oracle_grid.bpm == pytest.approx(120.0 * 1.03)
    np.testing.assert_allclose(
        moved.charts[0].gt_times_sec, song.charts[0].gt_times_sec / 1.03 + 0.009
    )
    np.testing.assert_array_equal(
        moved.charts[0].gt_arrow_codes, song.charts[0].gt_arrow_codes
    )
    songs, audio = adversarial_transforms.build_synthetic_canary_songs(
        4, clip_sec=0.5, sample_rate=22050
    )
    assert len(songs) == 4
    assert len(audio) == 4
    with pytest.raises(ValueError):
        adversarial_transforms.transform_song_group(song, time_scale=0.0)
    with pytest.raises(ValueError, match="Unsupported transform family"):
        adversarial_transforms.apply_audio_transform(
            np.zeros(64, dtype=np.float32),
            22050,
            adversarial_transforms.AudioTransformSpec("bad", "unknown", {}),
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        adversarial_transforms.apply_sync_jitter(
            np.zeros((1, 2, 3), dtype=np.float32), 22050, shift_ms=9.0
        )
