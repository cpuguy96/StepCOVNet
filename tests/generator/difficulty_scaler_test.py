from __future__ import annotations

import pathlib

import numpy as np
import soundfile as sf

from stepcovnet.generator import difficulty_scaler
from stepcovnet.stage1.inference import loaders


def _write_wav(path: pathlib.Path, signal: np.ndarray, sr: int = 22050) -> pathlib.Path:
    sf.write(str(path), signal.astype(np.float32), sr)
    return path


def test_predict_density_multiplier_fallback_for_missing_or_silent(
    tmp_path: pathlib.Path,
) -> None:
    missing = tmp_path / "does_not_exist.wav"
    assert difficulty_scaler.predict_density_multiplier(missing) == 1.0
    assert (
        difficulty_scaler.scale_difficulty_pack(
            loaders.DEFAULT_DIFFICULTY_PACK, missing
        )
        == loaders.DEFAULT_DIFFICULTY_PACK
    )

    silent = _write_wav(tmp_path / "silent.wav", np.zeros(22050 * 4, dtype=np.float32))
    assert difficulty_scaler.predict_density_multiplier(silent) == 1.0

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not-a-valid-audio-file")
    assert difficulty_scaler.predict_density_multiplier(corrupt) == 1.0


def test_extract_features_and_intense_vs_chill_ordering(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    dur = 10.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # Chill ballad: quiet slow sine wave with almost no percussive transients.
    chill = 0.08 * np.sin(2.0 * np.pi * 220.0 * t)
    chill_path = _write_wav(tmp_path / "chill.wav", chill, sr=sr)

    # Intense track: loud high-rate percussive impulses + broadband noise bursts.
    rng = np.random.default_rng(7)
    intense = np.zeros_like(t)
    beat_samples = np.arange(0, t.size, sr // 8)
    for idx in beat_samples:
        end = min(t.size, idx + 800)
        env = np.exp(-np.linspace(0.0, 6.0, end - idx, dtype=np.float32))
        intense[idx:end] += (
            0.6
            * env
            * (
                np.sin(2.0 * np.pi * 90.0 * t[: end - idx])
                + 0.8 * rng.standard_normal(end - idx).astype(np.float32)
            )
        )
    intense = np.clip(intense, -0.95, 0.95)
    intense_path = _write_wav(tmp_path / "intense.wav", intense, sr=sr)

    f_chill = difficulty_scaler.extract_song_audio_features(chill_path, bpm=85.0)
    f_intense = difficulty_scaler.extract_song_audio_features(intense_path, bpm=165.0)
    assert f_chill is not None and f_chill.shape == (27,)
    assert f_intense is not None and f_intense.shape == (27,)

    m_chill = difficulty_scaler.predict_density_multiplier(chill_path, bpm=85.0)
    m_intense = difficulty_scaler.predict_density_multiplier(intense_path, bpm=165.0)
    assert (
        difficulty_scaler.MIN_MULTIPLIER <= m_chill <= difficulty_scaler.MAX_MULTIPLIER
    )
    assert (
        difficulty_scaler.MIN_MULTIPLIER
        <= m_intense
        <= difficulty_scaler.MAX_MULTIPLIER
    )
    assert m_intense > m_chill


def test_scale_difficulty_pack_preserves_monotonicity_and_bounds(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    t = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
    wav = _write_wav(tmp_path / "track.wav", 0.25 * np.sin(2.0 * np.pi * 330.0 * t))

    scaled = difficulty_scaler.scale_difficulty_pack(
        loaders.DEFAULT_DIFFICULTY_PACK, wav, bpm=140.0
    )
    assert len(scaled) == len(loaders.DEFAULT_DIFFICULTY_PACK)
    densities = [p.resolve_target_density(140.0) for p in scaled]
    assert densities == sorted(densities)
    assert all(p.min_density <= p.max_density for p in scaled)
    assert difficulty_scaler.scale_difficulty_pack((), wav, bpm=140.0) == ()
