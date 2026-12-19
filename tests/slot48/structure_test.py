from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from stepcovnet.slot48 import structure


def _make_two_section_muq(
    n_bars: int = 16,
    beats_per_bar: int = 4,
    beat_sec: float = 0.5,
    fps: float = 100.0,
    dim: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    beat_times = np.arange(n_bars * beats_per_bar, dtype=np.float64) * beat_sec
    total_frames = int(round((n_bars * beats_per_bar + 1) * beat_sec * fps))
    frames = np.zeros((total_frames, dim), dtype=np.float32)
    frames_per_bar = int(round(beats_per_bar * beat_sec * fps))
    mid = n_bars // 2
    v_a = np.zeros(dim, dtype=np.float32)
    v_a[: dim // 2] = 1.0
    v_b = np.zeros(dim, dtype=np.float32)
    v_b[dim // 2 :] = 1.0
    split_frame = mid * frames_per_bar
    frames[:split_frame] = v_a
    frames[split_frame:] = v_b
    return frames, beat_times


def _make_stems(n_beats: int = 64, n_slots: int = 48, n_ch: int = 36) -> np.ndarray:
    arr = np.zeros((n_beats, n_slots, n_ch), dtype=np.float32)
    # First half: drums-heavy quiet section; second half: full chorus loud section.
    half = n_beats // 2
    arr[:half, :, 0] = 0.4  # drums log_rms
    arr[:half, :, 6] = 0.1  # bass
    arr[half:, :, 0] = 1.0
    arr[half:, :, 6] = 0.8
    arr[half:, :, 12] = 0.7
    arr[half:, :, 18] = 0.6
    return arr


def test_pool_frames_to_bars_unit_norms_and_3d_support() -> None:
    frames, beat_times = _make_two_section_muq(n_bars=8, dim=12)
    embs = structure.pool_frames_to_bars(frames, beat_times, fps=100.0)
    assert embs.shape == (8, 12)
    assert embs.dtype == np.float32
    norms = np.linalg.norm(embs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert float(np.dot(embs[0], embs[7])) == pytest.approx(0.0, abs=1e-5)

    frames_3d = np.stack([frames, frames * 2.0], axis=1)
    embs_3d = structure.pool_frames_to_bars(frames_3d, beat_times, fps=100.0)
    np.testing.assert_allclose(embs_3d, embs, atol=1e-5)


def test_pool_frames_to_bars_validates_inputs() -> None:
    _, beat_times = _make_two_section_muq(n_bars=2, dim=8)
    with pytest.raises(ValueError, match="fps"):
        structure.pool_frames_to_bars(np.zeros((10, 8)), beat_times, fps=0.0)
    with pytest.raises(ValueError, match="beats_per_bar"):
        structure.pool_frames_to_bars(np.zeros((10, 8)), beat_times, beats_per_bar=0)
    with pytest.raises(ValueError, match="2D or 3D"):
        structure.pool_frames_to_bars(np.zeros((8,)), beat_times)


def test_self_similarity_bidirectional_and_causal_novelty() -> None:
    frames, beat_times = _make_two_section_muq(n_bars=16, dim=16)
    embs = structure.pool_frames_to_bars(frames, beat_times)

    ssm_bi = structure.compute_bar_self_similarity_features(embs, causal=False)
    assert ssm_bi.shape == (16, 6)
    assert ssm_bi.dtype == np.float32
    assert np.all(np.isfinite(ssm_bi))
    # Exact transition boundary at bar 8 produces the peak checkerboard novelty.
    assert float(ssm_bi[8, 2]) > 0.8
    assert float(ssm_bi[8, 2]) > float(ssm_bi[7, 2]) > float(ssm_bi[0, 2])
    # Exact 4-bar repeat within section A.
    assert float(ssm_bi[4, 3]) == pytest.approx(1.0, abs=1e-5)
    # Cross-section 4-bar lag at bar 8 is orthogonal.
    assert float(ssm_bi[8, 3]) == pytest.approx(0.0, abs=1e-5)

    ssm_causal = structure.compute_bar_self_similarity_features(embs, causal=True)
    assert ssm_causal.shape == (16, 6)
    assert np.all(np.isfinite(ssm_causal))
    # Changing future bars must not affect earlier bars in causal mode.
    embs_mut = embs.copy()
    embs_mut[10:] = -embs_mut[10:]
    ssm_causal_mut = structure.compute_bar_self_similarity_features(
        embs_mut, causal=True
    )
    np.testing.assert_allclose(ssm_causal[:10, :5], ssm_causal_mut[:10, :5], atol=1e-6)
    assert float(ssm_causal[0, 0]) == 0.0
    assert float(ssm_causal[1, 0]) == 0.0


@pytest.mark.parametrize("causal", [False, True])
def test_energy_and_stem_features_simplex_and_contour(causal: bool) -> None:
    stems = _make_stems(n_beats=64)
    feats = structure.compute_bar_energy_and_stem_features(stems, causal=causal)
    assert feats.shape == (16, 8)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))
    # Louder second half has higher energy z and energy percentile.
    assert float(feats[12, 0]) > float(feats[2, 0])
    assert float(feats[12, 3]) > float(feats[2, 3])
    # Drop step at bar 8 produces positive 1-bar and 4-bar energy deltas.
    assert float(feats[8, 1]) > 0.0
    assert float(feats[8, 2]) > 0.0
    # 4-dim stem-dominance simplex sums to 1.0 on active bars.
    stem_fracs = feats[:, 4:8]
    np.testing.assert_allclose(stem_fracs.sum(axis=1), 1.0, atol=1e-5)
    assert np.all((stem_fracs >= 0.0) & (stem_fracs <= 1.0))
    # First half is drums-dominated vs second half.
    assert float(stem_fracs[2, 0]) > float(stem_fracs[12, 0])


def test_silent_stems_and_empty_inputs_are_finite() -> None:
    silent = np.zeros((16, 48, 36), dtype=np.float32)
    feats = structure.compute_bar_energy_and_stem_features(silent)
    assert feats.shape == (4, 8)
    assert np.all(feats == 0.0)

    empty_out = structure.compute_song_struct_bar_features(
        np.zeros((0, 8), dtype=np.float32),
        np.zeros((0, 48, 36), dtype=np.float32),
        np.zeros(0, dtype=np.float64),
    )
    assert empty_out.shape == (0, structure.STRUCT_BAR_DIM)
    assert empty_out.dtype == np.float16


def test_song_struct_bar_broadcast_and_io_roundtrip() -> None:
    frames, beat_times = _make_two_section_muq(n_bars=5, dim=16)
    beat_times_partial = beat_times[:-1]  # 19 beats (not divisible by 4)
    stems = _make_stems(n_beats=19)
    arr = structure.compute_song_struct_bar_features(frames, stems, beat_times_partial)
    assert arr.shape == (19, structure.STRUCT_BAR_DIM)
    assert arr.dtype == np.float16
    assert np.all(np.isfinite(arr))
    # Beats inside the same 4-beat bar share identical conditioning vectors.
    np.testing.assert_array_equal(arr[0], arr[3])
    np.testing.assert_array_equal(arr[16], arr[18])

    with tempfile.TemporaryDirectory() as tmp:
        audio_path = pathlib.Path(tmp) / "song.ogg"
        muq_path = audio_path.with_suffix(".muq.npy")
        stems_path = audio_path.with_suffix(".stems48_44k.npy")
        out_path = audio_path.with_suffix(".struct_bar.npy")
        np.save(muq_path, frames.astype(np.float16))
        np.save(stems_path, stems.astype(np.float16))

        sidecar = structure.extract_song_struct_bar_sidecar(
            audio_path, beat_times_partial
        )
        np.testing.assert_allclose(sidecar, arr, atol=1e-3)
        np.save(out_path, sidecar)

        loaded = structure.load_struct_bar_features(audio_path)
        np.testing.assert_array_equal(loaded, sidecar)

        padded = structure.slice_or_pad_struct_bar(loaded, 24)
        assert padded.shape == (24, structure.STRUCT_BAR_DIM)
        np.testing.assert_array_equal(padded[:19], loaded)
        assert np.all(padded[19:] == 0)

        sliced = structure.slice_or_pad_struct_bar(loaded, 10)
        assert sliced.shape == (10, structure.STRUCT_BAR_DIM)
        np.testing.assert_array_equal(sliced, loaded[:10])

        with pytest.raises(ValueError, match="mert|MERT"):
            structure.extract_song_struct_bar_sidecar(
                audio_path, beat_times_partial, muq_suffix=".mert.npy"
            )
