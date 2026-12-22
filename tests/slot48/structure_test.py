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


def test_extract_struct_bar_cli_parallel_matches_serial_and_skips_missing() -> None:
    import json
    import subprocess
    import sys

    from stepcovnet.dataset_prep import constants as prep_constants
    from stepcovnet.dataset_prep import models as prep_models

    script_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "extract_struct_bar_features.py"
    )
    frames, beat_times = _make_two_section_muq(n_bars=4, dim=8)
    stems = _make_stems(n_beats=len(beat_times))

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        audio_paths: list[str] = []
        chart_paths: list[str] = []
        for idx in range(3):
            song_id = f"song_{idx}"
            audio_p = root / f"{song_id}.ogg"
            chart_p = root / f"{song_id}.chart.json"
            audio_p.write_bytes(b"")
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id=song_id,
                source_pack_relpath=f"b/{song_id}",
                source_simfile=f"{song_id}.sm",
                metadata=prep_models.SimfileMetadata(
                    title=song_id,
                    artist="Artist",
                    subtitle="",
                    music_filename=audio_p.name,
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[prep_models.BpmSegment(0.0, 120.0)],
                    selectable=True,
                ),
                charts=[],
                default_chart_index=0,
                available_charts=[],
                audio_filename=audio_p.name,
                audio_source="music_tag",
                audio_resolved_relpath=audio_p.name,
                warnings=[],
            )
            chart_p.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
            if idx < 2:
                np.save(audio_p.with_suffix(".muq.npy"), frames.astype(np.float16))
                np.save(
                    audio_p.with_suffix(".stems48_44k.npy"), stems.astype(np.float16)
                )
            audio_paths.append(str(audio_p))
            chart_paths.append(str(chart_p))

        out_serial = root / "serial"
        out_parallel = root / "parallel"
        for out_dir, workers in ((out_serial, "1"), (out_parallel, "2")):
            res = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--audio_paths",
                    *audio_paths,
                    "--chart_paths",
                    *chart_paths,
                    "--out_dir",
                    str(out_dir),
                    "--skip_missing_inputs",
                    "--workers",
                    workers,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr
            assert "written=2 skipped=1 failed=0" in res.stdout
        serial_files = sorted(out_serial.glob("*.struct_bar.npy"))
        parallel_files = sorted(out_parallel.glob("*.struct_bar.npy"))
        assert [p.name for p in serial_files] == [
            "song_0.struct_bar.npy",
            "song_1.struct_bar.npy",
        ]
        assert [p.name for p in parallel_files] == [p.name for p in serial_files]
        for a, b in zip(serial_files, parallel_files, strict=True):
            np.testing.assert_array_equal(np.load(a), np.load(b))


def test_structure_validation_and_edge_branches(tmp_path: pathlib.Path) -> None:
    # pool_frames_to_bars empty, zero-norm, and non-finite beat_times.
    assert structure.pool_frames_to_bars(
        np.zeros((0, 4), np.float32), np.array([0.0, 0.5])
    ).shape == (1, 4)
    zero_embs = structure.pool_frames_to_bars(
        np.zeros((200, 4), np.float32), np.array([0.0, 0.0, 0.0])
    )
    assert np.all(zero_embs == 0.0)

    # self-similarity validation, empty, 1-bar, and <= top_k bars.
    with pytest.raises(ValueError, match="2D"):
        structure.compute_bar_self_similarity_features(np.zeros((4,)))
    with pytest.raises(ValueError, match="min_lag"):
        structure.compute_bar_self_similarity_features(np.zeros((2, 4)), min_lag=0)
    with pytest.raises(ValueError, match="top_k"):
        structure.compute_bar_self_similarity_features(np.zeros((2, 4)), top_k=0)
    with pytest.raises(ValueError, match="half_width"):
        structure.compute_bar_self_similarity_features(
            np.ones((2, 4)), checkerboard_half_width=0
        )
    assert structure.compute_bar_self_similarity_features(
        np.zeros((0, 4), np.float32)
    ).shape == (0, 6)
    one_bar = structure.compute_bar_self_similarity_features(
        np.ones((1, 4), np.float32)
    )
    assert one_bar.shape == (1, 6)
    assert float(one_bar[0, 2]) == 0.0
    four_bars = structure.compute_bar_self_similarity_features(
        np.ones((4, 4), np.float32)
    )
    assert four_bars.shape == (4, 6)

    # energy & stem validation, empty, single-bar, and target_beats > src_beats.
    with pytest.raises(ValueError, match="stems48"):
        structure.compute_bar_energy_and_stem_features(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="beats_per_bar"):
        structure.compute_bar_energy_and_stem_features(
            np.zeros((2, 2, 20)), beats_per_bar=0
        )
    assert structure.compute_bar_energy_and_stem_features(
        np.zeros((0, 2, 20), np.float32)
    ).shape == (0, 8)
    stems_1 = np.ones((2, 2, 20), np.float32)
    e1 = structure.compute_bar_energy_and_stem_features(stems_1, n_beats=2)
    assert float(e1[0, 3]) == 0.5
    e_pad = structure.compute_bar_energy_and_stem_features(stems_1, n_beats=8)
    assert e_pad.shape == (2, 8)

    # broadcast_bar_to_beats validation & empty branches.
    with pytest.raises(ValueError, match="bar_feats"):
        structure.broadcast_bar_to_beats(np.zeros((2, 4)), 4)
    with pytest.raises(ValueError, match="beats_per_bar"):
        structure.broadcast_bar_to_beats(
            np.zeros((2, structure.STRUCT_BAR_DIM)), 4, beats_per_bar=0
        )
    assert structure.broadcast_bar_to_beats(
        np.zeros((2, structure.STRUCT_BAR_DIM)), 0
    ).shape == (0, structure.STRUCT_BAR_DIM)
    assert structure.broadcast_bar_to_beats(
        np.zeros((0, structure.STRUCT_BAR_DIM)), 4
    ).shape == (4, structure.STRUCT_BAR_DIM)

    # extract_song_struct_bar_sidecar missing files & load/slice_or_pad validation.
    audio = tmp_path / "song.ogg"
    with pytest.raises(FileNotFoundError, match="MuQ"):
        structure.extract_song_struct_bar_sidecar(audio, np.array([0.0]))
    np.save(audio.with_suffix(".muq.npy"), np.ones((10, 4), np.float16))
    with pytest.raises(FileNotFoundError, match="stems48"):
        structure.extract_song_struct_bar_sidecar(audio, np.array([0.0]))
    with pytest.raises(FileNotFoundError):
        structure.load_struct_bar_features(audio)
    bad_sb = audio.with_suffix(".struct_bar.npy")
    np.save(bad_sb, np.zeros((4, 3), np.float16))
    with pytest.raises(ValueError, match="expected shape"):
        structure.load_struct_bar_features(audio)
    with pytest.raises(ValueError, match="expected shape"):
        structure.slice_or_pad_struct_bar(np.zeros((4, 3)), 4)
    assert structure.slice_or_pad_struct_bar(
        np.zeros((4, structure.STRUCT_BAR_DIM)), 0
    ).shape == (0, structure.STRUCT_BAR_DIM)
    assert structure.slice_or_pad_struct_bar(
        np.zeros((0, structure.STRUCT_BAR_DIM)), 4
    ).shape == (4, structure.STRUCT_BAR_DIM)
