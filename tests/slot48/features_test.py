from __future__ import annotations

import pathlib

import numpy as np
import pytest

from stepcovnet.slot48 import constants, features


def test_resample_and_beats_to_audio_validation_and_empty() -> None:
    spec3 = np.ones((10, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="n_frames"):
        features.resample_beat_audio(spec3, 0.0, 0.1, n_frames=0)
    with pytest.raises(ValueError, match="rank 3"):
        features.beats_to_audio_tensor(np.zeros((4, 3)), np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="n_frames"):
        features.beats_to_audio_tensor(spec3, np.array([0.0, 0.5]), n_frames=0)
    with pytest.raises(ValueError, match="beat_times"):
        features.beats_to_audio_tensor(spec3, np.array([0.0]))
    empty_out = features.beats_to_audio_tensor(
        np.zeros((0, 4, 3), dtype=np.float32), np.array([0.0, 0.5]), n_frames=2
    )
    assert empty_out.shape == (2 - 1, 2, 4, 3)


def test_zscore_causal_and_window_at_beat_validation() -> None:
    with pytest.raises(ValueError, match="rank 4"):
        features.zscore_beats(np.zeros((2, 3)))
    arr = np.arange(6, dtype=np.float32).reshape(3, 2)
    with pytest.raises(ValueError, match="memlen"):
        features.causal_windows(arr, memlen=-1)
    with pytest.raises(ValueError, match="at least one beat"):
        features.causal_windows(np.zeros((0, 2)), memlen=1)
    with pytest.raises(ValueError, match="memlen"):
        features.window_at_beat(arr, -1, 0)
    with pytest.raises(ValueError, match="at least one beat"):
        features.window_at_beat(np.zeros((0, 2)), 0, 0)
    with pytest.raises(ValueError, match="out of range"):
        features.window_at_beat(arr, 1, 3)


def test_mert_validate_load_drvfs_and_resample(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        features.validate_mert_features(audio)
    with pytest.raises(FileNotFoundError):
        features.load_mert_features(audio)

    mert_path = audio.with_suffix(".mert.npy")
    np.save(mert_path, np.ones((8, 4), dtype=np.float16))
    assert features.validate_mert_features(audio) == (8, 4)

    monkeypatch.setattr(features.os, "name", "nt")
    assert features.is_windows_drvfs_path("/mnt/c/foo") is False
    monkeypatch.setattr(features.os, "name", "posix")
    assert features.is_windows_drvfs_path("/mnt/c/foo") is True
    assert features.is_windows_drvfs_path(tmp_path / "bar") is False
    symlink_path = tmp_path / "link_to_tmp"
    symlink_path.symlink_to(tmp_path)
    assert features.is_windows_drvfs_path(symlink_path / "bar") is False

    loaded_mmap = features.load_mert_features(audio, mmap=True, preserve_fp16=True)
    assert isinstance(loaded_mmap, np.memmap)
    assert loaded_mmap.dtype == np.float16
    loaded_fp32 = features.load_mert_features(audio, mmap=False, preserve_fp16=False)
    assert loaded_fp32.dtype == np.float32

    bad_path = audio.with_suffix(".bad.npy")
    np.save(bad_path, np.ones((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="2D or 3D"):
        features.validate_mert_features(audio, cache_suffix=".bad.npy")
    with pytest.raises(ValueError, match="2D or 3D"):
        features.load_mert_features(audio, cache_suffix=".bad.npy")

    mert = np.ones((10, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="rank 2 or 3"):
        features.resample_beat_mert(np.zeros((4,)), 0.0, 0.1)
    with pytest.raises(ValueError, match="n_frames"):
        features.resample_beat_mert(mert, 0.0, 0.1, n_frames=0)
    win = features.resample_beat_mert(mert, 0.05, 0.05, n_frames=2)
    assert win.shape == (2, 4)

    with pytest.raises(ValueError, match="rank 2 or 3"):
        features.beats_to_mert_tensor(np.zeros((4,)), np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="n_frames"):
        features.beats_to_mert_tensor(mert, np.array([0.0, 0.5]), n_frames=0)
    with pytest.raises(ValueError, match="beat_times"):
        features.beats_to_mert_tensor(mert, np.array([0.0]))
    empty_mert = features.beats_to_mert_tensor(
        np.zeros((0, 4), dtype=np.float16), np.array([0.0, 0.5]), n_frames=2
    )
    assert empty_mert.shape == (1, 2, 4)
    oob_mert = features.beats_to_mert_tensor(
        mert, np.array([-0.1, 0.05, 0.5]), n_frames=2
    )
    assert oob_mert.shape == (2, 2, 4)


def test_multi_and_dual_ssl_validation_loading_and_fusion(
    tmp_path: pathlib.Path,
) -> None:
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"")
    np.save(audio.with_suffix(".s1.npy"), np.ones((12, 4), dtype=np.float16))
    np.save(audio.with_suffix(".s2.npy"), np.full((12, 6), 2.0, dtype=np.float16))

    with pytest.raises(ValueError, match="non-empty"):
        features.validate_multi_ssl_features(audio, ())
    with pytest.raises(ValueError, match="non-empty"):
        features.validate_multi_ssl_features(audio, (" ",))
    assert features.validate_multi_ssl_features(audio, (".s1.npy", ".s2.npy")) == (
        (12, 4),
        (12, 6),
    )

    with pytest.raises(ValueError, match="non-empty"):
        features.load_multi_ssl_features(audio, ())
    with pytest.raises(ValueError, match="non-empty"):
        features.load_multi_ssl_features(audio, ("",))
    s1, s2 = features.load_multi_ssl_features(
        audio, (".s1.npy", ".s2.npy"), preserve_fp16=True
    )
    assert (s1.shape, s2.shape) == ((12, 4), (12, 6))

    with pytest.raises(ValueError, match="secondary_cache_suffix"):
        features.validate_dual_ssl_features(
            audio, primary_cache_suffix=".s1.npy", secondary_cache_suffix=" "
        )
    assert features.validate_dual_ssl_features(
        audio, primary_cache_suffix=".s1.npy", secondary_cache_suffix=".s2.npy"
    ) == ((12, 4), (12, 6))

    with pytest.raises(ValueError, match="secondary_cache_suffix"):
        features.load_dual_ssl_features(
            audio, primary_cache_suffix=".s1.npy", secondary_cache_suffix=""
        )
    d1, d2 = features.load_dual_ssl_features(
        audio, primary_cache_suffix=".s1.npy", secondary_cache_suffix=".s2.npy"
    )
    assert (d1.shape, d2.shape) == ((12, 4), (12, 6))

    # fuse_beat_ssl_tensors validation + 3D/4D/preserve/tertiary paths
    p3 = np.ones((2, 3, 4), dtype=np.float32)
    q3 = np.full((2, 3, 6), 2.0, dtype=np.float32)
    t3 = np.full((2, 3, 2), 3.0, dtype=np.float32)
    p4 = np.ones((2, 3, 2, 4), dtype=np.float32)
    q4 = np.full((2, 3, 2, 6), 2.0, dtype=np.float32)
    q4_other = np.full((2, 3, 3, 6), 2.0, dtype=np.float32)

    with pytest.raises(ValueError, match="rank 3 or 4"):
        features.fuse_beat_ssl_tensors(np.zeros((2, 3)), q3)
    with pytest.raises(ValueError, match="Mismatched"):
        features.fuse_beat_ssl_tensors(p3, np.zeros((2, 4, 6)))

    assert features.fuse_beat_ssl_tensors(p3, q3, tertiary=t3).shape == (2, 3, 12)
    assert features.fuse_beat_ssl_tensors(p4, q4).shape == (2, 3, 2, 10)
    assert features.fuse_beat_ssl_tensors(
        p4, q3, preserve_primary_layers=True
    ).shape == (2, 3, 14)
    assert features.fuse_beat_ssl_tensors(p4, q4_other).shape == (2, 3, 10)

    # beats_to_multi_ssl_tensor validation + memmap + empty + 3D/preserve + dual wrapper
    bt = np.array([-0.05, 0.05, 0.2], dtype=np.float64)
    with pytest.raises(ValueError, match="2 or 3"):
        features.beats_to_multi_ssl_tensor((s1,), bt)
    with pytest.raises(ValueError, match="n_frames"):
        features.beats_to_multi_ssl_tensor((s1, s2), bt, n_frames=0)
    with pytest.raises(ValueError, match="rank 2 or 3"):
        features.beats_to_multi_ssl_tensor((np.zeros((4,)), s2), bt)
    with pytest.raises(ValueError, match="beat_times"):
        features.beats_to_multi_ssl_tensor((s1, s2), np.array([0.0]))

    mem_s1 = np.load(audio.with_suffix(".s1.npy"), mmap_mode="r")
    fused_mm = features.beats_to_dual_ssl_tensor(mem_s1, s2, bt, n_frames=2)
    assert fused_mm.shape == (2, 2, 10)
    assert fused_mm.dtype == np.float16

    fused_empty = features.beats_to_multi_ssl_tensor(
        (np.zeros((0, 4), np.float32), s2), np.array([0.0, 0.1]), n_frames=2
    )
    assert fused_empty.shape == (1, 2, 10)
    assert np.all(fused_empty[..., :4] == 0.0)

    a3 = np.ones((10, 2, 4), dtype=np.float32)
    b3 = np.ones((10, 2, 6), dtype=np.float32)
    assert features.beats_to_multi_ssl_tensor(
        (a3, b3), np.array([0.0, 0.1]), n_frames=2
    ).shape == (1, 2, 2, 10)
    assert features.beats_to_multi_ssl_tensor(
        (a3, np.ones((10, 6), np.float32)),
        np.array([0.0, 0.1]),
        n_frames=2,
        preserve_primary_layers=True,
    ).shape == (1, 2, 14)
    assert features.beats_to_multi_ssl_tensor(
        (a3, np.ones((10, 3, 6), np.float32)),
        np.array([0.0, 0.1]),
        n_frames=2,
    ).shape == (1, 2, 10)


def test_beat_this_activations_load_and_resample_edge_cases(
    tmp_path: pathlib.Path,
) -> None:
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        features.load_beat_this_activations(audio)

    act_path = audio.with_suffix(constants.BEAT_THIS_ACT_CACHE_SUFFIX)
    np.save(act_path, np.ones((10, 2), dtype=np.float32))
    loaded = features.load_beat_this_activations(audio)
    assert loaded.shape == (10, 2)

    bad_path = audio.with_suffix(".bad_act.npy")
    np.save(bad_path, np.ones((10, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 2D"):
        features.load_beat_this_activations(audio, cache_suffix=".bad_act.npy")

    with pytest.raises(ValueError, match="rank 2"):
        features.resample_beat_activations(np.zeros((4,)), 0.0, 0.1)
    with pytest.raises(ValueError, match="n_frames"):
        features.resample_beat_activations(loaded, 0.0, 0.1, n_frames=0)
    with pytest.raises(ValueError, match="frame_rate"):
        features.resample_beat_activations(loaded, 0.0, 0.1, frame_rate=0)
    assert features.resample_beat_activations(
        np.zeros((0, 2), dtype=np.float32), 0.0, 0.1, n_frames=3
    ).shape == (3, 2)

    with pytest.raises(ValueError, match="rank 2"):
        features.beats_to_beat_activations_tensor(np.zeros((4,)), np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="n_frames"):
        features.beats_to_beat_activations_tensor(
            loaded, np.array([0.0, 0.5]), n_frames=0
        )
    with pytest.raises(ValueError, match="frame_rate"):
        features.beats_to_beat_activations_tensor(
            loaded, np.array([0.0, 0.5]), frame_rate=0
        )
    with pytest.raises(ValueError, match="beat_times"):
        features.beats_to_beat_activations_tensor(loaded, np.array([0.0]))
    assert features.beats_to_beat_activations_tensor(
        np.zeros((0, 2), dtype=np.float32), np.array([0.0, 0.5]), n_frames=3
    ).shape == (1, 3, 2)
