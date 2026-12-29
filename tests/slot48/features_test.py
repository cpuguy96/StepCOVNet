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


def test_beats_to_multi_ssl_tensor_stride_linear_interp_and_validation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decimated SSL caches linearly interpolate cleanly onto the 100 Hz grid."""
    # Exact linear ramp at 100 Hz -> stride=2 linear interpolation is exact to fp32 eps.
    t_100 = np.arange(200, dtype=np.float32)[:, None]
    prim_100 = np.concatenate([t_100, t_100 * 0.5 + 1.0], axis=1)
    sec_100 = np.concatenate([t_100 * -0.25 + 3.0, t_100 * 0.1], axis=1)
    beat_times = np.array([0.1, 0.6, 1.1, 1.6], dtype=np.float64)

    ref = features.beats_to_dual_ssl_tensor(
        prim_100, sec_100, beat_times, n_frames=16, out_dtype=np.float32
    )
    dec_explicit = features.beats_to_dual_ssl_tensor(
        prim_100[::2],
        sec_100[::2],
        beat_times,
        n_frames=16,
        out_dtype=np.float32,
        ssl_stride=2,
    )
    np.testing.assert_allclose(dec_explicit, ref, atol=1e-4)

    # Env var STEPCOVNET_SSL_STRIDE=2 matches explicit ssl_stride=2 on memmaps too.
    p_path = tmp_path / "p.npy"
    s_path = tmp_path / "s.npy"
    np.save(p_path, prim_100[::2].astype(np.float16))
    np.save(s_path, sec_100[::2].astype(np.float16))
    p_mm = np.load(p_path, mmap_mode="r")
    s_mm = np.load(s_path, mmap_mode="r")
    monkeypatch.setenv(features.SSL_STRIDE_ENV_VAR, "2")
    dec_env = features.beats_to_dual_ssl_tensor(
        p_mm, s_mm, beat_times, n_frames=16, out_dtype=np.float16
    )
    np.testing.assert_allclose(dec_env, ref.astype(np.float16), rtol=1e-3, atol=1e-3)

    # 3D multi-layer streams + out-of-range beat times zeroing.
    prim_3d = np.stack([prim_100[::2], prim_100[::2] * 2.0], axis=1)
    sec_3d = np.stack([sec_100[::2], sec_100[::2] * 2.0], axis=1)
    oob_times = np.array([-0.2, 0.5, 5.0], dtype=np.float64)
    out_3d = features.beats_to_multi_ssl_tensor(
        (prim_3d, sec_3d), oob_times, n_frames=8, out_dtype=np.float32, ssl_stride=2
    )
    assert out_3d.shape == (2, 8, 2, 4)
    np.testing.assert_array_equal(out_3d[0, 0], np.zeros((2, 4), dtype=np.float32))
    np.testing.assert_array_equal(out_3d[1, -1], np.zeros((2, 4), dtype=np.float32))

    # Over-budget memmap fallback (max_copy_bytes=1) for stride=1 and stride=2 + exact knot inf guard.
    idxs = np.array([0, 1, 2, 4], dtype=np.int64)
    dst_s1 = np.empty((4, 2), dtype=np.float16)
    features._gather_ssl_stream_into(p_mm, idxs, dst_s1, eff_stride=1, max_copy_bytes=1)
    np.testing.assert_array_equal(dst_s1, p_mm[idxs])
    dst_s2 = np.empty((4, 2), dtype=np.float16)
    features._gather_ssl_stream_into(p_mm, idxs, dst_s2, eff_stride=2, max_copy_bytes=1)
    np.testing.assert_allclose(dst_s2[0], p_mm[0], atol=1e-3)
    inf_arr = np.array([[1.0, 2.0], [np.inf, -np.inf]], dtype=np.float32)
    dst_inf = np.empty((1, 2), dtype=np.float32)
    features._gather_ssl_stream_into(
        inf_arr, np.array([0], dtype=np.int64), dst_inf, eff_stride=2
    )
    np.testing.assert_array_equal(dst_inf, np.array([[1.0, 2.0]], dtype=np.float32))
    # All-non-zero interpolation weights (odd 100 Hz indices only) hits fast all-interp path.
    dst_odd = np.empty((2, 2), dtype=np.float32)
    features._gather_ssl_stream_into(
        prim_100[::2], np.array([1, 3], dtype=np.int64), dst_odd, eff_stride=2
    )
    np.testing.assert_allclose(dst_odd, prim_100[[1, 3]], atol=1e-4)

    # Validation errors on bad env/explicit stride (including bool/float) + np.integer support.
    dec_np_int = features.beats_to_dual_ssl_tensor(
        prim_100[::2],
        sec_100[::2],
        beat_times,
        n_frames=16,
        out_dtype=np.float32,
        ssl_stride=np.int64(2),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(dec_np_int, ref, atol=1e-4)

    # Single-SSL beats_to_mert_tensor honors STEPCOVNET_SSL_STRIDE=2 and explicit ssl_stride=4.
    monkeypatch.setenv(features.SSL_STRIDE_ENV_VAR, "2")
    ref_single = features.beats_to_mert_tensor(
        prim_100, beat_times, n_frames=16, ssl_stride=1
    )
    dec_single = features.beats_to_mert_tensor(prim_100[::2], beat_times, n_frames=16)
    np.testing.assert_allclose(dec_single, ref_single, atol=1e-4)
    dec_s4 = features.beats_to_mert_tensor(
        prim_100[::4], beat_times, n_frames=16, ssl_stride=4
    )
    np.testing.assert_allclose(dec_s4, ref_single, atol=1e-4)

    # preserve_primary_layers=True with 3D primary + 2D secondary and chunk > 1024.
    long_beats = np.linspace(0.0, 1.8, 30, dtype=np.float64)
    out_pl = features.beats_to_multi_ssl_tensor(
        (prim_3d, sec_100[::2]),
        long_beats,
        n_frames=48,
        out_dtype=np.float32,
        preserve_primary_layers=True,
        ssl_stride=2,
    )
    assert out_pl.shape == (29, 48, 6)
    assert np.isfinite(out_pl).all()

    # SSD cache keys (single-SSL and multi-SSL) distinguish stride=1 vs stride=2.
    from stepcovnet.slot48 import dataset_cache
    from stepcovnet.stage1.datasets import ssl_loading

    monkeypatch.delenv(features.SSL_STRIDE_ENV_VAR, raising=False)
    k_single_1 = dataset_cache.beat_mert_cache_path(
        tmp_path,
        song_key="s1",
        mert_path=p_path,
        n_frames=16,
        mert_cache_dtype="float16",
        beat_times=beat_times,
    )
    k_dual_1 = ssl_loading._dual_ssl_ssd_cache_path(
        tmp_path,
        song_key="s1",
        primary_path=p_path,
        secondary_path=s_path,
        n_frames=16,
        mert_cache_dtype="float16",
        beat_times=beat_times,
    )
    monkeypatch.setenv(features.SSL_STRIDE_ENV_VAR, "2")
    k_single_2 = dataset_cache.beat_mert_cache_path(
        tmp_path,
        song_key="s1",
        mert_path=p_path,
        n_frames=16,
        mert_cache_dtype="float16",
        beat_times=beat_times,
    )
    k_dual_2 = ssl_loading._dual_ssl_ssd_cache_path(
        tmp_path,
        song_key="s1",
        primary_path=p_path,
        secondary_path=s_path,
        n_frames=16,
        mert_cache_dtype="float16",
        beat_times=beat_times,
    )
    assert (
        k_single_1 is not None and k_single_2 is not None and k_single_1 != k_single_2
    )
    assert k_dual_1 is not None and k_dual_2 is not None and k_dual_1 != k_dual_2

    with pytest.raises(ValueError, match="ssl_stride must be >= 1"):
        features.beats_to_dual_ssl_tensor(
            prim_100, sec_100, beat_times, n_frames=4, ssl_stride=0
        )
    with pytest.raises(ValueError, match="integer >= 1"):
        features.beats_to_dual_ssl_tensor(
            prim_100, sec_100, beat_times, n_frames=4, ssl_stride=True
        )
    with pytest.raises(ValueError, match="integer >= 1"):
        features.beats_to_dual_ssl_tensor(
            prim_100,
            sec_100,
            beat_times,
            n_frames=4,
            ssl_stride=2.5,  # type: ignore[arg-type]
        )
    monkeypatch.setenv(features.SSL_STRIDE_ENV_VAR, "not_an_int")
    with pytest.raises(ValueError, match=features.SSL_STRIDE_ENV_VAR):
        features.beats_to_dual_ssl_tensor(prim_100, sec_100, beat_times, n_frames=4)
    monkeypatch.setenv(features.SSL_STRIDE_ENV_VAR, "0")
    with pytest.raises(ValueError, match="ssl_stride must be >= 1"):
        features.beats_to_dual_ssl_tensor(prim_100, sec_100, beat_times, n_frames=4)
    monkeypatch.delenv(features.SSL_STRIDE_ENV_VAR, raising=False)
