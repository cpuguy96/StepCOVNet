from __future__ import annotations

import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

from stepcovnet.ssl import fp16_ops


def test_unescape_and_read_mount_table(monkeypatch: pytest.MonkeyPatch) -> None:
    assert fp16_ops._unescape_mount_point(r"/mnt/my\040drive") == "/mnt/my drive"

    sample = (
        "C:\\134 /mnt/c 9p rw,noatime 0 0\n"
        "badline\n"
        "/dev/sdc / ext4 rw,relatime 0 0\n"
        "server:/share /mnt/my\\040nfs nfs4 ro 0 0\n"
    )
    orig_read_text = pathlib.Path.read_text

    def _fake_read_text(self: pathlib.Path, *args, **kwargs) -> str:
        if self == pathlib.Path("/proc/mounts"):
            return sample
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _fake_read_text)
    table = fp16_ops._read_mount_table()
    assert table == (
        ("/mnt/c", "9p"),
        ("/", "ext4"),
        ("/mnt/my nfs", "nfs4"),
    )

    def _raise_oserror(self: pathlib.Path, *args, **kwargs) -> str:
        if self == pathlib.Path("/proc/mounts"):
            raise OSError("missing")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _raise_oserror)
    assert fp16_ops._read_mount_table() == ()


def test_match_mount_entry_and_is_slow_mmap_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = (
        ("/", "ext4"),
        ("/mnt/c/", "9p"),
        ("/mnt/d", "ext4"),
        ("/mnt/wsl", "tmpfs"),
        ("/data/net", "cifs"),
    )
    assert fp16_ops._match_mount_entry("/mnt/c/foo.npy", table) == ("/mnt/c", "9p")
    assert fp16_ops._match_mount_entry("/mnt/cache/foo.npy", table) == ("/", "ext4")
    assert fp16_ops._match_mount_entry("relative/path.npy", table) is None
    assert fp16_ops._match_mount_entry("/mnt/c", table) == ("/mnt/c", "9p")
    overmount_table = (
        ("/", "rootfs"),
        ("/", "ext4"),
        ("/mnt/nfs", "autofs"),
        ("/mnt/nfs", "nfs4"),
    )
    assert fp16_ops._match_mount_entry("/mnt/nfs/song.npy", overmount_table) == (
        "/mnt/nfs",
        "nfs4",
    )
    assert fp16_ops._match_mount_entry("/home/song.npy", overmount_table) == (
        "/",
        "ext4",
    )

    fp16_ops.clear_mount_table_cache()
    try:
        monkeypatch.setattr(fp16_ops.os, "name", "nt")
        assert fp16_ops.is_slow_mmap_path("/mnt/c/foo.npy") is False

        monkeypatch.setattr(fp16_ops.os, "name", "posix")
        mounts_text = (
            "/dev/sdc / ext4 rw 0 0\n"
            "C:\\134 /mnt/c/ 9p rw 0 0\n"
            "/dev/sdd /mnt/d ext4 rw 0 0\n"
            "none /mnt/wsl tmpfs rw 0 0\n"
            "//srv/s /data/net cifs rw 0 0\n"
        )
        orig_read_text = pathlib.Path.read_text

        def _fake_mounts(self: pathlib.Path, *args, **kwargs) -> str:
            if self == pathlib.Path("/proc/mounts"):
                return mounts_text
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", _fake_mounts)
        fp16_ops.clear_mount_table_cache()

        assert fp16_ops.is_slow_mmap_path("/mnt/c/Users/song.muq.npy") is True
        assert fp16_ops.is_slow_mmap_path("/data/net/song.muq.npy") is True
        assert fp16_ops.is_slow_mmap_path("/mnt/d/explicit_ext4/song.muq.npy") is False
        assert fp16_ops.is_slow_mmap_path("/mnt/wsl/tmp/song.muq.npy") is False
        assert fp16_ops.is_slow_mmap_path("/home/cpuguy/song.muq.npy") is False
        # Unmounted /mnt/e falls back to root "/" -> DrvFs regex returns True.
        assert fp16_ops.is_slow_mmap_path("/mnt/e/song.muq.npy") is True

        # Symlink resolving into a slow 9P mount must be detected.
        link = tmp_path / "to_9p"
        link.symlink_to("/mnt/c/Users/song.muq.npy")
        assert fp16_ops.is_slow_mmap_path(link) is True

        # Missing /proc/mounts table still detects /mnt/<letter> and allows local paths.
        def _missing_mounts(self: pathlib.Path, *args, **kwargs) -> str:
            if self == pathlib.Path("/proc/mounts"):
                raise OSError("missing")
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", _missing_mounts)
        fp16_ops.clear_mount_table_cache()
        assert fp16_ops.is_slow_mmap_path("/mnt/c/foo.npy") is True
        assert fp16_ops.is_slow_mmap_path(tmp_path / "local.npy") is False
    finally:
        fp16_ops.clear_mount_table_cache()


def test_fast_fp16_to_f32_and_mean_f32_parity_and_zero_warnings() -> None:
    rng = np.random.default_rng(123)
    arr_f16 = rng.standard_normal((16, 4, 8)).astype(np.float16)
    arr_ro = arr_f16.copy()
    arr_ro.setflags(write=False)
    arr_nc = arr_f16[:, ::2, :]  # non-contiguous
    arr_f32 = arr_f16.astype(np.float32)
    empty_f16 = np.empty((0, 4, 8), dtype=np.float16)

    with pytest.raises(ValueError, match="expected float16"):
        fp16_ops._to_writable_f16(arr_f32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sample in (arr_f16, arr_ro, arr_nc):
            got = fp16_ops.fast_fp16_to_f32(sample)
            assert got.dtype == np.float32
            np.testing.assert_array_equal(got, sample.astype(np.float32))

            mean_got = fp16_ops.fast_fp16_mean_f32(sample, axis=1)
            assert mean_got.dtype == np.float32
            np.testing.assert_allclose(
                mean_got,
                sample.mean(axis=1, dtype=np.float32),
                atol=1e-6,
            )

        assert fp16_ops.fast_fp16_to_f32(arr_f32).dtype == np.float32
        np.testing.assert_array_equal(fp16_ops.fast_fp16_to_f32(arr_f32), arr_f32)
        empty_out = fp16_ops.fast_fp16_to_f32(empty_f16)
        assert empty_out.shape == (0, 4, 8)
        assert empty_out.dtype == np.float32

        empty_mean = fp16_ops.fast_fp16_mean_f32(empty_f16, axis=1)
        assert empty_mean.shape == (0, 8)
        assert empty_mean.dtype == np.float32

        f32_mean = fp16_ops.fast_fp16_mean_f32(arr_f32, axis=1)
        np.testing.assert_allclose(f32_mean, arr_f32.mean(axis=1), atol=1e-6)

    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"


def test_fast_fp16_pre_post_mean_frame_norms_and_boxcar_embs() -> None:
    rng = np.random.default_rng(7)
    wins_f16 = rng.standard_normal((12, 11, 8)).astype(np.float16)
    wins_ro = wins_f16.copy()
    wins_ro.setflags(write=False)

    ref_pre = wins_f16[:, :6, :].mean(axis=1, dtype=np.float32)
    ref_post = wins_f16[:, 5:, :].mean(axis=1, dtype=np.float32)
    ref_f32 = np.stack([ref_pre, ref_post], axis=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_f16 = fp16_ops.fast_fp16_pre_post_mean(wins_f16, 5)
        assert got_f16.dtype == np.float16
        np.testing.assert_allclose(
            got_f16.astype(np.float32), ref_f32.astype(np.float16), atol=0.0
        )

        got_ro_f32 = fp16_ops.fast_fp16_pre_post_mean(wins_ro, 5, out_dtype=np.float32)
        assert got_ro_f32.dtype == np.float32
        np.testing.assert_allclose(got_ro_f32, ref_f32, atol=1e-6)

        got_from_f32 = fp16_ops.fast_fp16_pre_post_mean(
            wins_f16.astype(np.float32), 5, out_dtype=np.float32
        )
        np.testing.assert_allclose(got_from_f32, ref_f32, atol=1e-6)

        empty_pooled = fp16_ops.fast_fp16_pre_post_mean(
            np.empty((0, 5, 4), dtype=np.float16), 2
        )
        assert empty_pooled.shape == (0, 2, 4)

        norms_empty = fp16_ops.fast_fp16_frame_norms(np.empty((0, 8), dtype=np.float16))
        assert norms_empty.shape == (0,)

        song_f16 = rng.standard_normal((32, 16)).astype(np.float16)
        song_ro = song_f16.copy()
        song_ro.setflags(write=False)
        ref_norms = np.linalg.norm(song_f16.astype(np.float32), axis=-1)
        got_norms = fp16_ops.fast_fp16_frame_norms(song_ro, chunk_frames=10)
        np.testing.assert_allclose(got_norms, ref_norms, atol=1e-5, rtol=1e-5)

        got_norms_f32 = fp16_ops.fast_fp16_frame_norms(
            song_f16.astype(np.float32), chunk_frames=10
        )
        np.testing.assert_allclose(got_norms_f32, ref_norms, atol=1e-5, rtol=1e-5)

        embs_2d = fp16_ops.fast_fp16_boxcar_unit_embs(song_ro, pad_half=5)
        assert embs_2d.shape == (32, 16)
        assert embs_2d.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(embs_2d, axis=-1), 1.0, atol=1e-5)

        embs_p0 = fp16_ops.fast_fp16_boxcar_unit_embs(song_ro, pad_half=0)
        assert embs_p0.shape == (32, 16)
        np.testing.assert_allclose(np.linalg.norm(embs_p0, axis=-1), 1.0, atol=1e-5)

        song_3d = rng.standard_normal((20, 3, 8)).astype(np.float16)
        embs_3d = fp16_ops.fast_fp16_boxcar_unit_embs(song_3d, pad_half=2)
        assert embs_3d.shape == (20, 24)
        assert embs_3d.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(embs_3d, axis=-1), 1.0, atol=1e-5)

        # float32 overflow regression (>65504): must stay finite without downcast NaN.
        big_f32 = np.full((12, 8), 1e5, dtype=np.float32)
        big_f32_ro = big_f32[:, ::2]
        big_f32_ro.setflags(write=False)
        embs_big = fp16_ops.fast_fp16_boxcar_unit_embs(big_f32_ro, pad_half=2)
        assert np.all(np.isfinite(embs_big))
        np.testing.assert_allclose(embs_big, 0.5, atol=1e-6)

        big_p0 = fp16_ops.fast_fp16_boxcar_unit_embs(big_f32, pad_half=0)
        assert np.all(np.isfinite(big_p0))

        # 3D float32 path exercises the numpy 3D normalization branch.
        embs_3d_f32 = fp16_ops.fast_fp16_boxcar_unit_embs(
            song_3d.astype(np.float32), pad_half=2
        )
        np.testing.assert_allclose(embs_3d_f32, embs_3d, atol=1e-5)

        # Empty (0, D) and (0, L, D) inputs and negative pad_half validation.
        assert fp16_ops.fast_fp16_boxcar_unit_embs(
            np.empty((0, 6), dtype=np.float16)
        ).shape == (0, 6)
        assert fp16_ops.fast_fp16_boxcar_unit_embs(
            np.empty((0, 3, 6), dtype=np.float16)
        ).shape == (0, 18)
        assert fp16_ops.fast_fp16_boxcar_unit_embs(
            np.empty((0,), dtype=np.float16)
        ).shape == (0, 1)
        with pytest.raises(ValueError, match="pad_half"):
            fp16_ops.fast_fp16_boxcar_unit_embs(song_ro, pad_half=-1)

    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"


def test_lazy_torch_import_and_torch_free_numpy_fallbacks() -> None:
    # Verify torch-free subprocess import does not load torch and every helper works.
    code = (
        "import sys, warnings, numpy as np\n"
        "sys.modules['torch'] = None\n"
        "from stepcovnet.ssl import fp16_ops\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
        "assert isinstance(fp16_ops.is_slow_mmap_path('/mnt/c/foo.npy'), bool)\n"
        "rng = np.random.default_rng(0)\n"
        "a = rng.standard_normal((8, 4, 6)).astype(np.float16)\n"
        "with warnings.catch_warnings(record=True) as ws:\n"
        "    warnings.simplefilter('always')\n"
        "    assert fp16_ops.fast_fp16_to_f32(a).dtype == np.float32\n"
        "    assert fp16_ops.fast_fp16_mean_f32(a, axis=1).shape == (8, 6)\n"
        "    assert fp16_ops.fast_fp16_pre_post_mean(a, 2).shape == (8, 2, 6)\n"
        "    assert fp16_ops.fast_fp16_frame_norms(a[:, 0, :], chunk_frames=3).shape == (8,)\n"
        "    e = fp16_ops.fast_fp16_boxcar_unit_embs(a[:, 0, :], pad_half=2)\n"
        "    assert e.shape == (8, 6) and np.all(np.isfinite(e))\n"
        "assert not ws, ws\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_inprocess_torch_unavailable_fallback_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    fp16_ops._get_torch.cache_clear()
    try:
        arr = np.arange(24, dtype=np.float16).reshape(4, 3, 2)
        assert fp16_ops.fast_fp16_to_f32(arr).dtype == np.float32
        assert fp16_ops.fast_fp16_mean_f32(arr, axis=1).shape == (4, 2)
        assert fp16_ops.fast_fp16_pre_post_mean(arr, 1).shape == (4, 2, 2)
        assert fp16_ops.fast_fp16_frame_norms(arr[:, 0, :]).shape == (4,)
        assert fp16_ops.fast_fp16_boxcar_unit_embs(arr[:, 0, :], pad_half=1).shape == (
            4,
            2,
        )
    finally:
        fp16_ops._get_torch.cache_clear()
