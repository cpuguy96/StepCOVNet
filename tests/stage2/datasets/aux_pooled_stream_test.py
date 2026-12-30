from __future__ import annotations

import os
import pathlib
import types
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_features,
    aux_pooled_stream,
)
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _make_chart(
    song_key: str,
    n_steps: int,
    *,
    audio_path: str = "",
    audio_arr: np.ndarray | None = None,
) -> chart_mod.SelectionChart:
    ch = chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=np.linspace(0.1, 0.9, n_steps, dtype=np.float32),
        beats=np.linspace(0.0, 4.0, n_steps, dtype=np.float32),
        arrow_codes=np.arange(n_steps, dtype=np.int64) % 4,
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path=audio_path,
    )
    if audio_arr is not None:
        ch._song_audio_loader = lambda arr=audio_arr: arr
    return ch


def _make_ds_cfg(
    data_root: pathlib.Path, *, radius: int = 2
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(data_root / "idx.json"),
        data_root=str(data_root),
        audio_feature_type="mert",
        audio_radius=radius,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=False,
        mirror_augment=False,
    )


def test_should_stream_pooled_to_disk_policy_and_overrides() -> None:
    assert aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=0) is False
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "   "}):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(
                pooled_nbytes=64, force_mmap=True
            )
            is True
        )
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "1"}):
        assert aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=16) is True
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(
                pooled_nbytes=10 * _GIB, force_mmap=True
            )
            is False
        )
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "never"}):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(
                pooled_nbytes=10 * _GIB, force_mmap=True
            )
            is False
        )
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "bogus",
                aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "100000",
            },
        ),
        pytest.warns(UserWarning, match="Ignoring unrecognized"),
    ):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=4 * _GIB)
            is True
        )
    assert (
        aux_pooled_stream.should_stream_pooled_to_disk(
            pooled_nbytes=64, force_mmap=True
        )
        is True
    )
    with (
        mock.patch.object(
            pathlib.Path, "open", side_effect=OSError("no meminfo"), autospec=True
        ),
        mock.patch.object(
            os, "sysconf", side_effect=OSError("no sysconf"), autospec=True
        ),
    ):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=3 * _GIB)
            is True
        )
        assert aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=64) is False
    with mock.patch.dict(
        os.environ, {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "0"}
    ):
        assert aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=64) is False
    with mock.patch.dict(
        os.environ, {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "100000"}
    ):
        assert aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=64) is True


def test_precompute_selection_aux_streams_pooled_to_mmap_on_low_ram(
    tmp_path: pathlib.Path,
) -> None:
    data_root = tmp_path / "data"
    song_dir = data_root / "b" / "s0"
    song_dir.mkdir(parents=True)
    audio_path = song_dir / "s0.ogg"
    audio_path.write_bytes(b"fake")
    mert_path = song_dir / "s0.mert.npy"
    rng = np.random.default_rng(7)
    arr0 = rng.standard_normal((120, 8)).astype(np.float16)
    arr1 = rng.standard_normal((120, 8)).astype(np.float16)
    np.save(mert_path, arr0)

    s1_dir = data_root / "b" / "s1"
    s1_dir.mkdir(parents=True)
    audio_path1 = s1_dir / "s1.ogg"
    audio_path1.write_bytes(b"fake1")
    np.save(s1_dir / "s1.mert.npy", arr1)

    ds_cfg = _make_ds_cfg(data_root, radius=2)
    charts_ram = [
        _make_chart("b/s0", 6, audio_path=str(audio_path), audio_arr=arr0),
        _make_chart("b/s1", 4, audio_path=str(audio_path1), audio_arr=arr1),
    ]
    charts_stream = [
        _make_chart("b/s0", 6, audio_path=str(audio_path), audio_arr=arr0),
        _make_chart("b/s1", 4, audio_path=str(audio_path1), audio_arr=arr1),
    ]
    ram_cache_dir = tmp_path / "cache_ram"
    stream_cache_dir = tmp_path / "cache_stream"
    fake_usage = types.SimpleNamespace(free=50 * _GIB)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(ram_cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            charts_ram,
            ds_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=1,
        )

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(stream_cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(aux_pooled_stream, "STREAM_FLUSH_INTERVAL_BYTES", 1),
    ):
        aux_features.precompute_selection_aux(
            charts_stream,
            ds_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=2,
            progress_every_songs=1,
        )

    for c_ref, c_st in zip(charts_ram, charts_stream, strict=True):
        assert c_ref._ddcl_mert_pooled_cache is not None
        assert c_st._ddcl_mert_pooled_cache is not None
        assert isinstance(c_st._ddcl_mert_pooled_cache[1], np.memmap)
        assert not isinstance(c_ref._ddcl_mert_pooled_cache[1], np.memmap)
        np.testing.assert_array_equal(
            np.asarray(c_st._ddcl_mert_pooled_cache[1]),
            np.asarray(c_ref._ddcl_mert_pooled_cache[1]),
        )
        c_st._ddcl_mert_pooled_cache = None
    assert not list(stream_cache_dir.glob("*.tmp"))


def test_streaming_pooled_writer_edge_cases(tmp_path: pathlib.Path) -> None:
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    c0 = _make_chart("b/s0", 4)
    c1 = _make_chart("b/s1", 0)
    c2 = _make_chart("b/s2", 3)
    pre_arr = np.full((3, 2, 4), 2.5, dtype=np.float16)
    c2._ddcl_mert_pooled_cache = (2, pre_arr)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)

    stale_path = tmp_path / "k_edge.pooled.npy"
    np.save(stale_path, np.zeros((1, 2, 4), dtype=np.float16))
    stale_q8 = tmp_path / "k_edge.pooled_q8.npy"
    stale_sc = tmp_path / "k_edge.pooled_q8_scale.npy"
    stale_q8.write_bytes(b"stale-q8")
    stale_sc.write_bytes(b"stale-sc")

    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path,
            "unlink",
            wraps=pathlib.Path.unlink,
            autospec=True,
        ) as spy_unlink,
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_edge", [c0, c1, c2], ds_cfg, force_mmap_pooled=True
        ) as writer,
    ):
        writer.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        writer.write_chart(1, np.zeros((0, 2, 4), dtype=np.float16))
        assert writer.is_streaming is True
        assert writer.entered_stream is True
        assert writer.committed is False
        assert writer.finalize() is True
        assert writer.committed is True
        assert writer.is_streaming is False
        assert writer.finalize() is False
    # Atomic POSIX replace must NOT pre-unlink the existing stale file when replace succeeds,
    # and MUST unlink any stale q8 sidecars once the new .pooled.npy is committed.
    assert not any(
        call.args and call.args[0] == stale_path for call in spy_unlink.call_args_list
    )
    assert not stale_q8.exists()
    assert not stale_sc.exists()

    assert c0._ddcl_mert_pooled_cache is not None
    assert c1._ddcl_mert_pooled_cache is not None
    assert c2._ddcl_mert_pooled_cache is not None
    np.testing.assert_array_equal(
        np.asarray(c0._ddcl_mert_pooled_cache[1]),
        np.ones((4, 2, 4), dtype=np.float16),
    )
    assert c1._ddcl_mert_pooled_cache[1].shape == (0, 2, 4)
    np.testing.assert_array_equal(np.asarray(c2._ddcl_mert_pooled_cache[1]), pre_arr)
    for ch in (c0, c1, c2):
        ch._ddcl_mert_pooled_cache = None

    # Empty chart arriving FIRST with a placeholder tail shape must NOT lock _tail_shape.
    c_empty_first = _make_chart("b/ef", 0)
    c_real_second = _make_chart("b/rs", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path,
            "k_empty_first",
            [c_empty_first, c_real_second],
            ds_cfg,
            force_mmap_pooled=True,
        ) as w_ef,
    ):
        w_ef.write_chart(0, np.zeros((0, 99), dtype=np.float16))
        assert w_ef.is_streaming is False
        w_ef.write_chart(1, np.ones((4, 2, 4), dtype=np.float16))
        assert w_ef.is_streaming is True
        assert w_ef.finalize() is True
        assert w_ef.is_streaming is False
    assert c_empty_first._ddcl_mert_pooled_cache is not None
    assert c_empty_first._ddcl_mert_pooled_cache[1].shape == (0, 2, 4)
    assert c_real_second._ddcl_mert_pooled_cache is not None
    np.testing.assert_array_equal(
        np.asarray(c_real_second._ddcl_mert_pooled_cache[1]),
        np.ones((4, 2, 4), dtype=np.float16),
    )
    c_empty_first._ddcl_mert_pooled_cache = None
    c_real_second._ddcl_mert_pooled_cache = None


def test_streaming_pooled_writer_fallbacks_and_error_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    c_zero = _make_chart("b/z", 0)
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "k_zero", [c_zero], ds_cfg, force_mmap_pooled=True
    ) as w_zero:
        w_zero.write_chart(0, np.zeros((0, 2, 4), dtype=np.float16))
        assert w_zero.is_streaming is False
        assert w_zero.finalize() is False

    # 2D pooled array (len(tail_shape) < 2) cannot satisfy _load_pooled_bundle ndim>=3 -> RAM fallback.
    c_2d = _make_chart("b/2d", 4)
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "k_2d", [c_2d], ds_cfg, force_mmap_pooled=True
    ) as w_2d:
        w_2d.write_chart(0, np.ones((4, 8), dtype=np.float16))
        assert w_2d.is_streaming is False
        assert c_2d._ddcl_mert_pooled_cache is not None

    c_small = _make_chart("b/s", 4)
    with (
        mock.patch.dict(
            os.environ, {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: "0.00000001"}
        ),
        pytest.warns(UserWarning, match="STEPCOVNET_AUX_CACHE_MAX_GIB"),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_overmax", [c_small], ds_cfg, force_mmap_pooled=True
        ) as w_over,
    ):
        w_over.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_over.is_streaming is False

    c_lowdisk = _make_chart("b/ld", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            side_effect=OSError("statvfs failed"),
            autospec=True,
        ),
        pytest.warns(UserWarning, match="insufficient disk space or cache budget"),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_lowdisk", [c_lowdisk], ds_cfg, force_mmap_pooled=True
        ) as w_ld,
    ):
        w_ld.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_ld.is_streaming is False

    c_err = _make_chart("b/err", 4)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.tempfile,
            "NamedTemporaryFile",
            side_effect=OSError("tmpfile denied"),
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_tmp_err", [c_err], ds_cfg, force_mmap_pooled=True
        ) as w_te,
    ):
        w_te.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_te.is_streaming is False
        w_te._init_mode_locked((2, 4))
        w_te._close_fd(sync=False)
        assert w_te._fd is None

    # Double-checked lock race branch inside write_chart when _mode initializes mid-wait.
    c_race = _make_chart("b/race", 2)
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "k_race", [c_race], ds_cfg, force_mmap_pooled=False
    ) as w_race:

        class _RaceLock:
            def __enter__(self) -> None:
                w_race._mode = "ram"

            def __exit__(self, *_a: object) -> None:
                pass

        w_race._lock = _RaceLock()  # type: ignore[assignment]
        w_race.write_chart(0, np.ones((2, 2, 4), dtype=np.float16))
        assert w_race.is_streaming is False

    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.aux_pooled_io,
            "write_npy_header",
            side_effect=OSError("header write denied"),
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_open_err", [c_err], ds_cfg, force_mmap_pooled=True
        ) as w_oe,
    ):
        w_oe.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_oe.is_streaming is False

    c_z0 = _make_chart("b/z0", 4)
    c_z1 = _make_chart("b/z1", 0)
    c_z2 = _make_chart("b/z2", 0)
    c_z2._ddcl_mert_pooled_cache = (2, np.zeros((0, 2, 4), dtype=np.float16))
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path,
            "k_unwritten_zero",
            [c_z0, c_z1, c_z2],
            ds_cfg,
            force_mmap_pooled=True,
        ) as w_uz,
    ):
        w_uz.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_uz.finalize() is True
    for ch in (c_z0, c_z1, c_z2):
        ch._ddcl_mert_pooled_cache = None

    c_m0 = _make_chart("b/m0", 4)
    c_m1 = _make_chart("b/m1", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_mismatch", [c_m0, c_m1], ds_cfg, force_mmap_pooled=True
        ) as w_mm,
    ):
        w_mm.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        w_mm.write_chart(1, np.ones((4, 2, 8), dtype=np.float16))
        assert w_mm.finalize() is False

    # Row-count mismatch on write_chart (including 0 rows for non-empty chart) and
    # on pre-cached entry during finalize() must flag mismatch cleanly.
    c_r0 = _make_chart("b/r0", 4)
    c_r1 = _make_chart("b/r1", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_rowmismatch", [c_r0, c_r1], ds_cfg, force_mmap_pooled=True
        ) as w_rm,
    ):
        w_rm.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        w_rm.write_chart(1, np.zeros((0, 2, 4), dtype=np.float16))
        assert w_rm.finalize() is False

    c_pr0 = _make_chart("b/pr0", 4)
    c_pr1 = _make_chart("b/pr1", 4)
    c_pr1._ddcl_mert_pooled_cache = (2, np.ones((3, 2, 4), dtype=np.float16))
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_prerowmismatch", [c_pr0, c_pr1], ds_cfg, force_mmap_pooled=True
        ) as w_prm,
    ):
        w_prm.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_prm.finalize() is False

    c_pm0 = _make_chart("b/pm0", 4)
    c_pm1 = _make_chart("b/pm1", 4)
    c_pm1._ddcl_mert_pooled_cache = (2, np.ones((4, 2, 8), dtype=np.float16))
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_premismatch", [c_pm0, c_pm1], ds_cfg, force_mmap_pooled=True
        ) as w_pm,
    ):
        w_pm.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_pm.finalize() is False

    c_rep = _make_chart("b/rep", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path,
            "replace",
            side_effect=OSError("rename failed"),
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_reperr", [c_rep], ds_cfg, force_mmap_pooled=True
        ) as w_re,
    ):
        w_re.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_re.finalize() is False
    assert not list(tmp_path.glob("*.tmp"))

    # Stale replace retry succeeds after unlinking stale target (Windows-style fallback).
    stale_retry = tmp_path / "k_stale_retry.pooled.npy"
    np.save(stale_retry, np.zeros((1, 2, 4), dtype=np.float16))
    c_sr = _make_chart("b/sr", 4)
    orig_replace = pathlib.Path.replace
    calls = {"n": 0}

    def _flaky_replace(self_p: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("target locked")
        return orig_replace(self_p, target)

    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path, "replace", side_effect=_flaky_replace, autospec=True
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_stale_retry", [c_sr], ds_cfg, force_mmap_pooled=True
        ) as w_sr,
    ):
        w_sr.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_sr.finalize() is True
    assert calls["n"] == 2
    c_sr._ddcl_mert_pooled_cache = None

    # Stale replace failing both times refreshes dir-size tracker via measure_dir_bytes.
    stale_fail = tmp_path / "k_stale_fail.pooled.npy"
    np.save(stale_fail, np.zeros((1, 2, 4), dtype=np.float16))
    c_sf = _make_chart("b/sf", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path, "replace", side_effect=OSError("locked twice"), autospec=True
        ),
        mock.patch.object(
            aux_pooled_stream.disk_cache,
            "measure_dir_bytes",
            wraps=aux_pooled_stream.disk_cache.measure_dir_bytes,
            autospec=True,
        ) as spy_measure,
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_stale_fail", [c_sf], ds_cfg, force_mmap_pooled=True
        ) as w_sf,
    ):
        w_sf.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert w_sf.finalize() is False
    assert spy_measure.call_count == 1

    # When finalize() fails before commit inside precompute_selection_aux after
    # entering stream mode (real Path.replace OSError -> close() -> is_streaming=False,
    # entered_stream=True, committed=False), it must warn loudly and re-warm into RAM.
    fb_root = tmp_path / "fb_data"
    fb_song = fb_root / "b" / "s0"
    fb_song.mkdir(parents=True)
    fb_ogg = fb_song / "s0.ogg"
    fb_ogg.write_bytes(b"fake")
    fb_arr = np.ones((80, 8), dtype=np.float16)
    np.save(fb_song / "s0.mert.npy", fb_arr)
    fb_chart = _make_chart("b/s0", 5, audio_path=str(fb_ogg), audio_arr=fb_arr)
    fb_cfg = _make_ds_cfg(fb_root, radius=2)
    fb_cache = tmp_path / "fb_cache"
    orig_replace_fb = pathlib.Path.replace

    def _fail_pooled_replace(
        self_p: pathlib.Path, target: pathlib.Path
    ) -> pathlib.Path:
        if target.name.endswith(".pooled.npy"):
            raise OSError("rename denied")
        return orig_replace_fb(self_p, target)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(fb_cache),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            pathlib.Path,
            "replace",
            side_effect=_fail_pooled_replace,
            autospec=True,
        ),
        pytest.warns(RuntimeWarning, match="re-warmup"),
    ):
        aux_features.precompute_selection_aux(
            [fb_chart],
            fb_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=1,
        )
    assert fb_chart._ddcl_mert_pooled_cache is not None
    assert fb_chart._ddcl_mert_pooled_cache[1].shape == (5, 2, 8)
    fb_chart._ddcl_mert_pooled_cache = None

    # Case 1 (Linux unlink-on-attach-error): replace() succeeds, np.load(..., mmap_mode="r")
    # fails, and _load_pooled_bundle unlinks the file -> finalize() reconciles committed=False
    # so precompute_selection_aux re-warms with eff_workers>1 and save_cached_aux re-saves.
    att_root = tmp_path / "att_data"
    att_charts: list[chart_mod.SelectionChart] = []
    for idx in range(2):
        s_dir = att_root / "b" / f"s{idx}"
        s_dir.mkdir(parents=True)
        ogg = s_dir / f"s{idx}.ogg"
        ogg.write_bytes(b"fake")
        arr = np.full((80, 8), float(idx + 1), dtype=np.float16)
        np.save(s_dir / f"s{idx}.mert.npy", arr)
        att_charts.append(
            _make_chart(f"b/s{idx}", 4, audio_path=str(ogg), audio_arr=arr)
        )
    att_cfg = _make_ds_cfg(att_root, radius=2)
    att_cache = tmp_path / "att_cache"
    orig_np_load = np.load
    mmap_fail_budget = {"left": 1}

    def _fail_pooled_mmap_load(file: object, *args: object, **kwargs: object) -> object:
        if (
            str(file).endswith(".pooled.npy")
            and kwargs.get("mmap_mode") == "r"
            and mmap_fail_budget["left"] > 0
        ):
            mmap_fail_budget["left"] -= 1
            raise OSError("mmap attach denied")
        return orig_np_load(file, *args, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(att_cache),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_disk_cache.np,
            "load",
            side_effect=_fail_pooled_mmap_load,
            autospec=True,
        ),
        mock.patch.object(
            aux_disk_cache,
            "save_cached_aux",
            wraps=aux_disk_cache.save_cached_aux,
            autospec=True,
        ) as spy_save_aux,
        pytest.warns(RuntimeWarning, match="re-warmup"),
    ):
        aux_features.precompute_selection_aux(
            att_charts,
            att_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=2,
        )
    assert spy_save_aux.call_count == 1
    assert spy_save_aux.call_args.kwargs["need_pooled"] is True
    assert list(att_cache.glob("*.pooled.npy"))
    for ch in att_charts:
        assert ch._ddcl_mert_pooled_cache is not None
        assert ch._ddcl_mert_pooled_cache[1].shape == (4, 2, 8)
        ch._ddcl_mert_pooled_cache = None

    # Case 2 (locked file survives failed attach): when unlink also raises OSError,
    # .pooled.npy remains committed on disk -> finalize() keeps committed=True,
    # emits distinct warning, re-warms into RAM, and skips overwriting via save_cached_aux.
    locked_cache = tmp_path / "locked_cache"
    mmap_fail_budget["left"] = 10
    orig_unlink = pathlib.Path.unlink

    def _deny_pooled_unlink(self_p: pathlib.Path, missing_ok: bool = False) -> None:
        if self_p.name.endswith(".pooled.npy"):
            raise OSError("file locked")
        orig_unlink(self_p, missing_ok=missing_ok)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(locked_cache),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_disk_cache.np,
            "load",
            side_effect=_fail_pooled_mmap_load,
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path,
            "unlink",
            side_effect=_deny_pooled_unlink,
            autospec=True,
        ),
        mock.patch.object(
            aux_disk_cache,
            "save_cached_aux",
            wraps=aux_disk_cache.save_cached_aux,
            autospec=True,
        ) as spy_save_locked,
        pytest.warns(RuntimeWarning, match="committed .pooled.npy to disk"),
    ):
        aux_features.precompute_selection_aux(
            att_charts,
            att_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=2,
        )
    assert spy_save_locked.call_count == 1
    assert spy_save_locked.call_args.kwargs["need_pooled"] is False
    assert list(locked_cache.glob("*.pooled.npy"))
    for ch in att_charts:
        assert ch._ddcl_mert_pooled_cache is not None
        assert ch._ddcl_mert_pooled_cache[1].shape == (4, 2, 8)
        ch._ddcl_mert_pooled_cache = None


def test_copy_from_pooled_npy_and_read_chart_edge_branches(
    tmp_path: pathlib.Path,
) -> None:
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    src_data = np.arange(4 * 2 * 4, dtype=np.float16).reshape(4, 2, 4)
    src_path = tmp_path / "src_edge.pooled.npy"
    np.save(src_path, src_data)
    src_offsets = np.asarray([0, 4, 4], dtype=np.int64)

    # 1) read_chart on a written 0-row chart returns an empty array without pread.
    c0 = _make_chart("b/e0", 4)
    c1 = _make_chart("b/e1", 0)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_zero_read", [c0, c1], ds_cfg, force_mmap_pooled=True
        ) as w_zr,
    ):
        assert w_zr.copy_from_pooled_npy(src_path, [(0, 0), (1, 1)], src_offsets)
        empty_out = w_zr.read_chart(1)
        assert empty_out is not None
        assert empty_out.shape == (0, 2, 4)

        # Out-of-bounds and row-count-mismatched pairs flag _shape_mismatch.
        assert (
            w_zr.copy_from_pooled_npy(src_path, [(99, 0), (0, 1)], src_offsets) is True
        )
        assert w_zr.finalize() is False

    # 2) Corrupt/missing source layout returns False.
    c_bad = _make_chart("b/bad", 4)
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "k_bad_layout", [c_bad], ds_cfg, force_mmap_pooled=True
    ) as w_bad:
        assert (
            w_bad.copy_from_pooled_npy(tmp_path / "missing.npy", [(0, 0)], src_offsets)
            is False
        )

    # 3) Double-checked lock race inside copy_from_pooled_npy.
    c_race = _make_chart("b/cr", 4)
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "k_copy_race", [c_race], ds_cfg, force_mmap_pooled=False
    ) as w_cr:

        class _CopyRaceLock:
            def __enter__(self) -> None:
                w_cr._mode = "ram"

            def __exit__(self, *_a: object) -> None:
                pass

        w_cr._lock = _CopyRaceLock()  # type: ignore[assignment]
        assert w_cr.copy_from_pooled_npy(src_path, [(0, 0)], src_offsets) is False

    # 4) os.open failure on source file returns False cleanly.
    real_open = os.open

    def _deny_src_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
    ) -> int:
        if os.fspath(path) == str(src_path):
            raise OSError("open src denied")
        return real_open(path, flags, mode)

    c_oe = _make_chart("b/oe", 4)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.os, "open", side_effect=_deny_src_open, autospec=True
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_open_src_err", [c_oe], ds_cfg, force_mmap_pooled=True
        ) as w_oe,
    ):
        assert w_oe.copy_from_pooled_npy(src_path, [(0, 0)], src_offsets) is False

    # 5) Zero-target pair with on_chart_slice callback invokes callback with empty array.
    got_empty: list[tuple[int, tuple[int, ...]]] = []

    def _rec_empty(idx: int, arr: np.ndarray) -> None:
        got_empty.append((idx, arr.shape))

    c_z0 = _make_chart("b/z_only0", 4)
    c_z1 = _make_chart("b/z_only1", 0)
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_z_cb", [c_z0, c_z1], ds_cfg, force_mmap_pooled=True
        ) as w_zcb,
    ):
        assert (
            w_zcb.copy_from_pooled_npy(
                src_path, [(1, 1)], src_offsets, on_chart_slice=_rec_empty
            )
            is True
        )
        assert got_empty == [(1, (0, 2, 4))]
        assert w_zcb.has_chart(1) is True
