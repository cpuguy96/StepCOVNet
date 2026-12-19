from __future__ import annotations

import os
import pathlib
from unittest import mock

import numpy as np

from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_disk_cache
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _make_chart(n_steps: int = 8) -> chart_mod.SelectionChart:
    pooled = np.full((n_steps, 2, 4), 1.5, dtype=np.float16)
    ch = chart_mod.SelectionChart(
        song_key="b/s0",
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=np.linspace(0.0, 2.0, n_steps, dtype=np.float32),
        beats=np.linspace(0.0, 4.0, n_steps, dtype=np.float32),
        arrow_codes=np.arange(n_steps, dtype=np.int64) % 4,
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )
    ch._ddcl_mert_pooled_cache = (2, pooled)
    return ch


def test_should_mmap_pooled_keeps_large_bundle_in_ram_with_headroom(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "bundle.pooled.npy"
    target.write_bytes(b"x")
    bundle_size = 13 * _GIB
    fake_stat = mock.Mock(st_size=bundle_size)
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=47 * _GIB
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is False
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=20 * _GIB
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=6 * _GIB
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is True


def test_save_cached_aux_skips_mmap_reload_when_ram_headroom_suffices(
    tmp_path: pathlib.Path,
) -> None:
    ch = _make_chart(8)
    orig_arr = ch._ddcl_mert_pooled_cache[1]  # type: ignore[index]
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    fake_usage = mock.Mock(free=50 * _GIB)
    with (
        mock.patch.object(aux_disk_cache.shutil, "disk_usage", return_value=fake_usage),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=20 * _GIB
        ),
        mock.patch.object(
            aux_disk_cache,
            "_load_pooled_bundle",
            wraps=aux_disk_cache._load_pooled_bundle,
        ) as spy_reload,
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "k1",
            [ch],
            ds_cfg,
            motif_k=0,
            need_pooled=True,
        )
    assert pooled_saved is True
    assert spy_reload.call_count == 0
    assert ch._ddcl_mert_pooled_cache is not None
    assert ch._ddcl_mert_pooled_cache[1] is orig_arr
    assert not isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)


def test_save_cached_aux_evicts_to_mmap_when_ram_headroom_is_low(
    tmp_path: pathlib.Path,
) -> None:
    ch = _make_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    fake_usage = mock.Mock(free=50 * _GIB)
    with (
        mock.patch.object(aux_disk_cache.shutil, "disk_usage", return_value=fake_usage),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=2 * _GIB
        ),
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "k2",
            [ch],
            ds_cfg,
            motif_k=0,
            need_pooled=True,
        )
    assert pooled_saved is True
    assert ch._ddcl_mert_pooled_cache is not None
    assert isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)
    ch._ddcl_mert_pooled_cache = None


def test_should_mmap_pooled_respects_env_overrides(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "bundle.pooled.npy"
    target.write_bytes(b"x")
    fake_stat = mock.Mock(st_size=13 * _GIB)
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=47 * _GIB
        ),
        mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "1"}),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is True
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=6 * _GIB
        ),
        mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=40 * _GIB
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "30"},
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=40 * _GIB
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "not-a-number"},
        ),
    ):
        import pytest

        with pytest.warns(UserWarning, match="Ignoring invalid"):
            assert aux_disk_cache._should_mmap_pooled(target) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=40 * _GIB
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "-5"},
        ),
    ):
        import pytest

        with pytest.warns(UserWarning, match="Ignoring invalid"):
            assert aux_disk_cache._should_mmap_pooled(target) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=40 * _GIB
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.POOLED_MMAP_ENV_VAR: "maybe"},
        ),
    ):
        import pytest

        with pytest.warns(UserWarning, match="Ignoring unrecognized"):
            assert aux_disk_cache._should_mmap_pooled(target) is False


def test_load_pooled_bundle_drops_page_cache_only_for_ram_load(
    tmp_path: pathlib.Path,
) -> None:
    ch = _make_chart(8)
    pooled_arr = ch._ddcl_mert_pooled_cache[1]  # type: ignore[index]
    pooled_path = tmp_path / "k3.pooled.npy"
    np.save(pooled_path, pooled_arr)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    with (
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=47 * _GIB
        ),
        mock.patch.object(
            aux_disk_cache, "_advise_dontneed", return_value=True
        ) as spy_advise,
    ):
        ok = aux_disk_cache._load_pooled_bundle(pooled_path, [ch], ds_cfg)
    assert ok is True
    assert spy_advise.call_count == 1
    assert ch._ddcl_mert_pooled_cache is not None
    assert not isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)

    with mock.patch.object(
        aux_disk_cache, "_advise_dontneed", return_value=True
    ) as spy_advise_mmap:
        ok_mmap = aux_disk_cache._load_pooled_bundle(
            pooled_path, [ch], ds_cfg, force_mmap=True
        )
    assert ok_mmap is True
    assert spy_advise_mmap.call_count == 0
    assert ch._ddcl_mert_pooled_cache is not None
    assert isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)
    ch._ddcl_mert_pooled_cache = None


def test_save_cached_aux_drops_page_cache_when_staying_in_ram(
    tmp_path: pathlib.Path,
) -> None:
    ch = _make_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    fake_usage = mock.Mock(free=50 * _GIB)
    with (
        mock.patch.object(aux_disk_cache.shutil, "disk_usage", return_value=fake_usage),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=32 * _GIB
        ),
        mock.patch.object(
            aux_disk_cache, "_advise_dontneed", return_value=True
        ) as spy_advise,
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "k4",
            [ch],
            ds_cfg,
            motif_k=0,
            need_pooled=True,
        )
    assert pooled_saved is True
    assert spy_advise.call_count == 1
    assert ch._ddcl_mert_pooled_cache is not None
    assert not isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)


def test_save_cached_aux_casts_to_expected_dtype_and_overwrites_stale_pooled(
    tmp_path: pathlib.Path,
) -> None:
    ch = _make_chart(8)
    # In-memory array is float32, config expects float16.
    ch._ddcl_mert_pooled_cache = (2, np.full((8, 2, 4), 2.0, dtype=np.float32))
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    pooled_path = tmp_path / "k5.pooled.npy"
    # Write a stale mismatched-dtype file first; save_cached_aux must overwrite it.
    np.save(pooled_path, np.zeros((8, 2, 4), dtype=np.float32))
    fake_usage = mock.Mock(free=50 * _GIB)
    with (
        mock.patch.object(aux_disk_cache.shutil, "disk_usage", return_value=fake_usage),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=32 * _GIB
        ),
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "k5",
            [ch],
            ds_cfg,
            motif_k=0,
            need_pooled=True,
        )
    assert pooled_saved is True
    saved = np.load(pooled_path, allow_pickle=False)
    assert saved.dtype == np.float16
    assert saved.shape == (8, 2, 4)

    # _load_pooled_bundle unlinks stale shape-mismatched files.
    np.save(pooled_path, np.zeros((3, 2, 4), dtype=np.float16))
    assert aux_disk_cache._load_pooled_bundle(pooled_path, [ch], ds_cfg) is False
    assert not pooled_path.exists()
