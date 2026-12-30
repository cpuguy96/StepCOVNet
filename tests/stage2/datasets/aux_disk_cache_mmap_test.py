from __future__ import annotations

import os
import pathlib
import sys
import threading
import types
from unittest import mock

import numpy as np
import pytest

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
    fake_stat = types.SimpleNamespace(st_size=bundle_size)
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=47 * _GIB,
            autospec=True,
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is False
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=20 * _GIB,
            autospec=True,
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=6 * _GIB, autospec=True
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
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=20 * _GIB,
            autospec=True,
        ),
        mock.patch.object(
            aux_disk_cache,
            "_load_pooled_bundle",
            wraps=aux_disk_cache._load_pooled_bundle,
            autospec=True,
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
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_disk_cache, "_available_ram_bytes", return_value=2 * _GIB, autospec=True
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
    fake_stat = types.SimpleNamespace(st_size=13 * _GIB)
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "1"}):
        assert aux_disk_cache._should_mmap_pooled(target) is True
        assert aux_disk_cache._should_mmap_pooled(target, already_in_ram=True) is True
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}):
        assert aux_disk_cache._should_mmap_pooled(target) is False
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=40 * _GIB,
            autospec=True,
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "30"},
        ),
    ):
        assert aux_disk_cache._should_mmap_pooled(target) is True
    with (
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=40 * _GIB,
            autospec=True,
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
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=40 * _GIB,
            autospec=True,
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
        mock.patch.object(pathlib.Path, "stat", return_value=fake_stat, autospec=True),
        mock.patch.object(
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=40 * _GIB,
            autospec=True,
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
            aux_disk_cache,
            "_available_ram_bytes",
            return_value=47 * _GIB,
            autospec=True,
        ),
        mock.patch.object(
            aux_disk_cache, "_advise_dontneed", return_value=True, autospec=True
        ) as spy_advise,
    ):
        ok = aux_disk_cache._load_pooled_bundle(pooled_path, [ch], ds_cfg)
    assert ok is True
    assert spy_advise.call_count == 1
    assert ch._ddcl_mert_pooled_cache is not None
    assert not isinstance(ch._ddcl_mert_pooled_cache[1], np.memmap)

    with mock.patch.object(
        aux_disk_cache, "_advise_dontneed", return_value=True, autospec=True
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
    with (
        mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "0"}
        ),
        mock.patch.object(
            aux_disk_cache, "_advise_dontneed", return_value=True, autospec=True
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


def test_force_mmap_pooled_forces_mmap_even_with_ample_ram_and_respects_env_disable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR, raising=False)
    ch = _make_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "0"}
        ),
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "tpu_force_mmap",
            [ch],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
            force_mmap_pooled=True,
        )
        assert pooled_saved is True
        assert ch._ddcl_mert_pooled_cache is not None
        assert isinstance(ch._ddcl_mert_pooled_cache[1].base, np.memmap)

        ch._ddcl_mert_pooled_cache = None
        core_hit, pooled_hit = aux_disk_cache.try_load_cached_aux(
            tmp_path,
            "tpu_force_mmap",
            [ch],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
            force_mmap_pooled=True,
        )
        assert core_hit is True and pooled_hit is True
        assert ch._ddcl_mert_pooled_cache is not None
        assert isinstance(ch._ddcl_mert_pooled_cache[1].base, np.memmap)

        # Explicit STEPCOVNET_POOLED_MMAP=0 override still wins over force_mmap_pooled.
        ch._ddcl_mert_pooled_cache = None
        with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}):
            _, pooled_hit_ram = aux_disk_cache.try_load_cached_aux(
                tmp_path,
                "tpu_force_mmap",
                [ch],
                ds_cfg,
                motif_k=4,
                need_pooled=True,
                force_mmap_pooled=True,
            )
        assert pooled_hit_ram is True
        assert ch._ddcl_mert_pooled_cache is not None
        assert not isinstance(ch._ddcl_mert_pooled_cache[1].base, np.memmap)


def test_mmap_page_cache_prewarm_policy_and_background_reader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR, raising=False)
    target = tmp_path / "warm.pooled.npy"
    target.write_bytes(b"\x00" * 4096)

    # Large file with >= 8 GiB headroom enables background sequential prewarm.
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=13 * _GIB, avail_bytes=42 * _GIB
        )
        is True
    )
    # Tight RAM (< 8 GiB headroom) skips prewarm so it never thrashes small hosts,
    # while explicit post-Ep1 min_headroom_bytes (2 GiB) allows steady-state rewarm.
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=13 * _GIB, avail_bytes=16 * _GIB
        )
        is False
    )
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=26 * _GIB,
            avail_bytes=31 * _GIB,
            min_headroom_bytes=aux_disk_cache.POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES,
        )
        is True
    )
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=26 * _GIB,
            avail_bytes=27 * _GIB,
            min_headroom_bytes=aux_disk_cache.POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES,
        )
        is False
    )
    # Small files (< 2 GiB) skip background thread by default.
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=4096, avail_bytes=42 * _GIB
        )
        is False
    )
    # Unrecognized env value warns and falls back to headroom heuristic.
    with (
        mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "maybe"}
        ),
        pytest.warns(UserWarning, match=aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR),
    ):
        assert (
            aux_disk_cache._should_prewarm_mmap_page_cache(
                size_bytes=4096, avail_bytes=42 * _GIB
            )
            is False
        )
    # Explicit env override forces or disables prewarm.
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "0"}):
        assert (
            aux_disk_cache._should_prewarm_mmap_page_cache(
                size_bytes=13 * _GIB, avail_bytes=42 * _GIB
            )
            is False
        )
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}):
        thread = aux_disk_cache._spawn_mmap_page_cache_prewarm(
            target, size_bytes=4096, avail_bytes=42 * _GIB
        )
        assert thread is not None
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    # Integration: invalid/stale .pooled.npy returns False, unlinks cleanly,
    # and never launches a background prewarm thread.
    ch = _make_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    stale = tmp_path / "stale.pooled.npy"
    np.save(stale, np.zeros((3, 2, 4), dtype=np.float16))
    with (
        mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}),
        mock.patch.object(
            aux_disk_cache.threading,
            "Thread",
            wraps=aux_disk_cache.threading.Thread,
            autospec=True,
        ) as spy_thread,
    ):
        assert (
            aux_disk_cache._load_pooled_bundle(stale, [ch], ds_cfg, force_mmap=True)
            is False
        )
        assert not stale.exists()
        assert spy_thread.call_count == 0

    # Integration: save_cached_aux(..., force_mmap_pooled=True) reloads via mmap
    # with allow_prewarm=False (no redundant re-read right after streaming write).
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "0",
                aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_disk_cache.threading,
            "Thread",
            wraps=aux_disk_cache.threading.Thread,
            autospec=True,
        ) as spy_save_thread,
    ):
        _, saved = aux_disk_cache.save_cached_aux(
            tmp_path,
            "fresh_write",
            [_make_chart(8)],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
            force_mmap_pooled=True,
        )
        assert saved is True
        assert spy_save_thread.call_count == 0


def test_aux_disk_cache_and_core_remaining_branches(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import shutil

    from stepcovnet.stage2.datasets import aux_disk_cache_core as core

    # _available_ram_bytes fallback when /proc/meminfo fails and sysconf fails or returns 0.
    with (
        mock.patch.object(
            pathlib.Path, "open", side_effect=OSError("no meminfo"), autospec=True
        ),
        mock.patch.object(
            aux_disk_cache.os,
            "sysconf",
            side_effect=OSError("no sysconf"),
            autospec=True,
        ),
    ):
        assert aux_disk_cache._available_ram_bytes() is None
    with (
        mock.patch.object(
            pathlib.Path, "open", return_value=io.StringIO("Other: 1\n"), autospec=True
        ),
        mock.patch.object(
            aux_disk_cache.os, "sysconf", return_value=1024, autospec=True
        ),
    ):
        assert aux_disk_cache._available_ram_bytes() == 1024 * 1024

    # _advise_dontneed missing posix_fadvise & OSError path.
    with mock.patch.object(aux_disk_cache.os, "posix_fadvise", None, create=True):
        assert aux_disk_cache._advise_dontneed(tmp_path / "missing") is False
    assert aux_disk_cache._advise_dontneed(tmp_path / "missing") is False

    # _should_prewarm_mmap_page_cache empty/unknown avail_bytes.
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR, raising=False)
    assert (
        aux_disk_cache._should_prewarm_mmap_page_cache(
            size_bytes=4 * _GIB, avail_bytes=None
        )
        is False
    )

    # _should_mmap_pooled stat OSError and avail=None.
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    assert aux_disk_cache._should_mmap_pooled(tmp_path / "missing.npy") is False
    dummy = tmp_path / "dummy.npy"
    dummy.write_bytes(b"x")
    with (
        mock.patch.object(
            pathlib.Path,
            "stat",
            return_value=types.SimpleNamespace(st_mode=0o100644, st_size=4 * _GIB),
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path, "open", side_effect=OSError("no proc"), autospec=True
        ),
        mock.patch.object(aux_disk_cache.os, "sysconf", return_value=0, autospec=True),
    ):
        assert aux_disk_cache._should_mmap_pooled(dummy) is True
        assert aux_disk_cache._should_mmap_pooled(dummy, already_in_ram=True) is False

    # resolve_cache_dir when os.access returns False.
    cache_d = tmp_path / "ro_cache"
    cache_d.mkdir()
    with (
        mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_d)}),
        mock.patch.object(
            aux_disk_cache.os, "access", return_value=False, autospec=True
        ),
    ):
        assert aux_disk_cache.resolve_cache_dir() is None

    # _pooled_file_matches v1.0, v3.0 fallback, and corrupt file.
    v1_p = tmp_path / "v1.npy"
    np.save(v1_p, np.zeros((4, 2), dtype=np.float16))
    assert (
        aux_disk_cache._pooled_file_matches(
            v1_p, expected_shape=(4, 2), expected_dtype=np.dtype(np.float16)
        )
        is True
    )
    bad_p = tmp_path / "bad.npy"
    bad_p.write_bytes(b"not-a-npy-file")
    assert (
        aux_disk_cache._pooled_file_matches(
            bad_p, expected_shape=(4, 2), expected_dtype=np.dtype(np.float16)
        )
        is False
    )
    with mock.patch.object(
        aux_disk_cache.np_format, "read_magic", return_value=(3, 0), autospec=True
    ):
        assert (
            aux_disk_cache._pooled_file_matches(
                v1_p, expected_shape=(4, 2), expected_dtype=np.dtype(np.float16)
            )
            is True
        )

    # _load_pooled_bundle missing file, stat OSError, corrupt file, wrong shape/dtype,
    # and large-file malloc_trim/logging branch.
    ch = _make_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    assert (
        aux_disk_cache._load_pooled_bundle(tmp_path / "nope.npy", [ch], ds_cfg) is False
    )
    corrupt_p = tmp_path / "corrupt.pooled.npy"
    corrupt_p.write_bytes(b"bad")
    assert aux_disk_cache._load_pooled_bundle(corrupt_p, [ch], ds_cfg) is False
    assert not corrupt_p.exists()

    good_p = tmp_path / "good.pooled.npy"
    np.save(good_p, np.zeros((8, 2, 4), dtype=np.float16))
    orig_open = pathlib.Path.open
    with (
        mock.patch.object(
            pathlib.Path,
            "stat",
            return_value=types.SimpleNamespace(st_mode=0o100644, st_size=3 * _GIB),
            autospec=True,
        ),
        mock.patch.object(
            pathlib.Path,
            "open",
            side_effect=lambda self, *a, **kw: (
                io.StringIO("MemAvailable: 31457280 kB\n")
                if str(self) == "/proc/meminfo"
                else orig_open(self, *a, **kw)
            ),
            autospec=True,
        ),
    ):
        assert aux_disk_cache._load_pooled_bundle(good_p, [ch], ds_cfg) is True

    # save_cached_aux with missing disk_usage OSError, write OSError, and empty/mismatched parts.
    with mock.patch.object(
        shutil, "disk_usage", side_effect=OSError("no df"), autospec=True
    ):
        _, saved = aux_disk_cache.save_cached_aux(
            tmp_path, "df_err", [ch], ds_cfg, motif_k=0, need_pooled=True
        )
        assert saved is False
    with (
        mock.patch.object(
            shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(free=50 * _GIB),
            autospec=True,
        ),
        mock.patch("os.replace", side_effect=OSError("full"), autospec=True),
    ):
        _, saved2 = aux_disk_cache.save_cached_aux(
            tmp_path, "wr_err", [ch], ds_cfg, motif_k=0, need_pooled=True
        )
        assert saved2 is False

    # Core module direct edge cases.
    assert (
        core._resolve_mert_sidecar_path(
            "", features_dir="", data_root="", suffix=".mert.npy", mirror_root=""
        )
        == ""
    )
    assert core._resolve_mert_sidecar_path(
        str(tmp_path / "b" / "s" / "s.ogg"),
        features_dir="",
        data_root="",
        suffix=".mert.npy",
        mirror_root=str(tmp_path / "mirror"),
    ).endswith(".mert.npy")
    with mock.patch.object(
        pathlib.Path, "relative_to", side_effect=ValueError("no rel"), autospec=True
    ):
        assert core._resolve_mert_sidecar_path(
            str(tmp_path / "b" / "s" / "s.ogg"),
            features_dir="",
            data_root=str(tmp_path),
            suffix=".mert.npy",
            mirror_root=str(tmp_path / "mirror"),
        ).endswith(".mert.npy")
    assert core._resolve_chart_data_root("x.ogg", ds_cfg, []) == ds_cfg.data_root
    ds_extra = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root=str(tmp_path / "a"),
        extra_sources=(("i.json", str(tmp_path / "b")),),
        audio_feature_type="mert",
    )
    roots = core._candidate_source_roots(ds_extra)
    assert core._resolve_chart_data_root(
        str(tmp_path / "b" / "s.ogg"), ds_extra, roots
    ) == str(tmp_path / "b")
    assert core._resolve_chart_data_root(
        str(tmp_path / "other" / "s.ogg"), ds_extra, roots
    ) == str(tmp_path / "a")

    # build_cache_key edge cases: empty charts, no audio caches, missing files on disk, dup songs.
    assert core.build_cache_key([], ds_cfg, motif_k=0) is None
    ds_no_cache = config.SelectionDatasetConfig(
        training_index_path="unused.json", audio_feature_type="none"
    )
    assert core.build_cache_key([ch], ds_no_cache, motif_k=0) is None
    ch_missing = chart_mod.SelectionChart(
        song_key="b/missing",
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=ch.times_sec,
        beats=ch.beats,
        arrow_codes=ch.arrow_codes,
        delta_beat_prev=ch.delta_beat_prev,
        delta_beat_next=ch.delta_beat_next,
        beat_phase=ch.beat_phase,
        hold_states=ch.hold_states,
        audio_path=str(tmp_path / "does_not_exist.ogg"),
    )
    assert core.build_cache_key([ch_missing], ds_cfg, motif_k=0) is None
    # Duplicate song entry + mirror_root hit + secondary_mert_file_suffix hit.
    mirror_dir = tmp_path / "mir"
    mir_mert = mirror_dir / tmp_path.name / "b" / "s" / "s.mert.npy"
    mir_mert.parent.mkdir(parents=True)
    np.save(mir_mert, np.zeros((4, 2), dtype=np.float16))
    s_aud = tmp_path / "b" / "s" / "s.ogg"
    s_aud.parent.mkdir(parents=True)
    s_aud.write_bytes(b"x")
    s_mert = tmp_path / "b" / "s" / "s.mert.npy"
    np.save(s_mert, np.zeros((4, 2), dtype=np.float16))
    s_muq = tmp_path / "b" / "s" / "s.muq.npy"
    np.save(s_muq, np.zeros((4, 2), dtype=np.float16))
    assert core._resolve_mert_sidecar_path(
        str(s_aud),
        features_dir="",
        data_root=str(tmp_path),
        suffix=".mert.npy",
        mirror_root=str(mirror_dir),
    ) == str(mir_mert)
    ch_s = chart_mod.SelectionChart(
        song_key="b/s",
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=ch.times_sec,
        beats=ch.beats,
        arrow_codes=ch.arrow_codes,
        delta_beat_prev=ch.delta_beat_prev,
        delta_beat_next=ch.delta_beat_next,
        beat_phase=ch.beat_phase,
        hold_states=ch.hold_states,
        audio_path=str(s_aud),
    )
    ds_dual = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root=str(tmp_path),
        audio_feature_type="mert",
        secondary_mert_file_suffix=".muq.npy",
    )
    assert core.build_cache_key([ch_s, ch_s], ds_dual, motif_k=0) is not None
    # Core missing-coverage edge cases: short audio path, empty extra_sources,
    # missing secondary sidecar, motif-only load, cand_idx=None save.
    from stepcovnet.stage2 import motif as _motif

    assert (
        core._resolve_mert_sidecar_path(
            "a.ogg", features_dir="", data_root="", suffix=".mert.npy", mirror_root=""
        )
        == "a.mert.npy"
    )
    ds_empty_roots = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="",
        extra_sources=(),
        audio_feature_type="mert",
    )
    assert core._candidate_source_roots(ds_empty_roots) == []
    assert core._resolve_chart_data_root("", ds_empty_roots, []) == ""
    assert core._resolve_chart_data_root("", ds_extra, roots) == ds_extra.data_root
    ds_dual_miss = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root=str(tmp_path),
        audio_feature_type="mert",
        secondary_mert_file_suffix=".missing.npy",
    )
    assert core.build_cache_key([ch_s], ds_dual_miss, motif_k=0) is not None
    ds_motif_only = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type="mert",
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_motif_input=True,
        motif_version=1,
        motif_top_k=1,
    )
    motif_only_p = tmp_path / "motif_only.npz"
    np.savez(
        motif_only_p,
        cache_key=np.asarray("k"),
        radius=np.asarray(ds_motif_only.audio_radius, dtype=np.int64),
        step_counts=np.asarray([ch.n_steps], dtype=np.int64),
        motif_match_idx=np.zeros((ch.n_steps,), dtype=np.int64),
        motif_match_sim=np.zeros((ch.n_steps,), dtype=np.float32),
        motif_match_beat_lag=np.zeros((ch.n_steps,), dtype=np.float32),
    )
    assert (
        core._load_core_bundle(motif_only_p, "k", [ch], ds_motif_only, motif_k=1)
        is True
    )
    ch_no_cand = _make_chart(8)
    ds_mk2 = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type="mert",
        use_motif_input=True,
        motif_version=2,
        motif_top_k=2,
    )
    ch_no_cand._motif_index_cache = (
        core._motif_cache_key(ds_mk2, 2),
        _motif.CausalMotifIndex(
            match_idx=np.zeros((8,), dtype=np.int64),
            match_sim=np.zeros((8,), dtype=np.float32),
            match_beat_lag=np.zeros((8,), dtype=np.float32),
        ),
    )
    assert (
        core._save_core_bundle(
            tmp_path / "no_cand.npz",
            "k",
            [ch_no_cand],
            ds_mk2,
            motif_k=2,
            step_counts=np.asarray([8], dtype=np.int64),
        )
        is False
    )
    # Extra aux_disk_cache branches: empty MemAvailable, sysconf<=0, whitespace env vars,
    # v2.0 header check, stat OSError in _load_pooled_bundle, missing pooled parts,
    # empty tail shapes, up-to-date file, 0-step chart write, and reload returns False.
    with (
        mock.patch.object(
            pathlib.Path,
            "open",
            return_value=io.StringIO("MemAvailable:\n"),
            autospec=True,
        ),
        mock.patch.object(aux_disk_cache.os, "sysconf", return_value=0, autospec=True),
    ):
        assert aux_disk_cache._available_ram_bytes() is None
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR: "  ",
                aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "  ",
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "  ",
            },
        ),
    ):
        assert (
            aux_disk_cache._pooled_ram_headroom_bytes()
            == aux_disk_cache._POOLED_RAM_HEADROOM_BYTES
        )
        assert (
            aux_disk_cache._should_prewarm_mmap_page_cache(
                size_bytes=10, avail_bytes=10
            )
            is False
        )
        assert aux_disk_cache._should_mmap_pooled(tmp_path / "missing.npy") is False
    v2_p = tmp_path / "v2.npy"
    with v2_p.open("wb") as fh:
        aux_disk_cache.np_format.write_array_header_2_0(
            fh,
            {
                "descr": aux_disk_cache.np_format.dtype_to_descr(np.dtype(np.float16)),
                "fortran_order": False,
                "shape": (4, 2),
            },
        )
    assert (
        aux_disk_cache._pooled_file_matches(
            v2_p, expected_shape=(4, 2), expected_dtype=np.dtype(np.float16)
        )
        is True
    )
    # stat OSError in _load_pooled_bundle
    good_p2 = tmp_path / "good2.pooled.npy"
    np.save(good_p2, np.zeros((8, 2, 4), dtype=np.float16))
    orig_stat = pathlib.Path.stat

    def _stat_raise_on_good2(self: pathlib.Path, *a: object, **kw: object):
        if self == good_p2 and sys._getframe(1).f_code.co_name == "_load_pooled_bundle":
            raise OSError("stat fail")
        return orig_stat(self, *a, **kw)

    with mock.patch.object(pathlib.Path, "stat", _stat_raise_on_good2):
        assert aux_disk_cache._load_pooled_bundle(good_p2, [ch], ds_cfg) is True
    # _load_pooled_bundle with non-memmap bad array (mm is None)
    bad_shape_p = tmp_path / "bad_shape.pooled.npy"
    np.save(bad_shape_p, np.zeros((2, 2, 4), dtype=np.float16))
    with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}):
        assert aux_disk_cache._load_pooled_bundle(bad_shape_p, [ch], ds_cfg) is False
    # save_cached_aux: missing pooled cache, empty tail_shapes, already-up-to-date file, 0-step chart.
    ch_no_pool = _make_chart(8)
    ch_no_pool._ddcl_mert_pooled_cache = None
    assert (
        aux_disk_cache.save_cached_aux(
            tmp_path, "np", [ch_no_pool], ds_cfg, motif_k=0, need_pooled=True
        )[1]
        is False
    )
    ch_zero = _make_chart(0)
    assert (
        aux_disk_cache.save_cached_aux(
            tmp_path, "zero", [ch_zero], ds_cfg, motif_k=0, need_pooled=True
        )[1]
        is False
    )
    # Already up-to-date pooled file skips rewrite.
    uptodate_p = tmp_path / "uptodate.pooled.npy"
    np.save(uptodate_p, ch._ddcl_mert_pooled_cache[1])  # type: ignore[index]
    assert (
        aux_disk_cache.save_cached_aux(
            tmp_path, "uptodate", [ch], ds_cfg, motif_k=0, need_pooled=True
        )[1]
        is False
    )
    # Mix of 0-step and non-empty chart + reload returning False.
    with (
        mock.patch.object(
            shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(free=50 * _GIB),
            autospec=True,
        ),
        mock.patch("numpy.load", side_effect=OSError("bad reload"), autospec=True),
        mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "1"}),
    ):
        assert (
            aux_disk_cache.save_cached_aux(
                tmp_path,
                "mix",
                [ch_zero, ch],
                ds_cfg,
                motif_k=0,
                need_pooled=True,
                force_mmap_pooled=True,
            )[1]
            is True
        )

    # _load_core_bundle and _save_core_bundle validation/mismatch paths.
    assert (
        core._load_core_bundle(tmp_path / "m.npz", "k", [ch], ds_no_cache, motif_k=0)
        is True
    )
    ds_all = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type="mert",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=True,
        motif_version=1,
        motif_top_k=1,
    )
    core_p = tmp_path / "bad_core.npz"
    # Missing file
    assert core._load_core_bundle(core_p, "k", [ch], ds_all, motif_k=1) is False
    # Wrong cache_key, radius, step_counts, accent/s2n/motif shapes
    base_npz = {
        "cache_key": np.asarray("k"),
        "radius": np.asarray(ds_all.audio_radius, dtype=np.int64),
        "step_counts": np.asarray([ch.n_steps], dtype=np.int64),
        "mert_accent": np.zeros((ch.n_steps, 6), dtype=np.float32),
        "sustain_to_next": np.zeros((ch.n_steps, 6), dtype=np.float32),
        "motif_match_idx": np.zeros((ch.n_steps,), dtype=np.int64),
        "motif_match_sim": np.zeros((ch.n_steps,), dtype=np.float32),
        "motif_match_beat_lag": np.zeros((ch.n_steps,), dtype=np.float32),
    }
    for key, bad_val in (
        ("cache_key", np.asarray("wrong")),
        ("radius", np.asarray(99, dtype=np.int64)),
        ("step_counts", np.asarray([99], dtype=np.int64)),
        ("mert_accent", np.zeros((1, 1), dtype=np.float32)),
        ("sustain_to_next", np.zeros((1, 1), dtype=np.float32)),
        ("motif_match_idx", np.zeros((1,), dtype=np.int64)),
    ):
        d = dict(base_npz)
        d[key] = bad_val
        np.savez(core_p, **d)
        assert core._load_core_bundle(core_p, "k", [ch], ds_all, motif_k=1) is False

    # Valid motif_k=1 round-trip
    np.savez(core_p, **base_npz)
    assert core._load_core_bundle(core_p, "k", [ch], ds_all, motif_k=1) is True

    # _save_core_bundle missing parts & OSError paths
    assert (
        core._save_core_bundle(
            tmp_path / "no.npz",
            "k",
            [ch],
            ds_no_cache,
            motif_k=0,
            step_counts=np.asarray([8], dtype=np.int64),
        )
        is False
    )
    ch_empty = _make_chart(8)
    for cfg_kw in (
        {"use_mert_accent_input": True},
        {"use_sustain_to_next_input": True},
        {"use_motif_input": True},
    ):
        ds_m = config.SelectionDatasetConfig(
            training_index_path="unused.json", audio_feature_type="mert", **cfg_kw
        )
        assert (
            core._save_core_bundle(
                tmp_path / "miss.npz",
                "k",
                [ch_empty],
                ds_m,
                motif_k=1,
                step_counts=np.asarray([8], dtype=np.int64),
            )
            is False
        )
    # motif_k=1 save + OSError save
    assert (
        core._save_core_bundle(
            tmp_path / "k1_save.npz",
            "k",
            [ch],
            ds_all,
            motif_k=1,
            step_counts=np.asarray([8], dtype=np.int64),
        )
        is True
    )
    with mock.patch("os.replace", side_effect=OSError("disk full"), autospec=True):
        assert (
            core._save_core_bundle(
                tmp_path / "err_save.npz",
                "k",
                [ch],
                ds_all,
                motif_k=1,
                step_counts=np.asarray([8], dtype=np.int64),
            )
            is False
        )


def test_save_cached_aux_prunes_stale_bundles_and_honors_xdg_cache_home(
    tmp_path: pathlib.Path,
) -> None:
    import time

    from stepcovnet.core import disk_cache

    disk_cache.reset_dir_size_tracker()
    xdg_dir = tmp_path / "xdg"
    with mock.patch.dict(
        os.environ,
        {"XDG_CACHE_HOME": str(xdg_dir), aux_disk_cache.AUX_CACHE_ENV_VAR: ""},
    ):
        resolved = aux_disk_cache.resolve_cache_dir()
    assert resolved == xdg_dir / "stepcovnet" / "selection_aux_cache" / "v1"

    cache_dir = tmp_path / "budget_cache"
    cache_dir.mkdir()
    stale_pooled = cache_dir / "oldkey.pooled.npy"
    stale_core = cache_dir / "oldkey.core.npz"
    old_ts = time.time() - 3600
    for stale in (stale_pooled, stale_core):
        stale.write_bytes(b"x" * 16_384)
        os.utime(stale, (old_ts, old_ts))

    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="", audio_radius=2, audio_cache_dtype="float16"
    )
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    # 8 KiB budget forces eviction of both 16 KiB stale files before saving new bundle.
    budget_gib = str(8192 / float(1024**3))
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: budget_gib},
        ),
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            cache_dir,
            "newkey",
            [_make_chart(8)],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
        )
    assert pooled_saved is True
    assert not stale_pooled.exists()
    assert not stale_core.exists()
    assert (cache_dir / "newkey.pooled.npy").is_file()

    # Oversized incoming pooled payload (> max_cache_bytes) must NOT wipe
    # existing stale bundles only to skip writing itself.
    keep_stale = cache_dir / "keep_me.pooled.npy"
    keep_stale.write_bytes(b"z" * 4096)
    os.utime(keep_stale, (old_ts, old_ts))
    tiny_gib = str(32 / float(1024**3))
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: tiny_gib},
        ),
    ):
        _, oversized_saved = aux_disk_cache.save_cached_aux(
            cache_dir,
            "too_big",
            [_make_chart(8)],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
        )
    assert oversized_saved is False
    assert keep_stale.exists()

    # Core-only save + load hits core touch_cache_hit, need_pooled=False, and core-only budget prune.
    core_only_dir = tmp_path / "core_only_cache"
    core_only_dir.mkdir()
    ds_core = config.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
    )
    from stepcovnet.stage2 import motif as motif_mod

    ch_core = _make_chart(8)
    ch_core._mert_accent_cache = (
        2,
        np.zeros((8, motif_mod.MERT_ACCENT_DIM), dtype=np.float32),
    )
    with mock.patch.object(
        aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
    ):
        c_saved, p_saved = aux_disk_cache.save_cached_aux(
            core_only_dir,
            "corekey",
            [ch_core],
            ds_core,
            motif_k=0,
            need_pooled=False,
        )
    assert c_saved is True and p_saved is False
    ch_core._mert_accent_cache = None
    c_hit, p_hit = aux_disk_cache.try_load_cached_aux(
        core_only_dir,
        "corekey",
        [ch_core],
        ds_core,
        motif_k=0,
        need_pooled=False,
    )
    assert c_hit is True and p_hit is True

    # Same-key shrinking stale replacement (stale_bytes > incoming pooled_nbytes)
    # must succeed when incoming fits max_cache_bytes, and OSError after stale
    # unlink must re-sync the dir-size tracker rather than staying inflated.
    shrink_dir = tmp_path / "shrink_cache"
    shrink_dir.mkdir()
    shrink_pooled = shrink_dir / "samekey.pooled.npy"
    shrink_pooled.write_bytes(b"s" * 2048)
    os.utime(shrink_pooled, (old_ts, old_ts))
    disk_cache.reset_dir_size_tracker()
    # Incoming pooled for 4 steps (~1000 bytes) fits 1500 B budget even though
    # existing stale file is 2048 B (> budget).
    tight_gib = str(1500 / float(1024**3))
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: tight_gib},
        ),
    ):
        _, shrink_saved = aux_disk_cache.save_cached_aux(
            shrink_dir,
            "samekey",
            [_make_chart(4)],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
        )
    assert shrink_saved is True
    assert shrink_pooled.is_file()
    assert shrink_pooled.stat().st_size < 2048

    # Stale replacement write failure (OSError after unlink) must re-sync tracker.
    fail_dir = tmp_path / "fail_cache"
    fail_dir.mkdir()
    fail_pooled = fail_dir / "failkey.pooled.npy"
    fail_pooled.write_bytes(b"f" * 2048)
    os.utime(fail_pooled, (old_ts, old_ts))
    disk_cache.reset_dir_size_tracker()
    with (
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_disk_cache.np_format,
            "write_array_header_2_0",
            side_effect=OSError("disk error"),
            autospec=True,
        ),
        mock.patch.dict(
            os.environ,
            {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: budget_gib},
        ),
    ):
        _, fail_saved = aux_disk_cache.save_cached_aux(
            fail_dir,
            "failkey",
            [_make_chart(4)],
            ds_cfg,
            motif_k=4,
            need_pooled=True,
        )
    assert fail_saved is False
    assert not fail_pooled.exists()
    tracked_key = disk_cache._tracker_key(fail_dir, aux_disk_cache._AUX_CACHE_SUFFIXES)
    tracked_bytes, _ = disk_cache._DIR_SIZE_TRACKER[tracked_key]
    assert tracked_bytes == disk_cache.measure_dir_bytes(
        fail_dir, suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES
    )


def test_rewarm_active_pooled_mmap_dedup_and_guards(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR, raising=False)

    ch = _make_chart(8)
    pooled_arr = ch._ddcl_mert_pooled_cache[1]  # type: ignore[index]
    pooled_path = tmp_path / "ep1.pooled.npy"
    pooled_path_2 = tmp_path / "ep2.pooled.npy"
    np.save(pooled_path, pooled_arr)
    np.save(pooled_path_2, pooled_arr)
    resolved = pooled_path.resolve()
    resolved_2 = pooled_path_2.resolve()
    missing_path = tmp_path / "deleted.pooled.npy"
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    saved_threads = dict(aux_disk_cache._ACTIVE_PREWARM_THREADS)
    aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
    aux_disk_cache._ACTIVE_PREWARM_THREADS.clear()
    gate = threading.Event()
    blocker: threading.Thread | None = None
    orig_stat = pathlib.Path.stat

    def _fake_stat_13g(self_p: pathlib.Path, *args: object, **kwargs: object) -> object:
        if self_p in (resolved, resolved_2):
            return types.SimpleNamespace(st_size=13 * _GIB)
        return orig_stat(self_p, *args, **kwargs)  # type: ignore[arg-type]

    try:
        # Empty registry is a clean no-op (251->258).
        assert aux_disk_cache.rewarm_active_pooled_mmap_if_needed() == []

        # Real mmap load registers resolved path even when allow_prewarm=False.
        assert (
            aux_disk_cache._load_pooled_bundle(
                pooled_path, [ch], ds_cfg, force_mmap=True, allow_prewarm=False
            )
            is True
        )
        assert resolved in aux_disk_cache._ACTIVE_POOLED_MMAPS
        aux_disk_cache._ACTIVE_POOLED_MMAPS[missing_path] = 4096

        # Deleted file is pruned from _ACTIVE_POOLED_MMAPS.
        with mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "0"}
        ):
            assert aux_disk_cache.rewarm_active_pooled_mmap_if_needed() == []
        assert missing_path not in aux_disk_cache._ACTIVE_POOLED_MMAPS

        # Default RAM headroom heuristic caps cumulative multi-file prewarm:
        # Two 13 GiB files at 22 GiB avail -> ONLY the first starts (9 >= 8, -4 < 8).
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved_2] = 13 * _GIB
        with mock.patch.object(
            pathlib.Path, "stat", side_effect=_fake_stat_13g, autospec=True
        ):
            started_cap = aux_disk_cache.rewarm_active_pooled_mmap_if_needed(
                avail_bytes=22 * _GIB
            )
        assert started_cap == [resolved]
        t_cap = aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved)
        if t_cap is not None:
            t_cap.join(timeout=5.0)
            assert not t_cap.is_alive()

        # Live thread size is subtracted from remaining_avail BEFORE idle files run
        # (even when idle file appears earlier in iteration order).
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved_2] = 13 * _GIB
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved] = 13 * _GIB
        blocker = threading.Thread(target=gate.wait, daemon=True)
        blocker.start()
        aux_disk_cache._ACTIVE_PREWARM_THREADS[resolved] = blocker
        with mock.patch.object(
            pathlib.Path, "stat", side_effect=_fake_stat_13g, autospec=True
        ):
            assert (
                aux_disk_cache.rewarm_active_pooled_mmap_if_needed(
                    avail_bytes=22 * _GIB
                )
                == []
            )
        gate.set()
        blocker.join(timeout=5.0)
        assert not blocker.is_alive()

        # Live thread deduplicates concurrent rewarm for the same path.
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved] = 4096
        blocker = threading.Thread(target=gate.wait, daemon=True)
        gate.clear()
        blocker.start()
        aux_disk_cache._ACTIVE_PREWARM_THREADS[resolved] = blocker
        with mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
        ):
            assert (
                aux_disk_cache._spawn_mmap_page_cache_prewarm(
                    pooled_path, size_bytes=4096, avail_bytes=42 * _GIB
                )
                is None
            )
            assert (
                aux_disk_cache.rewarm_active_pooled_mmap_if_needed(
                    avail_bytes=42 * _GIB
                )
                == []
            )
        gate.set()
        blocker.join(timeout=5.0)
        assert not blocker.is_alive()

        # Once finished, rewarm scans sequentially and cleans up _ACTIVE_PREWARM_THREADS.
        with mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
        ):
            started = aux_disk_cache.rewarm_active_pooled_mmap_if_needed(
                avail_bytes=42 * _GIB
            )
        assert started == [resolved]
        rewarm_thread = aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved)
        if rewarm_thread is not None:
            rewarm_thread.join(timeout=5.0)
            assert not rewarm_thread.is_alive()
        assert resolved not in aux_disk_cache._ACTIVE_PREWARM_THREADS

        # RAM-mode reload and _unlink_stale_pooled both prune _ACTIVE_POOLED_MMAPS.
        with mock.patch.dict(os.environ, {aux_disk_cache.POOLED_MMAP_ENV_VAR: "0"}):
            assert (
                aux_disk_cache._load_pooled_bundle(
                    pooled_path, [ch], ds_cfg, force_mmap=False
                )
                is True
            )
        assert resolved not in aux_disk_cache._ACTIVE_POOLED_MMAPS
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved_2] = 4096
        aux_disk_cache._unlink_stale_pooled(pooled_path_2)
        assert resolved_2 not in aux_disk_cache._ACTIVE_POOLED_MMAPS
        assert not pooled_path_2.exists()

        # thread.start() error rolls back _ACTIVE_PREWARM_THREADS cleanly.
        with (
            mock.patch.dict(
                os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
            ),
            mock.patch.object(
                threading.Thread,
                "start",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ),
            pytest.raises(RuntimeError, match="boom"),
        ):
            aux_disk_cache._spawn_mmap_page_cache_prewarm(
                pooled_path, size_bytes=4096, avail_bytes=42 * _GIB
            )
        assert resolved not in aux_disk_cache._ACTIVE_PREWARM_THREADS

        # Identity guard (192->exit): finishing thread must not evict replacement thread.
        orig_open = pathlib.Path.open
        entered_ev = threading.Event()
        release_ev = threading.Event()
        sentinel = threading.Thread(target=release_ev.wait, daemon=True)

        def _gated_open(
            self_p: pathlib.Path, *args: object, **kwargs: object
        ) -> object:
            if self_p == resolved:
                entered_ev.set()
                release_ev.wait(timeout=5.0)
            return orig_open(self_p, *args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.dict(
                os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
            ),
            mock.patch.object(
                pathlib.Path, "open", side_effect=_gated_open, autospec=True
            ),
        ):
            t_old = aux_disk_cache._spawn_mmap_page_cache_prewarm(
                pooled_path, size_bytes=4096, avail_bytes=42 * _GIB
            )
            assert t_old is not None
            assert entered_ev.wait(timeout=5.0)
            sentinel.start()
            aux_disk_cache._ACTIVE_PREWARM_THREADS[resolved] = sentinel
            release_ev.set()
            t_old.join(timeout=5.0)
            sentinel.join(timeout=5.0)
            assert aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved) is sentinel
        aux_disk_cache._ACTIVE_PREWARM_THREADS.pop(resolved, None)

        # Concurrent prune during stat (256->255): must not resurrect pruned entry.
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved] = 4096

        def _pruning_stat(
            self_p: pathlib.Path, *args: object, **kwargs: object
        ) -> object:
            if self_p == resolved:
                aux_disk_cache._ACTIVE_POOLED_MMAPS.pop(resolved, None)
                return types.SimpleNamespace(st_size=4096)
            return orig_stat(self_p, *args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.dict(
                os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "0"}
            ),
            mock.patch.object(
                pathlib.Path, "stat", side_effect=_pruning_stat, autospec=True
            ),
        ):
            assert aux_disk_cache.rewarm_active_pooled_mmap_if_needed() == []
        assert resolved not in aux_disk_cache._ACTIVE_POOLED_MMAPS

        # Unavailable host RAM (247->239, 269->259) skips headroom subtraction cleanly.
        np.save(pooled_path_2, pooled_arr)
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved] = 4096
        aux_disk_cache._ACTIVE_POOLED_MMAPS[resolved_2] = 4096
        gate.clear()
        blocker = threading.Thread(target=gate.wait, daemon=True)
        blocker.start()
        aux_disk_cache._ACTIVE_PREWARM_THREADS[resolved] = blocker
        meminfo_path = pathlib.Path("/proc/meminfo")

        def _no_meminfo_open(
            self_p: pathlib.Path, *args: object, **kwargs: object
        ) -> object:
            if self_p == meminfo_path:
                raise OSError("meminfo unavailable")
            return orig_open(self_p, *args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.dict(
                os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
            ),
            mock.patch.object(
                pathlib.Path, "open", side_effect=_no_meminfo_open, autospec=True
            ),
            mock.patch.object(
                os, "sysconf", side_effect=OSError("sysconf unavailable"), autospec=True
            ),
        ):
            started_none = aux_disk_cache.rewarm_active_pooled_mmap_if_needed()
        assert started_none == [resolved_2]
        gate.set()
        blocker.join(timeout=5.0)
        t_none = aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved_2)
        if t_none is not None:
            t_none.join(timeout=5.0)
            assert not t_none.is_alive()
    finally:
        gate.set()
        if blocker is not None:
            blocker.join(timeout=5.0)
        ch._ddcl_mert_pooled_cache = None
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)
        aux_disk_cache._ACTIVE_PREWARM_THREADS.clear()
        aux_disk_cache._ACTIVE_PREWARM_THREADS.update(saved_threads)
