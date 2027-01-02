from __future__ import annotations

import io
import os
import pathlib
import time
import types
from unittest import mock

import numpy as np
import pytest

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_pooled_budget,
    aux_pooled_stream,
)
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _make_chart(song_key: str, n_steps: int) -> chart_mod.SelectionChart:
    return chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=np.linspace(0.1, 0.9, max(n_steps, 1), dtype=np.float32)[:n_steps],
        beats=np.linspace(0.0, 4.0, max(n_steps, 1), dtype=np.float32)[:n_steps],
        arrow_codes=np.arange(n_steps, dtype=np.int64) % 4,
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def _make_ds_cfg(
    data_root: pathlib.Path, *, radius: int = 7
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


def test_five_corpus_pooled_array_passes_default_budget_and_streams_on_15gib_host(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """26.58 GiB 5-corpus r=7 pooled array enters streaming mode under default 48 GiB cap."""
    disk_cache.reset_dir_size_tracker()
    monkeypatch.delenv(disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR, raising=False)

    assert disk_cache.DEFAULT_AUX_CACHE_MAX_GIB == 48.0
    total_steps = 6_968_729
    tail_shape = (2, 1024)
    pooled_nbytes = (
        total_steps * tail_shape[0] * tail_shape[1] * np.dtype(np.float16).itemsize
    )
    assert 26.5 * _GIB < pooled_nbytes < 26.7 * _GIB

    orig_open = pathlib.Path.open
    meminfo_path = pathlib.Path("/proc/meminfo")

    def _fake_meminfo_15g(
        self_p: pathlib.Path, *args: object, **kwargs: object
    ) -> object:
        if self_p == meminfo_path:
            return io.StringIO(f"MemAvailable: {15 * 1024 * 1024} kB\n")
        return orig_open(self_p, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        pathlib.Path, "open", side_effect=_fake_meminfo_15g, autospec=True
    ):
        assert (
            aux_pooled_stream.should_stream_pooled_to_disk(pooled_nbytes=pooled_nbytes)
            is True
        )

    fake_usage = types.SimpleNamespace(free=800 * _GIB)
    ds_cfg = _make_ds_cfg(tmp_path, radius=7)
    chart = _make_chart("mv2/s0", 4)
    with (
        mock.patch.object(
            pathlib.Path, "open", side_effect=_fake_meminfo_15g, autospec=True
        ),
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.aux_pooled_io,
            "write_npy_header",
            return_value=128,
            autospec=True,
        ) as mock_hdr,
        mock.patch.object(
            aux_pooled_stream.os,
            "ftruncate",
            autospec=True,
        ) as mock_ftrunc,
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_mv2_5corpus", [chart], ds_cfg
        ) as writer,
    ):
        writer._total_steps = total_steps
        writer._init_mode_locked(tail_shape)
        assert writer.is_streaming is True
        assert writer.entered_stream is True
        assert mock_hdr.call_count == 1
        assert mock_hdr.call_args.args[1] == (total_steps, *tail_shape)
        assert mock_hdr.call_args.args[2] == np.dtype(np.float16)
        assert mock_ftrunc.call_count == 1
        assert mock_ftrunc.call_args.args[1] == 128 + pooled_nbytes


def test_streaming_writer_warns_loudly_when_over_budget_or_low_disk(
    tmp_path: pathlib.Path,
) -> None:
    """StreamingPooledWriter must emit UserWarning naming STEPCOVNET_AUX_CACHE_MAX_GIB."""
    disk_cache.reset_dir_size_tracker()
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    chart = _make_chart("b/warn", 4)
    with (
        mock.patch.dict(
            os.environ, {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: "0.00000001"}
        ),
        pytest.warns(
            UserWarning,
            match=r"Streaming \.pooled\.npy .* fell back to RAM .* STEPCOVNET_AUX_CACHE_MAX_GIB",
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_warn_cap", [chart], ds_cfg, force_mmap_pooled=True
        ) as writer,
    ):
        writer.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert writer.is_streaming is False

    low_disk = types.SimpleNamespace(free=1 * _GIB)
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=low_disk,
            autospec=True,
        ),
        pytest.warns(
            UserWarning,
            match=r"Streaming \.pooled\.npy .* insufficient disk space .* STEPCOVNET_AUX_CACHE_MAX_GIB",
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_warn_disk", [chart], ds_cfg, force_mmap_pooled=True
        ) as writer_disk,
    ):
        writer_disk.write_chart(0, np.ones((4, 2, 4), dtype=np.float16))
        assert writer_disk.is_streaming is False


def test_save_cached_aux_warns_and_preserves_stale_when_pooled_exceeds_budget(
    tmp_path: pathlib.Path,
) -> None:
    """save_cached_aux must warn instead of silently skipping oversized or low-disk writes."""
    disk_cache.reset_dir_size_tracker()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    keep_stale = cache_dir / "keep_me.pooled.npy"
    keep_stale.write_bytes(b"z" * 4096)
    old_ts = time.time() - 3600
    os.utime(keep_stale, (old_ts, old_ts))

    chart = _make_chart("b/save", 8)
    chart._ddcl_mert_pooled_cache = (2, np.ones((8, 2, 16), dtype=np.float16))
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)

    tiny_gib = str(32 / float(_GIB))
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.dict(
            os.environ, {aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: tiny_gib}
        ),
        pytest.warns(
            UserWarning,
            match=r"Saving \.pooled\.npy .* was skipped .* STEPCOVNET_AUX_CACHE_MAX_GIB",
        ),
    ):
        _, pooled_saved = aux_disk_cache.save_cached_aux(
            cache_dir, "too_big", [chart], ds_cfg, motif_k=0, need_pooled=True
        )
    assert pooled_saved is False
    assert keep_stale.exists()

    low_disk = types.SimpleNamespace(free=1 * _GIB)
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=low_disk,
            autospec=True,
        ),
        pytest.warns(
            UserWarning,
            match=r"Saving \.pooled\.npy .* insufficient disk space .* STEPCOVNET_AUX_CACHE_MAX_GIB",
        ),
    ):
        _, low_disk_saved = aux_disk_cache.save_cached_aux(
            cache_dir, "low_disk", [chart], ds_cfg, motif_k=0, need_pooled=True
        )
    assert low_disk_saved is False


def test_load_pooled_bundle_respects_register_active_mmap_false(
    tmp_path: pathlib.Path,
) -> None:
    """register_active_mmap=False must mmap-attach without tracking in _ACTIVE_POOLED_MMAPS."""
    pooled_path = tmp_path / "untracked.pooled.npy"
    np.save(pooled_path, np.ones((4, 2, 8), dtype=np.float16))
    resolved = pooled_path.resolve()
    chart = _make_chart("b/untracked", 4)
    ds_cfg = _make_ds_cfg(tmp_path, radius=2)
    saved = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    aux_disk_cache._ACTIVE_POOLED_MMAPS.pop(resolved, None)
    try:
        assert (
            aux_disk_cache._load_pooled_bundle(
                pooled_path,
                [chart],
                ds_cfg,
                force_mmap=True,
                allow_prewarm=False,
                register_active_mmap=False,
            )
            is True
        )
        assert resolved not in aux_disk_cache._ACTIVE_POOLED_MMAPS
    finally:
        chart._ddcl_mert_pooled_cache = None
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved)


def test_dual_ssl_pooled_budget_scales_default_and_streams_53gib_on_15gib_host(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dual-SSL default budget scales to 96 GiB so 53.17 GiB streams to disk."""
    disk_cache.reset_dir_size_tracker()
    monkeypatch.delenv(disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_RAM_HEADROOM_GIB_ENV_VAR, raising=False)

    single_cfg = _make_ds_cfg(tmp_path, radius=7)
    dual_cfg = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
        audio_feature_type="mert",
        mert_file_suffix=".mert.npy",
        secondary_mert_file_suffix=".muq.npy",
        audio_radius=7,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=False,
        mirror_augment=False,
    )
    assert aux_pooled_budget.resolve_pooled_cache_max_bytes() == 48 * _GIB
    assert aux_pooled_budget.resolve_pooled_cache_max_bytes(single_cfg) == 48 * _GIB
    assert aux_pooled_budget.resolve_pooled_cache_max_bytes(dual_cfg) == 96 * _GIB
    assert (
        aux_pooled_budget.resolve_pooled_cache_max_bytes(
            is_dual_ssl=True, default_gib=10.0
        )
        == 20 * _GIB
    )
    assert (
        aux_pooled_budget.resolve_pooled_cache_max_bytes(
            is_dual_ssl=False, default_gib=10.0
        )
        == 10 * _GIB
    )
    with mock.patch.dict(os.environ, {disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: "32"}):
        assert aux_pooled_budget.resolve_pooled_cache_max_bytes(dual_cfg) == 32 * _GIB

    total_steps = 6_968_729
    tail_shape = (2, 2048)
    pooled_nbytes = (
        total_steps * tail_shape[0] * tail_shape[1] * np.dtype(np.float16).itemsize
    )
    assert 53.0 * _GIB < pooled_nbytes < 53.3 * _GIB

    orig_open = pathlib.Path.open
    meminfo_path = pathlib.Path("/proc/meminfo")

    def _fake_meminfo_15g(
        self_p: pathlib.Path, *args: object, **kwargs: object
    ) -> object:
        if self_p == meminfo_path:
            return io.StringIO(f"MemAvailable: {15 * 1024 * 1024} kB\n")
        return orig_open(self_p, *args, **kwargs)  # type: ignore[arg-type]

    fake_usage = types.SimpleNamespace(free=641 * _GIB)
    chart = _make_chart("mv2/dual", 4)
    with (
        mock.patch.object(
            pathlib.Path, "open", side_effect=_fake_meminfo_15g, autospec=True
        ),
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.aux_pooled_io,
            "write_npy_header",
            return_value=128,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_stream.os,
            "ftruncate",
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "k_dual_53g", [chart], dual_cfg
        ) as writer,
    ):
        writer._total_steps = total_steps
        writer._init_mode_locked(tail_shape)
        assert writer.is_streaming is True
        assert writer.entered_stream is True
