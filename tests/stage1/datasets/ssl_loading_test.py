from __future__ import annotations

import pathlib
import tempfile
import types
from unittest import mock

import numpy as np

from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1 import config
from stepcovnet.stage1.datasets import ssl_loading


def test_resolve_secondary_and_tertiary_feature_dims() -> None:
    cfg = config.ItgptDatasetConfig(training_index_path="idx.json")
    assert ssl_loading.resolve_secondary_feature_dim([], cfg) == 0
    assert ssl_loading.resolve_tertiary_feature_dim([], cfg) == 0


def test_lazy_dual_ssl_loader_preserves_page_cache_on_high_ram_when_ssd_full() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")
        prim = tmp / "song.prim.npy"
        sec = tmp / "song.sec.npy"
        np.save(prim, np.ones((100, 4), dtype=np.float16))
        np.save(sec, np.ones((100, 4), dtype=np.float16))
        beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)

        # High RAM + disk below floor -> skip POSIX_FADV_DONTNEED so OS caches raw .npy files.
        low_disk = types.SimpleNamespace(
            free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES - 1
        )
        dontneed_high: list[object] = []
        with (
            mock.patch.object(
                dataset_cache, "read_system_ram_gib", return_value=52.0, autospec=True
            ),
            mock.patch("shutil.disk_usage", return_value=low_disk, autospec=True),
            mock.patch.object(
                dataset_cache,
                "advise_file_dontneed",
                side_effect=dontneed_high.append,
                autospec=True,
            ),
        ):
            cache = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache,
                song_key="s1",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=tmp / "ssd",
                preserve_primary_layers=False,
            )
            out = loader(2)
            assert out.shape == (2, 4, 8)
            assert dontneed_high == []

        # Constrained RAM (<=20 GiB) -> drop raw pages even when SSD write is skipped.
        dontneed_low: list[object] = []
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "read_system_ram_gib",
                return_value=15.0,
                autospec=True,
            ),
            mock.patch("shutil.disk_usage", return_value=low_disk, autospec=True),
            mock.patch.object(
                dataset_cache,
                "advise_file_dontneed",
                side_effect=dontneed_low.append,
                autospec=True,
            ),
        ):
            cache2 = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader2 = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache2,
                song_key="s2",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=tmp / "ssd",
                preserve_primary_layers=False,
            )
            loader2(2)
            assert len(dontneed_low) == 2


def test_preserve_fp16_zero_copy_and_beats_to_multi_ssl_exact_parity() -> None:
    from stepcovnet.slot48 import features  # noqa: PLC0415

    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")
        s1 = rng.standard_normal((160, 8)).astype(np.float16)
        s2 = rng.standard_normal((160, 6)).astype(np.float16)
        s3 = rng.standard_normal((160, 4, 5)).astype(np.float16)
        np.save(tmp / "song.s1.npy", s1)
        np.save(tmp / "song.s2.npy", s2)
        np.save(tmp / "song.s3.npy", s3)

        loaded_fp32 = features.load_mert_features(
            audio, cache_suffix=".s1.npy", mmap=True, preserve_fp16=False
        )
        assert loaded_fp32.dtype == np.float32
        loaded_fp16 = features.load_mert_features(
            audio, cache_suffix=".s1.npy", mmap=True, preserve_fp16=True
        )
        assert loaded_fp16.dtype == np.float16
        np.testing.assert_array_equal(loaded_fp16, s1)

        # Beat times include an out-of-bounds tail beat to verify zero-masking parity.
        beat_times = np.array([0.0, 0.4, 0.8, 1.2, 2.0], dtype=np.float64)
        s1_f32 = s1.astype(np.float32)
        for preserve_layers in (False, True):
            streams = (s3, s1_f32, s2) if preserve_layers else (s1_f32, s2, s3)
            ref = features.fuse_beat_ssl_tensors(
                features.beats_to_mert_tensor(streams[0], beat_times, n_frames=12),
                features.beats_to_mert_tensor(streams[1], beat_times, n_frames=12),
                tertiary=features.beats_to_mert_tensor(
                    streams[2], beat_times, n_frames=12
                ),
                dtype=np.float16,
                preserve_primary_layers=preserve_layers,
            )
            fast = features.beats_to_multi_ssl_tensor(
                streams,
                beat_times,
                n_frames=12,
                out_dtype=np.float16,
                preserve_primary_layers=preserve_layers,
            )
            assert fast.dtype == np.float16
            assert fast.shape == ref.shape
            np.testing.assert_array_equal(fast, ref)


def test_lazy_dual_ssl_loader_returns_memmap_on_ssd_write_and_read() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")
        np.save(tmp / "song.prim.npy", np.ones((100, 4), dtype=np.float16))
        np.save(tmp / "song.sec.npy", np.full((100, 4), 2.0, dtype=np.float16))
        beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        ssd_dir = tmp / "ssd"
        plenty_disk = types.SimpleNamespace(
            free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES * 2
        )
        with mock.patch("shutil.disk_usage", return_value=plenty_disk, autospec=True):
            cache1 = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader1 = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache1,
                song_key="s1",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir,
                preserve_primary_layers=False,
            )
            written = loader1(2)
            assert isinstance(written, np.memmap)
            assert written.dtype == np.float16
            assert written.shape == (2, 4, 8)

            cache2 = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader2 = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache2,
                song_key="s1",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir,
                preserve_primary_layers=False,
            )
            reloaded = loader2(2)
            assert isinstance(reloaded, np.memmap)
            np.testing.assert_array_equal(reloaded, written)

            # keep_in_ram=True materializes anonymous RAM arrays and drops SSD file pages.
            dontneed_paths: list[object] = []
            with mock.patch.object(
                dataset_cache,
                "advise_file_dontneed",
                side_effect=dontneed_paths.append,
                autospec=True,
            ):
                cache3 = dataset_cache.LazyMertBeatCache(max_songs=4)
                loader3 = ssl_loading._make_lazy_dual_ssl_loader(
                    cache=cache3,
                    song_key="s1",
                    audio_key=str(audio),
                    beat_times=beat_times,
                    n_frames=4,
                    primary_cache_suffix=".prim.npy",
                    secondary_cache_suffix=".sec.npy",
                    mert_cache_dtype="float16",
                    beat_cache_dir=ssd_dir,
                    preserve_primary_layers=False,
                    keep_in_ram=True,
                )
                ram_hit = loader3(2)
                assert not isinstance(ram_hit, np.memmap)
                np.testing.assert_array_equal(ram_hit, written)
                assert any(str(p).startswith(str(ssd_dir)) for p in dontneed_paths)

                ssd_dir2 = tmp / "ssd_ram_miss"
                dontneed_paths.clear()
                cache4 = dataset_cache.LazyMertBeatCache(max_songs=4)
                loader4 = ssl_loading._make_lazy_dual_ssl_loader(
                    cache=cache4,
                    song_key="s1",
                    audio_key=str(audio),
                    beat_times=beat_times,
                    n_frames=4,
                    primary_cache_suffix=".prim.npy",
                    secondary_cache_suffix=".sec.npy",
                    mert_cache_dtype="float16",
                    beat_cache_dir=ssd_dir2,
                    preserve_primary_layers=False,
                    keep_in_ram=True,
                )
                ram_miss = loader4(2)
                assert not isinstance(ram_miss, np.memmap)
                np.testing.assert_array_equal(ram_miss, written)
                assert any(str(p).startswith(str(ssd_dir2)) for p in dontneed_paths)


def test_pack_charts_reusable_audio_buffer_zeros_padding_tail() -> None:
    from stepcovnet.stage1.datasets import packing, random_dataset  # noqa: PLC0415

    ch_short = dataset_cache.DdclChart(
        song_key="b/short",
        difficulty="hard",
        meter=8,
        beat_audio=np.full((3, 4, 6), 1.5, dtype=np.float16),
        stream=np.full((3, 2), 140.0, dtype=np.float32),
        slots=np.zeros((3, 48), dtype=np.float32),
        memlen=0,
    )
    ch_long = dataset_cache.DdclChart(
        song_key="b/long",
        difficulty="hard",
        meter=9,
        beat_audio=np.full((5, 4, 6), -2.0, dtype=np.float16),
        stream=np.full((5, 2), 150.0, dtype=np.float32),
        slots=np.zeros((5, 48), dtype=np.float32),
        memlen=0,
    )
    dirty_buf = np.full(2 * 64 * 4 * 6 * 2, 0xFF, dtype=np.uint8)
    inputs_buf, *_ = packing.pack_charts_numpy(
        [ch_short, ch_long],
        max_beats=64,
        padded_beats=64,
        audio_buffer=dirty_buf,
    )
    inputs_ref, *_ = packing.pack_charts_numpy(
        [ch_short, ch_long],
        max_beats=64,
        padded_beats=64,
    )
    np.testing.assert_array_equal(inputs_buf["audio"], inputs_ref["audio"])
    assert np.all(inputs_buf["audio"][0, 3:] == 0)
    assert np.all(inputs_buf["audio"][1, 5:] == 0)

    ds = random_dataset.ItgptRandomChartDataset(
        [ch_short, ch_long],
        max_beats=64,
        seed=0,
        batch_size=2,
        reuse_audio_buffers=True,
    )
    it = iter(ds)
    b0 = next(it)
    b1 = next(it)
    b2 = next(it)
    assert b0[0]["audio"].data_ptr() != b1[0]["audio"].data_ptr()
    assert b0[0]["audio"].data_ptr() == b2[0]["audio"].data_ptr()

    # Pinned audio ring pre-sizes each slot once to corpus max padded length
    # so short->long batches never leak intermediate CachingHostAllocator slabs.
    import torch  # noqa: PLC0415

    ch_med = dataset_cache.DdclChart(
        song_key="b/med",
        difficulty="hard",
        meter=8,
        beat_audio=np.ones((100, 4, 6), dtype=np.float16),
        stream=np.full((100, 2), 140.0, dtype=np.float32),
        slots=np.zeros((100, 48), dtype=np.float32),
        memlen=0,
    )
    alloc_sizes: list[int] = []

    def _fake_pinned_empty(
        n: int, dtype: torch.dtype = torch.uint8, pin_memory: bool = False
    ) -> torch.Tensor:
        assert pin_memory is True
        alloc_sizes.append(int(n))
        return torch.zeros(n, dtype=dtype)

    ds_pin = random_dataset.ItgptRandomChartDataset(
        [ch_short, ch_med],
        max_beats=128,
        seed=0,
        batch_size=2,
        reuse_audio_buffers=True,
        pin_audio_buffers=True,
    )
    # Distinct padded lengths: ch_short -> 64, ch_med -> 128.
    assert ds_pin._padded_lengths == [64, 128]
    with (
        mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
        mock.patch("torch.empty", side_effect=_fake_pinned_empty, autospec=True),
    ):
        # Pack short-only (64b) batches first, then long (128b) batches; each slot
        # must allocate ONCE at the 128b ceiling with zero reallocation on growth.
        ds_pin._pack_indices([0, 0])
        ds_pin._pack_indices([0, 0])
        ds_pin._pack_indices([1, 1])
        ds_pin._pack_indices([1, 1])
    expected_max_bytes = 2 * 128 * 4 * 6 * 2
    assert alloc_sizes == [expected_max_bytes, expected_max_bytes]

    # Respect max_pinned_audio_bytes cap and sticky RuntimeError fallback.
    ds_capped = random_dataset.ItgptRandomChartDataset(
        [ch_short, ch_med],
        max_beats=128,
        seed=0,
        batch_size=2,
        reuse_audio_buffers=True,
        pin_audio_buffers=True,
        max_pinned_audio_bytes=expected_max_bytes - 1,
    )
    with (
        mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
        mock.patch("torch.empty", autospec=True) as mock_empty,
    ):
        ds_capped._pack_indices([0, 0])
    mock_empty.assert_not_called()
    assert isinstance(ds_capped._audio_ring[0], np.ndarray)

    ds_oom = random_dataset.ItgptRandomChartDataset(
        [ch_short, ch_med],
        max_beats=128,
        seed=0,
        batch_size=2,
        reuse_audio_buffers=True,
        pin_audio_buffers=True,
    )
    with (
        mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
        mock.patch(
            "torch.empty", side_effect=RuntimeError("OOM"), autospec=True
        ) as mock_oom,
    ):
        ds_oom._pack_indices([0, 0])
        ds_oom._pack_indices([1, 1])
    assert mock_oom.call_count == 1
    assert ds_oom.pin_audio_buffers is False

    # Passing a torch.Tensor buffer preserves direct backing storage (for zero-copy pinned views).

    t_buf = torch.full((2 * 64 * 4 * 6 * 2,), 0xFF, dtype=torch.uint8)
    packed_t = packing.pack_charts_tensors(
        [ch_short, ch_long],
        max_beats=64,
        padded_beats=64,
        audio_buffer=t_buf,
    )
    assert packed_t[0]["audio"].data_ptr() == t_buf.data_ptr()
    np.testing.assert_array_equal(packed_t[0]["audio"].numpy(), inputs_ref["audio"])

    # Parallel audio-row copy path produces bit-exact parity with serial path.
    import concurrent.futures  # noqa: PLC0415

    ch_big1 = dataset_cache.DdclChart(
        song_key="b/big1",
        difficulty="hard",
        meter=8,
        beat_audio=np.full((60, 48, 3072), 1.25, dtype=np.float16),
        stream=np.full((60, 2), 140.0, dtype=np.float32),
        slots=np.zeros((60, 48), dtype=np.float32),
        memlen=0,
    )
    ch_big2 = dataset_cache.DdclChart(
        song_key="b/big2",
        difficulty="hard",
        meter=9,
        beat_audio=np.full((50, 48, 3072), -0.75, dtype=np.float16),
        stream=np.full((50, 2), 150.0, dtype=np.float32),
        slots=np.zeros((50, 48), dtype=np.float32),
        memlen=0,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        par_in, *_ = packing.pack_charts_numpy(
            [ch_big1, ch_big2], max_beats=64, padded_beats=64, copy_executor=pool
        )
    ser_in, *_ = packing.pack_charts_numpy(
        [ch_big1, ch_big2], max_beats=64, padded_beats=64
    )
    np.testing.assert_array_equal(par_in["audio"], ser_in["audio"])
    assert np.all(par_in["audio"][0, 60:] == 0)
    assert np.all(par_in["audio"][1, 50:] == 0)


def test_vectorized_subslot_offset_targets_exact_parity() -> None:
    from stepcovnet.dataset_prep import models as prep_models  # noqa: PLC0415
    from stepcovnet.stage1.datasets import packing  # noqa: PLC0415

    slots = np.zeros((10, 48), dtype=np.float32)
    # Include two onsets landing in the same (beat, slot) and one on an inactive slot.
    gt_beats = np.array([0.0, 1.0 + 0.3 / 48.0, 1.0 + 0.1 / 48.0, 2.5, 9.999])
    for b in (0.0, 1.0, 2.5):
        slots[int(b), int(round((b - int(b)) * 48)) % 48] = 1.0
    ch = dataset_cache.DdclChart(
        song_key="b/sub",
        difficulty="hard",
        meter=8,
        beat_audio=np.zeros((10, 4, 4), dtype=np.float16),
        stream=np.full((10, 2), 120.0, dtype=np.float32),
        slots=slots,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=gt_beats * 0.5,
    )
    out = packing.compute_subslot_offset_targets(ch, usable_beats=10)
    assert out.shape == (10, 48)
    assert np.isclose(out[0, 0], 0.0)
    assert np.isclose(out[1, 0], 0.2, atol=1e-5)
    assert np.isclose(out[2, 24], 0.0)
    assert out[9, 47] == 0.0


def test_warn_non_mert_fp32_streams_flags_bloated_archives_only() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")
        np.save(tmp / "song.omar_rq.npy", np.zeros((1024, 32), dtype=np.float32))
        np.save(tmp / "song.muq.npy", np.zeros((1024, 32), dtype=np.float16))
        np.save(
            tmp / "song.mert_l2_6_10_16.npy", np.zeros((1024, 32), dtype=np.float32)
        )
        warns = ssl_loading._warn_non_mert_fp32_streams(
            audio,
            (".omar_rq.npy", ".muq.npy", ".mert_l2_6_10_16.npy"),
            np.dtype(np.float16),
            min_bytes=1024,
        )
        assert len(warns) == 1
        assert ".omar_rq.npy" in warns[0]
        assert (
            ssl_loading._warn_non_mert_fp32_streams(
                audio,
                (".omar_rq.npy",),
                np.dtype(np.float32),
                min_bytes=1024,
            )
            == []
        )


def test_reusable_pack_and_chunked_fp32_gather_peak_allocation_budgets() -> None:
    import tracemalloc  # noqa: PLC0415

    from stepcovnet.slot48 import features  # noqa: PLC0415
    from stepcovnet.stage1.datasets import packing  # noqa: PLC0415

    # 1. Reusable audio_buffer avoids allocating a fresh 16 MiB audio tensor per batch.
    charts = [
        dataset_cache.DdclChart(
            song_key=f"b/s{i}",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((60, 48, 680), dtype=np.float16),
            stream=np.full((60, 2), 140.0, dtype=np.float32),
            slots=np.zeros((60, 48), dtype=np.float32),
            memlen=0,
        )
        for i in range(4)
    ]
    audio_bytes = 4 * 64 * 48 * 680 * 2  # ~16.7 MB
    buf = np.empty(audio_bytes, dtype=np.uint8)
    tracemalloc.start()
    try:
        packing.pack_charts_tensors(
            charts, max_beats=64, padded_beats=64, audio_buffer=buf
        )
        _, peak_pack = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_pack < 4 * 1024 * 1024, f"reusable pack allocated {peak_pack} bytes"

    # 2. Chunked fp32->fp16 gather stays well below full-stream fp32 temp (16 MB + 8 MB).
    s_f32 = np.ones((4096, 1024), dtype=np.float32)  # 16 MiB
    s_f16 = np.ones((4096, 1024), dtype=np.float16)  # 8 MiB
    beat_times = np.linspace(
        0.0, 40.0, 86, dtype=np.float64
    )  # 85 beats * 48 = 4080 frames
    tracemalloc.start()
    try:
        out = features.beats_to_multi_ssl_tensor(
            (s_f32, s_f16), beat_times, n_frames=48, out_dtype=np.float16
        )
        _, peak_gather = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Output itself is ~16.7 MiB (4080 * 2048 * 2); full unchunked fp32 temp would add +16.7 MiB (>33 MiB).
    assert peak_gather < out.nbytes + 8 * 1024 * 1024, (
        f"chunked fp32->fp16 gather peaked at {peak_gather} bytes (out={out.nbytes})"
    )


def test_ssl_loading_error_and_fallback_paths() -> None:
    import pytest

    cfg = config.ItgptDatasetConfig(training_index_path="idx.json")
    assert ssl_loading.resolve_ssl_feature_layout([], cfg) == (
        ssl_loading.ddcl_constants.MERT_FEATURE_DIM,
        1,
        0,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")

        # Corrupt file skipped in _warn_non_mert_fp32_streams
        (tmp / "song.bad.npy").write_bytes(b"not-a-npy")
        assert (
            ssl_loading._warn_non_mert_fp32_streams(
                audio, (".bad.npy",), np.dtype(np.float16), min_bytes=1
            )
            == []
        )

        # Missing & bad-shape sidecar
        with pytest.raises(FileNotFoundError):
            ssl_loading._load_transient_or_spectral48_array(audio, ".missing.npy")
        bad_tr = tmp / "song.badtr.npy"
        np.save(bad_tr, np.zeros((4, 10, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="expected shape"):
            ssl_loading._load_transient_or_spectral48_array(audio, ".badtr.npy")
        with pytest.raises(ValueError, match="expected shape"):
            ssl_loading._load_transient_or_spectral48_array(
                audio, ".badtr.npy", expected_dim=None
            )

        # _dual_ssl_ssd_cache_path returns None on missing files
        assert (
            ssl_loading._dual_ssl_ssd_cache_path(
                tmp / "ssd",
                song_key="s",
                primary_path=tmp / "nope1.npy",
                secondary_path=tmp / "nope2.npy",
                n_frames=4,
                mert_cache_dtype="float16",
                beat_times=np.array([0.0, 0.5]),
            )
            is None
        )

        # Lazy loader: corrupt SSD cache, SSD write OSError, reload OSError, beat_cache_dir=None
        prim = tmp / "song.prim.npy"
        sec = tmp / "song.sec.npy"
        np.save(prim, np.ones((100, 4), dtype=np.float16))
        np.save(sec, np.ones((100, 4), dtype=np.float16))
        beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)

        # beat_cache_dir=None
        loader_nossd = ssl_loading._make_lazy_dual_ssl_loader(
            cache=dataset_cache.LazyMertBeatCache(max_songs=2),
            song_key="ns",
            audio_key=str(audio),
            beat_times=beat_times,
            n_frames=4,
            primary_cache_suffix=".prim.npy",
            secondary_cache_suffix=".sec.npy",
            mert_cache_dtype="float16",
            beat_cache_dir=None,
        )
        assert loader_nossd(2).shape == (2, 4, 8)

        # Pre-populate corrupt SSD file at resolved path and fail write with OSError
        ssd_dir = tmp / "ssd_bad"
        ssd_path = ssl_loading._dual_ssl_ssd_cache_path(
            ssd_dir,
            song_key="sb",
            primary_path=prim,
            secondary_path=sec,
            n_frames=4,
            mert_cache_dtype="float16",
            beat_times=beat_times,
        )
        assert ssd_path is not None
        ssd_path.parent.mkdir(parents=True, exist_ok=True)
        ssd_path.write_bytes(b"corrupt")
        plenty_disk = types.SimpleNamespace(
            free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES * 2
        )
        with (
            mock.patch("shutil.disk_usage", return_value=plenty_disk, autospec=True),
            mock.patch.object(
                pathlib.Path,
                "replace",
                side_effect=OSError("disk full"),
                autospec=True,
            ),
        ):
            loader_err = ssl_loading._make_lazy_dual_ssl_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="sb",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir,
            )
            assert loader_err(2).shape == (2, 4, 8)

        # Pre-populate wrong-shape SSD file and fail final np.load reload
        ssd_dir2 = tmp / "ssd_mismatch"
        ssd_path2 = ssl_loading._dual_ssl_ssd_cache_path(
            ssd_dir2,
            song_key="sm",
            primary_path=prim,
            secondary_path=sec,
            n_frames=4,
            mert_cache_dtype="float16",
            beat_times=beat_times,
        )
        assert ssd_path2 is not None
        ssd_path2.parent.mkdir(parents=True, exist_ok=True)
        np.save(ssd_path2, np.zeros((1, 2, 3), dtype=np.float32))
        real_np_load = np.load

        def _fail_ssd_reload(p, *args, **kwargs):
            if str(p) == str(ssd_path2) and kwargs.get("mmap_mode") == "r":
                raise OSError("reload failed")
            return real_np_load(p, *args, **kwargs)

        with (
            mock.patch("shutil.disk_usage", return_value=plenty_disk, autospec=True),
            mock.patch("numpy.load", side_effect=_fail_ssd_reload, autospec=True),
        ):
            loader_m = ssl_loading._make_lazy_dual_ssl_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="sm",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir2,
            )
            assert loader_m(2).shape == (2, 4, 8)
        # Wrong-shape SSD file that does NOT raise covers 219->230; open() OSError with tmp_path=None covers 277->280
        ssd_dir3 = tmp / "ssd_wrong_ok"
        ssd_path3 = ssl_loading._dual_ssl_ssd_cache_path(
            ssd_dir3,
            song_key="sw",
            primary_path=prim,
            secondary_path=sec,
            n_frames=4,
            mert_cache_dtype="float16",
            beat_times=beat_times,
        )
        assert ssd_path3 is not None
        ssd_path3.parent.mkdir(parents=True, exist_ok=True)
        np.save(ssd_path3, np.zeros((1, 2, 3), dtype=np.float32))
        with mock.patch(
            "shutil.disk_usage", side_effect=OSError("no stat"), autospec=True
        ):
            loader_w = ssl_loading._make_lazy_dual_ssl_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="sw",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir3,
            )
            assert loader_w(2).shape == (2, 4, 8)
        with mock.patch.object(
            pathlib.Path, "mkdir", side_effect=OSError("ro"), autospec=True
        ) as mock_mkdir:
            loader_ro = ssl_loading._make_lazy_dual_ssl_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="sw_ro",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=ssd_dir3,
            )
            assert loader_ro(2).shape == (2, 4, 8)
            assert mock_mkdir.call_count >= 1


def test_load_split_charts_transient_stems_struct_and_mismatches() -> None:
    import pytest

    from stepcovnet.dataset_prep import models as prep_models
    from stepcovnet.dataset_prep import training_index

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "s.ogg"
        audio.write_bytes(b"")
        np.save(tmp / "s.tr.npy", np.ones((4, 48, 32), dtype=np.float32))
        np.save(tmp / "s.stems.npy", np.ones((4, 48, 24), dtype=np.float32))
        np.save(tmp / "s.sb.npy", np.ones((4, 14), dtype=np.float32))
        np.save(tmp / "s.sec.npy", np.ones((100, 4), dtype=np.float16))

        entry = training_index.TrainingIndexEntry(
            normalized_bundle="pack",
            normalized_id="s",
            audio_relpath="s.ogg",
            chart_relpath="s.ssc",
            chart_index=0,
            output_relpath="s.npz",
            num_steps=4,
            difficulty="hard",
            meter=8,
            split="val",
        )
        chart = dataset_cache.DdclChart(
            song_key="pack/s",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((4, 24, 4), dtype=np.float16),
            stream=np.full((4, 2), 120.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
            offset_sec=0.0,
            bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        )
        cfg = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            transient_cache_suffix=".tr.npy",
            stems_cache_suffix=".stems.npy",
            use_struct_bar=True,
            struct_bar_cache_suffix=".sb.npy",
            secondary_mert_cache_suffix=".sec.npy",
            lazy_mert_cache_size=0,
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[chart],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_structure,
                "load_struct_bar_features",
                return_value=np.ones((4, 14), dtype=np.float32),
                autospec=True,
            ),
        ):
            # Force shared_fused to be skipped (mismatch beat_audio len) to cover fallback fuse
            chart.beat_audio = np.ones((4, 24, 4), dtype=np.float16)
            out = ssl_loading.load_split_charts(cfg, "val")
            assert len(out) == 1
            assert out[0].transient_features is not None
            assert out[0].transient_features.shape[-1] == 56
            assert out[0].struct_bar is not None
            assert out[0].beat_audio.shape[-1] == 8

            # Transient/stems frame mismatch (24 vs 48)
            np.save(tmp / "s.stems.npy", np.ones((4, 24, 24), dtype=np.float32))
            with pytest.raises(ValueError, match="frame mismatch"):
                ssl_loading.load_split_charts(cfg, "val")

            # 48 + 36 + 4 = 88 combined 44.1 kHz transient + stems + accomp_hpss (mixed dtypes + channel order)
            np.save(tmp / "s.tr48.npy", np.full((4, 48, 48), 1.0, dtype=np.float16))
            np.save(tmp / "s.stems36.npy", np.full((4, 48, 36), 2.0, dtype=np.float32))
            np.save(tmp / "s.hpss4.npy", np.full((4, 48, 4), 3.0, dtype=np.float16))
            cfg88 = config.ItgptDatasetConfig(
                training_index_path=str(tmp / "idx.json"),
                data_root=str(tmp),
                audio_feature_type="mert",
                n_frames_per_beat=24,
                transient_cache_suffix=".tr48.npy",
                stems_cache_suffix=".stems36.npy",
                accomp_hpss_cache_suffix=".hpss4.npy",
                lazy_mert_cache_size=0,
            )
            out88 = ssl_loading.load_split_charts(cfg88, "val")
            assert out88[0].transient_features is not None
            assert out88[0].transient_features.shape == (4, 48, 88)
            assert out88[0].transient_features.dtype == np.float16
            np.testing.assert_allclose(out88[0].transient_features[:, :, :48], 1.0)
            np.testing.assert_allclose(out88[0].transient_features[:, :, 48:84], 2.0)
            np.testing.assert_allclose(out88[0].transient_features[:, :, 84:88], 3.0)

            # 48 + 36 + 4 + 4 = 92 combined 44.1 kHz transient + stems + accomp_hpss + superflux
            np.save(tmp / "s.sf4.npy", np.full((4, 48, 4), 4.0, dtype=np.float16))
            cfg92 = config.ItgptDatasetConfig(
                training_index_path=str(tmp / "idx.json"),
                data_root=str(tmp),
                audio_feature_type="mert",
                n_frames_per_beat=24,
                transient_cache_suffix=".tr48.npy",
                stems_cache_suffix=".stems36.npy",
                accomp_hpss_cache_suffix=".hpss4.npy",
                superflux_cache_suffix=".sf4.npy",
                lazy_mert_cache_size=0,
            )
            out92 = ssl_loading.load_split_charts(cfg92, "val")
            assert out92[0].transient_features is not None
            assert out92[0].transient_features.shape == (4, 48, 92)
            assert out92[0].transient_features.dtype == np.float16
            np.testing.assert_allclose(out92[0].transient_features[:, :, 88:92], 4.0)
            with pytest.raises(ValueError, match="accomp_hpss_cache_suffix"):
                config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    accomp_hpss_cache_suffix="bad_no_npy",
                )

        # Cover ssl_loading.py: 633->643 (lazy 0-beat chart),
        # 700->711 (eager 0-beat chart), 702->711 + 732-759 (shared_fused skipped, fallback fuse with tertiary)
        cfg_missing_tr = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            secondary_mert_cache_suffix=".sec.npy",
            tertiary_mert_cache_suffix=".sec.npy",
            lazy_mert_cache_size=0,
        )
        chart_zero = dataset_cache.DdclChart(
            song_key="pack/s",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((0, 24, 4), dtype=np.float16),
            stream=np.full((0, 2), 120.0, dtype=np.float32),
            slots=np.zeros((0, 48), dtype=np.float32),
            memlen=0,
            offset_sec=0.0,
            bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[chart_zero],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
            pytest.raises(ValueError, match="at least 1"),
        ):
            ssl_loading.load_split_charts(cfg_missing_tr, "val")
        # Lazy 0-beat chart hits 633->643
        np.save(tmp / "s.mert.npy", np.ones((100, 4), dtype=np.float16))
        cfg_lazy_z = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            secondary_mert_cache_suffix=".sec.npy",
            lazy_mert_cache_size=2,
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[chart_zero],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
        ):
            out_lz = ssl_loading.load_split_charts(cfg_lazy_z, "val")
            assert len(out_lz) == 1
        # Eager fallback fuse (702->711, 732-759) with tertiary SSL
        chart_fb = dataset_cache.DdclChart(
            song_key="pack/s",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((4, 24, 4), dtype=np.float16),
            stream=np.full((4, 2), 120.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
            offset_sec=0.0,
            bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[chart_fb],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_features,
                "beats_to_mert_tensor",
                side_effect=[
                    np.ones((5, 24, 4), dtype=np.float16),
                    np.ones((5, 24, 4), dtype=np.float16),
                    np.ones((4, 24, 4), dtype=np.float16),
                    np.ones((4, 24, 4), dtype=np.float16),
                ],
                autospec=True,
            ),
        ):
            out_fb = ssl_loading.load_split_charts(cfg_missing_tr, "val")
            assert out_fb[0].beat_audio.shape == (4, 24, 12)

        # Loaded chart count mismatches (fewer and more charts than entries)
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
            pytest.raises(RuntimeError, match="count mismatch"),
        ):
            ssl_loading.load_split_charts(cfg, "val")

        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=[chart, chart],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), [entry])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_structure,
                "load_struct_bar_features",
                return_value=np.ones((4, 14), dtype=np.float32),
                autospec=True,
            ),
            pytest.raises(RuntimeError, match="split manifest rows"),
        ):
            np.save(tmp / "s.stems.npy", np.ones((4, 48, 24), dtype=np.float32))
            ssl_loading.load_split_charts(cfg, "val")


def test_load_split_charts_lazy_transient_parity_lru_and_fail_fast() -> None:
    import pytest

    from stepcovnet.dataset_prep import models as prep_models
    from stepcovnet.dataset_prep import training_index
    from stepcovnet.stage1.evaluation import shared_prefix

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        entries = []
        for idx, sid in enumerate(("s0", "s1", "s2")):
            audio = tmp / f"{sid}.ogg"
            audio.write_bytes(b"")
            np.save(
                tmp / f"{sid}.tr48.npy",
                np.full((4, 48, 48), float(idx + 1), dtype=np.float16),
            )
            np.save(
                tmp / f"{sid}.stems36.npy",
                np.full((4, 48, 36), float(idx + 10), dtype=np.float32),
            )
            np.save(
                tmp / f"{sid}.hpss4.npy",
                np.full((4, 48, 4), float(idx + 20), dtype=np.float16),
            )
            np.save(
                tmp / f"{sid}.sf4.npy",
                np.full((4, 48, 4), float(idx + 30), dtype=np.float16),
            )
            for diff, meter in (("hard", 8), ("medium", 6)):
                entries.append(
                    training_index.TrainingIndexEntry(
                        normalized_bundle="pack",
                        normalized_id=sid,
                        audio_relpath=f"{sid}.ogg",
                        chart_relpath=f"{sid}.ssc",
                        chart_index=0,
                        output_relpath=f"{sid}.npz",
                        num_steps=4,
                        difficulty=diff,
                        meter=meter,
                        split="train",
                    )
                )

        def _make_charts(n_beats: int = 4) -> list[dataset_cache.DdclChart]:
            return [
                dataset_cache.DdclChart(
                    song_key=f"pack/{e.normalized_id}",
                    difficulty=e.difficulty,
                    meter=e.meter,
                    beat_audio=np.ones((n_beats, 24, 4), dtype=np.float16),
                    stream=np.full((n_beats, 2), 120.0, dtype=np.float32),
                    slots=np.zeros((n_beats, 48), dtype=np.float32),
                    memlen=0,
                    offset_sec=0.0,
                    bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
                )
                for e in entries
            ]

        cfg_base = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            transient_cache_suffix=".tr48.npy",
            stems_cache_suffix=".stems36.npy",
            accomp_hpss_cache_suffix=".hpss4.npy",
            superflux_cache_suffix=".sf4.npy",
            lazy_mert_cache_size=0,
        )
        cfg_lazy = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            transient_cache_suffix=".tr48.npy",
            stems_cache_suffix=".stems36.npy",
            accomp_hpss_cache_suffix=".hpss4.npy",
            superflux_cache_suffix=".sf4.npy",
            lazy_mert_cache_size=2,
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries)],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                side_effect=[_make_charts(), _make_charts()],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "read_system_ram_gib",
                return_value=15.0,
                autospec=True,
            ),
        ):
            eager = ssl_loading.load_split_charts(cfg_base, "train")
            lazy = ssl_loading.load_split_charts(cfg_lazy, "train")

        assert all(dataset_cache.is_lazy_transient_chart(c) for c in lazy)
        # Same-song charts hit the exact same bounded LRU buffer.
        assert shared_prefix._same_optional_buffer(
            lazy[0].transient_features, lazy[1].transient_features
        )
        tr_cache, _, _ = dataset_cache.extract_lazy_transient_meta(lazy[0])
        assert tr_cache is not None
        assert tr_cache.max_songs == 2
        for ce, cl in zip(eager, lazy, strict=True):
            assert ce.transient_features is not None
            assert cl.transient_features is not None
            assert ce.transient_features.dtype == cl.transient_features.dtype
            assert ce.transient_features.shape == cl.transient_features.shape
            np.testing.assert_array_equal(ce.transient_features, cl.transient_features)
        # Bounded LRU eviction kept at most max_songs=2 entries after scanning 3 songs.
        assert tr_cache.cached_song_count == 2

        # Single-stream lazy transient parity (has_secondary=False, lazy_mert_cache_size > 0).
        cfg_single_lazy = config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            transient_cache_suffix=".tr48.npy",
            lazy_mert_cache_size=2,
        )
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries[:2])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=_make_charts()[:2],
                autospec=True,
            ),
        ):
            single_lazy = ssl_loading.load_split_charts(cfg_single_lazy, "val")
        assert all(dataset_cache.is_lazy_transient_chart(c) for c in single_lazy)
        assert single_lazy[0].transient_features is not None
        assert single_lazy[0].transient_features.shape == (4, 48, 48)

        # Zero-beat group attaches empty typed tensor with no loader.
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries[:2])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=_make_charts(n_beats=0)[:2],
                autospec=True,
            ),
        ):
            empty_lazy = ssl_loading.load_split_charts(cfg_lazy, "val")
        for c in empty_lazy:
            assert not dataset_cache.is_lazy_transient_chart(c)
            assert c.transient_features is not None
            assert c.transient_features.shape == (0, 48, 92)

        # Fail-fast validation errors: missing file, bad dim, and frame mismatch.
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries[:2])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=_make_charts()[:2],
                autospec=True,
            ),
            pytest.raises(FileNotFoundError),
        ):
            (tmp / "s0.sf4.npy").unlink()
            ssl_loading.load_split_charts(cfg_lazy, "val")

        np.save(tmp / "s0.sf4.npy", np.ones((4, 48, 9), dtype=np.float16))
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries[:2])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=_make_charts()[:2],
                autospec=True,
            ),
            pytest.raises(ValueError, match="expected shape"),
        ):
            ssl_loading.load_split_charts(cfg_lazy, "val")

        np.save(tmp / "s0.sf4.npy", np.ones((4, 24, 4), dtype=np.float16))
        with (
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "list_split_sources",
                return_value=[(str(tmp), entries[:2])],
                autospec=True,
            ),
            mock.patch.object(
                ssl_loading.ddcl_datasets,
                "load_split_charts",
                return_value=_make_charts()[:2],
                autospec=True,
            ),
            pytest.raises(ValueError, match="frame mismatch"),
        ):
            ssl_loading.load_split_charts(cfg_lazy, "val")


def test_make_lazy_dual_ssl_loader_honors_explicit_max_cache_bytes() -> None:
    """Explicit max_cache_bytes caps Dual-SSL SSD writes independently of default env."""
    import shutil

    from stepcovnet.core import disk_cache

    disk_cache.reset_dir_size_tracker()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "dual.ogg"
        audio.write_bytes(b"")
        np.save(audio.with_suffix(".prim.npy"), np.ones((20, 4), dtype=np.float16))
        np.save(audio.with_suffix(".sec.npy"), np.ones((20, 4), dtype=np.float16))
        beat_times = np.linspace(0.0, 2.0, 3, dtype=np.float64)
        val_dir = tmp / "val"
        high_disk = shutil._ntuple_diskusage(
            100 * (1024**3), 10 * (1024**3), 90 * (1024**3)
        )
        loader = ssl_loading._make_lazy_dual_ssl_loader(
            cache=dataset_cache.LazyMertBeatCache(max_songs=2),
            song_key="s_dual_cap",
            audio_key=str(audio),
            beat_times=beat_times,
            n_frames=4,
            primary_cache_suffix=".prim.npy",
            secondary_cache_suffix=".sec.npy",
            mert_cache_dtype="float16",
            beat_cache_dir=val_dir,
            max_cache_bytes=1,
        )
        with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
            arr = loader(2)
        assert arr.shape == (2, 4, 8)
        assert list(val_dir.glob("s_dual_cap_*.npy")) == []


def test_make_lazy_dual_ssl_loader_respects_max_anon_bytes_overflow_to_mmap() -> None:
    """Dual-SSL keep_in_ram pins within max_anon_bytes and falls back to memmap on overflow."""
    import shutil

    from stepcovnet.core import disk_cache

    disk_cache.reset_dir_size_tracker()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        a1 = tmp / "d1.ogg"
        a2 = tmp / "d2.ogg"
        a1.write_bytes(b"")
        a2.write_bytes(b"")
        for a in (a1, a2):
            np.save(a.with_suffix(".prim.npy"), np.ones((20, 4), dtype=np.float16))
            np.save(a.with_suffix(".sec.npy"), np.ones((20, 4), dtype=np.float16))
        bt = np.linspace(0.0, 2.0, 3, dtype=np.float64)
        val_dir = tmp / "val"
        high_disk = shutil._ntuple_diskusage(
            100 * (1024**3), 10 * (1024**3), 90 * (1024**3)
        )
        # 2 beats * 4 frames * 8 channels * 2B = 128B tensor (256B .npy on disk).
        cache_fit = dataset_cache.LazyMertBeatCache(max_songs=4, max_anon_bytes=1024)
        l_fit = ssl_loading._make_lazy_dual_ssl_loader(
            cache=cache_fit,
            song_key="d1_fit",
            audio_key=str(a1),
            beat_times=bt,
            n_frames=4,
            primary_cache_suffix=".prim.npy",
            secondary_cache_suffix=".sec.npy",
            mert_cache_dtype="float16",
            beat_cache_dir=val_dir,
            keep_in_ram=True,
            max_cache_bytes=1024**3,
        )
        with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
            arr_fit = l_fit(2)
            assert not isinstance(arr_fit, np.memmap)
            # Re-open cached SSD file under tight byte cap -> memmap fallback.
            cache_tight = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=16
            )
            l_ssd_mm = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache_tight,
                song_key="d1_fit",
                audio_key=str(a1),
                beat_times=bt,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=val_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            arr_ssd_mm = l_ssd_mm(2)
            assert isinstance(arr_ssd_mm, np.memmap)
            # Fresh write under tight byte cap -> memmap fallback without RAM blowup.
            l_new_mm = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache_tight,
                song_key="d2_mm",
                audio_key=str(a2),
                beat_times=bt,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=val_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            arr_new_mm = l_new_mm(2)
            assert isinstance(arr_new_mm, np.memmap)
            # safe_file_size -> None falls back to memmap conservatively.
            cache_stat_none = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=1024
            )
            l_stat_none = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache_stat_none,
                song_key="d1_fit",
                audio_key=str(a1),
                beat_times=bt,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=val_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            with mock.patch.object(
                disk_cache, "safe_file_size", return_value=None, autospec=True
            ):
                assert isinstance(l_stat_none(2), np.memmap)
            # Shape-mismatched and corrupt Dual-SSL SSD files under keep_in_ram=True
            # must release their pre-reserved anonymous-RAM bytes cleanly.
            ssd_dual = list(val_dir.glob("d1_fit_*.npy"))
            assert len(ssd_dual) == 1
            np.save(ssd_dual[0], np.ones((2, 2, 8), dtype=np.float16))
            cache_rb1 = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=4096
            )
            l_bad_shape = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache_rb1,
                song_key="d1_fit",
                audio_key=str(a1),
                beat_times=bt,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=val_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            assert l_bad_shape(2).shape == (2, 4, 8)
            ssd_dual[0].write_bytes(b"corrupt_dual_npy")
            cache_rb2 = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=4096
            )
            l_corrupt = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache_rb2,
                song_key="d1_fit",
                audio_key=str(a1),
                beat_times=bt,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=val_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            assert l_corrupt(2).shape == (2, 4, 8)
