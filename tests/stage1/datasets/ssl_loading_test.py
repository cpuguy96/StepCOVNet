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
                dataset_cache, "read_system_ram_gib", return_value=15.0, autospec=True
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
