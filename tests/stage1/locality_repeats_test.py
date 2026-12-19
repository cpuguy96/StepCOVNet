from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import config, datasets, trainers


class Stage1LocalityRepeatsTest(unittest.TestCase):
    """Verify working-set block repeats and sequential memmap multi-SSL gathers."""

    def test_song_locality_repeats_reuses_resident_block_and_validates(self) -> None:
        stream = np.zeros((64, 48, 3), dtype=np.float32)
        slots = np.zeros((64, 48), dtype=np.float32)
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"s{i}",
                difficulty="hard",
                meter=i + 1,
                beat_audio=np.full((64, 4, 2), float(i + 1), dtype=np.float16),
                stream=stream,
                slots=slots,
                memlen=0,
            )
            for i in range(6)
        ]
        with self.assertRaises(ValueError):
            datasets.build_dataloader(
                charts,
                max_beats=128,
                seed=0,
                batch_size=2,
                song_locality_songs=2,
                song_locality_repeats=0,
            )
        loader = datasets.build_dataloader(
            charts,
            max_beats=128,
            seed=11,
            batch_size=2,
            song_locality_songs=2,
            song_locality_repeats=3,
        )
        it = iter(loader)
        # First block has 2 songs x 3 repeats = 3 batches of 2 charts, all from
        # the exact same 2-song resident working set before advancing.
        first_block_songs: set[int] = set()
        for _ in range(3):
            inputs, _, _ = next(it)
            for row in inputs["audio"]:
                first_block_songs.add(int(round(float(row[0, 0, 0].item()))))
        self.assertEqual(len(first_block_songs), 2)

    def test_beats_to_multi_ssl_tensor_memmap_matches_ndarray(self) -> None:
        rng = np.random.default_rng(7)
        arrs = [rng.standard_normal((250, 8)).astype(np.float16) for _ in range(3)]
        beat_times = np.linspace(0.0, 2.0, 5, dtype=np.float64)
        expected = ddcl_features.beats_to_multi_ssl_tensor(
            arrs, beat_times, n_frames=16, out_dtype=np.float16
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            mmaps = []
            for idx, arr in enumerate(arrs):
                p = pathlib.Path(tmpdir) / f"s{idx}.npy"
                np.save(p, arr)
                mmaps.append(np.load(p, mmap_mode="r", allow_pickle=False))
            actual = ddcl_features.beats_to_multi_ssl_tensor(
                mmaps, beat_times, n_frames=16, out_dtype=np.float16
            )
            np.testing.assert_array_equal(actual, expected)

    def test_resolve_song_locality_repeats_scales_for_heavy_lazy_ssl(self) -> None:
        tri48 = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=256,
            n_frames_per_beat=48,
            mert_cache_suffix=".omar_rq.npy",
            secondary_mert_cache_suffix=".muq.npy",
            tertiary_mert_cache_suffix=".mert_l2_6_10_16.npy",
        )
        # Disabled or corpus fits inside resident working set -> 1.
        self.assertEqual(
            trainers.resolve_song_locality_repeats(tri48, 100, song_locality_songs=160),
            1,
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(tri48, 1800, song_locality_songs=0),
            1,
        )
        # Tri-SSL 48f far exceeding working set -> 6x block reuse; moderate excess -> 4x.
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                tri48, 1800, song_locality_songs=160
            ),
            6,
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(tri48, 400, song_locality_songs=160),
            4,
        )
        # Dual-SSL 48f far exceeding working set -> 6x; moderate excess -> 3x;
        # Dual-SSL 24f -> 2x; Single-SSL 24f -> 1x.
        dual48 = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=256,
            n_frames_per_beat=48,
            secondary_mert_cache_suffix=".muq.npy",
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                dual48, 1800, song_locality_songs=160
            ),
            6,
        )
        # Very large multi-genre corpora (>=16x working set) use 10x block reuse
        # so sustained ~95 MB/s GCE disk bandwidth stays hidden behind GPU compute.
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                dual48, 2243, song_locality_songs=89
            ),
            10,
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(tri48, 2243, song_locality_songs=59),
            10,
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                dual48, 400, song_locality_songs=160
            ),
            3,
        )
        dual24 = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=256,
            n_frames_per_beat=24,
            secondary_mert_cache_suffix=".muq.npy",
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                dual24, 1800, song_locality_songs=160
            ),
            2,
        )
        single24 = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=256,
            n_frames_per_beat=24,
        )
        self.assertEqual(
            trainers.resolve_song_locality_repeats(
                single24, 1800, song_locality_songs=160
            ),
            1,
        )

    def test_resolve_song_locality_window_double_buffers_multi_ssl(self) -> None:
        from unittest import mock

        tri48 = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=256,
            n_frames_per_beat=48,
            mert_cache_suffix=".omar_rq.npy",
            secondary_mert_cache_suffix=".muq.npy",
            tertiary_mert_cache_suffix=".mert_l2_6_10_16.npy",
        )
        with (
            mock.patch.object(
                ddcl_datasets,
                "resolve_beat_mert_cache_dir",
                return_value=pathlib.Path("/tmp/cache"),
                autospec=True,
            ),
            mock.patch.object(
                ddcl_datasets,
                "effective_lazy_cache_size",
                return_value=189,
                autospec=True,
            ),
        ):
            win = trainers.resolve_song_locality_window(tri48)
            # curr_block + next_block <= effective (189) with headroom for #t0/#t1.
            self.assertLessEqual(win * 2, 189)
            self.assertGreaterEqual(win, 80)

    def test_warm_batch_copy_does_not_head_of_line_block_behind_ssd_prefetch(
        self,
    ) -> None:
        import concurrent.futures
        import threading
        import time

        gate = threading.Event()
        stream = np.zeros((64, 48, 3), dtype=np.float32)
        slots = np.zeros((64, 48), dtype=np.float32)
        # 2 charts with large >32 MiB combined audio so parallel copy_executor engages.
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"s{i}",
                difficulty="hard",
                meter=5,
                beat_audio=np.ones((64, 48, 5600), dtype=np.float16),
                stream=stream,
                slots=slots,
                memlen=0,
            )
            for i in range(2)
        ]
        ds = datasets.ItgptRandomChartDataset(
            charts, max_beats=64, seed=0, batch_size=2, song_locality_songs=2
        )
        prefetch_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        copy_ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        try:
            # Saturate prefetch_ex with a blocked SSD I/O task.
            prefetch_ex.submit(gate.wait, 5.0)
            t0 = time.monotonic()
            ds._pack_batch_with_overlap(
                [0, 1],
                prefetch_ex,
                {},
                {"s0", "s1"},
                copy_executor=copy_ex,
            )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.0)
        finally:
            gate.set()
            prefetch_ex.shutdown(wait=True, cancel_futures=True)
            copy_ex.shutdown(wait=True, cancel_futures=True)

    def test_cached_block_lookahead_avoids_rescanning_per_step(self) -> None:
        from unittest import mock

        from stepcovnet.slot48 import dataset_cache as ddcl_cache

        stream = np.zeros((64, 48, 3), dtype=np.float32)
        slots = np.zeros((64, 48), dtype=np.float32)
        cache = ddcl_cache.LazyMertBeatCache(16)
        charts = []
        for i in range(6):
            key = f"s{i}"
            arr = np.full((64, 4, 2), float(i + 1), dtype=np.float16)

            def _make_loader(k: str = key, a: np.ndarray = arr):
                def _load() -> np.ndarray:
                    return cache.get_or_load(k, lambda: a)

                return _load

            ch = ddcl_datasets.DdclChart(
                song_key=key,
                difficulty="hard",
                meter=5,
                beat_audio=np.empty(0, dtype=np.float16),
                stream=stream,
                slots=slots,
                memlen=0,
            )
            ch._beat_audio_loader = _make_loader()
            charts.append(ch)

        ds = datasets.ItgptRandomChartDataset(
            charts,
            max_beats=64,
            seed=7,
            batch_size=2,
            song_locality_songs=2,
            song_locality_repeats=3,
        )
        orig_collect = ds._collect_block_song_reps
        with mock.patch.object(
            ds,
            "_collect_block_song_reps",
            wraps=orig_collect,
            autospec=True,
        ) as collect_spy:
            it = iter(ds)
            for _ in range(6):
                next(it)
            # Only computed once per block transition (initial curr + next + 1 advance),
            # not once per batch step (which would be 2 * 6 = 12+ calls).
            self.assertLessEqual(collect_spy.call_count, 4)


if __name__ == "__main__":
    unittest.main()
