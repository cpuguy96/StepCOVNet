from __future__ import annotations

import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets


def _chart(*, n_beats: int = 6) -> ddcl_datasets.DdclChart:
    """Return a short chart for packing tests.

    Args:
        n_beats: Integer-beat length.

    Returns:
        DdclChart.
    """
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 140.0
    return ddcl_datasets.DdclChart(
        song_key="bundle/song",
        difficulty="easy",
        meter=8,
        beat_audio=np.ones(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


class ItgptDatasetsTest(unittest.TestCase):
    def test_pad_length_aligns_to_64(self):
        self.assertEqual(datasets.pad_length(1, 256), constants.CHUNK_ALIGN)
        self.assertEqual(datasets.pad_length(64, 256), 64)
        self.assertEqual(datasets.pad_length(65, 256), 128)
        self.assertEqual(datasets.pad_length(300, 256), 256)

    def test_pack_chart_and_grid_weights(self):
        chart = _chart()
        inputs, slots, mask = datasets.pack_chart(
            chart, max_beats=constants.CHUNK_ALIGN
        )
        self.assertEqual(inputs["audio"].shape[1], constants.CHUNK_ALIGN)
        self.assertEqual(int(mask.sum()), chart.n_beats)
        self.assertEqual(float(inputs["bpm"][0, 0]), 140.0)
        self.assertEqual(float(inputs["difficulty"][0, 0]), 8.0)
        self.assertEqual(float(slots[0, 0, 0]), 1.0)
        weights = datasets.sample_weight(mask)
        self.assertEqual(weights.shape, (1, constants.CHUNK_ALIGN, constants.N_SLOTS))
        self.assertEqual(float(weights[0, 0, 0]), constants.GRID_WEIGHT_16TH)
        self.assertEqual(float(weights[0, chart.n_beats, 0]), 0.0)
        batch = next(
            datasets.batch_generator([chart], max_beats=constants.CHUNK_ALIGN, seed=0)
        )
        self.assertEqual(len(batch), 3)

    def test_pack_chart_mert_audio_shape(self):
        n_beats = 6
        slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        slots[0, 0] = 1.0
        stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
        stream[:, 1] = 150.0
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert_song",
            difficulty="hard",
            meter=9,
            beat_audio=np.ones((n_beats, 24, 16), dtype=np.float32),
            stream=stream,
            slots=slots,
            memlen=0,
        )
        inputs, packed_slots, mask = datasets.pack_chart(
            mert_chart, max_beats=constants.CHUNK_ALIGN
        )
        self.assertEqual(inputs["audio"].shape, (1, constants.CHUNK_ALIGN, 24, 16))
        self.assertEqual(float(inputs["audio"][0, 0, 0, 0]), 1.0)
        self.assertEqual(float(inputs["audio"][0, n_beats, 0, 0]), 0.0)
        self.assertEqual(int(mask.sum()), n_beats)
        self.assertEqual(float(packed_slots[0, 0, 0]), 1.0)

    def test_load_split_charts_forwards_to_ddcl(self):
        chart = _chart()
        dataset_config = config.ItgptDatasetConfig(
            training_index_path="missing.json",
            data_root="root",
            max_train_songs=2,
            max_val_songs=1,
            cache_features=False,
            max_beats=constants.CHUNK_ALIGN,
            exclude_normalized_ids=["bad_song"],
            audio_feature_type="mert",
            n_frames_per_beat=24,
            mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
        )
        with mock.patch(
            "stepcovnet.slot48.datasets.load_split_charts",
            return_value=[chart],
            autospec=True,
        ) as mock_load:
            loaded = datasets.load_split_charts(
                dataset_config, "train", load_aux_targets=False
            )
        self.assertEqual(loaded, [chart])
        self.assertIs(mock_load.call_args.kwargs["load_aux_targets"], False)
        ddcl_cfg = mock_load.call_args[0][0]
        self.assertEqual(ddcl_cfg.training_index_path, "missing.json")
        self.assertEqual(ddcl_cfg.memlen, 0)
        self.assertEqual(ddcl_cfg.max_train_songs, 2)
        self.assertEqual(ddcl_cfg.exclude_normalized_ids, ["bad_song"])
        self.assertEqual(ddcl_cfg.audio_feature_type, "mert")
        self.assertEqual(ddcl_cfg.n_frames_per_beat, 24)
        self.assertEqual(
            ddcl_cfg.mert_cache_dtype, ddcl_constants.MERT_CACHE_DTYPE_FLOAT16
        )

        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="missing.json",
                mert_cache_dtype="bfloat16",
            )

        # pack_chart / pack_chart_tensors preserve float16 host-cached MERT dtype
        # so H2D copies avoid redundant CPU float32 upcasts.
        mert_fp16 = ddcl_datasets.DdclChart(
            song_key="bundle/fp16",
            difficulty="hard",
            meter=9,
            beat_audio=np.full((6, 24, 16), 0.75, dtype=np.float16),
            stream=np.zeros((6, ddcl_constants.STREAM_DIM), dtype=np.float32),
            slots=np.zeros((6, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        np_in, _, _ = datasets.pack_chart(mert_fp16, max_beats=constants.CHUNK_ALIGN)
        self.assertEqual(np_in["audio"].dtype, np.float16)
        t_in, _, _ = datasets.pack_chart_tensors(
            mert_fp16, max_beats=constants.CHUNK_ALIGN
        )
        self.assertEqual(str(t_in["audio"].dtype), "torch.float16")
        self.assertAlmostEqual(float(t_in["audio"][0, 0, 0, 0].item()), 0.75, places=2)

    def test_build_dataloader_yields_variable_beat_lengths(self):
        short_chart = _chart(n_beats=6)
        long_chart = _chart(n_beats=70)
        loader = datasets.build_dataloader(
            [short_chart, long_chart], max_beats=128, seed=0
        )
        it = iter(loader)
        seen_lengths = {int(next(it)[0]["audio"].shape[1]) for _ in range(12)}
        self.assertEqual(seen_lengths, {64, 128})
        with self.assertRaises(ValueError):
            datasets.build_dataloader([], max_beats=128, seed=0)

    def test_pack_chart_and_generator_defaults(self):
        chart = _chart(n_beats=6)
        inputs, slots, mask = datasets.pack_chart(chart, max_beats=128)
        self.assertEqual(inputs["audio"].shape[1], 64)
        self.assertEqual(int(mask.sum()), 6)
        np.testing.assert_array_equal(mask[0, :6], 1.0)
        np.testing.assert_array_equal(mask[0, 6:], 0.0)
        progress = inputs["song_progress"]
        self.assertEqual(progress.shape, (1, 64, 2))
        np.testing.assert_allclose(progress[0, 0], [0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(progress[0, 5], [1.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(progress[0, 6:], 0.0)
        self.assertGreater(float(inputs["audio"][0, 0].sum()), 0.0)
        self.assertEqual(float(slots[0, 0, 0]), 1.0)

        gen = datasets.batch_generator([chart], max_beats=128, seed=42)
        for _ in range(4):
            step_inputs, _, step_mask = next(gen)
            self.assertEqual(step_inputs["audio"].shape[1], 64)
            self.assertEqual(int(step_mask.sum()), 6)

    def test_tpu_pad_buckets_and_bucketed_multichart_batching(self):
        self.assertEqual(datasets.resolve_tpu_pad_buckets(1024), (384, 512, 1024))
        self.assertEqual(datasets.resolve_tpu_pad_buckets(768), (384, 512, 768))
        self.assertEqual(datasets.resolve_tpu_pad_buckets(64), (64,))
        self.assertEqual(
            datasets.pad_length(150, 1024, pad_buckets=(384, 512, 1024)),
            384,
        )
        self.assertEqual(
            datasets.pad_length(400, 1024, pad_buckets=(384, 512, 1024)),
            512,
        )

        # Short (60 beats -> 64) and long (300 beats -> 320) sit in distinct
        # 128-beat length buckets so multi-chart batches never pad short charts
        # to 320 beats.
        short_a = _chart(n_beats=60)
        short_b = _chart(n_beats=100)  # -> 128 (same 128-beat bucket as 64)
        long_a = _chart(n_beats=300)  # -> 320
        loader = datasets.build_dataloader(
            [short_a, short_b, long_a],
            max_beats=512,
            seed=123,
            batch_size=3,
        )
        it = iter(loader)
        seen_seq_lens: set[int] = set()
        for _ in range(12):
            b_in, b_slots, b_mask = next(it)
            seq_len = int(b_in["audio"].shape[1])
            seen_seq_lens.add(seq_len)
            self.assertEqual(int(b_in["audio"].shape[0]), 3)
            self.assertEqual(tuple(b_slots.shape), (3, seq_len, constants.N_SLOTS))
            self.assertEqual(tuple(b_mask.shape), (3, seq_len))
            self.assertEqual(seq_len % constants.CHUNK_ALIGN, 0)
            row_beats = [int(b_mask[r].sum().item()) for r in range(3)]
            if 300 in row_beats:
                self.assertEqual(set(row_beats), {300})
                self.assertEqual(seq_len, 320)
            else:
                self.assertTrue(set(row_beats).issubset({60, 100}))
                self.assertIn(seq_len, {64, 128})
        self.assertIn(320, seen_seq_lens)

        # Static pad_buckets snaps multi-chart batches onto {256, 384, 512}.
        tpu_loader = datasets.build_dataloader(
            [short_a, long_a],
            max_beats=512,
            seed=5,
            batch_size=2,
            pad_buckets=(256, 384, 512),
        )
        tpu_it = iter(tpu_loader)
        tpu_lens = {int(next(tpu_it)[0]["audio"].shape[1]) for _ in range(10)}
        self.assertTrue(tpu_lens.issubset({256, 384, 512}))

        with self.assertRaises(ValueError):
            datasets.ItgptRandomChartDataset(
                [short_a], max_beats=128, seed=0, batch_size=0
            )

    def test_inputs_forward_beat_mask_single_and_bucketed(self):
        short_chart = _chart(n_beats=6)
        long_chart = _chart(n_beats=70)

        np_in, _, np_mask = datasets.pack_chart(short_chart, max_beats=128)
        self.assertIn("beat_mask", np_in)
        np.testing.assert_array_equal(np_in["beat_mask"], np_mask)

        t_in, _, t_mask = datasets.pack_chart_tensors(short_chart, max_beats=128)
        self.assertIn("beat_mask", t_in)
        self.assertEqual(str(t_in["beat_mask"].dtype), "torch.float32")
        self.assertTrue(torch.equal(t_in["beat_mask"], t_mask))

        it_b1 = iter(
            datasets.build_dataloader(
                [short_chart], max_beats=128, seed=0, batch_size=1
            )
        )
        b1_in, _, b1_mask = next(it_b1)
        self.assertIn("beat_mask", b1_in)
        self.assertTrue(torch.equal(b1_in["beat_mask"], b1_mask))

        it_b2 = iter(
            datasets.build_dataloader(
                [short_chart, long_chart], max_beats=128, seed=0, batch_size=2
            )
        )
        for _ in range(6):
            b2_in, _, b2_mask = next(it_b2)
            self.assertIn("beat_mask", b2_in)
            self.assertTrue(torch.equal(b2_in["beat_mask"], b2_mask))

    def test_pack_chart_uses_median_bpm_ignoring_scroll_gimmick_spikes(self):
        chart = _chart(n_beats=24)
        chart.stream[:, 1] = 127.0
        chart.stream[5, 1] = 7_999_999.5
        chart.stream[18, 1] = 1520.0
        inputs, _, _ = datasets.pack_chart(chart, max_beats=constants.CHUNK_ALIGN)
        self.assertEqual(float(inputs["bpm"][0, 0]), 127.0)

    def test_dual_ssl_lazy_keeps_timing_segments_charts_lazy(self):
        seg_a = (
            prep_models.TimingSegment(start_beat=0.0, start_time_sec=0.0, bpm=120.0),
        )
        seg_b = (
            prep_models.TimingSegment(start_beat=0.0, start_time_sec=0.0, bpm=140.0),
        )
        c0 = _chart(n_beats=8)
        c0.timing_segments = seg_a
        c0.beat_audio = np.empty(0, dtype=np.float16)
        c1 = _chart(n_beats=12)
        c1.timing_segments = seg_a
        c1.beat_audio = np.empty(0, dtype=np.float16)
        c2 = _chart(n_beats=10)
        c2.timing_segments = seg_b
        # Simulate ddcl_datasets leaving an eager primary-only tensor on split-timing charts.
        c2.beat_audio = np.ones((10, 48, 1024), dtype=np.float16)

        entry = types.SimpleNamespace(
            audio_relpath="pack/song/song.ogg",
            normalized_bundle="pack",
            normalized_id="song",
        )
        ds_cfg = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            data_root="root",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            mert_cache_suffix=".mert_l2_6_10_16.npy",
            secondary_mert_cache_suffix=".muq.npy",
            lazy_mert_cache_size=4,
            mert_cache_dtype="float16",
        )
        with (
            mock.patch.object(
                ddcl_datasets,
                "load_split_charts",
                return_value=[c0, c1, c2],
                autospec=True,
            ),
            mock.patch.object(
                ddcl_datasets,
                "list_split_sources",
                return_value=[("data/final_data", [entry, entry, entry])],
                autospec=True,
            ),
            mock.patch.object(
                ddcl_datasets.features,
                "validate_dual_ssl_features",
                return_value=((100, 1024), (100, 1024)),
                autospec=True,
            ),
            mock.patch.object(
                ddcl_datasets,
                "resolve_beat_mert_cache_dir",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                training_index, "song_key", return_value="pack/song", autospec=True
            ),
        ):
            loaded = datasets.load_split_charts(ds_cfg, "train")

        self.assertEqual(len(loaded), 3)
        for chart in loaded:
            self.assertIsNotNone(chart._beat_audio_loader)
            self.assertEqual(object.__getattribute__(chart, "beat_audio").size, 0)
            self.assertEqual(chart._secondary_feature_dim, 1024)  # type: ignore[attr-defined]
        self.assertEqual(
            loaded[0]._beat_audio_loader.__defaults__[0],  # type: ignore[union-attr,index]
            loaded[1]._beat_audio_loader.__defaults__[0],  # type: ignore[union-attr,index]
        )
        self.assertNotEqual(
            loaded[0]._beat_audio_loader.__defaults__[0],  # type: ignore[union-attr,index]
            loaded[2]._beat_audio_loader.__defaults__[0],  # type: ignore[union-attr,index]
        )

    def test_song_locality_working_set_batches_avoid_lru_thrashing(self) -> None:
        # 10 songs x 3 difficulties across two length buckets with LRU capacity 4.
        n_songs = 10
        cache = ddcl_datasets.LazyMertBeatCache(max_songs=4)
        load_counts: dict[str, int] = {}
        charts: list[ddcl_datasets.DdclChart] = []
        for s_idx in range(n_songs):
            song_key = f"pack/song_{s_idx}"
            beat_lens = (40, 48, 80) if s_idx % 2 == 0 else (72, 88, 96)
            for d_idx, nb in enumerate(beat_lens):
                slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
                slots[0, 0] = 1.0
                stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
                stream[:, 1] = 130.0 + s_idx

                def _load_song(
                    _sk: str = song_key,
                    _max_b: int = max(beat_lens),
                    _val: float = float(s_idx + 1),
                ) -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    return np.full((_max_b, 24, 8), _val, dtype=np.float16)

                def _resolve(
                    _sk: str = song_key,
                    _nb: int = nb,
                    _fn=_load_song,
                ) -> np.ndarray:
                    return cache.get_or_load(_sk, _fn)[:_nb]

                charts.append(
                    ddcl_datasets.DdclChart(
                        song_key=song_key,
                        difficulty=f"diff_{d_idx}",
                        meter=5 + d_idx,
                        beat_audio=np.empty(0, dtype=np.float16),
                        stream=stream,
                        slots=slots,
                        memlen=0,
                        _beat_audio_loader=_resolve,
                    )
                )

        with self.assertRaises(ValueError):
            datasets.ItgptRandomChartDataset(
                charts, max_beats=128, seed=0, batch_size=2, song_locality_songs=-1
            )

        # Working-set block size <= cache size (4) loads each song once per corpus pass.
        train_loader = datasets.build_dataloader(
            charts,
            max_beats=128,
            seed=42,
            batch_size=2,
            song_locality_songs=4,
        )
        train_it = iter(train_loader)
        seen_vals: set[int] = set()
        for _ in range(18):
            b_in, _, _ = next(train_it)
            self.assertEqual(int(b_in["audio"].shape[0]), 2)
            for row in range(2):
                seen_vals.add(int(round(float(b_in["audio"][row, 0, 0, 0].item()))))
        self.assertEqual(len(seen_vals), n_songs)
        self.assertTrue(all(cnt <= 2 for cnt in load_counts.values()), load_counts)

        # Val batch_size=1 with song_locality_songs=1 visits all charts of each song
        # consecutively so a 1-song LRU loads each visited song exactly once.
        val_cache = ddcl_datasets.LazyMertBeatCache(max_songs=1)
        val_loads: dict[str, int] = {}
        val_charts: list[ddcl_datasets.DdclChart] = []
        for c in charts[:12]:  # 4 songs x 3 difficulties
            sk = c.song_key

            def _val_load(_sk: str = sk, _nb: int = 100) -> np.ndarray:
                val_loads[_sk] = val_loads.get(_sk, 0) + 1
                return np.ones((_nb, 24, 8), dtype=np.float16)

            def _val_resolve(
                _sk: str = sk, _nb: int = c.n_beats, _fn=_val_load
            ) -> np.ndarray:
                return val_cache.get_or_load(_sk, _fn)[:_nb]

            val_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=c.song_key,
                    difficulty=c.difficulty,
                    meter=c.meter,
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=c.stream,
                    slots=c.slots,
                    memlen=0,
                    _beat_audio_loader=_val_resolve,
                )
            )
        val_it = iter(
            datasets.build_dataloader(
                val_charts,
                max_beats=128,
                seed=7,
                batch_size=1,
                song_locality_songs=1,
            )
        )
        for _ in range(len(val_charts)):
            next(val_it)
        self.assertEqual(val_loads, {f"pack/song_{i}": 1 for i in range(4)})

    def test_song_locality_async_lookahead_seed_parity_and_overlap_benchmark(
        self,
    ) -> None:
        n_songs = 16
        delay_s = 0.015
        gpu_step_s = 0.015
        cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=6)
        load_counts: dict[str, int] = {}
        eager_charts: list[ddcl_datasets.DdclChart] = []
        lazy_charts: list[ddcl_datasets.DdclChart] = []

        for s_idx in range(n_songs):
            song_key = f"pack/async_song_{s_idx}"
            nb = 48 if s_idx % 2 == 0 else 72
            slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
            slots[0, s_idx % constants.N_SLOTS] = 1.0
            stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
            stream[:, 1] = 125.0 + s_idx
            song_arr = np.full((nb, 24, 8), float(s_idx + 1), dtype=np.float16)

            def _make_loader(
                _sk: str = song_key,
                _nb: int = nb,
                _arr: np.ndarray = song_arr,
            ):
                def _load_full() -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    time.sleep(delay_s)
                    return _arr

                def _resolve() -> np.ndarray:
                    return cache.get_or_load(_sk, _load_full)[:_nb]

                _resolve._lazy_cache = cache  # type: ignore[attr-defined]
                _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
                return _resolve

            eager_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=song_key,
                    difficulty="hard",
                    meter=8 + (s_idx % 4),
                    beat_audio=song_arr,
                    stream=stream,
                    slots=slots,
                    memlen=0,
                )
            )
            lazy_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=song_key,
                    difficulty="hard",
                    meter=8 + (s_idx % 4),
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=stream,
                    slots=slots,
                    memlen=0,
                    _beat_audio_loader=_make_loader(),
                )
            )

        # 1. Bit-exact seed/batch parity against non-prefetched eager iteration.
        for bs in (1, 2):
            eager_it = iter(
                datasets.build_dataloader(
                    eager_charts,
                    max_beats=128,
                    seed=99,
                    batch_size=bs,
                    song_locality_songs=4,
                )
            )
            lazy_it = iter(
                datasets.build_dataloader(
                    lazy_charts,
                    max_beats=128,
                    seed=99,
                    batch_size=bs,
                    song_locality_songs=4,
                )
            )
            n_steps = n_songs // bs
            for _ in range(n_steps):
                e_in, e_slots, e_mask = next(eager_it)
                l_in, l_slots, l_mask = next(lazy_it)
                self.assertEqual(set(e_in.keys()), set(l_in.keys()))
                for key in e_in:
                    self.assertTrue(torch.equal(e_in[key], l_in[key]), key)
                self.assertTrue(torch.equal(e_slots, l_slots))
                self.assertTrue(torch.equal(e_mask, l_mask))
                self.assertLessEqual(cache.cached_song_count, cache.max_songs)
            if hasattr(lazy_it, "_dataset_fetcher"):
                lazy_it._dataset_fetcher.dataset_iter.close()  # type: ignore[attr-defined]
            del lazy_it, eager_it

        # 2. Simulated 15ms/song disk delay vs 15ms/step compute overlap benchmark.
        load_counts.clear()
        fresh_cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=6)
        bench_charts: list[ddcl_datasets.DdclChart] = []
        for s_idx in range(n_songs):
            sk = f"pack/bench_song_{s_idx}"
            nb = 48
            slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
            stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
            stream[:, 1] = 130.0
            arr = np.full((nb, 24, 8), float(s_idx + 1), dtype=np.float16)

            def _bench_loader(_sk: str = sk, _nb: int = nb, _arr: np.ndarray = arr):
                def _load_full() -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    time.sleep(delay_s)
                    return _arr

                def _resolve() -> np.ndarray:
                    return fresh_cache.get_or_load(_sk, _load_full)[:_nb]

                _resolve._lazy_cache = fresh_cache  # type: ignore[attr-defined]
                _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
                return _resolve

            bench_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=sk,
                    difficulty="hard",
                    meter=9,
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=stream,
                    slots=slots,
                    memlen=0,
                    _beat_audio_loader=_bench_loader(),
                )
            )

        # Measure synchronous baseline (no async lookahead).
        t_sync0 = time.perf_counter()
        for _ in range(n_songs):
            time.sleep(delay_s)
            time.sleep(gpu_step_s)
        sync_elapsed = time.perf_counter() - t_sync0

        bench_loader = datasets.build_dataloader(
            bench_charts,
            max_beats=128,
            seed=7,
            batch_size=1,
            song_locality_songs=4,
        )
        bench_it = iter(bench_loader)
        t_async0 = time.perf_counter()
        for step_i in range(n_songs):
            _ = next(bench_it)
            if step_i < n_songs - 1:
                self.assertTrue(
                    all(cnt == 1 for cnt in load_counts.values()), load_counts
                )
            time.sleep(gpu_step_s)
        async_elapsed = time.perf_counter() - t_async0
        bench_it._dataset_fetcher.dataset_iter.close()  # type: ignore[attr-defined]
        del bench_it

        self.assertEqual(len(load_counts), n_songs)
        self.assertTrue(all(1 <= cnt <= 2 for cnt in load_counts.values()), load_counts)
        self.assertLessEqual(sum(load_counts.values()), n_songs + 4)
        self.assertLess(async_elapsed, sync_elapsed * 0.6)
        self.assertFalse(
            any(
                t.name.startswith("itgpt-song-prefetch") and t.is_alive()
                for t in threading.enumerate()
            )
        )

    def test_lazy_dual_ssl_ssd_cache_advises_dontneed_on_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=1)
            beat_dir = root / "ssd"
            beat_dir.mkdir()
            beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            loaders = []
            ssd_paths = []
            for idx in range(2):
                audio_key = root / f"song_{idx}.ogg"
                prim_p = audio_key.with_suffix(".mert.npy")
                sec_p = audio_key.with_suffix(".muq.npy")
                np.save(prim_p, np.full((120, 4), float(idx + 1), dtype=np.float16))
                np.save(sec_p, np.full((120, 4), float(idx + 10), dtype=np.float16))
                loaders.append(
                    datasets._make_lazy_dual_ssl_loader(
                        cache=cache,
                        song_key=f"0:pack/s{idx}#t0",
                        audio_key=str(audio_key),
                        beat_times=beat_times,
                        n_frames=8,
                        primary_cache_suffix=".mert.npy",
                        secondary_cache_suffix=".muq.npy",
                        mert_cache_dtype="float16",
                        beat_cache_dir=beat_dir,
                    )
                )
                ssd_paths.append(loaders[-1]._lazy_ssd_path)  # type: ignore[attr-defined]

            dontneed_paths: list[pathlib.Path] = []
            with (
                mock.patch.object(
                    ddcl_datasets,
                    "_read_system_ram_gib",
                    return_value=52.0,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_dataset_cache,
                    "advise_file_dontneed",
                    side_effect=lambda p: (
                        dontneed_paths.append(pathlib.Path(p)) or True
                    ),
                    autospec=True,
                ),
            ):
                arr0 = loaders[0](2)
                self.assertIsInstance(arr0, np.memmap)
                self.assertEqual(arr0.shape, (2, 8, 8))
                self.assertTrue(ssd_paths[0].is_file())
                # Evict song 0 by loading song 1 from cold source, then reload song 0 from SSD.
                _ = loaders[1](2)
                dontneed_after_build = list(dontneed_paths)
                dontneed_paths.clear()
                arr0_ssd = loaders[0](2)

            self.assertIsInstance(arr0_ssd, np.memmap)
            np.testing.assert_array_equal(arr0_ssd, arr0)
            # Both source .mert/.muq files and evicted SSD memmaps are advised DONTNEED
            # unconditionally so OS page-cache bloat never stalls high-RAM hosts.
            self.assertTrue(
                any(
                    p.suffix == ".npy" and p.parent == root
                    for p in dontneed_after_build
                )
            )
            self.assertIn(ssd_paths[0], dontneed_after_build)
            self.assertIn(ssd_paths[1], dontneed_paths)

            # On constrained-RAM hosts (<=20 GiB), evicting a memmap also advises DONTNEED.
            constrained_dontneed: list[pathlib.Path] = []
            with (
                mock.patch.object(
                    ddcl_datasets,
                    "_read_system_ram_gib",
                    return_value=15.0,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_dataset_cache,
                    "advise_file_dontneed",
                    side_effect=lambda p: (
                        constrained_dontneed.append(pathlib.Path(p)) or True
                    ),
                    autospec=True,
                ),
            ):
                _ = loaders[1](2)
            self.assertIn(ssd_paths[0], constrained_dontneed)

    def test_lazy_dual_ssl_loader_skips_ssd_write_when_disk_free_below_floor(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            cache = ddcl_datasets.LazyMertBeatCache(max_songs=2)
            beat_dir = root / "ssd"
            beat_dir.mkdir()
            beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            audio_key = root / "song_0.ogg"
            np.save(
                audio_key.with_suffix(".mert.npy"),
                np.ones((120, 4), dtype=np.float16),
            )
            np.save(
                audio_key.with_suffix(".muq.npy"),
                np.ones((120, 4), dtype=np.float16),
            )
            loader = datasets._make_lazy_dual_ssl_loader(
                cache=cache,
                song_key="0:pack/s0#t0",
                audio_key=str(audio_key),
                beat_times=beat_times,
                n_frames=8,
                primary_cache_suffix=".mert.npy",
                secondary_cache_suffix=".muq.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=beat_dir,
            )
            low_usage = types.SimpleNamespace(
                free=ddcl_dataset_cache.MIN_BEAT_CACHE_FREE_BYTES - 1
            )
            with mock.patch("shutil.disk_usage", return_value=low_usage, autospec=True):
                out = loader(2)
            self.assertEqual(out.shape, (2, 8, 8))
            self.assertEqual(out.dtype, np.float16)
            self.assertEqual(list(beat_dir.glob("*.npy")), [])

    def test_resolve_song_prefetch_workers_scales_with_batch_size_and_cpus(
        self,
    ) -> None:
        with mock.patch("os.cpu_count", return_value=12, autospec=True):
            self.assertEqual(datasets._resolve_song_prefetch_workers(1), 1)
            self.assertEqual(datasets._resolve_song_prefetch_workers(2), 2)
            self.assertEqual(datasets._resolve_song_prefetch_workers(4), 4)
            self.assertEqual(datasets._resolve_song_prefetch_workers(8), 4)
        with mock.patch("os.cpu_count", return_value=1, autospec=True):
            self.assertEqual(datasets._resolve_song_prefetch_workers(4), 1)


if __name__ == "__main__":
    unittest.main()
