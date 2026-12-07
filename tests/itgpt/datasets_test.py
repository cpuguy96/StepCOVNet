from __future__ import annotations

import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import config, constants, datasets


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
            "stepcovnet.ddcl.datasets.load_split_charts",
            return_value=[chart],
        ) as mock_load:
            loaded = datasets.load_split_charts(dataset_config, "train")
        self.assertEqual(loaded, [chart])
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
                ddcl_datasets, "load_split_charts", return_value=[c0, c1, c2]
            ),
            mock.patch.object(
                ddcl_datasets,
                "list_split_sources",
                return_value=[("data/final_data", [entry, entry, entry])],
            ),
            mock.patch.object(
                ddcl_datasets.features,
                "validate_dual_ssl_features",
                return_value=((100, 1024), (100, 1024)),
            ),
            mock.patch.object(
                ddcl_datasets, "resolve_beat_mert_cache_dir", return_value=None
            ),
            mock.patch.object(training_index, "song_key", return_value="pack/song"),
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


if __name__ == "__main__":
    unittest.main()
