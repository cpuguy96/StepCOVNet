"""Tests for DDCL dataset batching."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import config, constants, datasets, features


def _chart() -> datasets.DdclChart:
    n_beats = 4
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[1, 3] = 1.0
    return datasets.DdclChart(
        song_key="b/s",
        difficulty="hard",
        meter=8,
        beat_audio=np.zeros(
            (n_beats, 8, constants.N_MELS, constants.N_CHANNELS),
            dtype=np.float32,
        ),
        stream=np.zeros((n_beats, constants.STREAM_DIM), dtype=np.float32),
        slots=slots,
        memlen=1,
    )


class DdclDatasetsTest(unittest.TestCase):
    def test_sample_train_batch_shapes(self):
        rng = np.random.default_rng(0)
        inputs, labels = datasets.sample_train_batch(
            [_chart()],
            batch_size=3,
            rng=rng,
        )
        self.assertEqual(inputs["audio_fwd"].shape[0], 3)
        self.assertEqual(labels.shape, (3, constants.N_SLOTS))
        predict_inputs = datasets.chart_model_inputs(_chart())
        self.assertEqual(predict_inputs["audio_fwd"].shape[0], 4)
        batches = list(datasets.iter_window_batches(_chart(), batch_size=3))
        self.assertEqual([int(batch.shape[0]) for batch in batches], [3, 1])

    def test_windows_for_indices_rejects_empty(self):
        with self.assertRaises(ValueError):
            datasets.windows_for_indices(_chart(), np.array([], dtype=np.int64))

    def test_list_split_entries_excludes_song_ids(self):
        def entry(
            song_id: str, split: training_index.SplitName
        ) -> training_index.TrainingIndexEntry:
            return training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle="b",
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"b/{song_id}",
                difficulty="hard",
                meter=8,
                num_steps=4,
                audio_relpath=f"b/{song_id}/{song_id}.ogg",
                chart_relpath=f"b/{song_id}/{song_id}.chart.json",
            )

        index = training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir="data/final_data",
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=0.5,
            created_at="2026-10-10T00:00:00Z",
            counts=training_index.TrainingIndexCounts(
                songs={"train": 1, "val": 1},
                rows={"train": 1, "val": 1},
            ),
            entries=[entry("keep", "train"), entry("news_39", "val")],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = pathlib.Path(tmpdir) / "index.json"
            training_index.save_training_index(index, path)
            dataset_config = config.DdclDatasetConfig(
                training_index_path=str(path),
                exclude_normalized_ids=["news_39"],
            )
            kept = datasets.list_split_entries(dataset_config, "train")
            self.assertEqual([row.normalized_id for row in kept], ["keep"])
            with self.assertRaises(ValueError):
                datasets.list_split_entries(dataset_config, "val")

    def test_sample_rejects_empty(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            datasets.sample_train_batch([], batch_size=1, rng=rng)

    def test_mert_beat_resampling_and_zero_padding(self):
        mert = np.arange(200 * 4, dtype=np.float32).reshape(200, 4) - 500.0
        beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        beat_mert = features.beats_to_mert_tensor(mert, beat_times, n_frames=8)
        self.assertEqual(beat_mert.shape, (3, 8, 4))
        chart = datasets.DdclChart(
            song_key="b/s",
            difficulty="hard",
            meter=8,
            beat_audio=beat_mert,
            stream=np.zeros((3, constants.STREAM_DIM), dtype=np.float32),
            slots=np.zeros((3, constants.N_SLOTS), dtype=np.float32),
            memlen=2,
        )
        windows = datasets.windows_for_indices(chart, np.array([0], dtype=np.int64))
        self.assertEqual(windows["audio_fwd"].shape, (1, 3, 8, 4))
        # Past padding beats for MERT use 0.0 instead of negative outlier min().
        np.testing.assert_array_equal(windows["audio_fwd"][0, 0], np.zeros((8, 4)))
        np.testing.assert_array_equal(windows["audio_fwd"][0, 2], beat_mert[0])

    def test_load_split_charts_shares_mert_tensor_across_difficulties(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "bundle" / "song"
            song_dir.mkdir(parents=True)
            audio_path = song_dir / "song.ogg"
            audio_path.write_bytes(b"")
            mert = np.arange(400 * 4, dtype=np.float32).reshape(400, 4)
            np.save(song_dir / "song.mert.npy", mert)
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="bundle",
                normalized_id="song",
                source_pack_relpath="bundle/song",
                source_simfile="song.sm",
                metadata=prep_models.SimfileMetadata(
                    title="Song",
                    artist="Artist",
                    subtitle="",
                    music_filename="song.ogg",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                    selectable=True,
                ),
                charts=[
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="challenge",
                            difficulty_kind="standard",
                            meter=10,
                            chart_name="",
                            credit="",
                            num_steps=4,
                        ),
                        times_sec=[0.0, 0.5, 1.0, 1.5],
                        arrow_rows=["1000", "0100", "0010", "0001"],
                        column_codes=[64, 16, 4, 1],
                    ),
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="easy",
                            difficulty_kind="standard",
                            meter=4,
                            chart_name="",
                            credit="",
                            num_steps=2,
                        ),
                        times_sec=[0.0, 0.5],
                        arrow_rows=["1000", "0100"],
                        column_codes=[64, 16],
                    ),
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="song.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="song.ogg",
                warnings=[],
            )
            (song_dir / "song.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="bundle",
                    normalized_id="song",
                    chart_index=idx,
                    output_relpath="bundle/song",
                    difficulty=diff,
                    meter=meter,
                    num_steps=n_steps,
                    audio_relpath="bundle/song/song.ogg",
                    chart_relpath="bundle/song/song.chart.json",
                )
                for idx, diff, meter, n_steps in (
                    (0, "challenge", 10, 4),
                    (1, "easy", 4, 2),
                )
            ]
            index = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.0,
                created_at="2026-11-23T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 1, "val": 0},
                    rows={"train": 2, "val": 0},
                ),
                entries=entries,
            )
            idx_path = root / "training_index.json"
            training_index.save_training_index(index, idx_path)
            cfg = config.DdclDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                n_frames_per_beat=8,
                memlen=0,
            )
            loaded = datasets.load_split_charts(cfg, "train")
            self.assertEqual(len(loaded), 2)
            self.assertTrue(
                np.shares_memory(loaded[0].beat_audio, loaded[1].beat_audio)
            )
            np.testing.assert_array_equal(
                loaded[1].beat_audio,
                loaded[0].beat_audio[: loaded[1].n_beats],
            )

            # Lazy MERT loading matches eager bit-for-bit, shares memory per song,
            # keeps raw beat_audio empty before access, and works with corruption.
            cfg_lazy = config.DdclDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                n_frames_per_beat=8,
                memlen=0,
                lazy_mert_cache_size=1,
            )
            lazy_loaded = datasets.load_split_charts(cfg_lazy, "train")
            self.assertEqual(len(lazy_loaded), 2)
            # Raw stored array is 0-byte placeholder until accessed via property.
            self.assertEqual(
                object.__getattribute__(lazy_loaded[0], "beat_audio").size, 0
            )
            np.testing.assert_array_equal(
                lazy_loaded[0].beat_audio, loaded[0].beat_audio
            )
            np.testing.assert_array_equal(
                lazy_loaded[1].beat_audio, loaded[1].beat_audio
            )
            self.assertTrue(
                np.shares_memory(lazy_loaded[0].beat_audio, lazy_loaded[1].beat_audio)
            )
            # Replacing beat_audio (as in grounding corruption) overrides loader.
            zeroed = dataclasses.replace(
                lazy_loaded[0],
                beat_audio=np.zeros_like(lazy_loaded[0].beat_audio),
            )
            np.testing.assert_array_equal(
                zeroed.beat_audio, np.zeros_like(loaded[0].beat_audio)
            )
            # Bounded LRU cache evicts oldest song when capacity is exceeded.
            cache = datasets._LazyMertBeatCache(max_songs=1)
            calls: list[str] = []
            a1 = cache.get_or_load(
                "s1",
                lambda: (calls.append("s1"), np.ones((2, 4, 3), dtype=np.float32))[1],
            )
            a2 = cache.get_or_load(
                "s1",
                lambda: (
                    calls.append("s1_again"),
                    np.zeros((2, 4, 3), dtype=np.float32),
                )[1],
            )
            self.assertIs(a1, a2)
            self.assertEqual(calls, ["s1"])
            cache.get_or_load(
                "s2",
                lambda: (calls.append("s2"), np.full((2, 4, 3), 2.0, dtype=np.float32))[
                    1
                ],
            )
            self.assertEqual(cache.cached_song_count, 1)
            # Negative cache size and invalid mert_cache_dtype are rejected.
            with self.assertRaises(ValueError):
                config.DdclDatasetConfig(
                    training_index_path=str(idx_path),
                    lazy_mert_cache_size=-1,
                )
            with self.assertRaises(ValueError):
                config.DdclDatasetConfig(
                    training_index_path=str(idx_path),
                    mert_cache_dtype="bfloat16",
                )

            # float16 MERT host caching works for both eager and lazy loading.
            for lazy_size in (0, 2):
                cfg_fp16 = config.DdclDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    n_frames_per_beat=8,
                    memlen=0,
                    lazy_mert_cache_size=lazy_size,
                    mert_cache_dtype=constants.MERT_CACHE_DTYPE_FLOAT16,
                )
                fp16_charts = datasets.load_split_charts(cfg_fp16, "train")
                self.assertEqual(fp16_charts[0].beat_audio.dtype, np.float16)
                np.testing.assert_allclose(
                    fp16_charts[0].beat_audio.astype(np.float32),
                    loaded[0].beat_audio,
                    atol=1e-2,
                    rtol=1e-2,
                )

    def test_event_times_extra_sources_bundle_diff_filters_and_hold_slots(self) -> None:
        from stepcovnet.ddcl import slots

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            segs = [prep_models.BpmSegment(start_beat=0.0, bpm=120.0)]
            empty = slots.event_times_to_slot_matrix(
                np.zeros(0, dtype=np.float64), 0.0, segs, n_beats=4
            )
            self.assertEqual(empty.shape, (4, constants.N_SLOTS))
            self.assertEqual(float(empty.sum()), 0.0)

            hs_mat = slots.event_times_to_slot_matrix(
                np.array([0.5], dtype=np.float64), 0.0, segs, n_beats=4
            )
            self.assertEqual(hs_mat.shape, (4, constants.N_SLOTS))
            self.assertEqual(float(hs_mat.sum()), 1.0)
            self.assertEqual(float(hs_mat[1, 0]), 1.0)

            def _make_source(
                src_name: str, entries_spec: list[tuple[str, str, str, list[str]]]
            ) -> tuple[pathlib.Path, pathlib.Path]:
                src_root = root / src_name
                idx_entries: list[training_index.TrainingIndexEntry] = []
                for bundle, sid, diff, arrows in entries_spec:
                    sdir = src_root / bundle / sid
                    sdir.mkdir(parents=True, exist_ok=True)
                    np.save(
                        sdir / f"{sid}.mert_l2_6_10_16.npy",
                        np.ones((600, 1024), dtype=np.float32),
                    )
                    (sdir / f"{sid}.ogg").write_bytes(b"fake-ogg")
                    times = [0.5 * i for i in range(len(arrows))]
                    pack = prep_models.ParsedSongPack(
                        schema_version=prep_constants.SCHEMA_VERSION,
                        normalized_bundle=bundle,
                        normalized_id=sid,
                        source_pack_relpath=bundle,
                        source_simfile=f"{sid}.sm",
                        metadata=prep_models.SimfileMetadata(
                            title=sid,
                            artist="Artist",
                            subtitle="",
                            music_filename=f"{sid}.ogg",
                            offset_sec=0.0,
                            initial_bpm=120.0,
                            bpm_segments=segs,
                            selectable=True,
                        ),
                        charts=[
                            prep_models.ParsedChart(
                                summary=prep_models.ChartSummary(
                                    stepstype="dance-single",
                                    difficulty=diff,
                                    difficulty_kind="standard",
                                    meter=8,
                                    chart_name="",
                                    credit="",
                                    num_steps=len(arrows),
                                ),
                                times_sec=times,
                                arrow_rows=arrows,
                                column_codes=[64] * len(arrows),
                            )
                        ],
                        default_chart_index=0,
                        available_charts=[],
                        audio_filename=f"{sid}.ogg",
                        audio_source="music_tag",
                        audio_resolved_relpath=f"{sid}.ogg",
                        warnings=[],
                    )
                    (sdir / f"{sid}.chart.json").write_text(
                        json.dumps(pack.as_dict()), encoding="utf-8"
                    )
                    idx_entries.append(
                        training_index.TrainingIndexEntry(
                            split="train",
                            normalized_bundle=bundle,
                            normalized_id=sid,
                            chart_index=0,
                            output_relpath=f"{bundle}/{sid}",
                            difficulty=diff,
                            meter=8,
                            num_steps=len(arrows),
                            audio_relpath=f"{bundle}/{sid}/{sid}.ogg",
                            chart_relpath=f"{bundle}/{sid}/{sid}.chart.json",
                        )
                    )
                idx = training_index.TrainingIndex(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    output_dir=str(src_root),
                    split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                    split_seed=42,
                    val_fraction=0.0,
                    created_at="2026-11-29T00:00:00Z",
                    counts=training_index._counts_from_entries(idx_entries),
                    entries=idx_entries,
                )
                idx_path = src_root / "training_index.json"
                training_index.save_training_index(idx, idx_path)
                return idx_path, src_root

            p_idx, p_root = _make_source(
                "primary",
                [
                    ("itl_online_2026", "pad_a", "challenge", ["2000", "0100", "3000"]),
                    ("mizuki_s_simfiles", "kb_song", "challenge", ["1000", "0001"]),
                ],
            )
            e_idx, e_root = _make_source(
                "extra",
                [
                    ("fraxtil_orig", "pad_b", "hard", ["1000", "0200", "0300"]),
                    ("fraxtil_orig", "edit_song", "edit", ["1000", "0010"]),
                ],
            )
            cfg = config.DdclDatasetConfig(
                training_index_path=str(p_idx),
                data_root=str(p_root),
                extra_sources=[[str(e_idx), str(e_root)]],
                exclude_bundles=["mizuki_s_simfiles"],
                exclude_difficulties=["edit"],
                audio_feature_type="mert",
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                n_frames_per_beat=8,
                memlen=0,
            )
            sources = datasets.list_split_sources(cfg, "train")
            self.assertEqual(len(sources), 2)
            charts = datasets.load_split_charts(cfg, "train")
            self.assertEqual(
                [ch.song_key for ch in charts],
                ["itl_online_2026/pad_a", "fraxtil_orig/pad_b"],
            )
            assert charts[0].hold_start_slots is not None
            assert charts[0].hold_end_slots is not None
            self.assertEqual(float(charts[0].hold_start_slots.sum()), 1.0)
            self.assertEqual(float(charts[0].hold_end_slots.sum()), 1.0)
            self.assertEqual(float(charts[0].hold_start_slots[0, 0]), 1.0)
            self.assertEqual(float(charts[0].hold_end_slots[2, 0]), 1.0)

    def test_wsl_drvfs_guard_vector_resample_and_ext4_beat_cache(self) -> None:
        # 1. Windows DrvFs (/mnt/<drive>/...) detection & mmap skip on 9P.
        if os.name == "posix":
            self.assertTrue(
                features.is_windows_drvfs_path("/mnt/c/Users/test/song.mert.npy")
            )
            self.assertFalse(
                features.is_windows_drvfs_path("/home/cpuguy/song.mert.npy")
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                local_mert = pathlib.Path(tmpdir) / "song.mert.npy"
                arr = np.ones((10, 4), dtype=np.float32)
                np.save(local_mert, arr)
                with (
                    mock.patch.object(
                        features, "is_windows_drvfs_path", return_value=True
                    ),
                    mock.patch.object(np, "load", wraps=np.load) as spy_load,
                ):
                    loaded = features.load_mert_features(
                        pathlib.Path(tmpdir) / "song.ogg", mmap=True
                    )
                self.assertEqual(loaded.shape, (10, 4))
                self.assertIsNone(spy_load.call_args.kwargs.get("mmap_mode"))

        # 2. Vectorized beats_to_mert_tensor exact parity with resample_beat_mert.
        rng = np.random.default_rng(17)
        spec_3d = rng.normal(size=(250, 2, 8)).astype(np.float16)
        beat_times = np.array([0.0, 0.42, 0.89, 1.45, 2.75], dtype=np.float64)
        vec = features.beats_to_mert_tensor(spec_3d, beat_times, n_frames=12)
        loop_ref = np.stack(
            [
                features.resample_beat_mert(
                    spec_3d, float(beat_times[i]), float(beat_times[i + 1]), n_frames=12
                )
                for i in range(beat_times.size - 1)
            ],
            axis=0,
        )
        self.assertEqual(vec.dtype, np.float16)
        np.testing.assert_array_equal(vec, loop_ref)

        # 3. Ext4 beat-aligned MERT cache hits cleanly without re-reading source.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "bundle" / "song"
            song_dir.mkdir(parents=True)
            ext4_dir = root / "ext4_cache"
            audio_path = song_dir / "song.ogg"
            audio_path.write_bytes(b"")
            mert = np.arange(300 * 6, dtype=np.float32).reshape(300, 6)
            np.save(song_dir / "song.mert.npy", mert)
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="bundle",
                normalized_id="song",
                source_pack_relpath="bundle/song",
                source_simfile="song.sm",
                metadata=prep_models.SimfileMetadata(
                    title="song",
                    artist="a",
                    subtitle="",
                    music_filename="song.ogg",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                    selectable=True,
                ),
                charts=[
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="hard",
                            difficulty_kind="standard",
                            meter=8,
                            chart_name="",
                            credit="",
                            num_steps=2,
                        ),
                        times_sec=[0.0, 1.0],
                        arrow_rows=["1000", "0100"],
                        column_codes=[64, 16],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="song.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="song.ogg",
                warnings=[],
            )
            (song_dir / "song.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            idx_entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="bundle",
                    normalized_id="song",
                    chart_index=0,
                    output_relpath="bundle/song",
                    difficulty="hard",
                    meter=8,
                    num_steps=2,
                    audio_relpath="bundle/song/song.ogg",
                    chart_relpath="bundle/song/song.chart.json",
                )
            ]
            idx = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=0,
                val_fraction=0.0,
                created_at="2026-12-03T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 1, "val": 0},
                    rows={"train": 1, "val": 0},
                ),
                entries=idx_entries,
            )
            idx_path = root / "training_index.json"
            training_index.save_training_index(idx, idx_path)

            cfg = config.DdclDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                n_frames_per_beat=8,
                memlen=0,
                lazy_mert_cache_size=250,
                mert_cache_dtype=constants.MERT_CACHE_DTYPE_FLOAT16,
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_EXT4_MERT_CACHE_DIR": str(ext4_dir)},
                ),
                mock.patch.object(datasets, "_read_system_ram_gib", return_value=15.0),
            ):
                charts_1 = datasets.load_split_charts(cfg, "train")
                first_audio = charts_1[0].beat_audio.copy()
                self.assertEqual(first_audio.dtype, np.float16)
                cached_files = list(ext4_dir.glob("*.npy"))
                self.assertEqual(len(cached_files), 1)

                # Second load must read the Ext4 beat cache directly without calling load_mert_features.
                charts_2 = datasets.load_split_charts(cfg, "train")
                with mock.patch.object(
                    features,
                    "load_mert_features",
                    side_effect=AssertionError("should read Ext4 cache"),
                ):
                    second_audio = charts_2[0].beat_audio
                np.testing.assert_array_equal(second_audio, first_audio)

            # On <=20 GiB host with local-SSD cache, effective LRU size is capped at 64.
            with mock.patch.object(datasets, "_read_system_ram_gib", return_value=15.0):
                self.assertEqual(
                    datasets._effective_lazy_cache_size(250, has_ssd_cache=True), 64
                )
                self.assertEqual(
                    datasets._effective_lazy_cache_size(250, has_ssd_cache=False), 250
                )

            # Non-DrvFS Linux/Colab lazy loading automatically uses XDG_CACHE_HOME/stepcovnet/mert_beats_cache/v1.
            if os.name == "posix":
                xdg_cache = root / "xdg_cache"
                expected_v1_dir = xdg_cache / "stepcovnet" / "mert_beats_cache" / "v1"
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in (
                        "STEPCOVNET_BEAT_MERT_CACHE",
                        "STEPCOVNET_WSL_EXT4_MERT_CACHE",
                        "STEPCOVNET_BEAT_MERT_CACHE_DIR",
                        "STEPCOVNET_EXT4_MERT_CACHE_DIR",
                    )
                }
                clean_env["XDG_CACHE_HOME"] = str(xdg_cache)
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(
                        features, "is_windows_drvfs_path", return_value=False
                    ),
                    mock.patch.object(
                        datasets.shutil,
                        "disk_usage",
                        return_value=datasets.shutil._ntuple_diskusage(  # type: ignore[attr-defined]
                            100 * 1024**3, 10 * 1024**3, 90 * 1024**3
                        ),
                    ),
                    mock.patch.object(
                        datasets, "_read_system_ram_gib", return_value=12.7
                    ),
                ):
                    self.assertEqual(
                        datasets._resolve_beat_mert_cache_dir(), expected_v1_dir
                    )
                    charts_col_1 = datasets.load_split_charts(cfg, "train")
                    a1 = charts_col_1[0].beat_audio.copy()
                    self.assertEqual(len(list(expected_v1_dir.glob("*.npy"))), 1)

                    charts_col_2 = datasets.load_split_charts(cfg, "train")
                    with mock.patch.object(
                        features,
                        "load_mert_features",
                        side_effect=AssertionError("should read SSD cache"),
                    ):
                        a2 = charts_col_2[0].beat_audio
                    np.testing.assert_array_equal(a2, a1)

                    # Different beat_times/stream produces a distinct cache key.
                    p_a = datasets._beat_mert_cache_path(
                        expected_v1_dir,
                        song_key="bundle/song",
                        mert_path=song_dir / "song.mert.npy",
                        n_frames=8,
                        mert_cache_dtype="float16",
                        beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
                    )
                    p_b = datasets._beat_mert_cache_path(
                        expected_v1_dir,
                        song_key="bundle/song",
                        mert_path=song_dir / "song.mert.npy",
                        n_frames=8,
                        mert_cache_dtype="float16",
                        beat_times=np.array([0.0, 0.4, 1.0], dtype=np.float64),
                    )
                    self.assertIsNotNone(p_a)
                    self.assertIsNotNone(p_b)
                    self.assertNotEqual(p_a, p_b)

                # Opt-outs and <15 GiB disk disable automatic cache cleanly.
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "STEPCOVNET_BEAT_MERT_CACHE": "0"},
                    clear=True,
                ):
                    self.assertIsNone(datasets._resolve_beat_mert_cache_dir())
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "STEPCOVNET_WSL_EXT4_MERT_CACHE": "0"},
                    clear=True,
                ):
                    self.assertIsNone(datasets._resolve_beat_mert_cache_dir())
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(
                        features, "is_windows_drvfs_path", return_value=False
                    ),
                    mock.patch.object(
                        datasets.shutil,
                        "disk_usage",
                        return_value=datasets.shutil._ntuple_diskusage(  # type: ignore[attr-defined]
                            20 * 1024**3, 10 * 1024**3, 10 * 1024**3
                        ),
                    ),
                ):
                    self.assertIsNone(datasets._resolve_beat_mert_cache_dir())

    def test_lazy_cache_rlock_and_concurrent_ssd_beat_cache_writes(self) -> None:
        cache = datasets._LazyMertBeatCache(max_songs=2)
        self.assertIsInstance(cache._lock, type(threading.RLock()))
        with cache._lock:
            val = cache.get_or_load(
                "b/reentrant",
                lambda: np.ones((2, 4, 8), dtype=np.float16),
            )
            self.assertEqual(cache.cached_song_count, 1)
            self.assertEqual(val.shape, (2, 4, 8))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            beat_cache_dir = root / "ssd_cache"
            audio_key = root / "song"
            mert_path = audio_key.with_suffix(".mert.npy")
            raw_mert = np.arange(32 * 16, dtype=np.float32).reshape(32, 16)
            np.save(mert_path, raw_mert)
            beat_times = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)

            replace_sources: list[str] = []
            replace_lock = threading.Lock()
            orig_replace = pathlib.Path.replace

            def _spy_replace(self_path: pathlib.Path, target: pathlib.Path):
                with replace_lock:
                    replace_sources.append(str(self_path))
                return orig_replace(self_path, target)

            results: list[np.ndarray] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def _worker() -> None:
                try:
                    local_cache = datasets._LazyMertBeatCache(max_songs=2)
                    loader = datasets._make_lazy_song_loader(
                        cache=local_cache,
                        song_key="bundle/concurrent_song",
                        audio_key=str(audio_key),
                        beat_times=beat_times,
                        n_frames=8,
                        mert_cache_suffix=".mert.npy",
                        mert_cache_dtype="float16",
                        beat_cache_dir=beat_cache_dir,
                    )
                    barrier.wait(timeout=5.0)
                    arr = loader(3).copy()
                    with replace_lock:
                        results.append(arr)
                except BaseException as exc:
                    with replace_lock:
                        errors.append(exc)

            with mock.patch.object(
                pathlib.Path, "replace", autospec=True, side_effect=_spy_replace
            ):
                threads = [threading.Thread(target=_worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 4)
            for res in results[1:]:
                np.testing.assert_array_equal(res, results[0])
            self.assertTrue(
                all(
                    f".{os.getpid()}." in src and ".tmp.npy" in src
                    for src in replace_sources
                )
            )
            self.assertEqual(list(beat_cache_dir.glob(".*.tmp.npy")), [])


if __name__ == "__main__":
    unittest.main()
