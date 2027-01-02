from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import audio, loader
from tests.stage2._fixtures import _arrow_code, _write_synthetic_selection_dataset


class SelectionDatasetsLoaderTest(unittest.TestCase):
    """Dataset split loading, beat computation, filtering, and MERT audio loading."""

    def test_public_only_all_exports(self) -> None:
        from stepcovnet.stage2 import datasets

        self.assertTrue(all(not sym.startswith("_") for sym in datasets.__all__))
        for sym in datasets.__all__:
            self.assertTrue(hasattr(datasets, sym), sym)

    def test_bundle_filtering_include_and_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            entries: list[training_index.TrainingIndexEntry] = []
            bundles = (
                "itl_online_2026",
                "vocaloid_project_pad_pack_4th",
                "mizuki_s_simfiles",
            )
            rows = ["1000", "0100", "0010", "0001"] * 3
            times = [0.5 * (i + 1) for i in range(len(rows))]
            codes = [_arrow_code(r) for r in rows]
            for b_idx, bundle in enumerate(bundles):
                song_id = f"song_{b_idx}"
                song_dir = root / bundle / song_id
                song_dir.mkdir(parents=True, exist_ok=True)
                (song_dir / f"{song_id}.ogg").write_bytes(b"")
                chart = prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty="hard",
                        difficulty_kind="standard",
                        meter=10,
                        chart_name="",
                        credit="",
                        num_steps=len(rows),
                    ),
                    times_sec=times,
                    arrow_rows=rows,
                    column_codes=codes,
                )
                pack = prep_models.ParsedSongPack(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    normalized_bundle=bundle,
                    normalized_id=song_id,
                    source_pack_relpath=f"{bundle}/{song_id}",
                    source_simfile=f"{song_id}.sm",
                    metadata=prep_models.SimfileMetadata(
                        title=song_id,
                        artist="test",
                        subtitle="",
                        music_filename=f"{song_id}.ogg",
                        offset_sec=0.0,
                        initial_bpm=120.0,
                        bpm_segments=[
                            prep_models.BpmSegment(start_beat=0.0, bpm=120.0)
                        ],
                        selectable=True,
                    ),
                    charts=[chart],
                    default_chart_index=0,
                    available_charts=[],
                    audio_filename=f"{song_id}.ogg",
                    audio_source="music_tag",
                    audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                    warnings=[],
                )
                with (song_dir / f"{song_id}.chart.json").open(
                    "w", encoding="utf-8"
                ) as fh:
                    json.dump(pack.as_dict(), fh)
                entries.append(
                    training_index.TrainingIndexEntry(
                        split="train",
                        normalized_bundle=bundle,
                        normalized_id=song_id,
                        chart_index=0,
                        output_relpath=f"{bundle}/{song_id}",
                        chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                        audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                        difficulty="hard",
                        meter=10,
                        num_steps=len(rows),
                    )
                )
            idx = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.2,
                created_at="2026-11-29T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 3},
                    rows={"train": 3},
                ),
                entries=entries,
            )
            index_path = root / "training_index_standard.json"
            with index_path.open("w", encoding="utf-8") as fh:
                json.dump(dataclasses.asdict(idx), fh)

            ds_inc = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("itl_online_2026", "vocaloid_project_pad_pack_4th"),
            )
            charts_inc = loader.load_selection_split(ds_inc, split="train")
            self.assertEqual(
                [c.song_key for c in charts_inc],
                ["itl_online_2026/song_0", "vocaloid_project_pad_pack_4th/song_1"],
            )

            ds_exc = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                exclude_bundles=("mizuki_s_simfiles",),
            )
            charts_exc = loader.load_selection_split(ds_exc, split="train")
            self.assertEqual(
                [c.song_key for c in charts_exc],
                ["itl_online_2026/song_0", "vocaloid_project_pad_pack_4th/song_1"],
            )

            ds_both = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("itl_online_2026", "mizuki_s_simfiles"),
                exclude_bundles=("mizuki_s_simfiles",),
            )
            charts_both = loader.load_selection_split(ds_both, split="train")
            self.assertEqual(
                [c.song_key for c in charts_both], ["itl_online_2026/song_0"]
            )

            ds_empty = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("nonexistent_pack",),
            )
            with self.assertRaises(ValueError):
                loader.load_selection_split(ds_empty, split="train")

            song0_dir = root / "itl_online_2026" / "song_0"
            song0_pack = prep_models.load_parsed_song(root, "itl_online_2026", "song_0")
            edit_chart = prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty="edit",
                    difficulty_kind="standard",
                    meter=12,
                    chart_name="special",
                    credit="",
                    num_steps=len(rows),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=codes,
            )
            song0_pack.charts.append(edit_chart)
            with (song0_dir / "song_0.chart.json").open("w", encoding="utf-8") as fh:
                json.dump(song0_pack.as_dict(), fh)
            entries.append(
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="itl_online_2026",
                    normalized_id="song_0",
                    chart_index=1,
                    output_relpath="itl_online_2026/song_0",
                    chart_relpath="itl_online_2026/song_0/song_0.chart.json",
                    audio_relpath="itl_online_2026/song_0/song_0.ogg",
                    difficulty="edit",
                    meter=12,
                    num_steps=len(rows),
                )
            )
            with index_path.open("w", encoding="utf-8") as fh:
                json.dump(dataclasses.asdict(idx), fh)

            ds_filtered = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                exclude_bundles=("mizuki_s_simfiles",),
                exclude_difficulties=("Edit",),
                exclude_normalized_ids=("song_1",),
            )
            charts_filtered = loader.load_selection_split(ds_filtered, split="train")
            self.assertEqual(
                [(c.song_key, c.difficulty) for c in charts_filtered],
                [("itl_online_2026/song_0", "hard")],
            )

    def test_extra_sources_merges_multiple_roots_without_collision_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            root_a = root / "corpus_a"
            root_b = root / "corpus_b"
            rows = ["1000", "0100", "0010", "0001"] * 3
            times = [0.5 * (i + 1) for i in range(len(rows))]
            codes = [_arrow_code(r) for r in rows]

            def _build_corpus(
                c_root: pathlib.Path,
                specs: list[tuple[str, str, str, float, float]],
            ) -> pathlib.Path:
                entries: list[training_index.TrainingIndexEntry] = []
                for bundle, song_id, diff, bpm_val, mert_fill in specs:
                    song_dir = c_root / bundle / song_id
                    song_dir.mkdir(parents=True, exist_ok=True)
                    (song_dir / f"{song_id}.ogg").write_bytes(b"")
                    chart = prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty=diff,
                            difficulty_kind="standard",
                            meter=10,
                            chart_name="",
                            credit="",
                            num_steps=len(rows),
                        ),
                        times_sec=times,
                        arrow_rows=rows,
                        column_codes=codes,
                    )
                    pack = prep_models.ParsedSongPack(
                        schema_version=prep_constants.SCHEMA_VERSION,
                        normalized_bundle=bundle,
                        normalized_id=song_id,
                        source_pack_relpath=f"{bundle}/{song_id}",
                        source_simfile=f"{song_id}.sm",
                        metadata=prep_models.SimfileMetadata(
                            title=song_id,
                            artist="test",
                            subtitle="",
                            music_filename=f"{song_id}.ogg",
                            offset_sec=0.0,
                            initial_bpm=bpm_val,
                            bpm_segments=[
                                prep_models.BpmSegment(start_beat=0.0, bpm=bpm_val)
                            ],
                            selectable=True,
                        ),
                        charts=[chart],
                        default_chart_index=0,
                        available_charts=[],
                        audio_filename=f"{song_id}.ogg",
                        audio_source="music_tag",
                        audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                        warnings=[],
                    )
                    with (song_dir / f"{song_id}.chart.json").open(
                        "w", encoding="utf-8"
                    ) as fh:
                        json.dump(pack.as_dict(), fh)
                    mert = np.full(
                        (1000, constants.MERT_DIM), mert_fill, dtype=np.float32
                    )
                    np.save(song_dir / f"{song_id}.mert.npy", mert)
                    entries.append(
                        training_index.TrainingIndexEntry(
                            split="train",
                            normalized_bundle=bundle,
                            normalized_id=song_id,
                            chart_index=0,
                            output_relpath=f"{bundle}/{song_id}",
                            chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                            audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                            difficulty=diff,
                            meter=10,
                            num_steps=len(rows),
                        )
                    )
                idx = training_index.TrainingIndex(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    output_dir=str(c_root),
                    split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                    split_seed=42,
                    val_fraction=0.2,
                    created_at="2026-11-29T00:00:00Z",
                    counts=training_index.TrainingIndexCounts(
                        songs={"train": len(specs)},
                        rows={"train": len(specs)},
                    ),
                    entries=entries,
                )
                idx_path = c_root / "training_index_standard.json"
                with idx_path.open("w", encoding="utf-8") as fh:
                    json.dump(dataclasses.asdict(idx), fh)
                return idx_path

            idx_a = _build_corpus(
                root_a,
                [
                    ("pack", "shared_song", "hard", 120.0, 1.0),
                    ("pack", "only_a", "challenge", 140.0, 2.0),
                ],
            )
            idx_b = _build_corpus(
                root_b,
                [
                    ("pack", "shared_song", "hard", 180.0, 3.0),
                    ("mizuki_s_simfiles", "kb_song", "hard", 150.0, 4.0),
                    ("itl_online_2026", "pad_edit", "edit", 160.0, 5.0),
                ],
            )

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_a),
                data_root=str(root_a),
                extra_sources=((str(idx_b), str(root_b)),),
                audio_feature_type="mert",
                exclude_bundles=("mizuki_s_simfiles",),
                exclude_difficulties=("edit",),
            )
            charts = loader.load_selection_split(ds_cfg, split="train")
            self.assertEqual(
                [(c.song_key, c.bpm) for c in charts],
                [
                    ("pack/shared_song", 120.0),
                    ("pack/only_a", 140.0),
                    ("pack/shared_song", 180.0),
                ],
            )
            aud0 = charts[0].load_song_audio()
            aud2 = charts[2].load_song_audio()
            assert aud0 is not None and aud2 is not None
            self.assertAlmostEqual(float(aud0[0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(aud2[0, 0]), 3.0, places=3)

            ds_cap = dataclasses.replace(ds_cfg, max_train_songs=2)
            self.assertEqual(len(loader.load_selection_split(ds_cap, split="train")), 2)

    def test_mert_mirror_dir_and_posix_mmap_zero_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True
            )
            mirror_root = pathlib.Path(tmp) / "ext4_mirror"
            for src_npy in root.rglob("*.mert.npy"):
                rel = src_npy.relative_to(root)
                dst = mirror_root / root.name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                arr = np.load(src_npy)
                if arr.ndim == 3:
                    arr = arr.mean(axis=1)
                np.save(dst, arr.astype(np.float16))

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=8,
            )
            old_env = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR")
            try:
                os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = str(mirror_root)
                charts = loader.load_selection_split(ds_cfg, split="train")
                aud = charts[0].load_song_audio()
                assert aud is not None
                self.assertEqual(aud.dtype, np.float16)
                self.assertFalse(aud.flags.writeable)
                if os.name == "posix":
                    self.assertIsInstance(aud, np.memmap)
                win = audio.gather_step_audio_windows(
                    aud, charts[0].times_sec[:8], radius=2
                )
                self.assertEqual(win.shape, (8, 5, constants.MERT_DIM))
            finally:
                if old_env is None:
                    os.environ.pop("STEPCOVNET_MERT_MIRROR_DIR", None)
                else:
                    os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = old_env

    def test_mert_load_avoids_mmap_for_float32_and_3d_cast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            train_npy = root / "pack" / "song_train" / "song_train.mert.npy"
            val_npy = root / "pack" / "song_val" / "song_val.mert.npy"
            train_expected = np.load(train_npy).astype(np.float16)

            val_3d = np.stack(
                [np.load(val_npy), np.load(val_npy) * 0.5], axis=1
            ).astype(np.float32)
            np.save(val_npy, val_3d)
            val_expected = val_3d.mean(axis=1).astype(np.float16)

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=4,
            )
            train_charts = loader.load_selection_split(ds_cfg, split="train")
            val_charts = loader.load_selection_split(ds_cfg, split="val")
            aud_train = train_charts[0].load_song_audio()
            aud_val = val_charts[0].load_song_audio()
            assert aud_train is not None and aud_val is not None
            self.assertNotIsInstance(aud_train, np.memmap)
            self.assertNotIsInstance(aud_val, np.memmap)
            np.testing.assert_array_equal(aud_train, train_expected)
            np.testing.assert_allclose(aud_val, val_expected, atol=1e-2)

    def test_compute_chart_beats_segments_validation_and_empty_fallbacks(self) -> None:
        np.testing.assert_array_equal(
            loader._compute_chart_beats(
                np.empty(0, dtype=np.float64),
                0.0,
                [prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
            ),
            np.zeros(0, dtype=np.float64),
        )
        with self.assertRaises(ValueError):
            loader._compute_chart_beats(np.array([0.5]), 0.0, [])
        with self.assertRaises(ValueError):
            loader._compute_chart_beats(
                np.array([0.5]), 0.0, [prep_models.BpmSegment(start_beat=0.0, bpm=0.0)]
            )
        with self.assertRaises(ValueError):
            loader._compute_chart_beats(
                np.array([0.5, 5.0]),
                0.0,
                [
                    prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
                    prep_models.BpmSegment(start_beat=4.0, bpm=-60.0),
                ],
            )
        # Piecewise multi-BPM + #OFFSET: beats 0..4 at 120 BPM (2.0s), then 240 BPM (4 beats/sec).
        beats = loader._compute_chart_beats(
            np.array([-0.5, 1.0, 2.0, 2.5]),
            0.0,
            [
                prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
                prep_models.BpmSegment(start_beat=4.0, bpm=240.0),
            ],
        )
        np.testing.assert_allclose(beats, [0.0, 2.0, 4.0, 6.0], atol=1e-6)

    def test_limit_songs_and_all_empty_charts_and_audio_loader_errors(self) -> None:
        bad_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json", audio_feature_type="none"
        )
        object.__setattr__(bad_cfg, "audio_feature_type", "invalid")
        fake_loader = loader._make_song_audio_loader(
            pathlib.Path("x.ogg"),
            "pack/x",
            bad_cfg,
            pathlib.Path(),
            audio._SongAudioCache(max_songs=2),
        )
        with self.assertRaises(ValueError):
            fake_loader()

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            # Corrupt the chart JSON on val song to 0 steps + empty bpm_segments to trigger skip & empty check.
            val_json = root / "pack" / "song_val" / "song_val.chart.json"
            raw = json.loads(val_json.read_text(encoding="utf-8"))
            raw["charts"][0]["times_sec"] = []
            raw["charts"][0]["arrow_rows"] = []
            raw["charts"][0]["column_codes"] = []
            val_json.write_text(json.dumps(raw), encoding="utf-8")

            ds_val = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
            )
            with self.assertRaises(ValueError):
                loader.load_selection_split(ds_val, split="val")

            # Empty bpm_segments fallback uses metadata.initial_bpm and audio_feature_type="none" works.
            tr_json = root / "pack" / "song_train" / "song_train.chart.json"
            tr_raw = json.loads(tr_json.read_text(encoding="utf-8"))
            tr_raw["metadata"]["bpm_segments"] = []
            tr_json.write_text(json.dumps(tr_raw), encoding="utf-8")
            tr_charts = loader.load_selection_split(ds_val, split="train")
            self.assertEqual(len(tr_charts), 1)
            self.assertIsNone(tr_charts[0].load_song_audio())

    def test_dual_ssl_concat_alignment_and_legacy_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=6
            )
            tr_mert = root / "pack" / "song_train" / "song_train.mert.npy"
            val_mert = root / "pack" / "song_val" / "song_val.mert.npy"

            p_tr = np.arange(102 * 6, dtype=np.float32).reshape(102, 6) * 0.01
            s_tr = (np.arange(99 * 4, dtype=np.float32).reshape(99, 4) + 1000.0) * 0.01
            np.save(tr_mert, p_tr)
            np.save(root / "pack" / "song_train" / "song_train.muq.npy", s_tr)

            # Frame mismatch > 4 on val song (100 vs 105) must raise ValueError.
            p_val = np.ones((100, 6), dtype=np.float32)
            s_val_bad = np.ones((105, 4), dtype=np.float32)
            np.save(val_mert, p_val)
            np.save(root / "pack" / "song_val" / "song_val.muq.npy", s_val_bad)

            # Legacy parity: empty secondary suffix loads primary only and ignores mismatch.
            legacy_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                secondary_mert_file_suffix="",
            )
            leg_tr = loader.load_selection_split(legacy_cfg, split="train")[
                0
            ].load_song_audio()
            leg_val = loader.load_selection_split(legacy_cfg, split="val")[
                0
            ].load_song_audio()
            assert leg_tr is not None and leg_val is not None
            self.assertEqual(leg_tr.shape, (102, 6))
            self.assertEqual(leg_val.shape, (100, 6))

            # Dual-SSL concat slices min(F1, F2)=99 along axis=-1 in cache_dtype.
            dual_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                mert_file_suffix=".mert.npy",
                secondary_mert_file_suffix=".muq.npy",
                audio_cache_dtype="float16",
            )
            dual_tr_chart = loader.load_selection_split(dual_cfg, split="train")[0]
            dual_tr = dual_tr_chart.load_song_audio()
            assert dual_tr is not None
            self.assertEqual(dual_tr.shape, (99, 10))
            self.assertEqual(dual_tr.dtype, np.float16)
            expected = np.concatenate(
                [p_tr[:99].astype(np.float16), s_tr[:99].astype(np.float16)], axis=-1
            )
            np.testing.assert_array_equal(dual_tr, expected)
            song_loader = dual_tr_chart._song_audio_loader
            raw_cache = getattr(song_loader, "_song_audio_cache", None)
            evict_fn = getattr(song_loader, "evict", None)
            self.assertIsNotNone(raw_cache)
            self.assertTrue(callable(evict_fn))
            assert raw_cache is not None and callable(evict_fn)
            self.assertEqual(raw_cache.cached_song_count, 1)
            self.assertTrue(evict_fn())
            self.assertEqual(raw_cache.cached_song_count, 0)
            self.assertFalse(evict_fn())

            dual_val_chart = loader.load_selection_split(dual_cfg, split="val")[0]
            with self.assertRaises(ValueError):
                dual_val_chart.load_song_audio()

    def test_loader_host_ram_mirror_roll_heads_and_cache_reuse(self) -> None:
        from unittest import mock

        with mock.patch.object(
            loader.os, "sysconf", side_effect=OSError("unsupported"), autospec=True
        ):
            self.assertIsNone(loader._host_total_ram_gib())
        with mock.patch.object(loader.os, "sysconf", return_value=0, autospec=True):
            self.assertIsNone(loader._host_total_ram_gib())

        self.assertEqual(
            loader.resolve_host_capped_audio_cache_size(
                100, n_charts=5000, split="train", host_total_gib=64.0
            ),
            100,
        )
        self.assertEqual(
            loader.resolve_host_capped_audio_cache_size(
                100, n_charts=100, split="val", host_total_gib=32.0
            ),
            48,
        )
        self.assertEqual(
            loader.resolve_host_capped_audio_cache_size(
                100, n_charts=100, split="train", host_total_gib=32.0
            ),
            100,
        )
        self.assertEqual(
            loader.resolve_host_capped_audio_cache_size(
                200, n_charts=5000, split="train", host_total_gib=32.0
            ),
            96,
        )

        # TimingSegment path in _compute_chart_beats
        beats = loader._compute_chart_beats(
            np.array([0.0, 0.5]),
            0.0,
            [prep_models.TimingSegment(start_beat=0.0, start_time_sec=0.0, bpm=120.0)],
        )
        np.testing.assert_allclose(beats, [0.0, 1.0], atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=4
            )
            # Duplicate chart entry on same song + roll_heads + 1-step second chart
            tr_json = root / "pack" / "song_train" / "song_train.chart.json"
            raw = json.loads(tr_json.read_text(encoding="utf-8"))
            raw["charts"][0]["roll_heads"] = [[0, 1], [999, 1]]
            raw["charts"].append(
                {
                    "summary": {
                        "stepstype": "dance-single",
                        "difficulty": "easy",
                        "difficulty_kind": "standard",
                        "meter": 2,
                        "chart_name": "",
                        "credit": "",
                        "num_steps": 1,
                    },
                    "times_sec": [0.5],
                    "arrow_rows": ["1000"],
                    "column_codes": [64],
                }
            )
            tr_json.write_text(json.dumps(raw), encoding="utf-8")
            idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
            e_dup = dict(idx_raw["entries"][0])
            e_dup["chart_index"] = 1
            e_dup["difficulty"] = "easy"
            idx_raw["entries"].append(e_dup)
            idx_path.write_text(json.dumps(idx_raw), encoding="utf-8")

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float32",
            )
            charts = loader.load_selection_split(ds_cfg, split="train")
            self.assertEqual(len(charts), 2)
            self.assertIsNotNone(charts[0].roll_targets)
            # Mirror dir pointing elsewhere triggers ValueError and missing candidate fallback
            import types

            mirror_dir = pathlib.Path(tmp) / "mirror"
            fake_os_nt = types.SimpleNamespace(
                name="nt", environ={"STEPCOVNET_MERT_MIRROR_DIR": str(mirror_dir)}
            )
            with mock.patch.object(loader, "os", fake_os_nt):
                aud = loader._load_mert_array(
                    root / "pack" / "song_train" / "song_train.ogg",
                    features_dir="",
                    data_root=root,
                    suffix=".mert.npy",
                    cache_dtype=np.float32,
                )
            self.assertEqual(aud.shape[-1], 4)
            with (
                mock.patch.object(loader, "os", fake_os_nt),
                mock.patch.object(
                    pathlib.Path,
                    "relative_to",
                    side_effect=ValueError("outside root"),
                    autospec=True,
                ),
            ):
                aud2 = loader._load_mert_array(
                    root / "pack" / "song_train" / "song_train.ogg",
                    features_dir="",
                    data_root=root,
                    suffix=".mert.npy",
                    cache_dtype=np.float32,
                )
            self.assertEqual(aud2.shape[-1], 4)
            # Mirror hit loads from STEPCOVNET_MERT_MIRROR_DIR/<root.name>/<rel>.
            mir_file = (
                mirror_dir
                / "final_data"
                / "pack"
                / "song_train"
                / "song_train.mert.npy"
            )
            mir_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(mir_file, np.full((10, 4), 7.0, dtype=np.float32))
            with mock.patch.object(loader, "os", fake_os_nt):
                aud3 = loader._load_mert_array(
                    root / "pack" / "song_train" / "song_train.ogg",
                    features_dir="",
                    data_root=root,
                    suffix=".mert.npy",
                    cache_dtype=np.float32,
                )
            np.testing.assert_allclose(aud3, 7.0)

            # Slow-mmap path skips mmap_mode="r" and preserves fp16/widens via fp16_ops.
            song_ogg = root / "pack" / "song_train" / "song_train.ogg"
            f16_file = song_ogg.with_suffix(".mert.npy")
            f16_data = np.full((10, 4), 2.5, dtype=np.float16)
            np.save(f16_file, f16_data)
            load_calls: list[object] = []
            real_np_load = loader.np.load

            def _spy_load(path, *args, **kwargs):
                load_calls.append(kwargs.get("mmap_mode"))
                return real_np_load(path, *args, **kwargs)

            with (
                mock.patch.object(loader.os, "name", "posix"),
                mock.patch.object(
                    loader.fp16_ops,
                    "is_slow_mmap_path",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    loader.np, "load", side_effect=_spy_load, autospec=True
                ),
            ):
                loaded_f16 = loader._load_mert_array(
                    song_ogg,
                    features_dir="",
                    data_root=root,
                    suffix=".mert.npy",
                    cache_dtype=np.float16,
                )
                loaded_f32 = loader._load_mert_array(
                    song_ogg,
                    features_dir="",
                    data_root=root,
                    suffix=".mert.npy",
                    cache_dtype=np.float32,
                )
            self.assertEqual(load_calls, [None, None])
            self.assertEqual(loaded_f16.dtype, np.float16)
            self.assertEqual(loaded_f32.dtype, np.float32)
            self.assertNotIsInstance(loaded_f16, np.memmap)
            np.testing.assert_array_equal(loaded_f32, f16_data.astype(np.float32))


if __name__ == "__main__":
    unittest.main()
