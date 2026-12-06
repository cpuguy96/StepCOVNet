"""Tests for ``stepcovnet.selection.datasets.loader`` and ``audio``."""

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
from stepcovnet.selection import config, constants, datasets
from tests.selection._fixtures import _arrow_code, _write_synthetic_selection_dataset


class SelectionDatasetsLoaderAndAudioTest(unittest.TestCase):
    """Dataset split loading, bundle/source filtering, and MERT audio loading."""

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
            charts_inc = datasets.load_selection_split(ds_inc, split="train")
            self.assertEqual(
                [c.song_key for c in charts_inc],
                ["itl_online_2026/song_0", "vocaloid_project_pad_pack_4th/song_1"],
            )

            ds_exc = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                exclude_bundles=("mizuki_s_simfiles",),
            )
            charts_exc = datasets.load_selection_split(ds_exc, split="train")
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
            charts_both = datasets.load_selection_split(ds_both, split="train")
            self.assertEqual(
                [c.song_key for c in charts_both], ["itl_online_2026/song_0"]
            )

            ds_empty = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                include_bundles=("nonexistent_pack",),
            )
            with self.assertRaises(ValueError):
                datasets.load_selection_split(ds_empty, split="train")

            # Test exclude_difficulties (case-insensitive) and exclude_normalized_ids
            # Add an "edit" chart on song_0 alongside its "hard" chart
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
            charts_filtered = datasets.load_selection_split(ds_filtered, split="train")
            self.assertEqual(
                [(c.song_key, c.difficulty) for c in charts_filtered],
                [("itl_online_2026/song_0", "hard")],
            )
            self.assertEqual(
                config.SelectionDatasetConfig.from_dict(
                    ds_filtered.as_dict()
                ).as_dict(),
                ds_filtered.as_dict(),
            )

    def test_extra_sources_merges_multiple_roots_without_collision_and_filters(self):
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json",
                extra_sources=(("only_one",),),  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json",
                extra_sources=(("idx2.json", "   "),),
            )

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

            # Intentionally collide ("pack", "shared_song") across root_a and root_b!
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
            # JSON & dict roundtrip preserves extra_sources
            cfg_json = root / "multi_src.json"
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(),
                run=config.SelectionRunConfig(),
            )
            exp.to_json(cfg_json)
            reloaded = config.SelectionExperimentConfig.from_json(cfg_json)
            self.assertEqual(reloaded.as_dict(), exp.as_dict())
            self.assertEqual(
                reloaded.dataset.extra_sources, ((str(idx_b), str(root_b)),)
            )

            charts = datasets.load_selection_split(reloaded.dataset, split="train")
            self.assertEqual(len(charts), 3)
            self.assertEqual(
                [(c.song_key, c.bpm) for c in charts],
                [
                    ("pack/shared_song", 120.0),
                    ("pack/only_a", 140.0),
                    ("pack/shared_song", 180.0),
                ],
            )
            self.assertTrue(charts[0].audio_path.startswith(str(root_a)))
            self.assertTrue(charts[2].audio_path.startswith(str(root_b)))
            aud0 = charts[0].load_song_audio()
            aud2 = charts[2].load_song_audio()
            assert aud0 is not None and aud2 is not None
            self.assertAlmostEqual(float(aud0[0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(aud2[0, 0]), 3.0, places=3)

            # max_train_songs caps across merged (root, song) entries
            ds_cap = dataclasses.replace(reloaded.dataset, max_train_songs=2)
            charts_cap = datasets.load_selection_split(ds_cap, split="train")
            self.assertEqual(len(charts_cap), 2)

    def test_mert_mirror_dir_and_posix_mmap_zero_copy(self) -> None:
        """STEPCOVNET_MERT_MIRROR_DIR resolves float16 2D MERT via read-only mmap."""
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
                charts = datasets.load_selection_split(ds_cfg, split="train")
                aud = charts[0].load_song_audio()
                assert aud is not None
                self.assertEqual(aud.dtype, np.float16)
                self.assertEqual(aud.ndim, 2)
                self.assertFalse(aud.flags.writeable)
                if os.name == "posix":
                    self.assertIsInstance(aud, np.memmap)
                win = datasets.gather_step_audio_windows(
                    aud, charts[0].times_sec[:8], radius=2
                )
                self.assertEqual(win.dtype, np.float16)
                self.assertEqual(win.shape, (8, 5, constants.MERT_DIM))
            finally:
                if old_env is None:
                    os.environ.pop("STEPCOVNET_MERT_MIRROR_DIR", None)
                else:
                    os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = old_env

    def test_mert_load_avoids_mmap_for_float32_and_3d_cast(self) -> None:
        """float32 2D and 3D .mert.npy caches load sequentially when casting to float16."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            train_npy = root / "pack" / "song_train" / "song_train.mert.npy"
            val_npy = root / "pack" / "song_val" / "song_val.mert.npy"
            train_expected = np.load(train_npy).astype(np.float16)

            # Overwrite val with a 3D (frames, layers, dim) float32 array.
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
            train_charts = datasets.load_selection_split(ds_cfg, split="train")
            val_charts = datasets.load_selection_split(ds_cfg, split="val")

            aud_train = train_charts[0].load_song_audio()
            aud_val = val_charts[0].load_song_audio()
            assert aud_train is not None and aud_val is not None
            self.assertNotIsInstance(aud_train, np.memmap)
            self.assertNotIsInstance(aud_val, np.memmap)
            self.assertEqual(aud_train.dtype, np.float16)
            self.assertEqual(aud_val.dtype, np.float16)
            self.assertEqual(aud_train.ndim, 2)
            self.assertEqual(aud_val.ndim, 2)
            self.assertFalse(aud_train.flags.writeable)
            self.assertFalse(aud_val.flags.writeable)
            np.testing.assert_array_equal(aud_train, train_expected)
            np.testing.assert_allclose(aud_val, val_expected, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
