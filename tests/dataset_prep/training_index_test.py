from __future__ import annotations

import contextlib
import importlib.util
import json
import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    config,
    constants,
    pairing,
    pipeline,
    training_index,
    training_loader,
)
from stepcovnet.stage2 import config as selection_config

_FIXTURES_ROOT = (
    pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "dataset_prep"
)


class TrainingIndexTest(unittest.TestCase):
    @contextlib.contextmanager
    def _prepared_output(self, bundle_dir: str):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = pathlib.Path(tmpdir) / "out"
            prep = config.PrepConfig(
                input_dir=str(_FIXTURES_ROOT / bundle_dir),
                output_dir=str(out_dir),
                overwrite=True,
            )
            pipeline.run_preprocess(prep)
            yield out_dir

    def test_build_assigns_all_charts_for_song_to_same_split(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            index = training_index.build_training_index(
                out_dir,
                val_fraction=0.5,
                seed=7,
            )
            splits = {
                training_index.song_key(
                    entry.normalized_bundle, entry.normalized_id
                ): entry.split
                for entry in index.entries
            }
            self.assertEqual(len(index.entries), 2)
            self.assertEqual(len(set(splits.values())), 1)

    def test_save_load_round_trip(self):
        with self._prepared_output("itl_challenge_ssc") as out_dir:
            built = training_index.build_training_index(
                out_dir, val_fraction=0.0, seed=1
            )
            path = training_index.save_training_index(built)
            loaded = training_index.load_training_index(path)
            self.assertEqual(loaded.counts.rows[training_index.SPLIT_TRAIN], 1)
            self.assertEqual(loaded.counts.rows[training_index.SPLIT_VAL], 0)
            self.assertEqual(len(loaded.entries), 1)

    def test_list_training_samples_filters_by_split(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            training_index.save_training_index(
                training_index.build_training_index(
                    out_dir,
                    val_fraction=0.0,
                    seed=3,
                )
            )
            train_samples = pairing.list_training_samples(out_dir, split="train")
            val_samples = pairing.list_training_samples(out_dir, split="val")
            all_samples = pairing.list_training_samples(out_dir)
            self.assertEqual(len(train_samples), 2)
            self.assertEqual(len(val_samples), 0)
            self.assertEqual(len(all_samples), 2)

    def test_list_training_samples_accepts_index_file_path(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            index_path = training_index.save_training_index(
                training_index.build_training_index(
                    out_dir,
                    val_fraction=0.0,
                    seed=9,
                )
            )
            from_index = pairing.list_training_samples(str(index_path), split="train")
            from_dir = pairing.list_training_samples(out_dir, split="train")
            self.assertEqual(from_index, from_dir)
            self.assertEqual(len(from_index), 2)

    def test_manifest_split_enabled_requires_same_root(self):
        with self._prepared_output("itl_challenge_ssc") as out_dir:
            training_index.save_training_index(
                training_index.build_training_index(out_dir, val_fraction=0.0, seed=1)
            )
            self.assertTrue(training_index.manifest_split_enabled(out_dir, out_dir))
            with tempfile.TemporaryDirectory() as other:
                self.assertFalse(training_index.manifest_split_enabled(out_dir, other))

    def test_validate_rejects_mixed_splits_for_one_song(self):
        entry_train = training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b",
            normalized_id="song",
            chart_index=0,
            output_relpath="b/song",
            difficulty="easy",
            meter=1,
            num_steps=1,
            audio_relpath="b/song/song.ogg",
            chart_relpath="b/song/song.chart.json",
        )
        entry_val = training_index.TrainingIndexEntry(
            split="val",
            normalized_bundle="b",
            normalized_id="song",
            chart_index=1,
            output_relpath="b/song",
            difficulty="hard",
            meter=9,
            num_steps=2,
            audio_relpath="b/song/song.ogg",
            chart_relpath="b/song/song.chart.json",
        )
        index = training_index.TrainingIndex(
            schema_version=1,
            output_dir="/tmp/out",
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=1,
            val_fraction=0.5,
            created_at="2026-01-01T00:00:00Z",
            counts=training_index.TrainingIndexCounts(
                songs={"train": 1, "val": 0},
                rows={"train": 1, "val": 1},
            ),
            entries=[entry_train, entry_val],
        )
        errors = training_index.validate_training_index(index)
        self.assertTrue(any("mixed splits" in err for err in errors))

    def test_assign_stratified_song_splits_reproducible(self):
        songs = {"bundle_a": ["s1", "s2", "s3", "s4"]}
        first = training_index.assign_stratified_song_splits(
            songs,
            val_fraction=0.25,
            seed=99,
        )
        second = training_index.assign_stratified_song_splits(
            songs,
            val_fraction=0.25,
            seed=99,
        )
        self.assertEqual(first, second)
        self.assertEqual(sum(split == "val" for split in first.values()), 1)

    def test_rows_for_split_matches_discover_count(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            index = training_index.build_training_index(
                out_dir, val_fraction=0.5, seed=5
            )
            training_index.save_training_index(index)
            train_rows = training_index.rows_for_split(out_dir, "train")
            val_rows = training_index.rows_for_split(out_dir, "val")
            self.assertEqual(
                len(train_rows) + len(val_rows),
                len(training_loader.discover_training_rows(out_dir)),
            )

    def test_written_json_has_schema_version(self):
        with self._prepared_output("itl_challenge_ssc") as out_dir:
            path = training_index.save_training_index(
                training_index.build_training_index(out_dir, val_fraction=0.0, seed=1)
            )
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["split_policy"], "stratified_song_v1")
            self.assertIn("counts", payload)
            self.assertIn("entries", payload)

    def test_build_training_index_subset_rejects_excess_rows(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            path = training_index.save_training_index(
                training_index.build_training_index(out_dir, val_fraction=0.0, seed=1)
            )
            with self.assertRaises(ValueError):
                training_index.build_training_index_subset(
                    path,
                    train_rows=99,
                    val_rows=1,
                )

    def test_build_training_index_subset_samples_fixed_counts(self):
        index_path = pathlib.Path("data/final_data/training_index.json")
        if not index_path.is_file():
            self.skipTest("requires local data/final_data/training_index.json")
        subset = training_index.build_training_index_subset(
            index_path,
            train_rows=50,
            val_rows=100,
            seed=42,
        )
        self.assertEqual(len(subset.entries), 150)
        self.assertEqual(subset.counts.rows[training_index.SPLIT_TRAIN], 50)
        self.assertEqual(subset.counts.rows[training_index.SPLIT_VAL], 100)
        self.assertIn(training_index.SUBSET_POLICY_LADDER_V1, subset.split_policy)


class TrainingIndexSubsetLadderTest(unittest.TestCase):
    """Guarantees the AR scaling ladder depends on (docs/research/archive/AR_SCALING_LADDER.md § 3)."""

    @staticmethod
    def _entry(split: str, position: int) -> training_index.TrainingIndexEntry:
        song = f"{split}{position:04d}"
        return training_index.TrainingIndexEntry(
            split=split,
            normalized_bundle="bundle",
            normalized_id=song,
            chart_index=0,
            output_relpath=f"bundle/{song}",
            difficulty="hard",
            meter=9,
            num_steps=100,
            audio_relpath=f"bundle/{song}/{song}.ogg",
            chart_relpath=f"bundle/{song}/{song}.chart.json",
        )

    @contextlib.contextmanager
    def _source_manifest(self, train_rows: int, val_rows: int):
        entries = [
            self._entry(training_index.SPLIT_TRAIN, i) for i in range(train_rows)
        ] + [self._entry(training_index.SPLIT_VAL, i) for i in range(val_rows)]
        index = training_index.TrainingIndex(
            schema_version=constants.SCHEMA_VERSION,
            output_dir="/tmp/out",
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=val_rows / (train_rows + val_rows),
            created_at="2026-01-01T00:00:00Z",
            counts=training_index.TrainingIndexCounts(
                songs={"train": train_rows, "val": val_rows},
                rows={"train": train_rows, "val": val_rows},
            ),
            entries=entries,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            yield training_index.save_training_index(
                index,
                pathlib.Path(tmpdir) / "training_index.json",
            )

    @staticmethod
    def _keys(subset: training_index.TrainingIndex, split: str) -> list[str]:
        return [entry.normalized_id for entry in subset.entries if entry.split == split]

    def test_val_rows_are_identical_across_train_sizes(self):
        with self._source_manifest(400, 60) as source:
            val_draws = [
                self._keys(
                    training_index.build_training_index_subset(
                        source,
                        train_rows=train_rows,
                        val_rows=20,
                        seed=42,
                    ),
                    training_index.SPLIT_VAL,
                )
                for train_rows in (10, 50, 200, 300)
            ]
        for draw in val_draws[1:]:
            self.assertEqual(draw, val_draws[0])

    def test_train_rows_nest_as_the_ladder_climbs(self):
        with self._source_manifest(400, 60) as source:
            draws = [
                set(
                    self._keys(
                        training_index.build_training_index_subset(
                            source,
                            train_rows=train_rows,
                            val_rows=20,
                            seed=42,
                        ),
                        training_index.SPLIT_TRAIN,
                    )
                )
                for train_rows in (10, 50, 200)
            ]
        self.assertTrue(draws[0] < draws[1])
        self.assertTrue(draws[1] < draws[2])

    def test_subset_records_source_digest(self):
        with self._source_manifest(40, 20) as source:
            subset = training_index.build_training_index_subset(
                source,
                train_rows=10,
                val_rows=5,
                seed=42,
            )
            self.assertEqual(
                subset.source_sha256,
                training_index.file_sha256(source),
            )
            round_tripped = training_index.load_training_index(
                training_index.save_training_index(
                    subset,
                    pathlib.Path(source).with_name("subset.json"),
                ),
            )
        self.assertEqual(round_tripped.source_sha256, subset.source_sha256)


class TrainingIndexStandardFilterTest(unittest.TestCase):
    @staticmethod
    def _entry(split: str, song: str, difficulty: str, chart_index: int = 0):
        return training_index.TrainingIndexEntry(
            split=split,
            normalized_bundle="bundle",
            normalized_id=song,
            chart_index=chart_index,
            output_relpath=f"bundle/{song}",
            difficulty=difficulty,
            meter=5,
            num_steps=10,
            audio_relpath=f"bundle/{song}/{song}.ogg",
            chart_relpath=f"bundle/{song}/{song}.chart.json",
        )

    def _save_source(self, tmpdir: str) -> pathlib.Path:
        entries = [
            self._entry("train", "song_a", "beginner", 0),
            self._entry("train", "song_a", "easy", 1),
            self._entry("train", "song_a", "edit", 2),
            self._entry("val", "song_b", "challenge", 0),
            self._entry("val", "song_b", "edit", 1),
        ]
        index = training_index.TrainingIndex(
            schema_version=constants.SCHEMA_VERSION,
            output_dir=tmpdir,
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=0.5,
            created_at="2026-01-01T00:00:00Z",
            counts=training_index._counts_from_entries(entries),
            entries=entries,
        )
        return training_index.save_training_index(
            index,
            pathlib.Path(tmpdir) / "training_index.json",
        )

    def test_filter_drops_edit_and_keeps_song_splits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = self._save_source(tmpdir)
            filtered = training_index.filter_training_index(source)
            difficulties = {entry.difficulty for entry in filtered.entries}
            self.assertEqual(difficulties, {"beginner", "easy", "challenge"})
            self.assertEqual(filtered.counts.rows["train"], 2)
            self.assertEqual(filtered.counts.rows["val"], 1)
            self.assertEqual(filtered.counts.songs["train"], 1)
            self.assertEqual(filtered.counts.songs["val"], 1)
            self.assertIn(training_index.STANDARD_POLICY_TAG, filtered.split_policy)
            self.assertEqual(
                training_index.standard_index_path(tmpdir).name,
                training_index.STANDARD_INDEX_FILENAME,
            )

    def test_filter_rejects_empty_keep_set(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = self._save_source(tmpdir)
            with self.assertRaises(ValueError):
                training_index.filter_training_index(
                    source,
                    keep_difficulties=set(),
                )

    def test_filter_rejects_empty_policy_tag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = self._save_source(tmpdir)
            with self.assertRaises(ValueError):
                training_index.filter_training_index(source, policy_tag="  ")

    def test_filter_raises_when_no_rows_remain(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = self._save_source(tmpdir)
            with self.assertRaises(ValueError):
                training_index.filter_training_index(
                    source,
                    keep_difficulties={"medium"},
                )


class PermanentHoldoutTest(unittest.TestCase):
    @staticmethod
    def _entry(
        split: str,
        song: str,
        chart_index: int = 0,
        bundle: str = "vocaloid_project_pad_pack_4th",
    ):
        return training_index.TrainingIndexEntry(
            split=split,
            normalized_bundle=bundle,
            normalized_id=song,
            chart_index=chart_index,
            output_relpath=f"{bundle}/{song}",
            difficulty="challenge",
            meter=11,
            num_steps=10,
            audio_relpath=f"{bundle}/{song}/{song}.ogg",
            chart_relpath=f"{bundle}/{song}/{song}.chart.json",
        )

    def _make_index(self, tmpdir: str) -> training_index.TrainingIndex:
        entries = [
            self._entry("train", "song_a", 0, bundle="bundle_train"),
            self._entry("train", "zombie_maker", 0, bundle="bundle_train"),
            self._entry("val", "song_b", 0, bundle="bundle_val"),
            self._entry("val", "zombie_maker", 1, bundle="bundle_val"),
        ]
        return training_index.TrainingIndex(
            schema_version=constants.SCHEMA_VERSION,
            output_dir=tmpdir,
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=0.5,
            created_at="2026-01-01T00:00:00Z",
            counts=training_index._counts_from_entries(entries),
            entries=entries,
        )

    def test_load_training_index_strips_permanent_holdouts_from_train_and_val(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = training_index.save_training_index(
                self._make_index(tmpdir),
                pathlib.Path(tmpdir) / "training_index.json",
            )
            loaded = training_index.load_training_index(path)
            self.assertEqual(
                {entry.normalized_id for entry in loaded.entries},
                {"song_a", "song_b"},
            )
            self.assertEqual(loaded.counts.songs, {"train": 1, "val": 1})
            self.assertEqual(loaded.counts.rows, {"train": 1, "val": 1})

            with_holdouts = training_index.load_training_index(
                path, include_holdouts=True
            )
            self.assertEqual(len(with_holdouts.entries), 4)
            self.assertIn(
                "zombie_maker",
                {entry.normalized_id for entry in with_holdouts.entries},
            )

    def test_rows_from_index_excludes_permanent_holdouts_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._make_index(tmpdir)
            root = pathlib.Path(tmpdir)
            default_rows = training_index.rows_from_index(index, root)
            self.assertEqual(
                {row.normalized_id for row in default_rows},
                {"song_a", "song_b"},
            )
            kept_rows = training_index.rows_from_index(
                index, root, include_holdouts=True
            )
            self.assertEqual(len(kept_rows), 4)

    def test_build_training_index_excludes_permanent_holdouts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_song = _FIXTURES_ROOT / "itl_challenge_ssc" / "[01] Golden Song"
            in_dir = pathlib.Path(tmpdir) / "in" / "pack"
            out_dir = pathlib.Path(tmpdir) / "out"
            in_dir.mkdir(parents=True)
            import shutil

            for song_name, title in (
                ("normal_song", "Normal Song"),
                ("Zombie Maker", "Zombie Maker"),
            ):
                dst = in_dir / song_name
                shutil.copytree(src_song, dst)
                ssc = dst / "chart.ssc"
                ssc.write_text(
                    ssc.read_text(encoding="utf-8").replace(
                        "#TITLE:Golden Song;", f"#TITLE:{title};"
                    ),
                    encoding="utf-8",
                )

            prep = config.PrepConfig(
                input_dir=str(pathlib.Path(tmpdir) / "in"),
                output_dir=str(out_dir),
                overwrite=True,
            )
            pipeline.run_preprocess(prep)

            index = training_index.build_training_index(
                out_dir, val_fraction=0.0, seed=1
            )
            ids = {entry.normalized_id for entry in index.entries}
            self.assertEqual(ids, {"normal_song"})

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.stage2.datasets",
    )
    def test_selection_filter_index_entries_excludes_permanent_holdouts(self):
        from stepcovnet.stage2 import datasets as selection_datasets

        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._make_index(tmpdir)
            ds_cfg = selection_config.SelectionDatasetConfig(
                training_index_path="unused",
                exclude_normalized_ids=(),
            )
            train_entries = selection_datasets._filter_index_entries(
                index, "train", ds_cfg
            )
            val_entries = selection_datasets._filter_index_entries(index, "val", ds_cfg)
            self.assertEqual(
                [entry.normalized_id for entry in train_entries], ["song_a"]
            )
            self.assertEqual([entry.normalized_id for entry in val_entries], ["song_b"])

    def test_training_index_validation_and_edge_cases(self):
        with self.assertRaises(ValueError):
            training_index.assign_stratified_song_splits(
                {"b": ["s1"]}, val_fraction=1.0, seed=1
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            with self.assertRaises(ValueError):
                training_index.build_training_index(root)
            with self.assertRaises(ValueError):
                training_index.build_training_index(root, include_holdouts=True)

            # build_training_index_subset rejects val_rows < 1 or excess val_rows.
            entry_t = self._entry("train", "s1", 0, bundle="b")
            entry_v = self._entry("val", "s2", 0, bundle="b")
            idx = training_index.TrainingIndex(
                schema_version=constants.SCHEMA_VERSION,
                output_dir=tmpdir,
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=1,
                val_fraction=0.5,
                created_at="2026-01-01T00:00:00Z",
                counts=training_index.counts_from_entries([entry_t, entry_v]),
                entries=[entry_t, entry_v],
            )
            idx_path = training_index.save_training_index(
                idx, root / "training_index.json"
            )
            with self.assertRaises(ValueError):
                training_index.build_training_index_subset(
                    idx_path, train_rows=0, val_rows=1
                )
            with self.assertRaises(ValueError):
                training_index.build_training_index_subset(
                    idx_path, train_rows=1, val_rows=5
                )
            self.assertEqual(
                training_index.unique_audio_relpaths([entry_t, entry_v]),
                {"b/s1/s1.ogg", "b/s2/s2.ogg"},
            )
            self.assertTrue(training_index.manifest_split_enabled(idx_path, idx_path))
            # rows_for_split when given a directory without index raises FileNotFoundError.
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                training_index.rows_for_split(empty, "train")

            # Validation errors surfaced by build_training_index, subset, and filter.
            import unittest.mock

            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.training_index.validate_training_index",
                    return_value=["forced"],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                training_index.build_training_index_subset(
                    idx_path, train_rows=1, val_rows=1
                )
            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.training_index.validate_training_index",
                    return_value=["forced"],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                training_index.filter_training_index(idx_path)
            import shutil

            src_song = _FIXTURES_ROOT / "itl_challenge_ssc" / "[01] Golden Song"
            in_dir = root / "in" / "pack"
            out_dir = root / "out"
            in_dir.mkdir(parents=True)
            shutil.copytree(src_song, in_dir / "song")
            pipeline.run_preprocess(
                config.PrepConfig(
                    input_dir=str(root / "in"),
                    output_dir=str(out_dir),
                    overwrite=True,
                )
            )
            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.training_index.validate_training_index",
                    return_value=["forced"],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                training_index.build_training_index(out_dir)


if __name__ == "__main__":
    unittest.main()
