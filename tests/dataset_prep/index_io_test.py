from __future__ import annotations

import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import constants, index_io, training_index


class IndexIoModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in index_io.__all__))
        for sym in index_io.__all__:
            self.assertTrue(hasattr(index_io, sym), msg=sym)
            self.assertTrue(hasattr(training_index, sym), msg=sym)

    def test_save_and_load_roundtrip(self) -> None:
        entry = index_io.TrainingIndexEntry(
            split=index_io.SPLIT_TRAIN,
            normalized_bundle="pack",
            normalized_id="song_1",
            chart_index=0,
            output_relpath="pack/song_1",
            difficulty="challenge",
            meter=10,
            num_steps=12,
            audio_relpath="pack/song_1/song.ogg",
            chart_relpath="pack/song_1/song.chart.json",
        )
        idx = index_io.TrainingIndex(
            schema_version=constants.SCHEMA_VERSION,
            output_dir="/tmp/out",
            split_policy=index_io.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=0.2,
            created_at="2026-01-01T00:00:00Z",
            counts=index_io.counts_from_entries([entry]),
            entries=[entry],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out = index_io.training_index_path(pathlib.Path(tmpdir))
            index_io.save_training_index(idx, out)
            loaded = index_io.load_training_index(out)
            self.assertEqual(loaded.counts.rows[index_io.SPLIT_TRAIN], 1)

    def test_resolve_output_dir_fallback_and_errors(self) -> None:
        entry = index_io.TrainingIndexEntry(
            split=index_io.SPLIT_TRAIN,
            normalized_bundle="pack",
            normalized_id="song_1",
            chart_index=0,
            output_relpath="pack/song_1",
            difficulty="challenge",
            meter=10,
            num_steps=12,
            audio_relpath="pack/song_1/song.ogg",
            chart_relpath="pack/song_1/song.chart.json",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            idx_path = index_io.training_index_path(root)
            idx = index_io.TrainingIndex(
                schema_version=constants.SCHEMA_VERSION,
                output_dir=str(root / "missing_output_dir"),
                split_policy=index_io.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=1,
                val_fraction=0.0,
                created_at="2026-01-01T00:00:00Z",
                counts=index_io.counts_from_entries([entry]),
                entries=[entry],
            )
            # Missing root and no name_map.json or *.chart.json raises ValueError.
            with self.assertRaises(ValueError):
                index_io.resolve_output_dir(idx, idx_path)
            # Sibling name_map.json allows fallback to index parent dir.
            (root / "name_map.json").write_text("{}", encoding="utf-8")
            self.assertEqual(index_io.resolve_output_dir(idx, idx_path), root.resolve())
            # Empty dir without training_index.json returns (None, resolved_dir).
            empty = root / "empty"
            empty.mkdir()
            self.assertEqual(
                index_io.locate_training_index(empty), (None, empty.resolve())
            )

    def test_index_from_dict_and_validate_errors(self) -> None:
        with self.assertRaises(ValueError):
            index_io.index_from_dict({})
        with self.assertRaises(ValueError):
            index_io.index_from_dict({"schema_version": 999})
        bad = index_io.TrainingIndex(
            schema_version=999,
            output_dir="/tmp/out",
            split_policy="bad_policy",
            split_seed=1,
            val_fraction=0.0,
            created_at="2026-01-01T00:00:00Z",
            counts=index_io.counts_from_entries([]),
            entries=[],
        )
        errs = index_io.validate_training_index(bad)
        self.assertTrue(any("schema_version" in e for e in errs))
        self.assertTrue(any("split_policy" in e for e in errs))
        self.assertTrue(any("empty" in e for e in errs))
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = pathlib.Path(tmpdir) / "bad_idx.json"
            bad_obj = index_io.TrainingIndex(
                schema_version=constants.SCHEMA_VERSION,
                output_dir=tmpdir,
                split_policy="bad_policy",
                split_seed=1,
                val_fraction=0.0,
                created_at="2026-01-01T00:00:00Z",
                counts=index_io.counts_from_entries([]),
                entries=[],
            )
            index_io.save_training_index(bad_obj, bad_path)
            with self.assertRaises(ValueError):
                index_io.load_training_index(bad_path)

        # Shared audio path across splits is flagged.
        e1 = index_io.TrainingIndexEntry(
            split=index_io.SPLIT_TRAIN,
            normalized_bundle="b",
            normalized_id="s1",
            chart_index=0,
            output_relpath="b/s1",
            difficulty="hard",
            meter=8,
            num_steps=1,
            audio_relpath="shared.ogg",
            chart_relpath="b/s1/s1.chart.json",
        )
        e2 = index_io.TrainingIndexEntry(
            split=index_io.SPLIT_VAL,
            normalized_bundle="b",
            normalized_id="s2",
            chart_index=0,
            output_relpath="b/s2",
            difficulty="hard",
            meter=8,
            num_steps=1,
            audio_relpath="shared.ogg",
            chart_relpath="b/s2/s2.chart.json",
        )
        overlap_idx = index_io.TrainingIndex(
            schema_version=constants.SCHEMA_VERSION,
            output_dir="/tmp/out",
            split_policy=index_io.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=1,
            val_fraction=0.5,
            created_at="2026-01-01T00:00:00Z",
            counts=index_io.counts_from_entries([e1, e2]),
            entries=[e1, e2],
        )
        self.assertTrue(
            any(
                "both splits" in e
                for e in index_io.validate_training_index(overlap_idx)
            )
        )
