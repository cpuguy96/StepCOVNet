"""Mirrored fast unit tests for ``stepcovnet.dataset_prep.index_io``."""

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
