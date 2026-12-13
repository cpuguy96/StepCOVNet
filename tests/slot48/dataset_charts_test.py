from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.baselines.ddcl import config
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import dataset_charts, datasets


class DatasetChartsModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in dataset_charts.__all__))
        for sym in dataset_charts.__all__:
            self.assertTrue(hasattr(dataset_charts, sym), msg=sym)
            self.assertTrue(hasattr(datasets, sym), msg=sym)

    def test_load_split_charts_empty_root_raises(self) -> None:
        cfg = config.DdclDatasetConfig(
            data_root="/nonexistent/ddcl_root",
            training_index_path="/nonexistent/training_index.json",
        )
        with self.assertRaises((FileNotFoundError, ValueError)):
            dataset_charts.load_split_charts(cfg, "val")
        self.assertEqual(np.zeros((2, 2)).shape, (2, 2))

    def test_load_ddcl_chart_active_hold_and_jump_slots(self) -> None:
        # 120 BPM => 0.5 s/beat.
        # Beats:
        #   0.0: "2000" -> hold start on panel 0 (slot 0)
        #   0.5: "0101" -> pure jump inside active hold (beat 0, slot 24)
        #   1.0: "3000" -> hold end on panel 0 (beat 1, slot 0)
        #   1.5: "4100" -> roll start + tap on same row (beat 1, slot 24; NOT pure jump)
        #   2.0: "0030" -> unpaired tail on panel 2 (ignored)
        #   2.5: "3000" -> roll end on panel 0 (beat 2, slot 24)
        #   3.0: "1010" -> pure jump outside hold (beat 3, slot 0)
        #   3.5: "0200" -> unclosed hold start at end (beat 3, slot 24; no active tail)
        arrows = ["2000", "0101", "3000", "4100", "0030", "3000", "1010", "0200"]
        times = [0.25 * i for i in range(len(arrows))]
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="test_bundle",
            normalized_id="hold_jump_song",
            source_pack_relpath="test_bundle",
            source_simfile="hold_jump_song.sm",
            metadata=prep_models.SimfileMetadata(
                title="HoldJump",
                artist="Artist",
                subtitle="",
                music_filename="hold_jump_song.ogg",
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
                        meter=9,
                        chart_name="",
                        credit="",
                        num_steps=len(arrows),
                    ),
                    times_sec=times,
                    arrow_rows=arrows,
                    column_codes=[0] * len(arrows),
                )
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename="hold_jump_song.ogg",
            audio_source="music_tag",
            audio_resolved_relpath="hold_jump_song.ogg",
            warnings=[],
        )
        entry = training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="test_bundle",
            normalized_id="hold_jump_song",
            chart_index=0,
            output_relpath="test_bundle/hold_jump_song",
            difficulty="hard",
            meter=9,
            num_steps=len(arrows),
            audio_relpath="test_bundle/hold_jump_song/hold_jump_song.ogg",
            chart_relpath="test_bundle/hold_jump_song/hold_jump_song.chart.json",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            sdir = root / "test_bundle" / "hold_jump_song"
            sdir.mkdir(parents=True)
            (sdir / "hold_jump_song.ogg").write_bytes(b"fake")
            spec = np.zeros((250, 80, 3), dtype=np.float32)
            chart = dataset_charts.load_ddcl_chart(
                entry,
                str(root),
                memlen=0,
                cache_features=False,
                spec=spec,
                pack=pack,
            )

        assert chart.hold_start_slots is not None
        assert chart.hold_end_slots is not None
        assert chart.active_hold_slots is not None
        assert chart.jump_slots is not None
        self.assertEqual(chart.active_hold_slots.shape, (4, 48))
        self.assertEqual(chart.active_hold_slots.dtype, np.float32)
        self.assertEqual(chart.jump_slots.shape, (4, 48))
        self.assertEqual(chart.jump_slots.dtype, np.float32)

        # hold_start includes both "2" and "4"
        self.assertEqual(float(chart.hold_start_slots[0, 0]), 1.0)
        self.assertEqual(float(chart.hold_start_slots[1, 24]), 1.0)
        self.assertEqual(float(chart.hold_start_slots[3, 24]), 1.0)
        self.assertEqual(float(chart.hold_start_slots.sum()), 3.0)

        # active_hold is strictly inside (0, 48) and (72, 120); endpoints & unclosed tail excluded.
        expected_active = np.zeros((4 * 48,), dtype=np.float32)
        expected_active[1:48] = 1.0
        expected_active[73:120] = 1.0
        np.testing.assert_array_equal(
            chart.active_hold_slots, expected_active.reshape((4, 48))
        )

        # jump_slots marks pure jumps only (excludes "4100" which has a hold/roll start)
        expected_jumps = np.zeros((4, 48), dtype=np.float32)
        expected_jumps[0, 24] = 1.0
        expected_jumps[3, 0] = 1.0
        np.testing.assert_array_equal(chart.jump_slots, expected_jumps)

    def test_load_ddcl_chart_overlapping_panel_holds(self) -> None:
        # Overlapping holds on panel 0 (0.0 -> 1.0) and panel 1 (0.5 -> 1.5).
        arrows = ["2000", "0200", "3000", "0300"]
        times = [0.0, 0.25, 0.5, 0.75]
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="test_bundle",
            normalized_id="overlap_holds",
            source_pack_relpath="test_bundle",
            source_simfile="overlap_holds.sm",
            metadata=prep_models.SimfileMetadata(
                title="Overlap",
                artist="Artist",
                subtitle="",
                music_filename="overlap_holds.ogg",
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
                        num_steps=len(arrows),
                    ),
                    times_sec=times,
                    arrow_rows=arrows,
                    column_codes=[0] * len(arrows),
                )
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename="overlap_holds.ogg",
            audio_source="music_tag",
            audio_resolved_relpath="overlap_holds.ogg",
            warnings=[],
        )
        entry = training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="test_bundle",
            normalized_id="overlap_holds",
            chart_index=0,
            output_relpath="test_bundle/overlap_holds",
            difficulty="hard",
            meter=8,
            num_steps=len(arrows),
            audio_relpath="test_bundle/overlap_holds/overlap_holds.ogg",
            chart_relpath="test_bundle/overlap_holds/overlap_holds.chart.json",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            chart = dataset_charts.load_ddcl_chart(
                entry,
                tmpdir,
                memlen=0,
                cache_features=False,
                spec=np.zeros((150, 80, 3), dtype=np.float32),
                pack=pack,
            )
        assert chart.active_hold_slots is not None
        expected = np.zeros((2 * 48,), dtype=np.float32)
        expected[1:48] = 1.0  # panel 0: (0, 48)
        expected[25:72] = 1.0  # panel 1: (24, 72)
        np.testing.assert_array_equal(
            chart.active_hold_slots, expected.reshape((2, 48))
        )
