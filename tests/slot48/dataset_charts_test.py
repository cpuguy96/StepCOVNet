from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet.baselines.ddcl import config
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import dataset_cache, dataset_charts, dataset_config, datasets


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
        assert chart.hold_dur_slots is not None
        self.assertEqual(chart.slots.dtype, np.uint8)
        self.assertEqual(chart.hold_start_slots.dtype, np.uint8)
        self.assertEqual(chart.hold_end_slots.dtype, np.uint8)
        assert chart.hold_dur_slots is not None
        self.assertEqual(chart.hold_start_slots.dtype, np.uint8)
        self.assertEqual(chart.hold_end_slots.dtype, np.uint8)
        self.assertEqual(chart.active_hold_slots.shape, (4, 48))
        self.assertEqual(chart.active_hold_slots.dtype, np.uint8)
        self.assertEqual(chart.jump_slots.shape, (4, 48))
        self.assertEqual(chart.jump_slots.dtype, np.uint8)
        self.assertEqual(chart.hold_dur_slots.shape, (4, 48))
        self.assertEqual(chart.hold_dur_slots.dtype, np.int8)
        self.assertEqual(chart.jump_slots.dtype, np.uint8)
        self.assertEqual(chart.hold_dur_slots.dtype, np.int8)

        # hold_start includes both "2" and "4"
        self.assertEqual(float(chart.hold_start_slots[0, 0]), 1.0)
        self.assertEqual(float(chart.hold_start_slots[1, 24]), 1.0)
        self.assertEqual(float(chart.hold_start_slots[3, 24]), 1.0)
        self.assertEqual(float(chart.hold_start_slots.sum()), 3.0)

        # active_hold is strictly inside (0, 48) and (72, 120); endpoints & unclosed tail excluded.
        expected_active = np.zeros((4 * 48,), dtype=np.uint8)
        expected_active[1:48] = 1
        expected_active[73:120] = 1
        np.testing.assert_array_equal(
            chart.active_hold_slots, expected_active.reshape((4, 48))
        )

        # jump_slots marks pure jumps only (excludes "4100" which has a hold/roll start)
        expected_jumps = np.zeros((4, 48), dtype=np.uint8)
        expected_jumps[0, 24] = 1
        expected_jumps[3, 0] = 1
        np.testing.assert_array_equal(chart.jump_slots, expected_jumps)

        # load_aux_targets=False skips all 5 aux target arrays while keeping core fields bit-exact.
        with tempfile.TemporaryDirectory() as tmpdir2:
            root2 = pathlib.Path(tmpdir2)
            sdir2 = root2 / "test_bundle" / "hold_jump_song"
            sdir2.mkdir(parents=True)
            (sdir2 / "hold_jump_song.ogg").write_bytes(b"fake")
            spec2 = np.zeros((250, 80, 3), dtype=np.float32)
            chart_no_aux = dataset_charts.load_ddcl_chart(
                entry,
                str(root2),
                memlen=0,
                cache_features=False,
                spec=spec2,
                pack=pack,
                load_aux_targets=False,
            )
        self.assertIsNone(chart_no_aux.hold_start_slots)
        self.assertIsNone(chart_no_aux.hold_end_slots)
        self.assertIsNone(chart_no_aux.active_hold_slots)
        self.assertIsNone(chart_no_aux.jump_slots)
        self.assertIsNone(chart_no_aux.hold_dur_slots)
        np.testing.assert_array_equal(chart_no_aux.slots, chart.slots)
        self.assertEqual(chart_no_aux.slots.dtype, np.uint8)
        np.testing.assert_array_equal(chart_no_aux.stream, chart.stream)
        np.testing.assert_array_equal(chart_no_aux.beat_audio, chart.beat_audio)

        # Out-of-range hold duration bucket fails loudly instead of silently wrapping int8.
        with (
            mock.patch.object(
                dataset_charts.hold_duration,
                "compute_hold_duration_targets_from_codes",
                return_value=np.array(
                    [128] + [-100] * (len(arrows) - 1), dtype=np.int64
                ),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            dataset_charts._compute_hold_dur_slots(
                arrow_codes=np.zeros(len(arrows), dtype=np.int64),
                times_sec=np.asarray(times, dtype=np.float64),
                offset_sec=0.0,
                chart_timing=pack.metadata.bpm_segments,
                n_beats=4,
            )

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

    def test_load_ddcl_chart_edge_cases_and_split_branches(self) -> None:
        from unittest import mock

        from stepcovnet.slot48 import dataset_cache

        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="b",
            normalized_id="edge",
            source_pack_relpath="b",
            source_simfile="edge.sm",
            metadata=prep_models.SimfileMetadata(
                title="Edge",
                artist="A",
                subtitle="",
                music_filename="edge.ogg",
                offset_sec=0.0,
                initial_bpm=120.0,
                bpm_segments=[prep_models.BpmSegment(0.0, 120.0)],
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
                    times_sec=[0.0, 0.5],
                    arrow_rows=["2000", "3000"],
                    column_codes=[0, 0],
                )
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename="edge.ogg",
            audio_source="music_tag",
            audio_resolved_relpath="edge.ogg",
            warnings=[],
        )
        bad_entry = training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b",
            normalized_id="edge",
            chart_index=5,
            output_relpath="b/edge",
            difficulty="hard",
            meter=8,
            num_steps=2,
            audio_relpath="b/edge/edge.ogg",
            chart_relpath="b/edge/edge.chart.json",
        )
        entry = training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b",
            normalized_id="edge",
            chart_index=0,
            output_relpath="b/edge",
            difficulty="hard",
            meter=8,
            num_steps=2,
            audio_relpath="b/edge/edge.ogg",
            chart_relpath="b/edge/edge.chart.json",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            sdir = root / "b" / "edge"
            sdir.mkdir(parents=True)
            audio = sdir / "edge.ogg"
            audio.write_bytes(b"")
            np.save(audio.with_suffix(".mert.npy"), np.ones((200, 4), np.float32))
            np.save(
                audio.with_suffix(".beat_this_act.npy"), np.ones((200, 2), np.float32)
            )
            np.save(audio.with_suffix(".tr.npy"), np.ones((2, 24, 4), np.float32))

            with self.assertRaises(ValueError):
                dataset_charts.load_ddcl_chart(
                    bad_entry, str(root), memlen=0, pack=pack
                )
            with self.assertRaises(ValueError):
                dataset_charts.load_ddcl_chart(
                    entry,
                    str(root),
                    memlen=0,
                    audio_feature_type="unknown",
                    pack=pack,
                )

            # Shared beat_audio + shared beat_activations + shared transient.
            ch_shared = dataset_charts.load_ddcl_chart(
                entry,
                str(root),
                memlen=0,
                audio_feature_type="mert",
                n_frames_per_beat=4,
                shared_beat_audio=np.ones((4, 4, 4), np.float32),
                use_beat_this_activations=True,
                shared_beat_activations=np.ones((4, 4, 2), np.float32),
                transient_cache_suffix=".tr.npy",
                shared_transient_features=np.ones((4, 24, 4), np.float32),
                pack=pack,
            )
            self.assertEqual(ch_shared.n_beats, 2)

            # Unshared MERT + unshared beat_this_activations + unshared transient.
            with mock.patch.object(
                dataset_charts.dataset_cache,
                "load_transient_features_array",
                return_value=np.ones((2, 24, 4), np.float32),
                autospec=True,
            ):
                ch_mert = dataset_charts.load_ddcl_chart(
                    entry,
                    str(root),
                    memlen=0,
                    audio_feature_type="mert",
                    n_frames_per_beat=4,
                    use_beat_this_activations=True,
                    transient_cache_suffix=".tr.npy",
                    pack=pack,
                )
            self.assertEqual(ch_mert.n_beats, 2)

            # Unshared logmel loads from disk via load_or_compute_logmel.
            with mock.patch.object(
                dataset_charts.features,
                "load_or_compute_logmel",
                return_value=np.zeros((200, 80, 3), np.float32),
                autospec=True,
            ):
                ch_logmel = dataset_charts.load_ddcl_chart(
                    entry,
                    str(root),
                    memlen=0,
                    audio_feature_type="logmel",
                    n_frames_per_beat=4,
                    pack=pack,
                )
            self.assertEqual(ch_logmel.n_beats, 2)

            # load_ddcl_chart with pack=None invokes prep_models.load_parsed_song.
            with (
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "load_or_compute_logmel",
                    return_value=np.zeros((200, 80, 3), np.float32),
                    autospec=True,
                ),
            ):
                ch_auto = dataset_charts.load_ddcl_chart(
                    entry, str(root), memlen=0, n_frames_per_beat=4
                )
            self.assertEqual(ch_auto.n_beats, 2)

            # load_split_charts with float16 MERT + beat_this + transient + split timing.
            split_pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="edge",
                source_pack_relpath="b",
                source_simfile="edge.sm",
                metadata=pack.metadata,
                charts=[
                    prep_models.ParsedChart(
                        summary=pack.charts[0].summary,
                        times_sec=[0.0, 0.5],
                        arrow_rows=["2000", "3000"],
                        column_codes=[0, 0],
                        timing_segments=[prep_models.TimingSegment(0.0, 0.0, 120.0)],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="edge.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="edge.ogg",
                warnings=[],
            )
            cfg = config.DdclDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="mert",
                mert_cache_dtype="float16",
                n_frames_per_beat=4,
                use_beat_this_activations=True,
                transient_cache_suffix=".tr.npy",
            )
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=split_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.dataset_cache,
                    "load_transient_features_array",
                    return_value=np.ones((2, 24, 4), np.float32),
                    autospec=True,
                ),
            ):
                loaded = dataset_charts.load_split_charts(cfg, "train")
            self.assertEqual(len(loaded), 1)

            # Non-split timing with float16 MERT + beat_this exercises shared_beat_audio fp16 cast.
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.dataset_cache,
                    "load_transient_features_array",
                    return_value=np.ones((2, 24, 4), np.float32),
                    autospec=True,
                ),
            ):
                loaded_f16 = dataset_charts.load_split_charts(cfg, "train")
            self.assertEqual(loaded_f16[0].beat_audio.dtype, np.float16)

            # Lazy MERT + beat_this_activations with beat_times=None branch.
            ch_lazy_act = dataset_charts.load_ddcl_chart(
                entry,
                str(root),
                memlen=0,
                audio_feature_type="mert",
                n_frames_per_beat=4,
                lazy_beat_audio_loader=lambda n: np.zeros((n, 4, 4), np.float32),
                use_beat_this_activations=True,
                pack=pack,
            )
            self.assertIsNotNone(ch_lazy_act.beat_activations)

            # Same-slot hold start/end (end <= start), negative canonical beat, and empty arrows.
            canon_neg_pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="edge",
                source_pack_relpath="b",
                source_simfile="edge.sm",
                metadata=pack.metadata,
                charts=[
                    prep_models.ParsedChart(
                        summary=pack.charts[0].summary,
                        times_sec=[0.0, 1.0, 1.0, 1.0],
                        arrow_rows=["2000", "3000", "0200", "0300"],
                        column_codes=[0, 0, 0, 0],
                        timing_segments=[
                            prep_models.TimingSegment(-2.0, 0.0, 120.0),
                            prep_models.TimingSegment(0.0, 1.0, 120.0),
                        ],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="edge.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="edge.ogg",
                warnings=[],
            )
            ch_neg = dataset_charts.load_ddcl_chart(
                entry,
                str(root),
                memlen=0,
                audio_feature_type="mert",
                n_frames_per_beat=4,
                shared_beat_audio=np.ones((4, 4, 4), np.float32),
                pack=canon_neg_pack,
            )
            assert ch_neg.active_hold_slots is not None
            self.assertEqual(float(ch_neg.active_hold_slots.sum()), 0.0)

            no_arrows_pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="edge",
                source_pack_relpath="b",
                source_simfile="edge.sm",
                metadata=pack.metadata,
                charts=[
                    prep_models.ParsedChart(
                        summary=pack.charts[0].summary,
                        times_sec=[0.0, 0.5],
                        arrow_rows=[],
                        column_codes=[0, 0],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="edge.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="edge.ogg",
                warnings=[],
            )
            ch_no_arrows = dataset_charts.load_ddcl_chart(
                entry,
                str(root),
                memlen=0,
                audio_feature_type="mert",
                n_frames_per_beat=4,
                shared_beat_audio=np.ones((4, 4, 4), np.float32),
                pack=no_arrows_pack,
            )
            self.assertIsNone(ch_no_arrows.active_hold_slots)

            # load_split_charts logmel path (song_beat_times is None).
            cfg_logmel = config.DdclDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="logmel",
                n_frames_per_beat=4,
                cache_features=False,
            )
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "load_or_compute_logmel",
                    return_value=np.zeros((200, 80, 3), np.float32),
                    autospec=True,
                ),
            ):
                loaded_lm = dataset_charts.load_split_charts(cfg_logmel, "train")
            self.assertEqual(len(loaded_lm), 1)

            # Lazy MERT split timing (song_beat_times is None -> skips lazy_loader) + >100 songs.
            cfg_lazy = config.DdclDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="mert",
                lazy_mert_cache_size=4,
                n_frames_per_beat=4,
            )
            many_entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="b",
                    normalized_id=f"s{i}",
                    chart_index=5 if i == 0 else 0,
                    output_relpath=f"b/s{i}",
                    difficulty="hard",
                    meter=8,
                    num_steps=2,
                    audio_relpath="b/edge/edge.ogg",
                    chart_relpath="b/edge/edge.chart.json",
                )
                for i in range(101)
            ]
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=split_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "validate_mert_features",
                    return_value=(100, 4),
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "load_mert_features",
                    side_effect=AssertionError(
                        "split-timing chart must stay lazy under lazy_mert_cache_size > 0"
                    ),
                    autospec=True,
                ),
            ):
                loaded_lazy_split = dataset_charts.load_split_charts(cfg_lazy, "train")
            self.assertEqual(len(loaded_lazy_split), 1)
            self.assertIsNotNone(
                object.__getattribute__(loaded_lazy_split[0], "_beat_audio_loader")
            )
            self.assertEqual(
                object.__getattribute__(loaded_lazy_split[0], "beat_audio").size, 0
            )

            # >100 songs with verbose_songs=False (logmel) skips intermediate prints.
            many_valid = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="b",
                    normalized_id=f"s{i}",
                    chart_index=0,
                    output_relpath=f"b/s{i}",
                    difficulty="hard",
                    meter=8,
                    num_steps=2,
                    audio_relpath="b/edge/edge.ogg",
                    chart_relpath="b/edge/edge.chart.json",
                )
                for i in range(101)
            ]
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), many_valid)],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "load_or_compute_logmel",
                    return_value=np.zeros((200, 80, 3), np.float32),
                    autospec=True,
                ),
            ):
                loaded_many = dataset_charts.load_split_charts(cfg_logmel, "train")
            self.assertEqual(len(loaded_many), 101)

            # Out-of-range chart_index and empty times_sec inside load_split_charts.
            empty_times_pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="edge",
                source_pack_relpath="b",
                source_simfile="edge.sm",
                metadata=pack.metadata,
                charts=[
                    prep_models.ParsedChart(
                        summary=pack.charts[0].summary,
                        times_sec=[],
                        arrow_rows=[],
                        column_codes=[],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="edge.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="edge.ogg",
                warnings=[],
            )
            stub_chart = loaded_many[0]
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [many_entries[0], entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=empty_times_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts,
                    "load_ddcl_chart",
                    return_value=stub_chart,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.dataset_cache,
                    "load_transient_features_array",
                    return_value=np.ones((2, 24, 4), np.float32),
                    autospec=True,
                ),
            ):
                loaded_skip = dataset_charts.load_split_charts(cfg, "train")
            self.assertEqual(len(loaded_skip), 2)

    def test_load_split_charts_lazy_transient_parity_and_empty_beats(self) -> None:
        from stepcovnet.stage1.evaluation import shared_prefix

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "b" / "s1"
            song_dir.mkdir(parents=True)
            audio = song_dir / "s1.ogg"
            audio.write_bytes(b"")
            np.save(
                song_dir / "s1.mert.npy",
                np.ones((64, 4), dtype=np.float32),
            )
            tr_arr = np.arange(8 * 24 * 32, dtype=np.float32).reshape(8, 24, 32)
            np.save(song_dir / "s1.tr.npy", tr_arr)

            def _make_pack(times: list[float]) -> prep_models.ParsedSongPack:
                c0 = prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty="hard",
                        difficulty_kind="standard",
                        meter=8,
                        chart_name="",
                        credit="",
                        num_steps=len(times),
                    ),
                    times_sec=times,
                    arrow_rows=["1000"] * len(times),
                    column_codes=[0] * len(times),
                )
                c1 = prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty="medium",
                        difficulty_kind="standard",
                        meter=6,
                        chart_name="",
                        credit="",
                        num_steps=len(times),
                    ),
                    times_sec=times,
                    arrow_rows=["0100"] * len(times),
                    column_codes=[1] * len(times),
                )
                return prep_models.ParsedSongPack(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    normalized_bundle="b",
                    normalized_id="s1",
                    source_pack_relpath="b",
                    source_simfile="s1.sm",
                    metadata=prep_models.SimfileMetadata(
                        title="s1",
                        artist="a",
                        subtitle="",
                        music_filename="s1.ogg",
                        offset_sec=0.0,
                        initial_bpm=120.0,
                        bpm_segments=[
                            prep_models.BpmSegment(start_beat=0.0, bpm=120.0)
                        ],
                        selectable=True,
                    ),
                    charts=[c0, c1],
                    default_chart_index=0,
                    available_charts=[],
                    audio_filename="s1.ogg",
                    audio_source="music_tag",
                    audio_resolved_relpath="b/s1/s1.ogg",
                    warnings=[],
                )

            entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="b",
                    normalized_id="s1",
                    chart_index=i,
                    output_relpath="b/s1",
                    difficulty="hard" if i == 0 else "medium",
                    meter=8 if i == 0 else 6,
                    num_steps=4,
                    audio_relpath="b/s1/s1.ogg",
                    chart_relpath="b/s1/s1.chart.json",
                )
                for i in (0, 1)
            ]
            pack = _make_pack([0.0, 0.5, 1.0, 1.5])
            cfg_eager = dataset_config.DdclDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="mert",
                mert_cache_suffix=".mert.npy",
                n_frames_per_beat=4,
                transient_cache_suffix=".tr.npy",
                lazy_mert_cache_size=0,
            )
            cfg_lazy = dataclasses.replace(cfg_eager, lazy_mert_cache_size=4)
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), entries)],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
            ):
                eager = dataset_charts.load_split_charts(cfg_eager, "train")
                lazy = dataset_charts.load_split_charts(cfg_lazy, "train")

            self.assertTrue(all(dataset_cache.is_lazy_transient_chart(c) for c in lazy))
            # Shared-prefix buffer identity holds across equal-length charts of the same song.
            self.assertTrue(
                shared_prefix._same_optional_buffer(
                    lazy[0].transient_features, lazy[1].transient_features
                )
            )
            for ce, cl in zip(eager, lazy, strict=True):
                assert ce.transient_features is not None
                assert cl.transient_features is not None
                self.assertEqual(
                    ce.transient_features.dtype, cl.transient_features.dtype
                )
                self.assertEqual(
                    ce.transient_features.shape, cl.transient_features.shape
                )
                np.testing.assert_array_equal(
                    ce.transient_features, cl.transient_features
                )

            # Missing sidecar fails fast at load time in lazy mode.
            (song_dir / "s1.tr.npy").unlink()
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), entries)],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                dataset_charts.load_split_charts(cfg_lazy, "train")

            # Empty beats (max_group_beats == 0) passes typed empty array with no loader.
            np.save(song_dir / "s1.tr.npy", tr_arr)
            empty_pack = _make_pack([])
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), entries)],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=empty_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts,
                    "load_ddcl_chart",
                    return_value=lazy[0],
                    autospec=True,
                ) as spy_load_chart,
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
            ):
                lazy_empty = dataset_charts.load_split_charts(cfg_lazy, "train")
            self.assertEqual(len(lazy_empty), 2)
            for call in spy_load_chart.call_args_list:
                self.assertIsNone(call.kwargs["lazy_transient_loader"])
                empty_arg = call.kwargs["shared_transient_features"]
                self.assertEqual(empty_arg.shape, (0, 24, 32))
                self.assertEqual(empty_arg.dtype, np.float32)

            # Also cover out-of-range chart_index in max_group_beats scan.
            oor_entry = dataclasses.replace(entries[0], chart_index=99)
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [oor_entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts,
                    "load_ddcl_chart",
                    return_value=lazy_empty[0],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    len(dataset_charts.load_split_charts(cfg_lazy, "train")), 1
                )

    def test_load_split_charts_split_timing_stays_lazy_without_eager_mert(
        self,
    ) -> None:
        """Charts with per-chart timing_segments must stay lazy when lazy_mert_cache_size > 0."""
        from unittest import mock

        from stepcovnet.slot48 import dataset_cache

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "b" / "split_song"
            song_dir.mkdir(parents=True)
            audio = song_dir / "split_song.ogg"
            audio.write_bytes(b"")
            np.save(audio.with_suffix(".mert.npy"), np.ones((80, 4), dtype=np.float16))
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="split_song",
                source_pack_relpath="b",
                source_simfile="split_song.sm",
                metadata=prep_models.SimfileMetadata(
                    title="Split",
                    artist="A",
                    subtitle="",
                    music_filename="split_song.ogg",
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
                            meter=12,
                            chart_name="",
                            credit="",
                            num_steps=4,
                        ),
                        times_sec=[0.0, 0.5, 1.0, 1.5],
                        arrow_rows=["1000", "0100", "0010", "0001"],
                        column_codes=[1, 2, 4, 8],
                        timing_segments=[prep_models.TimingSegment(0.0, 0.0, 120.0)],
                    ),
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="hard",
                            difficulty_kind="standard",
                            meter=10,
                            chart_name="",
                            credit="",
                            num_steps=3,
                        ),
                        times_sec=[0.0, 0.5, 1.0],
                        arrow_rows=["1000", "0100", "0010"],
                        column_codes=[1, 2, 4],
                        timing_segments=[prep_models.TimingSegment(0.0, 0.0, 120.0)],
                    ),
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="medium",
                            difficulty_kind="standard",
                            meter=7,
                            chart_name="",
                            credit="",
                            num_steps=3,
                        ),
                        times_sec=[0.0, 0.4, 0.8],
                        arrow_rows=["1000", "0100", "0010"],
                        column_codes=[1, 2, 4],
                        timing_segments=[prep_models.TimingSegment(0.0, 0.0, 150.0)],
                    ),
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="split_song.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="b/split_song/split_song.ogg",
                warnings=[],
            )
            entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="b",
                    normalized_id="split_song",
                    chart_index=idx,
                    difficulty=diff,
                    meter=meter,
                    num_steps=3,
                    audio_relpath="b/split_song/split_song.ogg",
                    output_relpath="b/split_song/split_song.chart.json",
                    chart_relpath="b/split_song/split_song.chart.json",
                )
                for idx, (diff, meter) in enumerate(
                    [("challenge", 12), ("hard", 10), ("medium", 7)]
                )
            ]
            cfg = config.DdclDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="mert",
                n_frames_per_beat=4,
                lazy_mert_cache_size=4,
                mert_cache_dtype="float16",
            )
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), entries)],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.features,
                    "beats_to_mert_tensor",
                    side_effect=AssertionError("eager beats_to_mert_tensor called"),
                    autospec=True,
                ),
            ):
                charts = dataset_charts.load_split_charts(cfg, "train")
            self.assertEqual(len(charts), 3)
            for ch in charts:
                self.assertIsNotNone(ch._beat_audio_loader)
            # Identical split-timing charts share one deduplicated subgroup loader;
            # distinct split-timing chart gets its own subgroup loader.
            _, k0, *_ = dataset_cache.extract_lazy_chart_meta(charts[0])
            _, k1, *_ = dataset_cache.extract_lazy_chart_meta(charts[1])
            _, k2, *_ = dataset_cache.extract_lazy_chart_meta(charts[2])
            self.assertEqual(k0, k1)
            self.assertNotEqual(k0, k2)
            assert charts[0]._beat_audio_loader is not None
            assert charts[1]._beat_audio_loader is not None
            self.assertIs(
                charts[0]._beat_audio_loader.__defaults__[0],  # type: ignore[index]
                charts[1]._beat_audio_loader.__defaults__[0],  # type: ignore[index]
            )
            # On-demand resolution loads lazily with float16 dtype and full subgroup max beats.
            self.assertEqual(charts[0].beat_audio.shape[1:], (4, 4))
            self.assertEqual(charts[1].beat_audio.shape[0], charts[1].n_beats)
            self.assertEqual(charts[0].beat_audio.dtype, np.float16)
            # Empty split-timing chart skips subgroup prebuild and raises cleanly on load.
            pack.charts.append(
                prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty="easy",
                        difficulty_kind="standard",
                        meter=2,
                        chart_name="",
                        credit="",
                        num_steps=0,
                    ),
                    times_sec=[],
                    arrow_rows=[],
                    column_codes=[],
                    timing_segments=[prep_models.TimingSegment(0.0, 0.0, 130.0)],
                )
            )
            empty_entry = training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle="b",
                normalized_id="split_song",
                chart_index=3,
                difficulty="easy",
                meter=2,
                num_steps=0,
                audio_relpath="b/split_song/split_song.ogg",
                output_relpath="b/split_song/split_song.chart.json",
                chart_relpath="b/split_song/split_song.chart.json",
            )
            with (
                mock.patch.object(
                    dataset_cache,
                    "list_split_sources",
                    return_value=[(str(root), [empty_entry])],
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_charts.prep_models,
                    "load_parsed_song",
                    return_value=pack,
                    autospec=True,
                ),
                mock.patch.object(
                    dataset_cache,
                    "resolve_beat_mert_cache_dir",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                dataset_charts.load_split_charts(cfg, "train")
