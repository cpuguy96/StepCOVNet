from __future__ import annotations

import decimal
import json
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.dataset_prep import (
    backfill_timing_cli as backfill_timing_segments,
)
from stepcovnet.dataset_prep import (
    constants as prep_constants,
)
from stepcovnet.dataset_prep import (
    models as prep_models,
)
from stepcovnet.dataset_prep import (
    msd_parser,
    simfile_adapter,
    timing_engine,
    training_index,
)
from stepcovnet.dataset_prep import (
    spectral48_extract_cli as extract_beat_sync_48slot_features,
)
from stepcovnet.dataset_prep import (
    transient_extract_cli as extract_transient_features,
)
from stepcovnet.e2e_eval import dataset as e2e_dataset
from stepcovnet.selection.datasets import loader as selection_loader
from stepcovnet.slot48 import slots as ddcl_slots


def _make_timing_data(
    *,
    bpms: list[tuple[str, str]],
    stops: list[tuple[str, str]] | None = None,
    delays: list[tuple[str, str]] | None = None,
    warps: list[tuple[str, str]] | None = None,
    offset: str = "0.0",
) -> timing_engine.TimingData:
    def _bv(pairs: list[tuple[str, str]] | None) -> list[msd_parser.BeatValue]:
        out: list[msd_parser.BeatValue] = []
        for b_s, v_s in pairs or ():
            out.append(
                msd_parser.BeatValue(
                    beat=msd_parser.parse_beat(b_s),
                    value=decimal.Decimal(v_s),
                )
            )
        return out

    return timing_engine.TimingData(
        bpms=_bv(bpms),
        stops=_bv(stops),
        delays=_bv(delays),
        warps=_bv(warps),
        offset=decimal.Decimal(offset),
    )


class CanonicalTimingSegmentsTest(unittest.TestCase):
    def test_build_canonical_handles_negative_bpm_stop_warp(self) -> None:
        # StepMania 3.95 Daughter-of-Evil warp pattern: +140 BPM -> stop 1.286s & -140 BPM for 4 beats -> +140 BPM
        td = _make_timing_data(
            bpms=[("0.0", "140.0"), ("140.0", "-140.001"), ("144.0", "140.0")],
            stops=[("140.0", "1.286")],
            offset="1.681",
        )
        segs = timing_engine.build_canonical_timing_segments(td)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].start_beat, 0.0)
        self.assertAlmostEqual(segs[0].start_time_sec, -1.681, places=6)
        self.assertEqual(segs[0].bpm, 140.0)
        self.assertGreater(segs[1].start_time_sec, segs[0].start_time_sec)
        self.assertAlmostEqual(segs[1].start_beat % 1.0, 0.0, places=6)
        self.assertEqual(segs[1].bpm, 140.0)

        # Notes at beats 0, 140 (pre-stop), 144 (raw warp end = canonical post-warp beat)
        eng = timing_engine.TimingEngine(td)
        t_b0 = eng.time_at(msd_parser.parse_beat("0"))
        t_post_stop = float(eng._states[4].time)  # beat 144 after negative warp
        # Canonical segment lookup on beat 144..148 falls on exact integer beat grid with 0 residual
        t_after = eng.time_at(msd_parser.parse_beat("148"))
        beats_out = ddcl_slots.times_to_beats_array(
            np.asarray([t_b0, t_after], dtype=np.float64),
            1.681,
            segs,
        )
        self.assertAlmostEqual(float(beats_out[0]), 0.0, places=4)
        self.assertAlmostEqual(float(beats_out[1] % 1.0), 0.0, places=4)
        self.assertGreater(t_post_stop, 0.0)

    def test_build_canonical_handles_explicit_warps_and_delays(self) -> None:
        td = _make_timing_data(
            bpms=[("0.0", "120.0"), ("8.0", "150.0")],
            stops=[("4.0", "0.5")],
            delays=[("8.0", "0.25")],
            warps=[("6.0", "2.0")],
            offset="0.1",
        )
        segs = timing_engine.build_canonical_timing_segments(td)
        self.assertGreaterEqual(len(segs), 3)
        self.assertTrue(all(s.bpm > 0.0 for s in segs))
        beat_edges = ddcl_slots.beat_times_sec(16, 0.1, segs)
        self.assertTrue(np.all(np.diff(beat_edges) > 0.0))

    def test_resolve_timing_segments_legacy_compat(self) -> None:
        meta_legacy = prep_models.SimfileMetadata.from_dict(
            {
                "title": "Legacy",
                "artist": "A",
                "subtitle": "",
                "music_filename": "a.ogg",
                "offset_sec": 0.0,
                "initial_bpm": 150.0,
                "bpm_segments": [{"start_beat": 0.0, "bpm": 150.0}],
                "selectable": True,
            }
        )
        chart_legacy = prep_models.ParsedChart.from_dict(
            {
                "summary": {
                    "stepstype": "dance-single",
                    "difficulty": "challenge",
                    "difficulty_kind": "standard",
                    "meter": 10,
                    "chart_name": "",
                    "credit": "",
                    "num_steps": 1,
                },
                "times_sec": [0.4],
                "arrow_rows": ["1000"],
                "column_codes": [64],
            }
        )
        self.assertEqual(meta_legacy.timing_segments, [])
        self.assertEqual(chart_legacy.timing_segments, [])
        resolved = prep_models.resolve_timing_segments(meta_legacy, chart_legacy)
        self.assertEqual(len(resolved), 1)
        self.assertIsInstance(resolved[0], prep_models.BpmSegment)

    def test_ssc_split_timing_and_backfill_idempotent(self) -> None:
        ssc_text = "\n".join(
            [
                "#VERSION:0.83;",
                "#TITLE:SplitTest;",
                "#ARTIST:Tester;",
                "#MUSIC:song.ogg;",
                "#OFFSET:0.000;",
                "#SELECTABLE:YES;",
                "#BPMS:0.000=120.000;",
                "#STOPS:4.000=0.500;",
                "#NOTEDATA:;",
                "#STEPSTYPE:dance-single;",
                "#DIFFICULTY:Hard;",
                "#METER:9;",
                "#NOTES:",
                "1000",
                "0000",
                "0000",
                "0000",
                ",",
                "0100",
                "0000",
                "0000",
                "0000",
                ";",
                "#NOTEDATA:;",
                "#STEPSTYPE:dance-single;",
                "#DIFFICULTY:Challenge;",
                "#METER:12;",
                "#BPMS:0.000=180.000;",
                "#STOPS:;",
                "#NOTES:",
                "0010",
                "0000",
                "0000",
                "0000",
                ",",
                "0001",
                "0000",
                "0000",
                "0000",
                ";",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            raw_dir = tmp / "raw"
            pack_dir = raw_dir / "Bundle" / "SplitSong"
            pack_dir.mkdir(parents=True)
            (pack_dir / "song.ssc").write_text(ssc_text, encoding="utf-8")
            (pack_dir / "song.ogg").write_bytes(b"OggS")

            parsed = simfile_adapter.parse_song_pack(
                pack_dir,
                simfile_name="song.ssc",
                normalized_bundle="bundle",
                normalized_id="split_song",
                source_pack_relpath="Bundle/SplitSong",
            )
            self.assertIsNotNone(parsed.pack)
            pack = parsed.pack
            assert pack is not None
            self.assertGreaterEqual(len(pack.metadata.timing_segments), 2)
            # Hard inherits song timing (empty chart override); Challenge overrides with 180 BPM
            self.assertEqual(pack.charts[0].timing_segments, [])
            self.assertEqual(len(pack.charts[1].timing_segments), 1)
            self.assertEqual(pack.charts[1].timing_segments[0].bpm, 180.0)

            # Verify backfill strips/re-adds timing_segments cleanly and is idempotent
            proc_dir = tmp / "proc"
            out_song_dir = proc_dir / "bundle" / "split_song"
            out_song_dir.mkdir(parents=True)
            chart_json_p = out_song_dir / "split_song.chart.json"
            legacy_dict = pack.as_dict()
            legacy_dict["metadata"].pop("timing_segments", None)
            for ch_d in legacy_dict["charts"]:
                ch_d.pop("timing_segments", None)
            chart_json_p.write_text(json.dumps(legacy_dict), encoding="utf-8")

            s1 = backfill_timing_segments.backfill_corpus(proc_dir, raw_dir)
            self.assertEqual(
                s1,
                {
                    "scanned": 1,
                    "updated": 1,
                    "unchanged": 0,
                    "split_charts": 1,
                    "off_grid_notes": 0,
                },
            )
            s2 = backfill_timing_segments.backfill_corpus(proc_dir, raw_dir)
            self.assertEqual(
                s2,
                {
                    "scanned": 1,
                    "updated": 0,
                    "unchanged": 1,
                    "split_charts": 1,
                    "off_grid_notes": 0,
                },
            )

    def test_stage1_stage2_and_e2e_support_canonical_negative_bpm_song(self) -> None:
        sm_text = "\n".join(
            [
                "#TITLE:WarpSong;",
                "#ARTIST:Vocaloid;",
                "#MUSIC:warp.ogg;",
                "#OFFSET:0.000;",
                "#SELECTABLE:YES;",
                "#BPMS:0.000=120.000,4.000=-120.001,8.000=120.000;",
                "#STOPS:4.000=1.000;",
                "#NOTES:",
                "     dance-single:",
                "     :",
                "     Challenge:",
                "     10:",
                "     0,0,0,0,0:",
                "1000",
                "0000",
                "0000",
                "0000",
                ",",
                "0100",
                "0000",
                "0000",
                "0000",
                ",",
                "0000",
                "0000",
                "0000",
                "0000",
                ",",
                "0000",
                "0010",
                "0000",
                "0000",
                ";",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            raw_dir = tmp / "raw"
            pack_dir = raw_dir / "Pack" / "WarpSong"
            pack_dir.mkdir(parents=True)
            (pack_dir / "warp.sm").write_text(sm_text, encoding="utf-8")
            (pack_dir / "warp.ogg").write_bytes(b"OggS")
            parsed = simfile_adapter.parse_song_pack(
                pack_dir,
                simfile_name="warp.sm",
                normalized_bundle="vocaloid_pack",
                normalized_id="warp_song",
                source_pack_relpath="Pack/WarpSong",
            )
            pack = parsed.pack
            assert pack is not None
            # Negative BPM in metadata.bpm_segments, positive canonical timing in timing_segments
            self.assertTrue(any(s.bpm <= 0 for s in pack.metadata.bpm_segments))
            self.assertTrue(all(s.bpm > 0 for s in pack.metadata.timing_segments))

            timing = prep_models.resolve_timing_segments(pack.metadata, pack.charts[0])
            times = np.asarray(pack.charts[0].times_sec, dtype=np.float64)
            # Stage-1 slot matrix, beat_times_sec, occupied_center_times, stream_features
            slot_mat = ddcl_slots.times_to_slot_matrix(
                times, pack.metadata.offset_sec, timing
            )
            self.assertEqual(int(slot_mat.sum()), len(times))
            bt = ddcl_slots.beat_times_sec(
                slot_mat.shape[0], pack.metadata.offset_sec, timing
            )
            self.assertTrue(np.all(np.diff(bt) > 0.0))
            sf = ddcl_slots.stream_features(slot_mat.shape[0], 10, timing)
            self.assertTrue(np.all(sf[:, 1] == 120.0))
            decoded_t = ddcl_slots.occupied_center_times(
                slot_mat, pack.metadata.offset_sec, timing
            )
            self.assertEqual(decoded_t.size, times.size)

            # Stage-2 beat loader
            beats_s2 = selection_loader._compute_chart_beats(
                times, pack.metadata.offset_sec, timing
            )
            self.assertTrue(np.allclose(beats_s2, np.array([0.0, 4.0, 5.0]), atol=1e-4))

            # E2E loader
            proc_dir = tmp / "proc"
            song_dir = proc_dir / "vocaloid_pack" / "warp_song"
            song_dir.mkdir(parents=True)
            (song_dir / "warp_song.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            (song_dir / "warp_song.ogg").write_bytes(b"OggS")
            idx = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(proc_dir),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.1,
                created_at="2026-12-06T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"val": 1},
                    rows={"val": 1},
                ),
                entries=[
                    training_index.TrainingIndexEntry(
                        split="val",
                        normalized_bundle="vocaloid_pack",
                        normalized_id="warp_song",
                        chart_index=0,
                        output_relpath="vocaloid_pack/warp_song",
                        difficulty="challenge",
                        meter=10,
                        num_steps=len(times),
                        audio_relpath="vocaloid_pack/warp_song/warp_song.ogg",
                        chart_relpath="vocaloid_pack/warp_song/warp_song.chart.json",
                    )
                ],
            )
            idx_path = proc_dir / "training_index.json"
            training_index.save_training_index(idx, idx_path)
            groups = e2e_dataset.load_e2e_song_groups([idx_path], split="val")
            self.assertEqual(len(groups), 1)
            self.assertGreater(groups[0].gt_bpm, 0.0)

    def test_build_canonical_drops_microsecond_ghost_spans(self) -> None:
        # Chained -169.331/+169.330 warps + #STOPS leave ~8us residuals where b_resume snaps to b1.
        td = _make_timing_data(
            bpms=[
                ("0.0", "169.33"),
                ("280.0", "-169.331"),
                ("284.0", "169.33"),
                ("288.0", "-169.331"),
                ("292.0", "169.33"),
                ("296.0", "-169.332"),
                ("300.0", "169.33"),
                ("304.0", "-169.331"),
                ("308.0", "169.33"),
                ("312.0", "-169.331"),
                ("316.0", "169.33"),
            ],
            stops=[
                ("288.0", "0.709"),
                ("296.0", "0.709"),
                ("304.0", "0.354"),
                ("312.0", "0.354"),
                ("320.0", "0.354"),
            ],
            offset="0.003",
        )
        segs = timing_engine.build_canonical_timing_segments(td)
        backfill_timing_segments._validate_timing_segments(
            segs, context="chained_warp_stop"
        )
        eng = timing_engine.TimingEngine(td)
        note_times = [eng.time_at(b) for b in (279.0, 279.5, 321.0, 322.25)]
        off_grid = backfill_timing_segments._count_off_grid_notes(
            note_times, float(td.offset), segs
        )
        self.assertEqual(off_grid, 0)

    def test_feature_extraction_scripts_resolve_negative_bpm_song(self) -> None:
        td = _make_timing_data(
            bpms=[("0.0", "140.0"), ("140.0", "-140.001"), ("144.0", "140.0")],
            stops=[("140.0", "1.286")],
            offset="1.681",
        )
        segs = timing_engine.build_canonical_timing_segments(td)
        eng = timing_engine.TimingEngine(td)
        note_times = [eng.time_at(b) for b in (0.0, 4.0, 144.0, 145.0)]
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="vocaloid_project_pad_pack_4th",
            normalized_id="test_neg_bpm",
            source_pack_relpath="Vocaloid/Test",
            source_simfile="test.sm",
            metadata=prep_models.SimfileMetadata(
                title="Test",
                artist="Vocaloid",
                subtitle="",
                music_filename="test.ogg",
                offset_sec=float(td.offset),
                initial_bpm=140.0,
                bpm_segments=[
                    prep_models.BpmSegment(start_beat=0.0, bpm=140.0),
                    prep_models.BpmSegment(start_beat=140.0, bpm=-140.001),
                    prep_models.BpmSegment(start_beat=144.0, bpm=140.0),
                ],
                selectable=True,
                timing_segments=segs,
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
                        num_steps=len(note_times),
                    ),
                    times_sec=note_times,
                    arrow_rows=["1000"] * len(note_times),
                    column_codes=[64] * len(note_times),
                )
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename="test.ogg",
            audio_source="music_tag",
            audio_resolved_relpath="test.ogg",
            warnings=[],
        )
        bt_48, skip_reason = extract_beat_sync_48slot_features._resolve_song_beat_times(
            pack
        )
        self.assertIsNone(skip_reason)
        assert bt_48 is not None
        self.assertGreater(bt_48.size, 10)
        self.assertTrue(np.all(np.diff(bt_48) > 0.0))

        bt_24 = extract_transient_features._resolve_song_beat_times(pack)
        assert bt_24 is not None
        self.assertEqual(bt_24.shape, bt_48.shape)


if __name__ == "__main__":
    unittest.main()
