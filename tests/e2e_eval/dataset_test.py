from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.e2e_eval import dataset


class DatasetTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in dataset.__all__))
        for sym in dataset.__all__:
            self.assertTrue(hasattr(dataset, sym), sym)

    def test_load_e2e_song_groups_minimal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(ValueError):
                dataset.load_e2e_song_groups([])

            song_dir = root / "pack" / "song1"
            song_dir.mkdir(parents=True)
            audio = song_dir / "song1.ogg"
            audio.write_bytes(b"OggS")
            chart_json = song_dir / "song1.chart.json"
            pack = prep_models.ParsedSongPack(
                schema_version=1,
                normalized_bundle="pack",
                normalized_id="song1",
                source_pack_relpath="pack/song1",
                source_simfile="song1.sm",
                metadata=prep_models.SimfileMetadata(
                    title="Song1",
                    artist="A",
                    subtitle="",
                    music_filename="song1.ogg",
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
                            num_steps=3,
                        ),
                        times_sec=[0.5, 1.0, 1.5],
                        arrow_rows=["0001", "0010", "0100"],
                        column_codes=[1, 4, 16],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="song1.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="song1.ogg",
                warnings=[],
            )
            chart_json.write_text(json.dumps(pack.as_dict()), encoding="utf-8")

            idx = training_index.TrainingIndex(
                schema_version=1,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.2,
                created_at="2026-12-06T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 0, "val": 1},
                    rows={"train": 0, "val": 1},
                ),
                entries=[
                    training_index.TrainingIndexEntry(
                        split=training_index.SPLIT_VAL,
                        normalized_bundle="pack",
                        normalized_id="song1",
                        chart_index=0,
                        output_relpath="pack/song1",
                        difficulty="challenge",
                        meter=10,
                        num_steps=3,
                        audio_relpath="pack/song1/song1.ogg",
                        chart_relpath="pack/song1/song1.chart.json",
                    )
                ],
            )
            idx_path = root / "training_index.json"
            training_index.save_training_index(idx, idx_path)

            groups = dataset.load_e2e_song_groups([idx_path])
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].song_key, "pack/song1")
            self.assertEqual(len(groups[0].charts), 1)
            self.assertEqual(groups[0].charts[0].difficulty, "challenge")

    def test_load_e2e_song_groups_edge_cases_and_chart_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)

            def _write_song(
                song_id: str,
                *,
                initial_bpm: float,
                charts: list[prep_models.ParsedChart],
                timing_segments: list[prep_models.TimingSegment] | None = None,
            ) -> list[training_index.TrainingIndexEntry]:
                sdir = root / "pack" / song_id
                sdir.mkdir(parents=True)
                (sdir / f"{song_id}.ogg").write_bytes(b"OggS")
                pack = prep_models.ParsedSongPack(
                    schema_version=1,
                    normalized_bundle="pack",
                    normalized_id=song_id,
                    source_pack_relpath=f"pack/{song_id}",
                    source_simfile=f"{song_id}.sm",
                    metadata=prep_models.SimfileMetadata(
                        title=song_id,
                        artist="A",
                        subtitle="",
                        music_filename=f"{song_id}.ogg",
                        offset_sec=0.0,
                        initial_bpm=initial_bpm,
                        bpm_segments=[
                            prep_models.BpmSegment(start_beat=0.0, bpm=120.0)
                        ],
                        selectable=True,
                        timing_segments=timing_segments or [],
                    ),
                    charts=charts,
                    default_chart_index=0,
                    available_charts=[],
                    audio_filename=f"{song_id}.ogg",
                    audio_source="music_tag",
                    audio_resolved_relpath=f"{song_id}.ogg",
                    warnings=[],
                )
                (sdir / f"{song_id}.chart.json").write_text(
                    json.dumps(pack.as_dict()), encoding="utf-8"
                )
                return [
                    training_index.TrainingIndexEntry(
                        split=training_index.SPLIT_VAL,
                        normalized_bundle="pack",
                        normalized_id=song_id,
                        chart_index=i,
                        output_relpath=f"pack/{song_id}",
                        difficulty=c.summary.difficulty,
                        meter=c.summary.meter,
                        num_steps=len(c.times_sec),
                        audio_relpath=f"pack/{song_id}/{song_id}.ogg",
                        chart_relpath=f"pack/{song_id}/{song_id}.chart.json",
                    )
                    for i, c in enumerate(charts)
                ]

            def _chart(
                diff: str,
                meter: int,
                times: list[float],
                codes: list[int],
                tseg: list[prep_models.TimingSegment] | None = None,
            ) -> prep_models.ParsedChart:
                return prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty=diff,
                        difficulty_kind="standard",
                        meter=meter,
                        chart_name="",
                        credit="",
                        num_steps=len(times),
                    ),
                    times_sec=times,
                    arrow_rows=["0001"] * len(times),
                    column_codes=codes,
                    timing_segments=tseg or [],
                )

            entries: list[training_index.TrainingIndexEntry] = []
            # Valid song with initial_bpm=0 (median fallback), duplicate diff/meter, empty, zero-code, and chart timing.
            entries += _write_song(
                "s_edge",
                initial_bpm=0.0,
                charts=[
                    _chart(
                        "challenge",
                        10,
                        [0.5, 1.0],
                        [1, 4],
                        tseg=[
                            prep_models.TimingSegment(
                                start_beat=0.0, start_time_sec=0.0, bpm=120.0
                            )
                        ],
                    ),
                    _chart("challenge", 10, [0.5, 1.0], [1, 4]),  # duplicate
                    _chart("easy", 4, [], []),  # empty
                    _chart("medium", 6, [0.5], [0]),  # zero codes only
                ],
            )
            # Song where all charts are invalid -> skipped (raw_charts empty).
            entries += _write_song(
                "s_empty", initial_bpm=120.0, charts=[_chart("easy", 3, [], [])]
            )

            idx = training_index.TrainingIndex(
                schema_version=1,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=42,
                val_fraction=0.2,
                created_at="2026-12-06T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 0, "val": 2},
                    rows={"train": 0, "val": len(entries)},
                ),
                entries=entries,
            )
            idx_path = root / "training_index.json"
            training_index.save_training_index(idx, idx_path)

            groups = dataset.load_e2e_song_groups([idx_path])
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].gt_bpm, 120.0)
            self.assertEqual(len(groups[0].charts), 1)

            # Non-monotonic beat grid skipped via mocked beat_times_sec.
            from unittest import mock

            import numpy as np

            from stepcovnet.slot48 import slots as ddcl_slots

            with mock.patch.object(
                ddcl_slots,
                "beat_times_sec",
                return_value=np.array([1.0, 0.5, 0.2], dtype=np.float64),
                autospec=True,
            ):
                self.assertEqual(dataset.load_e2e_song_groups([idx_path]), [])
