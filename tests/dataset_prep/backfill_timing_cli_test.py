from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    backfill_timing_cli,
    constants,
    models,
)


class BackfillTimingCliTest(unittest.TestCase):
    def test_backfill_corpus_split_fallback_dry_run_and_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            proc = root / "proc"
            raw = root / "raw"

            # Raw SSC with a dance-double chart (ignored), a split-timing Hard chart,
            # and a standard Easy chart.
            raw_dir = raw / "b" / "s1"
            raw_dir.mkdir(parents=True)
            (raw_dir / "chart.ssc").write_text(
                "#VERSION:0.83;\n"
                "#TITLE:S1;\n"
                "#OFFSET:0.0;\n"
                "#BPMS:0.0=120.0;\n"
                "#NOTEDATA:;\n"
                "#STEPSTYPE:dance-double;\n"
                "#DIFFICULTY:Challenge;\n"
                "#METER:10;\n"
                "#NOTES:\n10000000\n00000000\n00000000\n00000000\n;\n"
                "#NOTEDATA:;\n"
                "#STEPSTYPE:dance-single;\n"
                "#DIFFICULTY:Hard;\n"
                "#METER:8;\n"
                "#CHARTNAME:SplitA;\n"
                "#BPMS:0.0=150.0;\n"
                "#NOTES:\n1000\n0000\n0000\n0000\n;\n"
                "#NOTEDATA:;\n"
                "#STEPSTYPE:dance-single;\n"
                "#DIFFICULTY:Easy;\n"
                "#METER:3;\n"
                "#NOTES:\n1000\n0000\n0000\n0000\n;\n",
                encoding="utf-8",
            )
            sdir = proc / "b" / "s1"
            sdir.mkdir(parents=True)
            pack = models.ParsedSongPack(
                schema_version=constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="s1",
                source_pack_relpath="b/s1",
                source_simfile="chart.ssc",
                metadata=models.SimfileMetadata(
                    title="S1",
                    artist="A",
                    subtitle="",
                    music_filename="s1.ogg",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[models.BpmSegment(0.0, 120.0)],
                    selectable=True,
                ),
                charts=[
                    # Exact chart_name match -> split timing
                    models.ParsedChart(
                        summary=models.ChartSummary(
                            "dance-single", "hard", "standard", 8, "SplitA", "", 1
                        ),
                        times_sec=[0.0],
                        arrow_rows=["1000"],
                        column_codes=[64],
                    ),
                    # Fallback by (difficulty, meter) when chart_name differs
                    models.ParsedChart(
                        summary=models.ChartSummary(
                            "dance-single", "easy", "standard", 3, "OtherName", "", 0
                        ),
                        times_sec=[],
                        arrow_rows=[],
                        column_codes=[],
                    ),
                    # Unmatched chart (no matching diff/meter in simfile)
                    models.ParsedChart(
                        summary=models.ChartSummary(
                            "dance-single", "medium", "standard", 5, "", "", 1
                        ),
                        times_sec=[0.5],
                        arrow_rows=["1000"],
                        column_codes=[64],
                    ),
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="s1.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="s1.ogg",
                warnings=[],
            )
            cp = sdir / "s1.chart.json"
            cp.write_text(json.dumps(pack.as_dict()), encoding="utf-8")

            # Dry run does not mutate file.
            dry = backfill_timing_cli.backfill_corpus(proc, raw, dry_run=True)
            self.assertEqual(dry["updated"], 1)
            self.assertEqual(dry["split_charts"], 1)

            # Real run writes metadata and split chart timing_segments.
            rc = backfill_timing_cli.main(
                ["--processed_dir", str(proc), "--raw_dir", str(raw)]
            )
            self.assertEqual(rc, 0)
            written = json.loads(cp.read_text(encoding="utf-8"))
            self.assertEqual(len(written["metadata"]["timing_segments"]), 1)
            self.assertEqual(len(written["charts"][0]["timing_segments"]), 1)
            self.assertNotIn("timing_segments", written["charts"][1])

            # Re-running sees unchanged when everything matches.
            again = backfill_timing_cli.backfill_corpus(proc, raw)
            self.assertEqual(again["unchanged"], 1)
            self.assertEqual(again["updated"], 0)

            # Mutating chart-level timing triggers changed=True branch even when metadata matches.
            written["charts"][1]["timing_segments"] = [
                {"start_beat": 0.0, "start_time_sec": 0.0, "bpm": 99.0}
            ]
            cp.write_text(json.dumps(written), encoding="utf-8")
            fixed = backfill_timing_cli.backfill_corpus(proc, raw)
            self.assertEqual(fixed["updated"], 1)
            self.assertNotIn(
                "timing_segments",
                json.loads(cp.read_text(encoding="utf-8"))["charts"][1],
            )
            # Mutating metadata segment length triggers changed=True via _segments_equal length check.
            written2 = json.loads(cp.read_text(encoding="utf-8"))
            written2["metadata"]["timing_segments"].append(
                {"start_beat": 4.0, "start_time_sec": 2.0, "bpm": 120.0}
            )
            cp.write_text(json.dumps(written2), encoding="utf-8")
            self.assertEqual(
                backfill_timing_cli.backfill_corpus(proc, raw)["updated"], 1
            )

    def test_match_simfile_charts_exact_after_fallback_steals_deque(self) -> None:
        from stepcovnet.dataset_prep import msd_parser

        sc_a = msd_parser.ParsedChartBlock(
            properties={
                "STEPSTYPE": "dance-single",
                "DIFFICULTY": "Hard",
                "METER": "8",
                "CHARTNAME": "A",
            }
        )
        sc_b = msd_parser.ParsedChartBlock(
            properties={
                "STEPSTYPE": "dance-single",
                "DIFFICULTY": "Hard",
                "METER": "8",
                "CHARTNAME": "B",
            }
        )
        sim = msd_parser.ParsedSimfile(properties={}, charts=[sc_a, sc_b], is_ssc=True)
        # First exported chart has unknown name -> fallback pops sc_a from by_diff_meter.
        # Second exported chart matches "A" via by_full -> sc_a no longer in by_diff_meter!
        ch_fallback = models.ParsedChart(
            summary=models.ChartSummary(
                "dance-single", "hard", "standard", 8, "Missing", "", 0
            ),
            times_sec=[],
            arrow_rows=[],
            column_codes=[],
        )
        ch_exact = models.ParsedChart(
            summary=models.ChartSummary(
                "dance-single", "hard", "standard", 8, "A", "", 0
            ),
            times_sec=[],
            arrow_rows=[],
            column_codes=[],
        )
        matched = backfill_timing_cli._match_simfile_charts(
            sim, [ch_fallback, ch_exact]
        )
        self.assertEqual(matched, [sc_a, sc_a])

    def test_validate_timing_segments_rejects_invalid_sequences(self) -> None:
        with self.assertRaises(ValueError):
            backfill_timing_cli._validate_timing_segments([], context="empty")
        with self.assertRaises(ValueError):
            backfill_timing_cli._validate_timing_segments(
                [models.TimingSegment(0.0, 0.0, 0.0)], context="zero_bpm"
            )
        with self.assertRaises(ValueError):
            backfill_timing_cli._validate_timing_segments(
                [
                    models.TimingSegment(1.0, 0.0, 120.0),
                    models.TimingSegment(1.0, 1.0, 120.0),
                ],
                context="bad_beat",
            )
        with self.assertRaises(ValueError):
            backfill_timing_cli._validate_timing_segments(
                [
                    models.TimingSegment(0.0, 1.0, 120.0),
                    models.TimingSegment(1.0, 0.5, 120.0),
                ],
                context="bad_time",
            )
