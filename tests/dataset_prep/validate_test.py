from __future__ import annotations

import unittest

from stepcovnet.dataset_prep import constants, models, validate


def _sample_pack() -> models.ParsedSongPack:
    return models.ParsedSongPack(
        schema_version=constants.SCHEMA_VERSION,
        normalized_bundle="b",
        normalized_id="s",
        source_pack_relpath="b/s",
        source_simfile="s.ssc",
        metadata=models.SimfileMetadata(
            title="S",
            artist="A",
            subtitle="",
            music_filename="s.ogg",
            offset_sec=0.0,
            initial_bpm=120.0,
            bpm_segments=[models.BpmSegment(0.0, 120.0)],
            selectable=True,
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    "dance-single", "hard", "standard", 8, "", "", 2
                ),
                times_sec=[0.5, 1.0],
                arrow_rows=["1000", "0100"],
                column_codes=[64, 16],
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename="s.ogg",
        audio_source="music_tag",
        audio_resolved_relpath="s.ogg",
        warnings=[],
    )


class ValidateTest(unittest.TestCase):
    def test_times_monotonic_cases(self) -> None:
        self.assertTrue(validate.times_monotonic([]))
        self.assertTrue(validate.times_monotonic([1.0]))
        self.assertTrue(validate.times_monotonic([1.0, 1.0, 2.0]))
        self.assertFalse(validate.times_monotonic([2.0, 1.0]))

    def test_validate_parsed_pack_valid_and_all_errors(self) -> None:
        self.assertEqual(validate.validate_parsed_pack(_sample_pack()), [])

        no_audio_or_charts = _sample_pack()
        no_audio_or_charts.audio_filename = ""
        no_audio_or_charts.charts = []
        errs = validate.validate_parsed_pack(no_audio_or_charts)
        self.assertIn("no_audio", errs)
        self.assertIn("no_exportable_charts", errs)

        bad_chart = _sample_pack()
        bad_chart.charts[0].arrow_rows = []
        bad_chart.charts[0].times_sec = [2.0, 1.0]
        errs = validate.validate_parsed_pack(bad_chart)
        self.assertIn("chart_0_empty", errs)
        self.assertIn("chart_0_length_mismatch", errs)
        self.assertIn("chart_0_non_monotonic_times", errs)
