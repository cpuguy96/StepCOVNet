from __future__ import annotations

import unittest

from stepcovnet.dataset_prep import simfile_parser, timing_engine


class TimingEngineModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in timing_engine.__all__))
        for sym in timing_engine.__all__:
            self.assertTrue(hasattr(timing_engine, sym), msg=sym)
            self.assertTrue(hasattr(simfile_parser, sym), msg=sym)

    def test_time_chart_notes_basic(self) -> None:
        sm_text = (
            "#TITLE:Test;\n"
            "#OFFSET:-0.000;\n"
            "#BPMS:0.000=120.000;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     :\n"
            "     Challenge:\n"
            "     10:\n"
            "     0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
        )
        sim = simfile_parser.parse_simfile_text(sm_text)
        timed = timing_engine.time_chart_notes(sim, sim.charts[0])
        self.assertEqual(len(timed), 4)
        self.assertAlmostEqual(timed[1].time, 0.5, places=6)

    def test_iter_chart_notes_ignores_comment_blank_lines_in_measure(self) -> None:
        ssc_text = (
            "#VERSION:0.83;\n"
            "#TITLE:CommentInMeasure;\n"
            "#OFFSET:0.0;\n"
            "#BPMS:0.0=120.0;\n"
            "#NOTEDATA:;\n"
            "#STEPSTYPE:dance-single;\n"
            "#DIFFICULTY:Hard;\n"
            "#METER:8;\n"
            "#NOTES:\n"
            "1000\n"
            "// mid-measure comment\n"
            "0100\n"
            "\n"
            "0010\n"
            "0001\n"
            ";\n"
        )
        sim = simfile_parser.parse_simfile_text(ssc_text)
        notes = list(timing_engine.iter_chart_notes(sim.charts[0]))
        self.assertEqual([float(n.beat) for n in notes], [0.0, 1.0, 2.0, 3.0])

    def test_timing_data_from_simfile_ssc_scrolls_without_bpms_inherits_song_bpms(
        self,
    ) -> None:
        ssc_text = (
            "#VERSION:0.83;\n"
            "#TITLE:ScrollOverride;\n"
            "#OFFSET:0.0;\n"
            "#BPMS:0.0=150.0;\n"
            "#NOTEDATA:;\n"
            "#STEPSTYPE:dance-single;\n"
            "#DIFFICULTY:Hard;\n"
            "#METER:8;\n"
            "#SCROLLS:0.0=1.0,4.0=2.0;\n"
            "#NOTES:\n"
            "1000\n0100\n0010\n0001\n;\n"
        )
        sim = simfile_parser.parse_simfile_text(ssc_text)
        timed = timing_engine.time_chart_notes(sim, sim.charts[0])
        self.assertEqual(len(timed), 4)
        self.assertAlmostEqual(timed[1].time, 0.4, places=6)

    def test_timing_engine_handles_unsorted_timing_events(self) -> None:
        import decimal

        sorted_td = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0.0=120.0,4.0=180.0"),
            stops=simfile_parser.parse_beat_values("2.0=0.5,6.0=0.25"),
            delays=simfile_parser.parse_beat_values("1.0=0.2,5.0=0.1"),
            warps=simfile_parser.parse_beat_values("8.0=1.0,10.0=1.0"),
            offset=decimal.Decimal("0.0"),
        )
        unsorted_td = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("4.0=180.0,0.0=120.0"),
            stops=simfile_parser.parse_beat_values("6.0=0.25,2.0=0.5"),
            delays=simfile_parser.parse_beat_values("5.0=0.1,1.0=0.2"),
            warps=simfile_parser.parse_beat_values("10.0=1.0,8.0=1.0"),
            offset=decimal.Decimal("0.0"),
        )
        eng_s = timing_engine.TimingEngine(sorted_td)
        eng_u = timing_engine.TimingEngine(unsorted_td)
        for beat in (0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12):
            f = simfile_parser.parse_beat(str(beat))
            self.assertEqual(eng_u.hittable(f), eng_s.hittable(f))
            self.assertAlmostEqual(eng_u.time_at(f), eng_s.time_at(f), places=9)
