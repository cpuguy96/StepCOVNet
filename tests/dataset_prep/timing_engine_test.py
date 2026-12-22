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

    def test_timing_engine_edge_cases_and_canonical_segments(self) -> None:
        import decimal

        # Nested warp inside an earlier warp (warp_end <= ends[-1].beat)
        nested = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120"),
            stops=[],
            delays=[],
            warps=simfile_parser.parse_beat_values("2=4,3=1"),
            offset=decimal.Decimal("0"),
        )
        segs = timing_engine.build_canonical_timing_segments(nested)
        self.assertEqual(len(segs), 1)

        # Leading keysound bracket without preceding note char
        cleaned, ks = timing_engine.strip_keysound_indices("[5]1000")
        self.assertEqual(cleaned, "1000")
        self.assertEqual(ks, [None, None, None, None])

        # Chart block with no notes raises ValueError
        with self.assertRaises(ValueError):
            list(
                timing_engine.iter_chart_notes(
                    simfile_parser.ParsedChartBlock(properties={})
                )
            )

        # Negative/zero-only BPM raises ValueError
        neg_only = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=-120"),
            stops=[],
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        with self.assertRaises(ValueError):
            timing_engine.build_canonical_timing_segments(neg_only)

        # Stop/warp causing negative time rewind followed by forward segment
        rewind = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,4=120,8=120"),
            stops=simfile_parser.parse_beat_values("0=2.0,4=-1.0"),
            delays=[],
            warps=simfile_parser.parse_beat_values("2=1.0"),
            offset=decimal.Decimal("0"),
        )
        segs_rw = timing_engine.build_canonical_timing_segments(rewind)
        self.assertGreaterEqual(len(segs_rw), 1)

        # Delay overlapping stop then beat resumes mid-segment after max_t
        overlap_mid = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,4=240,8=240"),
            stops=simfile_parser.parse_beat_values("0=0.5,2=-5.0"),
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        segs_om = timing_engine.build_canonical_timing_segments(overlap_mid)
        self.assertGreaterEqual(len(segs_om), 1)

        # Equal-BPM contiguous segment with fractional gap (coalesced without shift)
        neg_mid = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,2=120,4=120"),
            stops=simfile_parser.parse_beat_values("0=0.75"),
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        segs_nm = timing_engine.build_canonical_timing_segments(neg_mid)
        self.assertEqual(len(segs_nm), 1)

        # Negative stop that ends strictly before next beat inside a finite span (non-int b_resume)
        rewind_span = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,4=120"),
            stops=simfile_parser.parse_beat_values("0=1.0,2=-0.35"),
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        self.assertGreaterEqual(
            len(timing_engine.build_canonical_timing_segments(rewind_span)), 1
        )

        # Finite rewind span where t1 > max_t + 1e-4 yet b_resume >= b1 - 1e-4 (slow BPM)
        rewind_short = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=30,2=120"),
            stops=simfile_parser.parse_beat_values("0=5.0,1=-1.99985"),
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        self.assertGreaterEqual(
            len(timing_engine.build_canonical_timing_segments(rewind_short)), 1
        )

        # Rewind where final unbounded span starts behind max_t with fractional beat
        rewind_tail = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,2=120"),
            stops=simfile_parser.parse_beat_values("1=1.35,2=-0.85"),
            delays=[],
            warps=[],
            offset=decimal.Decimal("0"),
        )
        self.assertGreaterEqual(
            len(timing_engine.build_canonical_timing_segments(rewind_tail)), 1
        )

        # Sub-beat fractional gap (0.25s at 120 BPM = 0.5 beats, int_drop == 0)
        frac_gap = timing_engine.TimingData(
            bpms=simfile_parser.parse_beat_values("0=120,2=150"),
            stops=simfile_parser.parse_beat_values("0=0.25"),
            delays=[],
            warps=[simfile_parser.parse_beat_values("1=0.5")[0]],
            offset=decimal.Decimal("0"),
        )
        self.assertGreaterEqual(
            len(timing_engine.build_canonical_timing_segments(frac_gap)), 1
        )
