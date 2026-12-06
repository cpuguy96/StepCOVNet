"""Mirrored fast unit tests for ``stepcovnet.dataset_prep.timing_engine``."""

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
