"""Mirrored fast unit tests for ``stepcovnet.dataset_prep.msd_parser``."""

from __future__ import annotations

import fractions
import unittest

from stepcovnet.dataset_prep import msd_parser, simfile_parser


class MsdParserModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in msd_parser.__all__))
        for sym in msd_parser.__all__:
            self.assertTrue(hasattr(msd_parser, sym), msg=sym)
            self.assertTrue(hasattr(simfile_parser, sym), msg=sym)

    def test_parse_msd_and_beat_values(self) -> None:
        params = list(
            msd_parser.parse_msd("#TITLE:Hello;#BPMS:0.000=120.0,4.000=140.0;")
        )
        self.assertEqual(params[0].key, "TITLE")
        self.assertEqual(params[0].value, "Hello")
        bvs = msd_parser.parse_beat_values(params[1].value)
        self.assertEqual(len(bvs), 2)
        self.assertEqual(bvs[1].beat, fractions.Fraction(4, 1))
