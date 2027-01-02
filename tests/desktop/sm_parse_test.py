from __future__ import annotations

import unittest

from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import sm_parse as desktop_sm_parse

_SAMPLE_SM = """\
#TITLE:Test Track;
#SUBTITLE:Radio Edit;
#ARTIST:DJ Unit;
#MUSIC:song.wav;
#OFFSET:-0.100000;
#BPMS:0.000=120.000,4.000=150.000;
#NOTES:
     dance-single:
     StepCOVNet:
     Hard:
     8:
     0.1,0.2,0.3,0.4,0.5:
1000
0100
0011
2000
,
3000
4000
0000
3000
;
#NOTES:
     dance-single:
     StepCOVNet:
     Malformed
;
"""


class DesktopSmParseTest(unittest.TestCase):
    def test_read_and_upsert_sm_tag(self) -> None:
        self.assertEqual(desktop_sm.read_sm_tag(_SAMPLE_SM, "title"), "Test Track")
        self.assertEqual(desktop_sm.read_sm_tag(_SAMPLE_SM, "missing"), "")

        updated = desktop_sm.upsert_sm_tag(_SAMPLE_SM, "TITLE", "New;Title")
        self.assertEqual(desktop_sm.read_sm_tag(updated, "TITLE"), "New,Title")

        inserted = desktop_sm.upsert_sm_tag(_SAMPLE_SM, "JACKET", "cover.png")
        self.assertEqual(desktop_sm.read_sm_tag(inserted, "JACKET"), "cover.png")
        self.assertLess(inserted.index("#JACKET:"), inserted.index("#NOTES:"))

        inline_inserted = desktop_sm.upsert_sm_tag(
            "#TITLE:Inline;#NOTES:\n;", "ARTIST", "DJ"
        )
        self.assertIn("#TITLE:Inline;\n#ARTIST:DJ;\n#NOTES:", inline_inserted)

        appended = desktop_sm.upsert_sm_tag("#TITLE:Solo;", "ARTIST", "Artist A")
        self.assertIn("#ARTIST:Artist A;", appended)

        # Unterminated headers and repeated #NOTES: without ';' run in linear time.
        self.assertEqual(desktop_sm.read_sm_tag("#TITLE:unterminated", "TITLE"), "")
        self.assertEqual(
            desktop_sm.upsert_sm_tag("#TITLE:unterminated", "TITLE", "Clean"),
            "#TITLE:unterminated\n#TITLE:Clean;\n",
        )
        self.assertEqual(desktop_sm.summarize_sm_difficulties("#NOTES:" * 5000), [])

    def test_parse_sm_bpms_and_summarize_difficulties(self) -> None:
        self.assertEqual(desktop_sm.parse_sm_bpms(""), [(0.0, 120.0)])
        self.assertEqual(
            desktop_sm.parse_sm_bpms("0=Infinity,4=NaN,NaN=140,-Infinity=120"),
            [(0.0, 120.0)],
        )
        self.assertEqual(
            desktop_sm.parse_sm_bpms("4=140,bad=item,0=120,notpair,8=inf"),
            [(0.0, 120.0), (4.0, 140.0)],
        )

        summaries = desktop_sm.summarize_sm_difficulties(_SAMPLE_SM)
        self.assertEqual(len(summaries), 1)
        zero_offset_sm = _SAMPLE_SM.replace("#OFFSET:-0.100000;", "#OFFSET:0.0;")
        self.assertNotEqual(zero_offset_sm, _SAMPLE_SM)
        expected_zero = desktop_sm.summarize_sm_difficulties(zero_offset_sm)
        for bad_offset in ("NaN", "Infinity", "-Infinity"):
            bad_sm = _SAMPLE_SM.replace("#OFFSET:-0.100000;", f"#OFFSET:{bad_offset};")
            self.assertNotEqual(bad_sm, _SAMPLE_SM)
            self.assertEqual(
                desktop_sm.summarize_sm_difficulties(bad_sm), expected_zero
            )
        diff = summaries[0]
        self.assertEqual(diff["name"], "Hard")
        self.assertEqual(diff["meter"], 8)
        # Single-head step rows: 2 plain taps + 1 hold head + 1 roll head.
        self.assertEqual(diff["taps"], 4)
        self.assertEqual(diff["jumps"], 1)
        self.assertEqual(diff["holds"], 1)
        self.assertEqual(diff["rolls"], 1)
        self.assertEqual(diff["steps"], 5)
        self.assertGreater(diff["peak_nps"], 0.0)
        for axis in ("stream", "voltage", "air", "freeze", "chaos"):
            self.assertIn(axis, diff["radar"])
            self.assertGreaterEqual(diff["radar"][axis], 0.0)
            self.assertLessEqual(diff["radar"][axis], 1.0)

        empty_sm = (
            "#TITLE:Empty;\n"
            "#OFFSET:not-a-float;\n"
            "#BPMS:0.0=120.0;\n"
            "#NOTES:\n"
            "  dance-single:\n"
            "  StepCOVNet:\n"
            "  :\n"
            "  notanint:\n"
            "  0,0,0,0,0:\n"
            "0000\n"
            "0000\n"
            ",\n"
            "   \n"
            ";\n"
        )
        empty_summaries = desktop_sm.summarize_sm_difficulties(empty_sm)
        self.assertEqual(len(empty_summaries), 1)
        self.assertEqual(empty_summaries[0]["name"], "Challenge")
        self.assertEqual(empty_summaries[0]["meter"], 0)
        self.assertEqual(empty_summaries[0]["steps"], 0)
        self.assertEqual(empty_summaries[0]["peak_nps"], 0.0)

    def test_summarize_sm_difficulties_counts_real_hold_validity_errors(self) -> None:
        clean_diffs = desktop_sm.summarize_sm_difficulties(_SAMPLE_SM)
        self.assertTrue(clean_diffs)
        self.assertTrue(all(d["validity_errors"] == 0 for d in clean_diffs))

        # Exercise all four validity violations: nested hold (2->2), tap during hold
        # (2->1), unmatched hold end (3 without active hold), and unterminated hold.
        broken_sm = (
            "#TITLE:Broken;\n"
            "#BPMS:0.000=120.000;\n"
            "#OFFSET:0.000;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Hard:\n"
            "     8:\n"
            "     0,0,0,0,0:\n"
            "2003\n"
            "2000\n"
            "1000\n"
            "0400\n"
            ";\n"
        )
        broken_diffs = desktop_sm.summarize_sm_difficulties(broken_sm)
        self.assertEqual(len(broken_diffs), 1)
        # unmatched_3 (col3) + nested_hold (col0) + tap_during_hold (col0)
        # + 2 unterminated holds (col0, col1) = 5 violations.
        self.assertEqual(broken_diffs[0]["validity_errors"], 5)

    def test_filter_sm_difficulties_keeps_requested_and_falls_back_safely(self) -> None:
        multi_sm = (
            "#TITLE:FilterTest;\n"
            "// #NOTES: fake commented header;\n"
            "#BPMS:0.000=128.000;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Beginner:\n"
            "     1:\n"
            "     0,0,0,0,0:\n"
            "1000\n0000\n0000\n0000\n;\n"
            "// keep comment between blocks\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet: // pack v1; fixed\n"
            "     Hard:\n"
            "     8:\n"
            "     0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     :\n"
            "     10:\n"
            "     0,0,0,0,0:\n"
            "1100\n0011\n1001\n0110\n;\n"
        )
        # Reversed/duplicate/whitespace input still preserves original block order,
        # skips `//` comment semicolons & `#NOTES:`, maps blank diff to Challenge,
        # and excises unselected blocks cleanly.
        filtered = desktop_sm.filter_sm_difficulties(
            multi_sm, [" CHALLENGE ", "hard", "hard", ""]
        )
        self.assertIn("#TITLE:FilterTest;", filtered)
        self.assertIn("// keep comment between blocks", filtered)
        self.assertNotIn("Beginner:", filtered)
        names = [d["name"] for d in desktop_sm.summarize_sm_difficulties(filtered)]
        self.assertEqual(names, ["Hard", "Challenge"])

        # Empty, None, whitespace-only, no-notes, or non-matching selection retains .sm.
        self.assertEqual(desktop_sm.filter_sm_difficulties(multi_sm, None), multi_sm)
        self.assertEqual(desktop_sm.filter_sm_difficulties(multi_sm, []), multi_sm)
        self.assertEqual(desktop_sm.filter_sm_difficulties(multi_sm, ["  "]), multi_sm)
        self.assertEqual(
            desktop_sm.filter_sm_difficulties(multi_sm, ["Edit"]), multi_sm
        )
        header_only = "#TITLE:NoNotes;\n#BPMS:0.000=120.000;\n"
        self.assertEqual(
            desktop_sm.filter_sm_difficulties(header_only, ["Hard"]), header_only
        )
        # Malformed (<6 parts) and trailing unterminated (missing `;`) #NOTES blocks
        # are safely dropped.
        malformed_and_valid = (
            "#TITLE:Edge;\n"
            "#NOTES:\n     dance-single:bad;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Hard:\n"
            "     8:\n"
            "     0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
            "#NOTES:\n     dance-single:\n     unterminated"
        )
        edge_filtered = desktop_sm.filter_sm_difficulties(malformed_and_valid, ["Hard"])
        self.assertNotIn("unterminated", edge_filtered)
        self.assertNotIn("dance-single:bad", edge_filtered)
        self.assertEqual(
            [d["name"] for d in desktop_sm.summarize_sm_difficulties(edge_filtered)],
            ["Hard"],
        )

    def test_sm_parse_submodule_public_api_and_facade_parity(self) -> None:
        for name in (
            "filter_sm_difficulties",
            "parse_sm_bpms",
            "read_sm_float_tag",
            "read_sm_tag",
            "summarize_sm_difficulties",
            "upsert_sm_tag",
        ):
            self.assertIn(name, desktop_sm.__all__)
            self.assertIn(name, desktop_sm_parse.__all__)
            self.assertIs(getattr(desktop_sm, name), getattr(desktop_sm_parse, name))
        self.assertEqual(
            desktop_sm_parse.read_sm_tag(_SAMPLE_SM, "TITLE"), "Test Track"
        )
        self.assertAlmostEqual(
            desktop_sm_parse.read_sm_float_tag(_SAMPLE_SM, "OFFSET", 0.0), -0.1
        )
        self.assertEqual(
            desktop_sm_parse.parse_sm_bpms("0.000=120.000"), [(0.0, 120.0)]
        )
        self.assertEqual(
            [d["name"] for d in desktop_sm_parse.summarize_sm_difficulties(_SAMPLE_SM)],
            ["Hard"],
        )


if __name__ == "__main__":
    unittest.main()
