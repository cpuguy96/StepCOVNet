from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    arrow_rows,
    backfill_rolls_cli,
    models,
    simfile_adapter,
    simfile_parser,
)

_SAMPLE_SM_WITH_ROLLS = """#TITLE:Roll Test Song;
#ARTIST:Tester;
#MUSIC:song.ogg;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Challenge:
     10:
     0.0,0.0,0.0,0.0,0.0:
4000
0000
3000
0000
,
2004
0000
3003
1000
;
"""


class RollEncodingTests(unittest.TestCase):
    """Tests for sparse roll-head encoding, ParsedChart roundtrip, and backfill CLI."""

    def test_build_and_encode_preserves_quaternary_codes_and_sparse_roll_heads(
        self,
    ) -> None:
        timed_notes = [
            simfile_parser.TimedNote(
                time=0.0,
                note=simfile_parser.Note(
                    beat=0.0, column=0, note_type=simfile_parser.NoteType.ROLL_HEAD
                ),
            ),
            simfile_parser.TimedNote(
                time=1.0,
                note=simfile_parser.Note(
                    beat=2.0, column=0, note_type=simfile_parser.NoteType.TAIL
                ),
            ),
            simfile_parser.TimedNote(
                time=2.0,
                note=simfile_parser.Note(
                    beat=4.0, column=0, note_type=simfile_parser.NoteType.HOLD_HEAD
                ),
            ),
            simfile_parser.TimedNote(
                time=2.0,
                note=simfile_parser.Note(
                    beat=4.0, column=3, note_type=simfile_parser.NoteType.ROLL_HEAD
                ),
            ),
            simfile_parser.TimedNote(
                time=3.0,
                note=simfile_parser.Note(
                    beat=6.0, column=0, note_type=simfile_parser.NoteType.TAIL
                ),
            ),
            simfile_parser.TimedNote(
                time=3.0,
                note=simfile_parser.Note(
                    beat=6.0, column=3, note_type=simfile_parser.NoteType.TAIL
                ),
            ),
        ]
        times, rows, codes, roll_heads, _stats = (
            arrow_rows.encode_timed_chart_rows_with_rolls(timed_notes)
        )
        self.assertEqual(len(times), 4)
        self.assertEqual(rows, ["2000", "3000", "2002", "3003"])
        self.assertEqual(codes, [int(r, 4) for r in rows])
        # Step 0 has roll on panel 0 (bitmask 1); step 2 has hold on panel 0 + roll on panel 3 (bitmask 8).
        self.assertEqual(roll_heads, [[0, 1], [2, 8]])

        # Legacy 4-tuple API remains bit-identical.
        t_leg, r_leg, c_leg, _ = arrow_rows.encode_timed_chart_rows(timed_notes)
        self.assertEqual((t_leg, r_leg, c_leg), (times, rows, codes))

    def test_parsed_chart_roundtrip_and_backfill_rolls_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            raw_pack = root / "raw" / "pack_a" / "song_1"
            raw_pack.mkdir(parents=True)
            (raw_pack / "song.sm").write_text(_SAMPLE_SM_WITH_ROLLS, encoding="utf-8")
            (raw_pack / "song.ogg").write_bytes(b"OggS")

            parsed = simfile_adapter.parse_song_pack(
                raw_pack,
                simfile_name="song.sm",
                normalized_bundle="pack_a",
                normalized_id="song_1",
                source_pack_relpath="pack_a/song_1",
            )
            self.assertIsNotNone(parsed.pack)
            assert parsed.pack is not None
            self.assertEqual(len(parsed.pack.charts), 1)
            self.assertEqual(parsed.pack.charts[0].roll_heads, [[0, 1], [2, 8]])

            # Simulate an older .chart.json written before roll_heads existed.
            proc_song = root / "proc" / "pack_a" / "song_1"
            proc_song.mkdir(parents=True)
            payload = parsed.pack.as_dict()
            payload["charts"][0].pop("roll_heads", None)
            chart_json = proc_song / "song_1.chart.json"
            chart_json.write_text(json.dumps(payload), encoding="utf-8")

            # Old files load with empty roll_heads by default.
            loaded_old = models.ParsedSongPack.from_dict(
                json.loads(chart_json.read_text(encoding="utf-8"))
            )
            self.assertEqual(loaded_old.charts[0].roll_heads, [])

            # Dry run reports update without modifying file.
            dry = backfill_rolls_cli.backfill_corpus_rolls(
                root / "proc", root / "raw", dry_run=True
            )
            self.assertEqual(dry["updated"], 1)
            self.assertEqual(dry["charts_with_rolls"], 1)
            self.assertEqual(dry["total_roll_panels"], 2)
            self.assertNotIn(
                "roll_heads",
                json.loads(chart_json.read_text(encoding="utf-8"))["charts"][0],
            )

            # Real run writes sparse roll_heads and is idempotent on rerun.
            stats1 = backfill_rolls_cli.backfill_corpus_rolls(
                root / "proc", root / "raw", dry_run=False
            )
            self.assertEqual(stats1["updated"], 1)
            self.assertEqual(stats1["mismatched_charts"], 0)
            reloaded = models.ParsedSongPack.from_dict(
                json.loads(chart_json.read_text(encoding="utf-8"))
            )
            self.assertEqual(reloaded.charts[0].roll_heads, [[0, 1], [2, 8]])

            stats2 = backfill_rolls_cli.backfill_corpus_rolls(
                root / "proc", root / "raw", dry_run=False
            )
            self.assertEqual(stats2["updated"], 0)
            self.assertEqual(stats2["unchanged"], 1)


if __name__ == "__main__":
    unittest.main()
