from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    backfill_rolls_cli,
    constants,
    models,
)


def _write_song_fixture(
    proc_root: pathlib.Path,
    raw_root: pathlib.Path,
    *,
    song_id: str,
    sim_notes: str,
    column_codes: list[int],
    existing_rolls: list[list[int]] | None = None,
    write_simfile: bool = True,
    difficulty: str = "Hard",
    chart_difficulty: str = "hard",
) -> pathlib.Path:
    raw_dir = raw_root / "b" / song_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    if write_simfile:
        (raw_dir / "chart.ssc").write_text(
            "#VERSION:0.83;\n"
            f"#TITLE:{song_id};\n"
            "#OFFSET:0.0;\n"
            "#BPMS:0.0=120.0;\n"
            "#NOTEDATA:;\n"
            "#STEPSTYPE:dance-single;\n"
            f"#DIFFICULTY:{difficulty};\n"
            "#METER:8;\n"
            f"#NOTES:\n{sim_notes}\n;\n",
            encoding="utf-8",
        )
    sdir = proc_root / "b" / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    pack = models.ParsedSongPack(
        schema_version=constants.SCHEMA_VERSION,
        normalized_bundle="b",
        normalized_id=song_id,
        source_pack_relpath=f"b/{song_id}",
        source_simfile="chart.ssc",
        metadata=models.SimfileMetadata(
            title=song_id,
            artist="A",
            subtitle="",
            music_filename=f"{song_id}.ogg",
            offset_sec=0.0,
            initial_bpm=120.0,
            bpm_segments=[models.BpmSegment(0.0, 120.0)],
            selectable=True,
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    "dance-single",
                    chart_difficulty,
                    "standard",
                    8,
                    "",
                    "",
                    len(column_codes),
                ),
                times_sec=[0.5 * i for i in range(len(column_codes))],
                arrow_rows=["2000"] * len(column_codes),
                column_codes=column_codes,
                roll_heads=existing_rolls or [],
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename=f"{song_id}.ogg",
        audio_source="music_tag",
        audio_resolved_relpath=f"{song_id}.ogg",
        warnings=[],
    )
    cp = sdir / f"{song_id}.chart.json"
    cp.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
    return cp


class BackfillRollsCliTest(unittest.TestCase):
    def test_backfill_corpus_rolls_all_branches_and_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            proc = root / "proc"
            raw = root / "raw"

            # 1. Missing simfile
            _write_song_fixture(
                proc,
                raw,
                song_id="missing_sim",
                sim_notes="",
                column_codes=[1],
                write_simfile=False,
            )
            # 2. Unmatched chart (difficulty mismatch)
            _write_song_fixture(
                proc,
                raw,
                song_id="unmatched",
                sim_notes="1000\n0000\n0000\n0000",
                column_codes=[64],
                difficulty="Easy",
                chart_difficulty="hard",
            )
            # 3. Column-code mismatch
            _write_song_fixture(
                proc,
                raw,
                song_id="bad_codes",
                sim_notes="1000\n0000\n0000\n0000",
                column_codes=[1],
            )
            # 4. Roll present -> updated
            cp_roll = _write_song_fixture(
                proc,
                raw,
                song_id="has_roll",
                sim_notes="4000\n0000\n3000\n0000",
                column_codes=[int("2000", 4), int("3000", 4)],
            )
            # 5. Stale roll_heads removed when simfile has no rolls
            cp_stale = _write_song_fixture(
                proc,
                raw,
                song_id="stale_roll",
                sim_notes="1000\n0000\n0000\n0000",
                column_codes=[int("1000", 4)],
                existing_rolls=[[0, 1]],
            )
            # 6. Already clean (unchanged)
            _write_song_fixture(
                proc,
                raw,
                song_id="clean",
                sim_notes="1000\n0000\n0000\n0000",
                column_codes=[int("1000", 4)],
            )

            dry_stats = backfill_rolls_cli.backfill_corpus_rolls(
                proc, raw, dry_run=True
            )
            self.assertEqual(dry_stats["missing_simfiles"], 1)
            self.assertEqual(dry_stats["mismatched_charts"], 2)
            self.assertEqual(dry_stats["charts_with_rolls"], 1)
            self.assertEqual(dry_stats["total_roll_panels"], 1)
            self.assertEqual(dry_stats["updated"], 2)
            self.assertEqual(dry_stats["unchanged"], 4)

            rc = backfill_rolls_cli.main(
                ["--processed_dir", str(proc), "--raw_dir", str(raw)]
            )
            self.assertEqual(rc, 0)
            roll_doc = json.loads(cp_roll.read_text(encoding="utf-8"))
            self.assertEqual(roll_doc["charts"][0]["roll_heads"], [[0, 1]])
            stale_doc = json.loads(cp_stale.read_text(encoding="utf-8"))
            self.assertNotIn("roll_heads", stale_doc["charts"][0])
