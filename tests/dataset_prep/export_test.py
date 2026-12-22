from __future__ import annotations

import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import config, constants, export, models


def _sample_pack(*, difficulty: str = "hard") -> models.ParsedSongPack:
    return models.ParsedSongPack(
        schema_version=constants.SCHEMA_VERSION,
        normalized_bundle="b",
        normalized_id="s",
        source_pack_relpath="b/s",
        source_simfile="s.ssc",
        metadata=models.SimfileMetadata(
            title="",
            artist="A",
            subtitle="",
            music_filename="src.ogg",
            offset_sec=0.0,
            initial_bpm=120.0,
            bpm_segments=[models.BpmSegment(0.0, 120.0)],
            selectable=True,
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    "dance-single", difficulty, "standard", 8, "", "", 1
                ),
                times_sec=[0.5],
                arrow_rows=["1000"],
                column_codes=[64],
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename="s.ogg",
        audio_source="music_tag",
        audio_resolved_relpath="src.ogg",
        warnings=[],
    )


class ExportTest(unittest.TestCase):
    def test_render_legacy_txt_uses_custom_for_empty_difficulty(self) -> None:
        text = export.render_legacy_txt(_sample_pack(difficulty=""))
        self.assertIn("TITLE s", text)
        self.assertIn("DIFFICULTY Custom", text)

    def test_output_audio_filename_handles_no_extension(self) -> None:
        self.assertEqual(export.output_audio_filename("song", "audiofile"), "song")
        self.assertEqual(export.output_audio_filename("song", "A.OGG"), "song.ogg")

    def test_write_song_pack_edge_cases_and_worker_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            raw = root / "raw"
            raw.mkdir()
            out = root / "out"
            pack = _sample_pack()

            # Pre-create stale tmp dir to exercise cleanup branch.
            stale_tmp = out / "b" / "s.tmp"
            stale_tmp.mkdir(parents=True)
            (stale_tmp / "old").write_text("x", encoding="utf-8")

            # Missing audio raises FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                export.write_song_pack(
                    pack,
                    raw_pack_dir=raw,
                    output_dir=out,
                    prep_config=config.PrepConfig(),
                )

            (raw / "src.ogg").write_bytes(b"audio")
            final_dir = export.song_output_dir(out, "b", "s")
            final_dir.mkdir(parents=True)
            (final_dir / "old.txt").write_text("stale", encoding="utf-8")

            written = export.write_song_pack(
                pack,
                raw_pack_dir=raw,
                output_dir=out,
                prep_config=config.PrepConfig(export_legacy_txt=True),
            )
            self.assertTrue((written / "s.txt").is_file())
            self.assertFalse((written / "old.txt").exists())

            wr = export.WorkerResult(
                normalized_bundle="b",
                normalized_id="s",
                output_relpath="b/s",
                source_pack="b/s",
                result="pack_exported",
                reason=None,
                warnings=[],
                charts_exported=1,
                charts_skipped=0,
                chart_skips=[],
            )
            saved = export.save_worker_result(wr, out)
            self.assertTrue(saved.is_file())
