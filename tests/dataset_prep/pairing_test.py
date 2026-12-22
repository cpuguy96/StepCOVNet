import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import pairing


class PairingTest(unittest.TestCase):
    def test_list_audio_chart_pairs_finds_match(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = pathlib.Path(tmpdir) / "song.ogg"
            chart_path = pathlib.Path(tmpdir) / "song.txt"
            with pathlib.Path(audio_path).open("wb") as audio_file:
                audio_file.write(b"audio")
            with pathlib.Path(chart_path).open("w") as chart_file:
                chart_file.write("TITLE test\nBPM 120\nNOTES\n")
            pairs = pairing.list_audio_chart_pairs(tmpdir)
            self.assertEqual(pairs, [(str(audio_path), str(chart_path))])

    def test_list_training_samples_falls_back_to_legacy_txt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = pathlib.Path(tmpdir) / "song.ogg"
            chart_path = pathlib.Path(tmpdir) / "song.txt"
            audio_path.write_bytes(b"audio")
            chart_path.write_text("TITLE test\nBPM 120\nNOTES\n")
            self.assertEqual(
                pairing.list_training_samples(tmpdir),
                [(str(audio_path), str(chart_path), 0)],
            )

    def test_list_unique_audio_paths_and_split_errors(self):
        import json

        from stepcovnet.dataset_prep import constants, models, training_index

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            # No audio/chart pairs raises ValueError.
            with self.assertRaises(ValueError):
                pairing.list_unique_audio_paths(str(root))
            # Split without training_index.json raises ValueError.
            with self.assertRaises(ValueError):
                pairing.list_training_samples(str(root), split="train")

            # Legacy txt fallback in list_unique_audio_paths.
            legacy = root / "legacy"
            legacy.mkdir()
            audio = legacy / "song.ogg"
            audio.write_bytes(b"a")
            (legacy / "song.txt").write_text("TITLE t\nBPM 120\nNOTES\n")
            (legacy / "orphan.ogg").write_bytes(b"b")
            paths, out_root = pairing.list_unique_audio_paths(str(legacy))
            self.assertEqual(paths, [str(audio)])
            self.assertEqual(out_root, str(legacy))

            # Fallback to list_audio_chart_pairs when list_training_samples returns empty.
            import unittest.mock

            with unittest.mock.patch(
                "stepcovnet.dataset_prep.pairing.list_training_samples",
                return_value=[],
                autospec=True,
            ):
                paths_fb, root_fb = pairing.list_unique_audio_paths(str(legacy))
            self.assertEqual(paths_fb, [str(audio)])
            self.assertEqual(root_fb, str(legacy))

            # Prepared chart.json directory without training_index.json.
            prep = root / "prep"
            sdir = prep / "b" / "s"
            sdir.mkdir(parents=True)
            (sdir / "s.ogg").write_bytes(b"ogg")
            pack = models.ParsedSongPack(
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
                            "dance-single", "hard", "standard", 8, "", "", 1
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
                audio_resolved_relpath="s.ogg",
                warnings=[],
            )
            (sdir / "s.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            paths_p, root_p = pairing.list_unique_audio_paths(str(prep))
            self.assertEqual(paths_p, [str((sdir / "s.ogg").resolve())])
            self.assertEqual(root_p, str(prep.resolve()))

            # With training_index.json.
            idx = training_index.build_training_index(prep, val_fraction=0.0, seed=1)
            training_index.save_training_index(idx)
            paths_i, root_i = pairing.list_unique_audio_paths(str(prep), split="train")
            self.assertEqual(paths_i, [str((sdir / "s.ogg").resolve())])
            self.assertEqual(root_i, str(prep.resolve()))
