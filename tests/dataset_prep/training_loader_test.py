from __future__ import annotations

import contextlib
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.dataset_prep import config, pairing, pipeline, training_loader
from stepcovnet.onset_events import charts

_FIXTURES_ROOT = (
    pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "dataset_prep"
)


class TrainingLoaderTest(unittest.TestCase):
    @contextlib.contextmanager
    def _prepared_output(self, bundle_dir: str):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = pathlib.Path(tmpdir) / "out"
            prep = config.PrepConfig(
                input_dir=str(_FIXTURES_ROOT / bundle_dir),
                output_dir=str(out_dir),
                overwrite=True,
            )
            pipeline.run_preprocess(prep)
            yield out_dir

    def test_discover_training_rows_expands_multi_chart_sm(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            rows = training_loader.discover_training_rows(out_dir)
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                [row.chart_index for row in rows],
                [0, 1],
            )
            self.assertEqual(rows[1].difficulty, "challenge")
            self.assertTrue(pathlib.Path(rows[0].audio_path).is_file())
            self.assertTrue(pathlib.Path(rows[0].chart_json_path).is_file())

    def test_list_training_samples_prefers_prepared_layout(self):
        with self._prepared_output("itl_challenge_ssc") as out_dir:
            samples = pairing.list_training_samples(out_dir)
            self.assertEqual(len(samples), 1)
            audio_path, chart_path, chart_index = samples[0]
            self.assertEqual(chart_index, 0)
            self.assertTrue(chart_path.endswith(".chart.json"))
            times = charts.load_onset_times(chart_path, chart_index=chart_index)
            self.assertIsNotNone(times)
            assert times is not None
            np.testing.assert_allclose(times, [0.0])

    def test_parse_step_chart_reads_chart_json_block(self):
        with self._prepared_output("vocaloid_multi_sm") as out_dir:
            rows = training_loader.discover_training_rows(out_dir)
            challenge = rows[1]
            times, cols = charts.parse_step_chart(
                challenge.chart_json_path,
                binary_timings=False,
                chart_index=challenge.chart_index,
            )
            expected_times = training_loader.load_chart_times_sec(
                challenge.chart_json_path,
                challenge.chart_index,
            )
            np.testing.assert_allclose(times, expected_times)
            np.testing.assert_array_equal(cols, np.asarray([16], dtype=np.int32))

    def test_filter_rows_by_step_cap(self):
        row = training_loader.TrainingChartRow(
            normalized_bundle="b",
            normalized_id="s",
            chart_index=0,
            output_relpath="b/s",
            chart_json_path="/tmp/s.chart.json",
            audio_path="/tmp/s.ogg",
            difficulty="hard",
            meter=8,
            num_steps=10,
        )
        kept = training_loader.filter_rows_by_step_cap([row], max_steps=10)
        self.assertEqual(len(kept), 1)
        self.assertEqual(
            training_loader.filter_rows_by_step_cap([row], max_steps=9),
            [],
        )

    def test_discover_training_rows_excludes_permanent_holdouts_by_default(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            in_dir = pathlib.Path(tmpdir) / "in" / "pack"
            out_dir = pathlib.Path(tmpdir) / "out"
            in_dir.mkdir(parents=True)
            dst = in_dir / "Zombie Maker"
            shutil.copytree(
                _FIXTURES_ROOT / "itl_challenge_ssc" / "[01] Golden Song",
                dst,
            )
            ssc = dst / "chart.ssc"
            ssc.write_text(
                ssc.read_text(encoding="utf-8").replace(
                    "#TITLE:Golden Song;", "#TITLE:Zombie Maker;"
                ),
                encoding="utf-8",
            )
            prep = config.PrepConfig(
                input_dir=str(pathlib.Path(tmpdir) / "in"),
                output_dir=str(out_dir),
                overwrite=True,
            )
            pipeline.run_preprocess(prep)

            self.assertEqual(training_loader.discover_training_rows(out_dir), [])
            kept = training_loader.discover_training_rows(
                out_dir, include_holdouts=True
            )
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0].normalized_id, "zombie_maker")

    def test_discover_training_rows_missing_dir_and_filesystem_fallback(self):
        import json

        from stepcovnet.dataset_prep import constants, models

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self.assertEqual(training_loader.discover_training_rows(root / "nope"), [])
            self.assertEqual(training_loader.discover_training_rows(root), [])

            # Ignored _staging chart + malformed shallow chart + valid 3-part chart
            staging = root / "_staging" / "s"
            staging.mkdir(parents=True)
            (staging / "s.chart.json").write_text("{}", encoding="utf-8")
            shallow = root / "s.chart.json"
            shallow.write_text("{}", encoding="utf-8")

            song_dir = root / "b" / "song"
            song_dir.mkdir(parents=True)
            (song_dir / "song.ogg").write_bytes(b"ogg")
            pack = models.ParsedSongPack(
                schema_version=constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="song",
                source_pack_relpath="b/song",
                source_simfile="s.ssc",
                metadata=models.SimfileMetadata(
                    title="S",
                    artist="A",
                    subtitle="",
                    music_filename="song.ogg",
                    offset_sec=0.0,
                    initial_bpm=128.0,
                    bpm_segments=[models.BpmSegment(start_beat=0.0, bpm=128.0)],
                    selectable=True,
                ),
                charts=[
                    models.ParsedChart(
                        summary=models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="hard",
                            difficulty_kind=constants.DIFFICULTY_KIND_STANDARD,
                            meter=7,
                            chart_name="",
                            credit="",
                            num_steps=1,
                        ),
                        times_sec=[0.5],
                        arrow_rows=["1000"],
                        column_codes=[64],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="song.ogg",
                audio_source=constants.AUDIO_SOURCE_MUSIC_TAG,
                audio_resolved_relpath="song.ogg",
                warnings=[],
            )
            chart_p = song_dir / "song.chart.json"
            chart_p.write_text(json.dumps(pack.as_dict()), encoding="utf-8")

            rows = training_loader.discover_training_rows(root)
            self.assertEqual(len(rows), 1)
            # name_map.json with only_exported=True skips non-exported entries.
            from stepcovnet.dataset_prep import normalize, pack_results

            nm = normalize.NameMap(
                schema_version=constants.SCHEMA_VERSION,
                raw_input_root=str(root),
                output_dir=str(root),
                entries=[
                    normalize.NameMapEntry(
                        normalized_bundle="b",
                        normalized_id="song",
                        output_relpath="b/song",
                        source_bundle="B",
                        source_pack="B/song",
                        source_simfile="s.ssc",
                        title="S",
                        artist="A",
                        audio_source="music_tag",
                        result=pack_results.PACK_RESULT_SKIPPED,
                        reason=pack_results.REASON_NO_AUDIO,
                        warnings=[],
                    )
                ],
            )
            normalize.save_name_map(nm, root, merge=False)
            self.assertEqual(
                training_loader.discover_training_rows(root, only_exported=True), []
            )
            self.assertEqual(training_loader.load_chart_meter(root / "x.txt", 0), 0)
            self.assertEqual(training_loader.load_chart_meter(chart_p, 0), 7)
            self.assertEqual(training_loader.load_chart_bpm(chart_p), 128.0)
            with self.assertRaises(IndexError):
                training_loader.load_chart_meter(chart_p, 9)
            with self.assertRaises(IndexError):
                training_loader.load_chart_times_sec(chart_p, -1)
            with self.assertRaises(IndexError):
                training_loader.load_chart_column_codes(chart_p, 3)


if __name__ == "__main__":
    unittest.main()
