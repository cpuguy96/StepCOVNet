from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np

from stepcovnet.dataset_prep import constants, feature_extract, models


class FeatureExtractTest(unittest.TestCase):
    def test_save_npy_atomic_and_error_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = pathlib.Path(tmpdir) / "sub" / "arr.npy"
            arr = np.arange(6, dtype=np.float32).reshape(2, 3)
            feature_extract.save_npy_atomic(arr, out_path)
            np.testing.assert_array_equal(np.load(out_path), arr)

            err_path = pathlib.Path(tmpdir) / "sub" / "fail.npy"
            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.feature_extract.np.save",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                feature_extract.save_npy_atomic(arr, err_path)
            self.assertEqual(list(err_path.parent.glob("*.tmp.npy")), [])

    def test_load_parsed_chart_json_and_find_sibling_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = pathlib.Path(tmpdir)
            chart_p = sdir / "song.chart.json"
            pack = models.ParsedSongPack(
                schema_version=constants.SCHEMA_VERSION,
                normalized_bundle="b",
                normalized_id="song",
                source_pack_relpath="b/song",
                source_simfile="song.ssc",
                metadata=models.SimfileMetadata(
                    title="T",
                    artist="A",
                    subtitle="",
                    music_filename="m.wav",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[models.BpmSegment(0.0, 120.0)],
                    selectable=True,
                ),
                charts=[],
                default_chart_index=0,
                available_charts=[],
                audio_filename="a.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="a.ogg",
                warnings=[],
            )
            chart_p.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
            loaded = feature_extract.load_parsed_chart_json(chart_p)
            self.assertEqual(loaded.normalized_id, "song")

            # No audio present.
            self.assertIsNone(feature_extract.find_sibling_audio(chart_p, "", ""))
            # Glob fallback finds arbitrary audio file.
            other = sdir / "random.flac"
            other.write_bytes(b"f")
            self.assertEqual(
                feature_extract.find_sibling_audio(chart_p, "missing.ogg", ""),
                other,
            )
            # Stem match wins over glob fallback.
            stem = sdir / "song.mp3"
            stem.write_bytes(b"m")
            self.assertEqual(
                feature_extract.find_sibling_audio(chart_p, "missing.ogg", ""),
                stem,
            )
            # Explicit audio_filename wins over stem match.
            explicit = sdir / "a.ogg"
            explicit.write_bytes(b"a")
            self.assertEqual(
                feature_extract.find_sibling_audio(chart_p, "a.ogg", "m.wav"),
                explicit,
            )

    def test_parse_excluded_ids(self) -> None:
        self.assertEqual(feature_extract.parse_excluded_ids(None), set())
        self.assertEqual(
            feature_extract.parse_excluded_ids(["a, b", " , c ", "a"]),
            {"a", "b", "c"},
        )
