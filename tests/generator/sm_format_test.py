from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import media, sm_format


class SmFormatTest(unittest.TestCase):
    def test_public_only_all_exports_and_base4(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in sm_format.__all__))
        for sym in sm_format.__all__:
            self.assertTrue(hasattr(sm_format, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in generator.__all__))

        self.assertEqual(sm_format.int_to_base4_string(0, min_digits=4), "0000")
        self.assertEqual(sm_format.int_to_base4_string(1, min_digits=4), "0001")
        with self.assertRaises(ValueError):
            sm_format.int_to_base4_string(-1)

        self.assertEqual(
            sm_format.sanitize_song_folder_name("Hello/World: Song!"),
            "Hello_World_ Song!",
        )

    def test_output_data_and_export_song_folder(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        out = sm_format.OutputData(
            title="Test;Song",
            bpm=120,
            notes={"Challenge": [("0.5", "0001"), ("1.0", "0100")]},
            beat_grid=grid,
            meters={"Challenge": 10},
        )
        txt = out.generate_txt_output()
        self.assertIn("TITLE Test;Song", txt)
        sm_txt = out.generate_sm_output(music_filename="song.ogg")
        self.assertIn("#TITLE:Test,Song;", sm_txt)
        self.assertIn("#NOTES:", sm_txt)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_audio = root / "song.ogg"
            src_audio.write_bytes(b"OggS")
            exp_dir = root / "export"
            res = sm_format.export_stepmania_song_folder(
                out, audio_path=src_audio, output_dir=exp_dir
            )
            self.assertTrue(res.sm_path.is_file())
            self.assertTrue(res.audio_path.is_file())

    def test_sibling_artist_inheritance_and_explicit_override(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        sib = media.SiblingMedia(
            artist="ATOLS feat. Hatsune Miku",
            subtitle="Remix",
            genre="Electronic",
        )
        inherited = sm_format.OutputData(
            title="Zombie Maker",
            bpm=120,
            notes={"Challenge": [("0.5", "0001")]},
            beat_grid=grid,
        ).generate_sm_output(music_filename="Zombie Maker.ogg", sibling_media=sib)
        self.assertIn("#ARTIST:ATOLS feat. Hatsune Miku;", inherited)
        self.assertIn("#SUBTITLE:Remix;", inherited)
        self.assertIn("#GENRE:Electronic;", inherited)

        explicit = sm_format.OutputData(
            title="Zombie Maker",
            artist="Custom Artist",
            subtitle="Custom Sub",
            genre="Custom Genre",
            bpm=120,
            notes={"Challenge": [("0.5", "0001")]},
            beat_grid=grid,
        ).generate_sm_output(music_filename="Zombie Maker.ogg", sibling_media=sib)
        self.assertIn("#ARTIST:Custom Artist;", explicit)
        self.assertIn("#SUBTITLE:Custom Sub;", explicit)
        self.assertIn("#GENRE:Custom Genre;", explicit)
