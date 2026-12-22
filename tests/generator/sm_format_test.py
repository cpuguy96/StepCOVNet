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
            jacket=pathlib.Path("sib_jacket.png"),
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
        self.assertIn("#JACKET:sib_jacket.png;", inherited)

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

    def test_format_empty_no_grid_display_bpm_and_export_branches(self) -> None:
        # format_sm_measures with empty rows (shift_beats None and explicit).
        body, off = sm_format.format_sm_measures(
            [], bpm=120.0, anchor_time_sec=1.0, beat_grid=None
        )
        self.assertEqual(body, "0000\n0000\n0000\n0000")
        self.assertAlmostEqual(off, -1.0)
        body_s, off_s = sm_format.format_sm_measures(
            [("0.0", "1000"), ("0.25", "0100")],
            bpm=120.0,
            anchor_time_sec=1.0,
            beat_grid=None,
        )
        self.assertIn("1000", body_s)
        self.assertGreater(off_s, 0.0)

        # OutputData with empty notes, no beat_grid, explicit bgchanges.
        empty_sm = sm_format.OutputData(
            title="Empty",
            bpm=120,
            notes={},
            offset=0.5,
            bgchanges="0.000=v.mp4=1.000=0=0=0=StretchNoLoop====",
        ).generate_sm_output(music_filename="e.ogg")
        self.assertIn("#BGCHANGES:0.000=v.mp4", empty_sm)
        self.assertIn("#DISPLAYBPM:120.000;", empty_sm)

        # Variable-tempo BeatGrid produces min:max #DISPLAYBPM range.
        var_bt = np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.35, 2.7, 3.05, 3.4, 3.75], dtype=np.float64
        )
        var_grid = beat_tracking.BeatGrid(
            beat_times=var_bt,
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=140.0,
            tracker="oracle",
        )
        var_sm = sm_format.OutputData(
            title="Var",
            bpm=140,
            notes={"Challenge": [("0.5", "1000")]},
            beat_grid=var_grid,
        ).generate_sm_output(music_filename="v.ogg")
        self.assertIn(":", var_sm.split("#DISPLAYBPM:")[1].split(";")[0])

        # export_stepmania_song_folder missing audio raises FileNotFoundError;
        # cover_art_bytes writes jacket<ext>; copy_media=False skips discovery;
        # discovered jacket overrides output_data jacket.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_art = sm_format.OutputData(
                title="Art",
                bpm=120,
                notes={"Easy": [("0.5", "1000")]},
                cover_art_bytes=b"JPEG",
                cover_art_ext=".jpg",
            )
            with self.assertRaises(FileNotFoundError):
                sm_format.export_stepmania_song_folder(
                    out_art, audio_path=root / "missing.ogg", output_dir=root / "out"
                )
            audio = root / "art.ogg"
            audio.write_bytes(b"OggS")
            exp_art = sm_format.export_stepmania_song_folder(
                out_art,
                audio_path=audio,
                output_dir=root / "out1",
                copy_audio=False,
                copy_media=False,
            )
            self.assertIsNotNone(exp_art.jacket_path)
            assert exp_art.jacket_path is not None
            self.assertTrue(exp_art.jacket_path.is_file())

            # Discovered sibling jacket takes precedence over embedded cover art.
            (root / "art-jacket.png").write_bytes(b"PNG-JK")
            exp_sib = sm_format.export_stepmania_song_folder(
                out_art,
                audio_path=audio,
                output_dir=root / "out2",
                copy_media=True,
                song_folder_name="CustomFolder",
            )
            self.assertEqual(exp_sib.song_dir.name, "CustomFolder")
            self.assertIsNotNone(exp_sib.jacket_path)
            assert exp_sib.jacket_path is not None
            self.assertEqual(exp_sib.jacket_path.name, "art-jacket.png")

    def test_quantize_measure_falls_back_to_192nd_divisor(self) -> None:
        # At 120 BPM (0.5 s/beat), tick 1 of 48 ticks/beat is 1/96 s.
        rows = [("0.000", "1000"), (f"{1.0 / 96.0:.9f}", "0100")]
        blocks, _offset = sm_format.format_sm_measures(
            rows, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        first_measure_lines = blocks.split("\n,\n", 1)[0].splitlines()
        self.assertEqual(len(first_measure_lines), sm_format.SM_MEASURE_DIVISORS[-1])
