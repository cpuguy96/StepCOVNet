from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import media, sm_format


class GeneratorMediaTest(unittest.TestCase):
    def test_export_copies_reference_sm_video_art_and_resyncs_bgchanges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "src_song"
            src_dir.mkdir()
            src_audio = src_dir / "Common World Domination.ogg"
            src_audio.write_bytes(b"OggS")
            (src_dir / "Common World Domination.avi").write_bytes(b"RIFFAVI")
            (src_dir / "common world domination bn.png").write_bytes(b"PNG-BN")
            (src_dir / "common world domination bg.png").write_bytes(b"PNG-BG")
            (src_dir / "cdtitle.png").write_bytes(b"PNG-CD")
            (src_dir / "Common World Domination.sm").write_text(
                "#TITLE:Common World Domination;\n"
                "#SUBTITLE:(SynthV Cover);\n"
                "#ARTIST:PinocchioP;\n"
                "#GENRE:Vocaloid;\n"
                "#BANNER:common world domination bn.png;\n"
                "#BACKGROUND:common world domination bg.png;\n"
                "#CDTITLE:cdtitle.png;\n"
                "#MUSIC:Common World Domination.ogg;\n"
                "#OFFSET:0.0034;\n"
                "#BPMS:0.000=150.000;\n"
                "#BGCHANGES:0.000=Common World Domination.avi=1.000=0=0=0=StretchNoLoop====,\n"
                "99999=-nosongbg-=1.000=0=0=0\n"
                ";\n",
                encoding="utf-8",
            )

            # Anchor 4 beats later (t = +1.5966s -> #OFFSET = -1.596600 at 150 BPM).
            grid = beat_tracking.BeatGrid(
                beat_times=np.array(
                    [1.5966 + 0.4 * i for i in range(8)], dtype=np.float64
                ),
                downbeat_times=np.array([1.5966, 3.1966], dtype=np.float64),
                bpm=150.0,
                tracker="oracle",
            )
            out = sm_format.OutputData(
                title="Common World Domination",
                bpm=150,
                notes={"Challenge": [("1.9966", "0001")]},
                offset=-1.5966,
                beat_grid=grid,
                meters={"Challenge": 11},
            )
            exp = sm_format.export_stepmania_song_folder(
                out, audio_path=src_audio, output_dir=root / "out"
            )
            self.assertTrue((exp.song_dir / "Common World Domination.avi").is_file())
            self.assertTrue((exp.song_dir / "common world domination bn.png").is_file())
            self.assertTrue((exp.song_dir / "common world domination bg.png").is_file())
            self.assertTrue((exp.song_dir / "cdtitle.png").is_file())
            self.assertEqual(len(exp.copied_media), 4)

            sm_txt = exp.sm_path.read_text(encoding="utf-8")
            self.assertIn("#ARTIST:PinocchioP;", sm_txt)
            self.assertIn("#SUBTITLE:(SynthV Cover);", sm_txt)
            self.assertIn("#GENRE:Vocaloid;", sm_txt)
            self.assertIn("#BANNER:common world domination bn.png;", sm_txt)
            self.assertIn("#BACKGROUND:common world domination bg.png;", sm_txt)
            self.assertIn("#CDTITLE:cdtitle.png;", sm_txt)
            self.assertIn(
                "#BGCHANGES:-4.000=Common World Domination.avi=1.000=0=0=0=StretchNoLoop====",
                sm_txt,
            )

    def test_heuristic_discovery_without_reference_sm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "song_dir"
            src_dir.mkdir()
            src_audio = src_dir / "my_track.ogg"
            src_audio.write_bytes(b"OggS")
            (src_dir / "my_track.mp4").write_bytes(b"MP4")
            (src_dir / "my_track-bg.png").write_bytes(b"BG")
            (src_dir / "my_track-bn.png").write_bytes(b"BN")
            (src_dir / "my_track-jacket.jpg").write_bytes(b"JK")

            found = media.discover_sibling_media(src_audio)
            self.assertIsNotNone(found.banner)
            self.assertIsNotNone(found.background)
            self.assertIsNotNone(found.jacket)
            self.assertEqual(len(found.videos), 1)

            bg = media.format_bgchanges(found, target_offset=-0.5, target_bpm=120.0)
            self.assertIn("-1.000=my_track.mp4=1.000=0=0=0=StretchNoLoop====", bg)

    def test_shared_directory_ignores_unrelated_media_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            downloads = root / "Downloads"
            downloads.mkdir()
            for name in ("song_a.mp3", "song_b.mp3", "song_c.mp3", "sweatpants.mp3"):
                (downloads / name).write_bytes(b"MP3")
            (downloads / "unrelated_movie.mp4").write_bytes(b"VID")
            (downloads / "random_bg.png").write_bytes(b"IMG")
            (downloads / "sweatpants.mp4").write_bytes(b"MATCH")
            (root / "outside.avi").write_bytes(b"SECRET")
            (downloads / "sweatpants.sm").write_text(
                "#MUSIC:sweatpants.mp3;\n#BGCHANGES:0.000=../outside.avi=1.000;\n",
                encoding="utf-8",
            )

            found = media.discover_sibling_media(downloads / "sweatpants.mp3")
            self.assertIsNone(found.background)
            self.assertEqual([v.name for v in found.videos], ["sweatpants.mp4"])

            # Idempotent in-place copy succeeds without SameFileError.
            copied = media.copy_sibling_media(found, downloads)
            self.assertEqual([p.name for p in copied], ["sweatpants.mp4"])


if __name__ == "__main__":
    unittest.main()
