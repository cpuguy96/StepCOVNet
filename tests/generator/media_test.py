from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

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

    def test_media_parsing_fallbacks_and_edge_branches(self) -> None:
        # Missing parent folder returns empty SiblingMedia.
        empty = media.discover_sibling_media("/nonexistent_dir_xyz/song.ogg")
        self.assertEqual(empty.all_files(), ())
        self.assertEqual(
            media.format_bgchanges(empty, target_offset=0.0, target_bpm=120.0), ""
        )

        # Video at near-zero start_beat snaps to 0.0.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "clip.ogg"
            src.write_bytes(b"OggS")
            vid = root / "clip.mp4"
            vid.write_bytes(b"MP4")
            (root / "misc.png").write_bytes(b"IMG")
            (root / "clip-jacket.png").write_bytes(b"JK")
            # Reference simfile with malformed OFFSET/BPMS/BGCHANGES + missing ref + -nosongbg-.
            (root / "other_name.sm").write_text(
                "#MUSIC:different.ogg;\n#OFFSET:bad;\n", encoding="utf-8"
            )
            (root / "clip.sm").write_text(
                "#OFFSET:not-a-float;\n"
                "#BPMS:noeq,bad=120,0=0,4=120,8=240;\n"
                "#BGCHANGES:,\n"
                "noeq,\n"
                "bad=clip.mp4,\n"
                "0=-nosongbg-,\n"
                "0=missing.avi,\n"
                "2=CLIP.MP4=1.000=0=0=0=StretchNoLoop====,\n"
                "10=clip.mp4=1.500;\n",
                encoding="utf-8",
            )
            found = media.discover_sibling_media(src)
            self.assertEqual(len(found.ref_bgchanges), 2)
            # Without ref_offset/ref_bpms, format_bgchanges preserves ev.beat.
            bg_raw = media.format_bgchanges(found, target_offset=0.0, target_bpm=120.0)
            self.assertIn("2.000=clip.mp4", bg_raw)
            # With ref_offset & multi-segment ref_bpms (incl. duplicate beat & beat == b0).
            sib_bpm = media.SiblingMedia(
                videos=(vid,),
                ref_offset=0.0,
                ref_bpms=((4.0, 120.0), (4.0, 150.0), (8.0, 240.0)),
                ref_bgchanges=found.ref_bgchanges,
            )
            bg_sync = media.format_bgchanges(
                sib_bpm, target_offset=-0.01, target_bpm=120.0
            )
            self.assertIn("clip.mp4", bg_sync)
            sib_mid = media.SiblingMedia(
                videos=(vid,),
                ref_offset=0.0,
                ref_bpms=((0.0, 120.0), (2.0, 240.0)),
                ref_bgchanges=found.ref_bgchanges[:1],
            )
            self.assertIn(
                "clip.mp4",
                media.format_bgchanges(sib_mid, target_offset=0.0, target_bpm=120.0),
            )
            # Video-only with tiny offset snaps start_beat to 0.000.
            bg_zero = media.format_bgchanges(
                media.SiblingMedia(videos=(vid,)), target_offset=-0.01, target_bpm=120.0
            )
            self.assertTrue(bg_zero.startswith("0.000="))

            # Multiple unrelated .sm files return None for reference simfile.
            d2 = root / "multi_sm"
            d2.mkdir()
            a2 = d2 / "track.ogg"
            a2.write_bytes(b"OggS")
            (d2 / "track_cdtitle.png").write_bytes(b"CD")
            (d2 / "one.sm").write_text("#MUSIC:x.ogg;\n", encoding="utf-8")
            (d2 / "two.sm").write_text("#MUSIC:y.ogg;\n", encoding="utf-8")
            found2 = media.discover_sibling_media(a2)
            self.assertIsNone(found2.ref_offset)
            self.assertIsNotNone(found2.cdtitle)

            # Empty .sm file (txt == "") and OSError while reading .sm.
            d3 = root / "empty_sm"
            d3.mkdir()
            a3 = d3 / "empty.ogg"
            a3.write_bytes(b"OggS")
            (d3 / "empty.sm").write_text("", encoding="utf-8")
            self.assertIsNone(media.discover_sibling_media(a3).ref_offset)
            with mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("perm"), autospec=True
            ):
                self.assertIsNone(media.discover_sibling_media(a3).ref_offset)

    def test_dimension_fallback_classifies_unnamed_banner_bg_and_jacket(self) -> None:
        def _save_png(path: pathlib.Path, size: tuple[int, int]) -> None:
            Image.new("RGB", size, (40, 80, 120)).save(path, format="PNG")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Classic DDR layout: exact audio stem 256x80 banner without -bn/-banner token.
            d1 = root / "sana"
            d1.mkdir()
            a1 = d1 / "SANA MOLLETE NE ENTE.ogg"
            a1.write_bytes(b"OggS")
            _save_png(d1 / "SANA MOLLETE NE ENTE.png", (256, 80))
            _save_png(d1 / "SANA MOLLETE NE ENTE-bg.png", (320, 240))
            _save_png(d1 / "SANA MOLLETE NE ENTE-jacket.png", (512, 512))
            _save_png(d1 / "tiny_icon.png", (138, 70))
            (d1 / "corrupt.png").write_bytes(b"not-a-valid-png")

            found1 = media.discover_sibling_media(a1)
            self.assertEqual(
                found1.banner.name if found1.banner else None,
                "SANA MOLLETE NE ENTE.png",
            )
            self.assertEqual(
                found1.background.name if found1.background else None,
                "SANA MOLLETE NE ENTE-bg.png",
            )
            self.assertEqual(
                found1.jacket.name if found1.jacket else None,
                "SANA MOLLETE NE ENTE-jacket.png",
            )

            # Tiny unnamed icon (138x70) is NOT misclassified as a banner.
            d_icon = root / "icon_only"
            d_icon.mkdir()
            a_icon = d_icon / "track.ogg"
            a_icon.write_bytes(b"OggS")
            _save_png(d_icon / "icon.png", (138, 70))
            self.assertIsNone(media.discover_sibling_media(a_icon).banner)

            # Stem-matched unclassified image beats generic alphabetically-earlier image.
            d_pref = root / "stem_pref"
            d_pref.mkdir()
            a_pref = d_pref / "zebra.ogg"
            a_pref.write_bytes(b"OggS")
            _save_png(d_pref / "aaa_other.png", (512, 160))
            _save_png(d_pref / "zebra.png", (256, 80))
            _save_png(d_pref / "scene.png", (640, 480))
            _save_png(d_pref / "cover.png", (512, 512))
            found_pref = media.discover_sibling_media(a_pref)
            self.assertEqual(
                found_pref.banner.name if found_pref.banner else None, "zebra.png"
            )
            self.assertEqual(
                found_pref.background.name if found_pref.background else None,
                "scene.png",
            )
            self.assertEqual(
                found_pref.jacket.name if found_pref.jacket else None, "cover.png"
            )

            # Explicit -bn/-bg/-jacket tokens still win over unclassified images.
            d_tok = root / "token_wins"
            d_tok.mkdir()
            a_tok = d_tok / "song.ogg"
            a_tok.write_bytes(b"OggS")
            _save_png(d_tok / "song.png", (256, 80))
            _save_png(d_tok / "song-bn.png", (418, 164))
            _save_png(d_tok / "art.png", (640, 480))
            _save_png(d_tok / "song-bg.png", (1280, 720))
            _save_png(d_tok / "sq.png", (512, 512))
            _save_png(d_tok / "song-jacket.png", (512, 512))
            found_tok = media.discover_sibling_media(a_tok)
            self.assertEqual(
                found_tok.banner.name if found_tok.banner else None, "song-bn.png"
            )
            self.assertEqual(
                found_tok.background.name if found_tok.background else None,
                "song-bg.png",
            )
            self.assertEqual(
                found_tok.jacket.name if found_tok.jacket else None, "song-jacket.png"
            )

            # Pass 1 .sm tags win over Pass 3 and are never double-assigned to another slot.
            d_sm = root / "pass1_dedup"
            d_sm.mkdir()
            a_sm = d_sm / "song.ogg"
            a_sm.write_bytes(b"OggS")
            _save_png(d_sm / "song.png", (512, 512))
            _save_png(d_sm / "logo.png", (220, 220))
            _save_png(d_sm / "fallback_bn.png", (418, 164))
            (d_sm / "song.sm").write_text(
                "#MUSIC:song.ogg;\n#BANNER:song.png;\n#CDTITLE:logo.png;\n",
                encoding="utf-8",
            )
            found_sm = media.discover_sibling_media(a_sm)
            self.assertEqual(
                found_sm.banner.name if found_sm.banner else None, "song.png"
            )
            self.assertEqual(
                found_sm.cdtitle.name if found_sm.cdtitle else None, "logo.png"
            )
            self.assertIsNone(found_sm.jacket)
            self.assertIsNone(found_sm.background)

            # Zero-dimension image returns None from _classify_image_by_size.
            zero_img_path = d_sm / "zero.png"
            zero_img_path.write_bytes(b"placeholder")
            with mock.patch.object(
                Image,
                "open",
                return_value=Image.new("RGB", (0, 0)),
                autospec=True,
            ):
                self.assertIsNone(media._classify_image_by_size(zero_img_path))

            # Symlink duplicate in Pass 3 is skipped once its resolved target is assigned.
            d_sym = root / "pass3_symlink"
            d_sym.mkdir()
            a_sym = d_sym / "song.ogg"
            a_sym.write_bytes(b"OggS")
            real_bn = d_sym / "aaa_art.png"
            _save_png(real_bn, (256, 80))
            alias_bn = d_sym / "zzz_alias.png"
            alias_bn.symlink_to(real_bn)
            found_sym = media.discover_sibling_media(a_sym)
            self.assertEqual(
                found_sym.banner.name if found_sym.banner else None, "aaa_art.png"
            )
            self.assertIsNone(found_sym.background)
            self.assertIsNone(found_sym.jacket)


if __name__ == "__main__":
    unittest.main()
