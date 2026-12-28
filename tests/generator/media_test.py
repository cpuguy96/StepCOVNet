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
                "#BGCHANGES:0.000=Common World Domination.avi=1.000=0=0=0=StretchNoLoop====",
                sm_txt,
            )
            self.assertIn("#OFFSET:0.003400;", sm_txt)
            # Lossless Beat-0 shift prepended 1 empty measure before Beat 1 note
            # so audio timestamp stays exact: -0.0034 + 5 * 0.4 = 1.9966s.
            notes_tail = sm_txt.split("#NOTES:")[1]
            self.assertIn("0000\n0000\n0000\n0000\n,\n0000\n0001\n", notes_tail)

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
            (src_dir / "my_track.lrc").write_text("[00:01.00]lyric\n", encoding="utf-8")

            found = media.discover_sibling_media(src_audio)
            self.assertIsNotNone(found.banner)
            self.assertIsNotNone(found.background)
            self.assertIsNotNone(found.jacket)
            self.assertIsNotNone(found.lyrics)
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

    def test_discovers_title_lyrics_and_strips_redundant_artist_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "Hatsune Miku - Popipo"
            src_dir.mkdir()
            src_audio = src_dir / "Hatsune Miku - Popipo.ogg"
            src_audio.write_bytes(b"OggS")
            (src_dir / "Hatsune Miku - Popipo.lrc").write_text(
                "[00:01.00]Popipo\n", encoding="utf-8"
            )
            (src_dir / "Hatsune Miku - Popipo.sm").write_text(
                "#TITLE:Popipo;\n"
                "#ARTIST:Hatsune Miku;\n"
                "#LYRICSPATH:Hatsune Miku - Popipo.lrc;\n"
                "#MUSIC:Hatsune Miku - Popipo.ogg;\n"
                "#OFFSET:0.000;\n"
                "#BPMS:0.000=150.000;\n",
                encoding="utf-8",
            )
            found = media.discover_sibling_media(src_audio)
            self.assertEqual(found.title, "Popipo")
            self.assertEqual(found.artist, "Hatsune Miku")
            self.assertIsNotNone(found.lyrics)
            self.assertEqual(
                found.lyrics.name if found.lyrics else None,
                "Hatsune Miku - Popipo.lrc",
            )

            out = sm_format.OutputData(
                title="Hatsune Miku - Popipo",
                artist="Hatsune Miku",
                bpm=150,
                notes={"Challenge": [("0.4", "1000")]},
                meters={"Challenge": 10},
            )
            exp = sm_format.export_stepmania_song_folder(
                out, audio_path=src_audio, output_dir=root / "out"
            )
            self.assertTrue((exp.song_dir / "Hatsune Miku - Popipo.lrc").is_file())
            sm_txt = exp.sm_path.read_text(encoding="utf-8")
            self.assertIn("#TITLE:Popipo;", sm_txt)
            self.assertNotIn("#TITLE:Hatsune Miku - Popipo;", sm_txt)
            self.assertIn("#LYRICSPATH:Hatsune Miku - Popipo.lrc;", sm_txt)

            # Edge cases for strip_redundant_artist_prefix.
            self.assertEqual(
                media.strip_redundant_artist_prefix(
                    "Hatsune Miku - Popipo", "hatsune miku"
                ),
                "Popipo",
            )
            self.assertEqual(
                media.strip_redundant_artist_prefix(
                    "Hatsune Miku \u2013 Popipo", "Hatsune Miku"
                ),
                "Popipo",
            )
            self.assertEqual(
                media.strip_redundant_artist_prefix("Popipo", "Hatsune Miku"),
                "Popipo",
            )
            self.assertEqual(
                media.strip_redundant_artist_prefix("Hatsune Miku - ", "Hatsune Miku"),
                "Hatsune Miku -",
            )
            # Hyphenated titles without surrounding spaces must NOT be mangled.
            self.assertEqual(
                media.strip_redundant_artist_prefix("Sub-Zero", "Sub"), "Sub-Zero"
            )
            self.assertEqual(
                media.strip_redundant_artist_prefix("Miku-tan", "Miku"), "Miku-tan"
            )
            # Unicode case-folding length mismatch must not mis-slice.
            self.assertEqual(
                media.strip_redundant_artist_prefix("\u0130a - Song", "i\u0307"),
                "\u0130a - Song",
            )

            # Blank/whitespace OutputData.title falls back to sibling_media.title in
            # both generate_sm_output and export_stepmania_song_folder.
            sib_title_sm = sm_format.OutputData(
                title="   ",
                bpm=180,
                notes={"Challenge": [("0.4", "1000")]},
                meters={"Challenge": 10},
            ).generate_sm_output(
                music_filename="song.ogg",
                sibling_media=media.SiblingMedia(
                    title="Hatsune Miku - Triple Baka",
                    artist="Hatsune Miku, Akita Neru & Kasane Teto",
                ),
            )
            self.assertIn("#TITLE:Triple Baka;", sib_title_sm)
            self.assertIn(
                "#ARTIST:Hatsune Miku, Akita Neru & Kasane Teto;", sib_title_sm
            )

            exp_blank = sm_format.export_stepmania_song_folder(
                sm_format.OutputData(
                    title="",
                    bpm=150,
                    notes={"Challenge": [("0.4", "1000")]},
                    meters={"Challenge": 10},
                ),
                audio_path=src_audio,
                output_dir=root / "out_blank_title",
            )
            self.assertIn(
                "#TITLE:Popipo;", exp_blank.sm_path.read_text(encoding="utf-8")
            )

            # Sanitized semicolon in artist still strips matching prefix in #TITLE.
            semi_out = sm_format.OutputData(
                title="Steins;Gate - Hacking",
                artist="Steins;Gate",
                lyrics_filename="custom.lrc",
                bpm=150,
                notes={"Challenge": [("0.4", "1000")]},
                meters={"Challenge": 10},
            )
            semi_sm = semi_out.generate_sm_output(music_filename="song.ogg")
            self.assertIn("#TITLE:Hacking;", semi_sm)
            self.assertIn("#ARTIST:Steins,Gate;", semi_sm)
            self.assertIn("#LYRICSPATH:custom.lrc;", semi_sm)

            # Embedded null byte, dot-only, missing folder, dir/file collision,
            # and non-finite BGCHANGES beats are handled cleanly.
            from stepcovnet.core import sm_media_utils

            self.assertIsNone(sm_media_utils.resolve_local_file(src_dir, "bad\x00.png"))
            self.assertIsNone(sm_media_utils.resolve_local_file(src_dir, "./."))
            self.assertIsNone(
                sm_media_utils.resolve_local_file(root / "nonexistent_dir", "a.png")
            )
            # Case-insensitive walk skips a file when looking for an intermediate dir
            # and skips a dir when looking for a leaf file.
            (src_dir / "sub").mkdir()
            (src_dir / "SUB").write_bytes(b"FILE_NOT_DIR")
            (src_dir / "sub" / "pic.png").write_bytes(b"PNG")
            (src_dir / "only_dir").mkdir()
            self.assertEqual(
                sm_media_utils.resolve_local_file(src_dir, "Sub/PIC.PNG"),
                src_dir / "sub" / "pic.png",
            )
            self.assertIsNone(sm_media_utils.resolve_local_file(src_dir, "ONLY_DIR"))
            self.assertEqual(
                list(
                    sm_media_utils.iter_bgchange_entries(
                        "// leading comment\n0.000=a.avi=1.000, // inline, comma=ok\nnan=b.avi=1.000,\ninf=c.avi=1.000"
                    )
                ),
                [(0.0, ["0.000", "a.avi", "1.000"])],
            )

    def test_bgchanges_resync_handles_multi_segment_target_bpms_and_ref_stops(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "brs"
            src_dir.mkdir()
            src_audio = src_dir / "brs.ogg"
            src_audio.write_bytes(b"OggS")
            (src_dir / "brs.avi").write_bytes(b"AVI")
            (src_dir / "brs-bg.jpg").write_bytes(b"JPG")
            # Reference simfile with 140 -> 165 BPM tempo change + stop + delay.
            (src_dir / "brs.sm").write_text(
                "#TITLE:BRS;\n"
                "#MUSIC:brs.ogg;\n"
                "#BACKGROUND:brs-bg.jpg;\n"
                "#OFFSET:1.100;\n"
                "#BPMS:0.000=140.000,36.000=165.000,301.000=82.500;\n"
                "#STOPS:100.000=0.500,bad=1.0,noeq,200.000=0.0;\n"
                "#DELAYS:200.000=0.250;\n"
                "#BGCHANGES:2.563=brs.avi=1.000=1=0=1===CrossFade==,\n"
                "306.000=brs-bg.jpg=1.000=0=0=1=====,\n"
                "99999=-nosongbg-=1.000=0=0=0;\n",
                encoding="utf-8",
            )
            found = media.discover_sibling_media(src_audio)
            self.assertEqual(found.ref_stops, ((100.0, 0.5),))
            self.assertEqual(found.ref_delays, ((200.0, 0.25),))

            target_bpms = (
                (0.0, 139.960),
                (32.0, 164.967),
                (272.0, 163.216),
                (284.0, 164.806),
            )
            target_offset = -0.625160
            bg_str = media.format_bgchanges(
                found,
                target_offset=target_offset,
                target_bpm=target_bpms[0][1],
                target_bpms=target_bpms,
            )
            entries = [
                (b, f[1])
                for b, f in media.sm_media_utils.iter_bgchange_entries(bg_str)
                if f[1].lower() != "-nosongbg-"
            ]
            self.assertEqual(len(entries), 2)
            for (new_b, fname), ref_ev in zip(
                entries, found.ref_bgchanges, strict=True
            ):
                self.assertEqual(fname, ref_ev.filename)
                ref_t = media._beat_to_audio_sec(
                    ref_ev.beat,
                    offset=found.ref_offset or 0.0,
                    bpms=found.ref_bpms,
                    stops=found.ref_stops,
                    delays=found.ref_delays,
                )
                new_t = media._beat_to_audio_sec(
                    new_b, offset=target_offset, bpms=target_bpms
                )
                self.assertAlmostEqual(new_t, ref_t, places=2)

            # Duplicate beat with DIFFERENT BPMs (last entry wins for ALL beats,
            # including beat < bpms[0][0]), bpms[0][0] != 0.0, exact stop/delay
            # boundaries, duplicate/negative stops/delays, // comments, non-finite
            # ref_offset/target_bpm/target_offset/ev.beat, and video-only fallback.
            dup_bpms = ((0.0, 120.0), (0.0, 240.0), (8.0, 120.0))
            self.assertAlmostEqual(
                media._beat_to_audio_sec(-2.0, offset=0.0, bpms=dup_bpms),
                -0.5,
                places=5,
            )
            self.assertAlmostEqual(
                media._audio_sec_to_beat(-0.5, offset=0.0, bpms=dup_bpms),
                -2.0,
                places=5,
            )
            self.assertAlmostEqual(
                media._beat_to_audio_sec(4.0, offset=0.0, bpms=dup_bpms),
                1.0,
                places=5,
            )
            dup_b = media._audio_sec_to_beat(10.0, offset=0.0, bpms=dup_bpms)
            self.assertAlmostEqual(
                media._beat_to_audio_sec(dup_b, offset=0.0, bpms=dup_bpms),
                10.0,
                places=5,
            )
            # bpms[0][0] != 0.0 still anchors -offset strictly to beat 0.0.
            shifted_bpms = ((4.0, 120.0), (8.0, 240.0))
            self.assertAlmostEqual(
                media._beat_to_audio_sec(0.0, offset=0.5, bpms=shifted_bpms),
                -0.5,
                places=5,
            )
            self.assertAlmostEqual(
                media._audio_sec_to_beat(-0.5, offset=0.5, bpms=shifted_bpms),
                0.0,
                places=5,
            )
            self.assertAlmostEqual(
                media._audio_sec_to_beat(2.0, offset=0.5, bpms=shifted_bpms),
                5.0,
                places=5,
            )
            self.assertAlmostEqual(
                media._audio_sec_to_beat(4.0, offset=0.5, bpms=shifted_bpms),
                10.0,
                places=5,
            )
            # Exact #STOPS (beat > sb) vs #DELAYS (beat >= db) boundary semantics.
            self.assertAlmostEqual(
                media._beat_to_audio_sec(
                    4.0,
                    offset=0.0,
                    bpms=((0.0, 120.0),),
                    stops=((4.0, 0.5),),
                    delays=((4.0, 0.25),),
                ),
                2.25,
                places=5,
            )
            self.assertAlmostEqual(
                media._beat_to_audio_sec(
                    4.001,
                    offset=0.0,
                    bpms=((0.0, 120.0),),
                    stops=((4.0, 0.5),),
                    delays=((4.0, 0.25),),
                ),
                2.7505,
                places=4,
            )
            # Negative/duplicate #STOPS/#DELAYS and // comments in #BPMS/#STOPS (last-wins).
            self.assertEqual(
                media._parse_timing_events(
                    "4.0=-0.5, 8.0=0.10, 8.0=0.25 // inline\n,12.0=0.0"
                ),
                ((8.0, 0.25),),
            )
            self.assertEqual(
                media._parse_bpms("0.0=120.0, 0.0=240.0 // comment\n,16.0=160.0"),
                ((0.0, 240.0), (16.0, 160.0)),
            )
            # Non-finite target args with VALID ref_offset actually exercise safe_offset & resolved_bpms.
            valid_ref_sib = media.SiblingMedia(
                videos=(src_dir / "brs.avi",),
                ref_offset=0.0,
                ref_bpms=((0.0, 120.0),),
                ref_bgchanges=(media.BgChangeEvent(beat=4.0, filename="brs.avi"),),
            )
            bg_safe_target = media.format_bgchanges(
                valid_ref_sib,
                target_offset=float("inf"),
                target_bpm=float("nan"),
                target_bpms=(),
            )
            self.assertNotIn("nan", bg_safe_target.lower())
            self.assertNotIn("inf", bg_safe_target.lower())
            self.assertIn("4.000=brs.avi", bg_safe_target)
            # Non-finite ref_offset and ev.beat skip invalid events without emitting nan/inf.
            bad_ref_sib = media.SiblingMedia(
                videos=(src_dir / "brs.avi",),
                ref_offset=float("nan"),
                ref_bpms=((0.0, 120.0),),
                ref_bgchanges=(
                    media.BgChangeEvent(beat=float("nan"), filename="bad.avi"),
                    media.BgChangeEvent(beat=-2.0, filename="brs.avi"),
                ),
            )
            bg_safe_ref = media.format_bgchanges(
                bad_ref_sib,
                target_offset=0.0,
                target_bpm=120.0,
            )
            self.assertNotIn("nan", bg_safe_ref.lower())
            self.assertNotIn("inf", bg_safe_ref.lower())
            self.assertIn("-2.000=brs.avi", bg_safe_ref)
            # Video-only fallback with multi-segment or non-finite target args anchors t=0.0s cleanly.
            vid_only = media.SiblingMedia(videos=(src_dir / "brs.avi",))
            bg_vid = media.format_bgchanges(
                vid_only,
                target_offset=3.0,
                target_bpms=(
                    (0.0, -10.0),
                    (0.0, 120.0),
                    (0.0, 120.0),
                    (4.0, 240.0),
                ),
            )
            self.assertTrue(bg_vid.startswith("8.000=brs.avi="))
            bg_vid_safe = media.format_bgchanges(
                vid_only,
                target_offset=float("nan"),
                target_bpm=float("inf"),
                target_bpms=(),
            )
            self.assertTrue(bg_vid_safe.startswith("0.000=brs.avi="))

            # End-to-end generate_sm_output passes full multi-segment bpm_segments.
            beats_part1 = 0.625160 + np.arange(32, dtype=np.float64) * (60.0 / 139.960)
            t32 = 0.625160 + 32.0 * (60.0 / 139.960)
            beats_part2 = t32 + np.arange(300, dtype=np.float64) * (60.0 / 164.967)
            beat_times = np.concatenate([beats_part1, beats_part2])
            grid = beat_tracking.BeatGrid(
                beat_times=beat_times,
                downbeat_times=beat_times[::4],
                bpm=164.967,
                tracker="oracle",
            )
            out = sm_format.OutputData(
                title="BRS",
                bpm=165,
                notes={"Challenge": [(f"{beat_times[4]:.4f}", "1000")]},
                offset=-float(beat_times[0]),
                beat_grid=grid,
                meters={"Challenge": 9},
            )
            sm_txt = out.generate_sm_output(
                music_filename="brs.ogg", sibling_media=found
            )
            out_off = float(media._extract_sm_tag(sm_txt, "OFFSET"))
            out_bpms = media._parse_bpms(media._extract_sm_tag(sm_txt, "BPMS"))
            self.assertGreater(len(out_bpms), 1)
            out_bg = [
                (b, f[1])
                for b, f in media.sm_media_utils.iter_bgchange_entries(
                    media._extract_sm_tag(sm_txt, "BGCHANGES")
                )
                if f[1].lower() != "-nosongbg-"
            ]
            end_beat_out = next(b for b, fn in out_bg if fn == "brs-bg.jpg")
            ref_end_t = media._beat_to_audio_sec(
                306.0,
                offset=1.100,
                bpms=found.ref_bpms,
                stops=found.ref_stops,
                delays=found.ref_delays,
            )
            out_end_t = media._beat_to_audio_sec(
                end_beat_out, offset=out_off, bpms=out_bpms
            )
            self.assertAlmostEqual(out_end_t, ref_end_t, places=2)
            # All synced BGCHANGES beats are non-negative via lossless Beat-0 shift,
            # and the placed note's absolute audio timestamp is preserved exactly.
            self.assertTrue(all(b >= 0.0 for b, _ in out_bg))
            notes_block = sm_txt.split("#NOTES:", 1)[1].split(":", 5)[5]
            measures = [
                [
                    ln.strip()
                    for ln in m.splitlines()
                    if ln.strip() and not ln.strip().startswith(";")
                ]
                for m in notes_block.split(",")
            ]
            note_beats = [
                4.0 * m_idx + 4.0 * row_idx / len(rows)
                for m_idx, rows in enumerate(measures)
                for row_idx, row in enumerate(rows)
                if "1" in row
            ]
            self.assertEqual(len(note_beats), 1)
            note_t_out = media._beat_to_audio_sec(
                note_beats[0], offset=out_off, bpms=out_bpms
            )
            self.assertAlmostEqual(note_t_out, float(beat_times[4]), places=2)

            # Unsynced ref_bgchanges (no ref_offset) and video-only fallback without beat_grid.
            unsynced_sm = sm_format.OutputData(
                title="Unsynced",
                bpm=120,
                notes={"Challenge": [("2.000", "1000")]},
                offset=-1.0,
            ).generate_sm_output(
                music_filename="brs.ogg",
                sibling_media=media.SiblingMedia(
                    ref_bgchanges=(media.BgChangeEvent(beat=-2.0, filename="brs.avi"),)
                ),
            )
            self.assertIn("#OFFSET:-1.000000;", unsynced_sm)
            self.assertIn("#BGCHANGES:-2.000=brs.avi", unsynced_sm)

            vid_shift_sm = sm_format.OutputData(
                title="VidShift",
                bpm=120,
                notes={"Challenge": [("2.000", "1000")]},
                offset=-1.0,
            ).generate_sm_output(
                music_filename="brs.ogg",
                sibling_media=media.SiblingMedia(videos=(src_dir / "brs.avi",)),
            )
            self.assertIn("#OFFSET:1.000000;", vid_shift_sm)
            self.assertIn("#BGCHANGES:2.000=brs.avi", vid_shift_sm)

            # -nosongbg--only #BGCHANGES must not crash _min_synced_bgchange_beat,
            # and explicit bgchanges=... override must not trigger Beat-0 shifting.
            nosongbg_only_sm = sm_format.OutputData(
                title="NoSongBgOnly",
                bpm=120,
                notes={"Challenge": [("2.000", "1000")]},
                offset=-1.0,
            ).generate_sm_output(
                music_filename="brs.ogg",
                sibling_media=media.SiblingMedia(
                    ref_bgchanges=(
                        media.BgChangeEvent(beat=99999.0, filename="-nosongbg-"),
                    ),
                    ref_offset=-1.0,
                    ref_bpms=((0.0, 120.0),),
                ),
            )
            self.assertIn("#OFFSET:-1.000000;", nosongbg_only_sm)
            self.assertIn("-nosongbg-", nosongbg_only_sm)

            explicit_bg_sm = sm_format.OutputData(
                title="ExplicitBg",
                bpm=120,
                notes={"Challenge": [("2.000", "1000")]},
                offset=-1.0,
            ).generate_sm_output(
                music_filename="brs.ogg",
                bgchanges="-3.000=custom.avi=1.000=0=0=1",
                sibling_media=media.SiblingMedia(videos=(src_dir / "brs.avi",)),
            )
            self.assertIn("#OFFSET:-1.000000;", explicit_bg_sm)
            self.assertIn("#BGCHANGES:-3.000=custom.avi=1.000=0=0=1;", explicit_bg_sm)

    def test_sibling_media_rejects_escaping_symlinks_non_images_and_unrelated_sm(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside_img = root / "outside.png"
            Image.new("RGB", (512, 512), (10, 20, 30)).save(outside_img, format="PNG")
            outside_sm = root / "outside.sm"
            outside_sm.write_text("#TITLE:Secret;\n", encoding="utf-8")

            # Pass 1 non-image tags + Pass 2/3 escaping symlinks AND in-dir
            # symlinks pointing to non-image targets must be rejected.
            song_dir = root / "song"
            song_dir.mkdir()
            audio = song_dir / "track.ogg"
            audio.write_bytes(b"OggS")
            (song_dir / "notes.txt").write_text("not an image", encoding="utf-8")
            (song_dir / "track-jacket.png").symlink_to(outside_img)
            (song_dir / "in_dir_fake_jacket.png").symlink_to(song_dir / "notes.txt")
            (song_dir / "unnamed_escape.png").symlink_to(outside_img)
            (song_dir / "escape.sm").symlink_to(outside_sm)
            (song_dir / "fake.sm").symlink_to(song_dir / "notes.txt")
            (song_dir / "track.sm").write_text(
                "#MUSIC:track.ogg;\n"
                "#JACKET:in_dir_fake_jacket.png;\n"
                "#BANNER:track-jacket.png;\n"
                "#LYRICSPATH:notes.txt;\n",
                encoding="utf-8",
            )
            found = media.discover_sibling_media(audio)
            self.assertIsNone(found.jacket)
            self.assertIsNone(found.banner)
            self.assertIsNone(found.lyrics)

            # Single unrelated .sm (or stem-named .sm) whose #MUSIC explicitly
            # names another track is ignored.
            shared = root / "two_songs"
            shared.mkdir()
            audio_a = shared / "alpha.ogg"
            audio_b = shared / "beta.ogg"
            audio_a.write_bytes(b"OggS")
            audio_b.write_bytes(b"OggS")
            (shared / "alpha.sm").write_text(
                "#TITLE:Alpha Song;\n#MUSIC:alpha.ogg;\n",
                encoding="utf-8",
            )
            found_b = media.discover_sibling_media(audio_b)
            self.assertEqual(found_b.title, "")
            # Even when a stem-named beta.sm exists, conflicting #MUSIC rejects it.
            (shared / "beta.sm").write_text(
                "#TITLE:Wrong Beta;\n#MUSIC:alpha.ogg;\n",
                encoding="utf-8",
            )
            self.assertEqual(media.discover_sibling_media(audio_b).title, "")

            # Single .sm without a conflicting #MUSIC still matches a dedicated song dir.
            sole_dir = root / "sole_sm"
            sole_dir.mkdir()
            sole_audio = sole_dir / "track.ogg"
            sole_audio.write_bytes(b"OggS")
            (sole_dir / "chart.sm").write_text("#TITLE:Sole Title;\n", encoding="utf-8")
            self.assertEqual(
                media.discover_sibling_media(sole_audio).title, "Sole Title"
            )

            # probe_image_dimensions=False skips Pass 3 PIL inspection.
            dim_dir = root / "dim_skip"
            dim_dir.mkdir()
            dim_audio = dim_dir / "song.ogg"
            dim_audio.write_bytes(b"OggS")
            Image.new("RGB", (512, 512), (20, 40, 60)).save(
                dim_dir / "square_art.png", format="PNG"
            )
            with mock.patch.object(
                Image,
                "open",
                autospec=True,
                side_effect=AssertionError("Pass 3 should be skipped"),
            ):
                skipped = media.discover_sibling_media(
                    dim_audio, probe_image_dimensions=False
                )
            self.assertIsNone(skipped.jacket)

            # Broken/unresolvable symlink OSError during iterdir and tag resolve is skipped safely.
            oserr_dir = root / "oserr_dir"
            oserr_dir.mkdir()
            oserr_audio = oserr_dir / "song.ogg"
            oserr_audio.write_bytes(b"OggS")
            (oserr_dir / "song.sm").write_text(
                "#TITLE:Ok;\n#JACKET:flaky.png;\n", encoding="utf-8"
            )
            (oserr_dir / "flaky.png").write_bytes(b"\x89PNG")
            real_resolve = pathlib.Path.resolve

            def _flaky_resolve(
                self_p: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                if self_p.name == "song.sm":
                    raise OSError("broken")
                return real_resolve(self_p, strict=strict)

            with mock.patch.object(
                pathlib.Path, "resolve", autospec=True, side_effect=_flaky_resolve
            ):
                found_err = media.discover_sibling_media(oserr_audio)
            self.assertEqual(found_err.title, "")

            # OSError inside _resolve_local_file_with_exts after resolve_local_file succeeds
            # (call 1: _find_reference_simfile scan, call 2: resolve_local_file, call 3: helper).
            flaky_calls = 0

            def _fail_third_flaky(
                self_p: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                nonlocal flaky_calls
                if self_p.name == "flaky.png":
                    flaky_calls += 1
                    if flaky_calls >= 3:
                        raise OSError("loop")
                return real_resolve(self_p, strict=strict)

            with mock.patch.object(
                pathlib.Path, "resolve", autospec=True, side_effect=_fail_third_flaky
            ):
                self.assertIsNone(media.discover_sibling_media(oserr_audio).jacket)


if __name__ == "__main__":
    unittest.main()
