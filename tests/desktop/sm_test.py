from __future__ import annotations

import pathlib
import tempfile
import unittest
import wave
import zipfile
from unittest import mock

from stepcovnet.desktop import sm as desktop_sm

_SAMPLE_SM = """\
#TITLE:Test Track;
#SUBTITLE:Radio Edit;
#ARTIST:DJ Unit;
#MUSIC:song.wav;
#OFFSET:-0.100000;
#BPMS:0.000=120.000,4.000=150.000;
#NOTES:
     dance-single:
     StepCOVNet:
     Hard:
     8:
     0.1,0.2,0.3,0.4,0.5:
1000
0100
0011
2000
,
3000
4000
0000
3000
;
#NOTES:
     dance-single:
     StepCOVNet:
     Malformed
;
"""


def _write_tiny_wav(path: pathlib.Path, *, sr: int = 8000, frames: int = 4000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * frames)


class DesktopSmHelpersTest(unittest.TestCase):
    def test_probe_audio_info_wav_missing_and_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            wav_p = tmp_p / "tone.wav"
            _write_tiny_wav(wav_p, sr=8000, frames=4000)
            dur, sr, ch, fmt = desktop_sm.probe_audio_info(wav_p)
            self.assertAlmostEqual(dur, 0.5, places=2)
            self.assertEqual(sr, 8000)
            self.assertEqual(ch, 1)
            self.assertEqual(fmt, "WAV")

            missing = desktop_sm.probe_audio_info(tmp_p / "nope.mp3")
            self.assertEqual(missing, (0.0, 0, 0, "MP3"))

            bad_wav = tmp_p / "bad.wav"
            bad_wav.write_bytes(b"not a real wav")
            bad = desktop_sm.probe_audio_info(bad_wav)
            self.assertEqual(bad, (0.0, 0, 0, "WAV"))

            bad_mp3 = tmp_p / "bad.mp3"
            bad_mp3.write_bytes(b"not a real mp3")
            self.assertEqual(desktop_sm.probe_audio_info(bad_mp3), (0.0, 0, 0, "MP3"))

            with mock.patch.object(
                desktop_sm.soundfile,
                "info",
                side_effect=RuntimeError("soundfile unavailable"),
                autospec=True,
            ):
                fallback = desktop_sm.probe_audio_info(wav_p)
            self.assertAlmostEqual(fallback[0], 0.5, places=2)
            self.assertEqual(fallback[1:], (8000, 1, "WAV"))

            # Thin desktop-online installs omit soundfile entirely: probe_audio_info
            # must catch ModuleNotFoundError and fall back cleanly without crashing.
            saved_sf = desktop_sm.__dict__.pop("soundfile", None)
            try:
                with mock.patch.object(
                    desktop_sm.importlib,
                    "import_module",
                    side_effect=ModuleNotFoundError("No module named 'soundfile'"),
                    autospec=True,
                ):
                    online_wav = desktop_sm.probe_audio_info(wav_p)
                    online_mp3 = desktop_sm.probe_audio_info(bad_mp3)
            finally:
                if saved_sf is not None:
                    desktop_sm.__dict__["soundfile"] = saved_sf
            self.assertAlmostEqual(online_wav[0], 0.5, places=2)
            self.assertEqual(online_wav[1:], (8000, 1, "WAV"))
            self.assertEqual(online_mp3, (0.0, 0, 0, "MP3"))

    def test_atomic_write_text_cleans_temp_file_on_replace_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            occupied_dir = tmp_p / "occupied"
            occupied_dir.mkdir()
            with self.assertRaises(IsADirectoryError):
                desktop_sm.atomic_write_text(occupied_dir, "payload")
            self.assertEqual(list(tmp_p.glob("*.tmp")), [])

    def test_apply_quick_polish_updates_tags_offset_and_cover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = pathlib.Path(tmp) / "MySong"
            song_dir.mkdir()
            sm_path = song_dir / "MySong.sm"
            sm_path.write_text(_SAMPLE_SM, encoding="utf-8")
            cover_src = pathlib.Path(tmp) / "art.png"
            cover_src.write_bytes(b"\x89PNG\r\n\x1a\nfake")

            record = {
                "id": "abc123",
                "title": "Test Track",
                "artist": "DJ Unit",
                "subtitle": "Radio Edit",
                "offset_sec": -0.1,
                "sm_path": str(sm_path),
                "song_dir": str(song_dir),
                "difficulties": [],
            }
            updated = desktop_sm.apply_quick_polish(
                record,
                offset_delta_ms=15.0,
                title="Polished Track",
                artist="New Artist",
                subtitle="VIP",
                cover_image_path=str(cover_src),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
            )
            self.assertAlmostEqual(updated["offset_sec"], -0.085, places=6)
            self.assertEqual(updated["title"], "Polished Track")
            self.assertEqual(updated["artist"], "New Artist")
            self.assertEqual(updated["subtitle"], "VIP")
            self.assertEqual(updated["cover_url"], "/api/media/jacket.png")
            self.assertTrue((song_dir / "jacket.png").is_file())
            self.assertEqual(len(updated["difficulties"]), 1)

            re_updated = desktop_sm.apply_quick_polish(updated, offset_sec=-0.25)
            self.assertAlmostEqual(re_updated["offset_sec"], -0.25, places=6)

            with self.assertRaises(FileNotFoundError):
                desktop_sm.apply_quick_polish({"sm_path": str(song_dir / "missing.sm")})
            with self.assertRaises(FileNotFoundError):
                desktop_sm.apply_quick_polish(
                    updated, cover_image_path=str(song_dir / "missing.png")
                )
            txt_path = song_dir / "legacy.txt"
            txt_path.write_text("TITLE Legacy\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish({"sm_path": str(txt_path)}, title="X")
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish(updated, offset_sec=float("nan"))
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish(updated, offset_delta_ms=float("inf"))
            bad_cover = song_dir / "notes.txt"
            bad_cover.write_text("not an image", encoding="utf-8")
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish(updated, cover_image_path=str(bad_cover))
            # Replacing jacket.png with jacket.webp cleans stale jacket.png.
            webp_cover = song_dir / "alt_cover.webp"
            webp_cover.write_bytes(b"RIFFWEBP")
            banner_src = pathlib.Path(tmp) / "wide_banner.png"
            banner_src.write_bytes(b"\x89PNGbanner")
            bg_src = pathlib.Path(tmp) / "stage_bg.jpg"
            bg_src.write_bytes(b"\xff\xd8bg")
            swapped = desktop_sm.apply_quick_polish(
                updated,
                genre="Synthwave",
                sample_start_sec=12.5,
                sample_length_sec=20.0,
                cover_image_path=str(webp_cover),
                banner_image_path=str(banner_src),
                bg_image_path=str(bg_src),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
            )
            self.assertTrue((song_dir / "jacket.webp").is_file())
            self.assertFalse((song_dir / "jacket.png").exists())
            self.assertTrue((song_dir / "banner.png").is_file())
            self.assertTrue((song_dir / "bg.jpg").is_file())
            self.assertEqual(swapped["genre"], "Synthwave")
            self.assertAlmostEqual(swapped["sample_start_sec"], 12.5, places=3)
            self.assertAlmostEqual(swapped["sample_length_sec"], 20.0, places=3)
            self.assertEqual(swapped["banner_url"], "/api/media/banner.png")
            self.assertEqual(swapped["bg_url"], "/api/media/bg.jpg")
            self.assertIn("#JACKET:jacket.webp;", swapped["sm_text"])
            self.assertIn("#BANNER:banner.png;", swapped["sm_text"])
            self.assertIn("#BACKGROUND:bg.jpg;", swapped["sm_text"])
            self.assertIn("#GENRE:Synthwave;", swapped["sm_text"])
            self.assertIn("#SAMPLESTART:12.500;", swapped["sm_text"])
            self.assertIn("#SAMPLELENGTH:20.000;", swapped["sm_text"])

            # Invalid preview start/length values raise ValueError.
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish(swapped, sample_start_sec=-1.0)
            with self.assertRaises(ValueError):
                desktop_sm.apply_quick_polish(swapped, sample_length_sec=0.0)

            # Clearing banner and background removes files and blanks tags.
            cleared_art = desktop_sm.apply_quick_polish(
                swapped,
                clear_banner=True,
                clear_bg=True,
            )
            self.assertFalse((song_dir / "banner.png").exists())
            self.assertFalse((song_dir / "bg.jpg").exists())
            self.assertEqual(cleared_art["banner_url"], "")
            self.assertEqual(cleared_art["bg_url"], "")
            self.assertIn("#BANNER:;", cleared_art["sm_text"])
            self.assertIn("#BACKGROUND:;", cleared_art["sm_text"])

            # Invalid second artwork slot fails upfront without touching first slot.
            prev_jacket_bytes = (song_dir / "jacket.webp").read_bytes()
            new_cover = pathlib.Path(tmp) / "new_cover.png"
            new_cover.write_bytes(b"\x89PNGnewcover")
            with self.assertRaises(FileNotFoundError):
                desktop_sm.apply_quick_polish(
                    cleared_art,
                    cover_image_path=str(new_cover),
                    banner_image_path=str(song_dir / "missing_banner.png"),
                )
            self.assertTrue((song_dir / "jacket.webp").is_file())
            self.assertEqual((song_dir / "jacket.webp").read_bytes(), prev_jacket_bytes)
            self.assertFalse((song_dir / "jacket.png").exists())

            # Copy failure during atomic artwork staging cleans up temp file and
            # preserves existing art.
            with (
                mock.patch.object(
                    desktop_sm.shutil,
                    "copy2",
                    side_effect=OSError("disk full"),
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                desktop_sm.apply_quick_polish(
                    cleared_art,
                    cover_image_path=str(new_cover),
                )
            self.assertTrue((song_dir / "jacket.webp").is_file())
            self.assertEqual(list(song_dir.glob(".jacket.*.tmp")), [])

            # Re-applying the already-installed jacket skips copy2 cleanly.
            same_cover = desktop_sm.apply_quick_polish(
                swapped, cover_image_path=str(song_dir / "jacket.webp")
            )
            self.assertEqual((song_dir / "jacket.webp").read_bytes(), b"RIFFWEBP")
            self.assertIn("#JACKET:jacket.webp;", same_cover["sm_text"])

            # Malformed existing #OFFSET falls back to 0.0 before applying delta.
            sm_path.write_text(
                desktop_sm.upsert_sm_tag(_SAMPLE_SM, "OFFSET", "bogus"),
                encoding="utf-8",
            )
            recovered = desktop_sm.apply_quick_polish(updated, offset_delta_ms=50.0)
            self.assertAlmostEqual(recovered["offset_sec"], 0.05, places=6)
            self.assertEqual(
                desktop_sm.read_sm_float_tag("#OFFSET:bogus;", "OFFSET", 1.25), 1.25
            )
            self.assertEqual(desktop_sm.read_sm_float_tag("", "OFFSET", 2.5), 2.5)
            # Cover art cannot be written onto a standalone .sm (empty or legacy
            # song_dir == output_dir).
            for bad_rec in (
                {**updated, "song_dir": ""},
                {**updated, "song_dir": str(song_dir), "output_dir": str(song_dir)},
            ):
                with self.assertRaises(ValueError):
                    desktop_sm.apply_quick_polish(
                        bad_rec,
                        cover_image_path=str(webp_cover),
                    )

    def test_export_chart_zip_folder_single_file_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            song_dir = tmp_p / "CoolSong"
            song_dir.mkdir()
            sm_path = song_dir / "CoolSong.sm"
            sm_path.write_text(_SAMPLE_SM, encoding="utf-8")
            audio_path = song_dir / "song.wav"
            _write_tiny_wav(audio_path)
            (song_dir / "nested").mkdir()

            zip_out = desktop_sm.export_chart_zip(
                {"song_dir": str(song_dir), "sm_path": str(sm_path)},
                tmp_p / "out_archive",
            )
            self.assertEqual(zip_out.suffix, ".zip")
            with zipfile.ZipFile(zip_out, "r") as zf:
                names = set(zf.namelist())
            self.assertIn("CoolSong/CoolSong.sm", names)
            self.assertIn("CoolSong/song.wav", names)

            single_zip = desktop_sm.export_chart_zip(
                {"song_dir": "", "sm_path": str(sm_path)},
                tmp_p / "single.zip",
            )
            with zipfile.ZipFile(single_zip, "r") as zf:
                self.assertEqual(zf.namelist(), ["CoolSong.sm"])

            # Legacy standalone records where song_dir == output_dir zip only the .sm.
            (tmp_p / "unrelated_secret.txt").write_text("keep out", encoding="utf-8")
            flat_sm = tmp_p / "Flat.sm"
            flat_sm.write_text(_SAMPLE_SM, encoding="utf-8")
            legacy_zip = desktop_sm.export_chart_zip(
                {
                    "song_dir": str(tmp_p),
                    "output_dir": str(tmp_p),
                    "sm_path": str(flat_sm),
                },
                tmp_p / "legacy_flat.zip",
            )
            with zipfile.ZipFile(legacy_zip, "r") as zf:
                self.assertEqual(zf.namelist(), ["Flat.sm"])

            with self.assertRaises(FileNotFoundError):
                desktop_sm.export_chart_zip(
                    {"song_dir": str(tmp_p / "nope"), "sm_path": ""},
                    tmp_p / "fail.zip",
                )

    def test_save_chart_to_folder_song_folder_and_standalone_sm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage_dir = tmp_p / "preview" / "MySong"
            stage_dir.mkdir(parents=True)
            sm_path = stage_dir / "MySong.sm"
            sm_path.write_text(_SAMPLE_SM, encoding="utf-8")
            audio_path = stage_dir / "song.wav"
            _write_tiny_wav(audio_path)
            jacket_path = stage_dir / "jacket.png"
            jacket_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            (stage_dir / "ignore_subdir").mkdir()

            record = {
                "id": "p1",
                "title": "MySong",
                "sm_path": str(sm_path),
                "song_dir": str(stage_dir),
                "audio_path": str(audio_path),
                "saved": False,
            }
            out_folder = tmp_p / "StepManiaSongs"
            saved_folder = desktop_sm.save_chart_to_folder(
                record,
                out_folder,
                export_song_folder=True,
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
            )
            self.assertTrue(saved_folder["saved"])
            self.assertTrue((out_folder / "MySong" / "MySong.sm").is_file())
            self.assertTrue((out_folder / "MySong" / "song.wav").is_file())
            self.assertTrue((out_folder / "MySong" / "jacket.png").is_file())
            self.assertFalse((out_folder / "MySong" / "ignore_subdir").exists())

            out_flat = tmp_p / "FlatSm"
            saved_flat = desktop_sm.save_chart_to_folder(
                record,
                out_flat,
                export_song_folder=False,
            )
            self.assertTrue(saved_flat["saved"])
            self.assertEqual(saved_flat["song_dir"], "")
            self.assertTrue((out_flat / "MySong.sm").is_file())
            self.assertFalse((out_flat / "MySong").exists())

            saved_flat_media = desktop_sm.save_chart_to_folder(
                record,
                tmp_p / "FlatSmMedia",
                export_song_folder=False,
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
            )
            self.assertEqual(saved_flat_media["audio_url"], "/api/media/song.wav")

            # Re-saving a standalone .sm into a song folder must NOT copy unrelated
            # sibling files from the parent output directory.
            (out_flat / "unrelated_sibling.txt").write_text(
                "keep out", encoding="utf-8"
            )
            re_saved = desktop_sm.save_chart_to_folder(
                saved_flat,
                tmp_p / "ReExported",
                export_song_folder=True,
            )
            re_dir = pathlib.Path(re_saved["song_dir"])
            self.assertTrue((re_dir / "MySong.sm").is_file())
            self.assertTrue((re_dir / "song.wav").is_file())
            self.assertFalse((re_dir / "unrelated_sibling.txt").exists())

            # Saving in place with a new title renames the .sm and removes the old one.
            inplace_root = tmp_p / "InPlace"
            inplace_dir = inplace_root / "NewTitle"
            inplace_dir.mkdir(parents=True)
            old_sm = inplace_dir / "OldTitle.sm"
            old_sm.write_text(_SAMPLE_SM, encoding="utf-8")
            renamed = desktop_sm.save_chart_to_folder(
                {
                    "id": "p2",
                    "title": "NewTitle",
                    "sm_path": str(old_sm),
                    "song_dir": str(inplace_dir),
                    "audio_path": "",
                },
                inplace_root,
                export_song_folder=True,
            )
            self.assertTrue((inplace_dir / "NewTitle.sm").is_file())
            self.assertFalse(old_sm.exists())
            self.assertNotIn("audio_url", renamed)

            with self.assertRaises(ValueError):
                desktop_sm.save_chart_to_folder(record, "   ")
            with self.assertRaises(FileNotFoundError):
                desktop_sm.save_chart_to_folder(
                    {"sm_path": str(tmp_p / "missing.sm")}, out_folder
                )

    def test_resolve_song_dir_art_urls_handles_empty_missing_tags_and_symlinks(
        self,
    ) -> None:
        self.assertEqual(
            desktop_sm.resolve_song_dir_art_urls("", _SAMPLE_SM, lambda p: str(p)),
            {},
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            self.assertEqual(
                desktop_sm.resolve_song_dir_art_urls(
                    tmp_p / "does_not_exist", _SAMPLE_SM, lambda p: str(p)
                ),
                {},
            )
            song_dir = tmp_p / "SANA MOLLETE NE ENTE"
            song_dir.mkdir()
            (song_dir / "SANA MOLLETE NE ENTE-jacket.png").write_bytes(b"\x89PNGj")
            (song_dir / "SANA MOLLETE NE ENTE.png").write_bytes(b"\x89PNGb")
            (song_dir / "SANA MOLLETE NE ENTE-bg.png").write_bytes(b"\x89PNGbg")
            sm_body = (
                "#TITLE:SANA MOLLETE NE ENTE;\n"
                "#JACKET:SANA MOLLETE NE ENTE-jacket.png;\n"
                "#BANNER:SANA MOLLETE NE ENTE.png;\n"
                "#BACKGROUND:SANA MOLLETE NE ENTE-bg.png;\n"
            )
            urls = desktop_sm.resolve_song_dir_art_urls(
                song_dir, sm_body, lambda p: f"media://{pathlib.Path(p).name}"
            )
            self.assertEqual(
                urls,
                {
                    "cover_url": "media://SANA MOLLETE NE ENTE-jacket.png",
                    "banner_url": "media://SANA MOLLETE NE ENTE.png",
                    "bg_url": "media://SANA MOLLETE NE ENTE-bg.png",
                },
            )
            # Symlink escaping song_dir is rejected.
            outside = tmp_p / "outside.png"
            outside.write_bytes(b"\x89PNGout")
            escape_dir = tmp_p / "escape_song"
            escape_dir.mkdir()
            (escape_dir / "jacket.png").symlink_to(outside)
            escaped = desktop_sm.resolve_song_dir_art_urls(
                escape_dir, "#JACKET:jacket.png;\n", lambda p: str(p)
            )
            self.assertEqual(escaped["cover_url"], "")

            # Traversal, absolute path, null byte, and non-image tags are rejected
            # and fall back to safe stem image or nested subdirectory image.
            hard_dir = tmp_p / "hardening_song"
            (hard_dir / "img").mkdir(parents=True)
            (hard_dir / "notes.txt").write_text("secret", encoding="utf-8")
            (hard_dir / "jacket.png").write_bytes(b"\x89PNGstem")
            (hard_dir / "img" / "nested_bg.png").write_bytes(b"\x89PNGsub")
            hard_sm = (
                "#JACKET:notes.txt;\n"
                "#BANNER:../outside.png;\n"
                "#BACKGROUND:img/nested_bg.png;\n"
            )
            hard_urls = desktop_sm.resolve_song_dir_art_urls(
                hard_dir, hard_sm, lambda p: f"media://{pathlib.Path(p).name}"
            )
            self.assertEqual(hard_urls["cover_url"], "media://jacket.png")
            self.assertEqual(hard_urls["banner_url"], "")
            self.assertEqual(hard_urls["bg_url"], "media://nested_bg.png")

            # Null byte and absolute path never raise and yield empty URL.
            bad_urls = desktop_sm.resolve_song_dir_art_urls(
                hard_dir,
                f"#JACKET:bad\x00.png;\n#BANNER:{outside};\n",
                lambda p: f"media://{pathlib.Path(p).name}",
                keys=("banner_url",),
            )
            self.assertEqual(bad_urls, {"banner_url": ""})

            # In-directory symlink to a non-image file (jacket.png -> notes.txt)
            # must be rejected rather than served as image/media.
            sym_nonimg = tmp_p / "sym_nonimg"
            sym_nonimg.mkdir()
            (sym_nonimg / "notes.txt").write_text("secret", encoding="utf-8")
            (sym_nonimg / "jacket.png").symlink_to(sym_nonimg / "notes.txt")
            sym_urls = desktop_sm.resolve_song_dir_art_urls(
                sym_nonimg, "#JACKET:jacket.png;\n", lambda p: str(p)
            )
            self.assertEqual(sym_urls["cover_url"], "")

            # OSError while resolving a matched candidate is skipped safely.
            real_resolve = pathlib.Path.resolve

            def _fail_nested_bg(
                self_p: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                if self_p.name == "nested_bg.png":
                    raise OSError("broken")
                return real_resolve(self_p, strict=strict)

            with (
                mock.patch.object(
                    desktop_sm.sm_media_utils,
                    "resolve_local_file",
                    autospec=True,
                    return_value=hard_dir / "img" / "nested_bg.png",
                ),
                mock.patch.object(
                    pathlib.Path, "resolve", autospec=True, side_effect=_fail_nested_bg
                ),
            ):
                err_urls = desktop_sm.resolve_song_dir_art_urls(
                    hard_dir,
                    "#BACKGROUND:img/nested_bg.png;\n",
                    lambda p: str(p),
                    keys=("bg_url",),
                )
            self.assertEqual(err_urls, {"bg_url": ""})

    def test_lazy_getattr_unknown_attribute_raises(self) -> None:
        self.assertIsNotNone(desktop_sm.__getattr__("soundfile"))
        with self.assertRaises(AttributeError):
            _ = desktop_sm.__getattr__("does_not_exist")


if __name__ == "__main__":
    unittest.main()
