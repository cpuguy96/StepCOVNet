from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
from PIL import Image

from stepcovnet import beat_tracking, generator
from stepcovnet.core import metrics
from stepcovnet.generator import media, sm_format


def _sm_lines_to_arrow_codes(lines: list[str]) -> np.ndarray:
    codes = [int(line, 4) for line in lines]
    return np.asarray(codes, dtype=np.int32)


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

    def test_duplicate_tick_merge_preserves_all_notes_and_holds(self) -> None:
        # Distinct columns colliding on the same tick merge into a single row.
        rows_cols = [
            ("0.000", "1000"),
            ("0.001", "0001"),  # tap + tap -> jump 1001
            ("0.500", "2000"),
            ("0.500", "0100"),  # hold head + tap -> 2100
            ("1.000", "3000"),
            ("1.001", "0010"),  # hold tail + tap -> 3010
            ("1.500", "4000"),
            ("1.500", "0001"),  # roll head + tap -> 4001
            ("2.000", "3000"),
        ]
        body, _ = sm_format.format_sm_measures(
            rows_cols, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines = [ln for ln in body.replace("\n,\n", "\n").splitlines() if ln != "0000"]
        self.assertEqual(lines, ["1001", "2100", "3010", "4001", "3000"])

        # Same-column collisions preserve hold heads (2/4) and tails (3) over taps (1),
        # close active holds cleanly when tail meets a new head, and collapse zero-length
        # head+tail pairs (not in active hold) to taps (1).
        rows_same = [
            ("0.000", "1000"),
            ("0.000", "2000"),  # hold head beats tap -> 2000
            ("0.500", "1000"),
            ("0.500", "3000"),  # hold tail beats tap -> 3000
            ("1.000", "1000"),
            ("1.000", "4000"),  # roll head beats tap -> 4000
            ("1.500", "3000"),
            ("1.500", "2000"),  # active hold closed cleanly -> 3000
            ("2.000", "2000"),
            ("2.000", "3000"),  # zero-length hold -> tap 1000
        ]
        body_same, _ = sm_format.format_sm_measures(
            rows_same, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines_same = [
            ln for ln in body_same.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_same, ["2000", "3000", "4000", "3000", "1000"])

        # Roll head beats hold head on same column when no hold is active.
        rows_rh = [("0.000", "2000"), ("0.000", "4000"), ("0.500", "3000")]
        body_rh, _ = sm_format.format_sm_measures(
            rows_rh, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines_rh = [
            ln for ln in body_rh.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_rh, ["4000", "3000"])

        # Regression: active hold tail+head collision closes hold cleanly and drops
        # orphan tail at 1.000 -> zero validity violations.
        rows_tail_head = [
            ("0.000", "2000"),
            ("0.500", "3000"),
            ("0.500", "2000"),
            ("1.000", "3000"),
        ]
        body_th, _ = sm_format.format_sm_measures(
            rows_tail_head, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines_th = [
            ln for ln in body_th.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_th, ["2000", "3000"])
        viols_th, _, _ = metrics.compute_chart_validity_violations(
            _sm_lines_to_arrow_codes(lines_th)
        )
        self.assertEqual(viols_th, 0)

        # Regression: inactive ["1000", "3000"] keeps tap "1000" and drops orphan "3".
        body_inact, _ = sm_format.format_sm_measures(
            [("0.000", "1000"), ("0.000", "3000")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_inact = [
            ln for ln in body_inact.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_inact, ["1000"])
        viols_inact, _, _ = metrics.compute_chart_validity_violations(
            _sm_lines_to_arrow_codes(lines_inact)
        )
        self.assertEqual(viols_inact, 0)

        # Regression: active ["1000", "2000"] does not emit nested hold or tap during hold.
        rows_act = [
            ("0.000", "2000"),
            ("0.500", "1000"),
            ("0.500", "2000"),
            ("1.000", "3000"),
        ]
        body_act, _ = sm_format.format_sm_measures(
            rows_act, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines_act = [
            ln for ln in body_act.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_act, ["2000", "3000"])
        viols_act, _, _ = metrics.compute_chart_validity_violations(
            _sm_lines_to_arrow_codes(lines_act)
        )
        self.assertEqual(viols_act, 0)

        # Orphan tail-only chart collapses cleanly to empty measure.
        body_orphan, _ = sm_format.format_sm_measures(
            [("0.500", "3000")], bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        self.assertEqual(body_orphan, "0000\n0000\n0000\n0000")

        # Lone tap arriving while hold is active is suppressed (0 tap_during_hold).
        rows_tap_hold = [("0.000", "2000"), ("0.500", "1000"), ("1.000", "3000")]
        body_tap_hold, _ = sm_format.format_sm_measures(
            rows_tap_hold, bpm=120.0, anchor_time_sec=0.0, beat_grid=None
        )
        lines_tap_hold = [
            ln
            for ln in body_tap_hold.replace("\n,\n", "\n").splitlines()
            if ln != "0000"
        ]
        self.assertEqual(lines_tap_hold, ["2000", "3000"])
        viols_tap_hold, _, _ = metrics.compute_chart_validity_violations(
            _sm_lines_to_arrow_codes(lines_tap_hold)
        )
        self.assertEqual(viols_tap_hold, 0)

        # Strict 2-foot cap on tick merges and single rows:
        # 1) 3-way colliding taps cap to 2 panels; 2) jump during hold drops 3rd panel;
        # 3) hold-head beats tap on 1-hold overflow; 4) press during 2 holds suppressed
        # cleanly (including orphan tail drop); 5) release+jump stays intact (<=2 active).
        body_3way, _ = sm_format.format_sm_measures(
            [("0.000", "1000"), ("0.000", "0100"), ("0.000", "0010")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_3way = [
            ln for ln in body_3way.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_3way, ["1100"])

        body_hj, _ = sm_format.format_sm_measures(
            [("0.000", "2000"), ("0.500", "0110"), ("1.000", "3000")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_hj = [
            ln for ln in body_hj.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_hj, ["2000", "0100", "3000"])
        self.assertEqual(
            metrics.compute_chart_validity_violations(
                _sm_lines_to_arrow_codes(lines_hj)
            )[0],
            0,
        )

        body_hpri, _ = sm_format.format_sm_measures(
            [
                ("0.000", "2000"),
                ("0.500", "0100"),
                ("0.500", "0020"),
                ("1.000", "3030"),
            ],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_hpri = [
            ln for ln in body_hpri.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_hpri, ["2000", "0020", "3030"])
        self.assertEqual(
            metrics.compute_chart_validity_violations(
                _sm_lines_to_arrow_codes(lines_hpri)
            )[0],
            0,
        )

        body_2h, _ = sm_format.format_sm_measures(
            [
                ("0.000", "2002"),
                ("0.500", "0200"),
                ("1.000", "3303"),
            ],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_2h = [
            ln for ln in body_2h.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_2h, ["2002", "3003"])
        self.assertEqual(
            metrics.compute_chart_validity_violations(
                _sm_lines_to_arrow_codes(lines_2h)
            )[0],
            0,
        )

        body_rel_jmp, _ = sm_format.format_sm_measures(
            [("0.000", "2000"), ("0.500", "3110")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_rel_jmp = [
            ln
            for ln in body_rel_jmp.replace("\n,\n", "\n").splitlines()
            if ln != "0000"
        ]
        self.assertEqual(lines_rel_jmp, ["2000", "3110"])

        # Single-event triple/quad ("1110", "1111"), roll-head priority ("4" over "1"),
        # dropped roll head clearing active_holds ("4004" -> "0400" -> "3303"), and
        # colliding release+jump ("3000" + "0110") keeping <= 2 active with 0 violations.
        body_single_cap, _ = sm_format.format_sm_measures(
            [("0.000", "1110"), ("0.500", "1111")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_single_cap = [
            ln
            for ln in body_single_cap.replace("\n,\n", "\n").splitlines()
            if ln != "0000"
        ]
        self.assertEqual(lines_single_cap, ["1100", "1100"])

        body_roll_cap, _ = sm_format.format_sm_measures(
            [
                ("0.000", "4000"),
                ("0.500", "0100"),
                ("0.500", "0040"),
                ("1.000", "3030"),
            ],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_roll_cap = [
            ln
            for ln in body_roll_cap.replace("\n,\n", "\n").splitlines()
            if ln != "0000"
        ]
        self.assertEqual(lines_roll_cap, ["4000", "0040", "3030"])

        body_2r, _ = sm_format.format_sm_measures(
            [("0.000", "4004"), ("0.500", "0400"), ("1.000", "3303")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_2r = [
            ln for ln in body_2r.replace("\n,\n", "\n").splitlines() if ln != "0000"
        ]
        self.assertEqual(lines_2r, ["4004", "3003"])

        body_col_rel, _ = sm_format.format_sm_measures(
            [("0.000", "2000"), ("0.500", "3000"), ("0.500", "0110")],
            bpm=120.0,
            anchor_time_sec=0.0,
            beat_grid=None,
        )
        lines_col_rel = [
            ln
            for ln in body_col_rel.replace("\n,\n", "\n").splitlines()
            if ln != "0000"
        ]
        self.assertEqual(lines_col_rel, ["2000", "3110"])

    def test_translit_metadata_radar_description_and_auto_pack_art(self) -> None:
        self.assertEqual(sm_format.transliterate_to_ascii(""), "")
        self.assertEqual(sm_format.transliterate_to_ascii("Plain ASCII"), "Plain ASCII")
        self.assertEqual(
            sm_format.transliterate_to_ascii("Café — Édition"), "Cafe - Edition"
        )
        self.assertEqual(
            sm_format.transliterate_to_ascii("ハツネ ミク"), "hatsune miku"
        )
        self.assertEqual(sm_format.transliterate_to_ascii("さくらっきー"), "sakurakkii")
        self.assertEqual(sm_format.transliterate_to_ascii("キャラクター"), "kyarakutaa")
        self.assertEqual(sm_format._romanize_kana("ー"), "")
        self.assertEqual(sm_format._merge_tick_rows(["2000"], [True]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["2000", "2000"], [True]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["3000", "3000"], [False]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["1000", "1000"], [True]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["3000", "M000"], [False]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["1000", "M000"], [False]), "1000")
        self.assertEqual(sm_format._merge_tick_rows(["1000", "M000"], [True]), "0000")
        self.assertEqual(sm_format._merge_tick_rows(["M000", "F000"], [False]), "F000")

        # Sibling banner/background inheritance and non-ASCII kanji that transliterates to "".
        sib_art = media.SiblingMedia(
            banner=pathlib.Path("sib_bn.png"),
            background=pathlib.Path("sib_bg.png"),
        )
        kanji_sm = sm_format.OutputData(
            title="桜",
            subtitle="月",
            artist="風",
            bpm=120,
            notes={"Easy": [("0.000", "1000")]},
        ).generate_sm_output(music_filename="k.ogg", sibling_media=sib_art)
        self.assertIn("#BANNER:sib_bn.png;", kanji_sm)
        self.assertIn("#BACKGROUND:sib_bg.png;", kanji_sm)
        self.assertNotIn("#TITLETRANSLIT:", kanji_sm)
        self.assertNotIn("#SUBTITLETRANSLIT:", kanji_sm)
        self.assertNotIn("#ARTISTTRANSLIT:", kanji_sm)

        out = sm_format.OutputData(
            title="Café — Édition",
            subtitle="Über Mix",
            artist="ハツネ ミク",
            bpm=120,
            notes={
                "Challenge": [
                    ("0.000", "1000"),
                    ("0.500", "0001"),
                    ("1.000", "2001"),
                    ("2.000", "3000"),
                ]
            },
            description="   ",
        )
        sm_text = out.generate_sm_output(music_filename="cafe.ogg")
        self.assertIn("#TITLETRANSLIT:Cafe - Edition;", sm_text)
        self.assertIn("#SUBTITLETRANSLIT:Uber Mix;", sm_text)
        self.assertIn("#ARTISTTRANSLIT:hatsune miku;", sm_text)
        self.assertIn(f"     {sm_format.DEFAULT_CHART_DESCRIPTION}:\n", sm_text)
        self.assertNotIn("0.000,0.000,0.000,0.000,0.000:", sm_text)

        # Custom description has colons sanitized so #NOTES: stays valid.
        custom_desc = sm_format.OutputData(
            title="Custom",
            bpm=120,
            notes={"Easy": [("0.000", "1000")]},
            description="StepCOVNet: v2",
        ).generate_sm_output(music_filename="c.ogg")
        self.assertIn("     StepCOVNet, v2:\n", custom_desc)

        # Exporting without sibling banner/background auto-renders banner.png and bg.png.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_audio = root / "cafe.ogg"
            src_audio.write_bytes(b"OggS")
            exp = sm_format.export_stepmania_song_folder(
                out, audio_path=src_audio, output_dir=root / "pack"
            )
            self.assertIsNotNone(exp.banner_path)
            self.assertIsNotNone(exp.background_path)
            self.assertIsNotNone(exp.jacket_path)
            assert exp.banner_path is not None
            assert exp.background_path is not None
            assert exp.jacket_path is not None
            self.assertTrue(exp.banner_path.is_file())
            self.assertTrue(exp.background_path.is_file())
            self.assertTrue(exp.jacket_path.is_file())
            self.assertEqual(exp.jacket_path.name, "jacket.png")
            with Image.open(exp.banner_path) as bn_img:
                self.assertEqual(bn_img.size, (418, 164))
            with Image.open(exp.background_path) as bg_img:
                self.assertEqual(bg_img.size, (1280, 720))
            with Image.open(exp.jacket_path) as jk_img:
                self.assertEqual(jk_img.size, (512, 512))
                self.assertEqual(jk_img.mode, "RGB")
            exported_sm = exp.sm_path.read_text(encoding="utf-8")
            self.assertIn("#BANNER:banner.png;", exported_sm)
            self.assertIn("#BACKGROUND:bg.png;", exported_sm)
            self.assertIn("#JACKET:jacket.png;", exported_sm)

    def test_sibling_jacket_overrides_embedded_cover_in_auto_pack_art(self) -> None:
        import io

        def _solid_png(rgb: tuple[int, int, int]) -> bytes:
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), rgb).save(buf, format="PNG")
            return buf.getvalue()

        embedded_blue = _solid_png((10, 40, 230))
        sibling_red = _solid_png((230, 30, 20))
        out = sm_format.OutputData(
            title="Jacket Pref",
            bpm=120,
            notes={"Easy": [("0.000", "1000")]},
            cover_art_bytes=embedded_blue,
            cover_art_ext=".png",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            audio = root / "track.ogg"
            audio.write_bytes(b"OggS")
            (root / "track-jacket.png").write_bytes(sibling_red)
            exp = sm_format.export_stepmania_song_folder(
                out, audio_path=audio, output_dir=root / "pack"
            )
            assert exp.banner_path is not None
            with Image.open(exp.banner_path) as bn_img:
                # Sample center of rendered cover thumbnail (left side of banner).
                pixel = bn_img.getpixel((76, 80))
                assert isinstance(pixel, tuple)
                r, _g, b = pixel
                self.assertGreater(r, b + 100)

    def test_export_reuses_stem_named_ddr_banner_without_creating_banner_png(
        self,
    ) -> None:
        out = sm_format.OutputData(
            title="SANA MOLLETE NE ENTE",
            bpm=120,
            notes={"Easy": [("0.000", "1000")]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            audio = src_dir / "SANA MOLLETE NE ENTE.ogg"
            audio.write_bytes(b"OggS")
            Image.new("RGB", (256, 80), (20, 120, 200)).save(
                src_dir / "SANA MOLLETE NE ENTE.png", format="PNG"
            )
            exp = sm_format.export_stepmania_song_folder(
                out, audio_path=audio, output_dir=root / "pack"
            )
            sm_txt = exp.sm_path.read_text(encoding="utf-8")
            self.assertIn("#BANNER:SANA MOLLETE NE ENTE.png;", sm_txt)
            self.assertTrue((exp.song_dir / "SANA MOLLETE NE ENTE.png").is_file())
            self.assertFalse((exp.song_dir / "banner.png").exists())
