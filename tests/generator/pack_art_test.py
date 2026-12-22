from __future__ import annotations

import io
import pathlib
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageFont

from stepcovnet.generator import pack_art


def _make_cover_png_bytes(
    mode: str = "RGB", size: tuple[int, int] = (200, 200)
) -> bytes:
    color = (180, 70, 120, 200) if mode == "RGBA" else (180, 70, 120)
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class PackArtTest(unittest.TestCase):
    def test_public_exports_and_gradient_card_dimensions(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in pack_art.__all__))
        for sym in pack_art.__all__:
            self.assertTrue(hasattr(pack_art, sym), sym)

        long_title = "A Very Long Song Title That Definitely Exceeds Card Width Easily"
        long_artist = "An Extraordinarily Long Artist Name Featuring Several Guests"
        banner = pack_art.render_banner(long_title, artist=long_artist)
        bg = pack_art.render_background(long_title, artist=long_artist)
        self.assertEqual(banner.size, (418, 164))
        self.assertEqual(banner.mode, "RGB")
        self.assertEqual(bg.size, (1280, 720))
        self.assertEqual(bg.mode, "RGB")

        # Empty title / no artist falls back cleanly without error.
        blank_banner = pack_art.render_banner("", artist="")
        self.assertEqual(blank_banner.size, pack_art.BANNER_SIZE)

    def test_render_with_cover_art_bytes_path_rgba_and_invalid_bytes(self) -> None:
        rgb_bytes = _make_cover_png_bytes(mode="RGB", size=(300, 180))
        rgba_bytes = _make_cover_png_bytes(mode="RGBA", size=(160, 160))

        banner_rgb = pack_art.render_banner(
            "Cover Song", artist="Artist", cover_bytes=rgb_bytes
        )
        bg_rgb = pack_art.render_background(
            "Cover Song", artist="Artist", cover_bytes=rgb_bytes
        )
        self.assertEqual(banner_rgb.size, pack_art.BANNER_SIZE)
        self.assertEqual(bg_rgb.size, pack_art.BACKGROUND_SIZE)

        # RGBA cover composites cleanly over dark backdrop.
        banner_rgba = pack_art.render_banner("Alpha Song", cover_bytes=rgba_bytes)
        self.assertEqual(banner_rgba.size, pack_art.BANNER_SIZE)

        # Invalid bytes gracefully fall back to gradient card (and try cover_path).
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cover_path = root / "jacket.png"
            cover_path.write_bytes(rgb_bytes)
            bad_bytes = b"NOT_AN_IMAGE"
            fallback_banner = pack_art.render_banner(
                "Fallback Song",
                artist="Fallback Artist",
                cover_bytes=bad_bytes,
                cover_path=cover_path,
            )
            self.assertEqual(fallback_banner.size, pack_art.BANNER_SIZE)

            bad_path = root / "bad.jpg"
            bad_path.write_bytes(b"BAD")
            grad_bg = pack_art.render_background(
                "Bad Path", cover_bytes=bad_bytes, cover_path=bad_path
            )
            self.assertEqual(grad_bg.size, pack_art.BACKGROUND_SIZE)

    def test_ensure_pack_art_creates_only_missing_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = pathlib.Path(tmp) / "song"
            res_both = pack_art.ensure_pack_art(
                song_dir, title="Auto Art", artist="StepCOVNet"
            )
            self.assertEqual(res_both.banner_filename, "banner.png")
            self.assertEqual(res_both.background_filename, "bg.png")
            self.assertIsNotNone(res_both.banner_path)
            self.assertIsNotNone(res_both.background_path)
            assert res_both.banner_path is not None
            assert res_both.background_path is not None
            with Image.open(res_both.banner_path) as bn_img:
                self.assertEqual(bn_img.size, (418, 164))
            with Image.open(res_both.background_path) as bg_img:
                self.assertEqual(bg_img.size, (1280, 720))

            # Preserving existing slots skips regeneration.
            res_keep = pack_art.ensure_pack_art(
                song_dir,
                title="Auto Art",
                existing_banner="custom_bn.png",
                existing_background="custom_bg.png",
            )
            self.assertEqual(res_keep.banner_filename, "custom_bn.png")
            self.assertEqual(res_keep.background_filename, "custom_bg.png")
            self.assertIsNone(res_keep.banner_path)
            self.assertIsNone(res_keep.background_path)

    def test_font_fallback_when_no_system_fonts_found(self) -> None:
        orig_load_default = ImageFont.load_default
        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=False, autospec=True
            ),
            mock.patch.object(
                ImageFont,
                "load_default",
                side_effect=orig_load_default,
                autospec=True,
            ) as mock_def,
        ):
            img = pack_art.render_banner("No Fonts", artist="Fallback")
            self.assertEqual(img.size, pack_art.BANNER_SIZE)
            self.assertGreaterEqual(mock_def.call_count, 1)

    def test_wrap_text_ellipsis_on_overflow_and_cover_path_precedence(self) -> None:
        from PIL import ImageDraw

        canvas = Image.new("RGB", (200, 100), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=16)
        # Force overflow across max_lines=2: last line must end with "...".
        wrapped = pack_art._wrap_text(
            draw,
            "Alpha Beta Gamma Delta Epsilon Zeta",
            font,
            max_width=110,
            max_lines=2,
        )
        self.assertEqual(len(wrapped), 2)
        self.assertTrue(wrapped[-1].endswith("..."), wrapped)
        self.assertEqual(pack_art._wrap_text(draw, "a b c", font, 100, 0), [])

        # Valid cover_path takes precedence over valid cover_bytes.
        blue_bytes = _make_cover_png_bytes(mode="RGB", size=(64, 64))
        red_img = Image.new("RGB", (64, 64), (235, 20, 20))
        with tempfile.TemporaryDirectory() as tmp:
            red_path = pathlib.Path(tmp) / "red.png"
            red_img.save(red_path, format="PNG")
            bn = pack_art.render_banner(
                "Precedence", cover_bytes=blue_bytes, cover_path=red_path
            )
            pixel = bn.getpixel((76, 80))
            assert isinstance(pixel, tuple)
            self.assertGreater(pixel[0], pixel[2] + 100)
