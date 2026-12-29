from __future__ import annotations

import io
import math
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from stepcovnet.generator import pack_art
from stepcovnet.generator.pack_art import effects as fx
from stepcovnet.generator.pack_art import motifs
from stepcovnet.generator.pack_art import text as art_txt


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
            self.assertEqual(res_both.jacket_filename, "jacket.png")
            self.assertIsNotNone(res_both.banner_path)
            self.assertIsNotNone(res_both.background_path)
            self.assertIsNotNone(res_both.jacket_path)
            assert res_both.banner_path is not None
            assert res_both.background_path is not None
            assert res_both.jacket_path is not None
            with Image.open(res_both.banner_path) as bn_img:
                self.assertEqual(bn_img.size, (418, 164))
            with Image.open(res_both.background_path) as bg_img:
                self.assertEqual(bg_img.size, (1280, 720))
            with Image.open(res_both.jacket_path) as jk_img:
                self.assertEqual(jk_img.size, (512, 512))
                self.assertEqual(jk_img.mode, "RGB")

            # Preserving existing slots skips regeneration.
            res_keep = pack_art.ensure_pack_art(
                song_dir,
                title="Auto Art",
                existing_banner="custom_bn.png",
                existing_background="custom_bg.png",
                existing_jacket="custom_jk.png",
            )
            self.assertEqual(res_keep.banner_filename, "custom_bn.png")
            self.assertEqual(res_keep.background_filename, "custom_bg.png")
            self.assertEqual(res_keep.jacket_filename, "custom_jk.png")
            self.assertIsNone(res_keep.banner_path)
            self.assertIsNone(res_keep.background_path)
            self.assertIsNone(res_keep.jacket_path)

            # Only generating missing banner when background and jacket already exist.
            res_bn_only = pack_art.ensure_pack_art(
                song_dir,
                title="Banner Only",
                existing_background="custom_bg.png",
                existing_jacket="custom_jk.png",
            )
            self.assertEqual(res_bn_only.banner_filename, "banner.png")
            self.assertEqual(res_bn_only.background_filename, "custom_bg.png")
            self.assertEqual(res_bn_only.jacket_filename, "custom_jk.png")
            self.assertIsNotNone(res_bn_only.banner_path)
            self.assertIsNone(res_bn_only.background_path)
            self.assertIsNone(res_bn_only.jacket_path)

            # Only generating missing jacket when banner and background already exist.
            res_jk_only = pack_art.ensure_pack_art(
                song_dir,
                title="Jacket Only",
                existing_banner="custom_bn.png",
                existing_background="custom_bg.png",
            )
            self.assertEqual(res_jk_only.banner_filename, "custom_bn.png")
            self.assertEqual(res_jk_only.background_filename, "custom_bg.png")
            self.assertEqual(res_jk_only.jacket_filename, "jacket.png")
            self.assertIsNone(res_jk_only.banner_path)
            self.assertIsNone(res_jk_only.background_path)
            self.assertIsNotNone(res_jk_only.jacket_path)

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

    def test_effects_palettes_waveform_cjk_and_playfield_safe_bg(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in fx.__all__))
        for sym in fx.__all__:
            self.assertTrue(hasattr(fx, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in motifs.__all__))
        for sym in motifs.__all__:
            self.assertTrue(hasattr(motifs, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in art_txt.__all__))
        for sym in art_txt.__all__:
            self.assertTrue(hasattr(art_txt, sym), sym)
        self.assertEqual(len(fx.CURATED_PALETTES), 8)

        # Deterministic palette selection.
        p1 = fx.pick_palette("Everyday (Remix)|Rusko")
        p2 = fx.pick_palette("Everyday (Remix)|Rusko")
        self.assertEqual(p1, p2)

        # Vibrant two-tone cover yields distinct extracted palette.
        two_tone = Image.new("RGB", (64, 64), (20, 120, 245))
        ImageDraw.Draw(two_tone).rectangle((32, 0, 64, 64), fill=(245, 70, 130))
        cov_pal = fx.pick_palette("TwoTone|Art", cover=two_tone)
        self.assertNotEqual(cov_pal.primary, cov_pal.secondary)

        # Single-hue cover shifts secondary harmonically.
        one_hue = Image.new("RGB", (64, 64), (240, 60, 60))
        one_pal = fx.pick_palette("OneHue|Art", cover=one_hue)
        self.assertNotEqual(one_pal.primary, one_pal.secondary)

        # Grayscale cover falls back cleanly to curated palette.
        gray_cov = Image.new("RGB", (64, 64), (120, 120, 120))
        self.assertEqual(
            fx.pick_palette("Gray|Art", cover=gray_cov),
            fx.pick_palette("Gray|Art"),
        )

        # Real WAV waveform extraction + silent/corrupt/missing fallbacks.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            wav_path = root / "tone.wav"
            sr = 8000
            t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            env = np.linspace(0.1, 1.0, t.size, dtype=np.float32)
            sig = env * np.sin(2.0 * math.pi * 220.0 * t)
            sf.write(str(wav_path), sig, sr)
            real_wf = motifs.extract_waveform_envelope(wav_path, seed_text="tone|a")
            self.assertEqual(real_wf.shape, (motifs.DEFAULT_WAVEFORM_BARS,))
            self.assertTrue(np.isfinite(real_wf).all())
            self.assertGreater(float(real_wf[-5:].mean()), float(real_wf[:5].mean()))

            silent_path = root / "silent.wav"
            sf.write(str(silent_path), np.zeros(sr, dtype=np.float32), sr)
            silent_wf = motifs.extract_waveform_envelope(silent_path, seed_text="sil|a")
            self.assertEqual(silent_wf.shape, (motifs.DEFAULT_WAVEFORM_BARS,))

            corrupt_path = root / "bad.ogg"
            corrupt_path.write_bytes(b"not audio")
            bad_wf = motifs.extract_waveform_envelope(corrupt_path, seed_text="bad|a")
            self.assertEqual(bad_wf.shape, (motifs.DEFAULT_WAVEFORM_BARS,))

            # Ensure pack art handles BPM edge values, CJK titles, and real audio.
            self.assertTrue(art_txt.contains_cjk("ハツネ ミク"))
            self.assertFalse(art_txt.contains_cjk("Everyday (Remix)"))
            for bpm_val in (174.0, 0.0, -10.0, float("nan"), None):
                bn = pack_art.render_banner(
                    "桜ミックス",
                    artist="DJ Test",
                    bpm=bpm_val,
                    audio_path=wav_path,
                )
                self.assertEqual(bn.size, pack_art.BANNER_SIZE)

            # Playfield-safe bg.png keeps center region dark (no giant center card).
            bg = pack_art.render_background(
                "Everyday (Remix)",
                artist="Rusko",
                bpm=174.0,
                audio_path=wav_path,
            )
            arr = np.asarray(bg, dtype=np.float32)
            center_mean_luma = float(arr[260:460, 440:840].mean())
            self.assertLess(center_mean_luma, 75.0)
            self.assertEqual(bg.size, pack_art.BACKGROUND_SIZE)

            # Zero-size cover_fit fallback and apply_bloom zero-radius / small-layer paths.
            blank = Image.new("RGB", (0, 0))
            self.assertEqual(fx.cover_fit(blank, (16, 16)).size, (16, 16))
            layer = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            self.assertIs(fx.apply_bloom(layer, radius=0.0, intensity=0.5), layer)
            self.assertEqual(
                fx.apply_bloom(layer, radius=2.0, intensity=0.5).size, (32, 32)
            )
            crest_no_rings = motifs.draw_four_arrow_crest(
                (64, 64), (32, 32), 20.0, p1, show_rings=False
            )
            self.assertEqual(crest_no_rings.size, (64, 64))
            # Single-bar harmonic fallback exercises peak == 0.0 guard.
            self.assertEqual(motifs._harmonic_fallback_envelope("seed", 1).shape, (1,))
            # Too-short WAV falls back to harmonic envelope.
            short_wav = root / "short.wav"
            sf.write(str(short_wav), np.zeros(4, dtype=np.float32), sr)
            self.assertEqual(
                motifs.extract_waveform_envelope(short_wav, seed_text="sh").shape,
                (motifs.DEFAULT_WAVEFORM_BARS,),
            )
            # Overflowing float32 RMS samples fall back cleanly.
            huge_wav = root / "huge.wav"
            sf.write(
                str(huge_wav),
                np.full(sr, 1e30, dtype=np.float32),
                sr,
                subtype="FLOAT",
            )
            with np.errstate(over="ignore"):
                self.assertEqual(
                    motifs.extract_waveform_envelope(huge_wav, seed_text="hg").shape,
                    (motifs.DEFAULT_WAVEFORM_BARS,),
                )

            # Empty/short reads from SoundFile trigger empty-chunk and short-mono fallbacks.
            class _FakeSoundFile:
                def __init__(self, data: np.ndarray) -> None:
                    self._data = data
                    self.samplerate = sr

                def __enter__(self) -> _FakeSoundFile:
                    return self

                def __exit__(self, *_exc: object) -> bool:
                    return False

                def __len__(self) -> int:
                    return sr

                def seek(self, _offset: int) -> None:
                    return None

                def read(
                    self, _frames: int, *, dtype: str, always_2d: bool
                ) -> np.ndarray:
                    del dtype, always_2d
                    return self._data

            for read_ret in (
                np.empty((0, 1), dtype=np.float32),
                np.zeros((1, 1), dtype=np.float32),
            ):
                with mock.patch.object(
                    sf,
                    "SoundFile",
                    return_value=_FakeSoundFile(read_ret),
                    autospec=True,
                ):
                    self.assertEqual(
                        motifs.extract_waveform_envelope(
                            wav_path, seed_text="rd"
                        ).shape,
                        (motifs.DEFAULT_WAVEFORM_BARS,),
                    )
            # Font loader handles OSError from truetype and TypeError from load_default(size=...).
            fallback_font = ImageFont.load_default()

            def _old_load_default(size=None):
                if size is not None:
                    raise TypeError("legacy pillow")
                return fallback_font

            with (
                mock.patch.object(
                    ImageFont,
                    "truetype",
                    side_effect=OSError("bad font"),
                    autospec=True,
                ),
                mock.patch.object(
                    ImageFont,
                    "load_default",
                    side_effect=_old_load_default,
                    autospec=True,
                ),
            ):
                self.assertIsNotNone(art_txt.load_font(18, weight="bold"))

            # Ensure pack art returns immediately if all slots already exist.
            res_skip = pack_art.ensure_pack_art(
                root / "skip",
                title="Skip",
                existing_banner="b.png",
                existing_background="g.png",
                existing_jacket="j.png",
                bpm=120.0,
                audio_path=wav_path,
            )
            self.assertIsNone(res_skip.banner_path)
            self.assertIsNone(res_skip.background_path)
            self.assertIsNone(res_skip.jacket_path)

            # P1: Float WAV containing NaN/Inf samples falls back cleanly (no crash).
            nan_path = root / "nan_inf.wav"
            bad_sig = np.full(sr, np.nan, dtype=np.float32)
            bad_sig[:100] = np.inf
            bad_sig[100:200] = -np.inf
            sf.write(str(nan_path), bad_sig, sr, subtype="FLOAT")
            nan_wf = motifs.extract_waveform_envelope(nan_path, seed_text="nan|a")
            self.assertEqual(nan_wf.shape, (motifs.DEFAULT_WAVEFORM_BARS,))
            self.assertTrue(np.all(np.isfinite(nan_wf)))
            self.assertEqual(
                pack_art.render_banner(
                    "NaN WAV", artist="Test", audio_path=nan_path
                ).size,
                pack_art.BANNER_SIZE,
            )

            # P2: Binary-search truncation handles 5,000-char strings fast.
            draw = ImageDraw.Draw(Image.new("RGB", (200, 50)))
            font = ImageFont.load_default(size=14)
            long_text = "A" * 5000
            truncated = art_txt.truncate_text(draw, long_text, font, max_width=100)
            self.assertTrue(truncated.endswith("..."))
            self.assertLessEqual(draw.textlength(truncated, font=font), 100)

            # P2: format_eyebrow bounds extreme BPM values.
            self.assertEqual(art_txt.format_eyebrow(0.001), "STEPCOVNET")
            self.assertEqual(art_txt.format_eyebrow(1e9), "STEPCOVNET")
            self.assertEqual(art_txt.format_eyebrow(174.0), "174 BPM  ·  STEPCOVNET")

            # P2: DecompressionBombError is caught cleanly when loading cover art.
            with mock.patch.object(
                Image,
                "open",
                side_effect=Image.DecompressionBombError("too big"),
                autospec=True,
            ):
                bn_bomb = pack_art.render_banner("Bomb", cover_bytes=b"fake")
                self.assertEqual(bn_bomb.size, pack_art.BANNER_SIZE)

    def test_render_jacket_synthesized_cover_distinct_and_edge_cases(self) -> None:
        self.assertEqual(pack_art.JACKET_SIZE, (512, 512))
        self.assertEqual(pack_art.JACKET_FILENAME, "jacket.png")

        jk_a = pack_art.render_jacket("Fight for Better Future", bpm=155.0)
        jk_b = pack_art.render_jacket("Cyberpunk Moonlight", bpm=216.0)
        jk_blank = pack_art.render_jacket("", artist="", bpm=float("nan"))
        self.assertEqual(jk_a.size, pack_art.JACKET_SIZE)
        self.assertEqual(jk_a.mode, "RGB")
        self.assertEqual(jk_b.size, pack_art.JACKET_SIZE)
        self.assertEqual(jk_blank.size, pack_art.JACKET_SIZE)
        # Distinct song titles produce distinct palettes/compositions.
        self.assertNotEqual(jk_a.tobytes(), jk_b.tobytes())
        # Deterministic for identical inputs.
        jk_a2 = pack_art.render_jacket("Fight for Better Future", bpm=155.0)
        self.assertEqual(jk_a.tobytes(), jk_a2.tobytes())
        # Odd-length and empty envelopes render cleanly without error.
        pal = fx.pick_palette("OddEnv|")
        for n_bars in (9, 0):
            env = np.linspace(0.2, 0.9, n_bars, dtype=np.float32)
            ring = pack_art.render._draw_jacket_ring_wave(
                (256, 256), (128.0, 128.0), 64.0, env, pal, phase_rad=0.0
            )
            self.assertEqual(ring.size, (256, 256))

        # Invalid/out-of-range BPMs omit badge cleanly without error.
        for bpm_val in (0.0, -42.0, 100000.0, float("inf"), None):
            img = pack_art.render_jacket("No Badge", bpm=bpm_val)
            self.assertEqual(img.size, pack_art.JACKET_SIZE)

        # Cover-fitted square jacket preserves dominant cover color in center.
        red_bytes = _make_cover_png_bytes(mode="RGB", size=(240, 180))
        jk_cov = pack_art.render_jacket("Covered", cover_bytes=red_bytes)
        self.assertEqual(jk_cov.size, pack_art.JACKET_SIZE)
        center = jk_cov.getpixel((256, 256))
        assert isinstance(center, tuple)
        self.assertGreater(center[0], center[1] + 80)

        # Real audio path drives waveform without error.
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "pulse.wav"
            sr = 8000
            t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
            sf.write(str(wav_path), 0.7 * np.sin(2.0 * math.pi * 330.0 * t), sr)
            jk_audio = pack_art.render_jacket(
                "Audio Jacket", artist="DJ", bpm=128.0, audio_path=wav_path
            )
            self.assertEqual(jk_audio.size, pack_art.JACKET_SIZE)
            self.assertEqual(jk_audio.mode, "RGB")
