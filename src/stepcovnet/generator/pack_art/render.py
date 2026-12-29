"""Local auto-rendering of studio/arcade-grade StepMania banner and bg artwork.

Generates ``banner.png`` (``418x164``, 2x supersampled) and playfield-safe
``bg.png`` (``1280x720``) locally using Pillow and NumPy with zero external API
calls.
"""

from __future__ import annotations

import dataclasses
import io
import math
import pathlib

import numpy as np
from PIL import Image, ImageDraw

from stepcovnet.generator.pack_art import effects as fx
from stepcovnet.generator.pack_art import motifs
from stepcovnet.generator.pack_art import text as txt

BANNER_SIZE: tuple[int, int] = (418, 164)
BACKGROUND_SIZE: tuple[int, int] = (1280, 720)
JACKET_SIZE: tuple[int, int] = (512, 512)
BANNER_FILENAME = "banner.png"
BACKGROUND_FILENAME = "bg.png"
JACKET_FILENAME = "jacket.png"

_BANNER_SS = 2
_BANNER_CANVAS = (BANNER_SIZE[0] * _BANNER_SS, BANNER_SIZE[1] * _BANNER_SS)
_JACKET_SS = 2
_JACKET_CANVAS = (JACKET_SIZE[0] * _JACKET_SS, JACKET_SIZE[1] * _JACKET_SS)
_PNG_COMPRESS = 1

_BN_COV_POS = (18 * _BANNER_SS, 22 * _BANNER_SS)
_BN_COV_SIZE = 116 * _BANNER_SS
_BN_TEXT_X = 24 * _BANNER_SS
_BN_TEXT_MAX_W = 248 * _BANNER_SS
_BN_COV_TEXT_X = (18 + 116 + 18) * _BANNER_SS
_BN_RIGHT_PAD = 18 * _BANNER_SS
_BN_ACCENT_BAR = (112 * _BANNER_SS, 3 * _BANNER_SS)
_BG_LOCKUP_X = 58
_BG_LOCKUP_BOTTOM = 52
_BG_PILL = (4, 76)
_BG_COV_SIZE = 94

_wrap_text = txt.wrap_text


@dataclasses.dataclass(frozen=True)
class PackArtResult:
    """Filenames and newly rendered paths returned by :func:`ensure_pack_art`.

    Attributes:
        banner_filename: Effective ``#BANNER`` filename (existing or generated).
        background_filename: Effective ``#BACKGROUND`` filename (existing or
            generated).
        banner_path: Path to auto-rendered banner PNG, or ``None`` if existing.
        background_path: Path to auto-rendered background PNG, or ``None`` if
            existing.
        jacket_filename: Effective ``#JACKET`` filename (existing or generated).
        jacket_path: Path to auto-rendered jacket PNG, or ``None`` if existing.
    """

    banner_filename: str
    background_filename: str
    banner_path: pathlib.Path | None = None
    background_path: pathlib.Path | None = None
    jacket_filename: str = ""
    jacket_path: pathlib.Path | None = None


def _load_cover_image(
    *, cover_bytes: bytes | None = None, cover_path: pathlib.Path | None = None
) -> Image.Image | None:
    """Decode cover artwork from path or raw bytes into an RGB image.

    Args:
        cover_bytes: Optional raw image payload from audio metadata.
        cover_path: Optional path to a jacket/cover image on disk.

    Returns:
        Decoded ``RGB`` Pillow image, or ``None``.
    """
    raw: Image.Image | None = None
    if cover_path is not None and cover_path.is_file():
        try:
            with Image.open(cover_path) as opened:
                raw = opened.copy()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            raw = None
    if raw is None and cover_bytes:
        try:
            with Image.open(io.BytesIO(cover_bytes)) as opened:
                raw = opened.copy()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            raw = None
    if raw is None:
        return None
    if raw.mode in ("RGBA", "LA", "PA") or (
        raw.mode == "P" and "transparency" in raw.info
    ):
        rgba = raw.convert("RGBA")
        return Image.alpha_composite(
            Image.new("RGBA", rgba.size, (10, 12, 20, 255)), rgba
        ).convert("RGB")
    return raw.convert("RGB")


def _finish_frame(
    canvas: Image.Image,
    palette: fx.SongPalette,
    *,
    glass_alpha: int,
    bottom_bar_h: int,
    bottom_bar_alpha: int = 235,
) -> Image.Image:
    """Composite top glass catchlight hairline and slim bottom gradient bar.

    Args:
        canvas: RGBA canvas image.
        palette: Active :class:`fx.SongPalette`.
        glass_alpha: Peak alpha of top edge catchlight hairline.
        bottom_bar_h: Height in pixels of bottom gradient bar.
        bottom_bar_alpha: Opacity of bottom gradient bar.

    Returns:
        Finished RGBA canvas image.
    """
    w, h = canvas.size
    out = Image.alpha_composite(
        canvas, txt.draw_top_glass_hairline(canvas.size, alpha=glass_alpha)
    )
    return Image.alpha_composite(
        out,
        txt.draw_gradient_bar(
            canvas.size, (0, h - bottom_bar_h, w, h), palette, alpha=bottom_bar_alpha
        ),
    )


def _compose_banner(
    title: str,
    *,
    artist: str,
    cover: Image.Image | None,
    bpm: float | None,
    envelope: np.ndarray,
    palette: fx.SongPalette,
) -> Image.Image:
    """Compose the 2x supersampled StepMania banner and downscale with Lanczos.

    Args:
        title: Display song title.
        artist: Display artist subtitle.
        cover: Optional decoded RGB cover image.
        bpm: Optional song BPM for eyebrow metadata.
        envelope: Normalized waveform bar envelope.
        palette: Active :class:`fx.SongPalette`.

    Returns:
        RGB Pillow image of exact size ``BANNER_SIZE`` (``418x164``).
    """
    w, h = _BANNER_CANVAS
    seed = f"{title}|{artist}"
    bg_rgb = (
        fx.render_cover_backdrop(
            _BANNER_CANVAS,
            cover,
            palette,
            blur_radius=24.0,
            scrim_alpha=158,
            seed_text=seed,
        )
        if cover is not None
        else fx.render_atmospheric_backdrop(_BANNER_CANVAS, palette, seed_text=seed)
    )
    canvas = bg_rgb.convert("RGBA")
    if cover is None:
        crest = motifs.draw_four_arrow_crest(
            _BANNER_CANVAS,
            (w * 0.805, h * 0.405),
            50.0 * _BANNER_SS,
            palette,
            alpha_scale=0.56,
        )
        wave = motifs.draw_waveform_ribbon(
            _BANNER_CANVAS,
            envelope,
            palette,
            x0=w * 0.48,
            x1=w * 0.96,
            center_y=h * 0.855,
            max_half_height=12.5 * _BANNER_SS,
            alpha_scale=0.62,
        )
        canvas = Image.alpha_composite(Image.alpha_composite(canvas, crest), wave)
        tx, max_w = _BN_TEXT_X, _BN_TEXT_MAX_W
    else:
        tx, max_w = _BN_COV_TEXT_X, w - _BN_COV_TEXT_X - _BN_RIGHT_PAD
        wave = motifs.draw_waveform_ribbon(
            _BANNER_CANVAS,
            envelope,
            palette,
            x0=float(tx),
            x1=float(w - _BN_RIGHT_PAD),
            center_y=h * 0.865,
            max_half_height=10.5 * _BANNER_SS,
            alpha_scale=0.46,
        )
        canvas = motifs.draw_floating_cover(
            Image.alpha_composite(canvas, wave),
            cover,
            pos=_BN_COV_POS,
            size=_BN_COV_SIZE,
            radius=10 * _BANNER_SS,
            palette=palette,
            shadow_blur=14.0 * _BANNER_SS,
            rim_alpha=135,
        )
    sizes = (
        (28 * _BANNER_SS, 24 * _BANNER_SS, 21 * _BANNER_SS, 18 * _BANNER_SS)
        if cover is None
        else (24 * _BANNER_SS, 21 * _BANNER_SS, 18 * _BANNER_SS, 16 * _BANNER_SS)
    )
    canvas, ref_y = txt.draw_lockup(
        canvas,
        title=title,
        artist=artist,
        bpm=bpm,
        palette=palette,
        tx=tx,
        max_w=max_w,
        eye_y=24.0 * _BANNER_SS,
        eye_size=10 * _BANNER_SS,
        eye_track=2.6 * _BANNER_SS,
        eye_alpha=228,
        bpm_first=True,
        title_sizes=sizes,
        max_lines=2,
        title_y=49.0 * _BANNER_SS,
        line_h=None,
        shadow_offset=(0.0, 2.0 * _BANNER_SS),
        shadow_blur=5.0 * _BANNER_SS,
        artist_size=13 * _BANNER_SS,
        artist_y=None,
        artist_lh=20.0 * _BANNER_SS,
        two_line_shift=5.0 * _BANNER_SS,
        artist_min_bottom=38.0 * _BANNER_SS,
        artist_gap=4.0 * _BANNER_SS,
    )
    pad = 22.0 * _BANNER_SS if artist else 10.0 * _BANNER_SS
    bar_y = int(round(min(ref_y + pad, h - 18.0 * _BANNER_SS)))
    bw, bh = min(_BN_ACCENT_BAR[0], max_w), _BN_ACCENT_BAR[1]
    canvas = Image.alpha_composite(
        canvas,
        txt.draw_gradient_bar(
            _BANNER_CANVAS,
            (tx, bar_y, tx + bw, bar_y + bh),
            palette,
            fade_right=True,
            radius=bh // 2,
            alpha=230,
        ),
    )
    return (
        _finish_frame(canvas, palette, glass_alpha=38, bottom_bar_h=6)
        .convert("RGB")
        .resize(BANNER_SIZE, Image.Resampling.LANCZOS)
    )


def _compose_background(
    title: str,
    *,
    artist: str,
    cover: Image.Image | None,
    bpm: float | None,
    envelope: np.ndarray,
    palette: fx.SongPalette,
) -> Image.Image:
    """Compose a playfield-safe cinematic StepMania ``bg.png`` (``1280x720``).

    Args:
        title: Display song title.
        artist: Display artist subtitle.
        cover: Optional decoded RGB cover image.
        bpm: Optional song BPM for eyebrow metadata.
        envelope: Normalized waveform bar envelope.
        palette: Active :class:`fx.SongPalette`.

    Returns:
        RGB Pillow image of exact size ``BACKGROUND_SIZE`` (``1280x720``).
    """
    w, h = BACKGROUND_SIZE
    seed = f"{title}|{artist}"
    bg_rgb = (
        fx.render_cover_backdrop(
            BACKGROUND_SIZE,
            cover,
            palette,
            blur_radius=30.0,
            scrim_alpha=186,
            seed_text=seed,
            is_background=True,
        )
        if cover is not None
        else fx.render_atmospheric_backdrop(
            BACKGROUND_SIZE, palette, seed_text=seed, is_background=True
        )
    )
    canvas = bg_rgb.convert("RGBA")
    canvas = Image.alpha_composite(
        canvas, motifs.draw_stage_floor_rays(BACKGROUND_SIZE, palette, alpha_scale=0.42)
    )
    canvas = Image.alpha_composite(
        canvas,
        motifs.draw_four_arrow_crest(
            BACKGROUND_SIZE, (w * 0.50, h * 0.41), 198.0, palette, alpha_scale=0.16
        ),
    )
    wx = (0.48, 0.95) if cover is not None else (0.43, 0.95)
    canvas = Image.alpha_composite(
        canvas,
        motifs.draw_waveform_ribbon(
            BACKGROUND_SIZE,
            envelope,
            palette,
            x0=w * wx[0],
            x1=w * wx[1],
            center_y=h * 0.87,
            max_half_height=34.0,
            alpha_scale=0.44,
        ),
    )
    lx, bottom = _BG_LOCKUP_X, h - _BG_LOCKUP_BOTTOM
    pw, ph = _BG_PILL
    pill_top = bottom - ph - 6
    if cover is not None:
        cy = bottom - _BG_COV_SIZE
        canvas = motifs.draw_floating_cover(
            canvas,
            cover,
            pos=(lx, cy),
            size=_BG_COV_SIZE,
            radius=12,
            palette=palette,
            shadow_blur=18.0,
            rim_alpha=115,
        )
        lx += _BG_COV_SIZE + 22
        pill_top = cy + (_BG_COV_SIZE - ph) // 2
    pill = txt.draw_gradient_bar(
        BACKGROUND_SIZE,
        (lx, pill_top, lx + pw, pill_top + ph),
        palette,
        vertical=True,
        radius=pw // 2,
        alpha=238,
    )
    canvas = Image.alpha_composite(
        canvas, fx.apply_bloom(pill, radius=6.0, intensity=0.58)
    )
    tx = lx + pw + 18
    canvas, _ = txt.draw_lockup(
        canvas,
        title=title,
        artist=artist,
        bpm=bpm,
        palette=palette,
        tx=tx,
        max_w=int(w * wx[0]) - tx - 28,
        eye_y=float(pill_top - 1),
        eye_size=12,
        eye_track=3.2,
        eye_alpha=236,
        bpm_first=False,
        title_sizes=(34, 30, 26, 22),
        max_lines=1,
        title_y=float(pill_top + 18),
        line_h=40.0,
        shadow_offset=(0.0, 3.0),
        shadow_blur=8.0,
        artist_size=18,
        artist_y=float(pill_top + 59),
        artist_lh=24.0,
    )
    return _finish_frame(
        canvas, palette, glass_alpha=24, bottom_bar_h=3, bottom_bar_alpha=215
    ).convert("RGB")


def _prepare_inputs(
    title: str,
    artist: str,
    cover_bytes: bytes | None,
    cover_path: pathlib.Path | None,
    audio_path: pathlib.Path | None,
) -> tuple[str, str, Image.Image | None, fx.SongPalette, np.ndarray]:
    """Normalize metadata, decode cover, pick palette, and extract waveform.

    Args:
        title: Raw song title.
        artist: Raw artist subtitle.
        cover_bytes: Optional raw cover art bytes.
        cover_path: Optional path to a jacket/cover image file.
        audio_path: Optional path to the song audio file.

    Returns:
        Tuple of ``(display_title, display_artist, cover, palette, envelope)``.
    """
    dt, da = (title or "").strip() or "Untitled", (artist or "").strip()
    seed = f"{dt}|{da}"
    cover = _load_cover_image(cover_bytes=cover_bytes, cover_path=cover_path)
    return (
        dt,
        da,
        cover,
        fx.pick_palette(seed, cover=cover),
        motifs.extract_waveform_envelope(audio_path, seed_text=seed),
    )


def _jacket_backdrop(
    size: tuple[int, int], palette: fx.SongPalette, *, seed_text: str
) -> Image.Image:
    """Render a balanced zero-banding radial aurora backdrop for square jackets."""
    w, h = size
    lw, lh = max(64, w // 2), max(64, h // 2)
    xs = np.linspace(0.0, 1.0, lw, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, lh, dtype=np.float32)[:, None]
    seed = fx.seed_int(seed_text)
    flip = -1.0 if (seed & 1) else 1.0
    base = np.asarray(palette.base_dark, dtype=np.float32)
    pri = np.asarray(palette.primary, dtype=np.float32)
    sec = np.asarray(palette.secondary, dtype=np.float32)
    hl = np.asarray(palette.highlight, dtype=np.float32)
    rgb = np.broadcast_to(base, (lh, lw, 3)).copy()
    rgb += (pri * 0.08 + sec * 0.06) * (0.35 + 0.65 * ys)[:, :, None]
    glows = (
        ((0.50, 0.485), 0.34, 0.30, pri),
        ((0.50 - 0.32 * flip, 0.22), 0.34, 0.30, sec),
        ((0.50 + 0.32 * flip, 0.78), 0.32, 0.24, pri),
        ((0.50, 0.485), 0.15, 0.11, hl),
    )
    for (cx, cy), sig, wt, col in glows:
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        rgb += col * (wt * np.exp(-d2 / (2.0 * sig * sig))[:, :, None])
    ang = math.radians(-28.0 * flip)
    dx, dy = xs - 0.50, ys - 0.46
    perp = -math.sin(ang) * dx + math.cos(ang) * dy
    slash = np.exp(-0.5 * (perp / 0.13) ** 2) * np.exp(-0.5 * (dy / 0.65) ** 2)
    rgb += hl * (0.10 * slash[:, :, None])
    rad2 = np.clip(((xs - 0.5) * 2.0) ** 2 + ((ys - 0.5) * 2.0) ** 2, 0.0, 2.0) * 0.5
    rgb *= (1.0 - 0.42 * rad2)[:, :, None]
    hi = np.stack(
        [
            np.asarray(
                Image.fromarray(rgb[:, :, c], mode="F").resize(
                    size, Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            for c in range(3)
        ],
        axis=2,
    )
    noise = (
        np.random.default_rng(fx.seed_int(f"jgrain|{seed_text}"))
        .normal(loc=0.0, scale=1.55, size=hi.shape)
        .astype(np.float32)
    )
    return Image.fromarray(np.clip(hi + noise, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _draw_jacket_ring_wave(
    size: tuple[int, int],
    center: tuple[float, float],
    inner_radius: float,
    envelope: np.ndarray,
    palette: fx.SongPalette,
    *,
    phase_rad: float,
) -> Image.Image:
    """Draw a bloomed circular audio waveform pulse around the jacket crest."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = center
    nb = int(envelope.size)
    # Mirror half-samples so the ring wraps seamlessly with zero seam jump.
    # len(envelope[::2]) == ceil(nb / 2), so concatenating with its reverse always
    # yields >= nb samples for every nb >= 0.
    half = envelope[::2]
    ring_env = np.concatenate([half, half[::-1]])[:nb]
    max_len = inner_radius * 0.20
    lw = max(3, int(round(size[0] * 0.0064)))
    for idx in range(nb):
        frac = idx / float(max(1, nb))
        ang = phase_rad + frac * 2.0 * math.pi
        amp = float(ring_env[idx])
        r1 = inner_radius + max(5.0, amp * max_len)
        ca, sa = math.cos(ang), math.sin(ang)
        t = abs(math.sin(frac * math.pi))
        col = fx.mix_rgb(palette.primary, palette.secondary, t)
        col = fx.mix_rgb(col, palette.highlight, 0.32 * t)
        alpha = max(70, min(255, int(round(115 + 135 * amp))))
        draw.line(
            [
                (cx + ca * inner_radius, cy + sa * inner_radius),
                (cx + ca * r1, cy + sa * r1),
            ],
            fill=(*col, alpha),
            width=lw,
        )
    return fx.apply_bloom(layer, radius=float(size[0]) * 0.010, intensity=0.68)


def _compose_jacket(
    title: str,
    *,
    artist: str,
    cover: Image.Image | None,
    bpm: float | None,
    envelope: np.ndarray,
    palette: fx.SongPalette,
) -> Image.Image:
    """Compose a 2x-supersampled square ``jacket.png`` (``512x512``)."""
    w, h = _JACKET_CANVAS
    seed = f"{title}|{artist}"
    if cover is not None:
        fitted = np.asarray(fx.cover_fit(cover, _JACKET_CANVAS), dtype=np.float32)
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        rad2 = np.clip(xs * xs + ys * ys, 0.0, 2.0) * 0.5
        vign = (1.0 - 0.24 * rad2)[:, :, None]
        canvas = Image.fromarray(
            np.clip(fitted * vign, 0.0, 255.0).astype(np.uint8), mode="RGB"
        ).convert("RGBA")
        rim = Image.new("RGBA", _JACKET_CANVAS, (0, 0, 0, 0))
        ImageDraw.Draw(rim).rectangle(
            (1, 1, w - 2, h - 2), outline=(255, 255, 255, 48), width=4
        )
        canvas = Image.alpha_composite(canvas, rim)
        return (
            _finish_frame(
                canvas, palette, glass_alpha=48, bottom_bar_h=8, bottom_bar_alpha=225
            )
            .convert("RGB")
            .resize(JACKET_SIZE, Image.Resampling.LANCZOS)
        )

    seed_val = fx.seed_int(seed)
    canvas = _jacket_backdrop(_JACKET_CANVAS, palette, seed_text=seed).convert("RGBA")
    canvas = Image.alpha_composite(
        canvas,
        motifs.draw_stage_floor_rays(
            _JACKET_CANVAS, palette, horizon_y_frac=0.60, alpha_scale=0.68
        ),
    )
    geo = Image.new("RGBA", _JACKET_CANVAS, (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(geo)
    cx, cy = w * 0.50, h * 0.485
    for rf, col, alpha, lw in (
        (0.415, palette.primary, 54, 2),
        (0.365, palette.highlight, 38, 2),
    ):
        dr = w * rf
        gdraw.polygon(
            [(cx, cy - dr), (cx + dr, cy), (cx, cy + dr), (cx - dr, cy)],
            outline=(*col, alpha),
            width=lw,
        )
    # Subtle corner reticle accents for crisp arcade sleeve framing.
    inset, tick = 44, 28
    c_col = (*palette.highlight, 92)
    for sx, dx in ((inset, tick), (w - inset, -tick)):
        for sy, dy in ((inset, tick), (h - inset, -tick)):
            gdraw.line([(sx, sy), (sx + dx, sy)], fill=c_col, width=3)
            gdraw.line([(sx, sy), (sx, sy + dy)], fill=c_col, width=3)
    canvas = Image.alpha_composite(canvas, geo)

    phase = math.radians(float(seed_val % 360))
    canvas = Image.alpha_composite(
        canvas,
        _draw_jacket_ring_wave(
            _JACKET_CANVAS,
            (cx, cy),
            w * 0.268,
            envelope,
            palette,
            phase_rad=phase,
        ),
    )
    canvas = Image.alpha_composite(
        canvas,
        motifs.draw_four_arrow_crest(
            _JACKET_CANVAS,
            (cx, cy),
            w * 0.222,
            palette,
            alpha_scale=1.0,
            show_rings=True,
        ),
    )
    canvas = Image.alpha_composite(
        canvas,
        motifs.draw_waveform_ribbon(
            _JACKET_CANVAS,
            envelope,
            palette,
            x0=w * 0.14,
            x1=w * 0.86,
            center_y=h * 0.892,
            max_half_height=h * 0.036,
            alpha_scale=0.86,
        ),
    )
    if (
        bpm is not None
        and math.isfinite(bpm)
        and txt.MIN_DISPLAY_BPM <= bpm <= txt.MAX_DISPLAY_BPM
    ):
        badge_text = f"{int(round(bpm))} BPM"
        font = txt.load_font(28, weight="bold")
        probe = ImageDraw.Draw(canvas)
        tracking = 3.2
        tw = sum(probe.textlength(ch, font=font) for ch in badge_text) + tracking * (
            len(badge_text) - 1
        )
        bb = probe.textbbox((0, 0), badge_text, font=font)
        th = bb[3] - bb[1]
        px, py = 28.0, 14.0
        bw, bh = tw + px * 2.0, th + py * 2.0
        bx0, by0 = (w - bw) * 0.5, 42.0
        badge = Image.new("RGBA", _JACKET_CANVAS, (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(badge)
        bdraw.rounded_rectangle(
            (bx0, by0, bx0 + bw, by0 + bh),
            radius=bh * 0.5,
            fill=(8, 12, 22, 185),
            outline=(*palette.highlight, 140),
            width=2,
        )
        txt.draw_tracked_text(
            bdraw,
            (bx0 + px, by0 + py - float(bb[1])),
            badge_text,
            font,
            (*palette.highlight, 250),
            tracking,
        )
        canvas = Image.alpha_composite(canvas, badge)
    return (
        _finish_frame(
            canvas, palette, glass_alpha=48, bottom_bar_h=10, bottom_bar_alpha=240
        )
        .convert("RGB")
        .resize(JACKET_SIZE, Image.Resampling.LANCZOS)
    )


def render_banner(
    title: str,
    *,
    artist: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
    bpm: float | None = None,
    audio_path: pathlib.Path | None = None,
) -> Image.Image:
    """Render a crisp 2x-supersampled StepMania ``banner.png`` (``418x164``).

    Args:
        title: Song title drawn prominently on the banner.
        artist: Optional song artist subtitle.
        cover_bytes: Optional raw cover art bytes from audio tags.
        cover_path: Optional path to a jacket/cover image file.
        bpm: Optional song tempo in BPM for eyebrow metadata.
        audio_path: Optional path to song audio for waveform extraction.

    Returns:
        RGB Pillow image of exact size ``BANNER_SIZE`` (``418x164``).
    """
    dt, da, cov, pal, env = _prepare_inputs(
        title, artist, cover_bytes, cover_path, audio_path
    )
    return _compose_banner(dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal)


def render_background(
    title: str,
    *,
    artist: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
    bpm: float | None = None,
    audio_path: pathlib.Path | None = None,
) -> Image.Image:
    """Render a playfield-safe StepMania ``bg.png`` image (``1280x720``).

    Args:
        title: Song title drawn in the bottom-left safe corner.
        artist: Optional song artist subtitle.
        cover_bytes: Optional raw cover art bytes from audio tags.
        cover_path: Optional path to a jacket/cover image file.
        bpm: Optional song tempo in BPM for eyebrow metadata.
        audio_path: Optional path to song audio for waveform extraction.

    Returns:
        RGB Pillow image of exact size ``BACKGROUND_SIZE`` (``1280x720``).
    """
    dt, da, cov, pal, env = _prepare_inputs(
        title, artist, cover_bytes, cover_path, audio_path
    )
    return _compose_background(
        dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal
    )


def render_jacket(
    title: str,
    *,
    artist: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
    bpm: float | None = None,
    audio_path: pathlib.Path | None = None,
) -> Image.Image:
    """Render a crisp 2x-supersampled square StepMania ``jacket.png`` (``512x512``).

    Args:
        title: Song title used for deterministic palette and motif seeding.
        artist: Optional song artist name included in palette seeding.
        cover_bytes: Optional raw cover art bytes from audio tags.
        cover_path: Optional path to a jacket/cover image file.
        bpm: Optional song tempo in BPM for a minimal top badge.
        audio_path: Optional path to song audio for waveform extraction.

    Returns:
        RGB Pillow image of exact size ``JACKET_SIZE`` (``512x512``).
    """
    dt, da, cov, pal, env = _prepare_inputs(
        title, artist, cover_bytes, cover_path, audio_path
    )
    return _compose_jacket(dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal)


def ensure_pack_art(
    song_dir: pathlib.Path,
    *,
    title: str,
    artist: str = "",
    existing_banner: str = "",
    existing_background: str = "",
    existing_jacket: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
    bpm: float | None = None,
    audio_path: pathlib.Path | None = None,
) -> PackArtResult:
    """Auto-render missing StepMania banner, background, and jacket PNGs.

    Args:
        song_dir: Target StepMania song export folder.
        title: Song title for typography and palette hashing.
        artist: Optional artist name for subtitle typography.
        existing_banner: Existing ``#BANNER`` filename if already present.
        existing_background: Existing ``#BACKGROUND`` filename if already present.
        existing_jacket: Existing ``#JACKET`` filename if already present.
        cover_bytes: Optional raw cover art bytes from audio metadata.
        cover_path: Optional path to a jacket/cover image on disk.
        bpm: Optional song tempo in BPM for eyebrow/badge metadata.
        audio_path: Optional path to song audio for waveform extraction.

    Returns:
        :class:`PackArtResult` carrying effective filenames and generated paths.
    """
    song_dir.mkdir(parents=True, exist_ok=True)
    bn_name = existing_banner.strip()
    bg_name = existing_background.strip()
    jk_name = existing_jacket.strip()
    if bn_name and bg_name and jk_name:
        return PackArtResult(
            banner_filename=bn_name,
            background_filename=bg_name,
            jacket_filename=jk_name,
        )
    dt, da, cov, pal, env = _prepare_inputs(
        title, artist, cover_bytes, cover_path, audio_path
    )
    bn_path: pathlib.Path | None = None
    bg_path: pathlib.Path | None = None
    jk_path: pathlib.Path | None = None
    if not bn_name:
        bn_path = song_dir / BANNER_FILENAME
        _compose_banner(
            dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal
        ).save(bn_path, format="PNG", compress_level=_PNG_COMPRESS)
        bn_name = BANNER_FILENAME
    if not bg_name:
        bg_path = song_dir / BACKGROUND_FILENAME
        _compose_background(
            dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal
        ).save(bg_path, format="PNG", compress_level=_PNG_COMPRESS)
        bg_name = BACKGROUND_FILENAME
    if not jk_name:
        jk_path = song_dir / JACKET_FILENAME
        _compose_jacket(
            dt, artist=da, cover=cov, bpm=bpm, envelope=env, palette=pal
        ).save(jk_path, format="PNG", compress_level=_PNG_COMPRESS)
        jk_name = JACKET_FILENAME
    return PackArtResult(
        banner_filename=bn_name,
        background_filename=bg_name,
        banner_path=bn_path,
        background_path=bg_path,
        jacket_filename=jk_name,
        jacket_path=jk_path,
    )


__all__ = [
    "BACKGROUND_FILENAME",
    "BACKGROUND_SIZE",
    "BANNER_FILENAME",
    "BANNER_SIZE",
    "JACKET_FILENAME",
    "JACKET_SIZE",
    "PackArtResult",
    "ensure_pack_art",
    "render_background",
    "render_banner",
    "render_jacket",
]
