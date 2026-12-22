"""Font loading, text layout, and gradient chrome helpers for StepMania pack art.

Provides modern geometric font selection with CJK fallback, ellipsis truncation
and wrapping, dynamic title sizing, tracked uppercase eyebrows, soft Gaussian
drop-shadow text, linear gradient bars, and glass catchlight hairlines.
"""

from __future__ import annotations

import math
import os
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from stepcovnet.generator import pack_art_effects as fx

ELLIPSIS = "..."
_RGB_MAX = 255.0

_WIN_FONTS_DIR = pathlib.Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_FONT_COMMON_FALLBACK: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    str(_WIN_FONTS_DIR / "arial.ttf"),
    "/System/Library/Fonts/Helvetica.ttc",
)
_FONT_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    str(_WIN_FONTS_DIR / "bahnschrift.ttf"),
    str(_WIN_FONTS_DIR / "segoeuib.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    str(_WIN_FONTS_DIR / "arialbd.ttf"),
    *_FONT_COMMON_FALLBACK,
)
_FONT_MEDIUM: tuple[str, ...] = (
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf",
    str(_WIN_FONTS_DIR / "segoeuib.ttf"),
    str(_WIN_FONTS_DIR / "segoeui.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    *_FONT_COMMON_FALLBACK,
)
_FONT_LIGHT: tuple[str, ...] = (
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-L.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    str(_WIN_FONTS_DIR / "segoeuisl.ttf"),
    str(_WIN_FONTS_DIR / "segoeui.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    *_FONT_COMMON_FALLBACK,
)
_FONT_CJK: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansJP-Bold.otf",
    "/usr/share/fonts/truetype/noto/NotoSansJP-Regular.ttf",
    str(_WIN_FONTS_DIR / "YuGothB.ttc"),
    str(_WIN_FONTS_DIR / "msgothic.ttc"),
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def contains_cjk(text: str) -> bool:
    """Return True when ``text`` contains CJK, Kana, or Hangul characters.

    Args:
        text: Input string to inspect.
    """
    return any(
        (0x3000 <= ord(ch) <= 0x9FFF)
        or (0xAC00 <= ord(ch) <= 0xD7AF)
        or (0xF900 <= ord(ch) <= 0xFAFF)
        for ch in text
    )


def load_font(
    size: int, *, weight: str = "regular", prefer_cjk: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a modern geometric font at ``size`` pixels with safe fallback.

    Args:
        size: Desired font size in pixels.
        weight: One of ``"bold"``, ``"medium"``, ``"light"``, or ``"regular"``.
        prefer_cjk: When True, try CJK-capable font faces first.

    Returns:
        Loaded Pillow font object.
    """
    base = (
        _FONT_BOLD
        if weight == "bold"
        else (_FONT_MEDIUM if weight == "medium" else _FONT_LIGHT)
    )
    for path_str in (_FONT_CJK + base) if prefer_cjk else base:
        cand = pathlib.Path(path_str)
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    """Truncate ``text`` with an ellipsis to fit within ``max_width`` pixels.

    Args:
        draw: Active Pillow drawing context.
        text: Input string to measure.
        font: Font used for rendering.
        max_width: Maximum allowed pixel width.

    Returns:
        Original or ellipsis-truncated string fitting inside ``max_width``.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned or draw.textlength(cleaned, font=font) <= max_width:
        return cleaned
    lo, hi, best = 0, len(cleaned), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if draw.textlength(cleaned[:mid].rstrip() + ELLIPSIS, font=font) <= max_width:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    trimmed = cleaned[:best].rstrip()
    return (trimmed + ELLIPSIS) if trimmed else ELLIPSIS


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    """Wrap ``text`` into at most ``max_lines`` lines fitting ``max_width``.

    Args:
        draw: Active Pillow drawing context.
        text: Text string to wrap.
        font: Font used for width measurements.
        max_width: Maximum line width in pixels.
        max_lines: Maximum number of emitted lines.

    Returns:
        List of wrapped text lines (final line truncated if overflowed).
    """
    words = (text or "").split()
    if not words or max_lines <= 0:
        return []
    lines: list[str] = []
    cur = words[0]
    for idx, word in enumerate(words[1:], start=1):
        cand = f"{cur} {word}"
        if draw.textlength(cand, font=font) <= max_width:
            cur = cand
        elif len(lines) == max_lines - 1:
            lines.append(
                truncate_text(draw, f"{cur} {' '.join(words[idx:])}", font, max_width)
            )
            return lines
        else:
            lines.append(truncate_text(draw, cur, font, max_width))
            cur = word
    lines.append(truncate_text(draw, cur, font, max_width))
    return lines


def fit_title_font(
    draw: ImageDraw.ImageDraw,
    title: str,
    max_width: int,
    *,
    sizes: tuple[int, ...],
    max_lines: int,
    prefer_cjk: bool,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str]]:
    """Choose the largest font size that wraps ``title`` cleanly without ellipsis.

    Args:
        draw: Active Pillow drawing context.
        title: Song title string.
        max_width: Available line width in pixels.
        sizes: Candidate font sizes ordered largest to smallest.
        max_lines: Maximum permitted wrapped lines.
        prefer_cjk: When True, prefer CJK-capable font faces.

    Returns:
        Tuple of ``(chosen_font, wrapped_lines)``.
    """
    fb_font = load_font(sizes[-1], weight="bold", prefer_cjk=prefer_cjk)
    fb_lines = wrap_text(draw, title, fb_font, max_width, max_lines=max_lines)
    for size in sizes:
        font = load_font(size, weight="bold", prefer_cjk=prefer_cjk)
        lines = wrap_text(draw, title, font, max_width, max_lines=max_lines)
        if lines and not lines[-1].endswith(ELLIPSIS):
            return font, lines
    return fb_font, fb_lines


def draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: float,
) -> None:
    """Draw uppercase text with extra horizontal letter spacing.

    Args:
        draw: Active RGBA Pillow drawing context.
        pos: Starting ``(x, y)`` pixel position.
        text: String to render.
        font: Loaded Pillow font.
        fill: RGBA text fill color.
        tracking: Extra spacing in pixels between characters.
    """
    x_cur, y_cur = pos
    for ch in text:
        draw.text((x_cur, y_cur), ch, fill=fill, font=font)
        x_cur += draw.textlength(ch, font=font) + tracking


def draw_shadowed_lines(
    canvas: Image.Image,
    pos: tuple[float, float],
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    fill: tuple[int, int, int],
    line_height: float,
    shadow_offset: tuple[float, float],
    shadow_blur: float,
    shadow_alpha: int = 165,
) -> Image.Image:
    """Render multi-line text with a soft Gaussian drop shadow.

    Args:
        canvas: Destination RGBA canvas image.
        pos: Top-left ``(x, y)`` start coordinate.
        lines: Lines of text to render.
        font: Loaded Pillow font.
        fill: RGB foreground color.
        line_height: Vertical line advance in pixels.
        shadow_offset: ``(dx, dy)`` shadow offset in pixels.
        shadow_blur: Gaussian blur radius for the shadow layer.
        shadow_alpha: Shadow opacity (``0..255``).

    Returns:
        Updated RGBA canvas image.
    """
    sh_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    tx_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sdraw, tdraw = ImageDraw.Draw(sh_layer), ImageDraw.Draw(tx_layer)
    x0, y0 = pos
    dx, dy = shadow_offset
    for idx, line in enumerate(lines):
        ly = y0 + idx * line_height
        sdraw.text((x0 + dx, ly + dy), line, fill=(0, 0, 0, shadow_alpha), font=font)
        tdraw.text((x0, ly), line, fill=(*fill, 255), font=font)
    out = Image.alpha_composite(
        canvas, sh_layer.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
    )
    return Image.alpha_composite(out, tx_layer)


def draw_gradient_bar(
    size: tuple[int, int],
    box: tuple[int, int, int, int],
    palette: fx.SongPalette,
    *,
    vertical: bool = False,
    fade_right: bool = False,
    radius: int = 0,
    alpha: int = 235,
) -> Image.Image:
    """Create a smooth linear-gradient bar RGBA overlay layer.

    Args:
        size: Output ``(width, height)`` in pixels.
        box: Target rectangle ``(x0, y0, x1, y1)``.
        palette: Active :class:`fx.SongPalette`.
        vertical: When True, runs top-to-bottom instead of left-to-right.
        fade_right: When True, fades alpha smoothly to zero on the right edge.
        radius: Rounded-corner radius in pixels.
        alpha: Peak opacity (``0..255``).

    Returns:
        RGBA image with the gradient bar drawn.
    """
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    p = np.asarray(palette.primary, dtype=np.float32)[None, :]
    s = np.asarray(palette.secondary, dtype=np.float32)[None, :]
    grad = np.zeros((bh, bw, 4), dtype=np.float32)
    if vertical:
        t = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
        grad[:, :, :3] = (p * (1.0 - t) + s * t)[:, None, :]
        grad[:, :, 3] = float(alpha)
    else:
        t = np.linspace(0.0, 1.0, bw, dtype=np.float32)[:, None]
        grad[:, :, :3] = (p * (1.0 - t) + s * t)[None, :, :]
        a_row = np.full((1, bw), float(alpha), dtype=np.float32)
        if fade_right:
            a_row *= (1.0 - t[:, 0])[None, :] ** 1.25
        grad[:, :, 3] = a_row
    bar = Image.fromarray(np.clip(grad, 0.0, _RGB_MAX).astype(np.uint8), mode="RGBA")
    if radius > 0:
        mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, bw - 1, bh - 1), radius=radius, fill=255
        )
        alpha_arr = np.asarray(bar.getchannel("A"), dtype=np.float32) * (
            np.asarray(mask, dtype=np.float32) / _RGB_MAX
        )
        bar.putalpha(Image.fromarray(alpha_arr.astype(np.uint8), mode="L"))
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.paste(bar, (x0, y0), bar)
    return layer


def draw_top_glass_hairline(
    size: tuple[int, int], *, alpha: int, height: int = 2
) -> Image.Image:
    """Create a subtle white glass catchlight hairline fading toward edges.

    Args:
        size: Output ``(width, height)`` in pixels.
        alpha: Peak center alpha (``0..255``).
        height: Hairline thickness in pixels.

    Returns:
        RGBA overlay image.
    """
    xs = np.linspace(0.0, 1.0, size[0], dtype=np.float32)
    profile = np.maximum(0.0, np.sin(xs * math.pi)) ** 0.9
    strip = np.zeros((height, size[0], 4), dtype=np.uint8)
    strip[:, :, :3] = 255
    strip[:, :, 3] = np.clip(profile * float(alpha), 0.0, _RGB_MAX).astype(np.uint8)[
        None, :
    ]
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.paste(Image.fromarray(strip, mode="RGBA"), (0, 0))
    return layer


_TEXT_PRIMARY = (248, 250, 255)
_TEXT_SECONDARY = (198, 210, 228)
_BRAND = "STEPCOVNET"
MIN_DISPLAY_BPM = 1.0
MAX_DISPLAY_BPM = 9999.0


def format_eyebrow(bpm: float | None, *, bpm_first: bool = True) -> str:
    """Format the tracked-out uppercase eyebrow metadata label.

    Args:
        bpm: Optional song tempo in BPM.
        bpm_first: When True, places ``<BPM> BPM`` before ``STEPCOVNET``.

    Returns:
        Formatted uppercase eyebrow string.
    """
    if (
        bpm is not None
        and math.isfinite(bpm)
        and MIN_DISPLAY_BPM <= bpm <= MAX_DISPLAY_BPM
    ):
        label = f"{int(round(bpm))} BPM"
        return f"{label}  ·  {_BRAND}" if bpm_first else f"{_BRAND}  ·  {label}"
    return _BRAND


def draw_lockup(
    canvas: Image.Image,
    *,
    title: str,
    artist: str,
    bpm: float | None,
    palette: fx.SongPalette,
    tx: int,
    max_w: int,
    eye_y: float,
    eye_size: int,
    eye_track: float,
    eye_alpha: int,
    bpm_first: bool,
    title_sizes: tuple[int, ...],
    max_lines: int,
    title_y: float,
    line_h: float | None,
    shadow_offset: tuple[float, float],
    shadow_blur: float,
    artist_size: int,
    artist_y: float | None,
    artist_lh: float,
    two_line_shift: float = 0.0,
    artist_min_bottom: float = 0.0,
    artist_gap: float = 8.0,
) -> tuple[Image.Image, float]:
    """Composite eyebrow, dynamic title, and artist subtitle onto ``canvas``.

    Args:
        canvas: Destination RGBA canvas image.
        title: Display song title.
        artist: Display artist subtitle.
        bpm: Optional song BPM for eyebrow metadata.
        palette: Active :class:`fx.SongPalette`.
        tx: Left text anchor X coordinate.
        max_w: Maximum text width in pixels.
        eye_y: Eyebrow top Y coordinate.
        eye_size: Eyebrow font size.
        eye_track: Eyebrow extra letter spacing.
        eye_alpha: Eyebrow opacity (``0..255``).
        bpm_first: When True, places BPM before ``STEPCOVNET``.
        title_sizes: Candidate title font sizes ordered largest to smallest.
        max_lines: Maximum wrapped title lines.
        title_y: Base title Y coordinate.
        line_h: Fixed line advance, or ``None`` to scale from chosen font size.
        shadow_offset: Drop-shadow ``(dx, dy)`` offset.
        shadow_blur: Drop-shadow blur radius.
        artist_size: Artist font size.
        artist_y: Fixed artist Y coordinate, or ``None`` to place below title.
        artist_lh: Artist line advance in pixels.
        two_line_shift: Upward Y offset applied when title wraps to 2+ lines.
        artist_min_bottom: Bottom margin used when ``artist_y`` is ``None``.
        artist_gap: Vertical gap between title block and artist subtitle.

    Returns:
        Tuple of ``(updated_canvas, y_after_block)``.
    """
    prefer_cjk = contains_cjk(title + artist)
    measure = ImageDraw.Draw(canvas)
    eye_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw_tracked_text(
        ImageDraw.Draw(eye_layer),
        (float(tx), eye_y),
        format_eyebrow(bpm, bpm_first=bpm_first),
        load_font(eye_size, weight="medium"),
        (*palette.highlight, eye_alpha),
        eye_track,
    )
    out = Image.alpha_composite(canvas, eye_layer)
    t_font, t_lines = fit_title_font(
        measure,
        title,
        max_w,
        sizes=title_sizes,
        max_lines=max_lines,
        prefer_cjk=prefer_cjk,
    )
    eff_lh = (
        line_h
        if line_h is not None
        else float(getattr(t_font, "size", title_sizes[0])) * 1.14
    )
    eff_ty = title_y - two_line_shift if max_lines > 1 and len(t_lines) > 1 else title_y
    out = draw_shadowed_lines(
        out,
        (float(tx), eff_ty),
        t_lines,
        t_font,
        fill=_TEXT_PRIMARY,
        line_height=eff_lh,
        shadow_offset=shadow_offset,
        shadow_blur=shadow_blur,
    )
    y_after = eff_ty + len(t_lines) * eff_lh
    if artist:
        a_font = load_font(artist_size, weight="light", prefer_cjk=prefer_cjk)
        ay = (
            artist_y
            if artist_y is not None
            else min(y_after + artist_gap, canvas.size[1] - artist_min_bottom)
        )
        out = draw_shadowed_lines(
            out,
            (float(tx), ay),
            [truncate_text(measure, artist, a_font, max_w)],
            a_font,
            fill=_TEXT_SECONDARY,
            line_height=artist_lh,
            shadow_offset=(0.0, shadow_offset[1] * 0.65),
            shadow_blur=max(2.0, shadow_blur * 0.6),
            shadow_alpha=150,
        )
        return out, ay
    return out, y_after


__all__ = [
    "ELLIPSIS",
    "contains_cjk",
    "draw_gradient_bar",
    "draw_lockup",
    "draw_shadowed_lines",
    "draw_top_glass_hairline",
    "draw_tracked_text",
    "fit_title_font",
    "format_eyebrow",
    "load_font",
    "truncate_text",
    "wrap_text",
]
