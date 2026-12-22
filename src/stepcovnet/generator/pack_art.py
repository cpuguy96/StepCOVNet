"""Local auto-rendering of crisp StepMania banner and background artwork.

Generates ``banner.png`` (``418x164``) and ``bg.png`` (``1280x720``) locally
using Pillow and NumPy with zero external API calls. Uses embedded/sibling
cover art as a blurred darkened backdrop when decodable, or renders a clean
styled dark gradient with deterministic accent colors and title/artist card.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BANNER_SIZE: tuple[int, int] = (418, 164)
BACKGROUND_SIZE: tuple[int, int] = (1280, 720)
BANNER_FILENAME = "banner.png"
BACKGROUND_FILENAME = "bg.png"

_WIN_FONTS_DIR = pathlib.Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_FONT_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    str(_WIN_FONTS_DIR / "segoeuib.ttf"),
    str(_WIN_FONTS_DIR / "arialbd.ttf"),
    "/System/Library/Fonts/Helvetica.ttc",
)
_FONT_REGULAR_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    str(_WIN_FONTS_DIR / "segoeui.ttf"),
    str(_WIN_FONTS_DIR / "arial.ttf"),
    "/System/Library/Fonts/Helvetica.ttc",
)

_ACCENT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (74, 158, 255),
    (56, 206, 180),
    (255, 118, 134),
    (168, 122, 255),
    (255, 186, 73),
    (98, 210, 255),
)

_BASE_DARK_RGB: tuple[int, int, int] = (14, 17, 28)
_BASE_DEEP_RGB: tuple[int, int, int] = (24, 30, 48)
_TEXT_PRIMARY_RGB: tuple[int, int, int] = (244, 247, 252)
_TEXT_SECONDARY_RGB: tuple[int, int, int] = (182, 194, 216)
_BRAND_TEXT = "STEPCOVNET"

_BANNER_BLUR_RADIUS = 10.0
_BG_BLUR_RADIUS = 24.0
_BANNER_SCRIM_ALPHA = 155
_BG_SCRIM_ALPHA = 180
_ACCENT_BLEND_STRENGTH = 0.28
_VIGNETTE_MAX_DARKEN = 0.45
_GRID_LINE_ALPHA = 22
_CARD_BG_ALPHA = 165
_CARD_BORDER_ALPHA = 95
_ELLIPSIS = "..."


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
    """

    banner_filename: str
    background_filename: str
    banner_path: pathlib.Path | None = None
    background_path: pathlib.Path | None = None


def _pick_accent_rgb(seed_text: str) -> tuple[int, int, int]:
    """Select a deterministic accent RGB color from ``seed_text``.

    Args:
        seed_text: Title or identifier used for stable hashing.

    Returns:
        RGB tuple from ``_ACCENT_PALETTE``.
    """
    digest = hashlib.blake2b(
        (seed_text or _BRAND_TEXT).encode("utf-8"), digest_size=2
    ).digest()
    idx = int.from_bytes(digest, "big") % len(_ACCENT_PALETTE)
    return _ACCENT_PALETTE[idx]


def _load_font(
    size: int, *, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a portable sans-serif font at ``size`` pixels with safe fallback.

    Args:
        size: Desired font point/pixel size.
        bold: When True, prefer bold font faces.

    Returns:
        Loaded Pillow font object.
    """
    candidates = _FONT_BOLD_CANDIDATES if bold else _FONT_REGULAR_CANDIDATES
    for path_str in candidates:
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


def _load_cover_image(
    *,
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
) -> Image.Image | None:
    """Decode cover artwork from raw bytes or file path into an RGB image.

    Returns ``None`` when absent or undecodable so callers fall back cleanly to
    the styled gradient card.

    Args:
        cover_bytes: Optional raw image payload extracted from audio tags.
        cover_path: Optional path to an existing jacket/cover image on disk.

    Returns:
        Decoded ``RGB`` Pillow image, or ``None``.
    """
    raw_img: Image.Image | None = None
    if cover_path is not None and cover_path.is_file():
        try:
            with Image.open(cover_path) as opened:
                raw_img = opened.copy()
        except (OSError, ValueError):
            raw_img = None
    if raw_img is None and cover_bytes:
        try:
            with Image.open(io.BytesIO(cover_bytes)) as opened:
                raw_img = opened.copy()
        except (OSError, ValueError):
            raw_img = None
    if raw_img is None:
        return None
    if raw_img.mode in ("RGBA", "LA") or (
        raw_img.mode == "P" and "transparency" in raw_img.info
    ):
        rgba = raw_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (*_BASE_DARK_RGB, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return raw_img.convert("RGB")


def _cover_fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale and center-crop ``image`` to completely fill ``size``.

    Args:
        image: Source RGB image.
        size: Target ``(width, height)`` in pixels.

    Returns:
        Cropped and resized RGB image of exact dimensions ``size``.
    """
    target_w, target_h = size
    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", size, _BASE_DARK_RGB)
    scale = max(target_w / float(src_w), target_h / float(src_h))
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _make_gradient_canvas(
    size: tuple[int, int], accent_rgb: tuple[int, int, int]
) -> Image.Image:
    """Render a smooth dark diagonal gradient with a subtle accent glow.

    Args:
        size: Target ``(width, height)`` in pixels.
        accent_rgb: Song-specific accent RGB color.

    Returns:
        RGB Pillow image of dimensions ``size``.
    """
    width, height = size
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    diag = 0.55 * xs + 0.45 * ys

    base = np.asarray(_BASE_DARK_RGB, dtype=np.float32)
    deep = np.asarray(_BASE_DEEP_RGB, dtype=np.float32)
    accent = np.asarray(accent_rgb, dtype=np.float32)

    rgb = base + (deep - base) * diag[:, :, None]
    glow_dx = xs - 0.78
    glow_dy = ys - 0.25
    glow = np.exp(-4.5 * (glow_dx * glow_dx + glow_dy * glow_dy))
    rgb = rgb + (accent - rgb) * (_ACCENT_BLEND_STRENGTH * glow[:, :, None])
    return Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _apply_vignette_and_scrim(image: Image.Image, *, scrim_alpha: int) -> Image.Image:
    """Apply a dark readability scrim and soft radial vignette to ``image``.

    Args:
        image: Source RGB backdrop image.
        scrim_alpha: Opacity (``0..255``) of uniform dark overlay.

    Returns:
        Composite RGB image with darkened edges and center contrast.
    """
    width, height = image.size
    arr = np.asarray(image, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    rad2 = np.clip(xs * xs + ys * ys, 0.0, 2.0)
    vig = 1.0 - _VIGNETTE_MAX_DARKEN * (rad2 / 2.0)
    scrim_keep = 1.0 - (float(scrim_alpha) / 255.0)
    dark_base = np.asarray(_BASE_DARK_RGB, dtype=np.float32)
    blended = dark_base + (arr - dark_base) * scrim_keep
    blended *= vig[:, :, None]
    return Image.fromarray(np.clip(blended, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _truncate_text(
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
    if not cleaned:
        return ""
    if draw.textlength(cleaned, font=font) <= max_width:
        return cleaned
    trimmed = cleaned
    while trimmed and draw.textlength(trimmed + _ELLIPSIS, font=font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed.rstrip() + _ELLIPSIS) if trimmed else _ELLIPSIS


def _wrap_text(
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
        candidate = f"{cur} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            cur = candidate
        elif len(lines) == max_lines - 1:
            remaining = " ".join(words[idx:])
            lines.append(_truncate_text(draw, f"{cur} {remaining}", font, max_width))
            return lines
        else:
            lines.append(_truncate_text(draw, cur, font, max_width))
            cur = word
    lines.append(_truncate_text(draw, cur, font, max_width))
    return lines


def _build_backdrop(
    size: tuple[int, int],
    *,
    accent_rgb: tuple[int, int, int],
    cover: Image.Image | None,
    blur_radius: float,
    scrim_alpha: int,
) -> Image.Image:
    """Build either a blurred cover backdrop or styled dark gradient backdrop.

    Args:
        size: Output ``(width, height)`` in pixels.
        accent_rgb: Song accent RGB color.
        cover: Optional decoded RGB cover image.
        blur_radius: Gaussian blur radius for cover backdrops.
        scrim_alpha: Darkening scrim opacity.

    Returns:
        RGB backdrop image ready for foreground composition.
    """
    if cover is not None:
        fitted = _cover_fit(cover, size).filter(
            ImageFilter.GaussianBlur(radius=blur_radius)
        )
        return _apply_vignette_and_scrim(fitted, scrim_alpha=scrim_alpha)
    return _make_gradient_canvas(size, accent_rgb)


def render_banner(
    title: str,
    *,
    artist: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
) -> Image.Image:
    """Render a crisp StepMania ``banner.png`` image (``418x164``).

    Args:
        title: Song title drawn prominently on the banner.
        artist: Optional song artist subtitle.
        cover_bytes: Optional raw cover art bytes from audio tags.
        cover_path: Optional path to a jacket/cover image file.

    Returns:
        RGB Pillow image of exact size ``BANNER_SIZE`` (``418x164``).
    """
    display_title = (title or "").strip() or "Untitled"
    display_artist = (artist or "").strip()
    accent = _pick_accent_rgb(display_title)
    cover = _load_cover_image(cover_bytes=cover_bytes, cover_path=cover_path)

    canvas = _build_backdrop(
        BANNER_SIZE,
        accent_rgb=accent,
        cover=cover,
        blur_radius=_BANNER_BLUR_RADIUS,
        scrim_alpha=_BANNER_SCRIM_ALPHA,
    ).convert("RGBA")
    overlay = Image.new("RGBA", BANNER_SIZE, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Subtle bottom accent bar and crisp border.
    width, height = BANNER_SIZE
    odraw.rectangle((0, height - 4, width, height), fill=(*accent, 235))
    odraw.rectangle((0, 0, width - 1, height - 1), outline=(*accent, 90), width=1)
    canvas = Image.alpha_composite(canvas, overlay)

    text_x = 22
    if cover is not None:
        thumb_size = 116
        thumb_x = 18
        thumb_y = (height - thumb_size) // 2 - 2
        thumb = _cover_fit(cover, (thumb_size, thumb_size))
        border_layer = Image.new("RGBA", BANNER_SIZE, (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(border_layer)
        bdraw.rectangle(
            (
                thumb_x - 2,
                thumb_y - 2,
                thumb_x + thumb_size + 1,
                thumb_y + thumb_size + 1,
            ),
            outline=(*accent, 175),
            width=2,
        )
        canvas = Image.alpha_composite(canvas, border_layer)
        canvas.paste(thumb, (thumb_x, thumb_y))
        text_x = thumb_x + thumb_size + 18

    max_text_w = width - text_x - 18
    draw = ImageDraw.Draw(canvas)
    brand_font = _load_font(12, bold=True)
    title_font = _load_font(26 if cover is None else 22, bold=True)
    artist_font = _load_font(15, bold=False)

    draw.text((text_x, 22), _BRAND_TEXT, fill=accent, font=brand_font)
    title_lines = _wrap_text(draw, display_title, title_font, max_text_w, max_lines=2)
    y_cursor = 44
    for line in title_lines:
        draw.text((text_x, y_cursor), line, fill=_TEXT_PRIMARY_RGB, font=title_font)
        y_cursor += 28 if cover is not None else 31
    if display_artist:
        artist_line = _truncate_text(draw, display_artist, artist_font, max_text_w)
        draw.text(
            (text_x, min(y_cursor + 6, height - 32)),
            artist_line,
            fill=_TEXT_SECONDARY_RGB,
            font=artist_font,
        )
    return canvas.convert("RGB")


def render_background(
    title: str,
    *,
    artist: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
) -> Image.Image:
    """Render a crisp StepMania ``bg.png`` image (``1280x720``).

    Args:
        title: Song title drawn on the background card.
        artist: Optional song artist subtitle.
        cover_bytes: Optional raw cover art bytes from audio tags.
        cover_path: Optional path to a jacket/cover image file.

    Returns:
        RGB Pillow image of exact size ``BACKGROUND_SIZE`` (``1280x720``).
    """
    display_title = (title or "").strip() or "Untitled"
    display_artist = (artist or "").strip()
    accent = _pick_accent_rgb(display_title)
    cover = _load_cover_image(cover_bytes=cover_bytes, cover_path=cover_path)

    canvas = _build_backdrop(
        BACKGROUND_SIZE,
        accent_rgb=accent,
        cover=cover,
        blur_radius=_BG_BLUR_RADIUS,
        scrim_alpha=_BG_SCRIM_ALPHA,
    ).convert("RGBA")

    width, height = BACKGROUND_SIZE
    overlay = Image.new("RGBA", BACKGROUND_SIZE, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Subtle geometric grid accent lines on gradient-only backgrounds.
    if cover is None:
        step = 80
        for x in range(0, width, step):
            odraw.line([(x, 0), (x, height)], fill=(*accent, _GRID_LINE_ALPHA), width=1)
        for y in range(0, height, step):
            odraw.line([(0, y), (width, y)], fill=(*accent, _GRID_LINE_ALPHA), width=1)

    card_w = 880 if cover is None else 920
    card_h = 240 if cover is None else 280
    card_x0 = (width - card_w) // 2
    card_y0 = (height - card_h) // 2
    card_x1 = card_x0 + card_w
    card_y1 = card_y0 + card_h
    odraw.rounded_rectangle(
        (card_x0, card_y0, card_x1, card_y1),
        radius=18,
        fill=(*_BASE_DARK_RGB, _CARD_BG_ALPHA),
        outline=(*accent, _CARD_BORDER_ALPHA),
        width=2,
    )
    odraw.rounded_rectangle(
        (card_x0, card_y0, card_x0 + 8, card_y1),
        radius=4,
        fill=(*accent, 230),
    )
    canvas = Image.alpha_composite(canvas, overlay)

    text_x = card_x0 + 52
    if cover is not None:
        thumb_size = 204
        thumb_x = card_x0 + 38
        thumb_y = card_y0 + (card_h - thumb_size) // 2
        thumb = _cover_fit(cover, (thumb_size, thumb_size))
        canvas.paste(thumb, (thumb_x, thumb_y))
        text_x = thumb_x + thumb_size + 42

    max_text_w = card_x1 - text_x - 42
    draw = ImageDraw.Draw(canvas)
    brand_font = _load_font(20, bold=True)
    title_font = _load_font(54 if cover is None else 46, bold=True)
    artist_font = _load_font(28, bold=False)

    draw.text((text_x, card_y0 + 36), _BRAND_TEXT, fill=accent, font=brand_font)
    title_lines = _wrap_text(draw, display_title, title_font, max_text_w, max_lines=2)
    y_cursor = card_y0 + 76
    for line in title_lines:
        draw.text((text_x, y_cursor), line, fill=_TEXT_PRIMARY_RGB, font=title_font)
        y_cursor += 62 if cover is None else 54
    if display_artist:
        artist_line = _truncate_text(draw, display_artist, artist_font, max_text_w)
        draw.text(
            (text_x, min(y_cursor + 12, card_y1 - 54)),
            artist_line,
            fill=_TEXT_SECONDARY_RGB,
            font=artist_font,
        )
    return canvas.convert("RGB")


def ensure_pack_art(
    song_dir: pathlib.Path,
    *,
    title: str,
    artist: str = "",
    existing_banner: str = "",
    existing_background: str = "",
    cover_bytes: bytes | None = None,
    cover_path: pathlib.Path | None = None,
) -> PackArtResult:
    """Auto-render missing StepMania banner and background PNGs into ``song_dir``.

    Preserves any already-specified sibling banner or background filename and
    only generates files for missing slots.

    Args:
        song_dir: Target StepMania song export folder.
        title: Song title for card typography and accent hashing.
        artist: Optional artist name for subtitle typography.
        existing_banner: Existing ``#BANNER`` filename if already present.
        existing_background: Existing ``#BACKGROUND`` filename if already present.
        cover_bytes: Optional raw cover art bytes from audio metadata.
        cover_path: Optional path to a jacket/cover image on disk.

    Returns:
        :class:`PackArtResult` carrying effective filenames and any generated
        output paths.
    """
    song_dir.mkdir(parents=True, exist_ok=True)
    banner_name = existing_banner.strip()
    bg_name = existing_background.strip()
    banner_path: pathlib.Path | None = None
    bg_path: pathlib.Path | None = None

    if not banner_name:
        banner_img = render_banner(
            title,
            artist=artist,
            cover_bytes=cover_bytes,
            cover_path=cover_path,
        )
        banner_path = song_dir / BANNER_FILENAME
        banner_img.save(banner_path, format="PNG")
        banner_name = BANNER_FILENAME

    if not bg_name:
        bg_img = render_background(
            title,
            artist=artist,
            cover_bytes=cover_bytes,
            cover_path=cover_path,
        )
        bg_path = song_dir / BACKGROUND_FILENAME
        bg_img.save(bg_path, format="PNG")
        bg_name = BACKGROUND_FILENAME

    return PackArtResult(
        banner_filename=banner_name,
        background_filename=bg_name,
        banner_path=banner_path,
        background_path=bg_path,
    )


__all__ = [
    "BACKGROUND_FILENAME",
    "BACKGROUND_SIZE",
    "BANNER_FILENAME",
    "BANNER_SIZE",
    "PackArtResult",
    "ensure_pack_art",
    "render_background",
    "render_banner",
]
