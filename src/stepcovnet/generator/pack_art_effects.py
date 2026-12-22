"""Palettes, audio waveform extraction, and zero-banding backdrops for pack art.

Provides curated studio dual-tone palettes (and cover-art color extraction),
fast strided audio waveform envelope extraction via ``soundfile``, half-res
float32 atmospheric aurora backdrops with deterministic film grain, color-graded
cover backdrops, and fast optical Gaussian bloom compositing.
"""

from __future__ import annotations

import colorsys
import dataclasses
import hashlib
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

_DEFAULT_SEED = "STEPCOVNET"
_RGB_MAX = 255.0
_HALF = 0.5

_BASE_DARK_ANCHOR = (7, 9, 15)
_BASE_DARK_TINT = 0.065
_BASE_DEEP_OFFSET = (10, 12, 22)
_BASE_DEEP_TINT = 0.145
_HIGHLIGHT_WHITE_MIX = 0.56

_COVER_SAMPLE_SIZE = 48
_COVER_MIN_SAT = 0.18
_COVER_MIN_VAL = 0.16
_COVER_MAX_VAL = 0.96
_COVER_HUE_BINS = 36
_COVER_SEC_MIN_DIST = 5
_COVER_SEC_FALLBACK_SHIFT = 0.14
_COVER_SEC_MIN_WEIGHT = 0.22
_COVER_SAT_BOUNDS = (0.58, 0.92)
_COVER_VAL_BOUNDS = (0.78, 1.0)

_AURORA_BANNER = (
    ((0.84, 0.30), 0.34, 0.42),
    ((0.62, 0.86), 0.28, 0.34),
    ((0.90, 0.54), 0.20, 0.16),
)
_AURORA_BG = (
    ((0.14, 0.16), 0.38, 0.34),
    ((0.86, 0.24), 0.36, 0.30),
    ((0.78, 0.88), 0.26, 0.14),
)
_SLASH_ANGLE_BANNER = math.radians(-26.0)
_SLASH_ANGLE_BG = math.radians(-22.0)
_SLASH_WIDTH_BANNER = 0.14
_SLASH_WIDTH_BG = 0.11
_SLASH_INT_BANNER = 0.16
_SLASH_INT_BG = 0.085
_SLASH_SEC_INT = 0.06

_BG_WELL_CENTER = (0.50, 0.44)
_BG_WELL_RADII = (0.46, 0.48)
_BG_WELL_DARKEN = 0.46
_VIGNETTE_BANNER = 0.34
_VIGNETTE_BG = 0.42
_GRAIN_SIGMA_ATMO = 1.65
_GRAIN_SIGMA_COVER = 1.35

_COV_SAT_BOOST = 1.24
_COV_CONTRAST_BOOST = 1.08
_COV_TINT_STRENGTH = 0.18
_COV_BANNER_SCRIM = (0.48, 0.78)
_COV_BG_SCRIM = (0.66, 0.90)
_DIV_EPS = 1e-12


@dataclasses.dataclass(frozen=True)
class SongPalette:
    """Curated or cover-extracted dual-tone studio color palette.

    Attributes:
        primary: Dominant vibrant accent RGB color.
        secondary: Complementary/analogous secondary accent RGB color.
        highlight: Luminous highlight tint for spines, rims, and eyebrows.
        base_dark: Deep obsidian canvas color subtly tinted toward ``secondary``.
    """

    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    highlight: tuple[int, int, int]
    base_dark: tuple[int, int, int]


def _clamp_rgb(values: tuple[float, float, float]) -> tuple[int, int, int]:
    """Clamp float RGB triplet into integer ``[0, 255]`` bounds.

    Args:
        values: Float RGB triplet.

    Returns:
        Clamped integer RGB tuple.
    """
    return (
        max(0, min(255, int(round(values[0])))),
        max(0, min(255, int(round(values[1])))),
        max(0, min(255, int(round(values[2])))),
    )


def mix_rgb(
    color_a: tuple[int, int, int], color_b: tuple[int, int, int], weight_b: float
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors.

    Args:
        color_a: Base RGB tuple.
        color_b: Target RGB tuple.
        weight_b: Mix factor for ``color_b`` in ``[0, 1]``.

    Returns:
        Blended integer RGB tuple.
    """
    wa = 1.0 - weight_b
    return _clamp_rgb(
        (
            color_a[0] * wa + color_b[0] * weight_b,
            color_a[1] * wa + color_b[1] * weight_b,
            color_a[2] * wa + color_b[2] * weight_b,
        )
    )


def _build_palette(
    primary: tuple[int, int, int],
    secondary: tuple[int, int, int],
    highlight: tuple[int, int, int] | None = None,
) -> SongPalette:
    """Build a :class:`SongPalette` with a secondary-tinted obsidian base.

    Args:
        primary: Primary vibrant RGB color.
        secondary: Secondary accent RGB color.
        highlight: Optional explicit highlight RGB color.

    Returns:
        Constructed :class:`SongPalette`.
    """
    hl = highlight or mix_rgb(primary, (255, 255, 255), _HIGHLIGHT_WHITE_MIX)
    base_dark = _clamp_rgb(
        (
            _BASE_DARK_ANCHOR[0] + _BASE_DARK_TINT * secondary[0],
            _BASE_DARK_ANCHOR[1] + _BASE_DARK_TINT * secondary[1],
            _BASE_DARK_ANCHOR[2] + _BASE_DARK_TINT * secondary[2],
        )
    )
    return SongPalette(
        primary=primary, secondary=secondary, highlight=hl, base_dark=base_dark
    )


CURATED_PALETTES: tuple[SongPalette, ...] = (
    _build_palette((56, 168, 255), (118, 86, 255), (156, 232, 255)),  # Cyber Cobalt
    _build_palette((255, 96, 126), (255, 162, 74), (255, 212, 188)),  # Electric Coral
    _build_palette((42, 224, 168), (36, 164, 228), (170, 255, 228)),  # Emerald Pulse
    _build_palette((255, 190, 62), (255, 96, 94), (255, 236, 168)),  # Solar Amber
    _build_palette((184, 108, 255), (255, 86, 182), (228, 192, 255)),  # Ultraviolet
    _build_palette((248, 72, 108), (168, 58, 204), (255, 180, 204)),  # Crimson Velvet
    _build_palette((62, 218, 248), (64, 124, 255), (196, 248, 255)),  # Glacier Cyan
    _build_palette((58, 214, 154), (255, 146, 86), (206, 252, 214)),  # Jade Sunset
)


def seed_int(seed_text: str) -> int:
    """Return a stable 32-bit unsigned integer hash of ``seed_text``.

    Args:
        seed_text: Identifier string to hash.
    """
    digest = hashlib.blake2b(
        (seed_text or _DEFAULT_SEED).encode("utf-8"), digest_size=4
    ).digest()
    return int.from_bytes(digest, "big")


def _extract_cover_palette(cover: Image.Image) -> SongPalette | None:
    """Extract a cohesive dual-tone palette from vibrant cover artwork pixels.

    Args:
        cover: Decoded RGB cover image.

    Returns:
        Extracted :class:`SongPalette`, or ``None`` if cover lacks chroma.
    """
    small = cover.resize(
        (_COVER_SAMPLE_SIZE, _COVER_SAMPLE_SIZE), Image.Resampling.BILINEAR
    )
    pixels = (np.asarray(small, dtype=np.float32) / _RGB_MAX).reshape(-1, 3)
    cmax = np.max(pixels, axis=1)
    delta = cmax - np.min(pixels, axis=1)
    sat = np.where(cmax > 0.0, delta / np.maximum(cmax, _DIV_EPS), 0.0)
    mask = (sat >= _COVER_MIN_SAT) & (cmax >= _COVER_MIN_VAL) & (cmax <= _COVER_MAX_VAL)
    if int(np.count_nonzero(mask)) < 8:
        return None
    vib, vs, vv, vd = pixels[mask], sat[mask], cmax[mask], delta[mask]
    weights = vs * (vv**0.8)
    r, g, b = vib[:, 0], vib[:, 1], vib[:, 2]
    safe_d = np.maximum(vd, _DIV_EPS)
    hue = np.zeros_like(vv)
    ir = vv == r
    ig = (~ir) & (vv == g)
    ib = (~ir) & (~ig)
    hue[ir] = ((g[ir] - b[ir]) / safe_d[ir]) % 6.0
    hue[ig] = ((b[ig] - r[ig]) / safe_d[ig]) + 2.0
    hue[ib] = ((r[ib] - g[ib]) / safe_d[ib]) + 4.0
    hue /= 6.0
    bins = np.clip((hue * _COVER_HUE_BINS).astype(np.int32), 0, _COVER_HUE_BINS - 1)
    hist = np.bincount(bins, weights=weights, minlength=_COVER_HUE_BINS)
    dom_bin = int(np.argmax(hist))
    dom_w = float(hist[dom_bin])
    if dom_w <= 0.0:
        return None
    dom_h = (dom_bin + _HALF) / float(_COVER_HUE_BINS)
    dm = bins == dom_bin
    dom_s = float(np.average(vs[dm], weights=weights[dm]))
    dom_v = float(np.average(vv[dm], weights=weights[dm]))
    sec_scores = hist.copy()
    for b_i in range(_COVER_HUE_BINS):
        if (
            min(abs(b_i - dom_bin), _COVER_HUE_BINS - abs(b_i - dom_bin))
            < _COVER_SEC_MIN_DIST
        ):
            sec_scores[b_i] = 0.0
    sec_bin = int(np.argmax(sec_scores))
    if float(sec_scores[sec_bin]) >= dom_w * _COVER_SEC_MIN_WEIGHT:
        sec_h = (sec_bin + _HALF) / float(_COVER_HUE_BINS)
        sec_s = float(np.average(vs[bins == sec_bin], weights=weights[bins == sec_bin]))
    else:
        sec_h, sec_s = (dom_h + _COVER_SEC_FALLBACK_SHIFT) % 1.0, dom_s
    s_lo, s_hi = _COVER_SAT_BOUNDS
    v_lo, v_hi = _COVER_VAL_BOUNDS
    pr, pg, pb = colorsys.hsv_to_rgb(
        dom_h, min(s_hi, max(s_lo, dom_s)), min(v_hi, max(v_lo, dom_v))
    )
    sr, sg, sb = colorsys.hsv_to_rgb(
        sec_h, min(s_hi, max(s_lo, sec_s)), min(v_hi, max(v_lo, dom_v * 0.94))
    )
    return _build_palette(
        _clamp_rgb((pr * _RGB_MAX, pg * _RGB_MAX, pb * _RGB_MAX)),
        _clamp_rgb((sr * _RGB_MAX, sg * _RGB_MAX, sb * _RGB_MAX)),
    )


def pick_palette(seed_text: str, *, cover: Image.Image | None = None) -> SongPalette:
    """Select a cohesive studio dual-tone palette from cover art or song seed.

    Args:
        seed_text: Deterministic seed string (typically ``f"{title}|{artist}"``).
        cover: Optional decoded RGB cover artwork.

    Returns:
        Selected :class:`SongPalette`.
    """
    if cover is not None:
        extracted = _extract_cover_palette(cover)
        if extracted is not None:
            return extracted
    return CURATED_PALETTES[seed_int(seed_text) % len(CURATED_PALETTES)]


def cover_fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale and center-crop ``image`` to completely fill ``size``.

    Args:
        image: Source RGB image.
        size: Target ``(width, height)`` in pixels.

    Returns:
        Cropped and resized RGB image of exact dimensions ``size``.
    """
    tw, th = size
    sw, sh = image.size
    if sw <= 0 or sh <= 0:
        return Image.new("RGB", size, _BASE_DARK_ANCHOR)
    scale = max(tw / float(sw), th / float(sh))
    nw, nh = max(tw, int(round(sw * scale))), max(th, int(round(sh * scale)))
    left, top = (nw - tw) // 2, (nh - th) // 2
    return image.resize((nw, nh), Image.Resampling.LANCZOS).crop(
        (left, top, left + tw, top + th)
    )


def _add_film_grain(rgb: np.ndarray, *, seed_text: str, sigma: float) -> np.ndarray:
    """Apply deterministic Gaussian film-grain dithering to eliminate banding.

    Args:
        rgb: Float32 RGB array in ``[0, 255]``.
        seed_text: Song seed for reproducible grain.
        sigma: Standard deviation in 8-bit RGB LSB units.

    Returns:
        Dithered ``uint8`` RGB array.
    """
    noise = (
        np.random.default_rng(seed_int(f"grain|{seed_text}"))
        .normal(loc=0.0, scale=sigma, size=rgb.shape)
        .astype(np.float32)
    )
    return np.clip(rgb + noise, 0.0, _RGB_MAX).astype(np.uint8)


def _slash_mask(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    center: tuple[float, float],
    angle_rad: float,
    width: float,
) -> np.ndarray:
    """Compute a soft rotated volumetric light ribbon field.

    Args:
        xs: Normalized X coordinate grid.
        ys: Normalized Y coordinate grid.
        center: Normalized ribbon center ``(cx, cy)``.
        angle_rad: Ribbon tilt angle in radians.
        width: Gaussian half-width across the ribbon.

    Returns:
        Float32 intensity field in ``[0, 1]``.
    """
    dx, dy = xs - center[0], ys - center[1]
    perp = -math.sin(angle_rad) * dx + math.cos(angle_rad) * dy
    along = math.cos(angle_rad) * dx + math.sin(angle_rad) * dy
    return (
        np.exp(-0.5 * (perp / width) ** 2) * np.exp(-0.5 * (along / 0.72) ** 2)
    ).astype(np.float32)


def render_atmospheric_backdrop(
    size: tuple[int, int],
    palette: SongPalette,
    *,
    seed_text: str,
    is_background: bool = False,
) -> Image.Image:
    """Render a zero-banding float32 aurora backdrop with volumetric light slashes.

    Args:
        size: Output ``(width, height)`` in pixels.
        palette: Active :class:`SongPalette`.
        seed_text: Deterministic seed for film grain.
        is_background: When True, carves a calm dark center playfield well.

    Returns:
        Dithered RGB Pillow image of exact dimensions ``size``.
    """
    width, height = size
    lw, lh = max(64, width // 2), max(64, height // 2)
    xs = np.linspace(0.0, 1.0, lw, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, lh, dtype=np.float32)[:, None]
    base = np.asarray(palette.base_dark, dtype=np.float32)
    pri = np.asarray(palette.primary, dtype=np.float32)
    sec = np.asarray(palette.secondary, dtype=np.float32)
    hl = np.asarray(palette.highlight, dtype=np.float32)
    deep = np.asarray(_BASE_DEEP_OFFSET, dtype=np.float32) + _BASE_DEEP_TINT * pri
    rgb = base + (deep - base) * (0.58 * xs + 0.42 * ys)[:, :, None]
    aspect = float(width) / max(1.0, float(height))
    for ((cx, cy), sig, wt), col in zip(
        _AURORA_BG if is_background else _AURORA_BANNER, (pri, sec, hl), strict=True
    ):
        dx = (xs - cx) * (aspect if is_background else 1.0)
        es = sig * (1.25 if is_background else 1.0)
        rgb = rgb + col * (
            wt * np.exp(-(dx * dx + (ys - cy) ** 2) / (2.0 * es * es))[:, :, None]
        )
    if is_background:
        sa = _slash_mask(
            xs,
            ys,
            center=(0.24, 0.28),
            angle_rad=_SLASH_ANGLE_BG,
            width=_SLASH_WIDTH_BG,
        )
        sb = _slash_mask(
            xs,
            ys,
            center=(0.78, 0.72),
            angle_rad=_SLASH_ANGLE_BG,
            width=_SLASH_WIDTH_BG * 1.15,
        )
        rgb = (
            rgb
            + pri * (_SLASH_INT_BG * sa[:, :, None])
            + sec * (_SLASH_SEC_INT * sb[:, :, None])
        )
        wdx = (xs - _BG_WELL_CENTER[0]) / _BG_WELL_RADII[0]
        wdy = (ys - _BG_WELL_CENTER[1]) / _BG_WELL_RADII[1]
        well = np.exp(-0.5 * (wdx * wdx + wdy * wdy))[:, :, None]
        rgb = rgb * (1.0 - _BG_WELL_DARKEN * well) + base * (
            _BG_WELL_DARKEN * 0.45 * well
        )
    else:
        sa = _slash_mask(
            xs,
            ys,
            center=(0.68, 0.46),
            angle_rad=_SLASH_ANGLE_BANNER,
            width=_SLASH_WIDTH_BANNER,
        )
        sb = _slash_mask(
            xs,
            ys,
            center=(0.86, 0.72),
            angle_rad=_SLASH_ANGLE_BANNER,
            width=_SLASH_WIDTH_BANNER * 0.85,
        )
        rgb = (
            rgb
            + pri * (_SLASH_INT_BANNER * sa[:, :, None])
            + hl * (_SLASH_SEC_INT * sb[:, :, None])
        )
    rad2 = (
        np.clip(((xs - _HALF) * 2.0) ** 2 + ((ys - _HALF) * 2.0) ** 2, 0.0, 2.0) * _HALF
    )
    rgb *= (1.0 - (_VIGNETTE_BG if is_background else _VIGNETTE_BANNER) * rad2)[
        :, :, None
    ]
    hi_rgb = np.stack(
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
    return Image.fromarray(
        _add_film_grain(hi_rgb, seed_text=seed_text, sigma=_GRAIN_SIGMA_ATMO),
        mode="RGB",
    )


def render_cover_backdrop(
    size: tuple[int, int],
    cover: Image.Image,
    palette: SongPalette,
    *,
    blur_radius: float,
    scrim_alpha: int,
    seed_text: str,
    is_background: bool = False,
) -> Image.Image:
    """Render a color-graded blurred cover backdrop with directional scrim.

    Args:
        size: Output ``(width, height)`` in pixels.
        cover: Source RGB cover artwork.
        palette: Active :class:`SongPalette`.
        blur_radius: Gaussian blur radius for cover backdrop.
        scrim_alpha: Baseline scrim intensity (``0..255``).
        seed_text: Deterministic seed for film grain.
        is_background: When True, darkens the center playfield focus well.

    Returns:
        Dithered RGB Pillow image of exact dimensions ``size``.
    """
    low_size = (max(64, size[0] // 2), max(64, size[1] // 2))
    fitted = cover_fit(cover, low_size).filter(
        ImageFilter.GaussianBlur(radius=blur_radius * _HALF)
    )
    fitted = ImageEnhance.Contrast(
        ImageEnhance.Color(fitted).enhance(_COV_SAT_BOOST)
    ).enhance(_COV_CONTRAST_BOOST)
    arr = np.asarray(fitted.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, size[0], dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, size[1], dtype=np.float32)[:, None]
    base = np.asarray(palette.base_dark, dtype=np.float32)
    pri = np.asarray(palette.primary, dtype=np.float32)
    sec = np.asarray(palette.secondary, dtype=np.float32)
    if is_background:
        wdx = (xs - _BG_WELL_CENTER[0]) / _BG_WELL_RADII[0]
        wdy = (ys - _BG_WELL_CENTER[1]) / _BG_WELL_RADII[1]
        well = np.exp(-0.5 * (wdx * wdx + wdy * wdy))
        scrim = np.clip(
            _COV_BG_SCRIM[0] + (_COV_BG_SCRIM[1] - _COV_BG_SCRIM[0]) * well, 0.0, 0.94
        )
    else:
        ds = _COV_BANNER_SCRIM[0] + (_COV_BANNER_SCRIM[1] - _COV_BANNER_SCRIM[0]) * xs
        scrim = np.clip(0.55 * (float(scrim_alpha) / _RGB_MAX) + 0.45 * ds, 0.38, 0.90)
    blended = arr * (1.0 - scrim[:, :, None]) + base * scrim[:, :, None]
    tint = xs[:, :, None] * pri + (1.0 - xs[:, :, None]) * sec
    blended = blended * (1.0 - _COV_TINT_STRENGTH) + tint * _COV_TINT_STRENGTH
    rad2 = (
        np.clip(((xs - _HALF) * 2.0) ** 2 + ((ys - _HALF) * 2.0) ** 2, 0.0, 2.0) * _HALF
    )
    blended *= (1.0 - (_VIGNETTE_BG if is_background else _VIGNETTE_BANNER) * rad2)[
        :, :, None
    ]
    return Image.fromarray(
        _add_film_grain(
            blended, seed_text=f"cov|{seed_text}", sigma=_GRAIN_SIGMA_COVER
        ),
        mode="RGB",
    )


def apply_bloom(layer: Image.Image, *, radius: float, intensity: float) -> Image.Image:
    """Create a fast soft optical Gaussian glow composite for an RGBA layer.

    Args:
        layer: Foreground RGBA drawing layer.
        radius: Gaussian blur radius for the optical halo.
        intensity: Multiplicative alpha weight for the glow halo.

    Returns:
        RGBA image containing the soft glow composited under ``layer``.
    """
    if radius <= 0.0 or intensity <= 0.0:
        return layer
    scale = 2 if max(layer.size) >= 600 and radius >= 4.0 else 1
    if scale > 1:
        small = (max(1, layer.size[0] // scale), max(1, layer.size[1] // scale))
        glow = (
            layer.resize(small, Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(radius=radius / float(scale)))
            .resize(layer.size, Image.Resampling.BILINEAR)
        )
    else:
        glow = layer.filter(ImageFilter.GaussianBlur(radius=radius))
    r, g, b, a = glow.split()
    lut = [min(255, int(round(val * intensity))) for val in range(256)]
    return Image.alpha_composite(Image.merge("RGBA", (r, g, b, a.point(lut))), layer)


__all__ = [
    "CURATED_PALETTES",
    "SongPalette",
    "apply_bloom",
    "cover_fit",
    "mix_rgb",
    "pick_palette",
    "render_atmospheric_backdrop",
    "render_cover_backdrop",
    "seed_int",
]
