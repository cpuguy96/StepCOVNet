"""Vector motifs and floating cover framing helpers for StepMania pack art.

Provides glowing DDR/ITG 4-arrow diamond crests, perspective arcade stage rays,
mirrored audio waveform ribbons with optical bloom, and rounded floating cover
jacket thumbnails with soft ambient shadows and glass rims.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

from stepcovnet.generator import pack_art_effects as fx

DEFAULT_WAVEFORM_BARS = 64
_WAVE_SEEK_BLOCKS = 8
_WAVE_BLOCK_SEC = 0.32
_WAVE_MIN_BAR = 0.12
_WAVE_RMS_EPS = 1e-12
_WAVE_POWER = 0.72
_WAVE_SMOOTH_KERNEL = (0.16, 0.22, 0.24, 0.22, 0.16)

_HALF = 0.5
_TWO_PI = 2.0 * math.pi
_RGB_MAX = 255.0

_WAVE_EDGE_TAPER = 0.14
_WAVE_SPINE_ALPHA = 175
_WAVE_BAR_GAP = 0.46
_WAVE_MIN_HALF_PX = 1.4
_WAVE_BLOOM_SCALE = 0.018
_WAVE_BLOOM_INT = 0.76

_CREST_INNER = 0.22
_CREST_CORE = 0.10
_CREST_CHEV = (0.36, 0.76, 0.24, 0.085)
_CREST_RINGS = ((0.86, 90), (1.06, 58), (1.28, 34))
_CREST_TICKS = 24
_CREST_BLOOM = (0.095, 0.92)
_CREST_SQUASH = 0.56

_FLOOR_RAYS = 15
_FLOOR_SPREAD = 1.65
_FLOOR_ALPHA = 40
_FLOOR_RINGS = 4

_SHADOW_DY_FRAC = 0.075
_SHADOW_DARK_ALPHA = 170
_SHADOW_GLOW_ALPHA = 95
_SHADOW_SPREAD_FRAC = 0.04


def _chevron_polygon(
    cx: float, cy: float, radius: float, angle_rad: float, squash_y: float
) -> list[tuple[float, float]]:
    """Build six-point polygon vertices for a directional chevron arrow.

    Args:
        cx: Crest center X coordinate.
        cy: Crest center Y coordinate.
        radius: Outer crest radius in pixels.
        angle_rad: Arrow heading angle in radians.
        squash_y: Vertical squash factor for perspective projection.

    Returns:
        Closed chevron polygon coordinates.
    """
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    s, t, hw, th = _CREST_CHEV

    def _pt(lx: float, ly: float) -> tuple[float, float]:
        return (
            cx + (lx * ca - ly * sa) * radius,
            cy + (lx * sa + ly * ca) * radius * squash_y,
        )

    return [
        _pt(t, 0.0),
        _pt(s + th, -hw),
        _pt(s, -hw + th * 0.55),
        _pt(t - th * 1.45, 0.0),
        _pt(s, hw - th * 0.55),
        _pt(s + th, hw),
    ]


def draw_four_arrow_crest(
    size: tuple[int, int],
    center: tuple[float, float],
    radius: float,
    palette: fx.SongPalette,
    *,
    alpha_scale: float = 1.0,
    show_rings: bool = True,
    perspective: bool = False,
) -> Image.Image:
    """Render a glowing geometric 4-arrow DDR/ITG diamond crest RGBA layer.

    Args:
        size: Output ``(width, height)`` in pixels.
        center: Crest center ``(cx, cy)`` in pixels.
        radius: Base radius of the crest emblem in pixels.
        palette: Active :class:`fx.SongPalette`.
        alpha_scale: Global opacity multiplier.
        show_rings: When True, draws delicate concentric orbital rings.
        perspective: When True, vertically squashes the emblem.

    Returns:
        RGBA image containing the bloomed crest overlay.
    """
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = center
    sy = _CREST_SQUASH if perspective else 1.0
    lw = max(1, int(round(radius * 0.022)))
    if show_rings:
        for rs, ba in _CREST_RINGS:
            rrx, rry = radius * rs, radius * rs * sy
            col = palette.primary if rs < 1.1 else palette.secondary
            draw.ellipse(
                (cx - rrx, cy - rry, cx + rrx, cy + rry),
                outline=(*col, max(1, int(round(ba * alpha_scale)))),
                width=lw,
            )
        t_in = radius * _CREST_RINGS[0][0] * 0.94
        t_out = radius * _CREST_RINGS[0][0] * 1.04
        ta = max(1, int(round(75 * alpha_scale)))
        for idx in range(_CREST_TICKS):
            ang = idx * (_TWO_PI / _CREST_TICKS)
            draw.line(
                [
                    (cx + math.cos(ang) * t_in, cy + math.sin(ang) * t_in * sy),
                    (cx + math.cos(ang) * t_out, cy + math.sin(ang) * t_out * sy),
                ],
                fill=(*palette.highlight, ta),
                width=lw,
            )
    d_out = radius * 0.92
    draw.polygon(
        [
            (cx, cy - d_out * sy),
            (cx + d_out, cy),
            (cx, cy + d_out * sy),
            (cx - d_out, cy),
        ],
        outline=(*palette.highlight, max(1, int(round(62 * alpha_scale)))),
        width=lw,
    )
    ca = max(1, int(round(165 * alpha_scale)))
    oa = max(1, int(round(220 * alpha_scale)))
    cols = (palette.primary, palette.secondary, palette.primary, palette.secondary)
    for idx, col in enumerate(cols):
        draw.polygon(
            _chevron_polygon(cx, cy, radius, idx * (math.pi * _HALF), sy),
            fill=(*col, ca),
            outline=(*palette.highlight, oa),
        )
    for rf, col, ba in (
        (_CREST_INNER, palette.primary, 125),
        (_CREST_CORE, palette.highlight, 235),
    ):
        dr = radius * rf
        draw.polygon(
            [(cx, cy - dr * sy), (cx + dr, cy), (cx, cy + dr * sy), (cx - dr, cy)],
            fill=(*col, max(1, int(round(ba * alpha_scale)))),
            outline=(*palette.highlight, oa) if rf == _CREST_INNER else None,
        )
    return fx.apply_bloom(
        layer, radius=radius * _CREST_BLOOM[0], intensity=_CREST_BLOOM[1]
    )


def draw_stage_floor_rays(
    size: tuple[int, int],
    palette: fx.SongPalette,
    *,
    horizon_y_frac: float = 0.58,
    alpha_scale: float = 1.0,
) -> Image.Image:
    """Render subtle perspective arcade stage rays receding to a horizon.

    Args:
        size: Output ``(width, height)`` in pixels.
        palette: Active :class:`fx.SongPalette`.
        horizon_y_frac: Normalized vertical position of the vanishing point.
        alpha_scale: Global opacity multiplier.

    Returns:
        RGBA image with vertically faded stage floor lines.
    """
    width, height = size
    hy, cx = height * horizon_y_frac, width * _HALF
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    la = max(1, int(round(_FLOOR_ALPHA * alpha_scale)))
    for idx in range(_FLOOR_RAYS):
        frac = (idx / max(1, _FLOOR_RAYS - 1)) * 2.0 - 1.0
        col = palette.primary if idx % 2 == 0 else palette.secondary
        draw.line(
            [(cx, hy), (cx + frac * width * _FLOOR_SPREAD * _HALF, height)],
            fill=(*col, la),
            width=1,
        )
    for ri in range(1, _FLOOR_RINGS + 1):
        t = (ri / float(_FLOOR_RINGS)) ** 1.75
        ry = hy + t * (height - hy)
        draw.line(
            [(0, ry), (width, ry)],
            fill=(*palette.primary, max(1, int(round(la * (0.45 + 0.55 * t))))),
            width=1,
        )
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    vp = np.clip((ys - horizon_y_frac) / max(0.05, 1.0 - horizon_y_frac), 0.0, 1.0)
    rgba = np.asarray(layer, dtype=np.float32).copy()
    v_fade = np.maximum(0.0, np.sin(vp * math.pi)) ** 0.85
    rgba[:, :, 3] *= (v_fade * np.clip(1.0 - 0.58 * xs * xs, 0.18, 1.0)).astype(
        np.float32
    )
    return Image.fromarray(np.clip(rgba, 0.0, _RGB_MAX).astype(np.uint8), mode="RGBA")


def draw_waveform_ribbon(
    size: tuple[int, int],
    envelope: np.ndarray,
    palette: fx.SongPalette,
    *,
    x0: float,
    x1: float,
    center_y: float,
    max_half_height: float,
    alpha_scale: float = 1.0,
) -> Image.Image:
    """Render a luminous mirrored gradient EQ/waveform ribbon with optical bloom.

    Args:
        size: Output ``(width, height)`` in pixels.
        envelope: 1D normalized amplitude envelope in ``[0, 1]``.
        palette: Active :class:`fx.SongPalette`.
        x0: Left horizontal start coordinate in pixels.
        x1: Right horizontal end coordinate in pixels.
        center_y: Vertical center axis of the ribbon in pixels.
        max_half_height: Maximum vertical half-height of the tallest bar.
        alpha_scale: Global opacity multiplier.

    Returns:
        RGBA image containing the bloomed waveform ribbon.
    """
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    nb = int(envelope.size)
    step = max(1.0, x1 - x0) / float(max(1, nb))
    hb = max(1.2, step * (1.0 - _WAVE_BAR_GAP)) * _HALF
    for idx in range(nb):
        t = idx / float(max(1, nb - 1))
        taper = math.sin(min(1.0, min(t, 1.0 - t) / _WAVE_EDGE_TAPER) * math.pi * _HALF)
        amp = float(envelope[idx]) * (0.28 + 0.72 * taper)
        hh = max(_WAVE_MIN_HALF_PX, amp * max_half_height)
        bx = x0 + (idx + _HALF) * step
        col = (
            fx.mix_rgb(palette.primary, palette.highlight, t * 2.0)
            if t < _HALF
            else fx.mix_rgb(palette.highlight, palette.secondary, (t - _HALF) * 2.0)
        )
        ba = max(1, int(round((115 + 115 * amp) * (0.25 + 0.75 * taper) * alpha_scale)))
        draw.rounded_rectangle(
            (bx - hb, center_y - hh, bx + hb, center_y + hh),
            radius=max(1.0, hb),
            fill=(*col, ba),
        )
    sh = max(1.0, max_half_height * 0.055)
    draw.rectangle(
        (x0, center_y - sh * _HALF, x1, center_y + sh * _HALF),
        fill=(*palette.highlight, max(1, int(round(_WAVE_SPINE_ALPHA * alpha_scale)))),
    )
    return fx.apply_bloom(
        layer,
        radius=max(1.5, float(size[0]) * _WAVE_BLOOM_SCALE),
        intensity=_WAVE_BLOOM_INT,
    )


def make_rounded_cover(cover: Image.Image, size: int, radius: int) -> Image.Image:
    """Create an anti-aliased rounded-corner RGBA square jacket thumbnail.

    Args:
        cover: Source RGB cover image.
        size: Output square side length in pixels.
        radius: Corner radius in pixels.

    Returns:
        RGBA thumbnail image with rounded alpha mask.
    """
    fitted = fx.cover_fit(cover, (size, size)).convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, size - 1, size - 1), radius=radius, fill=255
    )
    fitted.putalpha(mask)
    return fitted


def draw_floating_cover(
    canvas: Image.Image,
    cover: Image.Image,
    *,
    pos: tuple[int, int],
    size: int,
    radius: int,
    palette: fx.SongPalette,
    shadow_blur: float,
    rim_alpha: int,
) -> Image.Image:
    """Composite a rounded cover jacket with ambient shadow and glass rim.

    Args:
        canvas: Destination RGBA canvas image.
        cover: Source RGB cover image.
        pos: Top-left ``(x, y)`` placement coordinate.
        size: Square thumbnail side length in pixels.
        radius: Corner radius in pixels.
        palette: Active :class:`fx.SongPalette` for ambient colored shadow.
        shadow_blur: Blur radius for drop shadow and ambient glow.
        rim_alpha: Opacity (``0..255``) of the inner glass rim stroke.

    Returns:
        Updated RGBA canvas image with floating cover composited.
    """
    x0, y0 = pos
    x1, y1 = x0 + size, y0 + size
    sp = int(round(size * _SHADOW_SPREAD_FRAC))
    dy = int(round(size * _SHADOW_DY_FRAC))
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(
        (x0 - sp, y0 - sp, x1 + sp, y1 + sp),
        radius=radius + sp,
        fill=(*palette.primary, _SHADOW_GLOW_ALPHA),
    )
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        (x0, y0 + dy, x1, y1 + dy), radius=radius, fill=(0, 0, 0, _SHADOW_DARK_ALPHA)
    )
    out = Image.alpha_composite(
        canvas, glow.filter(ImageFilter.GaussianBlur(radius=shadow_blur * 1.15))
    )
    out = Image.alpha_composite(
        out, sh.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
    )
    rc = make_rounded_cover(cover, size, radius)
    cl = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    cl.paste(rc, (x0, y0), rc)
    ImageDraw.Draw(cl).rounded_rectangle(
        (x0, y0, x1 - 1, y1 - 1),
        radius=radius,
        outline=(255, 255, 255, rim_alpha),
        width=max(1, int(round(size / 96.0))),
    )
    return Image.alpha_composite(out, cl)


def _harmonic_fallback_envelope(seed_text: str, num_bars: int) -> np.ndarray:
    """Generate a smooth deterministic harmonic waveform envelope.

    Args:
        seed_text: Song identifier used for deterministic phase offsets.
        num_bars: Number of output bars.

    Returns:
        Normalized ``float32`` envelope array of shape ``(num_bars,)``.
    """
    rng = np.random.default_rng(fx.seed_int(seed_text))
    t = np.linspace(0.0, 1.0, num_bars, dtype=np.float32)
    pa, pb, pc = rng.uniform(0.0, _TWO_PI, size=3)
    arch = np.maximum(0.0, np.sin(math.pi * t)) ** 0.72
    wave = (
        0.52
        + 0.24 * np.sin(_TWO_PI * 3.0 * t + float(pa))
        + 0.16 * np.sin(_TWO_PI * 7.0 * t + float(pb))
        + 0.10 * np.cos(_TWO_PI * 13.0 * t + float(pc))
    )
    vals = np.clip(arch * np.clip(wave, 0.15, 1.0), 0.0, 1.0)
    peak = float(np.max(vals))
    if peak > 0.0:
        vals = vals / peak
    return np.clip(
        _WAVE_MIN_BAR + (1.0 - _WAVE_MIN_BAR) * vals, _WAVE_MIN_BAR, 1.0
    ).astype(np.float32)


def extract_waveform_envelope(
    audio_path: pathlib.Path | None,
    *,
    seed_text: str,
    num_bars: int = DEFAULT_WAVEFORM_BARS,
) -> np.ndarray:
    """Extract a normalized RMS waveform envelope from ``audio_path``.

    Reads a bounded set of evenly spaced short sequential slices so Vorbis
    ``.ogg`` tracks complete in ~35-50 ms while capturing full-song dynamics.

    Args:
        audio_path: Optional path to a readable audio file.
        seed_text: Deterministic seed string for fallback generation.
        num_bars: Number of bars in the returned envelope.

    Returns:
        ``float32`` array of shape ``(num_bars,)`` normalized to
        ``[_WAVE_MIN_BAR, 1.0]``.
    """
    bars = max(8, int(num_bars))
    if audio_path is None or not audio_path.is_file():
        return _harmonic_fallback_envelope(seed_text, bars)
    try:
        with sf.SoundFile(str(audio_path)) as handle:
            total_frames, sample_rate = len(handle), int(handle.samplerate)
            if total_frames < bars or sample_rate <= 0:
                return _harmonic_fallback_envelope(seed_text, bars)
            blocks = min(_WAVE_SEEK_BLOCKS, bars)
            block_len = min(
                max(64, total_frames // blocks),
                max(64, int(sample_rate * _WAVE_BLOCK_SEC)),
            )
            max_start = max(0, total_frames - block_len)
            chunks: list[np.ndarray] = []
            for idx in range(blocks):
                handle.seek(int(idx * max_start / max(1, blocks - 1)))
                data = handle.read(block_len, dtype="float32", always_2d=True)
                if data.size:
                    chunks.append(np.mean(data, axis=1))
    except (OSError, ValueError, sf.LibsndfileError, RuntimeError):
        return _harmonic_fallback_envelope(seed_text, bars)
    if not chunks:
        return _harmonic_fallback_envelope(seed_text, bars)
    mono = np.nan_to_num(
        np.concatenate(chunks), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    if mono.size < bars:
        return _harmonic_fallback_envelope(seed_text, bars)
    rms = np.sqrt(
        np.mean(mono[: (mono.size // bars) * bars].reshape(bars, -1) ** 2, axis=1)
        + _WAVE_RMS_EPS
    )
    if not bool(np.all(np.isfinite(rms))):
        return _harmonic_fallback_envelope(seed_text, bars)
    peak = float(np.percentile(rms, 98.0))
    if not math.isfinite(peak) or peak <= 1e-5:
        return _harmonic_fallback_envelope(seed_text, bars)
    norm = np.clip(rms / peak, 0.0, 1.0) ** _WAVE_POWER
    kernel = np.asarray(_WAVE_SMOOTH_KERNEL, dtype=np.float32)
    smoothed = np.convolve(
        np.pad(norm, kernel.size // 2, mode="edge"), kernel, mode="valid"
    )
    out = np.clip(
        _WAVE_MIN_BAR + (1.0 - _WAVE_MIN_BAR) * smoothed, _WAVE_MIN_BAR, 1.0
    ).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        return _harmonic_fallback_envelope(seed_text, bars)
    return out


__all__ = [
    "DEFAULT_WAVEFORM_BARS",
    "draw_floating_cover",
    "draw_four_arrow_crest",
    "draw_stage_floor_rays",
    "draw_waveform_ribbon",
    "extract_waveform_envelope",
    "make_rounded_cover",
]
