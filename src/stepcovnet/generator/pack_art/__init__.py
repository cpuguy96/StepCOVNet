"""Local auto-rendering of StepMania banner and background artwork."""

from __future__ import annotations

from stepcovnet.generator.pack_art import effects, motifs, render, text
from stepcovnet.generator.pack_art.render import (
    BACKGROUND_FILENAME,
    BACKGROUND_SIZE,
    BANNER_FILENAME,
    BANNER_SIZE,
    JACKET_FILENAME,
    JACKET_SIZE,
    PackArtResult,
    ensure_pack_art,
    render_background,
    render_banner,
    render_jacket,
)

_wrap_text = render._wrap_text

__all__ = [
    "BACKGROUND_FILENAME",
    "BACKGROUND_SIZE",
    "BANNER_FILENAME",
    "BANNER_SIZE",
    "JACKET_FILENAME",
    "JACKET_SIZE",
    "PackArtResult",
    "effects",
    "ensure_pack_art",
    "motifs",
    "render",
    "render_background",
    "render_banner",
    "render_jacket",
    "text",
]
