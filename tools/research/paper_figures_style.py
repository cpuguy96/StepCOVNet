"""Shared editorial scientific styling and geometry helpers for StepCOVNet figures.

Implements a restrained light-print palette anchored on crisp white surfaces,
warm slate typography, and three functional hue roles (Cyan-Teal perception/bus,
Cobalt-Indigo choreography/primary series, Emerald verified output/gains),
reserving Crimson strictly for failures, penalties, and 4th-beat rhythm arrows.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# Restrained Editorial Scientific palette (light-print, colorblind-conscious)
PALETTE: dict[str, str] = {
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "surface": "#F8FAFC",
    "surface_alt": "#F1F5F9",
    # Role 1: Perception & Shared Bus (Deep Cyan / Teal)
    "cyan": "#0369A1",
    "cyan_soft": "#F0F9FF",
    "cyan_border": "#BAE6FD",
    "sky": "#0284C7",
    "sky_soft": "#F0F9FF",
    "teal": "#0F766E",
    "teal_soft": "#F0FDFA",
    # Role 2: Choreography & Primary Series (Deep Cobalt / Indigo)
    "cobalt": "#1D4ED8",
    "cobalt_soft": "#EFF6FF",
    "indigo": "#4338CA",
    "indigo_soft": "#EEF2FF",
    "indigo_border": "#C7D2FE",
    # Role 3: Verified Output, Gains & Champion (Deep Emerald)
    "emerald": "#047857",
    "emerald_soft": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    # Strict semantic red: failures, penalties & 4th-beat rhythm arrows
    "crimson": "#E11D48",
    "coral": "#DC2626",
    "coral_soft": "#FEF2F2",
    # Secondary accent tokens retained strictly for 4-panel lanes & specific cues
    "vermilion": "#D95F02",
    "amber": "#B45309",
    "amber_soft": "#FFFBEB",
    "plum": "#7E22CE",
    "plum_soft": "#FAF5FF",
    "navy": "#1E293B",
    "mid_gray": "#94A3B8",
}

PANEL_COLORS: dict[int, str] = {
    0: "#1D4ED8",  # Left (cobalt)
    1: "#0F766E",  # Down (teal)
    2: "#D95F02",  # Up (vermilion)
    3: "#7E22CE",  # Right (plum)
}


def _pick_sans_font() -> list[str]:
    """Return preferred sans-serif font stack with full Unicode math/arrow coverage."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = [
        "Inter",
        "IBM Plex Sans",
        "DejaVu Sans",
        "Fira Sans",
        "Source Sans 3",
        "Liberation Sans",
        "Ubuntu",
    ]
    chosen = [name for name in preferred if name in available]
    return chosen or ["DejaVu Sans"]


def apply_pub_style() -> None:
    """Configure crisp editorial publication Matplotlib typography and axes."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _pick_sans_font(),
            "mathtext.fontset": "stix",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["ink"],
            "axes.titlepad": 9.0,
            "axes.labelsize": 8.9,
            "axes.labelcolor": PALETTE["slate"],
            "axes.labelpad": 6.0,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "legend.fontsize": 7.9,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": PALETTE["grid"],
            "legend.framealpha": 0.96,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.85,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.65,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(
    ax: plt.Axes,
    *,
    grid_axis: str = "y",
    left_spine: bool = True,
    bottom_spine: bool = True,
) -> None:
    """Apply uniform clean editorial styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left_spine)
    ax.spines["bottom"].set_visible(bottom_spine)
    ax.tick_params(length=3.0, width=0.75, color=PALETTE["border"])
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, alpha=0.85)
    else:
        ax.grid(False)


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = PALETTE["border"],
    linewidth: float = 0.9,
    rounding: float = 0.012,
    linestyle: str = "-",
    zorder: float = 2,
) -> mpatches.FancyBboxPatch:
    """Add a crisp rounded rectangle with zero padding drift."""
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow_glyph(
    ax: plt.Axes,
    cx: float,
    cy: float,
    direction: int,
    *,
    size: float = 0.032,
    facecolor: str | None = None,
    edgecolor: str = "#FFFFFF",
    linewidth: float = 0.65,
    zorder: int = 6,
    aspect: float = 1.0,
) -> None:
    """Draw a crisp geometric 4-panel DDR arrow polygon (0=L, 1=D, 2=U, 3=R)."""
    base = np.array(
        [
            [0.95, 0.0],
            [0.08, 0.85],
            [0.08, 0.34],
            [-0.90, 0.34],
            [-0.90, -0.34],
            [0.08, -0.34],
            [0.08, -0.85],
        ],
        dtype=np.float64,
    )
    angles = {0: np.pi, 1: -np.pi / 2.0, 2: np.pi / 2.0, 3: 0.0}
    theta = angles[int(direction) % 4]
    rot = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    pts = base @ rot.T
    pts[:, 0] = cx + pts[:, 0] * size * aspect
    pts[:, 1] = cy + pts[:, 1] * size
    patch = mpatches.Polygon(
        pts,
        closed=True,
        facecolor=facecolor or PANEL_COLORS[int(direction) % 4],
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)


def save_fig(
    fig: plt.Figure, out_dir: pathlib.Path, stem: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Save a figure as both vector PDF and 300-DPI PNG, then close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return pdf_path, png_path


__all__ = [
    "PALETTE",
    "PANEL_COLORS",
    "apply_pub_style",
    "draw_arrow_glyph",
    "draw_rounded_box",
    "save_fig",
    "style_axes",
]
