"""Editorial conceptual domain primer figure (F1)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from tools.research import paper_figures_primer_panels as pfpp
from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE
PANEL_COLORS = pfs.PANEL_COLORS

# Normalized 4-panel pad coordinates in (dx, dy): 0=L, 1=D, 2=U, 3=R
_PAD_COORDS: tuple[tuple[float, float], ...] = (
    (-1.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (1.0, 0.0),
)


def _draw_mini_pad(
    ax: plt.Axes,
    cx: float,
    cy: float,
    scale: float,
    perm: tuple[int, int, int, int],
    caption: str,
    *,
    sym_mode: str,
    x_aspect: float,
) -> None:
    """Draw a 4-panel dance pad showing V_4 transform, symmetry axis, and 1→2→3→4 trace."""
    rx, ry = scale * x_aspect, scale
    pfs.draw_rounded_box(
        ax,
        cx - 1.56 * rx,
        cy - 1.54 * ry,
        3.12 * rx,
        3.08 * ry,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["border"],
        linewidth=0.9,
        rounding=0.016,
        zorder=2,
    )

    if sym_mode == "lr":
        ax.plot(
            [cx, cx],
            [cy - 1.44 * ry, cy + 1.44 * ry],
            color=PALETTE["cyan"],
            lw=1.1,
            ls="--",
            alpha=0.75,
            zorder=2.5,
        )
        ax.annotate(
            "",
            xy=(cx + 0.52 * rx, cy + 1.38 * ry),
            xytext=(cx - 0.52 * rx, cy + 1.38 * ry),
            arrowprops={
                "arrowstyle": "<->",
                "color": PALETTE["cyan"],
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=5,
        )
    elif sym_mode == "du":
        ax.plot(
            [cx - 1.44 * rx, cx + 1.44 * rx],
            [cy, cy],
            color=PALETTE["indigo"],
            lw=1.1,
            ls="--",
            alpha=0.75,
            zorder=2.5,
        )
        ax.annotate(
            "",
            xy=(cx + 1.36 * rx, cy + 0.52 * ry),
            xytext=(cx + 1.36 * rx, cy - 0.52 * ry),
            arrowprops={
                "arrowstyle": "<->",
                "color": PALETTE["indigo"],
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=5,
        )
    elif sym_mode == "rot180":
        ax.add_patch(
            mpatches.Arc(
                (cx, cy),
                width=0.96 * rx,
                height=0.96 * ry,
                angle=0.0,
                theta1=25.0,
                theta2=205.0,
                color=PALETTE["emerald"],
                lw=1.1,
                ls="--",
                zorder=2.5,
            )
        )
        ax.text(
            cx,
            cy,
            "180°",
            ha="center",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            color=PALETTE["emerald"],
            bbox={
                "boxstyle": "round,pad=0.10",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.92,
            },
            zorder=6,
        )
    else:
        ax.scatter([cx], [cy], s=10, color=PALETTE["border"], zorder=3)

    step_pos: dict[int, tuple[float, float]] = {}
    for slot_idx, (dx, dy) in enumerate(_PAD_COORDS):
        px, py = cx + dx * rx * 0.87, cy + dy * ry * 0.87
        orig_panel = perm[slot_idx]
        step_pos[orig_panel] = (px, py)
        pfs.draw_rounded_box(
            ax,
            px - 0.42 * rx,
            py - 0.42 * ry,
            0.84 * rx,
            0.84 * ry,
            facecolor=PALETTE["surface"],
            edgecolor=PANEL_COLORS[orig_panel],
            linewidth=1.15,
            rounding=0.010,
            zorder=3,
        )
        pfs.draw_arrow_glyph(
            ax,
            px,
            py,
            orig_panel,
            size=0.26 * ry,
            edgecolor="none",
            zorder=4,
            aspect=x_aspect,
        )
        ax.text(
            px + 0.34 * rx,
            py + 0.34 * ry,
            str(orig_panel + 1),
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
            color="#FFFFFF",
            bbox={
                "boxstyle": "circle,pad=0.14",
                "facecolor": PALETTE["ink"],
                "edgecolor": "#FFFFFF",
                "linewidth": 0.55,
            },
            zorder=7,
        )

    for s_idx in range(3):
        ax.add_patch(
            mpatches.FancyArrowPatch(
                step_pos[s_idx],
                step_pos[s_idx + 1],
                arrowstyle="-|>",
                mutation_scale=8.0,
                color=PALETTE["indigo"],
                linewidth=1.15,
                alpha=0.72,
                shrinkA=10.5,
                shrinkB=10.5,
                zorder=5,
            )
        )

    ax.text(
        cx,
        cy - 1.70 * ry,
        caption,
        ha="center",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )


def _draw_panel_a(ax: plt.Axes, x_aspect: float) -> None:
    """Render Panel (a): 4-panel pad, Klein-4 symmetries, and tracked 1→2→3→4 trace."""
    ax.text(
        0.02,
        0.985,
        "(a) Four-Panel Pad & Klein-4 Symmetry ($V_4$)",
        ha="left",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.02,
        0.922,
        "4 symmetries preserve footwork & audio (4⁴ = 256 action states).",
        ha="left",
        va="top",
        fontsize=7.5,
        color=PALETTE["muted"],
    )
    _draw_mini_pad(
        ax,
        0.265,
        0.675,
        0.105,
        (0, 1, 2, 3),
        r"$\mathrm{id}$ (original)",
        sym_mode="id",
        x_aspect=x_aspect,
    )
    _draw_mini_pad(
        ax,
        0.745,
        0.675,
        0.105,
        (3, 1, 2, 0),
        r"$\mathrm{LR}$ (left–right flip)",
        sym_mode="lr",
        x_aspect=x_aspect,
    )
    _draw_mini_pad(
        ax,
        0.265,
        0.275,
        0.105,
        (0, 2, 1, 3),
        r"$\mathrm{DU}$ (down–up flip)",
        sym_mode="du",
        x_aspect=x_aspect,
    )
    _draw_mini_pad(
        ax,
        0.745,
        0.275,
        0.105,
        (3, 2, 1, 0),
        r"$\mathrm{rot}_{180}$ (both)",
        sym_mode="rot180",
        x_aspect=x_aspect,
    )
    ax.text(
        0.50,
        0.028,
        "Numbered trace 1→2→3→4 stays biomechanically identical under every g ∈ V₄",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=PALETTE["slate"],
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": PALETTE["surface"],
            "edgecolor": PALETTE["grid"],
            "linewidth": 0.7,
        },
    )


def render_f1_domain_primer() -> plt.Figure:
    """Render F1: Visual primer on DDR/ITG 4-panel choreography, Klein-4, and grid."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.0, 4.95),
        gridspec_kw={"width_ratios": [1.04, 1.14, 1.06], "wspace": 0.11},
    )
    ratios = [1.04, 1.14, 1.06]
    total_r, fig_w, fig_h = sum(ratios), 13.0 * 0.98, 4.95 * 0.96
    for ax, r in zip(axes, ratios, strict=True):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        x_aspect = fig_h / (fig_w * (r / total_r) * 0.94)
        if ax is axes[0]:
            _draw_panel_a(ax, x_aspect)
        elif ax is axes[1]:
            pfpp.draw_panel_b(ax, x_aspect)
        else:
            pfpp.draw_panel_c(ax, x_aspect)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    return fig


def build_f1_domain_primer(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F1: Visual primer on DDR/ITG 4-panel choreography."""
    fig = render_f1_domain_primer()
    return pfs.save_fig(fig, out_dir, "F1_domain_primer")


__all__ = ["build_f1_domain_primer", "render_f1_domain_primer"]
