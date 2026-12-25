"""Editorial architectural and conceptual diagrams (F1 Domain Primer)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE
PANEL_COLORS = pfs.PANEL_COLORS


def _draw_mini_pad(
    ax: plt.Axes,
    cx: float,
    cy: float,
    scale: float,
    perm: tuple[int, int, int, int],
    caption: str,
) -> None:
    """Draw a compact 4-panel dance pad showing a Klein-4 symmetry transform."""
    coords = [(-1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1.0, 0.0)]
    pad_box = mpatches.FancyBboxPatch(
        (cx - 1.48 * scale, cy - 1.48 * scale),
        2.96 * scale,
        2.96 * scale,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["border"],
        linewidth=0.8,
        zorder=2,
    )
    ax.add_patch(pad_box)
    for slot_idx, (dx, dy) in enumerate(coords):
        px = cx + dx * scale * 0.92
        py = cy + dy * scale * 0.92
        orig_panel = perm[slot_idx]
        tile = mpatches.FancyBboxPatch(
            (px - 0.39 * scale, py - 0.39 * scale),
            0.78 * scale,
            0.78 * scale,
            boxstyle="round,pad=0.0,rounding_size=0.01",
            facecolor="#FFFFFF",
            edgecolor=PANEL_COLORS[orig_panel],
            linewidth=1.1,
            zorder=3,
        )
        ax.add_patch(tile)
        pfs.draw_arrow_glyph(
            ax,
            px,
            py,
            orig_panel,
            size=0.25 * scale,
            edgecolor="none",
            zorder=4,
            aspect=1.0,
        )
    ax.scatter([cx], [cy], s=9, color=PALETTE["border"], zorder=3)
    ax.text(
        cx,
        cy - 1.72 * scale,
        caption,
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["slate"],
    )


def build_f1_domain_primer(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F1: Visual primer on DDR/ITG 4-panel choreography, Klein-4, and grid."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.6, 4.35),
        gridspec_kw={"width_ratios": [1.05, 1.15, 1.05], "wspace": 0.14},
    )
    for ax in axes:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

    # ── Panel (a): 4-Panel Dance Pad & Klein-4 Symmetry Group V_4 ─────────
    ax0 = axes[0]
    ax0.text(
        0.02,
        0.98,
        "(a) Four-Panel Pad & Klein-4 Symmetry ($V_4$)",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax0.text(
        0.02,
        0.91,
        "Choreography is equivariant under 4 pad flips (256 row states).",
        ha="left",
        va="top",
        fontsize=7.4,
        color=PALETTE["muted"],
    )
    _draw_mini_pad(ax0, 0.27, 0.675, 0.102, (0, 1, 2, 3), r"$\mathrm{id}$ (original)")
    _draw_mini_pad(ax0, 0.73, 0.675, 0.102, (3, 1, 2, 0), r"$\mathrm{LR}$ (left-right)")
    _draw_mini_pad(ax0, 0.27, 0.245, 0.102, (0, 2, 1, 3), r"$\mathrm{DU}$ (down-up)")
    _draw_mini_pad(
        ax0, 0.73, 0.245, 0.102, (3, 2, 1, 0), r"$\mathrm{rot}_{180}$ (both)"
    )

    # ── Panel (b): 48-Slot Beat Grid & Note Vocabulary ────────────────────
    ax1 = axes[1]
    ax1.text(
        0.02,
        0.98,
        "(b) 48-Slot Beat Grid & Note Types",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax1.text(
        0.02,
        0.91,
        "1 beat = 48 sub-beat slots (unifies 4th, 8th, 16th & 12th/24th triplets).",
        ha="left",
        va="top",
        fontsize=7.4,
        color=PALETTE["muted"],
    )

    y_ruler = 0.67
    x_left, x_right = 0.05, 0.95
    ax1.plot([x_left, x_right], [y_ruler, y_ruler], color=PALETTE["ink"], lw=1.4)
    subdivs = [
        (0, "0\n4th", PALETTE["coral"], 0.085),
        (8, "8\n24th", PALETTE["plum"], 0.045),
        (12, "12\n16th", PALETTE["amber"], 0.062),
        (16, "16\n12th", PALETTE["plum"], 0.055),
        (24, "24\n8th", PALETTE["cobalt"], 0.075),
        (32, "32\n12th", PALETTE["plum"], 0.055),
        (36, "36\n16th", PALETTE["amber"], 0.062),
        (40, "40\n24th", PALETTE["plum"], 0.045),
        (48, "48\nnext", PALETTE["coral"], 0.085),
    ]
    for slot, lbl, col, tick_h in subdivs:
        xs = x_left + (slot / 48.0) * (x_right - x_left)
        ax1.plot([xs, xs], [y_ruler - 0.015, y_ruler + tick_h], color=col, lw=1.8)
        ax1.scatter([xs], [y_ruler + tick_h], s=26, color=col, zorder=5)
        ax1.text(
            xs,
            y_ruler - 0.032,
            lbl,
            ha="center",
            va="top",
            fontsize=6.6,
            color=col,
            fontweight="bold" if slot in (0, 24, 48) else "normal",
        )

    note_specs = [
        (0.04, 0.255, "Tap (1)", "Single foot press", "tap"),
        (0.52, 0.255, "Jump (1+1)", "Two feet together", "jump"),
        (0.04, 0.035, "Hold (2...3)", "Sustain & release", "hold"),
        (0.52, 0.035, "Roll (4...3)", "Rapidly re-tap span", "roll"),
    ]
    for nx, ny, ntitle, ndesc, kind in note_specs:
        box = mpatches.FancyBboxPatch(
            (nx, ny),
            0.44,
            0.18,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            facecolor=PALETTE["surface"],
            edgecolor=PALETTE["grid"],
            linewidth=0.85,
            zorder=2,
        )
        ax1.add_patch(box)
        gx, gy = nx + 0.085, ny + 0.09
        if kind == "tap":
            pfs.draw_arrow_glyph(ax1, gx, gy, 0, size=0.040, edgecolor="none")
        elif kind == "jump":
            pfs.draw_arrow_glyph(ax1, gx - 0.032, gy, 0, size=0.035, edgecolor="none")
            pfs.draw_arrow_glyph(ax1, gx + 0.032, gy, 3, size=0.035, edgecolor="none")
        elif kind == "hold":
            rect = mpatches.FancyBboxPatch(
                (gx - 0.025, gy - 0.025),
                0.11,
                0.050,
                boxstyle="round,pad=0.0,rounding_size=0.01",
                facecolor=PALETTE["teal_soft"],
                edgecolor=PALETTE["teal"],
                linewidth=1.1,
                zorder=3,
            )
            ax1.add_patch(rect)
            pfs.draw_arrow_glyph(ax1, gx - 0.025, gy, 1, size=0.036, edgecolor="none")
        else:
            rect = mpatches.FancyBboxPatch(
                (gx - 0.025, gy - 0.025),
                0.11,
                0.050,
                boxstyle="round,pad=0.0,rounding_size=0.01",
                facecolor=PALETTE["amber_soft"],
                edgecolor=PALETTE["amber"],
                linewidth=1.1,
                linestyle="--",
                zorder=3,
            )
            ax1.add_patch(rect)
            pfs.draw_arrow_glyph(
                ax1,
                gx - 0.025,
                gy,
                2,
                size=0.036,
                facecolor=PALETTE["amber"],
                edgecolor="none",
            )
        ax1.text(
            nx + 0.185,
            ny + 0.125,
            ntitle,
            ha="left",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax1.text(
            nx + 0.185,
            ny + 0.058,
            ndesc,
            ha="left",
            va="center",
            fontsize=6.9,
            color=PALETTE["muted"],
        )

    # ── Panel (c): Two-Foot Biomechanics & Ergonomic Concepts ─────────────
    ax2 = axes[2]
    ax2.text(
        0.02,
        0.98,
        "(c) Two-Foot Ergonomics & Musical Feel",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax2.text(
        0.02,
        0.91,
        "Playability requires smooth left/right foot alternation.",
        ha="left",
        va="top",
        fontsize=7.4,
        color=PALETTE["muted"],
    )

    ergo_rows = [
        (
            0.665,
            "Alternating Flow (Good)",
            "L->D->U->R alternates feet naturally (0 body twist).",
            PALETTE["teal"],
            PALETTE["teal_soft"],
            [(0, "tap"), (1, "tap"), (2, "tap"), (3, "tap")],
        ),
        (
            0.455,
            "Crossover / Candle",
            "Right foot crosses to Left via Down/Up (<=1.45x GT).",
            PALETTE["cobalt"],
            PALETTE["cobalt_soft"],
            [(3, "tap"), (1, "tap"), (0, "tap"), (2, "tap")],
        ),
        (
            0.245,
            "Doublestep (Penalized)",
            "Same foot forced twice while other foot holds Left.",
            PALETTE["coral"],
            PALETTE["coral_soft"],
            [(0, "hold"), (1, "dbl"), (2, "dbl")],
        ),
        (
            0.035,
            "Gallop Landing vs. Stream",
            "Fast pickup into Jump (10.1% GT) vs. interior (1.7%).",
            PALETTE["amber"],
            PALETTE["amber_soft"],
            [(0, "tap"), (1, "tap"), (2, "jump")],
        ),
    ]
    for ry, title, desc, accent, fill, steps in ergo_rows:
        card = mpatches.FancyBboxPatch(
            (0.02, ry),
            0.96,
            0.175,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            facecolor=fill,
            edgecolor=accent,
            linewidth=0.85,
            zorder=2,
        )
        ax2.add_patch(card)
        ax2.text(
            0.05,
            ry + 0.132,
            title,
            ha="left",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=accent,
            zorder=4,
        )
        ax2.text(
            0.05,
            ry + 0.056,
            desc,
            ha="left",
            va="center",
            fontsize=6.8,
            color=PALETTE["slate"],
            zorder=4,
        )
        for si, (panel_dir, mode) in enumerate(steps):
            sx = 0.70 + si * 0.072
            sy = ry + 0.132
            if mode == "jump":
                pfs.draw_arrow_glyph(
                    ax2, sx - 0.012, sy, 0, size=0.022, edgecolor="none"
                )
                pfs.draw_arrow_glyph(
                    ax2, sx + 0.016, sy, 3, size=0.022, edgecolor="none"
                )
            elif mode == "hold":
                pfs.draw_arrow_glyph(
                    ax2, sx, sy, panel_dir, size=0.024, edgecolor="none"
                )
                ax2.plot(
                    [sx + 0.024, sx + 0.18],
                    [sy - 0.028, sy - 0.028],
                    color=PALETTE["cobalt"],
                    lw=1.6,
                    ls=":",
                )
            elif mode == "dbl":
                pfs.draw_arrow_glyph(
                    ax2,
                    sx,
                    sy,
                    panel_dir,
                    size=0.024,
                    facecolor=PALETTE["coral"],
                    edgecolor="none",
                )
            else:
                pfs.draw_arrow_glyph(
                    ax2, sx, sy, panel_dir, size=0.024, edgecolor="none"
                )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    return pfs.save_fig(fig, out_dir, "F1_domain_primer")


__all__ = ["build_f1_domain_primer"]
