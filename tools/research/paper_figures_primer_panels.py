"""Beat-grid & ergonomics panel builders for F1 Domain Primer."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def draw_panel_b(ax: plt.Axes, x_aspect: float) -> None:
    """Render Panel (b): Two-sided 48-slot beat ruler (binary + ternary) & 4 note types."""
    ax.text(
        0.02,
        0.985,
        "(b) 48-Slot Beat Grid & Note Vocabulary",
        ha="left",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.02,
        0.922,
        "lcm(16, 12) = 48 slots/beat (99.997% oracle ±20 ms timing).",
        ha="left",
        va="top",
        fontsize=7.5,
        color=PALETTE["muted"],
    )

    pfs.draw_rounded_box(
        ax,
        0.02,
        0.485,
        0.96,
        0.382,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["border"],
        linewidth=0.85,
        rounding=0.016,
        zorder=1,
    )
    y_ruler, x_l, x_r = 0.662, 0.075, 0.925
    ax.plot([x_l, x_r], [y_ruler, y_ruler], color=PALETTE["ink"], lw=1.6, zorder=3)
    ax.text(
        0.045,
        0.842,
        "BINARY (4th · 8th · 16th · 32nd)",
        ha="left",
        va="top",
        fontsize=6.3,
        fontweight="bold",
        color=PALETTE["cyan"],
    )
    ax.text(
        0.045,
        0.506,
        "TERNARY TRIPLETS (12th · 24th)",
        ha="left",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=PALETTE["indigo"],
    )

    binary_ticks = [
        (0, "0\n4th", PALETTE["crimson"], 0.088, True),
        (6, "6", PALETTE["muted"], 0.038, False),
        (12, "12\n16th", PALETTE["emerald"], 0.066, False),
        (18, "18", PALETTE["muted"], 0.038, False),
        (24, "24\n8th", PALETTE["cobalt"], 0.080, True),
        (30, "30", PALETTE["muted"], 0.038, False),
        (36, "36\n16th", PALETTE["emerald"], 0.066, False),
        (42, "42", PALETTE["muted"], 0.038, False),
        (48, "48\nnext", PALETTE["crimson"], 0.088, True),
    ]
    for slot, lbl, col, th, bold in binary_ticks:
        xs = x_l + (slot / 48.0) * (x_r - x_l)
        ax.plot(
            [xs, xs],
            [y_ruler, y_ruler + th],
            color=col,
            lw=1.5 if th > 0.05 else 1.0,
            zorder=4,
        )
        ax.scatter([xs], [y_ruler + th], s=22 if th > 0.05 else 11, color=col, zorder=5)
        ax.text(
            xs,
            y_ruler + th + 0.015,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.4 if th > 0.05 else 5.8,
            color=col,
            fontweight="bold" if bold else "normal",
            linespacing=1.05,
        )

    triplet_ticks = [
        (8, "8\n24th", PALETTE["indigo"], 0.056),
        (16, "16\n12th", PALETTE["indigo"], 0.072),
        (32, "32\n12th", PALETTE["indigo"], 0.072),
        (40, "40\n24th", PALETTE["indigo"], 0.056),
    ]
    for slot, lbl, col, th in triplet_ticks:
        xs = x_l + (slot / 48.0) * (x_r - x_l)
        ax.plot([xs, xs], [y_ruler, y_ruler - th], color=col, lw=1.4, zorder=4)
        ax.scatter([xs], [y_ruler - th], s=18, color=col, zorder=5)
        ax.text(
            xs,
            y_ruler - th - 0.014,
            lbl,
            ha="center",
            va="top",
            fontsize=6.3,
            color=col,
            linespacing=1.05,
        )

    note_specs = [
        (0.02, 0.242, "Tap (1)", "Single foot press", "tap"),
        (0.51, 0.242, "Jump (1+1)", "Two feet together", "jump"),
        (0.02, 0.024, "Hold (2···3)", "Sustain & release", "hold"),
        (0.51, 0.024, "Roll (4···3)", "Rapid re-tap span", "roll"),
    ]
    for nx, ny, ntitle, ndesc, kind in note_specs:
        pfs.draw_rounded_box(
            ax,
            nx,
            ny,
            0.47,
            0.188,
            facecolor="#FFFFFF",
            edgecolor=PALETTE["border"],
            linewidth=0.85,
            rounding=0.015,
            zorder=2,
        )
        pfs.draw_rounded_box(
            ax,
            nx + 0.018,
            ny + 0.022,
            0.165,
            0.144,
            facecolor=PALETTE["surface"],
            edgecolor=PALETTE["grid"],
            linewidth=0.65,
            rounding=0.010,
            zorder=3,
        )
        gx, gy = nx + 0.100, ny + 0.094
        if kind == "tap":
            pfs.draw_arrow_glyph(
                ax,
                gx,
                gy,
                0,
                size=0.036,
                facecolor=PALETTE["crimson"],
                edgecolor="none",
                aspect=x_aspect,
            )
        elif kind == "jump":
            ax.plot(
                [gx - 0.036, gx + 0.036],
                [gy, gy],
                color=PALETTE["indigo"],
                lw=1.8,
                alpha=0.55,
                zorder=4,
            )
            for dx, d_idx in ((-0.036, 0), (0.036, 3)):
                pfs.draw_arrow_glyph(
                    ax,
                    gx + dx,
                    gy,
                    d_idx,
                    size=0.031,
                    facecolor=PALETTE["indigo"],
                    edgecolor="none",
                    aspect=x_aspect,
                )
        elif kind == "hold":
            pfs.draw_rounded_box(
                ax,
                gx - 0.036,
                gy - 0.025,
                0.092,
                0.050,
                facecolor=PALETTE["emerald_soft"],
                edgecolor=PALETTE["emerald"],
                linewidth=1.1,
                rounding=0.008,
                zorder=4,
            )
            ax.plot(
                [gx + 0.056, gx + 0.056],
                [gy - 0.029, gy + 0.029],
                color=PALETTE["emerald"],
                lw=2.0,
                zorder=5,
            )
            pfs.draw_arrow_glyph(
                ax,
                gx - 0.036,
                gy,
                1,
                size=0.029,
                facecolor=PALETTE["emerald"],
                edgecolor="#FFFFFF",
                linewidth=0.5,
                aspect=x_aspect,
            )
        else:
            pfs.draw_rounded_box(
                ax,
                gx - 0.036,
                gy - 0.025,
                0.092,
                0.050,
                facecolor=PALETTE["cyan_soft"],
                edgecolor=PALETTE["cyan"],
                linewidth=1.1,
                linestyle="--",
                rounding=0.008,
                zorder=4,
            )
            for rx_off in (0.004, 0.028):
                ax.plot(
                    [gx + rx_off - 0.007, gx + rx_off + 0.007],
                    [gy - 0.017, gy + 0.017],
                    color=PALETTE["cyan"],
                    lw=1.0,
                    zorder=5,
                )
            pfs.draw_arrow_glyph(
                ax,
                gx - 0.036,
                gy,
                2,
                size=0.029,
                facecolor=PALETTE["cyan"],
                edgecolor="#FFFFFF",
                linewidth=0.5,
                aspect=x_aspect,
            )

        ax.text(
            nx + 0.205,
            ny + 0.124,
            ntitle,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=4,
        )
        ax.text(
            nx + 0.205,
            ny + 0.058,
            ndesc,
            ha="left",
            va="center",
            fontsize=7.0,
            color=PALETTE["muted"],
            zorder=4,
        )


def _draw_foot_badge(
    ax: plt.Axes, x: float, y: float, foot: str, *, alert: bool = False
) -> None:
    """Draw a compact L / R foot assignment pill under an ergonomic step arrow."""
    bg = PALETTE["coral_soft"] if alert else PALETTE["surface_alt"]
    fg = PALETTE["crimson"] if alert else PALETTE["slate"]
    ec = PALETTE["crimson"] if alert else PALETTE["border"]
    ax.text(
        x,
        y,
        foot,
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=fg,
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": bg,
            "edgecolor": ec,
            "linewidth": 0.65,
        },
        zorder=6,
    )


def draw_panel_c(ax: plt.Axes, x_aspect: float) -> None:
    """Render Panel (c): Two-foot ergonomics with neutral cards and explicit L/R badges."""
    ax.text(
        0.02,
        0.985,
        "(c) Two-Foot Ergonomics & Musical Feel",
        ha="left",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.02,
        0.922,
        "Playability hinges on natural left (L) / right (R) alternation.",
        ha="left",
        va="top",
        fontsize=7.5,
        color=PALETTE["muted"],
    )

    ergo_rows = [
        (
            0.672,
            "Alternating Flow (Good)",
            "L → D → U → R alternates cleanly (0 twist).",
            PALETTE["emerald"],
            "flow",
        ),
        (
            0.456,
            "Crossover / Candle",
            "Foot crosses center via D/U (≤ 1.45× GT).",
            PALETTE["indigo"],
            "cross",
        ),
        (
            0.240,
            "Doublestep (Penalized)",
            "Same foot repeats while L holds Left.",
            PALETTE["crimson"],
            "dbl",
        ),
        (
            0.024,
            "Gallop Landing vs. Stream",
            "Fast pickup → Jump (10.1% vs. 1.7% stream).",
            PALETTE["cyan"],
            "gallop",
        ),
    ]
    for ry, title, desc, accent, mode in ergo_rows:
        pfs.draw_rounded_box(
            ax,
            0.02,
            ry,
            0.96,
            0.188,
            facecolor="#FFFFFF",
            edgecolor=PALETTE["border"],
            linewidth=0.85,
            rounding=0.015,
            zorder=2,
        )
        pfs.draw_rounded_box(
            ax,
            0.02,
            ry + 0.008,
            0.013,
            0.172,
            facecolor=accent,
            edgecolor="none",
            rounding=0.004,
            zorder=3,
        )
        ax.text(
            0.052,
            ry + 0.136,
            title,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=accent,
            zorder=4,
        )
        ax.text(
            0.052,
            ry + 0.056,
            desc,
            ha="left",
            va="center",
            fontsize=6.9,
            color=PALETTE["slate"],
            zorder=4,
        )
        pfs.draw_rounded_box(
            ax,
            0.652,
            ry + 0.018,
            0.312,
            0.152,
            facecolor=PALETTE["surface"],
            edgecolor=PALETTE["grid"],
            linewidth=0.65,
            rounding=0.010,
            zorder=3,
        )
        y_arr, y_ft = ry + 0.118, ry + 0.048
        if mode == "flow":
            xs = [0.694, 0.770, 0.846, 0.922]
            for xi, (d, ft) in zip(
                xs, [(0, "L"), (1, "R"), (2, "L"), (3, "R")], strict=True
            ):
                pfs.draw_arrow_glyph(
                    ax, xi, y_arr, d, size=0.024, edgecolor="none", aspect=x_aspect
                )
                _draw_foot_badge(ax, xi, y_ft, ft)
        elif mode == "cross":
            xs = [0.694, 0.770, 0.846, 0.922]
            for xi, (d, ft) in zip(
                xs, [(3, "R"), (1, "L"), (0, "R"), (2, "L")], strict=True
            ):
                pfs.draw_arrow_glyph(
                    ax, xi, y_arr, d, size=0.024, edgecolor="none", aspect=x_aspect
                )
                _draw_foot_badge(ax, xi, y_ft, ft)
            ax.annotate(
                "",
                xy=(xs[2], y_arr + 0.024),
                xytext=(xs[0], y_arr + 0.024),
                arrowprops={
                    "arrowstyle": "->",
                    "connectionstyle": "arc3,rad=-0.28",
                    "color": PALETTE["indigo"],
                    "lw": 0.95,
                },
                zorder=7,
            )
        elif mode == "dbl":
            xs = [0.702, 0.816, 0.912]
            pfs.draw_rounded_box(
                ax,
                xs[0] - 0.015,
                y_arr - 0.018,
                0.222,
                0.036,
                facecolor=PALETTE["emerald_soft"],
                edgecolor=PALETTE["emerald"],
                linewidth=0.85,
                rounding=0.007,
                zorder=4,
            )
            pfs.draw_arrow_glyph(
                ax,
                xs[0],
                y_arr,
                0,
                size=0.024,
                facecolor=PALETTE["emerald"],
                edgecolor="#FFFFFF",
                linewidth=0.45,
                aspect=x_aspect,
            )
            _draw_foot_badge(ax, xs[0], y_ft, "L")
            for xi, d in ((xs[1], 1), (xs[2], 2)):
                pfs.draw_arrow_glyph(
                    ax,
                    xi,
                    y_arr,
                    d,
                    size=0.024,
                    facecolor=PALETTE["crimson"],
                    edgecolor="#FFFFFF",
                    linewidth=0.45,
                    aspect=x_aspect,
                )
                _draw_foot_badge(ax, xi, y_ft, "R", alert=True)
            ax.annotate(
                "",
                xy=(xs[2] - 0.020, y_ft),
                xytext=(xs[1] + 0.020, y_ft),
                arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 0.9},
                zorder=7,
            )
        else:
            xs = [0.696, 0.754, 0.884]
            pfs.draw_arrow_glyph(
                ax, xs[0], y_arr, 0, size=0.024, edgecolor="none", aspect=x_aspect
            )
            _draw_foot_badge(ax, xs[0], y_ft, "L")
            pfs.draw_arrow_glyph(
                ax, xs[1], y_arr, 1, size=0.024, edgecolor="none", aspect=x_aspect
            )
            _draw_foot_badge(ax, xs[1], y_ft, "R")
            ax.plot(
                [xs[0], xs[1]],
                [y_arr + 0.032, y_arr + 0.032],
                color=PALETTE["cyan"],
                lw=1.0,
                zorder=6,
            )
            ax.plot(
                [xs[2] - 0.026, xs[2] + 0.026],
                [y_arr, y_arr],
                color=PALETTE["indigo"],
                lw=1.4,
                alpha=0.55,
                zorder=4,
            )
            pfs.draw_arrow_glyph(
                ax,
                xs[2] - 0.026,
                y_arr,
                0,
                size=0.022,
                facecolor=PALETTE["indigo"],
                edgecolor="none",
                aspect=x_aspect,
            )
            pfs.draw_arrow_glyph(
                ax,
                xs[2] + 0.026,
                y_arr,
                3,
                size=0.022,
                facecolor=PALETTE["indigo"],
                edgecolor="none",
                aspect=x_aspect,
            )
            _draw_foot_badge(ax, xs[2], y_ft, "L+R")


__all__ = ["draw_panel_b", "draw_panel_c"]
