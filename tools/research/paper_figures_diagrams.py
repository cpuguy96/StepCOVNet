"""End-to-end system pipeline diagram figure (F2).

Editorial light-print two-tier architecture diagram with three functional hue
roles (Cyan-Teal Tier-1 perception & bus, Indigo Tier-2 choreography flow,
Emerald Stage-B verified output & Champion bridge; Crimson strictly on 4th-beat
dance arrows), zero-crossing 2×2 Tier-2 routing, outer raw-audio bypass, inline
vector schematics in every stage card, and explicit Champion → Distilled → Fast
preset lineage.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from tools.research import paper_figures_diagrams_schematics as pfds
from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def _draw_stage_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    step_num: str,
    title: str,
    accent: str,
    badge: str,
) -> tuple[float, float, float, float]:
    """Draw a neutral white stage card with semantic left bar and header; return body bbox."""
    pfs.draw_rounded_box(
        ax,
        x,
        y,
        w,
        h,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["border"],
        linewidth=0.95,
        rounding=0.012,
        zorder=2,
    )
    pfs.draw_rounded_box(
        ax,
        x,
        y + 0.005,
        0.0055,
        h - 0.010,
        facecolor=accent,
        edgecolor="none",
        rounding=0.003,
        zorder=3,
    )
    tx, hy = x + 0.012, y + h - 0.015
    ax.text(
        tx,
        hy,
        f"{step_num} {title}",
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=4,
    )
    ax.text(
        x + w - 0.010,
        hy,
        badge,
        ha="right",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color=accent,
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": PALETTE["surface"],
            "edgecolor": accent,
            "linewidth": 0.65,
        },
        zorder=4,
    )
    ax.plot(
        [x + 0.012, x + w - 0.010],
        [y + h - 0.043, y + h - 0.043],
        color=PALETTE["grid"],
        lw=0.7,
        zorder=3,
    )
    return (x + 0.012, y + 0.010, w - 0.022, h - 0.060)


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str,
    lw: float = 1.45,
    ls: str = "-",
) -> None:
    """Draw a clean straight vector connector arrow."""
    ax.add_patch(
        mpatches.FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=5.0,head_width=2.8",
            linewidth=lw,
            linestyle=ls,
            color=color,
            zorder=6,
        )
    )


def _draw_edge_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str,
    fontsize: float = 6.5,
    rotation: float = 0.0,
) -> None:
    """Draw a crisp white-backed data-contract pill on a connector edge."""
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        rotation=rotation,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        linespacing=1.08,
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "#FFFFFF",
            "edgecolor": color,
            "linewidth": 0.65,
        },
        zorder=8,
    )


def _draw_preset_lineage_footer(ax: plt.Axes) -> None:
    """Render the bottom Champion → Distilled (Stage 1 & 2B) → Fast lineage strip."""
    y_foot, h_foot = 0.014, 0.080
    pfs.draw_rounded_box(
        ax,
        0.030,
        y_foot,
        0.415,
        h_foot,
        facecolor=PALETTE["emerald_soft"],
        edgecolor=PALETTE["emerald_border"],
        linewidth=0.95,
        rounding=0.012,
        zorder=2,
    )
    ax.text(
        0.044,
        y_foot + h_foot - 0.014,
        "CHAMPION PRESET  ·  18 choreography models",
        ha="left",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["emerald"],
        zorder=4,
    )
    ax.text(
        0.044,
        y_foot + 0.015,
        "8 Stage 1 + 1 Stage 2A + 8 Stage 2B + GRU MetaStacker  ·  Best-of-8  ·  14.1 s/song",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color=PALETTE["slate"],
        zorder=4,
    )

    pfs.draw_rounded_box(
        ax,
        0.560,
        y_foot,
        0.382,
        h_foot,
        facecolor=PALETTE["cyan_soft"],
        edgecolor=PALETTE["cyan_border"],
        linewidth=0.95,
        rounding=0.012,
        zorder=2,
    )
    ax.text(
        0.574,
        y_foot + h_foot - 0.014,
        "FAST PRESET  ·  3 choreography models",
        ha="left",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["cyan"],
        zorder=4,
    )
    ax.text(
        0.574,
        y_foot + 0.015,
        "Shared KD Stage 1 & 2B + solo Stage 2A  ·  N = 1 single take  ·  ~2.0 s/song",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color=PALETTE["slate"],
        zorder=4,
    )
    _draw_arrow(
        ax,
        0.447,
        y_foot + h_foot * 0.50,
        0.558,
        y_foot + h_foot * 0.50,
        color=PALETTE["emerald"],
        lw=1.6,
    )
    _draw_edge_pill(
        ax,
        0.502,
        y_foot + h_foot * 0.50,
        "Distilled\n(Stage 1 & 2B)",
        color=PALETTE["emerald"],
        fontsize=6.2,
    )


def render_f2_pipeline() -> plt.Figure:
    """Render F2: End-to-end StepCOVNet raw-audio architecture (live champion + fast)."""
    fig_w, fig_h = 11.6, 7.15
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    x_aspect = fig_h / fig_w

    ax.text(
        0.012,
        0.980,
        "StepCOVNet End-to-End Raw-Audio Choreography Pipeline",
        ha="left",
        va="center",
        fontsize=11.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.988,
        0.980,
        "Zero manual beat grids  ·  Single acoustic pass  ·  5 monotonic difficulties",
        ha="right",
        va="center",
        fontsize=8.0,
        color=PALETTE["muted"],
    )

    # Tier 1 lane
    pfs.draw_rounded_box(
        ax,
        0.030,
        0.700,
        0.912,
        0.246,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["cyan_border"],
        linewidth=0.95,
        rounding=0.015,
        zorder=0,
    )
    ax.text(
        0.044,
        0.929,
        "TIER 1 · PERCEPTION & BEAT SYNCHRONIZATION (RUN ONCE PER SONG)",
        ha="left",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["cyan"],
    )
    y_t, h_t = 0.714, 0.198
    b1 = _draw_stage_card(
        ax,
        0.044,
        y_t,
        0.228,
        h_t,
        step_num="1",
        title="Raw Audio Input",
        badge="No .sm grid",
        accent=PALETTE["cyan"],
    )
    b2 = _draw_stage_card(
        ax,
        0.332,
        y_t,
        0.284,
        h_t,
        step_num="2",
        title="Beat This! + Lattice Sync",
        badge="Beat F1 92.5%",
        accent=PALETTE["cyan"],
    )
    b3 = _draw_stage_card(
        ax,
        0.676,
        y_t,
        0.254,
        h_t,
        step_num="3",
        title="Feature Stack",
        badge="48 frames/beat",
        accent=PALETTE["cyan"],
    )
    pfds.draw_tier1_schematics(ax, b1, b2, b3)

    ym_t = y_t + h_t * 0.50
    _draw_arrow(ax, 0.273, ym_t, 0.330, ym_t, color=PALETTE["cyan"])
    _draw_edge_pill(
        ax, 0.301, ym_t + 0.026, "Audio", color=PALETTE["cyan"], fontsize=6.2
    )
    _draw_arrow(ax, 0.617, ym_t, 0.674, ym_t, color=PALETTE["cyan"])
    _draw_edge_pill(
        ax, 0.645, ym_t + 0.026, "Audio +\nBeats", color=PALETTE["cyan"], fontsize=6.0
    )

    # Tier 2 lane (zero-crossing 2×2; bus routed below Tier-2 header)
    pfs.draw_rounded_box(
        ax,
        0.030,
        0.114,
        0.912,
        0.556,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["indigo_border"],
        linewidth=0.95,
        rounding=0.015,
        zorder=0,
    )
    ax.text(
        0.044,
        0.653,
        "TIER 2 · CHOREOGRAPHY, VERIFICATION & EXPORT (RUNS PER DIFFICULTY · BEGINNER–CHALLENGE)",
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["indigo"],
    )

    h_row, y_top_row, y_bot_row = 0.192, 0.390, 0.128
    w_left, w_right, x_left, x_right = 0.410, 0.410, 0.044, 0.520
    b4 = _draw_stage_card(
        ax,
        x_left,
        y_top_row,
        w_left,
        h_row,
        step_num="4",
        title="Stage 1: Place",
        badge="8 models",
        accent=PALETTE["indigo"],
    )
    b5 = _draw_stage_card(
        ax,
        x_right,
        y_top_row,
        w_right,
        h_row,
        step_num="5",
        title="Stage 2A: Plan",
        badge="Bi-Conformer · 8.3M",
        accent=PALETTE["indigo"],
    )
    b6 = _draw_stage_card(
        ax,
        x_left,
        y_bot_row,
        w_left,
        h_row,
        step_num="6",
        title="Stage 2B: Select",
        badge="Klein-4 (8m)",
        accent=PALETTE["indigo"],
    )
    b7 = _draw_stage_card(
        ax,
        x_right,
        y_bot_row,
        w_right,
        h_row,
        step_num="7",
        title="Stage B: Rerank & Export",
        badge="Best-of-8",
        accent=PALETTE["emerald"],
    )
    pfds.draw_tier2_schematics(ax, b4, b5, b6, b7, x_aspect)

    # Shared Cyan feature bus (drops cleanly at x=0.803 right of Tier-2 header)
    y_bus, x_c3 = 0.618, 0.803
    x_c4, x_c5, x_gutter_l = x_left + w_left * 0.50, x_right + w_right * 0.50, 0.015
    ax.plot(
        [x_c3, x_c3], [y_t - 0.002, y_bus], color=PALETTE["cyan"], lw=1.55, zorder=5
    )
    ax.plot(
        [x_gutter_l, x_c3], [y_bus, y_bus], color=PALETTE["cyan"], lw=1.55, zorder=5
    )
    _draw_arrow(ax, x_c4, y_bus, x_c4, y_top_row + h_row + 0.002, color=PALETTE["cyan"])
    _draw_arrow(ax, x_c5, y_bus, x_c5, y_top_row + h_row + 0.002, color=PALETTE["cyan"])
    y_bot_mid = y_bot_row + h_row * 0.50
    ax.plot(
        [x_gutter_l, x_gutter_l],
        [y_bus, y_bot_mid],
        color=PALETTE["cyan"],
        lw=1.55,
        zorder=5,
    )
    _draw_arrow(
        ax, x_gutter_l, y_bot_mid, x_left - 0.002, y_bot_mid, color=PALETTE["cyan"]
    )
    _draw_edge_pill(
        ax,
        0.486,
        y_bus,
        "Shared 48-Frame/Beat Audio Features (Tri-SSL · 44.1 kHz Transients · Demucs Stems)",
        color=PALETTE["cyan"],
        fontsize=6.6,
    )

    # Tier-2 choreography connectors (zero crossings)
    y_top_mid = y_top_row + h_row * 0.50
    _draw_arrow(
        ax,
        x_left + w_left + 0.002,
        y_top_mid,
        x_right - 0.002,
        y_top_mid,
        color=PALETTE["indigo"],
    )
    _draw_edge_pill(
        ax,
        0.487,
        y_top_mid + 0.028,
        "Step Times\n+ Sustain",
        color=PALETTE["indigo"],
        fontsize=6.0,
    )

    y_z = 0.355
    ax.plot(
        [x_c5, x_c5],
        [y_top_row - 0.002, y_z],
        color=PALETTE["indigo"],
        lw=1.45,
        zorder=5,
    )
    ax.plot([x_c5, x_c4], [y_z, y_z], color=PALETTE["indigo"], lw=1.45, zorder=5)
    _draw_arrow(ax, x_c4, y_z, x_c4, y_bot_row + h_row + 0.002, color=PALETTE["indigo"])
    _draw_edge_pill(
        ax,
        0.487,
        y_z,
        "Soft Note-Kind Priors (Tap · Jump · Hold)",
        color=PALETTE["indigo"],
        fontsize=6.5,
    )

    _draw_arrow(
        ax,
        x_left + w_left + 0.002,
        y_bot_mid,
        x_right - 0.002,
        y_bot_mid,
        color=PALETTE["emerald"],
    )
    _draw_edge_pill(
        ax,
        0.487,
        y_bot_mid + 0.028,
        "N Candidate\nCharts",
        color=PALETTE["emerald"],
        fontsize=6.0,
    )

    # Outer-right dashed bypass (Tier-1 Audio · Beats · Art → Card 7)
    x_gutter_r = 0.968
    ax.plot(
        [0.942, x_gutter_r],
        [ym_t, ym_t],
        color=PALETTE["cyan"],
        lw=1.35,
        ls="--",
        zorder=5,
    )
    ax.plot(
        [x_gutter_r, x_gutter_r],
        [ym_t, y_bot_mid],
        color=PALETTE["cyan"],
        lw=1.35,
        ls="--",
        zorder=5,
    )
    _draw_arrow(
        ax,
        x_gutter_r,
        y_bot_mid,
        x_right + w_right + 0.002,
        y_bot_mid,
        color=PALETTE["cyan"],
        lw=1.35,
        ls="--",
    )
    _draw_edge_pill(
        ax,
        x_gutter_r,
        0.525,
        "Audio · Beats · Art",
        color=PALETTE["cyan"],
        fontsize=6.2,
        rotation=90.0,
    )

    _draw_preset_lineage_footer(ax)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return fig


def build_f2_pipeline(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F2: End-to-end StepCOVNet raw-audio architecture."""
    fig = render_f2_pipeline()
    return pfs.save_fig(fig, out_dir, "F2_pipeline")


__all__ = ["build_f2_pipeline", "render_f2_pipeline"]
