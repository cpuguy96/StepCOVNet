"""End-to-end system pipeline diagram figure (F2)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    step_num: str,
    title: str,
    lines: list[str],
    accent: str,
    fill: str,
    badge: str = "",
) -> None:
    """Draw a modern editorial card with thin left accent bar and crisp hierarchy."""
    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fill,
        edgecolor=PALETTE["border"],
        linewidth=0.95,
        zorder=2,
    )
    ax.add_patch(card)

    bar = mpatches.FancyBboxPatch(
        (x, y + 0.004),
        0.008,
        h - 0.008,
        boxstyle="round,pad=0.0,rounding_size=0.004",
        facecolor=accent,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(bar)

    tx = x + 0.017
    ax.text(
        tx,
        y + h - 0.030,
        f"{step_num}  {title}",
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=4,
    )
    if badge:
        ax.text(
            x + w - 0.011,
            y + h - 0.030,
            badge,
            ha="right",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color=accent,
            bbox={
                "boxstyle": "round,pad=0.19",
                "facecolor": "#FFFFFF",
                "edgecolor": accent,
                "linewidth": 0.65,
            },
            zorder=4,
        )

    body_top = y + h - 0.092
    line_step = (h - 0.118) / max(len(lines), 1)
    for idx, line in enumerate(lines):
        ax.text(
            tx,
            body_top - idx * line_step,
            line,
            ha="left",
            va="top",
            fontsize=7.15,
            color=PALETTE["slate"],
            zorder=4,
        )


def _draw_connector(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = PALETTE["slate"],
    rad: float = 0.0,
) -> None:
    """Draw a clean vector connector arrow between blocks."""
    arrow = mpatches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.2,head_width=3.0",
        linewidth=1.35,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)


def build_f2_pipeline(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F2: End-to-end StepCOVNet raw-audio architecture (Dec 25 champion)."""
    fig, ax = plt.subplots(figsize=(12.8, 5.15))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    top_lane = mpatches.FancyBboxPatch(
        (0.008, 0.565),
        0.984,
        0.365,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC",
        edgecolor=PALETTE["grid"],
        linewidth=0.85,
        zorder=0,
    )
    bot_lane = mpatches.FancyBboxPatch(
        (0.008, 0.020),
        0.984,
        0.485,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC",
        edgecolor=PALETTE["grid"],
        linewidth=0.85,
        zorder=0,
    )
    ax.add_patch(top_lane)
    ax.add_patch(bot_lane)

    ax.text(
        0.012,
        0.972,
        "StepCOVNet End-to-End Raw-Audio Choreography Pipeline",
        ha="left",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.988,
        0.972,
        "Zero manual beat grids  |  Single acoustic pass  |  5 monotonic difficulties",
        ha="right",
        va="center",
        fontsize=8.1,
        color=PALETTE["muted"],
    )

    ax.text(
        0.022,
        0.905,
        "PERCEPTION & BEAT SYNCHRONIZATION (RUN ONCE PER SONG)",
        ha="left",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["muted"],
    )
    ax.text(
        0.022,
        0.480,
        "MULTI-STAGE CHOREOGRAPHY, VERIFICATION & EXPORT (SHARED ACROSS ALL 5 DIFFICULTIES)",
        ha="left",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["muted"],
    )

    # Top lane cards
    y_t, h_t = 0.588, 0.290
    _draw_card(
        ax,
        0.020,
        y_t,
        0.195,
        h_t,
        step_num="1",
        title="Raw Audio Input",
        lines=[
            "MP3 / OGG / WAV waveform",
            "Zero human .sm beat grid",
            "Target difficulty densities",
            "Zero genre or vocal knobs",
        ],
        accent=PALETTE["slate"],
        fill="#FFFFFF",
    )
    _draw_card(
        ax,
        0.255,
        y_t,
        0.325,
        h_t,
        step_num="2",
        title="Beat This! + Lattice Sync",
        badge="Beat F1 92.5%",
        lines=[
            "Pure-PyTorch Beat This! neural tracker",
            "Octave-folded global/piecewise lattice + int-BPM",
            "Per-section acoustic attack snap & Beat-0 guard",
            "Downbeat bar-phase alignment (4/4 anchor)",
        ],
        accent=PALETTE["cobalt"],
        fill=PALETTE["cobalt_soft"],
    )
    _draw_card(
        ax,
        0.625,
        y_t,
        0.355,
        h_t,
        step_num="3",
        title="Beat-Aligned Feature Stack",
        badge="48 frames/beat",
        lines=[
            "Tri-SSL: OMAR-RQ + MuQ + multi-layer MERT",
            "44.1 kHz spectral transients + 3-band drum stems",
            "Single-pass HT Demucs 4-stem source separation",
            "Zero-copy feature reuse across all 5 difficulties",
        ],
        accent=PALETTE["teal"],
        fill=PALETTE["teal_soft"],
    )

    # Bottom lane cards (4 crisp cards, zero badge/title collisions!)
    y_b, h_b = 0.042, 0.340
    _draw_card(
        ax,
        0.020,
        y_b,
        0.224,
        h_b,
        step_num="4",
        title="Stage 1: Placement",
        badge="8 models",
        lines=[
            "3 families: UNet-DeltaNet,",
            "Axial2D & Conformer",
            "Density-conditioned 48 slots",
            "Sustain-body HoldAct head",
            "Swung-slot & intro rescues",
        ],
        accent=PALETTE["vermilion"],
        fill="#FFF7ED",
    )
    _draw_card(
        ax,
        0.270,
        y_b,
        0.214,
        h_b,
        step_num="5",
        title="Stage 2A: Plan",
        badge="Bi-Conformer",
        lines=[
            "Full-song bidirectional",
            "RoPE Conformer + Viterbi",
            "MuQ + 44.1 kHz stems",
            "Legal hold-span decoding",
            "Jump-only log-odds fusion",
        ],
        accent=PALETTE["amber"],
        fill=PALETTE["amber_soft"],
    )
    _draw_card(
        ax,
        0.510,
        y_b,
        0.244,
        h_b,
        step_num="6",
        title="Stage 2B: Select",
        badge="Klein-4 (8m)",
        lines=[
            "4 V4-equivariant families:",
            "DeltaNet, GLA, ITGPT, DDCL",
            "Causal Motif v2 + drum sim",
            "Kind-cal. GRU MetaStacker",
            "Hard mask + jack/rate guards",
        ],
        accent=PALETTE["plum"],
        fill=PALETTE["plum_soft"],
    )
    _draw_card(
        ax,
        0.780,
        y_b,
        0.200,
        h_b,
        step_num="7",
        title="Stage B: Rerank",
        badge="Best-of-8",
        lines=[
            "Batched N=8 candidates",
            "Ref-free musicality verifier",
            "0 violations, 0 collisions",
            "11/11 guardrails PASS",
            "Playable StepMania .sm",
        ],
        accent=PALETTE["navy"],
        fill="#FFFFFF",
    )

    # Top horizontal connectors
    _draw_connector(ax, 0.217, y_t + h_t / 2, 0.252, y_t + h_t / 2)
    _draw_connector(ax, 0.583, y_t + h_t / 2, 0.622, y_t + h_t / 2)

    # Clean internal teal distribution bus BELOW the bottom lane title (y=0.432)
    # Feed comes cleanly down at x=0.802 (to the right of the lane title!)
    y_bus = 0.432
    ax.plot(
        [0.802, 0.802], [y_t - 0.004, y_bus], color=PALETTE["teal"], lw=1.45, zorder=4
    )
    ax.plot([0.132, 0.802], [y_bus, y_bus], color=PALETTE["teal"], lw=1.45, zorder=4)
    for x_drop in (0.132, 0.377, 0.632):
        _draw_connector(
            ax,
            x_drop,
            y_bus,
            x_drop,
            y_b + h_b + 0.005,
            color=PALETTE["teal"],
        )
    ax.text(
        0.468,
        y_bus,
        "Shared Beat-Aligned Audio Features (Tri-SSL + 44.1 kHz Stems + Motif Bank)",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "#FFFFFF",
            "edgecolor": PALETTE["teal"],
            "linewidth": 0.7,
        },
        zorder=7,
    )

    # Bottom horizontal choreography chain
    y_chain = y_b + h_b * 0.48
    _draw_connector(ax, 0.246, y_chain, 0.267, y_chain, color=PALETTE["vermilion"])
    _draw_connector(ax, 0.486, y_chain, 0.507, y_chain, color=PALETTE["amber"])
    _draw_connector(ax, 0.756, y_chain, 0.777, y_chain, color=PALETTE["plum"])

    return pfs.save_fig(fig, out_dir, "F2_pipeline")


__all__ = ["build_f2_pipeline"]
