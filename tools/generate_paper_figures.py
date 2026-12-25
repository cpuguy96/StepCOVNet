"""Generate reproducible publication-ready figures for the StepCOVNet manuscript.

Produces four vector PDF + 300-DPI PNG figures backed strictly by verified
numbers in ``docs/research/PAPER_LEDGER.md`` and ``PAPER_OUTLINE.md``:

- ``F1_pipeline``: End-to-end raw-audio pipeline diagram.
- ``F2_grounding_2x2``: Dataset A Stage-1 2x2 representation-vs-architecture
  and Stage-2 audio-grounding (``none`` vs ``shuffle``) analysis.
- ``F3_scaling_and_raw_audio``: Multi-pack data scaling curves and raw-audio
  Beat This! vs oracle ``.sm`` beat-grid robustness.
- ``F4_e2e_ood_and_anatomy``: ID + Triple-Suite Blind OOD ``M-e2e-11g``
  progression and Stage-1 Easy/Medium empirical Bayes error anatomy.
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from tools.paper_figures_plots import (
    PALETTE,
    apply_pub_style,
    build_f3_scaling_and_raw_audio,
    build_f4_e2e_ood_and_anatomy,
    save_fig,
)

CHAMPION_VERSION = "2026.12.24-s2a-stems48-drumsim"

FIGURE_STEMS = (
    "F1_pipeline",
    "F2_grounding_2x2",
    "F3_scaling_and_raw_audio",
    "F4_e2e_ood_and_anatomy",
)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#FFFFFF",
) -> None:
    """Draw a two-band rounded architecture block with colored header."""
    header_h = 0.28 * h
    outer = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(outer)
    header = mpatches.FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=edgecolor,
        edgecolor=edgecolor,
        linewidth=0.8,
        zorder=3,
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2.0,
        y + h - header_h / 2.0,
        title,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + (h - header_h) / 2.0,
        body,
        ha="center",
        va="center",
        fontsize=7.7,
        color="#1E293B",
        linespacing=1.32,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#334155",
    rad: float = 0.0,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.03),
) -> None:
    """Draw a clean curved or straight arrow between pipeline blocks."""
    arrow = mpatches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6,head_width=3.8",
        linewidth=1.5,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)
    if label:
        mx = (x0 + x1) / 2.0 + label_offset[0]
        my = (y0 + y1) / 2.0 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.9,
            },
            zorder=6,
        )


def build_f1_pipeline(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F1: End-to-end StepCOVNet raw-audio architecture diagram."""
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        f"StepCOVNet End-to-End Raw-Audio Chart Generation Pipeline ({CHAMPION_VERSION})",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    y_top, h_top = 0.59, 0.30
    _draw_box(
        ax,
        0.015,
        y_top,
        0.18,
        h_top,
        "1. Raw Audio Input",
        "MP3 / OGG / WAV\nZero .sm beat grid\n5-difficulty request\n(zero genre/vocal knobs)",
        facecolor="#F1F5F9",
        edgecolor=PALETTE["slate"],
    )
    _draw_box(
        ax,
        0.24,
        y_top,
        0.315,
        h_top,
        "2. Beat This! + Lattice Alignment",
        "Pure-PyTorch BeatThis (final0.ckpt)\nOctave-folded global/piecewise lattice\nPer-section attack snap + Beat-0 guard\nDownbeat bar-phase (BeatF1@70=0.9254)",
        facecolor="#EFF6FF",
        edgecolor=PALETTE["blue"],
    )
    _draw_box(
        ax,
        0.605,
        y_top,
        0.38,
        h_top,
        "3. Beat-Aligned 48f / 44.1 kHz Stack (1x)",
        "Tri-SSL: OMAR-RQ + MuQ + MERT (L2,6,10,16)\n44.1 kHz spectral48 + 3-band drum stems48 (1x HDemucs)\nBeatThis beat/downbeat activations (48 frames/beat)\nShared zero-copy across all 5 chart difficulties",
        facecolor="#ECFDF5",
        edgecolor=PALETTE["teal"],
    )

    y_bot, h_bot = 0.05, 0.33
    _draw_box(
        ax,
        0.015,
        y_bot,
        0.295,
        h_bot,
        "4. Stage-1 Placement (44k-bal3fam 8m)",
        "3 UNet-DeltaNet, 3 Axial2D, 2 Conformer (8m)\n4x 48f (2 KD + 2 HoldAct, hold_w=0.5/0.5)\n+ 3x 44k (abp=0.15, oct=0.10) + 1x Tri-SSL 44k\nHold j_hs 0.6744 | Sil=0 | 32nd <100 BPM",
        facecolor="#FFF7ED",
        edgecolor=PALETTE["vermilion"],
    )
    _draw_box(
        ax,
        0.385,
        y_bot,
        0.325,
        h_bot,
        "5. Stage-2 Selection (MG 8m + kindcal)",
        "4 Klein-4 families: DeltaNet, GLA, ITGPT, DDCL\nCausal Motif v2 + hdur_only + Clean MG 8m\nkindcal s1jit15_ss15 MetaStacker (228v OOF 0.7264)\nMBR Beam=4 + HoldAct (a=2.4) + stream jump damp 0.5",
        facecolor="#FDF2F8",
        edgecolor=PALETTE["purple"],
    )
    _draw_box(
        ax,
        0.76,
        y_bot,
        0.225,
        h_bot,
        "6. .sm Export & M-e2e-11g",
        "Playable 5-diff StepMania .sm\n11/11 Guardrails PASS (4/4)\nAllPAD 0.9158 | Cute 0.9135\nSweet3 0.9193 | MG OOD 0.8857",
        facecolor="#F0FDF4",
        edgecolor=PALETTE["navy"],
    )

    _draw_arrow(ax, 0.202, y_top + h_top / 2, 0.233, y_top + h_top / 2)
    _draw_arrow(ax, 0.562, y_top + h_top / 2, 0.598, y_top + h_top / 2)
    _draw_arrow(
        ax,
        0.69,
        y_top - 0.012,
        0.165,
        y_bot + h_bot + 0.012,
        color=PALETTE["teal"],
        rad=0.05,
        label="48f Tri-SSL + stems48",
        label_offset=(-0.03, 0.005),
    )
    _draw_arrow(
        ax,
        0.83,
        y_top - 0.012,
        0.555,
        y_bot + h_bot + 0.012,
        color=PALETTE["teal"],
        rad=-0.06,
        label="MuQ / MERT + Motif v2",
        label_offset=(0.06, 0.005),
    )
    _draw_arrow(
        ax,
        0.317,
        y_bot + h_bot * 0.42,
        0.378,
        y_bot + h_bot * 0.42,
        color=PALETTE["vermilion"],
        label="onsets +\nholds",
        label_offset=(0.0, -0.075),
    )
    _draw_arrow(
        ax,
        0.717,
        y_bot + h_bot * 0.42,
        0.753,
        y_bot + h_bot * 0.42,
        color=PALETTE["navy"],
    )

    return save_fig(fig, out_dir, "F1_pipeline")


def build_f2_grounding_2x2(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F2: Stage-1 2x2 factorization & Stage-2 audio-grounding chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    labels_s1 = [
        "DDCL\nLog-mel",
        "ITGPT\nLog-mel",
        "DDCL\nMERT L6",
        "ITGPT\nMERT L6",
        "ITGPT\nMERT+Rec.",
    ]
    none_s1 = np.array([0.6804, 0.7104, 0.7511, 0.7519, 0.7797])
    drop_s1 = np.array([0.0181, 0.1192, 0.1312, 0.1296, 0.1420])
    shuf_s1 = none_s1 - drop_s1
    x1 = np.arange(len(labels_s1))
    w1 = 0.36

    b_none = ax1.bar(
        x1 - w1 / 2,
        none_s1,
        width=w1,
        color=[
            PALETTE["mid_gray"],
            PALETTE["slate"],
            PALETTE["sky"],
            PALETTE["blue"],
            PALETTE["navy"],
        ],
        edgecolor="#1E293B",
        linewidth=0.7,
        label="Clean audio (none)",
    )
    ax1.bar(
        x1 + w1 / 2,
        shuf_s1,
        width=w1,
        color="#E2E8F0",
        edgecolor="#475569",
        hatch="///",
        linewidth=0.7,
        label="Beat-shuffled audio (shuffle)",
    )
    ax1.axhline(
        0.3971,
        color=PALETTE["vermilion"],
        linestyle=":",
        linewidth=1.2,
        label="Beat-shuffled GT null (0.3971)",
    )
    for idx, (bar, val, dr) in enumerate(zip(b_none, none_s1, drop_s1, strict=True)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.008,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
        ax1.text(
            x1[idx] + w1 / 2,
            shuf_s1[idx] + 0.008,
            f"-{dr * 100:.1f}pp",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["vermilion"] if dr < 0.03 else PALETTE["teal"],
        )

    ax1.annotate(
        "6.6x grounding gap\n(nearly audio-blind)",
        xy=(0.18, shuf_s1[0] + 0.035),
        xytext=(0.70, 0.855),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["vermilion"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
        bbox={
            "boxstyle": "round,pad=0.22",
            "fc": "#FFF7ED",
            "ec": PALETTE["vermilion"],
        },
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_s1)
    ax1.set_ylim(0.35, 0.93)
    ax1.set_ylabel("M-slot48 F1 @ 0.50 (Dataset A 45v)")
    ax1.set_title("(a) Stage-1 2x2 Factorization: Representation > Architecture")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    labels_s2 = [
        "ITGPT Ref\n(Mel+RVQ)",
        "DDCL Ref\n(Log-mel)",
        "DDCL-MERT\n+HoldState",
        "ITGPT-MERT\nAligned+HS",
    ]
    hold_acc = np.array([0.3340, 0.3737, 0.3896, 0.4013])
    hold_drop_pp = np.array([-0.09, 8.79, 13.33, 8.19])
    x2 = np.arange(len(labels_s2))
    w2 = 0.36

    b_hold = ax2.bar(
        x2 - w2 / 2,
        hold_acc * 100.0,
        width=w2,
        color=[
            PALETTE["vermilion"],
            PALETTE["slate"],
            PALETTE["blue"],
            PALETTE["teal"],
        ],
        edgecolor="#1E293B",
        linewidth=0.7,
        label="Clean HoldAcc (%)",
    )
    b_drop = ax2.bar(
        x2 + w2 / 2,
        np.maximum(hold_drop_pp, 0.0),
        width=w2,
        color=PALETTE["orange"],
        edgecolor="#78350F",
        linewidth=0.7,
        label="Shuffle grounding drop (pp, higher=better)",
    )

    for bar, val in zip(b_hold, hold_acc * 100.0, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.7,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
    for bar, dr in zip(b_drop, hold_drop_pp, strict=True):
        if dr < 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                1.8,
                "+0.1pp\n(BLIND)",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=PALETTE["vermilion"],
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                dr + 0.7,
                f"-{dr:.1f}pp",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#92400E",
            )
    ax2.annotate(
        "Cured blindness +\n0 free-run viols\n(617 -> 0)",
        xy=(3.0 - w2 / 2, 41.2),
        xytext=(2.32, 47.2),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": PALETTE["teal"]},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_s2)
    ax2.set_ylim(0, 59)
    ax2.set_ylabel("Percentage / Percentage Points (%)")
    ax2.set_title("(b) Stage-2 M-grounding: Curing ITGPT Audio Blindness")
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    return save_fig(fig, out_dir, "F2_grounding_2x2")


def generate_all_figures(out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Generate all four publication figures into ``out_dir``."""
    apply_pub_style()
    outputs: list[pathlib.Path] = []
    for builder in (
        build_f1_pipeline,
        build_f2_grounding_2x2,
        build_f3_scaling_and_raw_audio,
        build_f4_e2e_ood_and_anatomy,
    ):
        pdf_p, png_p = builder(out_dir)
        outputs.extend([pdf_p, png_p])
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate StepCOVNet publication figures (PDF + 300-DPI PNG)."
    )
    parser.add_argument(
        "--out_dir",
        type=pathlib.Path,
        default=pathlib.Path("paper/figures"),
        help="Destination directory for rendered figures (default: paper/figures).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    paths = generate_all_figures(args.out_dir)
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    return 0


__all__ = [
    "FIGURE_STEMS",
    "PALETTE",
    "build_f1_pipeline",
    "build_f2_grounding_2x2",
    "build_f3_scaling_and_raw_audio",
    "build_f4_e2e_ood_and_anatomy",
    "generate_all_figures",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
