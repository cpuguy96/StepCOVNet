"""Publication-grade quantitative data plots (F3 Grounding 2x2, F4 Scaling & Beat Sync)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def render_f3_grounding_2x2() -> plt.Figure:
    """Render F3: Stage-1 2×2 representation-vs-architecture & Stage-2 grounding."""
    fig = plt.figure(figsize=(12.4, 4.70))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.14], wspace=0.26)

    # ── Panel (a): Stage-1 Dumbbell Drop Chart (Clean → Shuffled F1) ─────
    ax1 = fig.add_subplot(outer[0])
    models_s1 = [
        "DDCL\n(Log-mel)",
        "ITGPT\n(Log-mel)",
        "DDCL\n(MERT L6)",
        "ITGPT\n(MERT L6)",
        "ITGPT\n(Multi-MERT\n+ Recipe)",
    ]
    clean_s1 = np.array([0.6804, 0.7104, 0.7511, 0.7519, 0.7797])
    drop_s1 = np.array([0.0181, 0.1192, 0.1312, 0.1296, 0.1420])
    shuf_s1 = clean_s1 - drop_s1
    y1 = np.arange(len(models_s1))[::-1]

    ax1.axvline(
        0.3971, color=PALETTE["crimson"], linestyle=":", linewidth=1.2, zorder=1
    )
    ax1.text(
        0.405,
        0.04,
        "Beat-shuffled\nGT null (0.397)",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=PALETTE["crimson"],
        fontweight="bold",
    )

    for yi, cl, sh, dr in zip(y1, clean_s1, shuf_s1, drop_s1, strict=True):
        is_blind = dr < 0.03
        seg_col = PALETTE["crimson"] if is_blind else PALETTE["emerald"]
        ax1.plot([sh, cl], [yi, yi], color=seg_col, lw=3.0, alpha=0.88, zorder=2)
        ax1.scatter(
            [sh],
            [yi],
            s=58,
            facecolors="#FFFFFF",
            edgecolors=seg_col,
            linewidths=1.8,
            zorder=4,
        )
        ax1.scatter(
            [cl],
            [yi],
            s=74,
            facecolors=PALETTE["cobalt"] if yi <= 2 else PALETTE["slate"],
            edgecolors="#FFFFFF",
            linewidths=0.8,
            zorder=5,
        )
        ax1.text(
            cl + 0.013,
            yi,
            f"{cl:.3f}  (−{dr * 100:.1f} pp)",
            ha="left",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=PALETTE["crimson"] if is_blind else PALETTE["ink"],
        )

    ax1.scatter(
        [],
        [],
        s=55,
        facecolors=PALETTE["cobalt"],
        edgecolors="#FFFFFF",
        label="Clean audio F1@0.5",
    )
    ax1.scatter(
        [],
        [],
        s=52,
        facecolors="#FFFFFF",
        edgecolors=PALETTE["emerald"],
        linewidths=1.8,
        label="Beat-shuffled audio F1",
    )

    ax1.annotate(
        "6.6× grounding deficit\n(nearly audio-blind)",
        xy=(shuf_s1[0] - 0.012, y1[0]),
        xytext=(0.422, 3.88),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.1},
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": PALETTE["coral_soft"],
            "edgecolor": PALETTE["crimson"],
            "linewidth": 0.75,
        },
    )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(models_s1, fontsize=8.0)
    ax1.set_xlim(0.37, 1.00)
    ax1.set_ylim(-0.55, 4.65)
    ax1.set_xlabel("Original Fraxtil Validation 48-Slot F1 @ 0.50")
    pfs.style_axes(ax1, grid_axis="x")
    ax1.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.99),
        ncol=2,
        fontsize=7.4,
        frameon=False,
    )
    fig.text(
        0.09,
        0.950,
        "(a)  Stage 1: Representation > Architecture",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.09,
        0.900,
        "MERT adds +4.2 to +7.1 pp; architecture gap collapses to +0.08 pp",
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["muted"],
    )

    # ── Panel (b): Stage-2 Split Dual-Axis Comparison (Consistent Signs!) ──
    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.04, 1.04], wspace=0.12
    )
    ax2l = fig.add_subplot(inner[0])
    ax2r = fig.add_subplot(inner[1], sharey=ax2l)

    models_s2 = [
        "ITGPT Ref\n(Mel + RVQ)",
        "DDCL Ref\n(Log-mel)",
        "DDCL-MERT\n+ HoldState",
        "ITGPT-MERT\nAligned + HS",
    ]
    hold_acc = np.array([33.40, 37.37, 38.96, 40.13])
    # Drop magnitude (−Δ_shuf): positive means genuine grounding drop under shuffle
    shuf_drop = np.array([-0.09, 8.79, 13.33, 8.19])
    viols = ["383 viol.", "277 viol.", "8 viol.", "0 viol."]
    y2 = np.arange(len(models_s2))[::-1]

    # Unified semantic encoding across both sub-axes: Crimson=blind, Slate=ref, Cobalt/Emerald=grounded
    bar_cols = [
        PALETTE["crimson"],
        PALETTE["slate"],
        PALETTE["cobalt"],
        PALETTE["emerald"],
    ]
    ax2l.barh(y2, hold_acc, height=0.52, color=bar_cols, edgecolor="none", zorder=3)
    for yi, val, vtxt in zip(y2, hold_acc, viols, strict=True):
        ax2l.text(
            val + 0.9,
            yi + 0.09,
            f"{val:.1f}%",
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax2l.text(
            val + 0.9,
            yi - 0.16,
            vtxt,
            ha="left",
            va="center",
            fontsize=6.9,
            color=PALETTE["emerald"] if vtxt == "0 viol." else PALETTE["muted"],
            fontweight="bold" if vtxt == "0 viol." else "normal",
        )
    ax2l.set_yticks(y2)
    ax2l.set_yticklabels(models_s2, fontsize=8.0)
    ax2l.set_xlim(0.0, 55.0)
    ax2l.set_ylim(-0.55, 3.65)
    ax2l.set_xlabel("Clean Hold Acc. (%)")
    pfs.style_axes(ax2l, grid_axis="x")

    ax2r.axvline(0.0, color=PALETTE["slate"], lw=0.9, zorder=2)
    ax2r.barh(y2, shuf_drop, height=0.52, color=bar_cols, edgecolor="none", zorder=3)
    for yi, dr in zip(y2, shuf_drop, strict=True):
        if dr < 0:
            ax2r.text(
                0.7,
                yi,
                "−0.1 pp (BLIND)",
                ha="left",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["crimson"],
            )
        else:
            ax2r.text(
                dr + 0.5,
                yi,
                f"+{dr:.1f} pp",
                ha="left",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["ink"],
            )
    ax2r.set_xlim(-2.0, 19.8)
    ax2r.set_xlabel(r"Shuffle Drop $-\Delta_{\mathrm{shuf}}$ (pp, $\uparrow$ grounded)")
    pfs.style_axes(ax2r, grid_axis="x", left_spine=False)
    plt.setp(ax2r.get_yticklabels(), visible=False)
    ax2r.tick_params(axis="y", length=0)

    fig.text(
        0.555,
        0.950,
        "(b)  Stage 2: Curing Transformer Audio Blindness",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.555,
        0.900,
        "Clean Hold Accuracy (left) vs. Audio-Shuffle Drop magnitude (right)",
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["muted"],
    )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.80, bottom=0.13)
    return fig


def build_f3_grounding_2x2(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F3: Stage-1 2×2 & Stage-2 grounding."""
    return pfs.save_fig(render_f3_grounding_2x2(), out_dir, "F3_grounding_2x2")


def render_f4_scaling_and_raw_audio() -> plt.Figure:
    """Render F4: Faceted scaling curves & raw-audio beat sync surpassing oracle."""
    fig = plt.figure(figsize=(12.4, 5.10))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.16], wspace=0.24)

    left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.44)
    ax1a = fig.add_subplot(left[0])
    ax1b = fig.add_subplot(left[1])

    # Top facet: Multi-Pack Corpus (frozen 48 val charts)
    n_df = np.array([48, 197, 294])
    f1_const = np.array([0.7719, 0.8181, 0.8276])
    n_rec = np.array([294, 1713])
    f1_rec = np.array([0.8497, 0.8649])

    ax1a.plot(
        n_df,
        f1_const,
        marker="o",
        lw=2.1,
        ms=5.8,
        color=PALETTE["sky"],
        label="MERT L6 (const LR)",
    )
    ax1a.plot(
        n_rec,
        f1_rec,
        marker="s",
        lw=2.3,
        ms=6.0,
        color=PALETTE["cobalt"],
        label="Multi-layer MERT + Recipe",
    )
    for xv, yv, dy in [
        (48, 0.7719, 0.008),
        (197, 0.8181, 0.008),
        (294, 0.8276, -0.014),
        (294, 0.8497, 0.008),
        (1713, 0.8649, 0.008),
    ]:
        ax1a.text(
            xv,
            yv + dy,
            f"{yv:.3f}",
            ha="center",
            va="bottom" if dy > 0 else "top",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax1a.set_xscale("log")
    ax1a.set_xticks([48, 197, 294, 1713])
    ax1a.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1a.set_xlim(36, 2700)
    ax1a.set_ylim(0.752, 0.898)
    ax1a.set_ylabel("48-Slot F1")
    pfs.style_axes(ax1a, grid_axis="both")
    ax1a.legend(loc="lower right", fontsize=7.3)
    ax1a.text(
        0.02,
        0.94,
        "Multi-Pack Corpus (Frozen 48-Chart Val)",
        transform=ax1a.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["cobalt"],
    )

    # Bottom facet: Sync-Normalized Pad Expansion (AllPAD 94v)
    n_pad = np.array([925, 6468])
    f1_pad = np.array([0.7995, 0.8594])
    ax1b.plot(
        n_pad,
        f1_pad,
        marker="^",
        lw=2.3,
        ms=6.8,
        color=PALETTE["indigo"],
        label="Solo Stage-1 (409 → 1,859 songs)",
    )
    ax1b.scatter(
        [6468],
        [0.8639],
        marker="*",
        s=165,
        color=PALETTE["emerald"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        zorder=6,
        label="8-Model 4-Arch Ensemble (F1@0.50)",
    )
    ax1b.text(
        925,
        0.7995 + 0.011,
        "0.800",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax1b.text(
        6468,
        0.831,
        "0.859 solo (+6.0 pp)",
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["indigo"],
    )
    ax1b.text(
        6468,
        0.873,
        "0.864 ens. (0.865@0.45)",
        ha="right",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["emerald"],
    )
    ax1b.set_xscale("log")
    ax1b.set_xticks([925, 2500, 6468])
    ax1b.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1b.set_xlim(620, 9600)
    ax1b.set_ylim(0.774, 0.906)
    ax1b.set_xlabel("Training Charts (log scale)")
    ax1b.set_ylabel("48-Slot F1")
    pfs.style_axes(ax1b, grid_axis="both")
    ax1b.legend(loc="lower right", fontsize=7.3)
    ax1b.text(
        0.02,
        0.94,
        "Sync-Normalized Pad Expansion (AllPAD 94-Chart Val)",
        transform=ax1b.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["indigo"],
    )

    fig.text(
        0.065,
        0.955,
        "(a)  Monotonic Data Scaling Across Separate Benchmarks",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.065,
        0.908,
        "Each validation benchmark is plotted on its own matched axis",
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["muted"],
    )

    # ── Right: Raw-Audio Beat Sync Progression vs. Oracle .sm Grids ───────
    ax2 = fig.add_subplot(outer[1])
    stages = [
        "Librosa\n(Raw)",
        "Beat This!\n(Slot Center)",
        "Beat This!\n(Grid Edge)",
        "Librosa\n(+ Lattice\n& Snap)",
        "Beat This!\n(+ Lattice)",
        "Beat This!\n(Full Sync)",
    ]
    ft_vals = np.array([0.0369, 0.5804, 0.7151, 0.7593, 0.8004, 0.8204])
    zs_vals = np.array([0.0369, 0.5804, 0.7128, 0.7636, 0.7940, 0.8196])
    x2 = np.arange(len(stages))
    w2 = 0.35

    ax2.bar(
        x2 - w2 / 2,
        ft_vals,
        width=w2,
        color=PALETTE["cobalt"],
        edgecolor="none",
        label="Fine-tuned Stage-1",
        zorder=3,
    )
    ax2.bar(
        x2 + w2 / 2,
        zs_vals,
        width=w2,
        color=PALETTE["cyan"],
        edgecolor="none",
        label="Zero-shot 1,713-chart model",
        zorder=3,
    )

    # Clean direct-labeled oracle reference lines (zero overlap with bars or legend)
    ax2.axhline(
        0.8125, color=PALETTE["cobalt"], linestyle="--", linewidth=1.15, zorder=4
    )
    ax2.axhline(0.8021, color=PALETTE["cyan"], linestyle=":", linewidth=1.25, zorder=4)
    ax2.text(
        -0.42,
        0.825,
        "Oracle human .sm grid · FT 0.813",
        ha="left",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=PALETTE["cobalt"],
        zorder=5,
    )
    ax2.text(
        -0.42,
        0.790,
        "Oracle human .sm grid · ZS 0.802",
        ha="left",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=PALETTE["cyan"],
        zorder=5,
    )

    # Uniform above-bar FT labels across stages 0..4 (zero inside-bar or line collisions)
    for idx, (va, vb) in enumerate(zip(ft_vals, zs_vals, strict=True)):
        if idx < 3:
            ax2.text(
                x2[idx],
                max(va, vb) + 0.013,
                f"{va:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["slate"],
            )
        elif idx == 3:
            ax2.text(
                x2[idx],
                max(va, vb) + 0.004,
                f"{va:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=PALETTE["slate"],
                zorder=5,
            )
        elif idx == 4:
            ax2.text(
                x2[idx],
                0.836,
                f"{va:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["slate"],
            )
        else:
            ax2.text(
                x2[idx],
                0.915,
                "0.820 (101.0% FT)\n0.820 (102.2% ZS)",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["emerald"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": PALETTE["emerald_soft"],
                    "edgecolor": PALETTE["emerald"],
                    "linewidth": 0.80,
                },
                zorder=6,
            )
            ax2.annotate(
                "",
                xy=(x2[idx], 0.828),
                xytext=(x2[idx], 0.910),
                arrowprops={
                    "arrowstyle": "->",
                    "color": PALETTE["emerald"],
                    "lw": 1.05,
                },
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=7.6)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("End-to-End ±20 ms Event F1 (0 human .sm beats)")
    pfs.style_axes(ax2, grid_axis="y")
    ax2.legend(
        loc="upper left",
        fontsize=7.4,
        ncol=2,
        columnspacing=1.2,
        handlelength=1.6,
        framealpha=0.96,
    )

    fig.text(
        0.545,
        0.955,
        "(b)  Raw-Audio Beat Sync Surpasses Human .sm Grids",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.545,
        0.908,
        "Original Fraxtil (45 ch); lattice + snap lifts FT F1 by +24.0 pp (bar labels = FT)",
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["muted"],
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.14)
    return fig


def build_f4_scaling_and_raw_audio(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F4: Faceted scaling curves & raw-audio beat sync."""
    return pfs.save_fig(
        render_f4_scaling_and_raw_audio(), out_dir, "F4_scaling_and_raw_audio"
    )


__all__ = [
    "build_f3_grounding_2x2",
    "build_f4_scaling_and_raw_audio",
    "render_f3_grounding_2x2",
    "render_f4_scaling_and_raw_audio",
]
