"""End-to-end OOD, musicality, and Bayes error-anatomy figures (F5, F6)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def render_f5_e2e_ood_and_musicality() -> plt.Figure:
    """Render F5: 4-suite E2E progression, Best-of-8 musicality closure, & DPO Pareto."""
    fig = plt.figure(figsize=(12.6, 7.15))
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.94, 1.12], hspace=0.54)

    # ── Top Row: 4 cleanly faceted E2E panels (unified Cobalt trajectory + Emerald champion) ──
    top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.28)
    milestones = [
        "Legacy\n(FAIL)",
        "Recal.\n(PASS)",
        "Tri-SSL\n+Jitter",
        "44k MG\n+KindCal",
        "Dec 25\nBest-of-8",
    ]
    suites = [
        (
            "(a) ID AllPAD (104 ch)",
            [0.9125, 0.9144, 0.91506, 0.91579, 0.91470],
            (0.9112, 0.9172),
            "11/11 PASS (+2.3 pp JF1 vs Dec 17)",
            False,
        ),
        (
            "(b) Blind OOD: Cute (90 ch)",
            [0.9099, 0.9120, 0.91390, 0.91354, 0.91395],
            (0.9086, 0.9156),
            "Best promoted (+0.08 pp vs N=1)",
            True,
        ),
        (
            "(c) Blind OOD: Sweet3 (32 ch)",
            [0.9115, 0.9160, 0.91801, 0.91926, 0.91944],
            (0.9098, 0.9214),
            "+0.08 pp vs N=1 (+1.2 pp HF1)",
            True,
        ),
        (
            "(d) Blind OOD: Multi-Genre (198 ch)",
            [np.nan, np.nan, 0.88536, 0.88568, 0.88583],
            (0.8845, 0.8868),
            "+0.01 pp vs N=1 (+0.2 pp KA)",
            True,
        ),
    ]
    x_m = np.arange(len(milestones))
    for idx, (stitle, vals, ylim, note, end_above) in enumerate(suites):
        ax = fig.add_subplot(top[idx])
        arr = np.array(vals, dtype=np.float64)
        valid = np.isfinite(arr)
        span = ylim[1] - ylim[0]
        if idx < 3:
            ax.axvspan(-0.45, 0.45, color=PALETTE["coral_soft"], zorder=0)
            ax.text(
                0.0,
                ylim[1] - 0.05 * span,
                "FAIL",
                ha="center",
                va="top",
                fontsize=6.8,
                fontweight="bold",
                color=PALETTE["crimson"],
            )
        else:
            ax.axvspan(-0.45, 1.45, color=PALETTE["surface_alt"], zorder=0)
            ax.text(
                0.50,
                ylim[0] + 0.56 * span,
                "Pre-MG\n(N/A)",
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=PALETTE["muted"],
            )
        ax.plot(
            x_m[valid],
            arr[valid],
            marker="o",
            lw=2.1,
            ms=5.6,
            color=PALETTE["cobalt"],
            zorder=3,
        )
        ax.scatter(
            [x_m[-1]],
            [arr[-1]],
            s=88,
            color=PALETTE["emerald"],
            edgecolor="#FFFFFF",
            linewidth=1.1,
            zorder=5,
        )
        first_i = int(np.flatnonzero(valid)[0])
        first_dy = 0.045 if idx == 2 else (-0.01 if idx < 3 else -0.09)
        ax.text(
            x_m[first_i] + (0.28 if idx < 3 else 0.05),
            arr[first_i] + first_dy * span,
            f"{arr[first_i]:.4f}",
            ha="left",
            va="bottom" if idx == 2 else "top",
            fontsize=6.9,
            color=PALETTE["muted"],
        )
        ax.text(
            x_m[-1],
            arr[-1] + (0.08 if end_above else -0.10) * span,
            f"{arr[-1]:.4f}",
            ha="right",
            va="bottom" if end_above else "top",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["emerald"],
        )
        ax.set_xticks(x_m)
        ax.set_xticklabels(milestones, fontsize=6.6)
        ax.set_xlim(-0.48, 4.48)
        ax.set_ylim(*ylim)
        if idx == 0:
            ax.set_ylabel("Composite E2E Score")
        ax.set_title(stitle, fontsize=8.4, loc="left", pad=6)
        ax.text(
            0.03,
            0.04,
            note,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
            color=PALETTE["slate"],
            bbox={
                "boxstyle": "round,pad=0.17",
                "facecolor": "#FFFFFF",
                "edgecolor": PALETTE["grid"],
                "linewidth": 0.6,
            },
        )
        pfs.style_axes(ax, grid_axis="y")

    # ── Bottom Row: (e) Best-of-8 Musicality Closure & (f) Stage-C DPO Pareto ──
    bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.0], wspace=0.25
    )

    # Panel (e): 4-row true-scale dumbbell mini-axes (unified Emerald gain vector)
    sub_e = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=bot[0], hspace=0.58)
    mus_specs = [
        (r"Hold Sustain (dB, $\uparrow$)", -0.036, 0.242, (-0.18, 0.45), "+0.28 dB"),
        (
            r"Pitch-Repeat Jack Lift (pp, $\uparrow$)",
            1.56,
            4.70,
            (0.0, 6.7),
            "+3.14 pp",
        ),
        (r"Wandering Taps (%, $\downarrow$)", 40.36, 37.60, (34.4, 43.3), "−2.76 pp"),
        (r"Generic Staircases (%, $\downarrow$)", 10.60, 8.86, (7.2, 12.2), "−1.73 pp"),
    ]
    gain_col = PALETTE["emerald"]
    for mi, (mlbl, v0, v1, xlim, dtxt) in enumerate(mus_specs):
        axm = fig.add_subplot(sub_e[mi])
        axm.plot([v0, v1], [0, 0], color=gain_col, lw=3.0, zorder=2)
        axm.scatter(
            [v0],
            [0],
            s=52,
            facecolors="#FFFFFF",
            edgecolors=PALETTE["slate"],
            linewidths=1.6,
            zorder=4,
            label="N=1" if mi == 0 else None,
        )
        axm.scatter(
            [v1],
            [0],
            s=68,
            facecolors=gain_col,
            edgecolors="#FFFFFF",
            linewidths=0.75,
            zorder=5,
            label="Best-of-8 (N=8)" if mi == 0 else None,
        )
        axm.annotate(
            "",
            xy=(v1, 0),
            xytext=(v0, 0),
            arrowprops={"arrowstyle": "-|>", "color": gain_col, "lw": 1.4},
            zorder=3,
        )
        span = xlim[1] - xlim[0]
        left_v, right_v = (v0, v1) if v0 < v1 else (v1, v0)
        left_s = f"{left_v:+.2f}".replace("-", "−") if mi == 0 else f"{left_v:.2f}"
        right_s = f"{right_v:+.2f}".replace("-", "−") if mi == 0 else f"{right_v:.2f}"
        axm.text(
            left_v - 0.025 * span,
            0.0,
            left_s,
            ha="right",
            va="center",
            fontsize=7.3,
            color=PALETTE["ink"] if left_v == v1 else PALETTE["muted"],
            fontweight="bold" if left_v == v1 else "normal",
        )
        axm.text(
            right_v + 0.025 * span,
            0.0,
            right_s,
            ha="left",
            va="center",
            fontsize=7.3,
            color=PALETTE["ink"] if right_v == v1 else PALETTE["muted"],
            fontweight="bold" if right_v == v1 else "normal",
        )
        axm.text(
            xlim[1] - 0.01 * span,
            0.0,
            dtxt,
            ha="right",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=gain_col,
            bbox={
                "boxstyle": "round,pad=0.17",
                "facecolor": PALETTE["emerald_soft"],
                "edgecolor": gain_col,
                "linewidth": 0.65,
            },
        )
        axm.set_xlim(*xlim)
        axm.set_ylim(-0.62, 0.62)
        axm.set_yticks([0])
        axm.set_yticklabels(
            [mlbl], fontsize=7.6, fontweight="bold", color=PALETTE["slate"]
        )
        pfs.style_axes(axm, grid_axis="x", left_spine=False, bottom_spine=True)
        axm.tick_params(axis="y", length=0)
        axm.tick_params(axis="x", labelsize=6.9)
        if mi == 0:
            axm.legend(
                loc="lower right",
                bbox_to_anchor=(1.0, 1.01),
                ncol=2,
                fontsize=7.2,
                frameon=False,
            )

    fig.text(
        0.06,
        0.530,
        "(e)  Stage-B Best-of-8 Closes 4/4 Reference-Free Musicality Gaps",
        ha="left",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.06,
        0.500,
        "5-suite mean (N=1 → N=8, 0 violations); all 4 dimensions improve on 5/5 suites",
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["muted"],
    )

    # Panel (f): Stage-C Self-Distillation Pareto Frontier
    ax_f = fig.add_subplot(bot[1])
    ax_f.axhline(0.0, color=PALETTE["border"], lw=0.9, ls="--", zorder=1)
    ax_f.axvline(0.0, color=PALETTE["border"], lw=0.9, ls="--", zorder=1)
    ax_f.axvspan(
        0.0,
        2.25,
        ymin=0.56,
        ymax=1.0,
        color=PALETTE["emerald_soft"],
        alpha=0.70,
        zorder=0,
    )

    sft_x = np.array([-1.040, -1.806, -1.455, -1.867])
    sft_y = np.array([0.078, 0.074, 0.037, 0.096])
    dpo_x = np.array([0.421, 1.237, 1.765])
    dpo_y = np.array([-0.230, -0.181, -0.268])

    ax_f.scatter(
        [0.0],
        [0.0],
        s=75,
        marker="s",
        color=PALETTE["slate"],
        edgecolor="#FFFFFF",
        zorder=5,
        label="Fast Base (N=1)",
    )
    ax_f.scatter(
        [0.107],
        [0.232],
        s=165,
        marker="*",
        color=PALETTE["emerald"],
        edgecolor=PALETTE["ink"],
        lw=0.7,
        zorder=6,
        label="Best-of-8 Ceiling (N=8)",
    )
    ax_f.plot(
        sft_x,
        sft_y,
        marker="o",
        lw=1.4,
        ls=":",
        ms=6.0,
        color=PALETTE["crimson"],
        zorder=4,
        label="Stage-C SFT / ReST (N=1)",
    )
    ax_f.plot(
        dpo_x,
        dpo_y,
        marker="D",
        lw=1.6,
        ms=6.0,
        color=PALETTE["cobalt"],
        zorder=4,
        label="Stage-C Pure KL-DPO (LoRA, N=1)",
    )

    ax_f.annotate(
        "Best-of-8 wins\nboth axes (+0.23 pp KA)",
        xy=(0.107, 0.232),
        xytext=(0.55, 0.195),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["emerald"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["emerald"], "lw": 1.0},
    )
    ax_f.annotate(
        "SFT double-sharpening\ncollapses 4-gram diversity\n(−1.87 pp)",
        xy=(-1.867, 0.096),
        xytext=(-2.04, -0.12),
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.0},
    )
    ax_f.annotate(
        "Pure KL-DPO cures diversity\n(+1.77 pp) but trades KindAcc",
        xy=(1.765, -0.268),
        xytext=(0.18, -0.375),
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["cobalt"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["cobalt"], "lw": 1.0},
    )

    ax_f.set_xlim(-2.15, 2.15)
    ax_f.set_ylim(-0.42, 0.33)
    ax_f.set_xlabel(r"4-Gram Choreography Diversity $\Delta$ (pp vs. Fast N=1)")
    ax_f.set_ylabel(r"Matched Note-Kind Acc. $\Delta$ (pp)")
    pfs.style_axes(ax_f, grid_axis="both")
    ax_f.legend(loc="lower left", fontsize=7.0)

    fig.text(
        0.585,
        0.530,
        "(f)  Stage-C Self-Distillation Pareto Frontier",
        ha="left",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.585,
        0.500,
        "ID Canary (N=1): why Best-of-8 is promoted while Fast stays N=1",
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["muted"],
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.07)
    return fig


def build_f5_e2e_ood_and_musicality(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F5: 4-suite E2E progression, musicality closure, & DPO Pareto."""
    return pfs.save_fig(
        render_f5_e2e_ood_and_musicality(), out_dir, "F5_e2e_ood_and_musicality"
    )


def render_f6_bayes_anatomy() -> plt.Figure:
    """Render F6: Clean two-tier Stage-1 Empirical Bayes ceiling & error anatomy."""
    fig = plt.figure(figsize=(10.6, 5.05))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2.10, 1.12], hspace=0.26)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    diffs = ["Beginner", "Easy", "Medium", "Hard", "Challenge"]
    f1_obs = np.array([0.8751, 0.8144, 0.8280, 0.8579, 0.8809])
    f1_bayes = np.array([0.8797, 0.8229, 0.8254, 0.8589, 0.8817])
    same_bar = np.array([24.7, 48.9, 50.5, 29.2, 32.5])
    unan8 = np.array([59.9, 57.6, 62.3, 59.9, 56.4])
    x = np.arange(len(diffs))
    w = 0.32

    ax_top.bar(
        x - w / 2,
        f1_obs,
        width=w,
        color=PALETTE["cobalt"],
        edgecolor="none",
        label="Observed 8-Model F1 @ 0.50",
        zorder=3,
    )
    ax_top.bar(
        x + w / 2,
        f1_bayes,
        width=w,
        color=PALETTE["grid"],
        edgecolor=PALETTE["slate"],
        linewidth=0.85,
        label="Empirical Bayes F1 Ceiling (50-bin cal.)",
        zorder=3,
    )
    for idx, (vo, vb) in enumerate(zip(f1_obs, f1_bayes, strict=True)):
        gap_pp = (vo - vb) * 100.0
        ax_top.text(
            x[idx] - w / 2,
            vo + 0.0035,
            f"{vo:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["cobalt"],
        )
        ax_top.text(
            x[idx] + w / 2,
            vb + 0.0035,
            f"{vb:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=PALETTE["slate"],
        )
        if idx == 2:
            ax_top.annotate(
                f"Meets Bayes ceiling ({gap_pp:+.2f} pp)",
                xy=(x[idx], max(vo, vb) + 0.015),
                xytext=(1.22, 0.903),
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["emerald"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["emerald"], "lw": 1.1},
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": PALETTE["emerald_soft"],
                    "edgecolor": PALETTE["emerald"],
                    "linewidth": 0.75,
                },
            )

    ax_top.set_ylim(0.785, 0.946)
    ax_top.set_ylabel("AllPAD 48-Slot F1")
    pfs.style_axes(ax_top, grid_axis="y", bottom_spine=False)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.tick_params(axis="x", length=0)
    ax_top.legend(loc="upper right", ncol=2, fontsize=7.8)

    fig.text(
        0.08,
        0.955,
        "Stage-1 Placement Approaches the Empirical Bayes Ceiling",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.08,
        0.905,
        "Top: Observed F1 vs. calibrated Bayes ceiling  ·  Bottom: Same-bar multi-modal swaps & 8/8 model unanimity",
        ha="left",
        va="top",
        fontsize=8.0,
        color=PALETTE["muted"],
    )

    bar_c = [
        PALETTE["indigo"] if i in (1, 2) else PALETTE["mid_gray"] for i in range(5)
    ]
    ax_bot.bar(
        x,
        same_bar,
        width=0.44,
        color=bar_c,
        alpha=0.88,
        zorder=2,
    )
    (line_un,) = ax_bot.plot(
        x,
        unan8,
        marker="o",
        lw=1.8,
        ms=6.0,
        color=PALETTE["ink"],
        label="8/8 model unanimous errors (%)",
        zorder=4,
    )
    for idx, (sb, un) in enumerate(zip(same_bar, unan8, strict=True)):
        ax_bot.text(
            x[idx],
            sb - 4.0,
            f"{sb:.1f}%",
            ha="center",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color="#FFFFFF",
            zorder=5,
        )
        ax_bot.text(
            x[idx],
            un + 3.5,
            f"{un:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=5,
        )

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(diffs, fontsize=8.6, fontweight="bold")
    ax_bot.set_ylim(0, 86)
    ax_bot.set_ylabel("Error Share (%)")
    pfs.style_axes(ax_bot, grid_axis="y")
    swap_handle = mpatches.Patch(
        facecolor=PALETTE["indigo"],
        alpha=0.88,
        label="Same-bar multi-modal swaps (Easy/Med peak)",
    )
    ax_bot.legend(
        handles=[swap_handle, line_un],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.03),
        ncol=2,
        fontsize=7.5,
        frameon=False,
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.10)
    return fig


def build_f6_bayes_anatomy(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F6: Stage-1 Empirical Bayes ceiling & error anatomy."""
    return pfs.save_fig(render_f6_bayes_anatomy(), out_dir, "F6_bayes_anatomy")


__all__ = [
    "build_f5_e2e_ood_and_musicality",
    "build_f6_bayes_anatomy",
    "render_f5_e2e_ood_and_musicality",
    "render_f6_bayes_anatomy",
]
