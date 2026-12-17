"""Secondary figure builders (F3, F4) and shared styling for paper figures."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito / publication palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#4D5B6A",
    "light_gray": "#E9EEF2",
    "mid_gray": "#8C9BA5",
    "bg_tint": "#F8FAFC",
}


def apply_pub_style() -> None:
    """Configure crisp publication-grade Matplotlib typography and axes."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(
    fig: plt.Figure, out_dir: pathlib.Path, stem: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Save figure as both vector PDF and 300-DPI PNG, then close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return pdf_path, png_path


def build_f3_scaling_and_raw_audio(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F3: Data scaling curves and raw-audio beat tracking vs oracle."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): Scaling across D-final (48v) and D-padexp (AllPAD 94v)
    n_dfinal = np.array([48, 197, 294, 1713])
    f1_const = np.array([0.7719, 0.8181, 0.8276, np.nan])
    f1_recipe = np.array([np.nan, np.nan, 0.8497, 0.8649])

    n_allpad = np.array([925, 6468])
    f1_allpad_solo = np.array([0.7995, 0.8594])
    f1_allpad_ens = np.array([np.nan, 0.8650])

    ax1.plot(
        n_dfinal[:3],
        f1_const[:3],
        marker="o",
        linewidth=2.0,
        markersize=6.5,
        color=PALETTE["sky"],
        label="D-final 48v: ITGPT MERT L6 (const LR)",
    )
    ax1.plot(
        n_dfinal[2:],
        f1_recipe[2:],
        marker="s",
        linewidth=2.2,
        markersize=6.8,
        color=PALETTE["blue"],
        label="D-final 48v: Multi-layer MERT + Recipe",
    )
    ax1.plot(
        n_allpad,
        f1_allpad_solo,
        marker="^",
        linewidth=2.2,
        markersize=7.2,
        color=PALETTE["vermilion"],
        label="AllPAD 94v: Solo Stage-1 (409 -> 1,859 songs)",
    )
    ax1.scatter(
        [6468],
        [f1_allpad_ens[1]],
        marker="*",
        s=155,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        linewidth=0.7,
        zorder=6,
        label="AllPAD 94v: 8m OOF Ensemble (0.8650)",
    )

    for xv, yv, txt, dy in [
        (48, 0.7719, "0.772", 0.006),
        (197, 0.8181, "0.818", 0.006),
        (294, 0.8276, "0.828", -0.011),
        (360, 0.8497, "0.850", -0.008),
        (1713, 0.8649, "0.865", 0.006),
        (760, 0.7995, "0.800\n(Arm 1)", -0.017),
        (6468, 0.8594, "0.859", -0.013),
        (6468, 0.8650, "0.865", 0.007),
    ]:
        ax1.text(
            xv,
            yv + dy,
            txt,
            ha="center",
            va="bottom" if dy > 0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
        )

    ax1.annotate(
        "5x sync-normalized D-padexp\n(+5.99 pp solo S1;\nS2 OOF NLL 0.804 -> 0.734)",
        xy=(6468, 0.858),
        xytext=(1450, 0.768),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["vermilion"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#FFF7ED",
            "ec": PALETTE["vermilion"],
        },
    )

    ax1.set_xscale("log")
    ax1.set_xticks([48, 200, 300, 1000, 1713, 6468])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlim(38, 10500)
    ax1.set_ylim(0.755, 0.902)
    ax1.set_xlabel("Training Charts (log scale)")
    ax1.set_ylabel("Validation M-slot48 F1")
    ax1.set_title("(a) Monotonic Scaling Across D-final & 5x D-padexp")
    ax1.grid(True, which="major", alpha=0.55)
    ax1.legend(
        loc="upper left",
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.94,
    )

    # Panel (b): Raw-audio beat tracking progression vs oracle .sm grid
    stages = [
        "Librosa\nRaw",
        "BeatThis\nCenter",
        "BeatThis\nEdge",
        "Librosa\nReg+Snap",
        "BeatThis\nLattice",
        "BeatThis\nFull",
    ]
    arm_k = np.array([0.0369, 0.5804, 0.7151, 0.7593, 0.8004, 0.8204])
    zs_1713 = np.array([0.0369, 0.5804, 0.7128, 0.7636, 0.7940, 0.8196])
    x2 = np.arange(len(stages))
    w2 = 0.36

    b1 = ax2.bar(
        x2 - w2 / 2,
        arm_k,
        width=w2,
        color=PALETTE["navy"],
        edgecolor="#0F172A",
        linewidth=0.7,
        label="Arm K (fine-tuned)",
    )
    ax2.bar(
        x2 + w2 / 2,
        zs_1713,
        width=w2,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        linewidth=0.7,
        label="Zero-Shot 1,713t (0 Fraxtil)",
    )
    ax2.axhline(
        0.8125,
        color=PALETTE["navy"],
        linestyle="--",
        linewidth=1.1,
        label="Oracle .sm grid: Arm K (0.8125)",
    )
    ax2.axhline(
        0.8021,
        color=PALETTE["teal"],
        linestyle=":",
        linewidth=1.2,
        label="Oracle .sm grid: ZS 1,713t (0.8021)",
    )

    for idx, (bar, val) in enumerate(zip(b1, arm_k, strict=True)):
        if idx < 5:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.014,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["navy"],
            )
    ax2.annotate(
        "Arm K: 0.8204 (101.0%)\nZS 1,713t: 0.8196 (102.2%)",
        xy=(x2[-1], 0.822),
        xytext=(3.15, 0.905),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["navy"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": PALETTE["navy"]},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0.0, 0.99)
    ax2.set_ylabel("End-to-End +/-20 ms Event F1 (0 .sm beats)")
    ax2.set_title("(b) Raw-Audio Beat Tracking Surpasses Oracle .sm Grids")
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    return save_fig(fig, out_dir, "F3_scaling_and_raw_audio")


def build_f4_e2e_ood_and_anatomy(
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build F4: ID + Blind OOD M-e2e-11g progression & Easy/Med Bayes anatomy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.9, 4.4))

    # Panel (a): M-e2e-11g progression across ID AllPAD + Blind OOD Cute & Sweet3
    milestones = [
        "Legacy\n(FAIL)",
        "7m Recal\n(PASS)",
        "top8_kdv13\n+Roll",
        "HoldAct\nRecal",
        "Tri-SSL\nBal8m",
        "+s1jit06\n(12-13)",
        "44k+MG\nkindcal+sjd",
    ]
    allpad_hist = np.array([0.9125, 0.9139, 0.9134, 0.9144, 0.91494, 0.91506])
    cute_hist = np.array([0.9099, 0.9109, 0.9111, 0.9120, 0.91333, 0.91390])
    sweet3_hist = np.array([0.9115, 0.9152, 0.9149, 0.9160, 0.91706, 0.91801])
    # Paired HEAD repro (x=5) -> Promoted 44k+MG kindcal + sjd0.5 (x=6)
    allpad_pair = np.array([0.91485, 0.91579])
    cute_pair = np.array([0.91336, 0.91354])
    sweet3_pair = np.array([0.91831, 0.91926])
    x1 = np.arange(len(milestones))
    x_hist = x1[:6]
    x_pair = x1[5:]

    ax1.plot(
        x_hist,
        sweet3_hist,
        marker="D",
        linewidth=2.2,
        markersize=6.0,
        color=PALETTE["teal"],
        label="Blind OOD Sweet3 (32ch)",
    )
    ax1.plot(
        x_hist,
        allpad_hist,
        marker="o",
        linewidth=2.2,
        markersize=6.2,
        color=PALETTE["navy"],
        label="ID AllPAD 94v+2 (104ch)",
    )
    ax1.plot(
        x_hist,
        cute_hist,
        marker="s",
        linewidth=2.2,
        markersize=6.0,
        color=PALETTE["vermilion"],
        label="Blind OOD Cute (90ch)",
    )
    # Paired HEAD repro (hollow marker at x=5) -> Promoted champion (filled marker at x=6)
    for pair_vals, mkr, col in [
        (sweet3_pair, "D", PALETTE["teal"]),
        (allpad_pair, "o", PALETTE["navy"]),
        (cute_pair, "s", PALETTE["vermilion"]),
    ]:
        ax1.plot(
            x_pair,
            pair_vals,
            linestyle="--",
            linewidth=2.0,
            color=col,
            zorder=4,
        )
        ax1.scatter(
            [x_pair[0]],
            [pair_vals[0]],
            marker=mkr,
            s=34,
            facecolors="#FFFFFF",
            edgecolors=col,
            linewidths=1.4,
            zorder=5,
        )
        ax1.scatter(
            [x_pair[1]],
            [pair_vals[1]],
            marker=mkr,
            s=42,
            facecolors=col,
            edgecolors="#0F172A",
            linewidths=0.7,
            zorder=6,
        )

    ax1.axvspan(-0.35, 0.45, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.text(
        0.05,
        0.9193,
        "XO/Candle\nFAIL",
        ha="center",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color="#991B1B",
    )

    for val, col, dy, txt in [
        (sweet3_pair[1], PALETTE["teal"], 0.00038, "0.9193 (+9.5b)"),
        (allpad_pair[1], PALETTE["navy"], 0.00038, "0.9158 (+9.4b)"),
        (cute_pair[1], PALETTE["vermilion"], -0.00062, "0.9135 (+1.8b)"),
    ]:
        ax1.text(
            x1[-1] + 0.04,
            val + dy,
            txt,
            ha="right",
            va="bottom" if dy > 0 else "top",
            fontsize=7.3,
            fontweight="bold",
            color=col,
        )

    ax1.text(
        2.55,
        0.9189,
        "Blind MG OOD (198ch): 0.8857 (+3.2b)\n(+21b ev20, -16% fjack; dashed=paired repro)",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": PALETTE["blue"]},
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(milestones, fontsize=7.8)
    ax1.set_xlim(-0.35, 6.48)
    ax1.set_ylim(0.9090, 0.9206)
    ax1.set_ylabel("M-e2e-11g Composite e2e_score")
    ax1.set_title("(a) 11-Guardrail ID & Blind OOD Sweep (4/4 Paired Sweep)")
    ax1.grid(True, alpha=0.55)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.94)

    # Panel (b): Stage-1 Difficulty Error Anatomy (NOTE-20261214-01)
    diffs = ["Beginner", "Easy", "Medium", "Hard", "Challenge"]
    f1_obs = np.array([0.8751, 0.8144, 0.8280, 0.8579, 0.8809])
    f1_bayes = np.array([0.8797, 0.8229, 0.8254, 0.8589, 0.8817])
    same_bar = np.array([24.7, 48.9, 50.5, 29.2, 32.5])
    unan8 = np.array([59.9, 57.6, 62.3, 59.9, 56.4])
    x2 = np.arange(len(diffs))
    w2 = 0.34

    b_obs = ax2.bar(
        x2 - w2 / 2,
        f1_obs,
        width=w2,
        color=PALETTE["blue"],
        edgecolor="#0F172A",
        linewidth=0.7,
        label="Observed 8m F1 @ 0.50",
    )
    ax2.bar(
        x2 + w2 / 2,
        f1_bayes,
        width=w2,
        color="#CBD5E1",
        edgecolor="#475569",
        hatch="///",
        linewidth=0.7,
        label="Empirical Bayes F1 ceiling",
    )

    for idx, (bar, vo, _vb, sb, un) in enumerate(
        zip(b_obs, f1_obs, f1_bayes, same_bar, unan8, strict=True)
    ):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            vo + 0.003,
            f"{vo:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        ax2.text(
            x2[idx],
            0.766,
            f"Bar:{sb:.1f}%\n8/8:{un:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#334155",
            bbox={
                "boxstyle": "round,pad=0.16",
                "fc": "#FFF7ED" if idx in (1, 2) else "#F8FAFC",
                "ec": PALETTE["vermilion"] if idx in (1, 2) else "#CBD5E1",
                "lw": 0.7,
            },
        )

    ax2.annotate(
        "Med meets Bayes ceiling\n(0.828 vs 0.825);\n50.5% SameBar swaps",
        xy=(2.0, 0.831),
        xytext=(0.75, 0.900),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["vermilion"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#FFF7ED",
            "ec": PALETTE["vermilion"],
        },
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(diffs)
    ax2.set_ylim(0.755, 0.945)
    ax2.set_ylabel("AllPAD 94v M-slot48 F1")
    ax2.set_title("(b) Stage-1 Difficulty Anatomy & Empirical Bayes Ceiling")
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.94)

    fig.tight_layout(w_pad=2.2)
    return save_fig(fig, out_dir, "F4_e2e_ood_and_anatomy")
