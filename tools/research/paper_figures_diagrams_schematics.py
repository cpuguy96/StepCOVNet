"""Inline vector schematics for StepCOVNet F2 pipeline stage cards."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE


def _draw_spec_lines(
    ax: plt.Axes,
    x: float,
    y_top: float,
    h: float,
    lines: list[str],
    *,
    fontsize: float = 6.95,
) -> None:
    """Render concise technical specification lines inside a stage card."""
    step = h / max(len(lines), 1)
    for idx, line in enumerate(lines):
        ax.text(
            x,
            y_top - idx * step,
            line,
            ha="left",
            va="top",
            fontsize=fontsize,
            color=PALETTE["slate"],
            zorder=4,
        )


def _draw_well(
    ax: plt.Axes, x: float, y: float, w: float, h: float, title: str
) -> None:
    """Draw a recessed light schematic frame with tiny uppercase header."""
    pfs.draw_rounded_box(
        ax,
        x,
        y,
        w,
        h,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["grid"],
        linewidth=0.75,
        rounding=0.008,
        zorder=3,
    )
    ax.text(
        x + 0.007,
        y + h - 0.007,
        title,
        ha="left",
        va="top",
        fontsize=5.8,
        fontweight="bold",
        color=PALETTE["muted"],
        zorder=4,
    )


def draw_tier1_schematics(
    ax: plt.Axes,
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
    b3: tuple[float, float, float, float],
) -> None:
    """Populate Tier-1 cards (1 Raw Audio, 2 Beat Sync, 3 Feature Stack)."""
    x1, y1, w1, h1 = b1
    wh1 = h1 * 0.56
    wy1 = y1 + h1 - wh1
    _draw_well(ax, x1, wy1, w1, wh1, "WAVEFORM · MP3 / OGG / WAV")
    bars = [
        0.22,
        0.45,
        0.85,
        0.55,
        0.30,
        0.72,
        0.96,
        0.62,
        0.35,
        0.50,
        0.88,
        0.64,
        0.40,
        0.78,
        0.92,
        0.48,
        0.28,
        0.66,
    ]
    xs = np.linspace(x1 + 0.012, x1 + w1 - 0.012, len(bars))
    ymid, amp = wy1 + wh1 * 0.40, wh1 * 0.30
    for bx, bh in zip(xs, bars, strict=True):
        col = PALETTE["cyan"] if bh > 0.75 else PALETTE["mid_gray"]
        ax.plot(
            [bx, bx],
            [ymid - bh * amp, ymid + bh * amp],
            color=col,
            lw=1.7,
            solid_capstyle="round",
            zorder=4,
        )
    _draw_spec_lines(
        ax,
        x1,
        wy1 - 0.010,
        h1 - wh1 - 0.004,
        [
            "Zero human .sm beat grid",
            "Target difficulty densities · 0 genre knobs",
        ],
        fontsize=6.8,
    )

    x2, y2, w2, h2 = b2
    wh2 = h2 * 0.56
    wy2 = y2 + h2 - wh2
    _draw_well(ax, x2, wy2, w2, wh2, "RAW → SYNC BEAT LATTICE (4/4 ANCHOR)")
    y_raw, y_syn = wy2 + wh2 * 0.57, wy2 + wh2 * 0.22
    ax.text(
        x2 + 0.008,
        y_raw,
        "Raw",
        ha="left",
        va="center",
        fontsize=5.8,
        color=PALETTE["muted"],
        zorder=4,
    )
    ax.text(
        x2 + 0.008,
        y_syn,
        "Sync",
        ha="left",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=PALETTE["cyan"],
        zorder=4,
    )
    gx_l, gx_r = x2 + 0.044, x2 + w2 - 0.014
    ax.plot([gx_l, gx_r], [y_raw, y_raw], color=PALETTE["grid"], lw=0.8, zorder=3.5)
    ax.plot(
        [gx_l, gx_r], [y_syn, y_syn], color=PALETTE["cyan_border"], lw=1.0, zorder=3.5
    )
    sync_xs = np.linspace(gx_l + 0.006, gx_r - 0.006, 8)
    jitters = [0.005, -0.006, 0.004, 0.007, -0.005, 0.005, -0.004, 0.006]
    for bi, (sx, jt) in enumerate(zip(sync_xs, jitters, strict=True)):
        rx = sx + jt
        ax.plot(
            [rx, rx],
            [y_raw - 0.008, y_raw + 0.008],
            color=PALETTE["mid_gray"],
            lw=1.1,
            zorder=4,
        )
        ax.plot(
            [rx, sx],
            [y_raw - 0.008, y_syn + 0.009],
            color=PALETTE["cyan"],
            lw=0.75,
            alpha=0.55,
            zorder=4,
        )
        if bi % 4 == 0:
            ax.scatter(
                [sx],
                [y_syn],
                marker="D",
                s=22,
                color=PALETTE["crimson"],
                edgecolor="#FFFFFF",
                lw=0.4,
                zorder=5,
            )
        else:
            ax.scatter([sx], [y_syn], marker="o", s=13, color=PALETTE["cyan"], zorder=5)
    _draw_spec_lines(
        ax,
        x2,
        wy2 - 0.010,
        h2 - wh2 - 0.004,
        [
            "50 Hz pure-PyTorch Beat This! + octave-folded lattice",
            "Int-BPM lock · per-section attack snap & Beat-0 guard",
        ],
        fontsize=6.8,
    )

    x3, y3, w3, h3 = b3
    wh3 = h3 * 0.78
    wy3 = y3 + h3 - wh3
    _draw_well(ax, x3, wy3, w3, wh3, "SHARED 48-FRAME / BEAT FEATURE MATRIX")
    layers = [
        ("Tri-SSL", "OMAR-RQ · MuQ · MERT", PALETTE["cyan"]),
        ("44.1k Flux", "48-ch spectral transients", PALETTE["sky"]),
        ("Demucs", "36-ch 4-stem + 3-band drums", PALETTE["teal"]),
        ("Beat Phase", "4/4 downbeat & meter", PALETTE["slate"]),
    ]
    ly_top, lstep = wy3 + wh3 - 0.026, (wh3 - 0.030) / 4.0
    for li, (lname, lsub, lcol) in enumerate(layers):
        ly = ly_top - li * lstep
        pfs.draw_rounded_box(
            ax,
            x3 + 0.008,
            ly - 0.014,
            w3 - 0.016,
            0.019,
            facecolor="#FFFFFF",
            edgecolor=PALETTE["grid"],
            linewidth=0.6,
            rounding=0.004,
            zorder=4,
        )
        pfs.draw_rounded_box(
            ax,
            x3 + 0.008,
            ly - 0.014,
            0.005,
            0.019,
            facecolor=lcol,
            edgecolor="none",
            rounding=0.002,
            zorder=5,
        )
        ax.text(
            x3 + 0.018,
            ly - 0.0045,
            lname,
            ha="left",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            color=lcol,
            zorder=5,
        )
        ax.text(
            x3 + w3 - 0.014,
            ly - 0.0045,
            lsub,
            ha="right",
            va="center",
            fontsize=5.8,
            color=PALETTE["slate"],
            zorder=5,
        )
    ax.text(
        x3,
        wy3 - 0.008,
        "Zero-copy reuse across all 5 difficulties",
        ha="left",
        va="top",
        fontsize=6.7,
        fontweight="bold",
        color=PALETTE["cyan"],
        zorder=4,
    )


def _draw_stage1_and_stage2a(
    ax: plt.Axes,
    b4: tuple[float, float, float, float],
    b5: tuple[float, float, float, float],
) -> None:
    """Populate Card 4 (Stage 1: Place) and Card 5 (Stage 2A: Plan)."""
    x4, y4, w4, h4 = b4
    split4 = w4 * 0.555
    _draw_spec_lines(
        ax,
        x4,
        y4 + h4 - 0.003,
        h4 - 0.004,
        [
            "3 families: UNet-DeltaNet, Axial2D, Conformer",
            "Density-conditioned 48-slot grid (τ = 0.505)",
            "Sustain-body HoldAct head (AUROC 0.674)",
            "Swung-slot folding & audible intro rescues",
        ],
    )
    sx4, sy4 = x4 + split4 + 0.008, y4 + 0.004
    sw4, sh4 = w4 - split4 - 0.008, h4 - 0.008
    _draw_well(ax, sx4, sy4, sw4, sh4, "ONSET PEAKS + HOLDACT")
    probs = [0.88, 0.14, 0.72, 0.18, 0.91, 0.20, 0.16, 0.84, 0.25, 0.79]
    pxs = np.linspace(sx4 + 0.012, sx4 + sw4 - 0.020, len(probs))
    y_base, bar_h = sy4 + sh4 * 0.42, sh4 * 0.36
    ax.plot(
        [sx4 + 0.008, sx4 + sw4 - 0.014],
        [y_base, y_base],
        color=PALETTE["border"],
        lw=0.85,
        zorder=3.8,
    )
    y_thr = y_base + 0.50 * bar_h
    ax.plot(
        [sx4 + 0.008, sx4 + sw4 - 0.016],
        [y_thr, y_thr],
        color=PALETTE["muted"],
        lw=0.75,
        ls="--",
        zorder=4,
    )
    ax.text(
        sx4 + sw4 - 0.006,
        y_thr,
        "τ",
        ha="right",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        color=PALETTE["muted"],
        zorder=5,
    )
    for bx, pr in zip(pxs, probs, strict=True):
        col = PALETTE["indigo"] if pr >= 0.5 else PALETTE["border"]
        ax.plot(
            [bx, bx],
            [y_base, y_base + pr * bar_h],
            color=col,
            lw=2.3,
            solid_capstyle="butt",
            zorder=4.5,
        )
    pfs.draw_rounded_box(
        ax,
        pxs[4],
        sy4 + 0.012,
        pxs[7] - pxs[4],
        0.024,
        facecolor=PALETTE["emerald_soft"],
        edgecolor=PALETTE["emerald"],
        linewidth=0.95,
        rounding=0.005,
        zorder=4.5,
    )
    ax.text(
        (pxs[4] + pxs[7]) / 2,
        sy4 + 0.024,
        "HoldAct",
        ha="center",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=PALETTE["emerald"],
        zorder=5,
    )

    x5, y5, w5, h5 = b5
    split5 = w5 * 0.555
    _draw_spec_lines(
        ax,
        x5,
        y5 + h5 - 0.003,
        h5 - 0.004,
        [
            "Full-song bidirectional RoPE-SDPA Conformer",
            "MuQ + 44.1 kHz 36-ch HT Demucs stems",
            "Soft Tap / Jump / Hold priors (zero hard lock)",
            r"Linear $w=0.5 \cdot \beta_{\mathrm{nk}}=0.15 \cdot \beta_{\mathrm{jmp}}=0.25$",
        ],
    )
    sx5, sy5 = x5 + split5 + 0.008, y5 + 0.004
    sw5, sh5 = w5 - split5 - 0.008, h5 - 0.008
    _draw_well(ax, sx5, sy5, sw5, sh5, "BIDIRECTIONAL FULL-SONG TRELLIS")
    y_bi = sy5 + sh5 - 0.032
    ax.annotate(
        "",
        xy=(sx5 + sw5 - 0.012, y_bi),
        xytext=(sx5 + 0.012, y_bi),
        arrowprops={"arrowstyle": "<->", "color": PALETTE["indigo"], "lw": 0.9},
        zorder=4,
    )
    y_free, y_hold = sy5 + sh5 * 0.48, sy5 + sh5 * 0.25
    ax.text(
        sx5 + 0.008,
        y_free,
        "Free",
        ha="left",
        va="center",
        fontsize=5.5,
        color=PALETTE["muted"],
        zorder=4,
    )
    ax.text(
        sx5 + 0.008,
        y_hold,
        "Hold",
        ha="left",
        va="center",
        fontsize=5.5,
        color=PALETTE["emerald"],
        zorder=4,
    )
    txs = np.linspace(sx5 + 0.044, sx5 + sw5 - 0.014, 5)
    t_path = [
        (txs[0], y_free, PALETTE["slate"]),
        (txs[1], y_free, PALETTE["indigo"]),
        (txs[2], y_hold, PALETTE["emerald"]),
        (txs[3], y_hold, PALETTE["emerald"]),
        (txs[4], y_free, PALETTE["slate"]),
    ]
    for ti in range(len(t_path) - 1):
        ax.plot(
            [t_path[ti][0], t_path[ti + 1][0]],
            [t_path[ti][1], t_path[ti + 1][1]],
            color=PALETTE["indigo"],
            lw=1.1,
            alpha=0.65,
            zorder=4,
        )
    for tx_p, ty_p, tcol in t_path:
        ax.scatter(
            [tx_p], [ty_p], s=26, color=tcol, edgecolor="#FFFFFF", lw=0.5, zorder=5
        )
    y_key = sy5 + 0.012
    for kx_off, kcol, klbl in (
        (0.014, PALETTE["slate"], "Tap"),
        (0.062, PALETTE["indigo"], "Jump"),
        (0.118, PALETTE["emerald"], "Hold"),
    ):
        ax.scatter([sx5 + kx_off], [y_key], s=14, color=kcol, zorder=5)
        ax.text(
            sx5 + kx_off + 0.008,
            y_key,
            klbl,
            ha="left",
            va="center",
            fontsize=5.4,
            color=PALETTE["slate"],
            zorder=5,
        )


def _draw_stage2b_and_stageb(
    ax: plt.Axes,
    b6: tuple[float, float, float, float],
    b7: tuple[float, float, float, float],
    x_aspect: float,
) -> None:
    """Populate Card 6 (Stage 2B: Select) and Card 7 (Stage B: Rerank & Export)."""
    x6, y6, w6, h6 = b6
    split6 = w6 * 0.565
    _draw_spec_lines(
        ax,
        x6,
        y6 + h6 - 0.003,
        h6 - 0.004,
        [
            "4 V₄ families: DeltaNet, GLA, ITGPT, DDCL",
            "Causal Motif v3 (top-8) + 6-d drum-sim",
            "Kind-cal. GRU MetaStacker (OOF NLL 0.7241)",
            "Hard mask + MBR beam-4 + jack/rate guards",
        ],
    )
    sx6, sy6 = x6 + split6 + 0.008, y6 + 0.004
    sw6, sh6 = w6 - split6 - 0.008, h6 - 0.008
    _draw_well(ax, sx6, sy6, sw6, sh6, "V₄ MIRROR + MOTIF v3")
    ym6 = sy6 + sh6 * 0.62
    pfs.draw_arrow_glyph(
        ax,
        sx6 + sw6 * 0.24,
        ym6,
        0,
        size=0.013,
        facecolor=PALETTE["indigo"],
        edgecolor="none",
        aspect=x_aspect,
    )
    ax.text(
        sx6 + sw6 * 0.50,
        ym6,
        "↔ V₄",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=PALETTE["indigo"],
        zorder=5,
    )
    pfs.draw_arrow_glyph(
        ax,
        sx6 + sw6 * 0.76,
        ym6,
        3,
        size=0.013,
        facecolor=PALETTE["indigo"],
        edgecolor="none",
        aspect=x_aspect,
    )
    y_mot = sy6 + sh6 * 0.20
    pfs.draw_rounded_box(
        ax,
        sx6 + 0.009,
        y_mot - 0.012,
        sw6 * 0.36,
        0.024,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["cyan"],
        linewidth=0.75,
        rounding=0.005,
        zorder=4,
    )
    pfs.draw_rounded_box(
        ax,
        sx6 + sw6 * 0.58,
        y_mot - 0.012,
        sw6 * 0.34,
        0.024,
        facecolor=PALETTE["indigo_soft"],
        edgecolor=PALETTE["indigo"],
        linewidth=0.75,
        rounding=0.005,
        zorder=4,
    )
    ax.text(
        sx6 + 0.009 + sw6 * 0.18,
        y_mot,
        "Prev (t′<t)",
        ha="center",
        va="center",
        fontsize=5.5,
        fontweight="bold",
        color=PALETTE["cyan"],
        zorder=5,
    )
    ax.text(
        sx6 + sw6 * 0.75,
        y_mot,
        "Now (t)",
        ha="center",
        va="center",
        fontsize=5.5,
        fontweight="bold",
        color=PALETTE["indigo"],
        zorder=5,
    )
    ax.add_patch(
        mpatches.FancyArrowPatch(
            (sx6 + 0.009 + sw6 * 0.36, y_mot + 0.004),
            (sx6 + sw6 * 0.58, y_mot + 0.004),
            arrowstyle="-|>",
            mutation_scale=8.0,
            connectionstyle="arc3,rad=-0.42",
            color=PALETTE["indigo"],
            linewidth=1.15,
            zorder=6,
        )
    )

    x7, y7, w7, h7 = b7
    split7 = w7 * 0.545
    _draw_spec_lines(
        ax,
        x7,
        y7 + h7 - 0.003,
        h7 - 0.004,
        [
            "Batched N = 8 candidates (V₄ Z-score)",
            "Ref-free verifier: sustain · jack · staircase",
            "11/11 guardrails PASS · 0 viol. · 0 collisions",
            "Exports playable StepMania .sm song pack",
        ],
    )
    sx7, sy7 = x7 + split7 + 0.008, y7 + 0.004
    sw7, sh7 = w7 - split7 - 0.008, h7 - 0.008
    _draw_well(ax, sx7, sy7, sw7, sh7, "BEST-OF-8 → .SM HIGHWAY")
    scores = [0.42, 0.58, 0.36, 0.65, 0.52, 0.94, 0.61, 0.48]
    cxs = np.linspace(sx7 + 0.010, sx7 + sw7 * 0.46, 8)
    yb7, sh_bar = sy7 + 0.015, sh7 * 0.62
    for ci, (cx_b, sc) in enumerate(zip(cxs, scores, strict=True)):
        col = PALETTE["emerald"] if ci == 5 else PALETTE["border"]
        ax.plot(
            [cx_b, cx_b],
            [yb7, yb7 + sc * sh_bar],
            color=col,
            lw=2.3,
            solid_capstyle="butt",
            zorder=4.5,
        )
    ax.text(
        cxs[5],
        yb7 + 0.96 * sh_bar,
        "★",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=PALETTE["emerald"],
        zorder=5,
    )
    hw_x0, hw_w = sx7 + sw7 * 0.51, sw7 * 0.44
    pfs.draw_rounded_box(
        ax,
        hw_x0,
        sy7 + 0.010,
        hw_w,
        sh7 - 0.032,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["grid"],
        linewidth=0.65,
        rounding=0.005,
        zorder=4,
    )
    lane_xs = np.linspace(hw_x0 + hw_w * 0.19, hw_x0 + hw_w * 0.81, 4)
    for lx in lane_xs:
        ax.plot(
            [lx, lx],
            [sy7 + 0.014, sy7 + sh7 - 0.026],
            color=PALETTE["grid"],
            lw=0.6,
            zorder=4.2,
        )
    pfs.draw_rounded_box(
        ax,
        lane_xs[1] - 0.0045,
        sy7 + 0.022,
        0.009,
        sh7 * 0.38,
        facecolor=PALETTE["emerald_soft"],
        edgecolor=PALETTE["emerald"],
        linewidth=0.8,
        rounding=0.003,
        zorder=4.5,
    )
    for l_idx, y_frac in ((0, 0.25), (1, 0.60), (3, 0.42), (2, 0.74)):
        pfs.draw_arrow_glyph(
            ax,
            lane_xs[l_idx],
            sy7 + 0.010 + y_frac * (sh7 - 0.032),
            l_idx,
            size=0.0082,
            facecolor=PALETTE["crimson"],
            edgecolor="none",
            aspect=x_aspect,
            zorder=5,
        )


def draw_tier2_schematics(
    ax: plt.Axes,
    b4: tuple[float, float, float, float],
    b5: tuple[float, float, float, float],
    b6: tuple[float, float, float, float],
    b7: tuple[float, float, float, float],
    x_aspect: float,
) -> None:
    """Populate all four Tier-2 choreography and verification cards."""
    _draw_stage1_and_stage2a(ax, b4, b5)
    _draw_stage2b_and_stageb(ax, b6, b7, x_aspect)


__all__ = ["draw_tier1_schematics", "draw_tier2_schematics"]
