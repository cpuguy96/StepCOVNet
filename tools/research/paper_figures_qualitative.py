"""Qualitative audio-to-step-chart case study figure (F7).

Renders real generated outputs directly from the committed CC0-1.0 interactive
track ``web/public/samples/fight-for-future.sm`` alongside a verified 4-bar
syncopated excerpt comparing human ground truth and raw-audio StepCOVNet output
on *Everyday (Remix)* (Hard, 174 BPM).
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from stepcovnet.dataset_prep import simfile_parser
from tools.research import paper_figures_qual_data as qdata
from tools.research import paper_figures_style as pfs

PALETTE = pfs.PALETTE
PANEL_COLORS = pfs.PANEL_COLORS

_FFF_ENV_48_64 = qdata._FFF_ENV_48_64
_EVERYDAY_ENV_32_48 = qdata._EVERYDAY_ENV_32_48
_EVERYDAY_GT_HARD = qdata._EVERYDAY_GT_HARD
_EVERYDAY_GEN_HARD = qdata._EVERYDAY_GEN_HARD
_FFF_FALLBACK = qdata._FFF_FALLBACK


def _load_fff_rows(
    sm_path: pathlib.Path, b0: float = 48.0, b1: float = 64.0
) -> dict[str, list[tuple[float, str]]]:
    """Load real Easy/Medium/Challenge rows from ``fight-for-future.sm``."""
    if not sm_path.is_file():
        return {k: list(v) for k, v in _FFF_FALLBACK.items()}
    sf = simfile_parser.parse_simfile_text(
        sm_path.read_text(encoding="utf-8"), is_ssc=False
    )
    out: dict[str, list[tuple[float, str]]] = {}
    for diff in ("Easy", "Medium", "Challenge"):
        matches = [c for c in sf.charts if c.difficulty == diff]
        if not matches:
            out[diff] = list(_FFF_FALLBACK[diff])
            continue
        rows: dict[float, list[str]] = {}
        for note in simfile_parser.iter_chart_notes(matches[0]):
            beat = round(float(note.beat), 4)
            if b0 <= beat <= b1:
                rows.setdefault(beat, ["0", "0", "0", "0"])[note.column] = (
                    note.note_type.value
                )
        out[diff] = [(b, "".join(v)) for b, v in sorted(rows.items())]
    return out


def _draw_step_lane(
    ax: plt.Axes,
    rows: list[tuple[float, str]],
    *,
    b0: float,
    b1: float,
    label: str,
    label_color: str,
    aspect: float = 0.25,
    show_xlabel: bool = False,
    y_top: float = 3.7,
) -> None:
    """Render one 4-panel horizontal step-chart piano-roll strip."""
    for bar_start in np.arange(b0, b1, 4.0):
        idx = int(round((bar_start - b0) / 4.0))
        if idx % 2 == 1:
            ax.axvspan(
                bar_start,
                min(bar_start + 4.0, b1),
                color=PALETTE["surface"],
                zorder=0,
            )
    for beat in np.arange(b0, b1 + 0.5, 1.0):
        is_bar = abs((beat - b0) % 4.0) < 1e-6
        ax.axvline(
            beat,
            color=PALETTE["border"] if is_bar else PALETTE["grid"],
            lw=1.0 if is_bar else 0.55,
            zorder=1,
        )
    for col in range(4):
        ax.axhline(col, color=PALETTE["grid"], lw=0.45, zorder=1)

    open_holds: dict[int, float] = {}
    for beat, code in rows:
        for col, ch in enumerate(code):
            if ch == "2":
                open_holds[col] = beat
            elif ch == "3" and col in open_holds:
                start_b = open_holds.pop(col)
                rect = mpatches.FancyBboxPatch(
                    (start_b, col - 0.28),
                    beat - start_b,
                    0.56,
                    boxstyle="round,pad=0.0,rounding_size=0.08",
                    facecolor=PALETTE["emerald_soft"],
                    edgecolor=PALETTE["emerald"],
                    linewidth=1.15,
                    zorder=2,
                )
                ax.add_patch(rect)

    for beat, code in rows:
        active_cols = [c for c, ch in enumerate(code) if ch in ("1", "2", "4")]
        if len(active_cols) >= 2:
            ax.plot(
                [beat, beat],
                [min(active_cols), max(active_cols)],
                color=PALETTE["ink"],
                lw=1.7,
                alpha=0.55,
                zorder=3,
            )
        for col in active_cols:
            pfs.draw_arrow_glyph(
                ax,
                beat,
                float(col),
                col,
                size=0.35,
                edgecolor="#FFFFFF",
                linewidth=0.55,
                zorder=6,
                aspect=aspect,
            )

    ax.set_xlim(b0 - 0.35, b1 + 0.35)
    ax.set_ylim(-0.65, y_top)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["L", "D", "U", "R"], fontsize=6.9, color=PALETTE["muted"])
    ax.text(
        -0.055,
        0.46 if y_top > 4.0 else 0.5,
        label,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=label_color,
    )
    pfs.style_axes(ax, grid_axis="none", left_spine=False, bottom_spine=show_xlabel)
    ax.tick_params(axis="y", length=0)
    if show_xlabel:
        ticks = np.arange(b0, b1 + 1, 2.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"b{int(t)}" for t in ticks], fontsize=7.6)
        ax.set_xlabel("Musical Beat Position (4 bars, major lines = downbeats)")
    else:
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.tick_params(axis="x", length=0)


def _draw_waveform_strip(
    ax: plt.Axes,
    env: tuple[float, ...],
    *,
    b0: float,
    b1: float,
    color: str,
) -> None:
    """Draw a compact symmetric audio amplitude envelope strip."""
    arr = np.asarray(env, dtype=np.float64)
    xs = np.linspace(b0, b1, arr.size)
    ax.fill_between(xs, -arr, arr, color=color, alpha=0.22, zorder=2)
    ax.plot(xs, arr, color=color, lw=0.85, zorder=3)
    ax.plot(xs, -arr, color=color, lw=0.85, zorder=3)
    for beat in np.arange(b0, b1 + 0.5, 1.0):
        is_bar = abs((beat - b0) % 4.0) < 1e-6
        ax.axvline(
            beat,
            color=PALETTE["border"] if is_bar else PALETTE["grid"],
            lw=0.9 if is_bar else 0.45,
            zorder=1,
        )
    ax.set_xlim(b0 - 0.35, b1 + 0.35)
    ax.set_ylim(-1.12, 1.12)
    ax.set_yticks([])
    ax.text(
        -0.055,
        0.5,
        "Audio\nEnv.",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["slate"],
    )
    pfs.style_axes(ax, grid_axis="none", left_spine=False, bottom_spine=False)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.tick_params(axis="x", length=0)


def _summarize_challenge_features(
    rows: list[tuple[float, str]],
) -> tuple[list[float], list[tuple[float, float]]]:
    """Extract exact in-window jump beats and hold spans from Challenge rows."""
    jump_beats: list[float] = []
    open_holds: dict[int, float] = {}
    hold_spans: list[tuple[float, float]] = []
    for beat, code in rows:
        if sum(ch in ("1", "2", "4") for ch in code) >= 2:
            jump_beats.append(beat)
        for col, ch in enumerate(code):
            if ch == "2":
                open_holds[col] = beat
            elif ch == "3" and col in open_holds:
                hold_spans.append((open_holds.pop(col), beat))
    return jump_beats, hold_spans


def _fmt_beat(beat: float) -> str:
    """Format a beat position compactly (e.g. b52 or b59.5)."""
    return f"b{int(beat)}" if abs(beat - round(beat)) < 1e-6 else f"b{beat:g}"


def render_f7_qualitative_charts(
    *,
    sm_path: pathlib.Path | None = None,
) -> plt.Figure:
    """Render F7: Real qualitative audio-to-step-chart case study figure."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    sample_path = (
        sm_path
        if sm_path is not None
        else repo_root / "web" / "public" / "samples" / "fight-for-future.sm"
    )
    fff_rows = _load_fff_rows(sample_path)
    n_easy = len(fff_rows["Easy"])
    n_med = len(fff_rows["Medium"])
    n_chal = len(fff_rows["Challenge"])
    jump_beats, hold_spans = _summarize_challenge_features(fff_rows["Challenge"])

    fig = plt.figure(figsize=(12.4, 7.25))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.26, 0.98], hspace=0.38)

    # ── Panel (a): CC0-1.0 Fight for Better Future (Easy / Medium / Challenge) ──
    top = gridspec.GridSpecFromSubplotSpec(
        4, 1, subplot_spec=outer[0], height_ratios=[0.55, 0.92, 0.92, 1.22], hspace=0.14
    )
    ax_w1 = fig.add_subplot(top[0])
    ax_e = fig.add_subplot(top[1])
    ax_m = fig.add_subplot(top[2])
    ax_c = fig.add_subplot(top[3])

    _draw_waveform_strip(ax_w1, _FFF_ENV_48_64, b0=48.0, b1=64.0, color=PALETTE["cyan"])
    _draw_step_lane(
        ax_e,
        fff_rows["Easy"],
        b0=48.0,
        b1=64.0,
        label=f"Easy\n({n_easy})",
        label_color=PALETTE["emerald"],
    )
    _draw_step_lane(
        ax_m,
        fff_rows["Medium"],
        b0=48.0,
        b1=64.0,
        label=f"Medium\n({n_med})",
        label_color=PALETTE["cobalt"],
    )
    _draw_step_lane(
        ax_c,
        fff_rows["Challenge"],
        b0=48.0,
        b1=64.0,
        label=f"Challenge\n({n_chal})",
        label_color=PALETTE["indigo"],
        show_xlabel=True,
        y_top=4.75,
    )
    jump_lbl = ", ".join(_fmt_beat(b) for b in jump_beats)
    anchor_j = jump_beats[0] if jump_beats else 52.0
    ax_c.annotate(
        f"{len(jump_beats)} accented jumps ({jump_lbl})",
        xy=(anchor_j, 3.32),
        xytext=(53.1, 4.18),
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["ink"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["ink"], "lw": 0.95},
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#FFFFFF",
            "edgecolor": PALETTE["border"],
            "lw": 0.65,
        },
        zorder=8,
    )
    if hold_spans:
        hs0, hs1 = hold_spans[0]
        ax_c.axvspan(
            hs0 - 0.1,
            hs1 + 0.1,
            ymin=0.0,
            ymax=0.78,
            color=PALETTE["emerald_soft"],
            alpha=0.85,
            zorder=0.5,
        )
        ax_c.annotate(
            f"1-beat hold ({_fmt_beat(hs0)} → {_fmt_beat(hs1)}) + release tap",
            xy=((hs0 + hs1) / 2.0, 1.42),
            xytext=(60.7, 4.18),
            ha="center",
            fontsize=7.1,
            fontweight="bold",
            color=PALETTE["emerald"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["emerald"], "lw": 0.95},
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": PALETTE["emerald_soft"],
                "edgecolor": PALETTE["emerald"],
                "lw": 0.65,
            },
            zorder=8,
        )
        chal_summary = f"{n_chal}, {len(jump_beats)} jumps + {len(hold_spans)} hold"
    else:
        ax_c.axvspan(
            58.4,
            61.2,
            ymin=0.0,
            ymax=0.78,
            color=PALETTE["emerald_soft"],
            alpha=0.75,
            zorder=0.5,
        )
        ax_c.annotate(
            "Alternating 8th-note run + syncopated jump (b59.5)",
            xy=(59.5, 2.35),
            xytext=(60.4, 4.18),
            ha="center",
            fontsize=7.1,
            fontweight="bold",
            color=PALETTE["emerald"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["emerald"], "lw": 0.95},
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": PALETTE["emerald_soft"],
                "edgecolor": PALETTE["emerald"],
                "lw": 0.65,
            },
            zorder=8,
        )
        chal_summary = f"{n_chal}, {len(jump_beats)} accented jumps"

    fig.text(
        0.105,
        0.968,
        "(a)  End-to-End Multi-Difficulty Synthesis on CC0-1.0 Audio (Fight for Better Future, 155 BPM)",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.105,
        0.938,
        f"Beats 48–64 (18.6–24.8 s; playable live at stepcov.net): monotonic Easy ({n_easy}) → Medium ({n_med}) → Challenge ({chal_summary})",
        ha="left",
        va="top",
        fontsize=7.8,
        color=PALETTE["muted"],
    )

    # ── Panel (b): Human GT vs StepCOVNet on Everyday (Remix) Hard (174 BPM) ──
    bot = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[1], height_ratios=[0.50, 1.18, 1.18], hspace=0.14
    )
    ax_w2 = fig.add_subplot(bot[0])
    ax_gt = fig.add_subplot(bot[1])
    ax_gn = fig.add_subplot(bot[2])

    _draw_waveform_strip(
        ax_w2, _EVERYDAY_ENV_32_48, b0=32.0, b1=48.0, color=PALETTE["indigo"]
    )
    _draw_step_lane(
        ax_gt,
        list(_EVERYDAY_GT_HARD),
        b0=32.0,
        b1=48.0,
        label="Human\nGT (24)",
        label_color=PALETTE["slate"],
        y_top=4.75,
    )
    _draw_step_lane(
        ax_gn,
        list(_EVERYDAY_GEN_HARD),
        b0=32.0,
        b1=48.0,
        label="StepCOVNet\n(24/24)",
        label_color=PALETTE["cobalt"],
        show_xlabel=True,
        y_top=4.75,
    )

    # Subtle matching highlight over the full R×10 repeated-panel synth riff (beats 32..38.75)
    ax_gt.axvspan(
        31.8,
        39.0,
        ymin=0.0,
        ymax=0.78,
        color=PALETTE["indigo_soft"],
        alpha=0.55,
        zorder=0.5,
    )
    ax_gn.axvspan(
        31.8,
        39.0,
        ymin=0.0,
        ymax=0.78,
        color=PALETTE["cobalt_soft"],
        alpha=0.55,
        zorder=0.5,
    )

    ax_gt.annotate(
        "Human artistic repeated-panel jacks (matching repeated synth riff)",
        xy=(35.75, 3.30),
        xytext=(40.8, 4.18),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["indigo"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["indigo"], "lw": 0.95},
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": PALETTE["indigo_soft"],
            "edgecolor": PALETTE["indigo"],
            "lw": 0.7,
        },
        zorder=8,
    )
    ax_gn.annotate(
        "24/24 exact ±20 ms syncopation; smooth alternating flow (motivates Dec 25 drum-sim & jack-lift verifier)",
        xy=(38.0, 3.28),
        xytext=(40.8, 4.18),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["cobalt"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["cobalt"], "lw": 0.95},
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": PALETTE["cobalt_soft"],
            "edgecolor": PALETTE["cobalt"],
            "lw": 0.7,
        },
        zorder=8,
    )

    fig.text(
        0.105,
        0.440,
        "(b)  Human Ground Truth vs. Raw-Audio StepCOVNet (Everyday Remix, Hard, 174 BPM)",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.105,
        0.410,
        "Beats 32–48: 24/24 (100%) exact dotted-eighth onset sync; contrasts human artistic jacks vs. alternating 2-foot flow",
        ha="left",
        va="top",
        fontsize=7.8,
        color=PALETTE["muted"],
    )

    fig.subplots_adjust(left=0.105, right=0.985, top=0.905, bottom=0.065)
    return fig


def build_f7_qualitative_charts(
    out_dir: pathlib.Path,
    *,
    sm_path: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build and save F7: Real qualitative audio-to-step-chart case study figure."""
    return pfs.save_fig(
        render_f7_qualitative_charts(sm_path=sm_path), out_dir, "F7_qualitative_charts"
    )


__all__ = ["build_f7_qualitative_charts", "render_f7_qualitative_charts"]
