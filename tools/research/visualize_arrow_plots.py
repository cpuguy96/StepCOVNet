"""Matplotlib plotting helpers for ``scripts/visualize_arrow_data.py``."""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import numpy as np

from stepcovnet import generator

NOTE_KIND_LABELS = [
    "Empty",
    "Single",
    "Chord",
    "Hold start",
    "Hold end",
    "Hold both",
]
COLUMN_LABELS = ["Left", "Down", "Up", "Right"]
N_TIME_BINS = 10
TIME_BIN_EDGES = np.linspace(0.0, 1.0, N_TIME_BINS + 1)
INTERVAL_BIN_EDGES = np.concatenate([np.arange(0.0, 1.05, 0.1), [np.inf]])
N_INTERVAL_BINS = len(INTERVAL_BIN_EDGES) - 1


def plot_note_kind(agg: dict, output_dir: str | None, show: bool) -> None:
    """Bar chart of note kind distribution."""
    counts = np.bincount(agg["all_note_kinds"], minlength=len(NOTE_KIND_LABELS))[
        : len(NOTE_KIND_LABELS)
    ]
    fig, ax = plt.subplots()
    ax.bar(NOTE_KIND_LABELS, counts, color="steelblue", edgecolor="black")
    ax.set_ylabel("Count")
    ax.set_title("Note kind distribution")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "note_kind_dist.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_top_arrow_types(
    agg: dict, top_n: int, output_dir: str | None, show: bool
) -> None:
    """Bar chart of top N arrow types (base-4 labels) + Other."""
    codes = agg["all_arrow_codes"]
    codes = codes[codes > 0]  # exclude empty
    if codes.size == 0:
        return
    unique, cnt = np.unique(codes, return_counts=True)
    order = np.argsort(-cnt)
    top_codes = unique[order[:top_n]]
    top_counts = cnt[order[:top_n]]
    other_count = int(cnt[order[top_n:]].sum()) if len(order) > top_n else 0
    labels = [
        generator._int_to_base4_string(int(c), min_digits=4)  # noqa: SLF001
        for c in top_codes
    ]
    if other_count > 0:
        labels.append("Other")
        top_counts = np.append(top_counts, other_count)
    fig, ax = plt.subplots()
    ax.bar(range(len(labels)), top_counts, color="steelblue", edgecolor="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(f"Top {top_n} arrow types")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "top_arrow_types.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_per_column_activity(agg: dict, output_dir: str | None, show: bool) -> None:
    """Bar chart of per-column activity."""
    fig, ax = plt.subplots()
    ax.bar(
        COLUMN_LABELS,
        agg["column_activity"],
        color="steelblue",
        edgecolor="black",
    )
    ax.set_ylabel("Count (steps with activity)")
    ax.set_title("Per-column activity")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "per_column_activity.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_chart_validity(agg: dict, output_dir: str | None, show: bool) -> None:
    """Bar chart: valid vs invalid charts."""
    fig, ax = plt.subplots()
    ax.bar(
        ["Valid", "With violations"],
        [agg["valid_charts"], agg["invalid_charts"]],
        color=["green", "coral"],
        edgecolor="black",
    )
    ax.set_ylabel("Number of charts")
    ax.set_title("Chart validity")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "chart_validity.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_steps_per_chart(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of steps per chart."""
    fig, ax = plt.subplots()
    n_plotted = len(agg["steps_per_chart"])
    ax.hist(
        agg["steps_per_chart"],
        bins=min(50, max(1, n_plotted)),
        color="steelblue",
        edgecolor="black",
    )
    ax.set_xlabel("Steps per chart")
    ax.set_ylabel("Number of charts")
    ax.set_title("Steps per chart distribution")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "steps_per_chart.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_chord_size(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of chord sizes (1-4) on non-empty steps."""
    sz = agg["all_chord_sizes"]
    if sz.size == 0:
        return
    fig, ax = plt.subplots()
    ax.hist(
        sz,
        bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        rwidth=0.8,
        color="steelblue",
        edgecolor="black",
    )
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Chord size")
    ax.set_ylabel("Count")
    ax.set_title("Chord size (non-empty steps)")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "chord_size.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_bpm(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of BPM (if parsed)."""
    bpms = agg["bpms"]
    if bpms.size == 0:
        return
    fig, ax = plt.subplots()
    ax.hist(bpms, bins=min(40, max(1, len(bpms))), color="steelblue", edgecolor="black")
    ax.set_xlabel("BPM")
    ax.set_ylabel("Number of charts")
    ax.set_title("BPM distribution")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "bpm.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_chart_duration(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of chart duration (seconds)."""
    cd = agg["chart_durations"]
    if cd.size == 0:
        return
    fig, ax = plt.subplots()
    n = len(cd)
    ax.hist(
        cd,
        bins=min(40, max(1, n)),
        color="steelblue",
        edgecolor="black",
    )
    ax.set_xlabel("Chart duration (s)")
    ax.set_ylabel("Number of charts")
    ax.set_title("Chart duration distribution")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "chart_duration.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_inter_step_interval(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of inter-step intervals (seconds)."""
    isi = agg["inter_step_intervals"]
    if isi.size == 0:
        return
    fig, ax = plt.subplots()
    n = len(isi)
    ax.hist(
        isi,
        bins=min(50, max(1, n)),
        color="steelblue",
        edgecolor="black",
    )
    ax.set_xlabel("Inter-step interval (s)")
    ax.set_ylabel("Count")
    ax.set_title("Inter-step interval distribution")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "inter_step_interval.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_steps_per_second(agg: dict, output_dir: str | None, show: bool) -> None:
    """Histogram of steps per second (per chart)."""
    sps = agg["steps_per_second"]
    if sps.size == 0:
        return
    fig, ax = plt.subplots()
    n = len(sps)
    ax.hist(
        sps,
        bins=min(40, max(1, n)),
        color="steelblue",
        edgecolor="black",
    )
    ax.set_xlabel("Steps per second")
    ax.set_ylabel("Number of charts")
    ax.set_title("Steps per second distribution")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "steps_per_second.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_time_bin_vs_note_kind(agg: dict, output_dir: str | None, show: bool) -> None:
    """Stacked bar or heatmap: normalized time bin vs note kind counts."""
    t_norm = agg["per_step_time_norm"]
    kind = agg["per_step_note_kind"]
    if t_norm.size == 0:
        return
    time_bin_idx = np.clip(
        np.searchsorted(TIME_BIN_EDGES[1:], t_norm, side="right"),
        0,
        N_TIME_BINS - 1,
    )
    n_kinds = len(NOTE_KIND_LABELS)
    counts = np.zeros((n_kinds, N_TIME_BINS), dtype=np.int64)
    for i in range(len(t_norm)):
        kb = int(np.clip(kind[i], 0, n_kinds - 1))
        tb = int(time_bin_idx[i])
        counts[kb, tb] += 1
    fig, ax = plt.subplots()
    bin_centers = (TIME_BIN_EDGES[:-1] + TIME_BIN_EDGES[1:]) / 2
    bottom = np.zeros(N_TIME_BINS)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, n_kinds))
    for k in range(n_kinds):
        ax.bar(
            bin_centers,
            counts[k],
            width=0.08,
            bottom=bottom,
            label=NOTE_KIND_LABELS[k],
            color=colors[k],
            edgecolor="black",
        )
        bottom += counts[k]
    ax.set_xlabel("Normalized time (song position)")
    ax.set_ylabel("Count")
    ax.set_title("Time bin vs note kind")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "time_bin_vs_note_kind.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_interval_vs_note_kind(agg: dict, output_dir: str | None, show: bool) -> None:
    """Heatmap or counts: inter-step interval bin vs note kind of following step."""
    interval = agg["per_step_interval"]
    kind = agg["per_step_note_kind"]
    valid = ~np.isnan(interval)
    if valid.sum() == 0:
        return
    iv = interval[valid]
    kv = kind[valid]
    bin_idx = np.searchsorted(INTERVAL_BIN_EDGES[1:-1], iv, side="right")
    bin_idx = np.clip(bin_idx, 0, N_INTERVAL_BINS - 1)
    n_kinds = len(NOTE_KIND_LABELS)
    counts = np.zeros((n_kinds, N_INTERVAL_BINS), dtype=np.int64)
    for i in range(len(iv)):
        kb = int(np.clip(kv[i], 0, n_kinds - 1))
        bb = int(bin_idx[i])
        counts[kb, bb] += 1
    fig, ax = plt.subplots()
    im = ax.imshow(
        counts,
        aspect="auto",
        origin="lower",
        cmap="Blues",
    )
    ax.set_xticks(range(N_INTERVAL_BINS))
    interval_labels = [
        (
            f"{INTERVAL_BIN_EDGES[j]:.1f}-{INTERVAL_BIN_EDGES[j + 1]:.1f}"
            if np.isfinite(INTERVAL_BIN_EDGES[j + 1])
            else f"{INTERVAL_BIN_EDGES[j]:.1f}+"
        )
        for j in range(N_INTERVAL_BINS)
    ]
    ax.set_xticklabels(interval_labels, rotation=45, ha="right")
    ax.set_yticks(range(n_kinds))
    ax.set_yticklabels(NOTE_KIND_LABELS)
    ax.set_xlabel("Inter-step interval (s)")
    ax.set_ylabel("Note kind (following step)")
    ax.set_title("Interval vs note kind")
    plt.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "interval_vs_note_kind.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_time_bin_vs_chord_size(agg: dict, output_dir: str | None, show: bool) -> None:
    """Among chord/hold steps, distribution of chord size per time bin."""
    t_norm = agg["per_step_time_norm"]
    csize = agg["per_step_chord_size"]
    mask = csize >= 1
    if mask.sum() == 0:
        return
    t_norm = t_norm[mask]
    csize = csize[mask]
    time_bin_idx = np.clip(
        np.searchsorted(TIME_BIN_EDGES[1:], t_norm, side="right"),
        0,
        N_TIME_BINS - 1,
    )
    counts = np.zeros((4, N_TIME_BINS), dtype=np.int64)
    for i in range(len(t_norm)):
        sz = int(np.clip(csize[i], 1, 4)) - 1
        tb = int(time_bin_idx[i])
        counts[sz, tb] += 1
    fig, ax = plt.subplots()
    x = np.arange(N_TIME_BINS)
    width = 0.2
    for sz in range(4):
        ax.bar(
            x + (sz - 1.5) * width,
            counts[sz],
            width=width,
            label=f"Chord size {sz + 1}",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TIME_BIN_EDGES[i]:.1f}" for i in range(N_TIME_BINS)])
    ax.set_xlabel("Normalized time bin")
    ax.set_ylabel("Count")
    ax.set_title("Time bin vs chord size (non-empty steps)")
    ax.legend()
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "time_bin_vs_chord_size.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_interval_vs_chord_size(agg: dict, output_dir: str | None, show: bool) -> None:
    """Among chord/hold steps, distribution of chord size per interval bin."""
    interval = agg["per_step_interval"]
    csize = agg["per_step_chord_size"]
    valid = ~np.isnan(interval) & (csize >= 1)
    if valid.sum() == 0:
        return
    iv = interval[valid]
    cv = csize[valid]
    bin_idx = np.searchsorted(INTERVAL_BIN_EDGES[1:-1], iv, side="right")
    bin_idx = np.clip(bin_idx, 0, N_INTERVAL_BINS - 1)
    counts = np.zeros((4, N_INTERVAL_BINS), dtype=np.int64)
    for i in range(len(iv)):
        sz = int(np.clip(cv[i], 1, 4)) - 1
        bb = int(bin_idx[i])
        counts[sz, bb] += 1
    fig, ax = plt.subplots()
    im = ax.imshow(
        counts,
        aspect="auto",
        origin="lower",
        cmap="Greens",
    )
    ax.set_xticks(range(N_INTERVAL_BINS))
    interval_labels = [
        (
            f"{INTERVAL_BIN_EDGES[j]:.1f}-{INTERVAL_BIN_EDGES[j + 1]:.1f}"
            if np.isfinite(INTERVAL_BIN_EDGES[j + 1])
            else f"{INTERVAL_BIN_EDGES[j]:.1f}+"
        )
        for j in range(N_INTERVAL_BINS)
    ]
    ax.set_xticklabels(interval_labels, rotation=45, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["1", "2", "3", "4"])
    ax.set_ylabel("Chord size")
    ax.set_xlabel("Inter-step interval (s)")
    ax.set_title("Interval vs chord size (non-empty steps)")
    plt.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "interval_vs_chord_size.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_time_vs_note_kind_strip(agg: dict, output_dir: str | None, show: bool) -> None:
    """Strip or violin: normalized time vs note kind."""
    t_norm = agg["per_step_time_norm"]
    kind = agg["per_step_note_kind"]
    if t_norm.size == 0:
        return
    fig, ax = plt.subplots()
    n_kinds = len(NOTE_KIND_LABELS)
    for k in range(n_kinds):
        mask = kind == k
        if mask.sum() == 0:
            continue
        x = t_norm[mask] + np.random.uniform(-0.008, 0.008, size=mask.sum())
        y = np.full(mask.sum(), k)
        ax.scatter(x, y, alpha=0.3, s=5, label=NOTE_KIND_LABELS[k])
    ax.set_xlabel("Normalized time (song position)")
    ax.set_ylabel("Note kind")
    ax.set_yticks(range(n_kinds))
    ax.set_yticklabels(NOTE_KIND_LABELS)
    ax.set_title("Normalized time vs note kind (strip)")
    ax.set_ylim(-0.5, n_kinds - 0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if output_dir:
        fig.savefig(pathlib.Path(output_dir) / "time_vs_note_kind_strip.png", dpi=150)
    if show:
        plt.show()
    plt.close()
