r"""Visualize arrow training data: aggregate stats and plots for a training data directory.

Usage:
    python scripts/visualize_arrow_data.py --data_dir=data/v2/train
    python scripts/visualize_arrow_data.py --data_dir=data/v2/train --output_dir=output/viz --no_show
    python scripts/visualize_arrow_data.py --data_dir=data/v2/train --top_arrows=15
"""

import argparse
import pathlib
import sys

import numpy as np

from stepcovnet import constants, metrics, pairing
from stepcovnet.onset_events import charts

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import _visualize_arrow_plots  # noqa: E402

NOTE_KIND_LABELS = _visualize_arrow_plots.NOTE_KIND_LABELS
COLUMN_LABELS = _visualize_arrow_plots.COLUMN_LABELS
N_TIME_BINS = _visualize_arrow_plots.N_TIME_BINS
TIME_BIN_EDGES = _visualize_arrow_plots.TIME_BIN_EDGES
INTERVAL_BIN_EDGES = _visualize_arrow_plots.INTERVAL_BIN_EDGES
N_INTERVAL_BINS = _visualize_arrow_plots.N_INTERVAL_BINS
plot_note_kind = _visualize_arrow_plots.plot_note_kind
plot_top_arrow_types = _visualize_arrow_plots.plot_top_arrow_types
plot_per_column_activity = _visualize_arrow_plots.plot_per_column_activity
plot_chart_validity = _visualize_arrow_plots.plot_chart_validity
plot_steps_per_chart = _visualize_arrow_plots.plot_steps_per_chart
plot_chord_size = _visualize_arrow_plots.plot_chord_size
plot_bpm = _visualize_arrow_plots.plot_bpm
plot_chart_duration = _visualize_arrow_plots.plot_chart_duration
plot_inter_step_interval = _visualize_arrow_plots.plot_inter_step_interval
plot_steps_per_second = _visualize_arrow_plots.plot_steps_per_second
plot_time_bin_vs_note_kind = _visualize_arrow_plots.plot_time_bin_vs_note_kind
plot_interval_vs_note_kind = _visualize_arrow_plots.plot_interval_vs_note_kind
plot_time_bin_vs_chord_size = _visualize_arrow_plots.plot_time_bin_vs_chord_size
plot_interval_vs_chord_size = _visualize_arrow_plots.plot_interval_vs_chord_size
plot_time_vs_note_kind_strip = _visualize_arrow_plots.plot_time_vs_note_kind_strip

PARSER = argparse.ArgumentParser(
    description="Visualize arrow training data: stats and plots for a training data directory."
)
PARSER.add_argument(
    "--data_dir",
    type=str,
    required=True,
    help="Directory containing chart (.txt) and audio files (same layout as arrow training data).",
)
PARSER.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help="Directory to save summary.txt and PNG figures. If not set, figures are only shown.",
)
PARSER.add_argument(
    "--no_show",
    action="store_true",
    help="Do not call plt.show(); only save files when --output_dir is set.",
)
PARSER.add_argument(
    "--top_arrows",
    type=int,
    default=25,
    help="Number of top arrow types to show in bar chart (default 25).",
)


def _build_note_kind_lookup() -> np.ndarray:
    """Build length-256 array mapping arrow code (0..255) to note kind (0..5).

    Same logic as metrics._build_arrow_note_kind_table().
    """
    table = np.zeros(constants.N_ARROW_TYPES, dtype=np.int32)
    for n in range(constants.N_ARROW_TYPES):
        d0 = (n // 64) % 4
        d1 = (n // 16) % 4
        d2 = (n // 4) % 4
        d3 = n % 4
        n1 = int(d0 == 1) + int(d1 == 1) + int(d2 == 1) + int(d3 == 1)
        n2 = int(d0 == 2) + int(d1 == 2) + int(d2 == 2) + int(d3 == 2)
        n3 = int(d0 == 3) + int(d1 == 3) + int(d2 == 3) + int(d3 == 3)
        if n == 0:
            kind = 0
        elif n2 >= 1 and n3 >= 1:
            kind = 5
        elif n2 >= 1:
            kind = 3
        elif n3 >= 1:
            kind = 4
        elif n1 == 1:
            kind = 1
        elif n1 >= 2:
            kind = 2
        else:
            kind = 0
        table[n] = kind
    return table


def _parse_bpm(chart_path: str) -> float | None:
    """Read BPM from chart header (second line). Returns None on error."""
    try:
        with pathlib.Path(chart_path).open() as f:
            f.readline()  # TITLE
            line = f.readline()
        return float(line.removeprefix("BPM").strip())
    except (ValueError, OSError):
        return None


def _column_activity_vectorized(cols: np.ndarray) -> np.ndarray:
    """Return (4,) array: count of steps with activity in each column."""
    cols = np.asarray(cols, dtype=np.int32).ravel()
    n = np.clip(cols, 0, 255)
    d0 = (n // 64) % 4
    d1 = (n // 16) % 4
    d2 = (n // 4) % 4
    d3 = n % 4
    c0 = np.sum((d0 >= 1) & (d0 <= 3))
    c1 = np.sum((d1 >= 1) & (d1 <= 3))
    c2 = np.sum((d2 >= 1) & (d2 <= 3))
    c3 = np.sum((d3 >= 1) & (d3 <= 3))
    return np.array([c0, c1, c2, c3], dtype=np.int64)


def _cramers_v(contingency: np.ndarray) -> float:
    """Cramér's V for a contingency table (rows x cols). Returns 0 if undefined."""
    C = np.asarray(contingency, dtype=np.float64)
    n = C.sum()
    if n == 0:
        return 0.0
    r, c = C.shape
    if r <= 1 or c <= 1:
        return 0.0
    row_sum = C.sum(axis=1, keepdims=True)
    col_sum = C.sum(axis=0, keepdims=True)
    E = row_sum * col_sum / n
    E[E == 0] = 1e-10
    chi2 = np.sum((C - E) ** 2 / E)
    min_dim = min(r - 1, c - 1)
    if min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def _chord_sizes(cols: np.ndarray) -> np.ndarray:
    """Return 1d array of chord sizes (1-4) for each non-empty step."""
    cols = np.asarray(cols, dtype=np.int32).ravel()
    sizes = []
    for n in cols:
        n = int(np.clip(n, 0, 255))
        if n == 0:
            continue
        d0 = (n // 64) % 4
        d1 = (n // 16) % 4
        d2 = (n // 4) % 4
        d3 = n % 4
        count = sum(1 for d in (d0, d1, d2, d3) if d in (1, 2, 3))
        if count >= 1:
            sizes.append(min(count, 4))
    return np.array(sizes, dtype=np.int32) if sizes else np.array([], dtype=np.int32)


def collect_aggregates(data_dir: str):
    """Load all charts, aggregate arrow codes, note kinds, chart validity, etc."""
    pairs = pairing.list_audio_chart_pairs(data_dir)
    if not pairs:
        return None

    note_kind_lookup = _build_note_kind_lookup()
    all_arrow_codes: list[int] = []
    all_note_kinds: list[int] = []
    steps_per_chart: list[int] = []
    bpms: list[float] = []
    violation_counts: list[int] = []
    valid_charts = 0
    invalid_charts = 0
    column_activity = np.zeros(4, dtype=np.int64)
    all_chord_sizes: list[int] = []
    chart_durations: list[float] = []
    all_inter_step_intervals: list[float] = []
    steps_per_second: list[float] = []
    per_step_time_norm: list[float] = []
    per_step_arrow_code: list[int] = []
    per_step_note_kind: list[int] = []
    per_step_interval: list[float] = []
    per_step_chord_size: list[int] = []

    for _audio_path, chart_path in pairs:
        try:
            times, cols = charts.parse_step_chart(chart_path, binary_timings=False)
        except Exception:
            continue
        times = np.asarray(times, dtype=np.float64)
        cols_flat = np.asarray(cols, dtype=np.int32).ravel()
        n_steps = len(cols_flat)
        steps_per_chart.append(n_steps)

        if n_steps >= 2:
            duration = abs(float(times[-1] - times[0]))
            chart_durations.append(duration)
            all_inter_step_intervals.extend(np.diff(times).tolist())
            steps_per_second.append(n_steps / duration if duration > 0 else 0.0)
        else:
            chart_durations.append(0.0)
            steps_per_second.append(0.0)

        bpm = _parse_bpm(chart_path)
        if bpm is not None:
            bpms.append(bpm)

        violations, _hold_ends, _examples = metrics.compute_chart_validity_violations(
            cols
        )
        violation_counts.append(violations)
        if violations > 0:
            invalid_charts += 1
        else:
            valid_charts += 1

        all_arrow_codes.extend(cols_flat.tolist())
        kinds = note_kind_lookup[np.clip(cols_flat, 0, 255)]
        all_note_kinds.extend(kinds.tolist())

        column_activity += _column_activity_vectorized(cols_flat)
        chord_sz = _chord_sizes(cols_flat)
        all_chord_sizes.extend(chord_sz.tolist())

        # Per-step arrays for timing vs arrow correlation
        max_t = float(np.max(times)) + 1e-9
        time_norm = times / max_t
        per_step_time_norm.extend(time_norm.tolist())
        per_step_arrow_code.extend(cols_flat.tolist())
        per_step_note_kind.extend(kinds.tolist())
        if n_steps > 0:
            intervals = [np.nan] + (times[1:] - times[:-1]).tolist()
            per_step_interval.extend(intervals)
        for n in cols_flat:
            n = int(np.clip(n, 0, 255))
            if n == 0:
                per_step_chord_size.append(0)
            else:
                d0, d1, d2, d3 = (n // 64) % 4, (n // 16) % 4, (n // 4) % 4, n % 4
                count = sum(1 for d in (d0, d1, d2, d3) if d in (1, 2, 3))
                per_step_chord_size.append(min(count, 4))

    return {
        "n_charts": len(pairs),
        "all_arrow_codes": np.array(all_arrow_codes, dtype=np.int32),
        "all_note_kinds": np.array(all_note_kinds, dtype=np.int32),
        "steps_per_chart": np.array(steps_per_chart, dtype=np.int64),
        "bpms": np.array(bpms, dtype=np.float64) if bpms else np.array([]),
        "violation_counts": np.array(violation_counts, dtype=np.int32),
        "valid_charts": valid_charts,
        "invalid_charts": invalid_charts,
        "column_activity": column_activity,
        "all_chord_sizes": np.array(all_chord_sizes, dtype=np.int32),
        "chart_durations": np.array(chart_durations, dtype=np.float64),
        "inter_step_intervals": np.array(all_inter_step_intervals, dtype=np.float64),
        "steps_per_second": np.array(steps_per_second, dtype=np.float64),
        "per_step_time_norm": np.array(per_step_time_norm, dtype=np.float64),
        "per_step_arrow_code": np.array(per_step_arrow_code, dtype=np.int32),
        "per_step_note_kind": np.array(per_step_note_kind, dtype=np.int32),
        "per_step_interval": np.array(per_step_interval, dtype=np.float64),
        "per_step_chord_size": np.array(per_step_chord_size, dtype=np.int32),
    }


def write_summary(agg: dict, output_path: str | None) -> str:
    """Build summary text and optionally write to file. Returns summary string."""
    n_parsed = agg["valid_charts"] + agg["invalid_charts"]
    total_steps = int(np.sum(agg["steps_per_chart"]))
    spc = agg["steps_per_chart"]
    viol_pct = (
        f"{100 * agg['invalid_charts'] / n_parsed:.1f}%" if n_parsed > 0 else "N/A"
    )
    if n_parsed > 0 and spc.size > 0:
        steps_line = f"Steps per chart: min={int(spc.min())}, mean={float(spc.mean()):.1f}, max={int(spc.max())}"
    else:
        steps_line = "Steps per chart: N/A (no charts successfully parsed)"
    lines = [
        "Arrow training data summary",
        "=" * 40,
        f"Charts (parsed): {n_parsed}",
        f"Total steps: {total_steps}",
        steps_line,
        f"Charts with hold violations: {agg['invalid_charts']} ({viol_pct})",
    ]
    vc = agg["violation_counts"]
    with_viol = vc[vc > 0]
    if len(with_viol) > 0:
        lines.append(
            f"Mean violations per chart (among those with violations): {float(with_viol.mean()):.1f}"
        )

    cd = agg["chart_durations"]
    isi = agg["inter_step_intervals"]
    sps = agg["steps_per_second"]
    if cd.size > 0:
        lines.append(
            f"Chart duration (s): min={float(cd.min()):.1f}, mean={float(cd.mean()):.1f}, max={float(cd.max()):.1f}"
        )
    else:
        lines.append("Chart duration (s): N/A")
    if isi.size > 0:
        lines.append(
            f"Mean step interval (s): {float(isi.mean()):.3f}; "
            f"inter-step min={float(isi.min()):.3f}, max={float(isi.max()):.3f}"
        )
    else:
        lines.append("Mean step interval (s): N/A")
    if sps.size > 0:
        lines.append(
            f"Steps per second: min={float(sps.min()):.2f}, mean={float(sps.mean()):.2f}, max={float(sps.max()):.2f}"
        )
    else:
        lines.append("Steps per second: N/A")

    # Correlation summary: timing vs arrow type (note kind)
    lines.append("")
    lines.append("Correlation summary (timing vs note kind)")
    lines.append("-" * 40)
    t_norm = agg.get("per_step_time_norm")
    kind = agg.get("per_step_note_kind")
    interval = agg.get("per_step_interval")
    if t_norm is not None and kind is not None and t_norm.size > 0:
        time_bin_idx = np.clip(
            np.searchsorted(TIME_BIN_EDGES[1:], t_norm, side="right"),
            0,
            N_TIME_BINS - 1,
        )
        n_kinds = len(NOTE_KIND_LABELS)
        cont_time = np.zeros((n_kinds, N_TIME_BINS), dtype=np.int64)
        for i in range(len(t_norm)):
            kb = int(np.clip(kind[i], 0, n_kinds - 1))
            tb = int(time_bin_idx[i])
            cont_time[kb, tb] += 1
        v_time = _cramers_v(cont_time)
        lines.append(f"Cramér's V (time bin x note kind): {v_time:.4f}")
        lines.append("Counts (rows=note kind, cols=time bin 0=start .. 9=end):")
        label_w = max(len(lbl) for lbl in NOTE_KIND_LABELS)
        col_w = 8
        sep = " "
        header_labels = [f"{i}" for i in range(N_TIME_BINS)]
        prefix = "  " + " " * label_w + " "
        header_cells = [f"{h:>{col_w}s}" for h in header_labels] + [
            f"{'Total':>{col_w}s}"
        ]
        header = prefix + sep.join(header_cells)
        n_cols = len(header_cells)
        line_len = len(prefix) + n_cols * col_w + (n_cols - 1) * len(sep)
        lines.append(header)
        lines.append(prefix + "-" * (line_len - len(prefix)))
        for k in range(n_kinds):
            row_vals = [cont_time[k, b] for b in range(N_TIME_BINS)]
            total = sum(row_vals)
            cells = [f"{v:{col_w},d}" for v in row_vals] + [f"{total:{col_w},d}"]
            row_str = sep.join(cells)
            lines.append(f"  {NOTE_KIND_LABELS[k]:<{label_w}s} {row_str}")
        col_totals = [cont_time[:, b].sum() for b in range(N_TIME_BINS)]
        grand = sum(col_totals)
        total_cells = [f"{t:{col_w},d}" for t in col_totals] + [f"{grand:{col_w},d}"]
        total_row = sep.join(total_cells)
        lines.append(prefix + "-" * (line_len - len(prefix)))
        lines.append(f"  {'Total':<{label_w}s} {total_row}")
    else:
        lines.append("Cramér's V (time bin x note kind): N/A (no per-step data)")
    if interval is not None and kind is not None:
        valid = ~np.isnan(interval)
        if valid.sum() > 0:
            iv = interval[valid]
            kv = kind[valid]
            bin_idx = np.searchsorted(INTERVAL_BIN_EDGES[1:-1], iv, side="right")
            bin_idx = np.clip(bin_idx, 0, N_INTERVAL_BINS - 1)
            n_kinds = len(NOTE_KIND_LABELS)
            cont_interval = np.zeros((n_kinds, N_INTERVAL_BINS), dtype=np.int64)
            for i in range(len(iv)):
                kb = int(np.clip(kv[i], 0, n_kinds - 1))
                bb = int(bin_idx[i])
                cont_interval[kb, bb] += 1
            v_interval = _cramers_v(cont_interval)
            lines.append(f"Cramér's V (interval bin x note kind): {v_interval:.4f}")
        else:
            lines.append("Cramér's V (interval bin x note kind): N/A (no intervals)")
    else:
        lines.append("Cramér's V (interval bin x note kind): N/A")

    # Interpretation guide
    lines.append("")
    lines.append("How to interpret these results")
    lines.append("-" * 40)
    lines.append(
        "Cramér's V: 0 = no association between the two variables; 1 = perfect."
    )
    lines.append("Rough guide: <0.1 weak, 0.1–0.3 moderate, >0.3 strong.")
    lines.append("")
    lines.append(
        "Time bin x note kind: Does *where* in the song (start/middle/end) relate to"
    )
    lines.append(
        "note type? Low V means note types are spread similarly across the song."
    )
    lines.append(
        "High V means certain note types (e.g. holds, chords) cluster in some regions."
    )
    lines.append("")
    lines.append(
        "Interval bin x note kind: Does the *gap* since the previous step relate to"
    )
    lines.append(
        "the next note type? Low V means gap length doesn't predict single vs chord vs hold."
    )
    lines.append(
        "High V means e.g. long gaps tend to be followed by chords/holds more than singles."
    )
    lines.append("")
    lines.append("Counts table: Rows = note kind (Single, Chord, Hold start/end/both).")
    lines.append("Cols = time bin 0 (start of song) .. 9 (end). Compare row totals and")
    lines.append("column patterns to see where each note type appears most.")
    lines.append("")
    lines.append(
        "Plots: time_bin_vs_note_kind = stacked view of the table; interval_vs_*"
    )
    lines.append(
        "= heatmaps of gap length vs note type/chord size; time_vs_note_kind_strip"
    )
    lines.append("= scatter of position vs note kind.")

    summary = "\n".join(lines)
    if output_path:
        output_file = pathlib.Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w") as f:
            f.write(summary)
            f.write("\n")
    return summary


def main() -> int:
    args = PARSER.parse_args()

    agg = collect_aggregates(args.data_dir)
    if agg is None:
        print(f"No audio-chart pairs found in {args.data_dir!r}.", file=sys.stderr)
        return 2

    show = not args.no_show
    out = args.output_dir
    if out:
        pathlib.Path(out).mkdir(parents=True, exist_ok=True)

    summary = write_summary(
        agg,
        str(pathlib.Path(out) / "summary.txt") if out else None,
    )
    print(summary)

    plot_note_kind(agg, out, show)
    plot_top_arrow_types(agg, args.top_arrows, out, show)
    plot_per_column_activity(agg, out, show)
    plot_chart_validity(agg, out, show)
    plot_steps_per_chart(agg, out, show)
    plot_chord_size(agg, out, show)
    plot_bpm(agg, out, show)
    plot_chart_duration(agg, out, show)
    plot_inter_step_interval(agg, out, show)
    plot_steps_per_second(agg, out, show)
    plot_time_bin_vs_note_kind(agg, out, show)
    plot_interval_vs_note_kind(agg, out, show)
    plot_time_bin_vs_chord_size(agg, out, show)
    plot_interval_vs_chord_size(agg, out, show)
    plot_time_vs_note_kind_strip(agg, out, show)

    return 0


if __name__ == "__main__":
    sys.exit(main())
