"""Check training chart files for chart validity (same rules as ChartValidityMetric)."""

from __future__ import annotations

import argparse
import pathlib
import sys

from stepcovnet.core import metrics
from stepcovnet.dataset_prep import pairing
from stepcovnet.generator import sm_format
from stepcovnet.onset_events import charts

# Chart .txt has 4 header lines (TITLE, BPM, NOTES, difficulty), then one line per step (1-based).
_CHART_HEADER_LINES = 4

_VIOLATION_KIND_DESCRIPTIONS = {
    "unmatched_3": "hold end (3) with no preceding hold start (2)",
    "tap_during_hold": "tap (1) during hold in column",
    "nested_hold": "hold start (2) while already in hold",
    "unterminated_hold": "hold started but not ended by end of chart",
}


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for chart validity checks."""
    parser = argparse.ArgumentParser(
        description="Check training data charts for chart validity violations."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing chart (.txt) and audio files (same layout as arrow training data).",
    )
    parser.add_argument(
        "--show_examples",
        action="store_true",
        help="Print example violation locations (step, time, arrow, line number) for lookup in each chart file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run chart validity checks over audio-chart pairs in ``--data_dir``."""
    args = build_parser().parse_args(argv)
    data_dir = args.data_dir
    show_examples = args.show_examples
    pairs = pairing.list_audio_chart_pairs(data_dir)
    if not pairs:
        print(f"No audio-chart pairs found in {data_dir!r}.", file=sys.stderr)
        return 2
    songs_in_violation: list[
        tuple[str, int, int, str, list | None, list | None, list | None]
    ] = []
    for _audio_path, chart_path in pairs:
        try:
            times, cols = charts.parse_step_chart(chart_path, binary_timings=False)
        except Exception as e:
            print(f"Failed to parse {chart_path!r}: {e}", file=sys.stderr)
            songs_in_violation.append(
                (pathlib.Path(chart_path).stem, -1, -1, chart_path, None, None, None)
            )
            continue
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            cols
        )
        if violations > 0:
            song_name = pathlib.Path(chart_path).stem
            songs_in_violation.append(
                (
                    song_name,
                    violations,
                    hold_ends,
                    chart_path,
                    times.tolist(),
                    cols.tolist(),
                    examples,
                )
            )
    if songs_in_violation:
        print(f"Found {len(songs_in_violation)} songs in violation.")
        print("Chart validity violations found in the following chart(s):")
        for (
            name,
            violations,
            hold_ends,
            chart_path,
            times,
            cols,
            examples,
        ) in songs_in_violation:
            if violations == -1:
                print(f"  - {name!s} (parse error)")
            else:
                print(
                    f"  - {name!s} ({violations} violation(s), {hold_ends} hold end(s))"
                )
                if (
                    show_examples
                    and examples
                    and times is not None
                    and cols is not None
                ):
                    print(f"    Chart: {chart_path!s}")
                    for step_idx, column, kind in examples:
                        line_num = _CHART_HEADER_LINES + step_idx + 1
                        time_s = times[step_idx]
                        arrow_str = sm_format.int_to_base4_string(
                            int(cols[step_idx]), min_digits=4
                        )
                        kind_desc = _VIOLATION_KIND_DESCRIPTIONS.get(kind, kind)
                        print(
                            f"    Example: step {step_idx}, time {time_s:.4f}s, "
                            f"arrow {arrow_str!r}, column {column} — {kind_desc} "
                            f"(line {line_num} in file)"
                        )
        return 1
    print("All charts passed chart validity check.")
    return 0


__all__ = ["build_parser", "main"]
