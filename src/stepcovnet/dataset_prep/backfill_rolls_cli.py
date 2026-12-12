"""CLI module for backfilling sparse ``roll_heads`` into processed ``.chart.json`` files."""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Sequence

from stepcovnet.dataset_prep import (
    arrow_rows,
    backfill_timing_cli,
    models,
    simfile_adapter,
    simfile_parser,
)

__all__ = ["backfill_corpus_rolls", "build_parser", "main"]


def backfill_corpus_rolls(
    processed_dir: pathlib.Path,
    raw_dir: pathlib.Path,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Backfill sparse ``roll_heads`` into all ``.chart.json`` packs in ``processed_dir``.

    Args:
        processed_dir: Processed dataset root containing ``{bundle}/{id}/{id}.chart.json``.
        raw_dir: Raw simfile root referenced by each pack's ``source_pack_relpath``.
        dry_run: When True, compute counts without modifying files on disk.

    Returns:
        Summary counters: ``scanned``, ``updated``, ``unchanged``,
        ``charts_with_rolls``, ``total_roll_panels``, ``mismatched_charts``,
        and ``missing_simfiles``.
    """
    chart_paths = sorted(processed_dir.rglob("*.chart.json"))
    stats = {
        "scanned": 0,
        "updated": 0,
        "unchanged": 0,
        "charts_with_rolls": 0,
        "total_roll_panels": 0,
        "mismatched_charts": 0,
        "missing_simfiles": 0,
    }
    for chart_path in chart_paths:
        stats["scanned"] += 1
        raw_payload = json.loads(chart_path.read_text(encoding="utf-8"))
        doc = models.ParsedSongPack.from_dict(raw_payload)
        sim_path = raw_dir / doc.source_pack_relpath / doc.source_simfile
        if not sim_path.is_file():
            stats["missing_simfiles"] += 1
            stats["unchanged"] += 1
            continue
        sim = simfile_adapter.open_simfile(sim_path)
        matched_sim_charts = backfill_timing_cli._match_simfile_charts(sim, doc.charts)

        changed = False
        for idx, (parsed_ch, ch_dict) in enumerate(
            zip(doc.charts, raw_payload["charts"], strict=True)
        ):
            sc = matched_sim_charts[idx]
            if sc is None:
                stats["mismatched_charts"] += 1
                continue
            timed_notes = simfile_parser.time_chart_notes(sim, sc)
            _times, _rows, col_codes, roll_heads, _enc_stats = (
                arrow_rows.encode_timed_chart_rows_with_rolls(timed_notes)
            )
            if col_codes != parsed_ch.column_codes:
                stats["mismatched_charts"] += 1
                continue
            if roll_heads:
                stats["charts_with_rolls"] += 1
                stats["total_roll_panels"] += sum(
                    bin(int(mask)).count("1") for _step, mask in roll_heads
                )
            existing = ch_dict.get("roll_heads", [])
            if existing != roll_heads:
                changed = True
                if roll_heads:
                    ch_dict["roll_heads"] = roll_heads
                else:
                    ch_dict.pop("roll_heads", None)

        if not changed:
            stats["unchanged"] += 1
            continue
        if not dry_run:
            backfill_timing_cli._write_json_atomic(chart_path, raw_payload)
        stats["updated"] += 1
    return stats


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for roll-head backfilling."""
    parser = argparse.ArgumentParser(
        description="Backfill sparse roll_heads into processed .chart.json files.",
    )
    parser.add_argument(
        "--processed_dir",
        type=pathlib.Path,
        required=True,
        help="Processed dataset directory (e.g. data/final_data).",
    )
    parser.add_argument(
        "--raw_dir",
        type=pathlib.Path,
        required=True,
        help="Corresponding raw pack directory (e.g. data/raw_data).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help="Compute roll counts without writing files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for backfilling sparse roll heads."""
    args = build_parser().parse_args(argv)
    stats = backfill_corpus_rolls(
        args.processed_dir,
        args.raw_dir,
        dry_run=bool(args.dry_run),
    )
    print(
        f"[backfill_rolls] dir={args.processed_dir} "
        f"scanned={stats['scanned']} updated={stats['updated']} "
        f"unchanged={stats['unchanged']} charts_with_rolls={stats['charts_with_rolls']} "
        f"total_roll_panels={stats['total_roll_panels']} "
        f"mismatched={stats['mismatched_charts']} "
        f"missing_simfiles={stats['missing_simfiles']}",
        flush=True,
    )
    return 0
