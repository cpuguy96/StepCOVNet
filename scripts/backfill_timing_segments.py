#!/usr/bin/env python3
"""Idempotently backfill canonical ``timing_segments`` into processed ``.chart.json`` files.

Usage::

    python scripts/backfill_timing_segments.py \
      --processed_dir data/final_data \
      --raw_dir data/raw_data
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import models, msd_parser, simfile_adapter, timing_engine
from stepcovnet.ddcl import slots as ddcl_slots


def _chart_match_key(
    difficulty: str,
    meter: int,
    chart_name: str,
) -> tuple[str, int, str]:
    return (difficulty.strip().lower(), int(meter), chart_name.strip())


def _match_simfile_charts(
    sim: msd_parser.ParsedSimfile,
    exported_charts: Sequence[models.ParsedChart],
) -> list[msd_parser.ParsedChartBlock | None]:
    """Match each exported ``ParsedChart`` to its source ``dance-single`` block."""
    by_full: dict[
        tuple[str, int, str], collections.deque[msd_parser.ParsedChartBlock]
    ] = collections.defaultdict(collections.deque)
    by_diff_meter: dict[
        tuple[str, int], collections.deque[msd_parser.ParsedChartBlock]
    ] = collections.defaultdict(collections.deque)
    for sc in sim.charts:
        if not simfile_adapter.is_dance_single(sc):
            continue
        diff, _kind, _warns = simfile_adapter.normalize_difficulty(
            str(sc.difficulty or "")
        )
        meter = int(sc.meter or 0)
        cname = str(getattr(sc, "chartname", None) or "").strip()
        by_full[_chart_match_key(diff, meter, cname)].append(sc)
        by_diff_meter[(diff, meter)].append(sc)

    matched: list[msd_parser.ParsedChartBlock | None] = []
    for ch in exported_charts:
        full_key = _chart_match_key(
            ch.summary.difficulty,
            ch.summary.meter,
            ch.summary.chart_name,
        )
        dm_key = (ch.summary.difficulty.strip().lower(), int(ch.summary.meter))
        if by_full[full_key]:
            sc = by_full[full_key].popleft()
            if sc in by_diff_meter[dm_key]:
                by_diff_meter[dm_key].remove(sc)
            matched.append(sc)
        elif by_diff_meter[dm_key]:
            matched.append(by_diff_meter[dm_key].popleft())
        else:
            matched.append(None)
    return matched


def _segments_equal(
    current: Sequence[models.TimingSegment],
    target: Sequence[models.TimingSegment],
) -> bool:
    if len(current) != len(target):
        return False
    return all(
        a.start_beat == b.start_beat
        and a.start_time_sec == b.start_time_sec
        and a.bpm == b.bpm
        for a, b in zip(current, target, strict=True)
    )


def _write_json_atomic(path: pathlib.Path, payload: dict) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _validate_timing_segments(
    segments: Sequence[models.TimingSegment],
    *,
    context: str,
) -> None:
    """Assert canonical TimingSegments are non-empty, positive-BPM, and strictly increasing."""
    if not segments:
        raise ValueError(f"empty timing_segments for {context}")
    prev_beat = -math.inf
    prev_time = -math.inf
    for idx, seg in enumerate(segments):
        if seg.bpm <= 0.0 or not math.isfinite(seg.bpm):
            raise ValueError(f"non-positive BPM {seg.bpm!r} at seg={idx} for {context}")
        if seg.start_beat <= prev_beat or not math.isfinite(seg.start_beat):
            raise ValueError(
                f"non-increasing start_beat {seg.start_beat} <= {prev_beat} for {context}"
            )
        if seg.start_time_sec <= prev_time or not math.isfinite(seg.start_time_sec):
            raise ValueError(
                f"non-increasing start_time_sec {seg.start_time_sec} <= {prev_time} for {context}"
            )
        prev_beat = seg.start_beat
        prev_time = seg.start_time_sec


def _count_off_grid_notes(
    times_sec: Sequence[float] | np.ndarray,
    offset_sec: float,
    segments: Sequence[models.TimingSegment],
    *,
    tolerance_beats: float = 0.01,
) -> int:
    """Count note timestamps whose reconstructed beat is further than ``tolerance_beats`` from a 48th/64th grid."""
    times = np.asarray(times_sec, dtype=np.float64)
    if times.size == 0:
        return 0
    beats = ddcl_slots.times_to_beats_array(
        times,
        offset_sec,
        tuple(segments),
    )
    res48 = np.abs(beats * 48.0 - np.rint(beats * 48.0)) / 48.0
    res64 = np.abs(beats * 64.0 - np.rint(beats * 64.0)) / 64.0
    return int(np.sum(np.minimum(res48, res64) > tolerance_beats))


def backfill_corpus(
    processed_dir: pathlib.Path,
    raw_dir: pathlib.Path,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Backfill canonical ``timing_segments`` across ``processed_dir/*/*/*.chart.json``.

    Args:
        processed_dir: Directory containing processed ``{bundle}/{song}/{song}.chart.json``.
        raw_dir: Raw simfile root referenced by ``source_pack_relpath``.
        dry_run: When True, inspect and count updates without modifying files.

    Returns:
        Counts dict with keys ``scanned``, ``updated``, ``unchanged``, ``split_charts``, ``off_grid_notes``.
    """
    chart_paths = sorted(processed_dir.glob("*/*/*.chart.json"))
    stats = {
        "scanned": 0,
        "updated": 0,
        "unchanged": 0,
        "split_charts": 0,
        "off_grid_notes": 0,
    }
    for chart_path in chart_paths:
        stats["scanned"] += 1
        raw_payload = json.loads(chart_path.read_text(encoding="utf-8"))
        doc = models.ParsedSongPack.from_dict(raw_payload)
        sim_path = raw_dir / doc.source_pack_relpath / doc.source_simfile
        sim = simfile_adapter.open_simfile(sim_path)
        song_td = timing_engine.TimingData.from_simfile(sim)
        song_timing = timing_engine.build_canonical_timing_segments(song_td)
        _validate_timing_segments(song_timing, context=str(chart_path))

        matched_sim_charts = _match_simfile_charts(sim, doc.charts)
        per_chart_timing: list[list[models.TimingSegment]] = []
        for idx, parsed_ch in enumerate(doc.charts):
            sc = matched_sim_charts[idx]
            if sc is None:
                per_chart_timing.append([])
                effective_timing = song_timing
            else:
                chart_td = timing_engine.TimingData.from_simfile(sim, sc)
                if chart_td != song_td:
                    stats["split_charts"] += 1
                    ch_seg = timing_engine.build_canonical_timing_segments(chart_td)
                    _validate_timing_segments(
                        ch_seg, context=f"{chart_path}:chart[{idx}]"
                    )
                    per_chart_timing.append(ch_seg)
                    effective_timing = ch_seg
                else:
                    per_chart_timing.append([])
                    effective_timing = song_timing
            stats["off_grid_notes"] += _count_off_grid_notes(
                parsed_ch.times_sec,
                doc.metadata.offset_sec,
                effective_timing,
            )

        changed = not _segments_equal(doc.metadata.timing_segments, song_timing)
        if not changed:
            for parsed_ch, target_ch_timing in zip(
                doc.charts, per_chart_timing, strict=True
            ):
                if not _segments_equal(parsed_ch.timing_segments, target_ch_timing):
                    changed = True
                    break

        if not changed:
            stats["unchanged"] += 1
            continue

        raw_payload["metadata"]["timing_segments"] = [s.as_dict() for s in song_timing]
        for ch_dict, target_ch_timing in zip(
            raw_payload["charts"], per_chart_timing, strict=True
        ):
            if target_ch_timing:
                ch_dict["timing_segments"] = [s.as_dict() for s in target_ch_timing]
            else:
                ch_dict.pop("timing_segments", None)

        if not dry_run:
            _write_json_atomic(chart_path, raw_payload)
        stats["updated"] += 1

    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backfill canonical TimingSegments into processed .chart.json files.",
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
        help="Compute changes without writing files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for backfilling canonical timing segments."""
    args = _build_parser().parse_args(argv)
    stats = backfill_corpus(
        args.processed_dir,
        args.raw_dir,
        dry_run=bool(args.dry_run),
    )
    print(
        f"[backfill_timing_segments] dir={args.processed_dir} "
        f"scanned={stats['scanned']} updated={stats['updated']} "
        f"unchanged={stats['unchanged']} split_charts={stats['split_charts']} "
        f"off_grid_notes={stats['off_grid_notes']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
