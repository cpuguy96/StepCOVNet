"""CLI entrypoint for automated StepMania pack quality, bandwidth, and sync audit."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
from collections.abc import Sequence

from stepcovnet.slot48 import pack_audit, pack_ergonomics

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for multi-genre pack quality & sync auditing."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit prepared StepMania packs for pad-only charts, >=14 kHz full "
            "bandwidth, Null vs ITG2 (-9 ms) sync, and zero-leakage dedup."
        )
    )
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument(
        "--protected_roots",
        nargs="*",
        default=[],
        help="Reference corpus roots to exclude overlaps against.",
    )
    parser.add_argument(
        "--exclude_normalized_ids",
        nargs="*",
        default=[],
        help="Extra song slugs excluded alongside permanent holdouts.",
    )
    parser.add_argument("--min_sr", type=int, default=44100)
    parser.add_argument("--min_hf_ratio_db", type=float, default=-48.0)
    parser.add_argument("--max_single_meter_only", type=int, default=16)
    parser.add_argument(
        "--no_pad_ergonomics",
        action="store_true",
        help="Disable keyboard hands/fast-jacks/dumpstream admission filtering.",
    )
    parser.add_argument(
        "--max_hand_rate",
        type=float,
        default=pack_ergonomics.DEFAULT_MAX_HAND_RATE,
    )
    parser.add_argument(
        "--max_fast_jack_100ms_rate",
        type=float,
        default=pack_ergonomics.DEFAULT_MAX_FAST_JACK_100MS_RATE,
    )
    parser.add_argument(
        "--max_dump_sub80ms_rate",
        type=float,
        default=pack_ergonomics.DEFAULT_MAX_DUMP_SUB80MS_RATE,
    )
    parser.add_argument(
        "--max_song_sync_outlier_ms",
        type=float,
        default=15.0,
        help="Reject songs deviating > this ms from pack median (<=0 disables).",
    )
    parser.add_argument(
        "--max_single_diff_share",
        type=float,
        default=None,
        help="Optional cap in [0, 1) on kept single-difficulty song share.",
    )
    parser.add_argument("--apply_sync_shift", action="store_true")
    parser.add_argument("--output_clean_index", type=str, default="")
    parser.add_argument("--report_json", type=str, default="")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Thread worker count for parallel Phase-1 audio audit & hashing.",
    )
    return parser


def _format_kept_diversity_summary(
    song_results: Sequence[pack_audit.SongAuditResult],
    rejected_bundles: set[str],
) -> str:
    """Return one-line diversity telemetry summary across kept songs."""
    kept_divs = [
        r.diversity
        for r in song_results
        if not r.rejected_reasons
        and r.bundle not in rejected_bundles
        and r.diversity is not None
    ]
    if not kept_divs:
        return "Kept Diversity: 0 songs"
    n = float(len(kept_divs))
    full5 = 100.0 * sum(1 for d in kept_divs if d.has_full_5diffs) / n
    single = 100.0 * sum(1 for d in kept_divs if d.is_single_diff) / n
    intro = 100.0 * sum(1 for d in kept_divs if d.is_immediate_intro) / n
    tri = 100.0 * sum(1 for d in kept_divs if d.has_triplets) / n
    s32 = 100.0 * sum(1 for d in kept_divs if d.has_32nds) / n
    return (
        f"Kept Diversity ({len(kept_divs)} songs): "
        f"full5={full5:.1f}% single={single:.1f}% intro<8b={intro:.1f}% "
        f"triplets={tri:.1f}% 32nds={s32:.1f}%"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for automated pack quality, bandwidth, and sync gating."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    out_idx = (
        pathlib.Path(args.output_clean_index)
        if str(args.output_clean_index).strip()
        else None
    )
    raw_outlier = float(args.max_song_sync_outlier_ms)
    if not math.isfinite(raw_outlier):
        raise ValueError(
            f"max_song_sync_outlier_ms must be finite; got {args.max_song_sync_outlier_ms}"
        )
    outlier_ms = raw_outlier if raw_outlier > 0.0 else None
    pack_stats, song_results = pack_audit.audit_prepared_corpus_packs(
        args.data_root,
        protected_roots=args.protected_roots,
        exclude_normalized_ids=args.exclude_normalized_ids,
        min_sr=int(args.min_sr),
        min_hf_ratio_db=float(args.min_hf_ratio_db),
        max_single_meter_only=int(args.max_single_meter_only),
        enforce_pad_ergonomics=not bool(args.no_pad_ergonomics),
        max_hand_rate=float(args.max_hand_rate),
        max_fast_jack_100ms_rate=float(args.max_fast_jack_100ms_rate),
        max_dump_sub80ms_rate=float(args.max_dump_sub80ms_rate),
        max_song_sync_outlier_ms=outlier_ms,
        max_single_diff_share=args.max_single_diff_share,
        apply_sync_shift=bool(args.apply_sync_shift),
        output_clean_index=out_idx,
        workers=max(1, int(args.workers)),
    )
    total = len(song_results)
    kept = sum(p.n_songs_kept for p in pack_stats)
    rejected_bundles = {
        p.bundle
        for p in pack_stats
        if p.sync_classification == "drifting_or_misaligned"
    }
    print(
        f"Pack Audit Summary: {kept}/{total} songs kept across {len(pack_stats)} packs"
    )
    for ps in pack_stats:
        med_s = (
            f"{ps.median_flux_peak_ms:+.2f}ms"
            if ps.median_flux_peak_ms is not None
            else "n/a"
        )
        iqr_s = (
            f"{ps.iqr_flux_peak_ms:.2f}ms" if ps.iqr_flux_peak_ms is not None else "n/a"
        )
        print(
            f"  {ps.bundle:36s} kept={ps.n_songs_kept:3d}/{ps.n_songs_total:3d}  "
            f"FluxPk={med_s:>8s} (IQR {iqr_s:>7s})  sync={ps.sync_classification}"
            + (" [SHIFTED +9ms]" if ps.shifted_to_null else "")
        )
    print(_format_kept_diversity_summary(song_results, rejected_bundles))
    if str(args.report_json).strip():
        rep_p = pathlib.Path(args.report_json)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(
            json.dumps(
                {
                    "packs": [dataclasses.asdict(p) for p in pack_stats],
                    "songs": [dataclasses.asdict(s) for s in song_results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0
