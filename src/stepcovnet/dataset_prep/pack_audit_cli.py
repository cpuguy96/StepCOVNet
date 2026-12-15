"""CLI entrypoint for automated StepMania pack quality, bandwidth, and sync audit."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Sequence

from stepcovnet.dataset_prep import pack_audit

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
    parser.add_argument("--min_sr", type=int, default=44100)
    parser.add_argument("--min_hf_ratio_db", type=float, default=-48.0)
    parser.add_argument("--apply_sync_shift", action="store_true")
    parser.add_argument("--output_clean_index", type=str, default="")
    parser.add_argument("--report_json", type=str, default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for automated pack quality, bandwidth, and sync gating."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    out_idx = (
        pathlib.Path(args.output_clean_index)
        if str(args.output_clean_index).strip()
        else None
    )
    pack_stats, song_results = pack_audit.audit_prepared_corpus_packs(
        args.data_root,
        protected_roots=args.protected_roots,
        min_sr=int(args.min_sr),
        min_hf_ratio_db=float(args.min_hf_ratio_db),
        apply_sync_shift=bool(args.apply_sync_shift),
        output_clean_index=out_idx,
    )
    total = len(song_results)
    kept = sum(p.n_songs_kept for p in pack_stats)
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
    if str(args.report_json).strip():
        pathlib.Path(args.report_json).write_text(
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
