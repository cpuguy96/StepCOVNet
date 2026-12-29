"""CLI entrypoint for unified multi-root corpus manifest and quota dashboard."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
from collections.abc import Sequence

from stepcovnet.slot48 import corpus_manifest

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for unified corpus manifest construction."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a unified multi-root clean corpus manifest with pack/charter "
            "sampling-weight caps and print the live quota dashboard."
        )
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="One or more label=path/to/training_index.json source specs.",
    )
    parser.add_argument(
        "--exclude_bundles",
        nargs="*",
        default=[],
        help="Bundle slugs to exclude (e.g. mizuki_s_simfiles).",
    )
    parser.add_argument(
        "--exclude_normalized_ids",
        nargs="*",
        default=[],
        help="Extra song slugs to exclude alongside permanent holdouts.",
    )
    parser.add_argument(
        "--protected_roots",
        nargs="*",
        default=[],
        help="Protected OOD/holdout corpus roots excluded from train.",
    )
    parser.add_argument(
        "--pack_genre_map",
        type=str,
        default="",
        help="Optional JSON file mapping normalized_bundle -> genre_bucket.",
    )
    parser.add_argument("--max_pack_share", type=float, default=0.05)
    parser.add_argument("--max_charter_share", type=float, default=0.08)
    parser.add_argument(
        "--strict_caps",
        action="store_true",
        help="Fail loudly if pack and charter caps cannot jointly converge.",
    )
    parser.add_argument("--balance_genres", action="store_true")
    parser.add_argument("--target_songs", type=int, default=4000)
    parser.add_argument(
        "--strict_target",
        action="store_true",
        help=(
            "Exit non-zero (code 2) and skip writing --output_manifest when "
            "train_songs < target_songs."
        ),
    )
    parser.add_argument("--check_features", action="store_true")
    parser.add_argument("--output_manifest", type=str, default="")
    parser.add_argument("--report_json", type=str, default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for unified corpus manifest building and quota reporting.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code ``0`` on success, or ``2`` when ``--strict_target`` is set
        and ``train_songs < target_songs``.

    Raises:
        ValueError: When ``--strict_target`` is paired with non-positive
            ``--target_songs``, or ``--pack_genre_map`` is malformed/invalid.
    """
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    if args.strict_target and int(args.target_songs) <= 0:
        raise ValueError("--target_songs must be > 0 when --strict_target is set")
    sources = corpus_manifest.parse_source_specs(args.sources)
    genre_map: dict[str, str] | None = None
    if str(args.pack_genre_map).strip():
        raw_map = json.loads(
            pathlib.Path(args.pack_genre_map).read_text(encoding="utf-8")
        )
        if not isinstance(raw_map, dict):
            raise ValueError(
                "pack_genre_map JSON must be an object mapping pack->genre"
            )
        genre_map = {str(k): str(v) for k, v in raw_map.items()}

    payload, dashboard = corpus_manifest.build_unified_manifest(
        sources,
        exclude_bundles=args.exclude_bundles,
        exclude_normalized_ids=args.exclude_normalized_ids,
        protected_roots=args.protected_roots,
        pack_genre_map=genre_map,
        max_pack_share=float(args.max_pack_share),
        max_charter_share=float(args.max_charter_share),
        strict_caps=bool(args.strict_caps),
        balance_genres=bool(args.balance_genres),
        target_songs=int(args.target_songs),
        check_features=bool(args.check_features),
    )
    print(corpus_manifest.format_quota_dashboard(dashboard))

    if str(args.report_json).strip():
        rep_p = pathlib.Path(args.report_json)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(
            json.dumps(dataclasses.asdict(dashboard), indent=2), encoding="utf-8"
        )
    if args.strict_target and dashboard.train_songs < dashboard.target_songs:
        deficit = dashboard.target_songs - dashboard.train_songs
        out_str = str(args.output_manifest).strip()
        stale_note = (
            f" Existing file at {out_str} was left untouched and may be stale."
            if out_str and pathlib.Path(out_str).exists()
            else ""
        )
        print(
            f"[ERROR] --strict_target failed: train_songs={dashboard.train_songs:,} "
            f"< target_songs={dashboard.target_songs:,} (deficit={deficit:,}). "
            f"Skipping --output_manifest write.{stale_note}",
            file=sys.stderr,
        )
        return 2
    if str(args.output_manifest).strip():
        out_p = pathlib.Path(args.output_manifest)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0
