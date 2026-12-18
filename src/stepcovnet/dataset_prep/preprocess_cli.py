"""CLI module for raw simfile pack preprocessing."""

from __future__ import annotations

import argparse
import json
import sys

from stepcovnet.dataset_prep import config, constants, pipeline

__all__ = ["build_parser", "main", "prep_config_from_args"]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for dataset preprocessing.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Preprocess raw StepMania packs into nested final_data layout.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Raw pack root or single bundle directory",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Processed output root",
    )
    parser.add_argument(
        "--export-mode",
        default=None,
        choices=[constants.EXPORT_MODE_ALL_SINGLES],
    )
    parser.add_argument(
        "--max-steps-per-chart",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--export-legacy-txt",
        action="store_true",
        default=None,
        help="Write multi-block v2 .txt beside chart JSON",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Run discovery and normalization only (no pack writes)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Replace existing bundle/id output directories",
    )
    parser.add_argument(
        "--allow-over-cap",
        action="store_true",
        default=None,
        help="Export charts above max-steps-per-chart",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        dest="limit_packs",
        metavar="N",
        help="Process only the first N packs (sorted by source path)",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Optional JSON config; CLI flags override file values",
    )
    return parser


def prep_config_from_args(args: argparse.Namespace) -> config.PrepConfig:
    """Resolve a validated :class:`config.PrepConfig` from parsed CLI args.

    Args:
        args: Parsed namespace from :func:`build_parser`.

    Returns:
        Validated preprocessing configuration.
    """
    if args.config_path:
        cfg = config.load_prep_config_json(args.config_path)
    else:
        cfg = config.default_prep_config()

    if args.input_dir is not None:
        cfg.input_dir = args.input_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.export_mode is not None:
        cfg.export_mode = config.ExportMode(args.export_mode)
    if args.max_steps_per_chart is not None:
        cfg.max_steps_per_chart = args.max_steps_per_chart
    if args.export_legacy_txt is not None:
        cfg.export_legacy_txt = args.export_legacy_txt
    if args.workers is not None:
        cfg.workers = args.workers
    if args.dry_run is not None:
        cfg.dry_run = args.dry_run
    if args.overwrite is not None:
        cfg.overwrite = args.overwrite
    if args.allow_over_cap is not None:
        cfg.allow_over_cap = args.allow_over_cap
    if args.limit_packs is not None:
        cfg.limit_packs = args.limit_packs
    config.validate_prep_config(cfg)
    return cfg


def main(argv: list[str] | None = None) -> int:
    """Run preprocess_dataset CLI.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success, ``1`` on validation/I/O error).
    """
    args = build_parser().parse_args(argv)
    try:
        prep_config = prep_config_from_args(args)
        report = pipeline.run_preprocess(prep_config)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report.as_dict(), indent=2))
    return 0
