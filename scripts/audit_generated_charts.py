"""CLI to audit generated StepMania `.sm` packs for musical and playability defects."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from stepcovnet.e2e_eval import chart_musical_audit


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for generated-chart musical audit."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit generated .sm packs for tempo-seam glitches, meter collisions, "
            "acoustic band recall gaps, energy contrast, and Stage-2 pad playability."
        )
    )
    parser.add_argument(
        "target",
        nargs="?",
        default="output",
        help="Path to a single .sm file or a directory containing generated packs (default: output).",
    )
    parser.add_argument(
        "--difficulty",
        default="Challenge",
        help="Primary difficulty to audit for acoustic & pattern stats (default: Challenge).",
    )
    parser.add_argument(
        "--no_audio",
        action="store_true",
        help="Skip audio loading and audit only simfile tempo, meters, and step patterns.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON report instead of human-readable table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the generated-chart musical and playability audit CLI."""
    args = build_parser().parse_args(argv)
    target = pathlib.Path(args.target)
    if target.is_file():
        reports = [
            chart_musical_audit.audit_simfile_path(
                target,
                difficulty=args.difficulty,
                with_audio=not args.no_audio,
            )
        ]
    elif target.is_dir():
        reports = chart_musical_audit.audit_output_dir(
            target,
            difficulty=args.difficulty,
            with_audio=not args.no_audio,
        )
    else:
        print(f"Target not found: {target}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        print(chart_musical_audit.format_audit_report(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
