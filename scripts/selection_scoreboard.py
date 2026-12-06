#!/usr/bin/env python3
"""Print or export a ranked scoreboard of Stage-2 step selection runs.

Usage:
    python scripts/selection_scoreboard.py --filter fraxtil
    python scripts/selection_scoreboard.py --sort hold_acc --format json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import typing

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import _common  # noqa: E402
from stepcovnet.selection import scoreboard  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_ROOTS = scoreboard.DEFAULT_SEARCH_ROOTS
VALID_SORT_KEYS = scoreboard.VALID_SORT_KEYS
SelectionScoreboardRow = scoreboard.SelectionScoreboardRow

_read_json = _common.read_json_dict
_as_float = scoreboard._as_float
_as_int_like = scoreboard._as_int_like
_infer_ckpt_label = scoreboard._infer_ckpt_label
_parse_eval_row = scoreboard._parse_eval_row
_read_run_timestamp = scoreboard._read_run_timestamp
scan_runs = scoreboard.scan_runs
rank_rows = scoreboard.rank_rows
plateau_summary = scoreboard.plateau_summary
detect_plateau = scoreboard.detect_plateau
_fmt_opt = scoreboard._fmt_opt
_fmt_pair = scoreboard._fmt_pair
format_markdown_table = scoreboard.format_markdown_table


def _resolve_roots(raw_roots: typing.Sequence[str]) -> list[pathlib.Path]:
    """Resolve relative search root paths against the repository root.

    Args:
        raw_roots: CLI root directory strings.

    Returns:
        List of resolved :class:`pathlib.Path` directories.
    """
    return _common.resolve_repo_roots(raw_roots, REPO)


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Stage-2 selection scoreboard.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Rank Stage-2 step selection runs from experiments/colab/*/eval_val_*.json.",
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(DEFAULT_SEARCH_ROOTS),
        help="Run parent directories to scan (default: experiments/colab).",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Case-insensitive substring filter on run directory name.",
    )
    parser.add_argument(
        "--ckpt",
        default="",
        help="Optional exact checkpoint label filter (e.g. best, best_acc, last).",
    )
    parser.add_argument(
        "--sort",
        choices=VALID_SORT_KEYS,
        default="micro_top1",
        help="Ranking column (default: micro_top1).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="Maximum rows to output (0 = all).",
    )
    parser.add_argument(
        "--plateau-window",
        type=int,
        default=5,
        help="Trailing timestamped runs checked for plateau alert (default: 5).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "jsonl"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional file path to write output in addition to printing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Scan selection evaluation directories and print a ranked scoreboard.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    roots = _resolve_roots(args.roots)
    rows = scan_runs(roots, name_filter=args.filter, ckpt_filter=args.ckpt)
    ranked = rank_rows(rows, sort_by=args.sort)
    visible = ranked[: args.top] if args.top > 0 else ranked

    if args.format == "json":
        text = json.dumps(
            {
                "plateau": plateau_summary(ranked, window=args.plateau_window),
                "runs": [row.as_dict() for row in visible],
            },
            indent=2,
        )
    elif args.format == "jsonl":
        text = "\n".join(json.dumps(row.as_dict()) for row in visible)
    else:
        text = format_markdown_table(
            ranked,
            top_k=args.top,
            plateau_window=args.plateau_window,
        )

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    print(text)
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
