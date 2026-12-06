#!/usr/bin/env python3
"""Print or export a ranked scoreboard of end-to-end StepCOVNet chart evaluations.

Usage::

    python scripts/e2e_scoreboard.py --roots experiments/e2e
    python scripts/e2e_scoreboard.py --compare-before before.json --compare-after after.json
"""

from __future__ import annotations

import argparse
import collections.abc
import datetime
import json
import pathlib
import statistics
import sys
from typing import Any

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_swarm_burn  # noqa: E402
import audit_train_log_perf  # noqa: E402

from stepcovnet import e2e_eval, e2e_scoreboard  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the E2E scoreboard tool."""
    parser = argparse.ArgumentParser(
        description="Rank end-to-end chart generation runs across quality, playability, and latency.",
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(e2e_scoreboard.DEFAULT_SEARCH_ROOTS),
        help="Directories or JSON paths to scan (default: experiments/e2e logs).",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Case-insensitive substring filter on run name.",
    )
    parser.add_argument(
        "--mode",
        choices=list(e2e_eval.VALID_E2E_MODES),
        default="e2e",
        help="Evaluation mode to rank (default: e2e).",
    )
    parser.add_argument(
        "--sort-by",
        choices=list(e2e_scoreboard.VALID_SORT_KEYS),
        default="e2e_score",
        help="Ranking column (default: e2e_score).",
    )
    parser.add_argument(
        "--baseline",
        default="",
        help="Run name (or substring) to use as delta baseline.",
    )
    parser.add_argument(
        "--min-charts",
        type=int,
        default=0,
        help="Ignore runs with fewer evaluated charts than this threshold.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="Maximum rows to output (0 = all).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "jsonl"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--compare-before",
        default="",
        help="Optional baseline eval_e2e.json path for Before vs. After comparison.",
    )
    parser.add_argument(
        "--compare-after",
        default="",
        help="Optional candidate eval_e2e.json path for Before vs. After comparison.",
    )
    parser.add_argument(
        "--include-swarm-telemetry",
        action="store_true",
        default=False,
        help="Include Part-2 swarm token burn, train perf audit, and active VM telemetry.",
    )
    parser.add_argument(
        "--burn-before",
        default="",
        help="Optional baseline burn JSON path from audit_swarm_burn.py.",
    )
    parser.add_argument(
        "--burn-after",
        default="",
        help="Optional candidate burn JSON path from audit_swarm_burn.py.",
    )
    parser.add_argument(
        "--window_min",
        type=float,
        default=60.0,
        help="Window in minutes for live audit_swarm_burn telemetry (default: 60).",
    )
    parser.add_argument(
        "--coordinator-id",
        default="",
        help="Optional coordinator conversation UUID for audit_swarm_burn.",
    )
    parser.add_argument(
        "--exp-prefix",
        default="",
        help="Experiment filename prefix for telemetry counts (default: today's EXP-YYYYMMDD).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional file path to write output in addition to printing.",
    )
    return parser


def _resolve_roots(raw_roots: collections.abc.Sequence[str]) -> list[pathlib.Path]:
    """Resolve relative root paths against the repository root."""
    resolved: list[pathlib.Path] = []
    for raw in raw_roots:
        path = pathlib.Path(raw)
        if not path.is_absolute():
            path = REPO / path
        resolved.append(path)
    return resolved


def _summarize_burn_metrics(burn: dict[str, Any]) -> dict[str, Any]:
    """Normalize scalar burn fields from ``audit_swarm_burn`` output."""
    totals = burn.get("totals", {})
    by_agent = burn.get("by_agent", {})

    def _get_hr(key_hr: str, key_total: str) -> float | None:
        if key_hr in totals:
            return float(totals[key_hr])
        if key_total in totals:
            return float(totals[key_total]) * float(burn.get("scale_to_hr") or 1.0)
        return None

    lane_ctxs = [
        int(v.get("avg_ctx") or 0)
        for name, v in by_agent.items()
        if name.startswith("lane-") and int(v.get("avg_ctx") or 0) > 0
    ]
    clean_lane_ctxs = [c for c in lane_ctxs if c <= 150_000] or lane_ctxs
    tot_eq = max(1.0, float(_get_hr("eq_per_hr", "eq_total") or 0.0))
    watcher_eq = sum(
        float(v.get("eq_per_hr") or 0.0)
        for name, v in by_agent.items()
        if name.startswith("monitor") or name.startswith("perf-watch")
    )
    poll_calls = sum(int(v.get("poll_calls") or 0) for v in by_agent.values())
    return {
        "eq_per_hr": _get_hr("eq_per_hr", "eq_total"),
        "calls_per_hr": float(totals.get("calls_per_hr") or 0.0),
        "lane_avg_ctx_med": statistics.median(clean_lane_ctxs)
        if clean_lane_ctxs
        else None,
        "watcher_share_pct": round(100.0 * watcher_eq / tot_eq, 2),
        "poll_calls": poll_calls,
        "burn_warns": (
            len(burn["warnings"]) if isinstance(burn.get("warnings"), list) else None
        ),
    }


def _collect_swarm_telemetry(args: argparse.Namespace) -> dict[str, Any]:
    """Collect Part-2 swarm token-burn, train perf-audit, EXP/NOTE, and VM telemetry."""
    burn_before_raw = (
        json.loads(pathlib.Path(args.burn_before).read_text(encoding="utf-8"))
        if args.burn_before and pathlib.Path(args.burn_before).is_file()
        else {}
    )
    burn_before = _summarize_burn_metrics(burn_before_raw) if burn_before_raw else {}

    burn_after: dict[str, Any] = {}
    if args.burn_after and pathlib.Path(args.burn_after).is_file():
        burn_after = _summarize_burn_metrics(
            json.loads(pathlib.Path(args.burn_after).read_text(encoding="utf-8"))
        )
    else:
        try:
            cid = audit_swarm_burn._detect_coordinator_id(
                audit_swarm_burn.DEFAULT_BRAIN_ROOT, args.coordinator_id
            )
            until_dt = datetime.datetime.now(datetime.UTC)
            since_dt = until_dt - datetime.timedelta(minutes=float(args.window_min))
            raw_after = audit_swarm_burn.audit_window(
                audit_swarm_burn.DEFAULT_BRAIN_ROOT, cid, since_dt, until_dt
            )
            burn_after = _summarize_burn_metrics(raw_after)
        except FileNotFoundError:
            burn_after = {}

    prefix = args.exp_prefix.strip() or datetime.datetime.now(datetime.UTC).strftime(
        "EXP-%Y%m%d"
    )
    exp_dir = REPO / "docs" / "research" / "experiments"
    note_dir = REPO / "docs" / "research" / "notes"
    exp_files = sorted(exp_dir.rglob(f"{prefix}-*.md")) if exp_dir.is_dir() else []
    note_tag = prefix.replace("EXP-", "NOTE-")
    note_files = sorted(note_dir.rglob(f"{note_tag}-*.md")) if note_dir.is_dir() else []

    perf_reports: list[dict[str, Any]] = []
    for root in (REPO / "experiments" / "colab", REPO / "models_wsl"):
        if not root.is_dir():
            continue
        for log_path in sorted(root.rglob("train.log")):
            try:
                rep = audit_train_log_perf.audit_train_log_perf(log_path)
            except Exception:
                continue
            if int(rep.get("steady_epochs") or 0) > 0:
                perf_reports.append(rep)

    active_vms: list[str] = []
    for st_path in sorted(pathlib.Path("/tmp").glob("colab_*.json")):
        try:
            data = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("status") == "running":
            active_vms.append(st_path.name)

    return {
        "burn_before": burn_before,
        "burn_after": burn_after,
        "telemetry": {
            "exp_count": len(exp_files),
            "latest_exp": exp_files[-1].stem if exp_files else "-",
            "note_count": len(note_files),
            "latest_note": note_files[-1].stem if note_files else "-",
            "train_logs": len(perf_reports),
            "perf_audit_pass": sum(
                1 for r in perf_reports if r.get("status") == "PASS"
            ),
            "active_colab_vms": len(active_vms),
            "active_vm_files": active_vms,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Scan E2E evaluation JSON reports and render a ranked scoreboard or diff.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.

    Raises:
        ValueError: If only one of ``--compare-before`` / ``--compare-after`` is
            passed or if either report cannot be loaded.
    """
    args = _build_parser().parse_args(argv)
    if bool(args.compare_before) != bool(args.compare_after):
        raise ValueError("Pass both --compare-before and --compare-after together.")

    if args.compare_before and args.compare_after:
        before_row = e2e_scoreboard.load_e2e_report_row(
            args.compare_before, source="before", mode=args.mode
        )
        after_row = e2e_scoreboard.load_e2e_report_row(
            args.compare_after, source="after", mode=args.mode
        )
        if before_row is None or after_row is None:
            raise ValueError(
                f"Failed to load mode {args.mode!r} from comparison reports."
            )
        paired_stats = e2e_scoreboard.compute_paired_song_comparison(
            args.compare_before, args.compare_after, mode=args.mode
        )
        swarm_tel = (
            _collect_swarm_telemetry(args) if args.include_swarm_telemetry else None
        )
        if args.format == "json":
            payload: dict[str, Any] = {
                "before": before_row.as_dict(),
                "after": after_row.as_dict(),
                "paired_song_comparison": paired_stats,
            }
            if swarm_tel is not None:
                payload["swarm_telemetry"] = swarm_tel
            text = json.dumps(payload, indent=2)
        elif args.format == "jsonl":
            text = "\n".join(
                [json.dumps(before_row.as_dict()), json.dumps(after_row.as_dict())]
            )
        else:
            text = e2e_scoreboard.format_before_after_table(
                before_row,
                after_row,
                paired_stats=paired_stats,
                swarm_telemetry=swarm_tel,
            )
    else:
        roots = _resolve_roots(args.roots)
        rows = e2e_scoreboard.scan_e2e_runs(
            roots,
            name_filter=args.filter,
            min_charts=args.min_charts,
            mode=args.mode,
        )
        ranked = e2e_scoreboard.rank_e2e_rows(rows, sort_by=args.sort_by)
        visible = ranked[: args.top] if args.top > 0 else ranked
        if args.format == "json":
            text = json.dumps(
                {
                    "plateau": e2e_scoreboard.detect_e2e_plateau(ranked),
                    "pareto_frontier": sorted(
                        e2e_scoreboard.compute_pareto_frontier(ranked)
                    ),
                    "runs": [r.as_dict() for r in visible],
                },
                indent=2,
            )
        elif args.format == "jsonl":
            text = "\n".join(json.dumps(r.as_dict()) for r in visible)
        else:
            text = e2e_scoreboard.format_markdown_table(
                ranked,
                baseline_name=args.baseline,
                top_k=args.top,
            )

    print(text)
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
