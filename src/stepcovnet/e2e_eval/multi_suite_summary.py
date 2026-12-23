"""Cross-suite E2E summary aggregation, sweep ranking, and Markdown tables."""

from __future__ import annotations

import collections.abc
from typing import Any

__all__ = [
    "CANONICAL_4_SUITES",
    "CANONICAL_5_SUITES",
    "build_multi_suite_summary",
    "build_multi_suite_sweep_summary",
    "format_multi_suite_sweep_table",
    "format_multi_suite_table",
]

CANONICAL_4_SUITES: tuple[str, ...] = ("fraxtil", "f2", "b1", "b2")
CANONICAL_5_SUITES: tuple[str, ...] = ("fraxtil", "f2", "b1", "b2", "b3")

_MEAN_METRIC_KEYS: tuple[str, ...] = (
    "e2e_score",
    "ev_f1_20ms",
    "ev_f1_50ms",
    "matched_note_kind_acc",
    "matched_k4_arrow_acc",
    "arrow_dist_match",
    "style_match",
    "density_ratio",
    "pack_monotonicity_rate",
    "sec_per_song",
)


def _extract_mode_metrics(report: dict[str, Any], mode: str) -> dict[str, Any]:
    """Extract standardized metrics from one report for ``mode``."""
    summary = report["modes"][mode]
    return {
        "n_songs": int(report.get("n_songs", 0)),
        "n_charts": int(report.get("n_charts", 0)),
        "e2e_score": float(summary["e2e_score"]),
        "ev_f1_20ms": float(summary.get("ev_f1_20ms", 0.0)),
        "ev_f1_50ms": float(summary.get("ev_f1_50ms", 0.0)),
        "matched_note_kind_acc": float(summary.get("matched_note_kind_acc", 0.0)),
        "matched_k4_arrow_acc": float(summary.get("matched_k4_arrow_acc", 0.0)),
        "arrow_dist_match": float(summary.get("arrow_dist_match", 0.0)),
        "style_match": float(summary.get("style_match", 0.0)),
        "density_ratio": float(summary.get("density_ratio", 0.0)),
        "n_violations": int(summary.get("n_violations", 0)),
        "sm_tick_collisions": int(summary.get("sm_tick_collisions", 0)),
        "pack_monotonicity_rate": float(summary.get("pack_monotonicity_rate", 0.0)),
        "sec_per_song": float(summary.get("sec_per_song", 0.0)),
        "guardrails_pass": bool(summary.get("guardrails_pass", False)),
    }


def _aggregate_metric_rows(
    rows: collections.abc.Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Return unweighted cross-suite means and violation/pass totals for ``rows``."""
    count = len(rows)
    if count <= 0:
        raise ValueError("Cannot aggregate empty suite metric rows.")
    agg: dict[str, Any] = {
        "n_suites": count,
        "n_songs": sum(int(r["n_songs"]) for r in rows),
        "n_charts": sum(int(r["n_charts"]) for r in rows),
        "n_violations": sum(int(r["n_violations"]) for r in rows),
        "sm_tick_collisions": sum(int(r["sm_tick_collisions"]) for r in rows),
        "guardrails_pass_count": sum(1 for r in rows if bool(r["guardrails_pass"])),
        "guardrails_pass": all(bool(r["guardrails_pass"]) for r in rows),
    }
    for key in _MEAN_METRIC_KEYS:
        agg[key] = sum(float(r[key]) for r in rows) / float(count)
    return agg


def _collect_canonical_aggregates(
    rows_by_lower: collections.abc.Mapping[str, dict[str, Any]],
    all_rows: collections.abc.Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build ``mean_all`` plus optional ``canon_4`` and ``suite_5`` aggregates."""
    aggregates: dict[str, dict[str, Any]] = {
        "mean_all": _aggregate_metric_rows(all_rows)
    }
    if all(name in rows_by_lower for name in CANONICAL_4_SUITES):
        aggregates["canon_4"] = _aggregate_metric_rows(
            [rows_by_lower[name] for name in CANONICAL_4_SUITES]
        )
    if all(name in rows_by_lower for name in CANONICAL_5_SUITES):
        aggregates["suite_5"] = _aggregate_metric_rows(
            [rows_by_lower[name] for name in CANONICAL_5_SUITES]
        )
    return aggregates


def build_multi_suite_summary(
    reports_by_suite: collections.abc.Mapping[str, dict[str, Any]],
    *,
    modes: collections.abc.Sequence[str],
    reused_suites: collections.abc.Collection[str] = (),
    output_paths: collections.abc.Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build cross-suite single-eval summary payload for primary mode ``modes[0]``.

    Args:
        reports_by_suite: Ordered mapping ``suite_name -> report_dict``.
        modes: Evaluated mode sequence (primary mode is ``modes[0]``).
        reused_suites: Suite names satisfied from existing disk outputs.
        output_paths: Optional mapping ``suite_name -> output_json_path``.

    Returns:
        Structured summary dict suitable for JSON persistence and table display.
    """
    primary_mode = str(modes[0])
    reused_set = set(reused_suites)
    suites_out: dict[str, dict[str, Any]] = {}
    rows_by_lower: dict[str, dict[str, Any]] = {}
    ordered_rows: list[dict[str, Any]] = []
    for name, report in reports_by_suite.items():
        metrics = _extract_mode_metrics(report, primary_mode)
        entry = {
            **metrics,
            "reused_existing": name in reused_set,
            "output_path": output_paths.get(name, "") if output_paths else "",
        }
        suites_out[name] = entry
        rows_by_lower[name.lower()] = metrics
        ordered_rows.append(metrics)
    return {
        "kind": "single",
        "mode": primary_mode,
        "modes": [str(m) for m in modes],
        "suite_order": list(reports_by_suite.keys()),
        "suites": suites_out,
        "aggregates": _collect_canonical_aggregates(rows_by_lower, ordered_rows),
    }


def _resolve_sweep_candidate_label(rep: dict[str, Any], suite_name: str) -> str:
    """Resolve canonical candidate label for ``rep`` inside ``suite_name``."""
    raw_name = str(rep.get("run_name", "")).strip()
    prefix = f"{suite_name}_"
    if raw_name.startswith(prefix):
        stripped = raw_name[len(prefix) :].strip()
        if stripped:
            return stripped
    meta = rep.get("metadata")
    if isinstance(meta, dict):
        sw_idx = meta.get("sweep_index")
        if isinstance(sw_idx, int) and not isinstance(sw_idx, bool):
            return f"idx_{sw_idx}"
    return raw_name


def build_multi_suite_sweep_summary(
    ranked_by_suite: collections.abc.Mapping[str, list[dict[str, Any]]],
    *,
    modes: collections.abc.Sequence[str],
    reused_suites: collections.abc.Collection[str] = (),
    output_paths: collections.abc.Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate and rank multi-suite decoding sweep candidates by cross-suite mean.

    Validates that candidate labels are non-empty, unique within every suite, and
    aligned across all suites before computing cross-suite means.

    Args:
        ranked_by_suite: Ordered mapping ``suite_name -> ranked candidate reports``.
        modes: Evaluated mode sequence (primary mode is ``modes[0]``).
        reused_suites: Suite names satisfied from existing disk outputs.
        output_paths: Optional mapping ``suite_name -> sweep_ranked_json_path``.

    Returns:
        Structured multi-suite sweep summary with candidates ranked descending.

    Raises:
        ValueError: If candidate labels are empty, duplicated within a suite, or
            do not cover identical suites across all candidates.
    """
    primary_mode = str(modes[0])
    reused_set = set(reused_suites)
    expected_suites = set(ranked_by_suite.keys())
    by_candidate: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_name, cand_reports in ranked_by_suite.items():
        seen_in_suite: set[str] = set()
        for rep in cand_reports:
            label = _resolve_sweep_candidate_label(rep, suite_name)
            if not label:
                raise ValueError(
                    f"Empty sweep candidate label in suite {suite_name!r}."
                )
            if label in seen_in_suite:
                raise ValueError(
                    f"Duplicate sweep candidate label {label!r} in suite {suite_name!r}."
                )
            seen_in_suite.add(label)
            by_candidate.setdefault(label, {})[suite_name] = _extract_mode_metrics(
                rep, primary_mode
            )
    ranked_candidates: list[dict[str, Any]] = []
    for label, suite_rows in by_candidate.items():
        if set(suite_rows.keys()) != expected_suites:
            missing = sorted(expected_suites - set(suite_rows.keys()))
            raise ValueError(
                f"Sweep candidate {label!r} is missing suites {missing}; "
                "refusing to rank mismatched candidate sets."
            )
        rows_by_lower = {k.lower(): v for k, v in suite_rows.items()}
        ordered_rows = [suite_rows[s] for s in ranked_by_suite]
        aggs = _collect_canonical_aggregates(rows_by_lower, ordered_rows)
        ranked_candidates.append(
            {
                "candidate": label,
                "suites": suite_rows,
                "aggregates": aggs,
            }
        )
    ranked_candidates.sort(
        key=lambda item: float(item["aggregates"]["mean_all"]["e2e_score"]),
        reverse=True,
    )
    return {
        "kind": "sweep",
        "mode": primary_mode,
        "modes": [str(m) for m in modes],
        "suite_order": list(ranked_by_suite.keys()),
        "suites": {
            name: {
                "n_candidates": len(reps),
                "reused_existing": name in reused_set,
                "output_path": output_paths.get(name, "") if output_paths else "",
            }
            for name, reps in ranked_by_suite.items()
        },
        "candidates": ranked_candidates,
    }


def _format_agg_row(label: str, agg: dict[str, Any]) -> str:
    """Format one single-eval aggregate row for Markdown summary display."""
    guard = f"{agg['guardrails_pass_count']}/{agg['n_suites']}"
    return (
        f"| **{label}** | {agg['n_songs']} | {agg['n_charts']} "
        f"| {agg['e2e_score']:.4f} | {agg['ev_f1_20ms']:.4f} "
        f"| {agg['matched_note_kind_acc']:.4f} | {agg['matched_k4_arrow_acc']:.4f} "
        f"| {agg['arrow_dist_match']:.4f} | {agg['style_match']:.4f} "
        f"| {agg['n_violations']} | {guard} |"
    )


def format_multi_suite_table(summary: dict[str, Any]) -> str:
    """Render single-eval cross-suite summary dict as a Markdown table."""
    lines = [
        f"Multi-Suite E2E Summary [{summary['mode']}]:",
        "| Suite | Songs | Charts | E2E | evF1@20 | KindAcc | K4Acc | ArrowJSD | Style | Viol | Guard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in summary["suite_order"]:
        row = summary["suites"][name]
        guard = "PASS" if row["guardrails_pass"] else "FAIL"
        tag = f"{name} (cached)" if row.get("reused_existing") else name
        lines.append(
            f"| {tag} | {row['n_songs']} | {row['n_charts']} "
            f"| {row['e2e_score']:.4f} | {row['ev_f1_20ms']:.4f} "
            f"| {row['matched_note_kind_acc']:.4f} | {row['matched_k4_arrow_acc']:.4f} "
            f"| {row['arrow_dist_match']:.4f} | {row['style_match']:.4f} "
            f"| {row['n_violations']} | {guard} |"
        )
    aggs = summary["aggregates"]
    lines.append(_format_agg_row("Mean (all)", aggs["mean_all"]))
    if "canon_4" in aggs:
        lines.append(_format_agg_row("4-Canon", aggs["canon_4"]))
    if "suite_5" in aggs:
        lines.append(_format_agg_row("5-Suite", aggs["suite_5"]))
    return "\n".join(lines)


def format_multi_suite_sweep_table(summary: dict[str, Any]) -> str:
    """Render ranked multi-suite sweep summary dict as a Markdown table."""
    lines = [
        f"Multi-Suite Sweep Summary [{summary['mode']}] ({len(summary['suite_order'])} suites):",
        "| Rank | Candidate | Mean E2E | evF1@20 | KindAcc | K4Acc | Viol | Guard |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, item in enumerate(summary["candidates"], start=1):
        agg = item["aggregates"]["mean_all"]
        guard = f"{agg['guardrails_pass_count']}/{agg['n_suites']}"
        lines.append(
            f"| {rank} | {item['candidate']} | {agg['e2e_score']:.4f} "
            f"| {agg['ev_f1_20ms']:.4f} | {agg['matched_note_kind_acc']:.4f} "
            f"| {agg['matched_k4_arrow_acc']:.4f} | {agg['n_violations']} | {guard} |"
        )
    return "\n".join(lines)
