"""Single-process multi-suite E2E evaluation orchestration and summary reporting."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import pathlib
import re
from typing import Any

__all__ = [
    "CANONICAL_4_SUITES",
    "CANONICAL_5_SUITES",
    "SuiteSpec",
    "build_multi_suite_summary",
    "build_multi_suite_sweep_summary",
    "format_multi_suite_sweep_table",
    "format_multi_suite_table",
    "load_existing_suite_report",
    "load_existing_sweep_reports",
    "parse_suite_specs",
    "run_multi_suite_eval",
    "suite_report_path",
]

CANONICAL_4_SUITES: tuple[str, ...] = ("fraxtil", "f2", "b1", "b2")
CANONICAL_5_SUITES: tuple[str, ...] = ("fraxtil", "f2", "b1", "b2", "b3")

_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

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


@dataclasses.dataclass(frozen=True)
class SuiteSpec:
    """Named evaluation suite mapped to one or more training index manifests.

    Attributes:
        name: Safe suite identifier used for output filenames and summary rows.
        training_index_paths: Non-empty tuple of manifest paths for this suite.
    """

    name: str
    training_index_paths: tuple[str, ...]


def parse_suite_specs(raw_specs: collections.abc.Sequence[str]) -> list[SuiteSpec]:
    """Parse ``NAME=PATH[,PATH2...]`` tokens into validated :class:`SuiteSpec` items.

    Args:
        raw_specs: Sequence of ``NAME=PATH[,PATH2...]`` CLI tokens.

    Returns:
        Ordered list of validated :class:`SuiteSpec` entries.

    Raises:
        ValueError: If ``raw_specs`` is empty, malformed, contains invalid/duplicate
            suite names, or omits manifest paths.
    """
    if not raw_specs:
        raise ValueError("--suite_specs requires at least one NAME=PATH entry.")
    specs: list[SuiteSpec] = []
    seen_lower: set[str] = set()
    for raw in raw_specs:
        token = str(raw).strip()
        if "=" not in token:
            raise ValueError(
                f"Invalid --suite_specs entry {raw!r}; expected NAME=PATH[,PATH2...]."
            )
        name_raw, paths_raw = token.split("=", 1)
        name = name_raw.strip()
        if not _SUITE_NAME_RE.match(name):
            raise ValueError(
                f"Invalid suite name {name!r}; must match {_SUITE_NAME_RE.pattern}."
            )
        lowered = name.lower()
        if lowered in seen_lower:
            raise ValueError(f"Duplicate suite name in --suite_specs: {name!r}.")
        paths = tuple(p.strip() for p in paths_raw.split(",") if p.strip())
        if not paths:
            raise ValueError(
                f"Suite {name!r} in --suite_specs has no manifest paths after '='."
            )
        seen_lower.add(lowered)
        specs.append(SuiteSpec(name=name, training_index_paths=paths))
    return specs


def suite_report_path(
    output_dir: pathlib.Path,
    suite_name: str,
    *,
    is_sweep: bool,
) -> pathlib.Path:
    """Return canonical per-suite JSON report path inside ``output_dir``."""
    if is_sweep:
        return output_dir / suite_name / "sweep_ranked.json"
    return output_dir / f"{suite_name}.json"


def _has_valid_modes(
    payload: Any,
    modes: collections.abc.Sequence[str],
) -> bool:
    """Return True iff ``payload`` is a report dict containing numeric ``e2e_score`` for ``modes``."""
    if not isinstance(payload, dict):
        return False
    mode_map = payload.get("modes")
    if not isinstance(mode_map, dict):
        return False
    for mode in modes:
        entry = mode_map.get(mode)
        if not isinstance(entry, dict) or not isinstance(
            entry.get("e2e_score"), (int, float)
        ):
            return False
    return True


def load_existing_suite_report(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
) -> dict[str, Any] | None:
    """Load an existing single-eval suite JSON report if present and valid.

    Args:
        path: Expected per-suite JSON file path.
        modes: Required evaluation mode names.

    Returns:
        Parsed report dict if valid, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if _has_valid_modes(payload, modes) else None


def load_existing_sweep_reports(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
    expected_count: int,
) -> list[dict[str, Any]] | None:
    """Load an existing ranked sweep JSON report if present and complete.

    Args:
        path: Expected per-suite ``sweep_ranked.json`` path.
        modes: Required evaluation mode names.
        expected_count: Expected number of sweep candidate reports.

    Returns:
        List of candidate report dicts if complete and valid, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != int(expected_count):
        return None
    if not all(_has_valid_modes(rep, modes) for rep in candidates):
        return None
    return candidates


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


def _strip_suite_prefix(run_name: str, suite_name: str) -> str:
    """Strip leading ``f'{suite_name}_'`` prefix from a per-suite sweep run name."""
    prefix = f"{suite_name}_"
    return run_name[len(prefix) :] if run_name.startswith(prefix) else run_name


def build_multi_suite_sweep_summary(
    ranked_by_suite: collections.abc.Mapping[str, list[dict[str, Any]]],
    *,
    modes: collections.abc.Sequence[str],
    reused_suites: collections.abc.Collection[str] = (),
    output_paths: collections.abc.Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate and rank multi-suite decoding sweep candidates by cross-suite mean.

    Args:
        ranked_by_suite: Ordered mapping ``suite_name -> ranked candidate reports``.
        modes: Evaluated mode sequence (primary mode is ``modes[0]``).
        reused_suites: Suite names satisfied from existing disk outputs.
        output_paths: Optional mapping ``suite_name -> sweep_ranked_json_path``.

    Returns:
        Structured multi-suite sweep summary with candidates ranked descending.
    """
    primary_mode = str(modes[0])
    reused_set = set(reused_suites)
    by_candidate: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_name, cand_reports in ranked_by_suite.items():
        for rep in cand_reports:
            label = _strip_suite_prefix(str(rep.get("run_name", "")), suite_name)
            by_candidate.setdefault(label, {})[suite_name] = _extract_mode_metrics(
                rep, primary_mode
            )
    ranked_candidates: list[dict[str, Any]] = []
    for label, suite_rows in by_candidate.items():
        rows_by_lower = {k.lower(): v for k, v in suite_rows.items()}
        ordered_rows = [suite_rows[s] for s in ranked_by_suite if s in suite_rows]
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


def run_multi_suite_eval(
    suite_specs: collections.abc.Sequence[SuiteSpec],
    *,
    output_dir: pathlib.Path,
    modes: collections.abc.Sequence[str],
    skip_existing_outputs: bool,
    is_sweep: bool,
    expected_sweep_count: int = 0,
    eval_suite_fn: collections.abc.Callable[[SuiteSpec, pathlib.Path], Any],
) -> dict[str, Any]:
    """Run or reuse all ``suite_specs`` in one process and write ``multi_suite_summary.json``.

    Args:
        suite_specs: Validated suites to evaluate sequentially.
        output_dir: Directory storing per-suite reports and ``multi_suite_summary.json``.
        modes: Requested evaluation mode names.
        skip_existing_outputs: Reuse valid existing per-suite reports when True.
        is_sweep: Whether ``eval_suite_fn`` runs a decoding sweep per suite.
        expected_sweep_count: Expected sweep candidate count when ``is_sweep`` is True.
        eval_suite_fn: Callback ``(suite_spec, report_path)`` returning either a single
            report dict or a ranked list of sweep candidate reports.

    Returns:
        Cross-suite summary dict persisted to ``output_dir / "multi_suite_summary.json"``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    reused_suites: set[str] = set()
    output_paths: dict[str, str] = {}
    if is_sweep:
        ranked_by_suite: dict[str, list[dict[str, Any]]] = {}
        for suite in suite_specs:
            rep_path = suite_report_path(output_dir, suite.name, is_sweep=True)
            output_paths[suite.name] = str(rep_path)
            existing = (
                load_existing_sweep_reports(
                    rep_path,
                    modes=modes,
                    expected_count=expected_sweep_count,
                )
                if skip_existing_outputs
                else None
            )
            if existing is not None:
                print(
                    f"[multi-suite] Skipping {suite.name!r} "
                    f"(reusing existing {rep_path})",
                    flush=True,
                )
                reused_suites.add(suite.name)
                ranked_by_suite[suite.name] = existing
                continue
            print(
                f"[multi-suite] Evaluating sweep suite {suite.name!r} -> {rep_path}",
                flush=True,
            )
            ranked_by_suite[suite.name] = eval_suite_fn(suite, rep_path)
        summary = build_multi_suite_sweep_summary(
            ranked_by_suite,
            modes=modes,
            reused_suites=reused_suites,
            output_paths=output_paths,
        )
        print(format_multi_suite_sweep_table(summary), flush=True)
    else:
        reports_by_suite: dict[str, dict[str, Any]] = {}
        for suite in suite_specs:
            rep_path = suite_report_path(output_dir, suite.name, is_sweep=False)
            output_paths[suite.name] = str(rep_path)
            existing_rep = (
                load_existing_suite_report(rep_path, modes=modes)
                if skip_existing_outputs
                else None
            )
            if existing_rep is not None:
                print(
                    f"[multi-suite] Skipping {suite.name!r} "
                    f"(reusing existing {rep_path})",
                    flush=True,
                )
                reused_suites.add(suite.name)
                reports_by_suite[suite.name] = existing_rep
                continue
            print(
                f"[multi-suite] Evaluating suite {suite.name!r} -> {rep_path}",
                flush=True,
            )
            reports_by_suite[suite.name] = eval_suite_fn(suite, rep_path)
        summary = build_multi_suite_summary(
            reports_by_suite,
            modes=modes,
            reused_suites=reused_suites,
            output_paths=output_paths,
        )
        print(format_multi_suite_table(summary), flush=True)

    summary_path = output_dir / "multi_suite_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
