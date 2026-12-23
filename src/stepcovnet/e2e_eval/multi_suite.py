"""Single-process multi-suite E2E evaluation orchestration and summary reporting."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import tempfile
from typing import Any

from stepcovnet.e2e_eval import types

__all__ = [
    "CANONICAL_4_SUITES",
    "CANONICAL_5_SUITES",
    "SuiteSpec",
    "atomic_write_json",
    "build_multi_suite_summary",
    "build_multi_suite_sweep_summary",
    "compute_suite_run_signature",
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

_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_RESERVED_SUITE_NAMES: frozenset[str] = frozenset({"multi_suite_summary"})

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


def atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    """Atomically write JSON ``payload`` to ``path`` via sibling temp file replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            tmp_file.write(json.dumps(payload, indent=2) + "\n")
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _path_stat_tag(raw_path: str | None) -> str:
    """Return normalized path plus ``mtime_ns:size`` stat tag when file exists."""
    if not raw_path:
        return ""
    path = pathlib.Path(raw_path)
    if path.is_file():
        st = path.stat()
        return f"{path.resolve(strict=False).as_posix()}@{st.st_mtime_ns}:{st.st_size}"
    return path.as_posix()


def compute_suite_run_signature(
    *,
    suite: SuiteSpec,
    split: str,
    exclude_normalized_ids: collections.abc.Collection[str],
    exclude_bundles: collections.abc.Collection[str],
    exclude_difficulties: collections.abc.Collection[str],
    max_songs: int,
    difficulties: collections.abc.Sequence[str] | None,
    modes: collections.abc.Sequence[str],
    seeds: collections.abc.Sequence[int] | None,
    check_silence_fp: bool,
    onset_paths: collections.abc.Sequence[str],
    onset_weights: collections.abc.Sequence[float] | None,
    onset_hold_weights: collections.abc.Sequence[float] | None,
    onset_jump_weights: collections.abc.Sequence[float] | None,
    onset_intro_weights: collections.abc.Sequence[float] | None,
    arrow_paths: collections.abc.Sequence[str],
    arrow_weights: collections.abc.Sequence[float] | None,
    arrow_blend_mode: str,
    arrow_meta_stacker_path: str | None,
    selection_weight_int8: bool,
    decoding: types.E2eDecodingConfig,
    sweep_cfgs: collections.abc.Sequence[types.E2eDecodingConfig] | None,
    run_name: str,
) -> str:
    """Build a deterministic SHA-256 signature validating ``--skip_existing_outputs`` reuse.

    Args:
        suite: Target :class:`SuiteSpec`.
        split: Manifest split name.
        exclude_normalized_ids: Excluded normalized song IDs.
        exclude_bundles: Excluded bundle names.
        exclude_difficulties: Excluded difficulty names.
        max_songs: Deterministic song cap (0 = all).
        difficulties: Optional selected difficulties filter.
        modes: Requested evaluation modes.
        seeds: Optional explicit seed list.
        check_silence_fp: Whether Stage-1 silence grounding check is enabled.
        onset_paths: Resolved Stage-1 checkpoint paths.
        onset_weights: Optional Stage-1 ensemble weights.
        onset_hold_weights: Optional Stage-1 hold-head weights.
        onset_jump_weights: Optional Stage-1 jump-head weights.
        onset_intro_weights: Optional Stage-1 intro-region weights.
        arrow_paths: Resolved Stage-2 checkpoint paths.
        arrow_weights: Optional Stage-2 ensemble weights.
        arrow_blend_mode: Stage-2 ensemble blend mode.
        arrow_meta_stacker_path: Optional Stage-2 meta-stacker checkpoint path.
        selection_weight_int8: Whether Stage-2 INT8 weight packing is enabled.
        decoding: Base Stage-1/Stage-2 decoding config.
        sweep_cfgs: Optional ordered sweep configs when ``--sweep_config`` is active.
        run_name: Effective per-suite run name or sweep prefix.

    Returns:
        32-character hexadecimal SHA-256 run signature.
    """
    payload = {
        "schema_version": types.SCHEMA_VERSION,
        "suite_name": suite.name,
        "training_index_paths": [_path_stat_tag(p) for p in suite.training_index_paths],
        "split": str(split),
        "exclude_normalized_ids": sorted(str(x) for x in exclude_normalized_ids),
        "exclude_bundles": sorted(str(x) for x in exclude_bundles),
        "exclude_difficulties": sorted(str(x) for x in exclude_difficulties),
        "max_songs": int(max_songs),
        "difficulties": (
            [str(d) for d in difficulties] if difficulties is not None else None
        ),
        "modes": [str(m) for m in modes],
        "seeds": (
            [int(s) for s in seeds] if seeds is not None else [int(decoding.seed)]
        ),
        "check_silence_fp": bool(check_silence_fp),
        "onset_paths": [_path_stat_tag(p) for p in onset_paths],
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else None,
        "onset_hold_weights": (
            [float(w) for w in onset_hold_weights] if onset_hold_weights else None
        ),
        "onset_jump_weights": (
            [float(w) for w in onset_jump_weights] if onset_jump_weights else None
        ),
        "onset_intro_weights": (
            [float(w) for w in onset_intro_weights] if onset_intro_weights else None
        ),
        "arrow_paths": [_path_stat_tag(p) for p in arrow_paths],
        "arrow_weights": [float(w) for w in arrow_weights] if arrow_weights else None,
        "arrow_blend_mode": str(arrow_blend_mode),
        "arrow_meta_stacker_path": _path_stat_tag(arrow_meta_stacker_path),
        "selection_weight_int8": bool(selection_weight_int8),
        "decoding": (
            [
                {
                    **dataclasses.asdict(c),
                    "selection_kind_planner_path": _path_stat_tag(
                        c.selection_kind_planner_path
                    ),
                }
                for c in sweep_cfgs
            ]
            if sweep_cfgs is not None
            else {
                **dataclasses.asdict(decoding),
                "selection_kind_planner_path": _path_stat_tag(
                    decoding.selection_kind_planner_path
                ),
            }
        ),
        "run_name": str(run_name),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def parse_suite_specs(raw_specs: collections.abc.Sequence[str]) -> list[SuiteSpec]:
    """Parse ``NAME=PATH[,PATH2...]`` tokens into validated :class:`SuiteSpec` items.

    Args:
        raw_specs: Sequence of ``NAME=PATH[,PATH2...]`` CLI tokens.

    Returns:
        Ordered list of validated :class:`SuiteSpec` entries.

    Raises:
        ValueError: If ``raw_specs`` is empty, malformed, contains invalid/reserved/
            duplicate suite names, or omits manifest paths.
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
        if lowered in _RESERVED_SUITE_NAMES:
            raise ValueError(f"Reserved suite name in --suite_specs: {name!r}.")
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
    """Return True iff ``payload`` is a report dict with finite numeric ``e2e_score``."""
    if not isinstance(payload, dict):
        return False
    mode_map = payload.get("modes")
    if not isinstance(mode_map, dict):
        return False
    for mode in modes:
        entry = mode_map.get(mode)
        if not isinstance(entry, dict):
            return False
        score = entry.get("e2e_score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            return False
    return True


def load_existing_suite_report(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
    expected_signature: str = "",
) -> dict[str, Any] | None:
    """Load an existing single-eval suite JSON report if valid and matching signature.

    Args:
        path: Expected per-suite JSON file path.
        modes: Required evaluation mode names.
        expected_signature: Optional run signature required to match
            ``payload["metadata"]["multi_suite_signature"]``.

    Returns:
        Parsed report dict if valid and matching, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _has_valid_modes(payload, modes):
        return None
    if expected_signature:
        meta = payload.get("metadata")
        stored_sig = (
            str(meta.get("multi_suite_signature", "")) if isinstance(meta, dict) else ""
        )
        if stored_sig != expected_signature:
            return None
    return payload


def load_existing_sweep_reports(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
    expected_count: int,
    expected_signature: str = "",
) -> list[dict[str, Any]] | None:
    """Load an existing ranked sweep JSON report if complete and matching signature.

    Args:
        path: Expected per-suite ``sweep_ranked.json`` path.
        modes: Required evaluation mode names.
        expected_count: Expected number of sweep candidate reports.
        expected_signature: Optional run signature required to match
            ``payload["multi_suite_signature"]``.

    Returns:
        List of candidate report dicts if complete and matching, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        expected_signature
        and str(payload.get("multi_suite_signature", "")) != expected_signature
    ):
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


def run_multi_suite_eval(
    suite_specs: collections.abc.Sequence[SuiteSpec],
    *,
    output_dir: pathlib.Path,
    modes: collections.abc.Sequence[str],
    skip_existing_outputs: bool,
    is_sweep: bool,
    expected_sweep_count: int = 0,
    expected_signature_fn: collections.abc.Callable[[SuiteSpec], str] | None = None,
    eval_suite_fn: collections.abc.Callable[[SuiteSpec, pathlib.Path, str], Any],
) -> dict[str, Any]:
    """Run or reuse all ``suite_specs`` in one process and write ``multi_suite_summary.json``.

    Args:
        suite_specs: Validated suites to evaluate sequentially.
        output_dir: Directory storing per-suite reports and ``multi_suite_summary.json``.
        modes: Requested evaluation mode names.
        skip_existing_outputs: Reuse valid signature-matched per-suite reports when True.
        is_sweep: Whether ``eval_suite_fn`` runs a decoding sweep per suite.
        expected_sweep_count: Expected sweep candidate count when ``is_sweep`` is True.
        expected_signature_fn: Optional callable ``(suite_spec) -> signature`` used to
            validate existing reports before reusing them.
        eval_suite_fn: Callback ``(suite_spec, report_path, run_signature)`` returning
            either a single report dict or a ranked list of sweep candidate reports.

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
            sig = (
                expected_signature_fn(suite)
                if expected_signature_fn is not None
                else ""
            )
            existing = (
                load_existing_sweep_reports(
                    rep_path,
                    modes=modes,
                    expected_count=expected_sweep_count,
                    expected_signature=sig,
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
            if skip_existing_outputs and rep_path.is_file():
                print(
                    f"[multi-suite] Existing {rep_path} is stale/mismatched; "
                    f"re-evaluating sweep suite {suite.name!r}",
                    flush=True,
                )
            else:
                print(
                    f"[multi-suite] Evaluating sweep suite {suite.name!r} -> {rep_path}",
                    flush=True,
                )
            ranked_by_suite[suite.name] = eval_suite_fn(suite, rep_path, sig)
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
            sig = (
                expected_signature_fn(suite)
                if expected_signature_fn is not None
                else ""
            )
            existing_rep = (
                load_existing_suite_report(
                    rep_path,
                    modes=modes,
                    expected_signature=sig,
                )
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
            if skip_existing_outputs and rep_path.is_file():
                print(
                    f"[multi-suite] Existing {rep_path} is stale/mismatched; "
                    f"re-evaluating suite {suite.name!r}",
                    flush=True,
                )
            else:
                print(
                    f"[multi-suite] Evaluating suite {suite.name!r} -> {rep_path}",
                    flush=True,
                )
            reports_by_suite[suite.name] = eval_suite_fn(suite, rep_path, sig)
        summary = build_multi_suite_summary(
            reports_by_suite,
            modes=modes,
            reused_suites=reused_suites,
            output_paths=output_paths,
        )
        print(format_multi_suite_table(summary), flush=True)

    atomic_write_json(output_dir / "multi_suite_summary.json", summary)
    return summary
