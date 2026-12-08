#!/usr/bin/env python3
"""Multi-objective ratchet, stale-axis ledger, and Pareto non-regression diff.

Scans live disk truth across AllPAD vs. Blind OOD E2E evaluations, Colab/local
``train.log`` performance audits (via :mod:`tools.audit_train_log_perf`), and
optional swarm token-burn reports (:mod:`tools.audit_swarm_burn`), computing:

- Per-metric **Baseline -> Best-Ever (High-Water Mark) -> Latest** progression,
- Auto-ratchet targets toward hardware/E2E roofline ceilings,
- ``[STALE-AXIS]`` alarms when an axis below target stalls for ``>= N`` runs,
- Pareto non-regression diffs (``STRICT_KEEP``, ``TRADEOFF``, ``REGRESSION``),
- Compact Markdown (including 5-lever Loop Health) and JSON reports.
"""

from __future__ import annotations

import argparse
import collections.abc
import datetime
import json
import pathlib
from typing import Any

from stepcovnet import e2e_eval
from tools import (
    audit_train_log_perf,
    campaign_ratchet_io,
    campaign_ratchet_report,
    common,
)

DEFAULT_COLAB_ROOTS = campaign_ratchet_io.DEFAULT_COLAB_ROOTS
DEFAULT_E2E_ROOTS = campaign_ratchet_io.DEFAULT_E2E_ROOTS
DEFAULT_NOISE_TOL = campaign_ratchet_io.DEFAULT_NOISE_TOL
DEFAULT_STALE_WINDOW = campaign_ratchet_io.DEFAULT_STALE_WINDOW
E2E_DECODE_FLOOR_S = campaign_ratchet_io.E2E_DECODE_FLOOR_S
E2eRunRecord = campaign_ratchet_io.E2eRunRecord
REPO = campaign_ratchet_io.REPO
RatchetAxisSummary = campaign_ratchet_io.RatchetAxisSummary
TrainPerfRecord = campaign_ratchet_io.TrainPerfRecord
format_markdown_report = campaign_ratchet_report.format_markdown_report
load_e2e_run_record = campaign_ratchet_io.load_e2e_run_record
scan_e2e_runs = campaign_ratchet_io.scan_e2e_runs
scan_train_logs = campaign_ratchet_io.scan_train_logs

__all__ = [
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "PARETO_NUMERIC_SPECS",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "build_campaign_ledger",
    "compare_e2e_pareto",
    "compute_axis_summary",
    "format_markdown_report",
    "load_e2e_run_record",
    "main",
    "scan_e2e_runs",
    "scan_train_logs",
]

PARETO_NUMERIC_SPECS: tuple[tuple[str, str], ...] = (
    ("e2e_score", "max"),
    ("ev_f1_20ms", "max"),
    ("matched_note_kind_acc", "max"),
    ("matched_k4_arrow_acc", "max"),
    ("matched_hold_f1", "max"),
    ("density_cal", "max"),
    ("sec_per_chart_decode", "min"),
)

_E2E_AXIS_SPECS: tuple[tuple[str, str, str, str, float, str | None], ...] = (
    ("e2e_score", "E2E Score", "max", "", 1.0, None),
    ("ev_f1_20ms", "Event F1@20ms", "max", "", 1.0, None),
    ("matched_note_kind_acc", "Note Kind Acc", "max", "", 1.0, None),
    ("matched_k4_arrow_acc", "K4 Arrow Acc", "max", "", 1.0, None),
    ("matched_hold_f1", "Matched Hold F1", "max", "", 1.0, None),
    ("density_cal", "Density Cal", "max", "", 1.0, None),
    (
        "sec_per_chart_decode",
        "Decode s/chart",
        "min",
        "s/ch",
        E2E_DECODE_FLOOR_S,
        "latency",
    ),
)


def compute_axis_summary(
    series: collections.abc.Sequence[tuple[str, float]],
    *,
    axis: str,
    cohort: str,
    label: str,
    direction: str,
    unit: str,
    roofline_floor: float | None,
    ratchet_kind: str | None,
    stale_window: int = DEFAULT_STALE_WINDOW,
    improvement_tol: float = DEFAULT_NOISE_TOL,
    ceiling_info: dict[str, str] | None = None,
) -> RatchetAxisSummary | None:
    """Compute Baseline -> Best-Ever -> Latest, ratchet target, and staleness.

    Args:
        series: Chronologically ordered ``(run_name, value)`` pairs.
        axis: Machine-readable metric name.
        cohort: Cohort tag (e.g. ``"allpad"``, ``"ood"``, ``"train_gpu"``).
        label: Display name for Markdown tables.
        direction: ``"max"`` when higher is better, ``"min"`` when lower is better.
        unit: Display unit string.
        roofline_floor: Physical floor/ceiling for target checks, if any.
        ratchet_kind: ``"latency"``, ``"gpu_util"``, or ``None`` for direct floor.
        stale_window: Minimum runs since improvement before flagging stale.
        improvement_tol: Minimum delta required to count as an improvement.
        ceiling_info: Optional logged physical wall & break lever suppressing stale.

    Returns:
        Populated :class:`RatchetAxisSummary`, or ``None`` if ``series`` is empty.
    """
    if not series:
        return None

    baseline = float(series[0][1])
    sig_best = baseline
    sig_best_idx = 0
    best_ever = baseline
    best_run = series[0][0]

    for idx, (run_name, raw_val) in enumerate(series):
        val = float(raw_val)
        if direction == "max":
            if val > best_ever:
                best_ever = val
                best_run = run_name
            if idx > 0 and val > sig_best + float(improvement_tol):
                sig_best = val
                sig_best_idx = idx
        else:
            if val < best_ever:
                best_ever = val
                best_run = run_name
            if idx > 0 and val < sig_best - float(improvement_tol):
                sig_best = val
                sig_best_idx = idx

    latest_run, latest_raw = series[-1]
    latest = float(latest_raw)
    runs_since_improvement = (len(series) - 1) - sig_best_idx

    ratchet_target: float | None = roofline_floor
    if ratchet_kind == "latency" and roofline_floor is not None:
        ratchet_target = round(
            max(
                float(roofline_floor),
                audit_train_log_perf.RATCHET_SPEEDUP_FACTOR * best_ever,
            ),
            4,
        )
        at_target = latest <= ratchet_target + float(improvement_tol)
    elif ratchet_kind == "gpu_util":
        ratchet_target = round(
            min(
                audit_train_log_perf.GPU_UTIL_CEILING_PCT,
                max(
                    audit_train_log_perf.GPU_UTIL_FLOOR_PCT,
                    best_ever + audit_train_log_perf.GPU_UTIL_STEP_PCT,
                ),
            ),
            2,
        )
        at_target = latest >= audit_train_log_perf.GPU_UTIL_CEILING_PCT - float(
            improvement_tol
        )
    elif roofline_floor is not None:
        if direction == "max":
            at_target = latest >= float(roofline_floor) - float(improvement_tol)
        else:
            at_target = latest <= float(roofline_floor) + float(improvement_tol)
    else:
        at_target = True

    stale_alarm = (
        (ceiling_info is None)
        and (not at_target)
        and (runs_since_improvement >= int(stale_window))
    )
    escalation_tag: str | None = None
    if stale_alarm:
        if runs_since_improvement >= 4:
            escalation_tag = "[ESCALATE: LITERATURE-OR-CEILING]"
        elif runs_since_improvement >= 2:
            escalation_tag = "[ESCALATE: TIER-B/C]"
    return RatchetAxisSummary(
        axis=axis,
        cohort=cohort,
        label=label,
        direction=direction,
        unit=unit,
        n_runs=len(series),
        baseline=baseline,
        best_ever=best_ever,
        best_run=best_run,
        latest=latest,
        latest_run=latest_run,
        ratchet_target=ratchet_target,
        roofline_floor=roofline_floor,
        at_target=at_target,
        runs_since_improvement=runs_since_improvement,
        stale_alarm=stale_alarm,
        escalation_tag=escalation_tag,
        ceiling_info=ceiling_info,
    )


def compare_e2e_pareto(
    before_path: str | pathlib.Path,
    after_path: str | pathlib.Path,
    *,
    mode: str = "e2e",
    noise_tol: float = DEFAULT_NOISE_TOL,
) -> dict[str, Any]:
    """Compare two E2E reports for strict Pareto non-regression.

    Verdict is ``REGRESSION`` when ``guardrails_pass`` is False on ``after`` or
    any metric regresses with zero improvements; ``TRADEOFF`` when both
    improvements and regressions occur; and ``STRICT_KEEP`` when zero axes
    regress and guardrails pass.

    Args:
        before_path: Baseline ``eval_e2e.json`` path.
        after_path: Candidate ``eval_e2e.json`` path.
        mode: Evaluation mode key to compare (default ``"e2e"``).
        noise_tol: Absolute tie tolerance (default ``0.001`` = 10 bps).

    Returns:
        Structured Pareto comparison dictionary with ``verdict`` and per-axis
        deltas.

    Raises:
        ValueError: If either report cannot be loaded for ``mode``.
    """
    before = load_e2e_run_record(before_path, mode=mode)
    after = load_e2e_run_record(after_path, mode=mode)
    if before is None or after is None:
        raise ValueError(f"Failed to load E2E mode {mode!r} from comparison reports.")

    improved_axes: list[str] = []
    regressed_axes: list[str] = []
    tie_axes: list[str] = []
    metric_rows: list[dict[str, Any]] = []

    for metric, direction in PARETO_NUMERIC_SPECS:
        b_val = getattr(before, metric)
        a_val = getattr(after, metric)
        if b_val is None or a_val is None:
            metric_rows.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "before": b_val,
                    "after": a_val,
                    "delta": None,
                    "status": "na",
                }
            )
            continue
        delta = float(a_val) - float(b_val)
        if direction == "max":
            status = (
                "improved"
                if delta > float(noise_tol)
                else ("regressed" if delta < -float(noise_tol) else "tie")
            )
        else:
            status = (
                "improved"
                if delta < -float(noise_tol)
                else ("regressed" if delta > float(noise_tol) else "tie")
            )

        if status == "improved":
            improved_axes.append(metric)
        elif status == "regressed":
            regressed_axes.append(metric)
        else:
            tie_axes.append(metric)

        metric_rows.append(
            {
                "metric": metric,
                "direction": direction,
                "before": float(b_val),
                "after": float(a_val),
                "delta": delta,
                "status": status,
            }
        )

    guardrail_override = not after.guardrails_pass
    if after.guardrails_pass and not before.guardrails_pass:
        guard_status = "improved"
        improved_axes.append("guardrails_pass")
    elif not after.guardrails_pass:
        guard_status = "regressed"
        regressed_axes.append("guardrails_pass")
    else:
        guard_status = "tie"
        tie_axes.append("guardrails_pass")

    metric_rows.append(
        {
            "metric": "guardrails_pass",
            "direction": "bool",
            "before": before.guardrails_pass,
            "after": after.guardrails_pass,
            "delta": None,
            "status": guard_status,
        }
    )

    if guardrail_override:
        verdict = "REGRESSION"
    elif regressed_axes and improved_axes:
        verdict = "TRADEOFF"
    elif regressed_axes:
        verdict = "REGRESSION"
    else:
        verdict = "STRICT_KEEP"

    return {
        "verdict": verdict,
        "before_run": before.run_name,
        "after_run": after.run_name,
        "noise_tol": float(noise_tol),
        "guardrail_override": guardrail_override,
        "improved_axes": improved_axes,
        "regressed_axes": regressed_axes,
        "tie_axes": tie_axes,
        "metrics": metric_rows,
    }


def _build_e2e_axes(
    runs: collections.abc.Sequence[E2eRunRecord],
    *,
    cohort: str,
    stale_window: int,
    noise_tol: float,
    ceilings: collections.abc.Mapping[str, dict[str, str]] | None = None,
) -> list[RatchetAxisSummary]:
    """Build all E2E metric axes for one cohort (``allpad`` or ``ood``)."""
    axes: list[RatchetAxisSummary] = []
    registry = ceilings or {}
    for attr, label, direction, unit, floor, ratchet_kind in _E2E_AXIS_SPECS:
        axis_name = f"{cohort}_{attr}" if cohort == "ood" else attr
        series: list[tuple[str, float]] = []
        for run in runs:
            val = getattr(run, attr)
            if val is not None:
                series.append((run.run_name, float(val)))
        summary = compute_axis_summary(
            series,
            axis=axis_name,
            cohort=cohort,
            label=f"{'OOD ' if cohort == 'ood' else 'ID '}{label}",
            direction=direction,
            unit=unit,
            roofline_floor=floor,
            ratchet_kind=ratchet_kind,
            stale_window=stale_window,
            improvement_tol=float(noise_tol),
            ceiling_info=registry.get(axis_name),
        )
        if summary is not None:
            axes.append(summary)
    return axes


def _build_train_axes(
    train_runs: collections.abc.Sequence[TrainPerfRecord],
    *,
    stale_window: int,
    ceilings: collections.abc.Mapping[str, dict[str, str]] | None = None,
) -> list[RatchetAxisSummary]:
    """Build GPU/TPU steady-state step-time and utilization axes."""
    axes: list[RatchetAxisSummary] = []
    registry = ceilings or {}
    gpu_runs = [r for r in train_runs if r.accelerator == "gpu"]
    tpu_runs = [r for r in train_runs if r.accelerator == "tpu"]
    util_runs = [r for r in gpu_runs if r.gpu_util_pct is not None]

    for cohort, label, subset, floor in (
        (
            "train_gpu",
            "Train GPU s/ep",
            gpu_runs,
            audit_train_log_perf.GPU_ROOFLINE_FLOOR_S,
        ),
        (
            "train_tpu",
            "Train TPU s/ep",
            tpu_runs,
            audit_train_log_perf.TPU_ROOFLINE_FLOOR_S,
        ),
    ):
        axis_name = f"{cohort}_steady_s_ep"
        summary = compute_axis_summary(
            [(r.run_name, r.steady_s_ep) for r in subset],
            axis=axis_name,
            cohort=cohort,
            label=label,
            direction="min",
            unit="s",
            roofline_floor=floor,
            ratchet_kind="latency",
            stale_window=stale_window,
            improvement_tol=0.1,
            ceiling_info=registry.get(axis_name),
        )
        if summary is not None:
            axes.append(summary)

    util_summary = compute_axis_summary(
        [
            (r.run_name, float(r.gpu_util_pct))
            for r in util_runs
            if r.gpu_util_pct is not None
        ],
        axis="gpu_util_pct",
        cohort="train_gpu",
        label="GPU Util",
        direction="max",
        unit="%",
        roofline_floor=audit_train_log_perf.GPU_UTIL_CEILING_PCT,
        ratchet_kind="gpu_util",
        stale_window=stale_window,
        improvement_tol=0.5,
        ceiling_info=registry.get("gpu_util_pct"),
    )
    if util_summary is not None:
        axes.append(util_summary)
    return axes


def build_campaign_ledger(
    *,
    e2e_roots: collections.abc.Sequence[str | pathlib.Path] = DEFAULT_E2E_ROOTS,
    colab_roots: collections.abc.Sequence[str | pathlib.Path] = DEFAULT_COLAB_ROOTS,
    burn_json: str | pathlib.Path = "",
    ceilings_json: str | pathlib.Path = "",
    stale_window: int = DEFAULT_STALE_WINDOW,
    noise_tol: float = DEFAULT_NOISE_TOL,
    mode: str = "e2e",
    compare_before: str | pathlib.Path = "",
    compare_after: str | pathlib.Path = "",
) -> dict[str, Any]:
    """Scan disk artifacts and build the complete ratchet and stale-axis ledger.

    Args:
        e2e_roots: Directories/files containing ``eval_e2e.json`` reports.
        colab_roots: Directories/files containing ``train.log`` runs.
        burn_json: Optional JSON output from :mod:`tools.audit_swarm_burn`.
        ceilings_json: Optional JSON registry mapping metric to physical wall
            and break lever (suppresses false ``[STALE-AXIS]`` alarms).
        stale_window: Consecutive non-improving runs before ``[STALE-AXIS]``.
        noise_tol: Metric noise tolerance (default ``0.001`` = 10 bps).
        mode: E2E mode key (default ``"e2e"``).
        compare_before: Optional baseline ``eval_e2e.json`` for Pareto diff.
        compare_after: Optional candidate ``eval_e2e.json`` for Pareto diff.

    Returns:
        Full structured ledger dictionary ready for Markdown or JSON rendering.

    Raises:
        ValueError: If only one of ``compare_before`` / ``compare_after`` is set.
    """
    if bool(str(compare_before).strip()) != bool(str(compare_after).strip()):
        raise ValueError("Pass both --compare-before and --compare-after together.")

    resolved_e2e_roots = common.resolve_repo_roots([str(r) for r in e2e_roots], REPO)
    resolved_colab_roots = common.resolve_repo_roots(
        [str(r) for r in colab_roots], REPO
    )
    e2e_grouped = scan_e2e_runs(resolved_e2e_roots, mode=mode)
    train_runs = scan_train_logs(resolved_colab_roots)
    burn = campaign_ratchet_io.extract_burn_summary(burn_json)
    ceilings = campaign_ratchet_io.load_ceilings_registry(ceilings_json)

    axes: list[RatchetAxisSummary] = []
    axes.extend(
        _build_e2e_axes(
            e2e_grouped["allpad"],
            cohort="allpad",
            stale_window=stale_window,
            noise_tol=noise_tol,
            ceilings=ceilings,
        )
    )
    axes.extend(
        _build_e2e_axes(
            e2e_grouped["ood"],
            cohort="ood",
            stale_window=stale_window,
            noise_tol=noise_tol,
            ceilings=ceilings,
        )
    )
    axes.extend(
        _build_train_axes(train_runs, stale_window=stale_window, ceilings=ceilings)
    )

    if burn is not None:
        for key, label, direction, unit in (
            ("eq_per_hr", "Swarm eq/hr", "min", "tok/h"),
            ("calls_per_hr", "Swarm calls/hr", "min", "/h"),
            ("cache_hit_pct", "Swarm Cache Hit", "max", "%"),
        ):
            val = burn.get(key)
            if val is not None:
                floor = 100.0 if key == "cache_hit_pct" else 0.0
                ax = compute_axis_summary(
                    [("burn", float(val))],
                    axis=f"burn_{key}",
                    cohort="burn",
                    label=label,
                    direction=direction,
                    unit=unit,
                    roofline_floor=floor,
                    ratchet_kind=None,
                    stale_window=stale_window,
                    improvement_tol=1e-6,
                )
                if ax is not None:
                    axes.append(ax)

    pareto_diff: dict[str, Any] | None = None
    if str(compare_before).strip() and str(compare_after).strip():
        pareto_diff = compare_e2e_pareto(
            compare_before, compare_after, mode=mode, noise_tol=noise_tol
        )
    elif len(e2e_grouped["allpad"]) >= 2:
        prev_r, cur_r = e2e_grouped["allpad"][-2], e2e_grouped["allpad"][-1]
        pareto_diff = compare_e2e_pareto(
            prev_r.report_path, cur_r.report_path, mode=mode, noise_tol=noise_tol
        )

    stale_axes = [ax.as_dict() for ax in axes if ax.stale_alarm]
    ceiling_axes = [ax.as_dict() for ax in axes if ax.ceiling_info is not None]
    loop_health = campaign_ratchet_report.compute_loop_health(
        e2e_grouped=e2e_grouped,
        train_runs=train_runs,
        axes=axes,
        burn=burn,
        pareto_diff=pareto_diff,
        noise_tol=noise_tol,
    )
    return {
        "generated_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "stale_window": int(stale_window),
        "noise_tol": float(noise_tol),
        "counts": {
            "allpad_e2e": len(e2e_grouped["allpad"]),
            "ood_e2e": len(e2e_grouped["ood"]),
            "train_gpu": sum(1 for r in train_runs if r.accelerator == "gpu"),
            "train_tpu": sum(1 for r in train_runs if r.accelerator == "tpu"),
        },
        "axes": [ax.as_dict() for ax in axes],
        "stale_axes": stale_axes,
        "ceiling_axes": ceiling_axes,
        "pareto_diff": pareto_diff,
        "loop_health": loop_health,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-objective ratchet, stale-axis ledger, and Pareto diff."
    )
    parser.add_argument(
        "--e2e-roots",
        nargs="+",
        default=list(DEFAULT_E2E_ROOTS),
        help="Directories or JSON paths for eval_e2e.json reports.",
    )
    parser.add_argument(
        "--colab-roots",
        nargs="+",
        default=list(DEFAULT_COLAB_ROOTS),
        help="Directories or paths for train.log performance audits.",
    )
    parser.add_argument(
        "--burn-json",
        default="",
        help="Optional swarm burn JSON path from tools/audit_swarm_burn.py.",
    )
    parser.add_argument(
        "--ceilings-json",
        default="",
        help="Optional falsifiable ceiling registry JSON ({metric: {wall, break_lever}}).",
    )
    parser.add_argument(
        "--stale-window",
        type=int,
        default=DEFAULT_STALE_WINDOW,
        help="Consecutive non-improving runs before [STALE-AXIS] (default: 2).",
    )
    parser.add_argument(
        "--noise-tol",
        type=float,
        default=DEFAULT_NOISE_TOL,
        help="Noise tolerance for Pareto & stale checks (default: 0.001 = 10 bps).",
    )
    parser.add_argument(
        "--mode",
        choices=list(e2e_eval.VALID_E2E_MODES),
        default="e2e",
        help="E2E evaluation mode key (default: e2e).",
    )
    parser.add_argument(
        "--compare-before",
        default="",
        help="Optional baseline eval_e2e.json for Pareto non-regression diff.",
    )
    parser.add_argument(
        "--compare-after",
        default="",
        help="Optional candidate eval_e2e.json for Pareto non-regression diff.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output path to write rendered report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for :mod:`tools.campaign_ratchet`."""
    args = _build_parser().parse_args(argv)
    ledger = build_campaign_ledger(
        e2e_roots=args.e2e_roots,
        colab_roots=args.colab_roots,
        burn_json=args.burn_json,
        ceilings_json=args.ceilings_json,
        stale_window=int(args.stale_window),
        noise_tol=float(args.noise_tol),
        mode=args.mode,
        compare_before=args.compare_before,
        compare_after=args.compare_after,
    )
    rendered = (
        json.dumps(ledger, indent=2)
        if args.format == "json"
        else format_markdown_report(ledger)
    )
    print(rendered)
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
