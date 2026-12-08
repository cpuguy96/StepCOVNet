"""Domain-agnostic ratchet progression, Pareto diff, and axis-building engine."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

from tools import campaign_ratchet_io, campaign_ratchet_spec

__all__ = [
    "build_all_axes",
    "compare_e2e_pareto",
    "compute_axis_summary",
]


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
    stale_window: int = campaign_ratchet_io.DEFAULT_STALE_WINDOW,
    improvement_tol: float = campaign_ratchet_io.DEFAULT_NOISE_TOL,
    ceiling_info: dict[str, Any] | None = None,
    ratchet_factor: float = campaign_ratchet_spec.DEFAULT_RATCHET_FACTOR,
    stale_lit_ceiling: int = campaign_ratchet_spec.DEFAULT_STALE_LIT_CEILING,
    gpu_util_floor: float = 85.0,
    gpu_util_ceiling: float = 95.0,
    gpu_util_step: float = 3.0,
) -> campaign_ratchet_io.RatchetAxisSummary | None:
    """Compute Baseline -> Best-Ever -> Latest, ratchet target, and staleness.

    Args:
        series: Chronologically ordered ``(run_name, value)`` pairs.
        axis: Machine-readable metric name.
        cohort: Cohort tag (e.g. ``"allpad"``, ``"ood"``, ``"train_gpu_stage2"``).
        label: Display name for Markdown tables.
        direction: ``"max"`` when higher is better, ``"min"`` when lower is better.
        unit: Display unit string.
        roofline_floor: Physical floor/ceiling for target checks, if any.
        ratchet_kind: ``"latency"``, ``"gpu_util"``, or ``None`` for direct floor.
        stale_window: Minimum runs since improvement before flagging stale.
        improvement_tol: Minimum delta required to count as an improvement.
        ceiling_info: Optional logged physical wall & break lever suppressing stale.
        ratchet_factor: Multiplicative speedup factor for ``"latency"`` axes.
        stale_lit_ceiling: Run threshold for ``[ESCALATE: LITERATURE-OR-CEILING]``.
        gpu_util_floor: Minimum utilization target floor.
        gpu_util_ceiling: Hardware utilization target ceiling.
        gpu_util_step: Additive per-iteration utilization step.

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
    tol = float(improvement_tol)

    for idx, (run_name, raw_val) in enumerate(series):
        val = float(raw_val)
        if direction == "max":
            if val > best_ever:
                best_ever, best_run = val, run_name
            if idx > 0 and val > sig_best + tol:
                sig_best, sig_best_idx = val, idx
        else:
            if val < best_ever:
                best_ever, best_run = val, run_name
            if idx > 0 and val < sig_best - tol:
                sig_best, sig_best_idx = val, idx

    latest = float(series[-1][1])
    runs_since_improvement = (len(series) - 1) - sig_best_idx
    ratchet_target: float | None = roofline_floor
    if ratchet_kind == "latency" and roofline_floor is not None:
        ratchet_target = round(
            max(float(roofline_floor), float(ratchet_factor) * best_ever), 4
        )
        at_target = latest <= ratchet_target + tol
    elif ratchet_kind == "gpu_util":
        util_ceil = (
            float(roofline_floor)
            if roofline_floor is not None
            else float(gpu_util_ceiling)
        )
        ratchet_target = round(
            min(
                util_ceil, max(float(gpu_util_floor), best_ever + float(gpu_util_step))
            ),
            2,
        )
        at_target = latest >= util_ceil - tol
    elif roofline_floor is not None:
        at_target = (
            latest >= float(roofline_floor) - tol
            if direction == "max"
            else latest <= float(roofline_floor) + tol
        )
    else:
        at_target = True

    stale_alarm = (
        (ceiling_info is None)
        and (not at_target)
        and (runs_since_improvement >= int(stale_window))
    )
    escalation_tag: str | None = None
    if stale_alarm:
        if runs_since_improvement >= int(stale_lit_ceiling):
            escalation_tag = "[ESCALATE: LITERATURE-OR-CEILING]"
        elif runs_since_improvement >= int(stale_window):
            escalation_tag = "[ESCALATE: TIER-B/C]"
    return campaign_ratchet_io.RatchetAxisSummary(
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
        latest_run=series[-1][0],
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
    noise_tol: float | None = None,
    spec_path: str | pathlib.Path = "",
    spec: campaign_ratchet_spec.HarnessSpec | None = None,
) -> dict[str, Any]:
    """Compare two E2E reports for strict Pareto non-regression.

    Args:
        before_path: Baseline ``eval_e2e.json`` path.
        after_path: Candidate ``eval_e2e.json`` path.
        mode: Evaluation mode key to compare (default ``"e2e"``).
        noise_tol: Optional tie tolerance override (defaults to spec value).
        spec_path: Optional declarative harness spec path.
        spec: Optional pre-loaded :class:`campaign_ratchet_spec.HarnessSpec`.

    Returns:
        Structured Pareto comparison dictionary with ``verdict`` and deltas.

    Raises:
        ValueError: If either report cannot be loaded for ``mode``.
    """
    resolved_spec = campaign_ratchet_spec.resolve_harness_spec(spec_path, spec)
    base_tol = (
        float(noise_tol) if noise_tol is not None else resolved_spec.pareto_noise_tol
    )
    before = campaign_ratchet_io.load_e2e_run_record(before_path, mode=mode)
    after = campaign_ratchet_io.load_e2e_run_record(after_path, mode=mode)
    if before is None or after is None:
        raise ValueError(f"Failed to load E2E mode {mode!r} from comparison reports.")

    improved_axes: list[str] = []
    regressed_axes: list[str] = []
    tie_axes: list[str] = []
    metric_rows: list[dict[str, Any]] = []

    for m in resolved_spec.pareto_metrics():
        tol = (
            float(noise_tol)
            if noise_tol is not None
            else float(m.noise_tol if m.noise_tol is not None else base_tol)
        )
        b_val = before.get_metric(m.field_name)
        a_val = after.get_metric(m.field_name)
        if b_val is None or a_val is None:
            metric_rows.append(
                {
                    "metric": m.id,
                    "direction": m.direction,
                    "before": b_val,
                    "after": a_val,
                    "delta": None,
                    "status": "na",
                }
            )
            continue
        delta = float(a_val) - float(b_val)
        if m.direction == "max":
            status = (
                "improved" if delta > tol else ("regressed" if delta < -tol else "tie")
            )
        else:
            status = (
                "improved" if delta < -tol else ("regressed" if delta > tol else "tie")
            )
        (
            improved_axes
            if status == "improved"
            else (regressed_axes if status == "regressed" else tie_axes)
        ).append(m.id)
        metric_rows.append(
            {
                "metric": m.id,
                "direction": m.direction,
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

    if guardrail_override or (regressed_axes and not improved_axes):
        verdict = "REGRESSION"
    elif regressed_axes and improved_axes:
        verdict = "TRADEOFF"
    else:
        verdict = "STRICT_KEEP"
    return {
        "verdict": verdict,
        "before_run": before.run_name,
        "after_run": after.run_name,
        "noise_tol": base_tol,
        "guardrail_override": guardrail_override,
        "improved_axes": improved_axes,
        "regressed_axes": regressed_axes,
        "tie_axes": tie_axes,
        "metrics": metric_rows,
    }


def _select_train_subset(
    train_runs: collections.abc.Sequence[campaign_ratchet_io.TrainPerfRecord],
    cohort: str,
    field_name: str,
) -> list[tuple[str, float]]:
    accel = "tpu" if cohort.startswith("train_tpu") else "gpu"
    stage_req: str | None = None
    require_stage_match = False
    if cohort.endswith("_stage1"):
        stage_req, require_stage_match = "stage1", True
    elif cohort.endswith("_stage2"):
        stage_req, require_stage_match = "stage2", True
    elif cohort.endswith("_unknown"):
        stage_req, require_stage_match = None, True
    series: list[tuple[str, float]] = []
    for rec in train_runs:
        if rec.accelerator != accel:
            continue
        if (
            field_name == "steady_s_ep"
            and require_stage_match
            and rec.stage_bucket != stage_req
        ):
            continue
        raw = getattr(rec, field_name, None)
        if isinstance(raw, (int, float)):
            series.append((rec.run_name, float(raw)))
    return series


def build_all_axes(
    *,
    e2e_grouped: collections.abc.Mapping[
        str, collections.abc.Sequence[campaign_ratchet_io.E2eRunRecord]
    ],
    train_runs: collections.abc.Sequence[campaign_ratchet_io.TrainPerfRecord],
    burn: dict[str, Any] | None,
    spec: campaign_ratchet_spec.HarnessSpec,
    stale_window: int,
    noise_tol: float,
    explicit_tol: bool,
    ceilings: collections.abc.Mapping[str, dict[str, Any]],
) -> list[campaign_ratchet_io.RatchetAxisSummary]:
    """Build all E2E, scoped training, and burn ratchet axes from ``spec``.

    Args:
        e2e_grouped: Cohort-grouped E2E records.
        train_runs: Chronological training log perf records.
        burn: Optional normalized burn dictionary.
        spec: Resolved :class:`campaign_ratchet_spec.HarnessSpec`.
        stale_window: Active stale run threshold.
        noise_tol: Default E2E noise tolerance.
        explicit_tol: Whether ``noise_tol`` was explicitly overridden.
        ceilings: Loaded ceiling registry.

    Returns:
        List of populated :class:`RatchetAxisSummary` items.
    """
    axes: list[campaign_ratchet_io.RatchetAxisSummary] = []
    for cohort in ("allpad", "ood"):
        runs = e2e_grouped.get(cohort) or ()
        for m in spec.metrics_for_cohort(cohort):
            axis_name = (
                f"ood_{m.id}"
                if cohort == "ood" and not m.id.startswith("ood_")
                else m.id
            )
            label = (
                f"OOD {m.label}"
                if cohort == "ood" and not m.label.startswith("OOD ")
                else (
                    f"ID {m.label}"
                    if cohort == "allpad" and not m.label.startswith("ID ")
                    else m.label
                )
            )
            series = [
                (r.run_name, float(val))
                for r in runs
                if (val := r.get_metric(m.field_name)) is not None
            ]
            tol = float(
                m.noise_tol
                if (m.noise_tol is not None and not explicit_tol)
                else noise_tol
            )
            summary = compute_axis_summary(
                series,
                axis=axis_name,
                cohort=cohort,
                label=label,
                direction=m.direction,
                unit=m.unit,
                roofline_floor=m.roofline_floor,
                ratchet_kind=m.ratchet_kind,
                stale_window=stale_window,
                improvement_tol=tol,
                ceiling_info=ceilings.get(axis_name),
                ratchet_factor=(
                    m.ratchet_factor
                    if m.ratchet_factor is not None
                    else spec.ratchet_speedup_factor
                ),
                stale_lit_ceiling=spec.stale_lit_ceiling,
            )
            if summary is not None:
                axes.append(summary)

    for m in spec.metrics:
        for cohort in [
            c for c in m.cohorts if c.startswith(("train_gpu", "train_tpu"))
        ]:
            summary = compute_axis_summary(
                _select_train_subset(train_runs, cohort, m.field_name),
                axis=m.id,
                cohort=cohort,
                label=m.label,
                direction=m.direction,
                unit=m.unit,
                roofline_floor=m.roofline_floor,
                ratchet_kind=m.ratchet_kind,
                stale_window=stale_window,
                improvement_tol=float(m.noise_tol if m.noise_tol is not None else 0.1),
                ceiling_info=ceilings.get(m.id),
                ratchet_factor=(
                    m.ratchet_factor
                    if m.ratchet_factor is not None
                    else spec.ratchet_speedup_factor
                ),
                stale_lit_ceiling=spec.stale_lit_ceiling,
                gpu_util_floor=spec.gpu_util_floor_pct,
                gpu_util_ceiling=spec.gpu_util_ceiling_pct,
                gpu_util_step=spec.gpu_util_step_pct,
            )
            if summary is not None:
                axes.append(summary)
        if "burn" in m.cohorts and burn is not None:
            val = burn.get(m.field_name)
            if isinstance(val, (int, float)):
                ax = compute_axis_summary(
                    [("burn", float(val))],
                    axis=m.id,
                    cohort="burn",
                    label=m.label,
                    direction=m.direction,
                    unit=m.unit,
                    roofline_floor=m.roofline_floor,
                    ratchet_kind=m.ratchet_kind,
                    stale_window=stale_window,
                    improvement_tol=float(
                        m.noise_tol if m.noise_tol is not None else 1e-6
                    ),
                    ceiling_info=ceilings.get(m.id),
                    stale_lit_ceiling=spec.stale_lit_ceiling,
                )
                if ax is not None:
                    axes.append(ax)
    return axes
