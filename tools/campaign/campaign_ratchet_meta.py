"""Domain-agnostic RSI Meta-Harness self-audit and ROI next-action dispatcher."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import pathlib
from typing import Any

from tools.campaign import (
    campaign_ratchet_io,
    campaign_ratchet_self_improve,
    campaign_ratchet_spec,
)

build_meta_history_entry = campaign_ratchet_self_improve.build_meta_history_entry
evaluate_meta_harness_health = (
    campaign_ratchet_self_improve.evaluate_meta_harness_health
)

__all__ = [
    "MetaWarning",
    "audit_meta_invariants",
    "build_meta_history_entry",
    "compute_next_actions",
    "detect_broken_ceilings",
    "evaluate_meta_harness_health",
    "verify_harness_integrity",
]


@dataclasses.dataclass(frozen=True)
class MetaWarning:
    """Structured process-drift or integrity warning from the Meta-Harness.

    Attributes:
        code: Machine-readable warning code (e.g. ``"git_push_overdue"``).
        tag: Formatted alarm tag (e.g. ``"[META-WARN: git_push_overdue]"``).
        message: Concise human-readable explanation.
        details: Structured diagnostic metadata for JSON consumers.
    """

    code: str
    tag: str
    message: str
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize warning to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def _merge_immutable_anchors(
    base: campaign_ratchet_spec.ImmutableAnchorsSpec,
    extra: campaign_ratchet_spec.ImmutableAnchorsSpec | None,
) -> campaign_ratchet_spec.ImmutableAnchorsSpec:
    if extra is None:
        return base
    req_axes = tuple(dict.fromkeys((*base.required_axes, *extra.required_axes)))
    req_meta = tuple(
        dict.fromkeys((*base.required_meta_invariants, *extra.required_meta_invariants))
    )
    floors: dict[str, float] = dict(base.min_roofline_floors)
    for ax, val in extra.min_roofline_floors:
        floors[ax] = max(floors[ax], float(val)) if ax in floors else float(val)
    max_inv: dict[str, float] = dict(base.max_invariants)
    for field, val in extra.max_invariants:
        max_inv[field] = (
            min(max_inv[field], float(val)) if field in max_inv else float(val)
        )
    return campaign_ratchet_spec.ImmutableAnchorsSpec(
        required_axes=req_axes,
        required_meta_invariants=req_meta,
        min_roofline_floors=tuple(floors.items()),
        max_invariants=tuple(max_inv.items()),
    )


def verify_harness_integrity(
    spec: campaign_ratchet_spec.HarnessSpec,
) -> list[MetaWarning]:
    """Verify Goedel-safe immutable anchors cannot be weakened or deleted.

    Args:
        spec: Resolved :class:`campaign_ratchet_spec.HarnessSpec`.

    Returns:
        List containing ``immutable_anchor_violated`` warning if any anchor fails.
    """
    anchors = (
        _merge_immutable_anchors(
            campaign_ratchet_spec.default_immutable_anchors(), spec.immutable_anchors
        )
        if spec.domain == "stepcovnet"
        else spec.immutable_anchors
    )
    if anchors is None:
        return []
    violations: list[str] = []
    for req_axis in anchors.required_axes:
        metric, cohort = spec.find_metric(req_axis)
        if metric is None or (cohort and cohort not in metric.cohorts):
            violations.append(f"missing required axis {req_axis!r}")

    inv = spec.meta_invariants
    for req_inv in anchors.required_meta_invariants:
        if req_inv == "git_push_overdue" and (
            inv.max_commits_ahead <= 0 or inv.max_hours_since_push <= 0.0
        ):
            violations.append("disabled git_push_overdue threshold")
        elif req_inv == "ood_audit_stale" and inv.max_ood_audit_age_hours <= 0.0:
            violations.append("disabled ood_audit_stale threshold")
        elif req_inv == "watcher_burn_high" and inv.max_watcher_burn_share_pct <= 0.0:
            violations.append("disabled watcher_burn_high threshold")
        elif req_inv == "pareto_regression" and not spec.pareto_metrics():
            violations.append("disabled pareto_regression (0 pareto metrics)")
        elif req_inv == "plateau_auto_pivot" and inv.plateau_pivot_runs <= 0:
            violations.append("disabled plateau_auto_pivot threshold")

    for axis_name, min_floor in anchors.min_roofline_floors:
        metric, _ = spec.find_metric(axis_name)
        if metric is None or metric.roofline_floor is None:
            violations.append(f"missing roofline_floor for {axis_name!r}")
        elif float(metric.roofline_floor) < float(min_floor):
            violations.append(
                f"{axis_name} roofline_floor={metric.roofline_floor} < {min_floor}"
            )

    for field_name, max_val in anchors.max_invariants:
        cur_val = getattr(inv, field_name, None)
        if cur_val is not None and float(cur_val) > float(max_val):
            violations.append(f"{field_name}={cur_val} > bound {max_val}")

    if not violations:
        return []
    return [
        MetaWarning(
            code="immutable_anchor_violated",
            tag="[META-WARN: immutable_anchor_violated]",
            message=f"Goedel anchor check failed: {'; '.join(violations)}",
            details={"violations": violations},
        )
    ]


def compute_next_actions(
    axes: collections.abc.Sequence[campaign_ratchet_io.RatchetAxisSummary],
    *,
    spec: campaign_ratchet_spec.HarnessSpec,
    owners: collections.abc.Mapping[str, str],
    noise_tol: float,
) -> list[dict[str, Any]]:
    """Rank active non-target, non-ceiling axes by ROI priority score.

    Args:
        axes: Computed ratchet axis summaries.
        spec: Resolved :class:`campaign_ratchet_spec.HarnessSpec`.
        owners: Mapping of axis name to assigned owner worker.
        noise_tol: Default metric noise tolerance.

    Returns:
        List of actionable dispatch items sorted descending by ``roi_score``.
    """
    actions: list[dict[str, Any]] = []
    for ax in axes:
        if ax.at_target or ax.ceiling_info is not None:
            continue
        target = (
            ax.ratchet_target if ax.ratchet_target is not None else ax.roofline_floor
        )
        if target is None:
            continue
        m_spec, _ = spec.find_metric(ax.axis)
        tol = max(
            float(
                m_spec.noise_tol
                if m_spec is not None and m_spec.noise_tol is not None
                else noise_tol
            ),
            1e-9,
        )
        if ax.direction == "max":
            gap = float(target) - float(ax.latest)
            raw_hr = gap / max(abs(float(target) - float(ax.baseline)), tol)
        else:
            gap = float(ax.latest) - float(target)
            raw_hr = gap / max(abs(float(ax.latest)), tol)
        norm_hr = min(1.50, max(0.05, raw_hr))
        weight = m_spec.weight_for_cohort(ax.cohort) if m_spec is not None else 1.0
        owner = owners.get(ax.axis) or None
        staleness_mult = 1.0 + 0.5 * min(int(ax.runs_since_improvement), 6)
        roi_score = round(
            weight * norm_hr * staleness_mult * (0.60 if owner else 1.25), 4
        )
        base_lever = m_spec.recommended_lever if m_spec is not None else ""
        if (
            spec.meta_invariants.plateau_pivot_runs > 0
            and int(ax.runs_since_improvement)
            >= spec.meta_invariants.plateau_pivot_runs
        ):
            eff_lever = (
                "PARADIGM PIVOT (Tier-C/Lit): halt repeat KD/tuning; "
                f"attack root bottleneck via arch/loss/exposure-bias/data ({base_lever})"
                if base_lever
                else "PARADIGM PIVOT (Tier-C/Lit): halt repeat KD/tuning; "
                "attack root bottleneck via arch/loss/exposure-bias/data"
            )
        else:
            eff_lever = base_lever
        actions.append(
            {
                "axis": ax.axis,
                "label": ax.label,
                "cohort": ax.cohort,
                "roi_score": roi_score,
                "gap": round(gap, 6),
                "unit": ax.unit,
                "latest": ax.latest,
                "ratchet_target": target,
                "runs_since_improvement": ax.runs_since_improvement,
                "escalation_tag": ax.escalation_tag,
                "owner": owner,
                "recommended_lever": eff_lever,
            }
        )
    actions.sort(key=lambda item: (-float(item["roi_score"]), str(item["axis"])))
    return actions


def detect_broken_ceilings(
    axes: collections.abc.Sequence[campaign_ratchet_io.RatchetAxisSummary],
    *,
    spec: campaign_ratchet_spec.HarnessSpec,
    noise_tol: float,
) -> list[dict[str, Any]]:
    """Detect ``[CEILING-BROKEN]`` when a new run beats a logged ceiling wall.

    Args:
        axes: Computed ratchet axis summaries.
        spec: Resolved :class:`campaign_ratchet_spec.HarnessSpec`.
        noise_tol: Default metric noise tolerance.

    Returns:
        List of broken-ceiling alert dictionaries.
    """
    broken: list[dict[str, Any]] = []
    for ax in axes:
        if ax.ceiling_info is None:
            continue
        m_spec, _ = spec.find_metric(ax.axis)
        tol = float(
            m_spec.noise_tol
            if m_spec is not None and m_spec.noise_tol is not None
            else noise_tol
        )
        wall_val = ax.ceiling_info.get("wall_value")
        is_broken = False
        if isinstance(wall_val, (int, float)):
            is_broken = (
                float(ax.best_ever) > float(wall_val) + tol
                if ax.direction == "max"
                else float(ax.best_ever) < float(wall_val) - tol
            )
        elif (ax.n_runs >= 3 and ax.runs_since_improvement == 0) or ax.at_target:
            is_broken = True
        if is_broken:
            broken.append(
                {
                    "axis": ax.axis,
                    "tag": "[CEILING-BROKEN]",
                    "latest": ax.latest,
                    "best_ever": ax.best_ever,
                    "best_run": ax.best_run,
                    "unit": ax.unit,
                    "wall": ax.ceiling_info.get("wall") or "",
                    "break_lever": ax.ceiling_info.get("break_lever") or "",
                }
            )
    return broken


def _check_ood_staleness(
    e2e_grouped: collections.abc.Mapping[
        str, collections.abc.Sequence[campaign_ratchet_io.E2eRunRecord]
    ],
    now_utc: datetime.datetime,
    max_age_hours: float,
) -> tuple[MetaWarning | None, float | None]:
    allpad_runs = e2e_grouped.get("allpad") or ()
    ood_runs = e2e_grouped.get("ood") or ()
    if not allpad_runs:
        return None, None
    newest_id_dt = campaign_ratchet_io.parse_iso_utc(allpad_runs[-1].started_utc)
    if not ood_runs:
        return (
            MetaWarning(
                code="ood_audit_stale",
                tag="[META-WARN: ood_audit_stale]",
                message=(
                    f"0 Blind OOD runs found while {len(allpad_runs)} ID E2E run(s) "
                    f"exist (max OOD age {max_age_hours:.1f}h)"
                ),
                details={"allpad_count": len(allpad_runs), "ood_count": 0},
            ),
            None,
        )
    newest_ood_dt = campaign_ratchet_io.parse_iso_utc(ood_runs[-1].started_utc)
    if newest_ood_dt is None:
        return None, None
    ood_age_hours = round(
        max(0.0, (now_utc - newest_ood_dt).total_seconds() / 3600.0), 3
    )
    if (
        newest_id_dt is not None
        and newest_id_dt > newest_ood_dt
        and ood_age_hours >= max_age_hours
    ):
        return (
            MetaWarning(
                code="ood_audit_stale",
                tag="[META-WARN: ood_audit_stale]",
                message=(
                    f"Newest OOD eval ({ood_runs[-1].run_name}) is {ood_age_hours:.1f}h old "
                    f"(limit {max_age_hours:.1f}h) with newer ID E2E ({allpad_runs[-1].run_name})"
                ),
                details={
                    "ood_run": ood_runs[-1].run_name,
                    "id_run": allpad_runs[-1].run_name,
                    "ood_age_hours": ood_age_hours,
                },
            ),
            ood_age_hours,
        )
    return None, ood_age_hours


def _check_train_log_staleness(
    train_runs: collections.abc.Sequence[campaign_ratchet_io.TrainPerfRecord] | None,
    e2e_grouped: collections.abc.Mapping[
        str, collections.abc.Sequence[campaign_ratchet_io.E2eRunRecord]
    ],
    colab_roots: collections.abc.Sequence[str | pathlib.Path] | None,
    now_utc: datetime.datetime,
    max_age_hours: float,
) -> tuple[MetaWarning | None, float | None]:
    if max_age_hours <= 0.0 or train_runs is None:
        return None, None
    all_e2e = [*(e2e_grouped.get("allpad") or ()), *(e2e_grouped.get("ood") or ())]
    if not all_e2e:
        return None, None
    roots_list = [str(r) for r in (colab_roots or ())]
    if not train_runs:
        return (
            MetaWarning(
                code="train_log_stale",
                tag="[META-WARN: train_log_stale]",
                message=(
                    f"0 train.log runs found while {len(all_e2e)} E2E run(s) exist "
                    f"(max lag {max_age_hours:.1f}h; roots={', '.join(roots_list) or '-'})"
                ),
                details={
                    "e2e_count": len(all_e2e),
                    "train_count": 0,
                    "train_age_hours": None,
                    "colab_roots": roots_list,
                },
            ),
            None,
        )

    newest_train = max(train_runs, key=lambda r: r.mtime_ns)
    mtime_ns = newest_train.mtime_ns
    if mtime_ns <= 0:
        path = pathlib.Path(newest_train.log_path)
        if not path.is_file():
            return None, None
        mtime_ns = path.stat().st_mtime_ns
    newest_train_dt = datetime.datetime.fromtimestamp(mtime_ns / 1e9, tz=datetime.UTC)
    train_age_hours = round(
        max(0.0, (now_utc - newest_train_dt).total_seconds() / 3600.0), 3
    )

    e2e_dated = [
        (dt, r.run_name)
        for r in all_e2e
        if (dt := campaign_ratchet_io.parse_iso_utc(r.started_utc)) is not None
    ]
    if not e2e_dated:
        return None, train_age_hours
    newest_e2e_dt, newest_e2e_name = max(e2e_dated, key=lambda item: item[0])
    lag_hours = round(
        max(0.0, (newest_e2e_dt - newest_train_dt).total_seconds() / 3600.0), 3
    )
    if lag_hours > max_age_hours:
        return (
            MetaWarning(
                code="train_log_stale",
                tag="[META-WARN: train_log_stale]",
                message=(
                    f"Newest train.log ({newest_train.run_name}) is {lag_hours:.1f}h "
                    f"older than newest E2E ({newest_e2e_name}) (limit {max_age_hours:.1f}h; "
                    f"age={train_age_hours:.1f}h; roots={', '.join(roots_list) or '-'})"
                ),
                details={
                    "train_run": newest_train.run_name,
                    "e2e_run": newest_e2e_name,
                    "train_lag_hours": lag_hours,
                    "train_age_hours": train_age_hours,
                    "colab_roots": roots_list,
                },
            ),
            train_age_hours,
        )
    return None, train_age_hours


def audit_meta_invariants(
    *,
    spec: campaign_ratchet_spec.HarnessSpec,
    axes: collections.abc.Sequence[campaign_ratchet_io.RatchetAxisSummary],
    e2e_grouped: collections.abc.Mapping[
        str, collections.abc.Sequence[campaign_ratchet_io.E2eRunRecord]
    ],
    burn: dict[str, Any] | None,
    pareto_diff: dict[str, Any] | None,
    owners: collections.abc.Mapping[str, str],
    git_state: dict[str, Any] | None,
    now_utc: datetime.datetime,
    noise_tol: float,
    train_runs: collections.abc.Sequence[campaign_ratchet_io.TrainPerfRecord]
    | None = None,
    colab_roots: collections.abc.Sequence[str | pathlib.Path] | None = None,
) -> dict[str, Any]:
    """Run all closed-loop ``[META-WARN]`` and ``[CEILING-BROKEN]`` self-audits.

    Args:
        spec: Resolved :class:`campaign_ratchet_spec.HarnessSpec`.
        axes: Computed ratchet axis summaries.
        e2e_grouped: Cohort-grouped E2E records (``"allpad"`` and ``"ood"``).
        burn: Optional normalized burn dictionary.
        pareto_diff: Optional latest Pareto comparison dictionary.
        owners: Mapping of metric/axis to assigned owner worker.
        git_state: Optional git ahead/push-age state (``None`` if unavailable).
        now_utc: Reference UTC datetime for age checks.
        noise_tol: Default metric noise tolerance.
        train_runs: Optional scanned training log perf records.
        colab_roots: Optional scanned training log root paths for warning context.

    Returns:
        Dictionary with ``meta_warnings``, ``ceiling_broken``, and ``invariants``.
    """
    inv = spec.meta_invariants
    warnings = verify_harness_integrity(spec)

    if git_state is not None:
        ahead = int(git_state.get("commits_ahead") or 0)
        hours = git_state.get("hours_since_push")
        too_old = (
            ahead > 0
            and isinstance(hours, (int, float))
            and float(hours) >= inv.max_hours_since_push
        )
        if ahead >= inv.max_commits_ahead or too_old:
            hrs_str = f"{float(hours):.1f}h" if isinstance(hours, (int, float)) else "?"
            warnings.append(
                MetaWarning(
                    code="git_push_overdue",
                    tag="[META-WARN: git_push_overdue]",
                    message=(
                        f"{ahead} commits ahead of {git_state.get('upstream', 'upstream')} "
                        f"(limit {inv.max_commits_ahead}); oldest unpushed {hrs_str} "
                        f"(limit {inv.max_hours_since_push:.1f}h)"
                    ),
                    details=dict(git_state),
                )
            )

    ood_warn, ood_age_hours = _check_ood_staleness(
        e2e_grouped, now_utc, inv.max_ood_audit_age_hours
    )
    if ood_warn is not None:
        warnings.append(ood_warn)

    train_warn, train_log_age_hours = _check_train_log_staleness(
        train_runs, e2e_grouped, colab_roots, now_utc, inv.max_train_log_age_hours
    )
    if train_warn is not None:
        warnings.append(train_warn)

    unowned = [
        ax.axis
        for ax in axes
        if ax.stale_alarm and ax.ceiling_info is None and not owners.get(ax.axis)
    ]
    if unowned:
        warnings.append(
            MetaWarning(
                code="unowned_stale_axis",
                tag="[META-WARN: unowned_stale_axis]",
                message=(
                    f"{len(unowned)} active [STALE-AXIS] metric(s) uncovered by "
                    f"--owners-json/--ceilings-json: {', '.join(unowned)}"
                ),
                details={"axes": unowned},
            )
        )

    watcher_share = (burn or {}).get("watcher_share_pct")
    raw_watcher_eq = (burn or {}).get("watcher_eq_per_hr")
    watcher_eq_per_hr = (
        float(raw_watcher_eq)
        if not isinstance(raw_watcher_eq, bool)
        and isinstance(raw_watcher_eq, (int, float))
        else None
    )
    if (
        isinstance(watcher_share, (int, float))
        and float(watcher_share) > inv.max_watcher_burn_share_pct
        and (
            watcher_eq_per_hr is None or watcher_eq_per_hr >= inv.min_watcher_eq_per_hr
        )
    ):
        eq_note = (
            f" ({watcher_eq_per_hr / 1e6:.2f}M eq/hr >= {inv.min_watcher_eq_per_hr / 1e6:.2f}M floor)"
            if watcher_eq_per_hr is not None
            else ""
        )
        warnings.append(
            MetaWarning(
                code="watcher_burn_high",
                tag="[META-WARN: watcher_burn_high]",
                message=(
                    f"Watcher burn share {float(watcher_share):.1f}% exceeds "
                    f"{inv.max_watcher_burn_share_pct:.1f}%{eq_note}"
                ),
                details={
                    "watcher_share_pct": float(watcher_share),
                    "watcher_eq_per_hr": watcher_eq_per_hr,
                    "watcher_agents": (burn or {}).get("watcher_agents", {}),
                },
            )
        )

    neon_share = (burn or {}).get("neon_worker_share_pct")
    raw_neon_eq = (burn or {}).get("neon_worker_eq_per_hr")
    neon_eq_per_hr = (
        float(raw_neon_eq)
        if not isinstance(raw_neon_eq, bool) and isinstance(raw_neon_eq, (int, float))
        else None
    )
    if (
        isinstance(neon_share, (int, float))
        and float(neon_share) > inv.max_neon_worker_burn_share_pct
        and (neon_eq_per_hr is None or neon_eq_per_hr >= inv.min_neon_worker_eq_per_hr)
    ):
        eq_note = (
            f" ({neon_eq_per_hr / 1e6:.2f}M eq/hr >= {inv.min_neon_worker_eq_per_hr / 1e6:.2f}M floor)"
            if neon_eq_per_hr is not None
            else ""
        )
        warnings.append(
            MetaWarning(
                code="neon_worker_burn_high",
                tag="[META-WARN: neon_worker_burn_high]",
                message=(
                    f"Neon worker burn share {float(neon_share):.1f}% exceeds "
                    f"{inv.max_neon_worker_burn_share_pct:.1f}%{eq_note}"
                ),
                details={
                    "neon_worker_share_pct": float(neon_share),
                    "neon_worker_eq_per_hr": neon_eq_per_hr,
                    "active_neon_workers": (burn or {}).get("active_neon_workers", []),
                },
            )
        )

    if isinstance(pareto_diff, dict) and pareto_diff.get("verdict") == "REGRESSION":
        warnings.append(
            MetaWarning(
                code="pareto_regression",
                tag="[META-WARN: pareto_regression]",
                message=(
                    f"Latest Pareto diff ({pareto_diff.get('before_run')} -> "
                    f"{pareto_diff.get('after_run')}) is REGRESSION: "
                    f"{', '.join(pareto_diff.get('regressed_axes') or ())}"
                ),
                details={
                    "before_run": pareto_diff.get("before_run"),
                    "after_run": pareto_diff.get("after_run"),
                    "regressed_axes": pareto_diff.get("regressed_axes", []),
                },
            )
        )

    plateau_axes: list[dict[str, Any]] = []
    anchors = (
        _merge_immutable_anchors(
            campaign_ratchet_spec.default_immutable_anchors(), spec.immutable_anchors
        )
        if spec.domain == "stepcovnet"
        else spec.immutable_anchors
    )
    primary_axes = set(anchors.required_axes) if anchors is not None else set()
    if inv.plateau_pivot_runs > 0:
        for ax in axes:
            if (
                (not primary_axes or ax.axis in primary_axes)
                and not ax.at_target
                and ax.ceiling_info is None
                and int(ax.runs_since_improvement) >= inv.plateau_pivot_runs
            ):
                plateau_axes.append(
                    {
                        "axis": ax.axis,
                        "runs_since_improvement": int(ax.runs_since_improvement),
                        "latest": ax.latest,
                        "best_ever": ax.best_ever,
                        "escalation_tag": ax.escalation_tag,
                    }
                )
    if plateau_axes:
        summary_str = ", ".join(
            f"{p['axis']} ({p['runs_since_improvement']} flat runs)"
            for p in plateau_axes
        )
        warnings.append(
            MetaWarning(
                code="plateau_auto_pivot",
                tag="[META-WARN: plateau_auto_pivot]",
                message=(
                    f"Primary quality plateau (>={inv.plateau_pivot_runs} sub-noise runs): "
                    f"{summary_str} -> HALT incremental KD/Tier-A repeats and execute "
                    "autonomous Tier-C/literature paradigm pivot on #1 bottleneck"
                ),
                details={
                    "threshold_runs": int(inv.plateau_pivot_runs),
                    "axes": plateau_axes,
                },
            )
        )

    ceiling_broken = detect_broken_ceilings(axes, spec=spec, noise_tol=noise_tol)
    return {
        "meta_warnings": [w.as_dict() for w in warnings],
        "ceiling_broken": ceiling_broken,
        "invariants": {
            "git_state": git_state,
            "ood_age_hours": ood_age_hours,
            "train_log_age_hours": train_log_age_hours,
            "unowned_stale_axes": unowned,
            "plateau_axes": [p["axis"] for p in plateau_axes],
            "watcher_share_pct": watcher_share,
            "watcher_eq_per_hr": watcher_eq_per_hr,
            "neon_worker_share_pct": neon_share,
            "neon_worker_eq_per_hr": neon_eq_per_hr,
            "active_neon_workers": (burn or {}).get("active_neon_workers", []),
            "pareto_verdict": (pareto_diff or {}).get("verdict"),
            "thresholds": dataclasses.asdict(inv),
        },
    }
