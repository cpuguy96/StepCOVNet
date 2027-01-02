"""ROI next-action ranking and broken-ceiling detection for the Meta-Harness."""

from __future__ import annotations

import collections.abc
from typing import Any

from tools.campaign import campaign_ratchet_io, campaign_ratchet_spec

__all__ = [
    "compute_next_actions",
    "detect_broken_ceilings",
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
