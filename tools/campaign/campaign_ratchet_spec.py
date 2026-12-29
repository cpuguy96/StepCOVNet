"""Declarative RSI Meta-Harness specification loader and defaults."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from tools.campaign import campaign_ratchet_defaults, campaign_ratchet_io

DEFAULT_CAMPAIGN_WINDOW_HOURS = campaign_ratchet_defaults.DEFAULT_CAMPAIGN_WINDOW_HOURS
DEFAULT_MAX_COMMITS_AHEAD = campaign_ratchet_defaults.DEFAULT_MAX_COMMITS_AHEAD
DEFAULT_MAX_HOURS_SINCE_PUSH = campaign_ratchet_defaults.DEFAULT_MAX_HOURS_SINCE_PUSH
DEFAULT_MAX_OOD_AUDIT_AGE_HOURS = (
    campaign_ratchet_defaults.DEFAULT_MAX_OOD_AUDIT_AGE_HOURS
)
DEFAULT_MAX_TRAIN_LOG_AGE_HOURS = (
    campaign_ratchet_defaults.DEFAULT_MAX_TRAIN_LOG_AGE_HOURS
)
DEFAULT_MAX_WATCHER_BURN_SHARE_PCT = (
    campaign_ratchet_defaults.DEFAULT_MAX_WATCHER_BURN_SHARE_PCT
)
DEFAULT_MIN_WATCHER_EQ_PER_HR = campaign_ratchet_defaults.DEFAULT_MIN_WATCHER_EQ_PER_HR
DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT = (
    campaign_ratchet_defaults.DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT
)
DEFAULT_MIN_NEON_WORKER_EQ_PER_HR = (
    campaign_ratchet_defaults.DEFAULT_MIN_NEON_WORKER_EQ_PER_HR
)
DEFAULT_MAX_NEON_WORKER_AVG_CTX = (
    campaign_ratchet_defaults.DEFAULT_MAX_NEON_WORKER_AVG_CTX
)
DEFAULT_MAX_NEON_WORKER_COLD_MISS = (
    campaign_ratchet_defaults.DEFAULT_MAX_NEON_WORKER_COLD_MISS
)
DEFAULT_PARETO_NOISE_TOL = campaign_ratchet_defaults.DEFAULT_PARETO_NOISE_TOL
DEFAULT_PLATEAU_PIVOT_RUNS = campaign_ratchet_defaults.DEFAULT_PLATEAU_PIVOT_RUNS
DEFAULT_RATCHET_FACTOR = campaign_ratchet_defaults.DEFAULT_RATCHET_FACTOR
DEFAULT_SPEC_REL_PATH = campaign_ratchet_defaults.DEFAULT_SPEC_REL_PATH
DEFAULT_STALE_LIT_CEILING = campaign_ratchet_defaults.DEFAULT_STALE_LIT_CEILING
DEFAULT_STALE_TIER_BC = campaign_ratchet_defaults.DEFAULT_STALE_TIER_BC
HarnessSpec = campaign_ratchet_defaults.HarnessSpec
ImmutableAnchorsSpec = campaign_ratchet_defaults.ImmutableAnchorsSpec
MetaInvariantsSpec = campaign_ratchet_defaults.MetaInvariantsSpec
MetricSpec = campaign_ratchet_defaults.MetricSpec
SCHEMA_VERSION = campaign_ratchet_defaults.SCHEMA_VERSION
default_harness_spec = campaign_ratchet_defaults.default_harness_spec
default_immutable_anchors = campaign_ratchet_defaults.default_immutable_anchors

__all__ = [
    "DEFAULT_CAMPAIGN_WINDOW_HOURS",
    "DEFAULT_MAX_COMMITS_AHEAD",
    "DEFAULT_MAX_HOURS_SINCE_PUSH",
    "DEFAULT_MAX_NEON_WORKER_AVG_CTX",
    "DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT",
    "DEFAULT_MAX_NEON_WORKER_COLD_MISS",
    "DEFAULT_MAX_OOD_AUDIT_AGE_HOURS",
    "DEFAULT_MAX_TRAIN_LOG_AGE_HOURS",
    "DEFAULT_MAX_WATCHER_BURN_SHARE_PCT",
    "DEFAULT_MIN_NEON_WORKER_EQ_PER_HR",
    "DEFAULT_MIN_WATCHER_EQ_PER_HR",
    "DEFAULT_PARETO_NOISE_TOL",
    "DEFAULT_RATCHET_FACTOR",
    "DEFAULT_SPEC_REL_PATH",
    "DEFAULT_STALE_LIT_CEILING",
    "DEFAULT_STALE_TIER_BC",
    "HarnessSpec",
    "ImmutableAnchorsSpec",
    "MetaInvariantsSpec",
    "MetricSpec",
    "SCHEMA_VERSION",
    "default_harness_spec",
    "default_immutable_anchors",
    "load_harness_spec",
    "resolve_harness_spec",
]


def _parse_metric_spec(raw: dict[str, Any]) -> MetricSpec:
    metric_id = str(raw.get("id") or raw.get("axis") or "").strip()
    if not metric_id:
        raise ValueError("Metric spec entry is missing non-empty 'id'.")
    direction = str(raw.get("direction") or "max").strip().lower()
    if direction not in ("max", "min"):
        raise ValueError(f"Metric {metric_id!r} has invalid direction {direction!r}.")
    raw_cohorts = raw.get("cohorts")
    if isinstance(raw_cohorts, list) and raw_cohorts:
        cohorts = tuple(str(c).strip() for c in raw_cohorts if str(c).strip())
    elif raw.get("cohort"):
        cohorts = (str(raw["cohort"]).strip(),)
    else:
        cohorts = ("allpad", "ood")
    raw_cw = raw.get("cohort_weights")
    cohort_weights = (
        tuple((str(k).strip(), float(v)) for k, v in raw_cw.items())
        if isinstance(raw_cw, dict)
        else ()
    )
    raw_floor, raw_factor, raw_tol = (
        raw.get("roofline_floor"),
        raw.get("ratchet_factor"),
        raw.get("noise_tol"),
    )
    return MetricSpec(
        id=metric_id,
        label=str(raw.get("label") or metric_id),
        cohorts=cohorts,
        direction=direction,
        unit=str(raw.get("unit") or ""),
        roofline_floor=float(raw_floor) if raw_floor is not None else None,
        ratchet_kind=str(raw["ratchet_kind"]).strip()
        if raw.get("ratchet_kind")
        else None,
        ratchet_factor=float(raw_factor) if raw_factor is not None else None,
        priority_weight=float(raw.get("priority_weight", 1.0)),
        cohort_weights=cohort_weights,
        recommended_lever=str(raw.get("recommended_lever") or ""),
        noise_tol=float(raw_tol) if raw_tol is not None else None,
        pareto=bool(raw.get("pareto", True)),
        source_field=str(raw["source_field"]).strip()
        if raw.get("source_field")
        else None,
    )


def _parse_immutable_anchors(raw: Any, domain: str) -> ImmutableAnchorsSpec | None:
    if raw is None:
        return default_immutable_anchors() if domain == "stepcovnet" else None
    if not isinstance(raw, dict):
        raise ValueError("immutable_anchors must be a JSON object.")
    raw_floors = raw.get("min_roofline_floors") or {}
    raw_max_inv = raw.get("max_invariants") or {}
    if not isinstance(raw_floors, dict) or not isinstance(raw_max_inv, dict):
        raise ValueError("immutable_anchors bounds must be JSON objects.")
    return ImmutableAnchorsSpec(
        required_axes=tuple(str(x) for x in (raw.get("required_axes") or ())),
        required_meta_invariants=tuple(
            str(x) for x in (raw.get("required_meta_invariants") or ())
        ),
        min_roofline_floors=tuple((str(k), float(v)) for k, v in raw_floors.items()),
        max_invariants=tuple((str(k), float(v)) for k, v in raw_max_inv.items()),
    )


def load_harness_spec(
    spec_path: str | pathlib.Path = "",
    *,
    repo_root: pathlib.Path | None = None,
) -> HarnessSpec:
    """Load declarative RSI harness spec JSON or fall back cleanly to built-in defaults.

    Args:
        spec_path: Optional path to a harness JSON spec.
        repo_root: Optional repository root for resolving relative default path.

    Returns:
        Parsed :class:`HarnessSpec`.

    Raises:
        FileNotFoundError: If an explicit ``spec_path`` does not exist.
        ValueError: If the spec JSON is malformed or has invalid fields.
    """
    base = repo_root or campaign_ratchet_io.REPO
    explicit = str(spec_path).strip()
    if explicit:
        path = pathlib.Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Harness spec file not found: {path}")
    else:
        path = base / DEFAULT_SPEC_REL_PATH
        if not path.is_file():
            return default_harness_spec()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in harness spec {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Harness spec {path} must be a JSON object.")

    defaults = default_harness_spec()
    domain = str(raw.get("domain") or defaults.domain)
    raw_meta = raw.get("meta_invariants")
    if raw_meta is not None and not isinstance(raw_meta, dict):
        raise ValueError("meta_invariants must be a JSON object.")
    m = raw_meta or {}
    meta_invariants = MetaInvariantsSpec(
        max_commits_ahead=int(m.get("max_commits_ahead", DEFAULT_MAX_COMMITS_AHEAD)),
        max_hours_since_push=float(
            m.get("max_hours_since_push", DEFAULT_MAX_HOURS_SINCE_PUSH)
        ),
        max_ood_audit_age_hours=float(
            m.get("max_ood_audit_age_hours", DEFAULT_MAX_OOD_AUDIT_AGE_HOURS)
        ),
        max_train_log_age_hours=float(
            m.get("max_train_log_age_hours", DEFAULT_MAX_TRAIN_LOG_AGE_HOURS)
        ),
        max_watcher_burn_share_pct=float(
            m.get("max_watcher_burn_share_pct", DEFAULT_MAX_WATCHER_BURN_SHARE_PCT)
        ),
        min_watcher_eq_per_hr=float(
            m.get("min_watcher_eq_per_hr", DEFAULT_MIN_WATCHER_EQ_PER_HR)
        ),
        max_neon_worker_burn_share_pct=float(
            m.get(
                "max_neon_worker_burn_share_pct",
                DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT,
            )
        ),
        min_neon_worker_eq_per_hr=float(
            m.get("min_neon_worker_eq_per_hr", DEFAULT_MIN_NEON_WORKER_EQ_PER_HR)
        ),
        max_neon_worker_avg_ctx=int(
            m.get("max_neon_worker_avg_ctx", DEFAULT_MAX_NEON_WORKER_AVG_CTX)
        ),
        max_neon_worker_cold_miss=int(
            m.get("max_neon_worker_cold_miss", DEFAULT_MAX_NEON_WORKER_COLD_MISS)
        ),
        plateau_pivot_runs=int(m.get("plateau_pivot_runs", DEFAULT_PLATEAU_PIVOT_RUNS)),
    )
    anchors = _parse_immutable_anchors(raw.get("immutable_anchors"), domain)
    raw_metrics = raw.get("metrics")
    if raw_metrics is None:
        metrics = defaults.metrics
    else:
        if not isinstance(raw_metrics, list):
            raise ValueError("Harness spec 'metrics' must be a JSON list.")
        metrics = tuple(
            _parse_metric_spec(x) for x in raw_metrics if isinstance(x, dict)
        )
        if len(metrics) != len(raw_metrics):
            raise ValueError("Every entry in 'metrics' must be a JSON object.")
    return HarnessSpec(
        schema_version=str(raw.get("schema_version") or defaults.schema_version),
        domain=domain,
        campaign_window_hours=float(
            raw.get("campaign_window_hours", defaults.campaign_window_hours)
        ),
        pareto_noise_tol=float(raw.get("pareto_noise_tol", defaults.pareto_noise_tol)),
        stale_tier_bc=int(raw.get("stale_tier_bc", defaults.stale_tier_bc)),
        stale_lit_ceiling=int(raw.get("stale_lit_ceiling", defaults.stale_lit_ceiling)),
        ratchet_speedup_factor=float(
            raw.get("ratchet_speedup_factor", defaults.ratchet_speedup_factor)
        ),
        gpu_util_floor_pct=float(
            raw.get("gpu_util_floor_pct", defaults.gpu_util_floor_pct)
        ),
        gpu_util_ceiling_pct=float(
            raw.get("gpu_util_ceiling_pct", defaults.gpu_util_ceiling_pct)
        ),
        gpu_util_step_pct=float(
            raw.get("gpu_util_step_pct", defaults.gpu_util_step_pct)
        ),
        meta_invariants=meta_invariants,
        immutable_anchors=anchors,
        metrics=metrics,
        spec_source=str(path),
    )


def resolve_harness_spec(
    spec_path: str | pathlib.Path = "",
    spec: HarnessSpec | None = None,
    *,
    repo_root: pathlib.Path | None = None,
) -> HarnessSpec:
    """Return ``spec`` when supplied, otherwise load from ``spec_path`` or defaults.

    Args:
        spec_path: Optional harness spec JSON path.
        spec: Optional pre-loaded :class:`HarnessSpec`.
        repo_root: Optional repository root for default spec lookup.

    Returns:
        Resolved :class:`HarnessSpec`.
    """
    return (
        spec if spec is not None else load_harness_spec(spec_path, repo_root=repo_root)
    )
